import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from models.baselines.synthseg import sscommon as S
RUNS = S.OUT / 'pix2pix'
T1_CACHE = S.OUT / 't1_2mm'
DEV = torch.device('cuda')

def norm3d(c):
    return nn.InstanceNorm3d(c, affine=True, track_running_stats=False)

class UnetBlock(nn.Module):

    def __init__(self, outer_nc, inner_nc, input_nc=None, sub=None, outermost=False, innermost=False, dropout=False):
        super().__init__()
        self.outermost = outermost
        input_nc = outer_nc if input_nc is None else input_nc
        down = nn.Conv3d(input_nc, inner_nc, 4, 2, 1, bias=False)
        if outermost:
            layers = [down, sub, nn.ReLU(True), nn.ConvTranspose3d(inner_nc * 2, outer_nc, 4, 2, 1), nn.Tanh()]
        elif innermost:
            layers = [nn.LeakyReLU(0.2, True), down, nn.ReLU(True), nn.ConvTranspose3d(inner_nc, outer_nc, 4, 2, 1, bias=False), norm3d(outer_nc)]
        else:
            layers = [nn.LeakyReLU(0.2, True), down, norm3d(inner_nc), sub, nn.ReLU(True), nn.ConvTranspose3d(inner_nc * 2, outer_nc, 4, 2, 1, bias=False), norm3d(outer_nc)]
            if dropout:
                layers.append(nn.Dropout(0.5))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x) if self.outermost else torch.cat([x, self.model(x)], 1)

class UnetGenerator(nn.Module):

    def __init__(self, in_nc=1, out_nc=1, num_downs=7, ngf=64):
        super().__init__()
        b = UnetBlock(ngf * 8, ngf * 8, innermost=True)
        for _ in range(num_downs - 5):
            b = UnetBlock(ngf * 8, ngf * 8, sub=b, dropout=True)
        b = UnetBlock(ngf * 4, ngf * 8, sub=b)
        b = UnetBlock(ngf * 2, ngf * 4, sub=b)
        b = UnetBlock(ngf, ngf * 2, sub=b)
        self.model = UnetBlock(out_nc, ngf, input_nc=in_nc, sub=b, outermost=True)

    def forward(self, x):
        return self.model(x)

class PatchDiscriminator(nn.Module):

    def __init__(self, in_nc=2, ndf=64, n_layers=3):
        super().__init__()
        seq = [nn.Conv3d(in_nc, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = (mult, min(2 ** n, 8))
            seq += [nn.Conv3d(ndf * prev, ndf * mult, 4, 2, 1, bias=False), norm3d(ndf * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = (mult, min(2 ** n_layers, 8))
        seq += [nn.Conv3d(ndf * prev, ndf * mult, 4, 1, 1, bias=False), norm3d(ndf * mult), nn.LeakyReLU(0.2, True), nn.Conv3d(ndf * mult, 1, 4, 1, 1)]
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)

def init_weights(net, gain=0.02):
    for m in net.modules():
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.normal_(m.weight, 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.InstanceNorm3d) and m.weight is not None:
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)

def pet_input(key, allowed=('train', 'val')):
    m = S.check_split([key], allowed).loc[key]
    pet = S.normalise(np.load(S.DATA / 'real_pet.npy', mmap_mode='r')[int(m.real_index)])
    return pet / 4.0 - 1.0

def t1_target(key):
    f = T1_CACHE / f'{key}.npy'
    if not f.exists():
        np.save(S.guarded(f), S.t1_2mm(key).astype(np.float16))
    return np.load(f).astype(np.float32) / 127.5 - 1.0

def jitter(pet, t1, gen, shift=4):
    s = torch.randint(-shift, shift + 1, (3,), generator=gen).tolist()
    out = []
    for x in (pet, t1):
        y = torch.full_like(x, -1.0)
        src = [slice(max(-d, 0), x.shape[2 + i] - max(d, 0)) for i, d in enumerate(s)]
        dst = [slice(max(d, 0), x.shape[2 + i] - max(-d, 0)) for i, d in enumerate(s)]
        y[(slice(None), slice(None)) + tuple(dst)] = x[(slice(None), slice(None)) + tuple(src)]
        out.append(y)
    if torch.rand(1, generator=gen).item() < 0.5:
        out = [torch.flip(y, dims=[2]) for y in out]
    return out

def train(a):
    S.require_fold(a.run)
    run = RUNS / a.run
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    m = S.manifest()
    keys = m.loc[m.split == 'train', 'key'].tolist()
    if a.n_train and a.n_train < len(keys):
        keys = [keys[i] for i in np.unique(np.round(np.linspace(0, len(keys) - 1, a.n_train)).astype(int))]
    S.check_split(keys, allowed=('train',))
    t0 = time.time()
    pets = torch.from_numpy(np.stack([pet_input(k, ('train',)) for k in keys]))[:, None]
    t1s = torch.from_numpy(np.stack([t1_target(k) for k in keys]))[:, None]
    t_data = time.time() - t0
    print(f'{len(keys)} train pairs loaded in {t_data:.0f} s', flush=True)
    G = UnetGenerator(ngf=a.ngf).to(DEV)
    D = PatchDiscriminator(ndf=a.ndf).to(DEV)
    init_weights(G)
    init_weights(D)
    optG = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(a.beta1, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(a.beta1, 0.999))
    half = a.iters // 2
    decay = lambda it: 1.0 if it < half else max(0.0, 1.0 - (it - half) / max(a.iters - half, 1))
    schG = torch.optim.lr_scheduler.LambdaLR(optG, decay)
    schD = torch.optim.lr_scheduler.LambdaLR(optD, decay)
    bce, l1 = (nn.BCEWithLogitsLoss(), nn.L1Loss())
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()
    log, t_start = ([], time.time())
    for it in range(a.iters):
        i = int(torch.randint(len(keys), (1,), generator=gen))
        pet, t1 = jitter(pets[i:i + 1], t1s[i:i + 1], gen)
        pet, t1 = (pet.to(DEV, non_blocking=True), t1.to(DEV, non_blocking=True))
        fake = G(pet)
        for p in D.parameters():
            p.requires_grad_(True)
        optD.zero_grad(set_to_none=True)
        pf, pr = (D(torch.cat([pet, fake.detach()], 1)), D(torch.cat([pet, t1], 1)))
        loss_d = 0.5 * (bce(pf, torch.zeros_like(pf)) + bce(pr, torch.ones_like(pr)))
        loss_d.backward()
        optD.step()
        for p in D.parameters():
            p.requires_grad_(False)
        optG.zero_grad(set_to_none=True)
        pf = D(torch.cat([pet, fake], 1))
        loss_gan, loss_l1 = (bce(pf, torch.ones_like(pf)), l1(fake, t1))
        (loss_gan + a.lambda_l1 * loss_l1).backward()
        optG.step()
        schG.step()
        schD.step()
        if it % a.log_every == 0 or it == a.iters - 1:
            torch.cuda.synchronize()
            row = dict(iter=it, loss_d=round(loss_d.item(), 4), loss_g_gan=round(loss_gan.item(), 4), loss_g_l1=round(loss_l1.item(), 4), lr=schG.get_last_lr()[0], sec_per_iter=round((time.time() - t_start) / (it + 1), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            log.append(row)
            print(row, flush=True)
    torch.save(G.state_dict(), S.guarded(run / 'G.pt'))
    torch.save(D.state_dict(), S.guarded(run / 'D.pt'))
    pd.DataFrame(log).to_csv(S.guarded(run / 'log.csv'), index=False)
    n_g = sum((p.numel() for p in G.parameters()))
    n_d = sum((p.numel() for p in D.parameters()))
    json.dump(dict(vars(a), keys=keys, n_params_G=n_g, n_params_D=n_d, t_data=round(t_data, 1), t_train=round(time.time() - t_start, 1), peak_gb=log[-1]['peak_gb'], sec_per_iter=log[-1]['sec_per_iter']), open(S.guarded(run / 'args.json'), 'w'), indent=1)
    print(f'trained {a.iters} iterations in {time.time() - t_start:.0f} s; G {n_g / 1000000.0:.1f} M, D {n_d / 1000000.0:.1f} M parameters', flush=True)

def predict(run, keys, ngf=64, test_dropout=True, seed=0):
    G = UnetGenerator(ngf=ngf).to(DEV)
    G.load_state_dict(torch.load(RUNS / run / 'G.pt', map_location=DEV))
    G.eval()
    if test_dropout:
        for mod in G.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()
    torch.manual_seed(seed)
    paths = []
    with torch.no_grad():
        for k in keys:
            x = torch.from_numpy(pet_input(k))[None, None].to(DEV)
            y = ((G(x)[0, 0].float().cpu().numpy() + 1.0) * 127.5).clip(0, 255)
            paths.append(S.write_nifti(y, RUNS / run / 'pseudo_t1' / f'{k}.nii.gz'))
    return paths

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['train', 'predict'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--n-train', type=int, default=None, help='evenly spaced subset of the train scans')
    ap.add_argument('--ngf', type=int, default=64)
    ap.add_argument('--ndf', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.0002)
    ap.add_argument('--beta1', type=float, default=0.5)
    ap.add_argument('--lambda-l1', type=float, default=100.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--keys', default='smoke')
    ap.add_argument('--no-test-dropout', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a)
    else:
        from models.baselines.synthseg.synthseg_pet import keys_from
        print(predict(a.run, keys_from(a.keys), a.ngf, not a.no_test_dropout, a.seed))
if __name__ == '__main__':
    main()
