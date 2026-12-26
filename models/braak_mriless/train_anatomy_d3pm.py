import json
import logging
import math
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from models.braak_mriless.anatomy_d3pm import K, AnatomyUNet, UniformD3PM, head_com, make_inputs, position_channels, sample
from models.braak_mriless.common import OUT, REPO
RUN = os.environ.get('ANAT_RUN', 'anatomy_d3pm_2mm_v2')
RUN_DIR = REPO / 'models' / 'mriless_runs' / RUN
DATA = OUT / os.environ.get('ANAT_DATA', 'anatomy_2mm')
BATCH = int(os.environ.get('ANAT_BATCH', '4'))
LR = 0.0002
WARMUP = 1000
MAX_ITERS = int(os.environ.get('ANAT_MAX_ITERS', '80000'))
MAX_HOURS = float(os.environ.get('ANAT_MAX_HOURS', '10.5'))
T = 100
REAL_SHARE = float(os.environ.get('ANAT_REAL_SHARE', '0.3'))
FOLD = os.environ.get('ANAT_FOLD', '')
DICE_W = 0.5
EDGE_BAND, EDGE_W = (2, 3.0)
EMA = 0.999
VAL_EVERY = int(os.environ.get('ANAT_VAL_EVERY', '1000'))
SAMPLE_EVERY = int(os.environ.get('ANAT_SAMPLE_EVERY', '5000'))
SEED = 42
BEST_CLASSES = [2, 3, 4, 5, 6, 7, 8]
CLASSES = json.load(open(DATA / 'classes.json'))['classes']
DEV = torch.device('cuda')

def dice_per_class(pred, lab):
    out = []
    for k in range(K):
        p, y = (pred == k, lab == k)
        s = p.sum().item() + y.sum().item()
        out.append(2 * (p & y).sum().item() / s if s else float('nan'))
    return out

def edge_weight(lab):
    brain = (lab > 0).float()[:, None]
    k = 2 * EDGE_BAND + 1
    edge = F.max_pool3d(brain, k, 1, EDGE_BAND) != -F.max_pool3d(-brain, k, 1, EDGE_BAND)
    return 1 + (EDGE_W - 1) * edge[:, 0].float()

def outside_braak_ml(pred, lab):
    return float(((pred >= 2) & (pred <= 7) & (lab == 0)).sum()) * 8 / 1000

def soft_dice_loss(logits, lab):
    p = F.softmax(logits.float(), 1)
    y = F.one_hot(lab, K).movedim(-1, 1).float()
    dims = (2, 3, 4)
    inter, den = ((p * y).sum(dims), p.sum(dims) + y.sum(dims))
    d = (2 * inter + 1) / (den + 1)
    return 1 - d[:, 1:].mean()

class Data:

    def __init__(self):
        man = pd.read_csv(DATA / 'real_manifest.csv')
        syn = pd.read_csv(DATA / 'syn_manifest.csv')
        if FOLD:
            man['split'] = man.key.map(pd.read_csv(REPO / 'data/cv/folds_v1.csv').set_index('key')[f'role_f{FOLD}'])
            assert man.split.notna().all()
            syn = syn.iloc[:0] if REAL_SHARE >= 1.0 else syn[syn.real_index.isin(man.index[man.split == 'train'])]
        self.real_pet = torch.from_numpy(np.load(DATA / 'real_pet.npy')).to(DEV)
        self.real_lab = torch.from_numpy(np.load(DATA / 'real_lab.npy')).to(DEV)
        if FOLD:
            self.syn_pet = torch.from_numpy(np.load(DATA / 'syn_pet.npy', mmap_mode='r')[syn.index.values]).to(DEV)
            syn = syn.reset_index(drop=True)
        else:
            self.syn_pet = torch.from_numpy(np.load(DATA / 'syn_pet.npy')).to(DEV)
        self.syn_real = torch.tensor(syn.real_index.values, device=DEV)
        self.train_real = torch.tensor(man.index[man.split == 'train'].values, device=DEV)
        self.val_real = man.index[man.split == 'val'].values
        assert set(syn.real_index) <= set(man.index[man.split == 'train'])
        self.com_real = torch.cat([head_com(self.real_pet[i:i + 16]) for i in range(0, len(man), 16)])
        self.com_syn = torch.cat([head_com(self.syn_pet[i:i + 16]) for i in range(0, len(syn), 16)]) if len(syn) else torch.zeros((0, 3), device=DEV)
        frac = torch.bincount(self.real_lab[self.train_real].reshape(-1).long(), minlength=K).float()
        frac = frac / frac.sum()
        w = (frac.max() / frac.clamp(min=1e-06)).sqrt().clamp(max=10.0)
        self.ce_w = (w / w.mean()).to(DEV)

    def batch(self, gen):
        n_real = int(round(BATCH * REAL_SHARE))
        ri = self.train_real[torch.randint(len(self.train_real), (n_real,), device=DEV, generator=gen)]
        si = torch.randint(len(self.syn_pet), (BATCH - n_real,), device=DEV, generator=gen) if len(self.syn_pet) else torch.zeros(0, dtype=torch.long, device=DEV)
        pet = torch.cat([self.real_pet[ri], self.syn_pet[si]]).float()
        lab = torch.cat([self.real_lab[ri], self.real_lab[self.syn_real[si]]]).long()
        com = torch.cat([self.com_real[ri], self.com_syn[si]])
        return make_inputs(pet, lab, augment=True, gen=gen, center=com)

def validate(model, diff, data, full_sample, log):
    model.eval()
    res = {'x0': [], 'sampled': []}
    gen = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for i in data.val_real:
            pet, lab, _ = make_inputs(data.real_pet[i:i + 1].float(), data.real_lab[i:i + 1].long(), center=data.com_real[i:i + 1])
            pos = position_channels(1, DEV)
            x = torch.randint(0, K, lab.shape, device=DEV, generator=gen)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(F.one_hot(x, K).movedim(-1, 1).float(), pet, pos, torch.full((1,), T, device=DEV), T)
            res['x0'].append(dice_per_class(logits.argmax(1), lab) + [outside_braak_ml(logits.argmax(1), lab)])
            if full_sample:
                pred, _ = sample(model, diff, pet, pos, steps=25, gen=gen)
                res['sampled'].append(dice_per_class(pred, lab) + [outside_braak_ml(pred, lab)])
    model.train()
    out = {}
    for kind, v in res.items():
        if v:
            m = np.nanmean(np.array(v), 0)
            out.update({f'{kind}_{c}': float(m[k]) for k, c in enumerate(CLASSES)})
            out[f'{kind}_braak_outside_ml'] = float(m[K])
            out[f'{kind}_best_score'] = float(np.nanmean(np.array(m)[BEST_CLASSES]))
    return out

def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', handlers=[logging.FileHandler(RUN_DIR / 'train.log'), logging.StreamHandler()])
    log = logging.getLogger('anat')
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    data = Data()
    log.info(f'data: {len(data.train_real)} real train + {len(data.syn_pet)} synthetic (train pool), {len(data.val_real)} real val | CE unweighted, x{EDGE_W} within {EDGE_BAND} voxels of the brain edge')
    model = AnatomyUNet().to(DEV)
    ema = AnatomyUNet().to(DEV)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    diff = UniformD3PM(T, DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    log.info(f'model: {sum((p.numel() for p in model.parameters())) / 1000000.0:.1f} M parameters, batch {BATCH}, crop 96x112x96 @ 2 mm, T={T}')
    it, best, hist = (0, -1.0, [])
    last = RUN_DIR / 'last.pt'
    if last.exists():
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        it, best, hist = (ck['iter'], ck['best'], ck['hist'])
        log.info(f'resumed from iteration {it} (best {best:.4f})')
    gen = torch.Generator(device=DEV).manual_seed(SEED + it)
    t0, loss_ema = (time.time(), None)

    def save(path, extra=None):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), iter=it, best=best, hist=hist, config=dict(T=T, K=K, classes=CLASSES, crop=[96, 112, 96], voxel_mm=2.0, real_share=REAL_SHARE), **extra or {}), path)
    model.train()
    while it < MAX_ITERS and (time.time() - t0) / 3600 < MAX_HOURS:
        lr = LR * min(1.0, (it + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(it / MAX_ITERS, 1.0)))
        for g in opt.param_groups:
            g['lr'] = lr
        pet, lab, _ = data.batch(gen)
        t = torch.randint(1, T + 1, (BATCH,), device=DEV, generator=gen)
        xt = diff.q_sample(lab, t)
        pos = position_channels(BATCH, DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(F.one_hot(xt, K).movedim(-1, 1).float(), pet, pos, t, T)
        ce = (F.cross_entropy(logits.float(), lab, reduction='none') * edge_weight(lab)).mean()
        dl = soft_dice_loss(logits, lab)
        loss = ce + DICE_W * dl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - EMA)
        it += 1
        loss_ema = loss.item() if loss_ema is None else 0.98 * loss_ema + 0.02 * loss.item()
        if it % 100 == 0:
            el = time.time() - t0
            log.info(f'iter {it} | loss {loss_ema:.4f} (ce {ce.item():.4f}, dice {dl.item():.4f}) | lr {lr:.2e} | {el / 3600:.2f} h | {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')
        if it % VAL_EVERY == 0:
            full = it % SAMPLE_EVERY == 0
            v = validate(ema, diff, data, full, log)
            row = dict(iter=it, loss=loss_ema, hours=(time.time() - t0) / 3600, **v)
            hist.append(row)
            pd.DataFrame(hist).to_csv(RUN_DIR / 'history.csv', index=False)
            msg = ' '.join((f"{c}={v.get('x0_' + c, float('nan')):.3f}" for c in CLASSES[2:9]))
            log.info(f"VAL iter {it} one-shot x0 Dice: {msg} | score {v['x0_best_score']:.4f} | Braak outside brain {v['x0_braak_outside_ml']:.1f} mL")
            if full:
                msg = ' '.join((f"{c}={v['sampled_' + c]:.3f}" for c in CLASSES[2:9]))
                log.info(f"VAL iter {it} SAMPLED Dice: {msg} | score {v['sampled_best_score']:.4f} | Braak outside brain {v['sampled_braak_outside_ml']:.1f} mL")
                if v['sampled_best_score'] > best:
                    best = v['sampled_best_score']
                    save(RUN_DIR / 'best.pt', dict(val=v))
                    log.info(f'new best sampled score {best:.4f} -> best.pt')
                save(RUN_DIR / f'iter{it:06d}.pt')
            save(last)
    save(last)
    log.info(f'stopped at iteration {it} after {(time.time() - t0) / 3600:.2f} h; best sampled score {best:.4f}')
if __name__ == '__main__':
    main()
