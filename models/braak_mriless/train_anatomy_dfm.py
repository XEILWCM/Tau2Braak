import os
os.environ.setdefault('ANAT_DATA', 'anatomy_2mm_expert')
os.environ.setdefault('ANAT_REAL_SHARE', '1.0')
os.environ.setdefault('ANAT_MAX_ITERS', '50000')
os.environ.setdefault('ANAT_MAX_HOURS', '60')
import logging
import math
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from models.braak_mriless.anatomy_d3pm import CROP, K, make_inputs, position_channels
from models.braak_mriless.anatomy_dfm import ELASTIC_CTRL, ELASTIC_MAX_MM, ELASTIC_P, FLIP_P, SelfCondUNet, make_inputs_train, one_hot, path_sample, sample_dfm
from models.braak_mriless.anatomy_dit import SelfCondDiT
from models.braak_mriless.common import REPO
from models.braak_mriless.train_anatomy_d3pm import BEST_CLASSES, CLASSES, Data, dice_per_class, edge_weight, outside_braak_ml, soft_dice_loss
RUN = os.environ.get('ANAT_RUN', 'anatomy_dfm_2mm_v1')
RUN_DIR = REPO / 'models' / 'mriless_runs' / RUN
BATCH = int(os.environ.get('ANAT_BATCH', '4'))
REAL_SHARE = float(os.environ.get('ANAT_REAL_SHARE', '0.3'))
LR = float(os.environ.get('ANAT_LR', '2e-4'))
INIT = os.environ.get('ANAT_INIT', '')
WARMUP = 1000
MAX_ITERS = int(os.environ.get('ANAT_MAX_ITERS', '50000'))
MAX_HOURS = float(os.environ.get('ANAT_MAX_HOURS', '10.5'))
DICE_W = 0.5
EMA = 0.999
SC_P = 0.5
VAL_EVERY = int(os.environ.get('ANAT_VAL_EVERY', '1000'))
SAMPLE_EVERY = int(os.environ.get('ANAT_SAMPLE_EVERY', '5000'))
SEED = 42
DEV = torch.device('cuda')
ARCH = os.environ.get('ANAT_ARCH', 'unet')
NET = SelfCondDiT if ARCH == 'dit' else SelfCondUNet

class DataDFM(Data):

    def batch(self, gen):
        n_real = int(round(BATCH * REAL_SHARE))
        ri = self.train_real[torch.randint(len(self.train_real), (n_real,), device=DEV, generator=gen)]
        si = torch.randint(len(self.syn_pet), (BATCH - n_real,), device=DEV, generator=gen) if len(self.syn_pet) else torch.zeros(0, dtype=torch.long, device=DEV)
        pet = torch.cat([self.real_pet[ri], self.syn_pet[si]]).float()
        lab = torch.cat([self.real_lab[ri], self.real_lab[self.syn_real[si]]]).long()
        com = torch.cat([self.com_real[ri], self.com_syn[si]])
        return make_inputs_train(pet, lab, com, gen)

def validate(model, data, k8):
    model.eval()
    res = {'x1': [], 's4': [], 'k8s4': []}
    gen = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for i in data.val_real:
            pet, lab, _ = make_inputs(data.real_pet[i:i + 1].float(), data.real_lab[i:i + 1].long(), center=data.com_real[i:i + 1])
            pos = position_channels(1, DEV)
            x = torch.randint(0, K, lab.shape, device=DEV, generator=gen)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(one_hot(x), torch.zeros(1, K, *CROP, device=DEV), pet, pos, torch.zeros(1, device=DEV))
            pred = logits.argmax(1)
            res['x1'].append(dice_per_class(pred, lab) + [outside_braak_ml(pred, lab)])
            pred, _ = sample_dfm(model, pet, pos, steps=4, gen=gen)
            res['s4'].append(dice_per_class(pred, lab) + [outside_braak_ml(pred, lab)])
            if k8:
                pred, _ = sample_dfm(model, pet.expand(8, -1, -1, -1, -1).contiguous(), position_channels(8, DEV), steps=4, gen=gen)
                maj = torch.mode(pred, 0).values[None]
                res['k8s4'].append(dice_per_class(maj, lab) + [outside_braak_ml(maj, lab)])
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
    log = logging.getLogger('dfm')
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    data = DataDFM()
    log.info(f'DFM anatomy model | data: {len(data.train_real)} real train + {len(data.syn_pet)} synthetic, real share {REAL_SHARE}, {len(data.val_real)} real val | linear mixture path, uniform source | self-conditioning p {SC_P} | flips p {FLIP_P} | elastic p {ELASTIC_P}, <= {ELASTIC_MAX_MM} mm, control grid {ELASTIC_CTRL}')
    model = NET().to(DEV)
    ema = NET().to(DEV)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    log.info(f'model ({ARCH}): {sum((p.numel() for p in model.parameters())) / 1000000.0:.1f} M parameters, batch {BATCH}, crop 96x112x96 @ 2 mm, {MAX_ITERS} iterations max')
    it, best, hist = (0, -1.0, [])
    last = RUN_DIR / 'last.pt'
    if INIT and (not last.exists()):
        ck = torch.load(INIT, map_location=DEV, weights_only=False)
        model.load_state_dict(ck['ema'])
        ema.load_state_dict(ck['ema'])
        log.info(f"warm start from {INIT} (EMA weights, iteration {ck.get('iter')}); lr {LR}")
    if last.exists():
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        it, best, hist = (ck['iter'], ck['best'], ck['hist'])
        log.info(f'resumed from iteration {it} (best {best:.4f})')
    gen = torch.Generator(device=DEV).manual_seed(SEED + it)
    t0, loss_ema = (time.time(), None)
    config = dict(method='dfm', arch=ARCH, path='linear mixture, uniform source', K=K, classes=CLASSES, crop=list(CROP), voxel_mm=2.0, real_share=REAL_SHARE, batch=BATCH, max_iters=MAX_ITERS, self_cond_p=SC_P, flip_p=FLIP_P, elastic_p=ELASTIC_P, elastic_max_mm=ELASTIC_MAX_MM, elastic_ctrl=list(ELASTIC_CTRL), dice_w=DICE_W, lr=LR, seed=SEED, selection='best one-shot val score at 5k checkpoints')

    def save(path, extra=None):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), iter=it, best=best, hist=hist, config=config, **extra or {}), path)
    model.train()
    while it < MAX_ITERS and (time.time() - t0) / 3600 < MAX_HOURS:
        lr = LR * min(1.0, (it + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(it / MAX_ITERS, 1.0)))
        for g in opt.param_groups:
            g['lr'] = lr
        pet, lab = data.batch(gen)
        tau = torch.rand(BATCH, device=DEV, generator=gen) * (1 - 0.001)
        oh = one_hot(path_sample(lab, tau, gen))
        pos = position_channels(BATCH, DEV)
        sc = torch.zeros(BATCH, K, *CROP, device=DEV)
        idx = (torch.rand(BATCH, device=DEV, generator=gen) < SC_P).nonzero()[:, 0]
        if len(idx):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                sc_logits = model(oh[idx], sc[idx], pet[idx], pos[idx], tau[idx])
            sc[idx] = F.softmax(sc_logits.float(), 1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(oh, sc, pet, pos, tau)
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
            ckpt = it % SAMPLE_EVERY == 0
            v = validate(ema, data, ckpt)
            hist.append(dict(iter=it, loss=loss_ema, hours=(time.time() - t0) / 3600, **v))
            pd.DataFrame(hist).to_csv(RUN_DIR / 'history.csv', index=False)
            for kind, name in (('x1', 'one-shot'), ('s4', '4-step'), ('k8s4', '8 x 4-step majority')):
                if f'{kind}_best_score' in v:
                    msg = ' '.join((f"{c}={v[f'{kind}_{c}']:.3f}" for c in CLASSES[2:9]))
                    log.info(f"VAL iter {it} {name} Dice: {msg} | score {v[f'{kind}_best_score']:.4f} | Braak outside brain {v[f'{kind}_braak_outside_ml']:.1f} mL")
            if ckpt:
                save(RUN_DIR / f'iter{it:06d}.pt')
                if v['x1_best_score'] > best:
                    best = v['x1_best_score']
                    save(RUN_DIR / 'best.pt', dict(val=v))
                    log.info(f'new best one-shot score {best:.4f} -> best.pt')
            save(last)
    save(last)
    log.info(f'stopped at iteration {it} after {(time.time() - t0) / 3600:.2f} h; best one-shot score {best:.4f}')
if __name__ == '__main__':
    main()
