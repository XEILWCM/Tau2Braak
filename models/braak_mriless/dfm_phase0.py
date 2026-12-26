import os
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from models.braak_mriless.anatomy_d3pm import CROP, K, AnatomyUNet, UniformD3PM, gumbel_argmax, make_inputs, position_channels, sample
from models.braak_mriless.common import G4, OUT, REPO, bench_cnn_epoch, guarded
from models.braak_mriless.eval_mriless_staging import braak_of, cnn_cum_probs, paste, to_1mm
from models.braak_mriless.phase1_cnn_tolerance import load_model as load_cnn
DEV = torch.device('cuda')
CKPT = REPO / 'models/mriless_runs/anatomy_d3pm_2mm_v2/iter015000.pt'
DATA = OUT / 'anatomy_2mm'
RES = OUT / 'dfm_phase0'
SMOKE = os.environ.get('DFM_PHASE0_SMOKE', '0') == '1'
STEPS = (2, 4, 8, 16, 25)
SETTINGS = [('oneshot', 'd3pm', 1, 1, 0.0, 1.0)] + [(f'{m}_K{k}_s{s}', m, k, s, 0.0, 1.0) for m in ('d3pm', 'dfm') for k in (1, 4, 8) for s in STEPS] + [(f'dfm_K8_s{s}_eta{e:g}', 'dfm', 8, s, e, 1.0) for s in (4, 8, 16) for e in (0.5, 2.0)] + [(f'dfm_K8_s{s}_temp0.7', 'dfm', 8, s, 0.0, 0.7) for s in (4, 8, 16)]
if SMOKE:
    SETTINGS = [s for s in SETTINGS if s[0] in ('oneshot', 'd3pm_K8_s25', 'dfm_K8_s4', 'dfm_K8_s8_eta2', 'dfm_K8_s8_temp0.7')]

def sample_dfm(model, diff, pet, pos, steps, gen, eta=0.0, temp=1.0):
    B = pet.shape[0]
    x = torch.randint(0, K, (B, *CROP), device=pet.device, generator=gen)
    ts = torch.linspace(diff.T, 0, steps + 1, device=pet.device).round().long()
    p0 = None
    for i in range(steps):
        t = ts[i].expand(B)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(F.one_hot(x, K).movedim(-1, 1).float(), pet, pos, t, diff.T)
        p0 = F.softmax(logits.float(), 1)
        if int(ts[i + 1]) == 0:
            return (p0.argmax(1), p0)
        kt, ks = (diff.abar[ts[i]], diff.abar[ts[i + 1]])
        lam = float(((ks - kt) / (1 - kt)).clamp(0, 1))
        draw = gumbel_argmax(torch.log(p0.clamp(min=1e-12)) / temp, gen)
        x = torch.where(torch.rand(x.shape, device=x.device, generator=gen) < lam, draw, x)
        if eta > 0:
            rho = min(1.0, eta * float(ts[i] - ts[i + 1]) / diff.T)
            redraw = gumbel_argmax(torch.log((ks * p0 + (1 - ks) / K).clamp(min=1e-12)), gen)
            x = torch.where(torch.rand(x.shape, device=x.device, generator=gen) < rho, redraw, x)
    return (x, p0)

def dice(pred, mri, tag):
    out = {}
    for k in range(1, K):
        p, y = (pred == k, mri == k)
        s = int(p.sum()) + int(y.sum())
        out[f'{tag}_dice_{k}'] = 2 * int((p & y).sum()) / s if s else np.nan
    return out

def m3(g, col):
    y, p = (g.label.values.astype(int), g[col].values.astype(int))
    return f"{np.mean(p == y):.0%} / {np.mean(G4[p] == G4[y]):.0%} / {f1_score(y, p, average='macro', zero_division=0):.2f}"

def main():
    ck = torch.load(CKPT, map_location=DEV, weights_only=False)
    model = AnatomyUNet().to(DEV)
    model.load_state_dict(ck['ema'])
    model.eval()
    diff = UniformD3PM(ck['config']['T'], DEV)
    cnn = load_cnn()
    man = pd.read_csv(DATA / 'real_manifest.csv')
    real_pet = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    real_lab = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    val = man[man.split == 'val']
    if SMOKE:
        val = val.head(1)
    rows = []
    for n, r in enumerate(val.itertuples(), 1):
        i = r.real_index
        pet2 = torch.from_numpy(np.asarray(real_pet[i], np.float32)).to(DEV)[None]
        mri = torch.from_numpy(np.asarray(real_lab[i])).to(DEV)
        raw = torch.from_numpy(np.asarray(nib.load(r.suvr_pet_file).dataobj, dtype=np.float32)).to(DEV)
        pet_c, _, center = make_inputs(pet2)
        if n == 1:
            with torch.inference_mode():
                for kw in (1, 4, 8):
                    sample_dfm(model, diff, pet_c.expand(kw, -1, -1, -1, -1).contiguous(), position_channels(kw, DEV), 2, torch.Generator(device=DEV).manual_seed(0))
        for name, method, n_samp, steps, eta, temp in SETTINGS:
            gen = torch.Generator(device=DEV).manual_seed(1000 + int(i))
            petK = pet_c.expand(n_samp, -1, -1, -1, -1).contiguous()
            pos = position_channels(n_samp, DEV)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                if method == 'dfm':
                    pred, p0 = sample_dfm(model, diff, petK, pos, steps, gen, eta, temp)
                else:
                    pred, p0 = sample(model, diff, petK, pos, steps=steps, gen=gen)
            torch.cuda.synchronize()
            secs = time.time() - t0
            with torch.inference_mode():
                fov = torch.stack([paste(p, center[0]) for p in pred])
                cons = torch.mode(fov, 0).values
                soft = paste(p0.mean(0).argmax(0), center[0])
                brain = (mri > 0) | (cons > 0)
                div = float((fov != cons[None]).float().mean(0)[brain].mean()) if n_samp > 1 else 0.0
                cum = cnn_cum_probs(cnn, raw, [braak_of(to_1mm(f)) for f in fov])
            rows.append(dict(key=r.key, split=r.split, site=r.source, label=int(r.corrected_label), setting=name, sampler=method, samples=n_samp, steps=steps, eta=eta, temp=temp, secs=secs, diversity=div, stage_cnn=int((cum.mean(0) > 0.5).sum()), **dice(cons, mri, 'maj'), **dice(soft, mri, 'soft')))
        last = [x for x in rows if x['key'] == r.key]
        print(f'[{n}/{len(val)}] {r.key}: ' + ' | '.join((f"{x['setting']} {x['stage_cnn']}" for x in last[:6])) + ' ...', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(guarded(RES / ('phase0_smoke.csv' if SMOKE else 'phase0.csv')), index=False)
    if SMOKE:
        print(d[['setting', 'secs', 'diversity', 'stage_cnn', 'label'] + [f'maj_dice_{k}' for k in (2, 8)]].round(3).to_string(index=False))
        return
    summarise(d)

def summarise(d):
    braak = lambda g, tag: g[[f'{tag}_dice_{k}' for k in range(2, 8)]].mean(axis=1).mean()
    md = ['# DFM phase 0: flow-matching sampler on the current D3PM weights (iter 15k), 25 validation scans', '', 'Dice of the majority of the samples (as reported so far) and of the soft consensus (argmax of the mean x0 probabilities); Braak = mean over Braak I-VI. Diversity = share of brain voxels where a sample differs from the majority. CNN = frozen benchmark CNN (epoch ' + str(bench_cnn_epoch()) + ', chosen by the pre-declared validation rule), 7-stage acc / 4-class acc / macro-F1 on validation. Time = sampling only, per scan.', '', '| setting | sampler | samples | steps | eta | temp | sec / scan | Braak Dice (majority) | Braak Dice (soft) | Cerebellar GM Dice (majority) | diversity | CNN staging (val) |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, method, n_samp, steps, eta, temp in SETTINGS:
        g = d[d.setting == name]
        md.append(f"| {name} | {method} | {n_samp} | {steps} | {eta:g} | {temp:g} | {g.secs.mean():.2f} | {braak(g, 'maj'):.3f} | {braak(g, 'soft'):.3f} | {g.maj_dice_8.mean():.3f} | {g.diversity.mean() * 100:.1f}% | {m3(g, 'stage_cnn')} |")
    (RES / 'phase0_summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
if __name__ == '__main__':
    main()
