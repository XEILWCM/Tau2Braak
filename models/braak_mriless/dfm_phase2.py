import sys
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from models.braak_mriless.anatomy_d3pm import K, AnatomyUNet, UniformD3PM, make_inputs, position_channels, sample
from models.braak_mriless.anatomy_dfm import SelfCondUNet, sample_dfm
from models.braak_mriless.common import G4, OUT, REPO, bench_cnn_epoch, guarded
from models.braak_mriless.dfm_phase0 import sample_dfm as sample_dfm_on_d3pm
from models.braak_mriless.eval_mriless_staging import braak_of, cnn_cum_probs, paste, to_1mm
from models.braak_mriless.phase1_cnn_tolerance import load_model as load_cnn
from models.braak_mriless.report_anatomy_models import surface_distance
DEV = torch.device('cuda')
DATA = OUT / 'anatomy_2mm'
RES = OUT / 'dfm_phase2'
D3PM_CKPT = REPO / 'models/mriless_runs/anatomy_d3pm_2mm_v2/iter015000.pt'
DFM_CKPT = REPO / 'models/mriless_runs/anatomy_dfm_2mm_v1/best.pt'
SETTINGS = {'val': [('d3pm_K8_s25', 'd3pm', 8, 25), ('d3pm_K8_s4_dfmsampler', 'd3pm_dfm', 8, 4), ('dfm_oneshot', 'dfm', 1, 1), ('dfm_K1_s4', 'dfm', 1, 4), ('dfm_K4_s4', 'dfm', 4, 4), ('dfm_K8_s2', 'dfm', 8, 2), ('dfm_K8_s4', 'dfm', 8, 4), ('dfm_K8_s8', 'dfm', 8, 8)], 'test': [('d3pm_K8_s25', 'd3pm', 8, 25), ('dfm_K8_s4', 'dfm', 8, 4)]}

def load(ckpt, cls):
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    m = cls().to(DEV)
    m.load_state_dict(ck['ema'])
    return (m.eval(), ck)

def overlap(pred, mri):
    d, j = ({}, {})
    for k in range(1, K):
        p, y = (pred == k, mri == k)
        inter, s = (int((p & y).sum()), int(p.sum()) + int(y.sum()))
        d[k] = 2 * inter / s if s else np.nan
        j[k] = inter / (s - inter) if s - inter else np.nan
    return (d, j)

def main():
    split = sys.argv[1]
    d3pm, ck = load(D3PM_CKPT, AnatomyUNet)
    diff = UniformD3PM(ck['config']['T'], DEV)
    dfm, _ = load(DFM_CKPT, SelfCondUNet)
    cnn = load_cnn()
    man = pd.read_csv(DATA / 'real_manifest.csv')
    real_pet = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    real_lab = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    rows = []
    sel = man[man.split == split]
    for n, r in enumerate(sel.itertuples(), 1):
        i = r.real_index
        pet2 = torch.from_numpy(np.asarray(real_pet[i], np.float32)).to(DEV)[None]
        mri = torch.from_numpy(np.array(real_lab[i])).to(DEV)
        raw = torch.from_numpy(np.asarray(nib.load(r.suvr_pet_file).dataobj, dtype=np.float32)).to(DEV)
        pet_c, _, center = make_inputs(pet2)
        if n == 1:
            with torch.inference_mode():
                for kw in (1, 4, 8):
                    pk, pp = (pet_c.expand(kw, -1, -1, -1, -1).contiguous(), position_channels(kw, DEV))
                    sample_dfm(dfm, pk, pp, 2, torch.Generator(device=DEV).manual_seed(0))
                    sample(d3pm, diff, pk, pp, steps=2, gen=torch.Generator(device=DEV).manual_seed(0))
        for name, method, n_samp, steps in SETTINGS[split]:
            gen = torch.Generator(device=DEV).manual_seed(1000 + int(i))
            pk, pp = (pet_c.expand(n_samp, -1, -1, -1, -1).contiguous(), position_channels(n_samp, DEV))
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                if method == 'd3pm':
                    pred, p0 = sample(d3pm, diff, pk, pp, steps=steps, gen=gen)
                elif method == 'd3pm_dfm':
                    pred, p0 = sample_dfm_on_d3pm(d3pm, diff, pk, pp, steps, gen)
                else:
                    pred, p0 = sample_dfm(dfm, pk, pp, steps=steps, gen=gen)
            torch.cuda.synchronize()
            secs = time.time() - t0
            with torch.inference_mode():
                fov = torch.stack([paste(p, center[0]) for p in pred])
                cons = torch.mode(fov, 0).values
                soft = paste(p0.mean(0).argmax(0), center[0])
                cum = cnn_cum_probs(cnn, raw, [braak_of(to_1mm(f)) for f in fov])
            brain = (mri > 0) | (cons > 0)
            div = float((fov != cons[None]).float().mean(0)[brain].mean()) if n_samp > 1 else 0.0
            dice, iou = overlap(cons, mri)
            dsoft, _ = overlap(soft, mri)
            c, m = (cons.cpu().numpy(), mri.cpu().numpy())
            msd = float(np.nanmean([surface_distance(c == k, m == k) for k in range(2, 8)]))
            leak = float(((c >= 2) & (c <= 7) & (m == 0)).sum()) * 8 / 1000
            rows.append(dict(key=r.key, split=split, site=r.source, label_corrected=int(r.corrected_label), setting=name, samples=n_samp, steps=steps, secs=secs, diversity=div, msd_mm=msd, braak_outside_ml=leak, stage_cnn=int((cum.mean(0) > 0.5).sum()), **{f'dice_{k}': dice[k] for k in dice}, **{f'iou_{k}': iou[k] for k in iou}, **{f'softdice_{k}': dsoft[k] for k in dsoft}))
        print(f'[{n}/{len(sel)}] {r.key}: ' + ' | '.join((f"{x['setting']} {x['stage_cnn']}" for x in rows[-len(SETTINGS[split]):])), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(guarded(RES / f'phase2_{split}.csv'), index=False)
    if (RES / 'phase2_val.csv').exists() and (RES / 'phase2_test.csv').exists():
        summarise()

def m3(g, lab):
    y, p = (g[lab].values.astype(int), g.stage_cnn.values.astype(int))
    return f"{np.mean(p == y) * 100:.1f} / {np.mean(G4[p] == G4[y]) * 100:.1f} / {f1_score(y, p, average='macro', zero_division=0):.2f}"

def summarise():
    v = pd.read_csv(RES / 'phase2_val.csv')
    t = pd.read_csv(RES / 'phase2_test.csv')
    braak = lambda g, p='dice': g[[f'{p}_{k}' for k in range(2, 8)]].mean(axis=1).mean()
    md = ['# DFM Phase 2: trained flow-matching model vs the current D3PM model', '', "Staging = frozen benchmark CNN (epoch " + str(bench_cnn_epoch()) + ", chosen by the pre-declared validation rule); 7-stage acc % / 4-class acc % / macro-F1 against the reference labels (site 2: the site's own rater). Time = sampling only, per scan.", '', '## Validation (25 scans), all settings', '', '| setting | sec / scan | Braak Dice (majority) | Braak Dice (prob. avg) | Braak IoU | cereb GM Dice | surface dist. (mm) | Braak outside brain (median mL) | diversity | CNN staging |', '|---|---|---|---|---|---|---|---|---|---|']
    for name in dict.fromkeys(v.setting):
        g = v[v.setting == name]
        md.append(f"| {name} | {g.secs.mean():.2f} | {braak(g):.3f} | {braak(g, 'softdice'):.3f} | {braak(g, 'iou'):.3f} | {g.dice_8.mean():.3f} | {g.msd_mm.mean():.2f} | {g.braak_outside_ml.median():.0f} | {g.diversity.mean() * 100:.1f}% | {m3(g, 'label_corrected')} |")
    md += ['', '## Pre-declared settings: validation / test / validation + test', '', '| setting | split | Braak Dice | Braak IoU | cereb GM Dice | surface dist. (mm) | CNN staging |', '|---|---|---|---|---|---|---|']
    both = pd.concat([v, t])
    for name in ('d3pm_K8_s25', 'dfm_K8_s4'):
        for part, g in (('val', v), ('test', t), ('val+test', both)):
            g = g[g.setting == name]
            md.append(f"| {name} | {part} | {braak(g):.3f} | {braak(g, 'iou'):.3f} | {g.dice_8.mean():.3f} | {g.msd_mm.mean():.2f} | {m3(g, 'label_corrected')} |")
    (RES / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
if __name__ == '__main__':
    main()
