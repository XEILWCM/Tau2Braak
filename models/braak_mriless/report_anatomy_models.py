import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from models.braak_mriless.common import G4, OUT, REPO, bench_cnn_epoch
RUNS = REPO / 'models' / 'mriless_runs'
DATA = OUT / 'anatomy_2mm'
PARTS = (('val', ['val']), ('test', ['test']), ('val+test', ['val', 'test']))
NAMES = {2: 'B-I', 3: 'B-II', 4: 'B-III', 5: 'B-IV', 6: 'B-V', 7: 'B-VI', 8: 'cereb GM'}

def arms():
    out = {'diffusion': dict(run='anatomy_d3pm_2mm_v2', ckpt='iter015000', K=8, cerref='')}
    for name, run, K, tag in (('segmentation', 'anatomy_seg_2mm', 1, 'seg'), ('GAN', 'anatomy_gan_2mm', 8, 'gan')):
        evs = sorted((RUNS / run).glob(f'eval_iter*_K{K}_train-val-test.csv'))
        if evs:
            out[name] = dict(run=run, ckpt=evs[-1].name.split('_')[1], K=K, cerref=f'_{tag}')
    for a in out.values():
        a['eval'] = RUNS / a['run'] / f"eval_{a['ckpt']}_K{a['K']}_train-val-test.csv"
        a['maps'] = OUT / 'predictions' / f"{a['run']}_{a['ckpt']}"
        a['cerref'] = OUT / 'suvr_reference' / f"eval_cerref{a['cerref']}.csv"
    return out

def m3(g, col):
    y, p = (g.label.values.astype(int), g[col].values.astype(int))
    return f"{np.mean(p == y):.0%} / {np.mean(G4[p] == G4[y]):.0%} / {f1_score(y, p, average='macro', zero_division=0):.2f}"

def surface_distance(a, b):
    if not a.any() or not b.any():
        return np.nan
    sa, sb = (a & ~ndi.binary_erosion(a), b & ~ndi.binary_erosion(b))
    da, db = (ndi.distance_transform_edt(~sa, sampling=2.0), ndi.distance_transform_edt(~sb, sampling=2.0))
    return float(np.concatenate([db[sa], da[sb]]).mean())

def map_stats(a, man, real_lab):
    rows = []
    for r in man[man.split.isin(['val', 'test'])].itertuples():
        z = np.load(a['maps'] / f'{r.key}.npz')
        cons, mri = (z['consensus'], np.asarray(real_lab[r.real_index]))
        msd = np.nanmean([surface_distance(cons == k, mri == k) for k in range(2, 8)])
        s = z['samples']
        brain = (mri > 0) | (cons > 0)
        dis = float((s != cons[None]).mean(0)[brain].mean()) if len(s) > 1 else np.nan
        rows.append(dict(key=r.key, msd=msd, disagreement=dis))
    return pd.DataFrame(rows)

def main():
    warnings.filterwarnings('ignore')
    A = arms()
    man = pd.read_csv(DATA / 'real_manifest.csv')
    real_lab = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    ev = {n: pd.read_csv(a['eval']) for n, a in A.items()}
    ms = {n: map_stats(a, man, real_lab) for n, a in A.items()}
    md = ['# Diffusion vs segmentation vs GAN for PET -> anatomy', '', 'Same AnatomyUNet, data, augmentation, loss and schedule; checkpoint chosen on val one-shot anatomy Dice. ' + '; '.join((f"**{n}**: {a['run']} {a['ckpt']}, {a['K']} map(s)" for n, a in A.items())) + '.', '']
    md += ['## Anatomy (consensus vs the MRI anatomy, 2 mm)', '', '| model | split | ' + ' | '.join(NAMES.values()) + ' | mean B-I..VI | surface distance B-I..VI (mm) | Braak outside brain (median mL) |', '|---|---|' + '---|' * (len(NAMES) + 3)]
    for n, d in ev.items():
        for part, sp in PARTS[:2]:
            g = d[d.split.isin(sp)]
            msd = ms[n].set_index('key').loc[g.key, 'msd'].mean()
            md.append(f'| {n} | {part} | ' + ' | '.join((f"{g[f'dice_{k}'].mean():.3f}" for k in NAMES)) + f" | {g[[f'dice_{k}' for k in range(2, 8)]].mean(axis=1).mean():.3f} | {msd:.2f} | {g.braak_outside_brain_ml.median():.0f} |")
    md += ['', '## Uncertainty: do the samples disagree more where the anatomy is worse? (held-out scans)', '', '| model | mean share of samples disagreeing (brain) | Spearman(disagreement, 1 - Braak Dice) | Spearman(disagreement, surface distance) |', '|---|---|---|---|']
    for n, d in ev.items():
        s = ms[n]
        if s.disagreement.isna().all():
            md.append(f'| {n} | - (one deterministic map) | - | - |')
            continue
        g = d.set_index('key').loc[s.key]
        err = 1 - g[[f'dice_{k}' for k in range(2, 8)]].mean(axis=1).values
        md.append(f'| {n} | {s.disagreement.mean():.3f} | {spearmanr(s.disagreement, err)[0]:+.2f} | {spearmanr(s.disagreement, s.msd)[0]:+.2f} |')
    md += ['', '## MRI-free staging, SUVR files', '', '| model | pipeline | val | test | val+test |', '|---|---|---|---|---|']
    ref = ev['diffusion']
    ep = bench_cnn_epoch()
    md.append(f'| (reference) | MRI + PET CNN, epoch {ep} | ' + ' | '.join((m3(ref[ref.split.isin(sp)], 'stage_mri') for _, sp in PARTS)) + ' |')
    for n, d in ev.items():
        md.append(f'| {n} | MRI-free CNN, epoch {ep} | ' + ' | '.join((m3(d[d.split.isin(sp)], 'stage_mriless') for _, sp in PARTS)) + ' |')
        md.append(f'| {n} | MRI-free rule | ' + ' | '.join((m3(d[d.split.isin(sp)], 'stage_rule_consensus') for _, sp in PARTS)) + ' |')
    md += ['', '## MRI-free staging, SUVR from the predicted cerebellum (eroded reference)', '', '| model | pipeline / measure | val | test | val+test |', '|---|---|---|---|---|']
    for n, a in A.items():
        if not a['cerref'].exists():
            continue
        c = pd.read_csv(a['cerref'])
        err = lambda sp: c[c.split.isin(sp)].cerref_factor.sub(1).abs()
        md.append(f'| {n} | scale error, median (max) | ' + ' | '.join((f'{err(sp).median():.1%} ({err(sp).max():.1%})' for _, sp in PARTS)) + ' |')
        md.append(f'| {n} | MRI-free CNN, epoch {ep} | ' + ' | '.join((m3(c[c.split.isin(sp)], 'stage_mriless_cerref') for _, sp in PARTS)) + ' |')
        md.append(f'| {n} | MRI-free rule | ' + ' | '.join((m3(c[c.split.isin(sp)], 'stage_rule_consensus_cerref') for _, sp in PARTS)) + ' |')
    (OUT / 'anatomy_models').mkdir(exist_ok=True)
    (OUT / 'anatomy_models' / 'report.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
if __name__ == '__main__':
    main()
