import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from models.braak_mriless.common import OUT, guarded
DATA = OUT / 'anatomy_2mm'
RES = OUT / 'suvr_reference'
DEV = torch.device('cuda')
_CROSS = {}

def cross_kernel(device):
    if device not in _CROSS:
        k = torch.zeros((1, 1, 3, 3, 3), device=device)
        k[0, 0, 1, 1, :] = k[0, 0, 1, :, 1] = k[0, 0, :, 1, 1] = 1
        _CROSS[device] = k
    return _CROSS[device]

def up2(a):
    return a.repeat_interleave(2, -3).repeat_interleave(2, -2).repeat_interleave(2, -1)

def erode(mask, n):
    x = mask.float()[None, None]
    for _ in range(n):
        x = (F.conv3d(x, cross_kernel(x.device), padding=1) >= 7).float()
    return x[0, 0].bool()

def inferior_half(mask, si_axis, up_is_positive):
    idx = torch.nonzero(mask)[:, si_axis]
    if not len(idx):
        return mask
    cut = idx.float().median()
    coord = torch.arange(mask.shape[si_axis], device=DEV).view([-1 if a == si_axis else 1 for a in range(3)])
    return mask & (coord < cut if up_is_positive else coord > cut)
STATS = ('mean', 'median', 'p30', 'p40', 'lower80', 'iqm', 'trim10', 'mode')

def hist_mode(v, lo, hi, bins=200, sigma=3.0):
    h = torch.histc(v, bins=bins, min=float(lo), max=float(hi))
    k = torch.arange(-12, 13, device=DEV, dtype=torch.float32)
    h = F.conv1d(h[None, None], torch.exp(-0.5 * (k / sigma) ** 2)[None, None], padding=12)[0, 0]
    return float(lo + (int(h.argmax()) + 0.5) * (hi - lo) / bins)

def stats(v):
    if v.numel() < 50:
        return {k: float('nan') for k in STATS}
    v = v.float()
    q = torch.quantile(v[torch.randperm(len(v), device=DEV)[:200000]] if len(v) > 200000 else v, torch.tensor([0.01, 0.1, 0.25, 0.3, 0.4, 0.5, 0.75, 0.8, 0.9, 0.99], device=DEV))
    band = lambda a, b: float(v[(v >= a) & (v <= b)].mean())
    return dict(mean=float(v.mean()), median=float(q[5]), p30=float(q[3]), p40=float(q[4]), lower80=float(v[v <= q[7]].mean()), iqm=band(q[2], q[6]), trim10=band(q[1], q[8]), mode=hist_mode(v, q[0], q[9]))

def regions(samples, cons, si_axis, up_is_positive):
    P = cons == 8
    votes = (samples == 8).sum(0)
    Q8, Q6 = (votes >= samples.shape[0], votes >= 6)
    out = {'P': P, 'Q8': Q8, 'Q6': Q6, 'P_inferior': inferior_half(P, si_axis, up_is_positive)}
    for n in (1, 2, 3, 4):
        out[f'P_ero{n}'] = erode(P, n)
    for n in (1, 2):
        out[f'Q8_ero{n}'] = erode(Q8, n)
    return out
METHOD = 'pred:persample_ero3:median'

def reference_value(pet, samples, n=3):
    return float(np.median([float(pet[erode(s == 8, n)].mean()) for s in samples]))

def md_table(t, fmt='{:.4f}'):
    cell = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(t.columns) + ' |', '|' + '---|' * len(t.columns)] + ['| ' + ' | '.join((cell(v) for v in row)) + ' |' for row in t.itertuples(index=False)])

def load_pet(path):
    img = nib.load(path)
    codes = nib.aff2axcodes(img.affine)
    si = [i for i, c in enumerate(codes) if c in 'SI'][0]
    return (np.asarray(img.dataobj, dtype=np.float32), si, codes[si] == 'S')

def main():
    ev = pd.read_csv(sys.argv[1])
    pred_dir = Path(sys.argv[2])
    man = pd.read_csv(DATA / 'real_manifest.csv').set_index('key')
    real_lab = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    rows = []
    with ThreadPoolExecutor(6) as ex:
        pets = ex.map(load_pet, [man.at[k, 'suvr_pet_file'] for k in ev.key])
        for (i, r), (pet, si, up) in zip(ev.iterrows(), pets):
            pet = torch.from_numpy(pet).to(DEV)
            z = np.load(pred_dir / f'{r.key}.npz')
            samples = up2(torch.from_numpy(z['samples']).to(DEV))
            cons = up2(torch.from_numpy(z['consensus']).to(DEV))
            true = up2(torch.from_numpy(np.asarray(real_lab[int(man.at[r.key, 'real_index'])])).to(DEV))
            row = dict(key=r.key, split=r.split, site=r.site, label=r.label)
            for n in (2, 3):
                per = [float(pet[erode(s == 8, n)].mean()) for s in samples]
                row[f'pred:persample_ero{n}:median'] = reference_value(pet, samples, n)
                row[f'pred:persample_ero{n}:spread'] = float(np.std(per) / np.mean(per))
            for src, regs in (('pred', regions(samples, cons, si, up)), ('mri', regions(true[None], true, si, up))):
                for rname, m in regs.items():
                    if src == 'mri' and rname.startswith('Q'):
                        continue
                    for sname, val in stats(pet[m]).items():
                        row[f'{src}:{rname}:{sname}'] = val
                    row[f'{src}:{rname}:ml'] = float(m.sum()) / 1000
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f'{len(rows)}/{len(ev)} scans', flush=True)
    d = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(guarded(RES / 'reference_stats.csv'), index=False)
    cands = [c for c in d.columns if c.count(':') == 2 and (not c.endswith((':ml', ':spread')))]
    err_rows = []
    for c in cands:
        f = pd.Series(np.nan, index=d.index)
        for site, g in d.groupby('site'):
            c_site = g.loc[g.split == 'train', c].median()
            f[g.index] = c_site / g[c]
        e = (f - 1).abs()
        row = dict(candidate=c, source=c.split(':')[0])
        for part, sel in (('train', d.split == 'train'), ('val', d.split == 'val'), ('test', d.split == 'test'), ('train_site1', (d.split == 'train') & (d.site == 'site1')), ('train_site2', (d.split == 'train') & (d.site == 'site2'))):
            row[f'{part}_medae'] = e[sel].median()
            row[f'{part}_p90'] = e[sel].quantile(0.9)
            row[f'{part}_max'] = e[sel].max()
        err_rows.append(row)
    t = pd.DataFrame(err_rows).sort_values('train_medae')
    t.to_csv(guarded(RES / 'candidate_errors.csv'), index=False)
    show = ['candidate', 'train_medae', 'train_p90', 'train_max', 'train_site1_medae', 'train_site2_medae', 'val_medae', 'val_max', 'test_medae', 'test_max']
    md = ['# MRI-free SUVR reference: candidate statistics', '', "Error = |c_site / S - 1| (the MRI-free SUVR's scale error vs the SUVR file); c_site from train only.", '', '## Predicted anatomy (MRI-free), best 12 by train median error', '', md_table(t[t.source == 'pred'].head(12)[show]), '', '## Current method (consensus cerebellar GM, mean)', '', md_table(t[t.candidate == 'pred:P:mean'][show]), '', '## MRI anatomy (floor from the region definition), best 6', '', md_table(t[t.source == 'mri'].head(6)[show])]
    (RES / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))
if __name__ == '__main__':
    main()
