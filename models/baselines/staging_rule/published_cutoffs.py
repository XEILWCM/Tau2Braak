import argparse
import json
import multiprocessing as mp
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
from models.baselines.common import BOUT, DATA, guarded
from models.braak_mriless.common import LABEL_TABLE, eval_labels, load_folds, site_of
from models.braak_seg3d.synth_vs_real_features import find_seg
REPO = Path(__file__).resolve().parents[3]
PUBLISHED = [1.16, 1.23, 1.55, 1.39, 1.56, 1.7]
G4 = np.array([0, 1, 1, 2, 2, 3, 3])
DK = {1: [1006], 2: [1006, 17], 3: [18, 1016, 1007, 1013], 4: [1035, 1009, 1015, 1023, 1008], 5: [1012, 1014, 1030, 1018, 1020, 1019, 1005, 1026, 1002, 1031, 1011, 1025, 1029, 1028, 1027], 6: [1017, 1022, 1024, 1021]}
RIGHT = {17: 53, 18: 54}

def labels_of(k):
    out = []
    for l in DK[k]:
        out += [l, l + 1000] if l >= 1000 else [l, RIGHT[l]]
    return out

def roi_means(suvr, parc):
    return [float(suvr[np.isin(parc, labels_of(k))].mean()) if np.isin(parc, labels_of(k)).any() else np.nan for k in range(1, 7)]

def _mri_job(r):
    suvr = np.asarray(nib.load(r['suvr_pet_file']).dataobj, np.float32)
    parc = np.asarray(nib.load(find_seg(r['mri_file'])).dataobj).astype(np.int32)
    return roi_means(suvr, parc)

def stage(means, cut):
    pos = [m >= c for m, c in zip(means, cut)]
    s = 0
    while s < 6 and pos[s]:
        s += 1
    return (s, any(pos[s:]))

def accuracy(F, y, cut):
    return float(np.mean([stage(m, cut)[0] == t for m, t in zip(F, y)]))

def calibrate(F, y, cut0, grid=np.round(np.arange(0.9, 2.51, 0.01), 2), rounds=10):
    cut = list(cut0)
    for _ in range(rounds):
        changed = False
        for k in range(6):
            scores = np.array([accuracy(F, y, cut[:k] + [g] + cut[k + 1:]) for g in grid])
            best = np.flatnonzero(scores == scores.max())
            g = float(grid[best[len(best) // 2]])
            if g != cut[k]:
                cut[k], changed = (g, True)
        if not changed:
            break
    return cut

def metrics(y, p):
    y, p = (np.asarray(y, int), np.asarray(p, int))
    return dict(n=len(y), acc=round(100 * np.mean(y == p), 1), acc4=round(100 * np.mean(G4[y] == G4[p]), 1), macro_f1=round(f1_score(y, p, average='macro', labels=sorted(set(y)), zero_division=0), 3), qwk=round(cohen_kappa_score(y, p, weights='quadratic'), 3))

def features(rows, regions):
    if regions == 'mri':
        with mp.get_context('spawn').Pool(16) as pool:
            return pool.map(_mri_job, [r._asdict() for r in rows.itertuples()])
    pet2 = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    idx = pd.read_csv(DATA / 'real_manifest.csv').set_index('key').real_index
    out = []
    for r in rows.itertuples():
        parc = np.asarray(nib.load(Path(regions) / f'{r.key}.nii.gz').dataobj).astype(np.int32)
        out.append(roi_means(np.asarray(pet2[idx[r.key]], np.float32), parc))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regions', default='mri')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--cutoffs-from', default='', help='reuse <tag>/cutoffs.json (no train features needed)')
    ap.add_argument('--keys', default='', help='comma-separated subset of the split (smoke tests)')
    ap.add_argument('--fold', type=int, default=None, help='cross-validation fold: refit on its train scans, score its test scans')
    a = ap.parse_args()
    dst = BOUT / 'staging_rule' / a.tag
    tab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    tab['key'] = tab.subject_id + '_' + tab.scan_identifier
    tab['label'] = tab.key.map(eval_labels()).astype(int)
    tab['site'] = site_of(tab.source)
    if a.fold is not None:
        folds = load_folds().set_index('key')
        tab['split'] = tab.key.map(folds[f'role_f{a.fold}'])
        if a.split == 'test' and (not a.cutoffs_from):
            tr = tab[tab.split == 'train'].reset_index(drop=True)
            Ftr = features(tr, a.regions)
            ok = [i for i, m in enumerate(Ftr) if not np.isnan(m).any()]
            cal = calibrate([Ftr[i] for i in ok], tr.label.values[ok], PUBLISHED)
            json.dump(dict(published=PUBLISHED, calibrated=cal, calibrated_on=f'fold {a.fold} train', n_train=len(ok), train_acc_published=accuracy([Ftr[i] for i in ok], tr.label.values[ok], PUBLISHED), train_acc_calibrated=accuracy([Ftr[i] for i in ok], tr.label.values[ok], cal)), open(guarded(dst / 'cutoffs.json'), 'w'), indent=1)
            a.cutoffs_from = a.tag
    cfile = dst / 'cutoffs.json'
    if a.cutoffs_from:
        cfile = BOUT / 'staging_rule' / a.cutoffs_from / 'cutoffs.json'
    elif a.split == 'val':
        tr = tab[tab.split == 'train'].reset_index(drop=True)
        Ftr = features(tr, a.regions)
        pd.DataFrame(Ftr, columns=[f'suvr_B{k}' for k in range(1, 7)]).assign(key=tr.key, label=tr.label).to_csv(guarded(dst / 'features_train.csv'), index=False)
        ok = [i for i, m in enumerate(Ftr) if not np.isnan(m).any()]
        cal = calibrate([Ftr[i] for i in ok], tr.label.values[ok], PUBLISHED)
        json.dump(dict(published=PUBLISHED, calibrated=cal, calibrated_on='train', n_train=len(ok), train_acc_published=accuracy([Ftr[i] for i in ok], tr.label.values[ok], PUBLISHED), train_acc_calibrated=accuracy([Ftr[i] for i in ok], tr.label.values[ok], cal)), open(guarded(cfile), 'w'), indent=1)
    cuts = json.load(open(cfile))
    ev = tab[tab.split == a.split].reset_index(drop=True)
    if a.keys:
        ev = ev[ev.key.isin(a.keys.split(','))].reset_index(drop=True)
    Fev = features(ev, a.regions)
    out = pd.DataFrame(Fev, columns=[f'suvr_B{k}' for k in range(1, 7)])
    out.insert(0, 'key', ev.key)
    out.insert(1, 'site', ev.site)
    out.insert(2, 'label', ev.label.astype(int))
    md = [f'# Published MK-6240 cut-off staging ({a.tag}), {a.split}', '', '| cut-offs | scans | n | 7-stage % | 4-class % | macro-F1 | QWK | discordant |', '|---|---|---|---|---|---|---|---|']
    for name in ('published', 'calibrated'):
        st = [stage(m, cuts[name]) for m in Fev]
        out[f'stage_{name}'] = [s for s, _ in st]
        out[f'discordant_{name}'] = [d for _, d in st]
        for scope, m in (('all', np.ones(len(out), bool)), ('site1', out.site.values == 'site1'), ('site2', out.site.values == 'site2')):
            if not m.any():
                continue
            r = metrics(out.label[m], out[f'stage_{name}'][m])
            md.append(f"| {name} | {scope} | {r['n']} | {r['acc']} | {r['acc4']} | {r['macro_f1']} | {r['qwk']} | {int(out[f'discordant_{name}'][m].sum())} |")
    md += ['', f"Cut-offs: published {cuts['published']}; calibrated on train {cuts['calibrated']} (train accuracy {cuts['train_acc_published']:.3f} -> {cuts['train_acc_calibrated']:.3f})"]
    out.to_csv(guarded(dst / f'stages_{a.split}.csv'), index=False)
    open(guarded(dst / f'report_{a.split}.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
if __name__ == '__main__':
    main()
