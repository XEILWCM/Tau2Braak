import argparse
import json
import nibabel as nib
import numpy as np
import pandas as pd
from models.baselines.common import BOUT, DATA, guarded
from models.baselines.staging_rule import published_cutoffs as PC
from models.braak_mriless.common import REPO, load_folds
PARC = BOUT / 'registration' / 'parcels'
REF = BOUT / 'cv_results' / 'reference'
PREFIX = 'template_synthmorph_cv'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    a = ap.parse_args()
    k = a.fold
    folds = load_folds()
    ev = folds[folds[f'role_f{k}'].isin(['val', 'test'])].assign(role=lambda d: d[f'role_f{k}']).reset_index(drop=True)
    pet2 = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    idx = pd.read_csv(DATA / 'real_manifest.csv').set_index('key').real_index
    ref = pd.read_csv(REF / f'{PREFIX}__valcal_f{k}.csv')
    fac = {(r.role, r.key): float(r.factor) for r in ref.itertuples()}
    cal = json.loads((BOUT / 'cv_results' / 'staging' / f'cpu_f{k}' / 'cutoffs_refit.json').read_text())['refit']
    rows = []
    for r in ev.itertuples():
        parc = np.asarray(nib.load(PARC / f"{PREFIX}_f{k}{('_val' if r.role == 'val' else '')}" / f'{r.key}.nii.gz').dataobj)
        means = PC.roi_means(np.asarray(pet2[idx[r.key]], np.float32) * np.float32(fac[r.role, r.key]), parc.astype(np.int32))
        rows.append(dict(key=r.key, fold=k, site=r.site, role=r.role, label=int(r.label), published=PC.stage(means, PC.PUBLISHED)[0], refit=PC.stage(means, cal)[0]))
    out = pd.DataFrame(rows)
    for col, name in (('published', 'tpl__cutoffs'), ('refit', 'tpl__cutoffs_refit')):
        d = out[['key', 'fold', 'site', 'role']].assign(pred=out[col].astype(int))
        d.to_csv(guarded(BOUT / 'cv_results' / 'staging' / f'cpu_f{k}' / f'{name}_per_scan.csv'), index=False)
        print(f'{name}, fold {k}: {len(d)} scans, 7-stage {np.mean(d.pred == out.label) * 100:.1f}%', flush=True)
if __name__ == '__main__':
    main()
