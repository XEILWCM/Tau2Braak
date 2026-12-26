import sys
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from models.baselines.common import BOUT, PRED, guarded
from models.braak_mriless.common import REPO, load_folds, load_real
from models.braak_mriless.suvr_reference import reference_value, up2
DEV = torch.device('cuda')
DST = BOUT / 'cv_results' / 'reference'

def pred_dir(prefix, k):
    return PRED / (f'{prefix}_f{k}' if not prefix.endswith('_csfout') else f'{prefix[:-7]}_f{k}_csfout')

def compute(prefix):
    folds = load_folds()
    real = load_real().set_index('key')
    rows = []
    for r in folds.itertuples():
        f = pred_dir(prefix, r.test_fold) / f'{r.key}.npz'
        if not f.exists():
            raise FileNotFoundError(f"{prefix}: {f} missing; the reference needs every fold's predictions")
        pet = torch.from_numpy(np.asarray(nib.load(real.at[r.key, 'suvr_pet_file']).dataobj, np.float32)).to(DEV)
        samples = up2(torch.from_numpy(np.load(f)['samples']).to(DEV))
        rows.append(dict(key=r.key, fold=r.test_fold, site=r.site, S=reference_value(pet, samples)))
    df = pd.DataFrame(rows).set_index('key')
    df['factor'] = np.nan
    df['ref_failed'] = df.S.isna()
    for k in range(5):
        train = folds.key[folds[f'role_f{k}'] == 'train']
        c = df.loc[train].groupby('site').S.median()
        test = df.fold == k
        df.loc[test, 'factor'] = df.loc[test, 'site'].map(c) / df.loc[test, 'S']
        tr = df.loc[train]
        fb = (tr.site.map(c) / tr.S).groupby(tr.site).median()
        miss = test & df.factor.isna()
        df.loc[miss, 'factor'] = df.loc[miss, 'site'].map(fb)
    df.reset_index().to_csv(guarded(DST / f'{prefix}.csv'), index=False)
    return df

def factors(prefix):
    f = DST / f'{prefix}.csv'
    df = pd.read_csv(f).set_index('key') if f.exists() else compute(prefix)
    return df.factor.to_dict()

def val_dir(prefix, k):
    return PRED / f'{prefix}_f{k}_val'

def compute_val(prefix, k):
    folds = load_folds()
    real = load_real().set_index('key')
    rows = []
    for role, sel, d in (('val', folds[folds[f'role_f{k}'] == 'val'], val_dir(prefix, k)), ('test', folds[folds.test_fold == k], pred_dir(prefix, k))):
        for r in sel.itertuples():
            f = d / f'{r.key}.npz'
            if not f.exists():
                raise FileNotFoundError(f'{prefix}: {f} missing')
            pet = torch.from_numpy(np.asarray(nib.load(real.at[r.key, 'suvr_pet_file']).dataobj, np.float32)).to(DEV)
            samples = up2(torch.from_numpy(np.load(f)['samples']).to(DEV))
            rows.append(dict(key=r.key, fold=k, role=role, site=r.site, S=reference_value(pet, samples)))
    df = pd.DataFrame(rows)
    v = df[df.role == 'val']
    c = v.groupby('site').S.median()
    fb = (v.site.map(c) / v.S).groupby(v.site).median()
    df['factor'] = df.site.map(c) / df.S
    df['ref_failed'] = df.S.isna()
    miss = df.factor.isna()
    df.loc[miss, 'factor'] = df.loc[miss, 'site'].map(fb)
    df.to_csv(guarded(DST / f'{prefix}__valcal_f{k}.csv'), index=False)
    return df

def factors_val(prefix, k):
    f = DST / f'{prefix}__valcal_f{k}.csv'
    df = pd.read_csv(f) if f.exists() else compute_val(prefix, k)
    return df[df.role == 'test'].set_index('key').factor.to_dict()
if __name__ == '__main__':
    for p in sys.argv[1:]:
        d = compute(p)
        print(p, 'factor median', round(float(d.factor.median()), 4), 'IQR', [round(float(q), 4) for q in d.factor.quantile([0.25, 0.75])], flush=True)
