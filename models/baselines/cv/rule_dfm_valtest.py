import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from models.baselines.common import BOUT, PRED, guarded
from models.baselines.cv.rule_expert_cv import job
from models.braak_mriless.common import REPO, load_folds, load_real
from models.braak_seg3d.synth_vs_real_features import find_seg
DST = BOUT / 'cv_results' / 'staging'
REF = BOUT / 'cv_results' / 'reference'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    k = a.fold
    folds = load_folds()
    ev = folds[folds[f'role_f{k}'].isin(['val', 'test'])]
    real = load_real().set_index('key')
    ref = pd.read_csv(REF / f'dfm_cv__valcal_f{k}.csv')
    fac = {(r.role, r.key): float(r.factor) for r in ref.itertuples()}
    jobs, roles = ([], {})
    for r in ev.itertuples():
        role = getattr(r, f'role_f{k}')
        roles[r.key] = role
        d = PRED / (f'dfm_cv_f{k}' + ('_val' if role == 'val' else ''))
        jobs.append(dict(key=r.key, fold=k, site=r.site, label=int(r.label), pet=real.at[r.key, 'suvr_pet_file'], seg=find_seg(real.at[r.key, 'mri_file']), map=d / f'{r.key}.npz', factor=fac[role, r.key], rule='v2'))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs, chunksize=2))
    out = pd.DataFrame(rows)
    out.insert(3, 'role', out.key.map(roles))
    out.to_csv(guarded(DST / f'cpu_f{k}' / 'dfm_cv__rule_per_scan.csv'), index=False)
    print(f"dfm_cv rule, fold {k}: {len(out)} scans ({(out.role == 'val').sum()} val + {(out.role == 'test').sum()} test), 7-stage {np.mean(out.pred == out.label) * 100:.1f}% against the corrected labels", flush=True)
if __name__ == '__main__':
    main()
