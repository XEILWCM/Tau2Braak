import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'data/review_tests/rule_vote'
RESX = ROOT / 'data/baselines/cv_results/external'
REF = ROOT / 'data/baselines/cv_results/reference'

def job(j):
    import nibabel as nib
    from models.braak_mriless.rule_on_anatomy import rule_stage
    img = nib.load(j['pet'])
    vox = np.asarray(img.header.get_zooms()[:3], float)
    pet = np.asarray(img.dataobj, np.float32) * np.float32(j['factor'])
    S = np.load(j['map'])['samples']
    st = [int(rule_stage(pet, s.repeat(2, 0).repeat(2, 1).repeat(2, 2), vox)['stage']) for s in S]
    return (j['row'], st)

def run(jobs, n, workers, tag):
    out = np.full((n, 8), -1, dtype=np.int16)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for c, (row, st) in enumerate(ex.map(job, jobs, chunksize=1)):
            out[row, :len(st)] = st
            if (c + 1) % 50 == 0:
                print(f'{tag} {c + 1}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='dfm_cv')
    ap.add_argument('--folds', default='0', help='external fold models, comma list')
    ap.add_argument('--cohorts', default='internal,adni,nacc')
    ap.add_argument('--workers', type=int, default=40)
    ap.add_argument('--split', default='test', choices=['test', 'val'], help="internal rows: each fold's test scans (default) or its validation scans (val maps <src>_f<k>_val, the validation rows of the valcal factor), for choosing fusion weights")
    ap.add_argument('--map-dir', default='', help='internal test maps from <map-dir>/<src>_f<k>/<key>.npz instead of the stored predictions (e.g. data/review_tests/temp_sweep/T1.5); the stored valcal factor is kept')
    ap.add_argument('--tag', default='', help='suffix of the output name, e.g. _T1.5')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from models.baselines.common import PRED
    for src in a.methods.split(','):
        if 'internal' in a.cohorts:
            f = OUT / (f'stages_internal_{src}{a.tag}.npy' if a.split == 'test' else f'stages_internalval_{src}{a.tag}.npy')
            if a.split == 'val' and (not f.exists()):
                from models.braak_mriless.common import load_folds, load_real
                folds = load_folds()
                real = load_real().set_index('key')
                jobs, n = ([], 0)
                for k in range(5):
                    ref = pd.read_csv(REF / f'{src}__valcal_f{k}.csv')
                    fac = {r.key: float(r.factor) for r in ref.itertuples() if r.role == 'val'}
                    for r in folds[folds[f'role_f{k}'] == 'val'].itertuples():
                        vroot = Path(a.map_dir) if a.map_dir else PRED
                        jobs.append(dict(row=n, pet=real.at[r.key, 'suvr_pet_file'], factor=fac[r.key], map=vroot / f'{src}_f{k}_val' / f'{r.key}.npz'))
                        n += 1
                np.save(f, run(jobs, n, a.workers, f'internal val {src}'))
            if a.split == 'test' and (not f.exists()):
                from models.braak_mriless.common import load_folds, load_real
                folds = load_folds()
                tf = np.full(len(folds), -1)
                for k in range(5):
                    tf[(folds[f'role_f{k}'] == 'test').values] = k
                folds = folds.assign(tf=tf)
                folds = folds[folds.tf >= 0].reset_index(drop=True)
                real = load_real().set_index('key')
                fac = {}
                for k in range(5):
                    ref = pd.read_csv(REF / f'{src}__valcal_f{k}.csv')
                    fac.update({r.key: float(r.factor) for r in ref.itertuples() if r.role == 'test'})
                mroot = Path(a.map_dir) if a.map_dir else PRED
                jobs = [dict(row=i, pet=real.at[r.key, 'suvr_pet_file'], factor=fac[r.key], map=mroot / f'{src}_f{r.tf}' / f'{r.key}.npz') for i, r in enumerate(folds.itertuples())]
                np.save(f, run(jobs, len(folds), a.workers, f'internal {src}'))
        from models.external.ext_eval_common import load_ext
        for ds in ('adni', 'nacc'):
            if ds not in a.cohorts:
                continue
            man, _, _ = load_ext(ds)
            man = man.reset_index(drop=True)
            for k in [int(x) for x in a.folds.split(',')]:
                f = OUT / f'stages_{ds}_{src}_f{k}{a.tag}.npy'
                if f.exists():
                    continue
                facs = pd.read_csv(RESX / (ds if k == 0 else f'{ds}_f{k}') / 'reference' / f'{src}.csv').set_index('key').factor
                eroot = Path(a.map_dir) if a.map_dir else PRED
                jobs = [dict(row=i, pet=r.suvr_file, factor=float(facs[r.key]), map=eroot / f'{src}_f{k}_{ds}' / f'{r.key}.npz') for i, r in enumerate(man.itertuples())]
                np.save(f, run(jobs, len(man), a.workers, f'{ds} f{k} {src}'))
    print('done', flush=True)
if __name__ == '__main__':
    main()
