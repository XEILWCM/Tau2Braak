import argparse
import json
import shutil
import time
import nibabel as nib
import numpy as np
import pandas as pd
from models.baselines.registration import regutils as R
from models.baselines.registration.infer import fs_run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', required=True)
    ap.add_argument('--keys', required=True, help='comma-separated scan keys')
    ap.add_argument('--allow-test', action='store_true', help='final evaluation only')
    ap.add_argument('--atlases', type=int, default=5)
    ap.add_argument('--sm-model', default='joint')
    ap.add_argument('--sm-reg', type=float, default=0.5)
    ap.add_argument('--threads', type=int, default=12)
    a = ap.parse_args()
    R.require_fold(a.method)
    R.setup_env(a.threads)
    c = R.common()
    keys = a.keys.split(',')
    if a.allow_test:
        R.allow_test()
    R.check_split(keys, allowed=('train', 'val', 'test') if a.allow_test else ('train', 'val'))
    atlas_keys = R.train_keys(a.atlases)
    run = R.RUNS / 'runs' / a.method
    work = R.guarded(run / 'work' / 'x').parent
    adir = work / 'atlases'
    adir.mkdir(parents=True, exist_ok=True)
    for k in atlas_keys:
        R.write_nifti(R.load_pet(k), adir / f'{k}_pet.nii.gz')
        R.write_nifti(R.load_lab(k).astype(np.float32), adir / f'{k}_c10.nii.gz')
    json.dump(dict(vars(a), atlases_used=atlas_keys, keys=keys), open(R.guarded(run / 'settings.json'), 'w'), indent=1)
    rows = []
    for key in keys:
        f = c.guarded(c.PRED / a.method / f'{key}.npz')
        if f.exists():
            continue
        t0 = time.time()
        d = work / key
        d.mkdir(parents=True, exist_ok=True)
        fixed = R.write_nifti(R.load_pet(key), d / 'pet.nii.gz')
        maps = []
        for ak in atlas_keys:
            fs_run(['mri_synthmorph', 'register', '-m', a.sm_model, '-j', str(a.threads), '-r', str(a.sm_reg), '-t', str(d / f'{ak}_trans.nii.gz'), '-o', str(d / f'{ak}_moved.nii.gz'), str(adir / f'{ak}_pet.nii.gz'), str(fixed)], a.threads)
            fs_run(['mri_synthmorph', 'apply', '-m', 'nearest', '-t', 'float32', str(d / f'{ak}_trans.nii.gz'), str(adir / f'{ak}_c10.nii.gz'), str(d / f'{ak}_c10.nii.gz')], a.threads)
            img = nib.load(str(d / f'{ak}_c10.nii.gz'))
            if img.shape[:3] != (R.FOV,) * 3 or not np.allclose(img.affine, R.A2, atol=0.001):
                raise ValueError(f'SynthMorph output geometry differs: {img.shape} {img.affine}')
            maps.append(np.rint(np.asarray(img.dataobj, np.float32)).astype(np.uint8))
        s = np.stack(maps)
        votes = np.stack([(s == k).sum(0) for k in range(R.N_CLASSES)])
        np.savez_compressed(f, samples=s, consensus=votes.argmax(0).astype(np.uint8))
        rows.append(dict(key=key, seconds=round(time.time() - t0, 1), n_atlases=len(atlas_keys)))
        print(rows[-1], flush=True)
        shutil.rmtree(d, ignore_errors=True)
    if rows:
        pd.DataFrame(rows).to_csv(R.guarded(run / 'timing.csv'), index=False)
    shutil.rmtree(work, ignore_errors=True)
    print('written', c.PRED / a.method, flush=True)
if __name__ == '__main__':
    main()
