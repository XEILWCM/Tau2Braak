import argparse
import subprocess
import nibabel as nib
import numpy as np
from models.baselines.common import CROP, K, case_paths, center_of, guarded, manifest, save_maps
from models.baselines.nnunet.prepare import DATASETS, NNU, check_fold_manifest, link, set_env

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', required=True, help='output name: data/baselines/predictions/<method>/')
    ap.add_argument('--dataset', type=int, default=501, choices=sorted(DATASETS))
    ap.add_argument('--trainer', default='nnUNetTrainer')
    ap.add_argument('--plans', default='nnUNetPlans')
    ap.add_argument('--configuration', default='3d_fullres')
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--limit', type=int, default=None, help='first N real scans of the split (manifest order)')
    ap.add_argument('--allow_test', action='store_true', help='required for --split test')
    ap.add_argument('--skip_predict', action='store_true', help='only convert existing nnU-Net outputs')
    a = ap.parse_args()
    if a.split == 'test' and (not a.allow_test):
        raise SystemExit('test scans are predicted only with --allow_test, once development is frozen')
    check_fold_manifest(a.dataset)
    set_env()
    man = manifest()
    rows = man[(man.kind == 'real') & (man.split == a.split)]
    rows = rows.head(a.limit) if a.limit else rows
    work = NNU / 'inference' / a.method / a.split
    inp, out = (work / 'input', work / 'output')
    want = {f'{r.case}_0000.nii.gz' for r in rows.itertuples()}
    for p in inp.glob('*.nii.gz') if inp.exists() else []:
        if p.name not in want and p.is_symlink():
            p.unlink()
    for r in rows.itertuples():
        link(case_paths(r.case)[0], inp / f'{r.case}_0000.nii.gz', overwrite=False)
    if not a.skip_predict:
        guarded(out / '.probe')
        cmd = ['nnUNetv2_predict', '-i', str(inp), '-o', str(out), '-d', str(a.dataset), '-c', a.configuration, '-f', 'all', '-tr', a.trainer, '-p', a.plans]
        print(' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    for r in rows.itertuples():
        crop = np.asarray(nib.load(out / f'{r.case}.nii.gz').dataobj)
        assert crop.shape == CROP and crop.min() >= 0 and (crop.max() < K), (r.case, crop.shape, crop.max())
        f = save_maps(a.method, r.key, crop.astype(np.uint8), center_of(r))
        print(r.key, 'classes', np.bincount(crop.ravel().astype(np.int64), minlength=K).tolist(), '->', f, flush=True)
if __name__ == '__main__':
    main()
