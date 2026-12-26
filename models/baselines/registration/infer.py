import argparse
import json
import os
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
from models.baselines.registration import regutils as R
FS_HOME = os.environ.get('FREESURFER_HOME', '/usr/local/freesurfer/8.2.0')

def fs_run(args, threads):
    env = dict(os.environ, FREESURFER_HOME=FS_HOME, CUDA_VISIBLE_DEVICES='', TMPDIR=str(R.TMP), XDG_CACHE_HOME=str(R.REPO / '.cache'), OMP_NUM_THREADS=str(threads), TF_CPP_MIN_LOG_LEVEL='2')
    cmd = f'source {FS_HOME}/SetUpFreeSurfer.sh >/dev/null 2>&1; ' + ' '.join(args)
    p = subprocess.run(['bash', '-c', cmd], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'{args[0]} failed ({p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}')
    return p.stdout

def load_atlases(tdir):
    import nibabel as nib
    at = dict(c10=np.asarray(nib.load(str(tdir / 'atlas_classes10.nii.gz')).dataobj).astype(np.float32))
    if (tdir / 'atlas_dk.nii.gz').exists():
        at['dk'] = np.asarray(nib.load(str(tdir / 'atlas_dk.nii.gz')).dataobj).astype(np.float32)
    return at

def pull_ants(a, tdir, template, pet, atlases, work, key):
    import ants
    import nibabel as nib
    kw = dict(type_of_transform=a.transform, aff_metric=a.aff_metric, syn_metric=a.syn_metric, syn_sampling=a.syn_sampling, reg_iterations=tuple(a.reg_iterations))
    m = R.to_ants(pet)
    if a.mask_mm > 0:
        from scipy.ndimage import binary_dilation
        brain = binary_dilation(atlases['c10'] > 0, iterations=max(int(round(a.mask_mm / 2.0)), 1))
        kw.update(mask=R.to_ants(brain.astype(np.float32)), mask_all_stages=True)
    t = time.time()
    r = ants.registration(fixed=template, moving=m, outprefix=str(work / f'{key}_'), random_seed=a.seed, **kw)
    t_reg = time.time() - t
    corr = float(np.corrcoef(template.numpy().ravel(), r['warpedmovout'].numpy().ravel())[0, 1])
    inv = dict(transformlist=r['invtransforms'], whichtoinvert=[True, False])
    if a.pullback == 'prob':
        prob = np.asarray(nib.load(str(tdir / 'atlas_classes10_prob.nii.gz')).dataobj, np.float32)
        pulled = [ants.apply_transforms(m, R.to_ants(prob[..., c]), interpolator='linear', **inv).numpy() for c in range(R.N_CLASSES)]
        c10 = np.argmax(np.stack(pulled), 0).astype(np.uint8)
    else:
        c10 = np.rint(ants.apply_transforms(m, R.to_ants(atlases['c10']), interpolator='genericLabel', **inv).numpy()).astype(np.uint8)
    dk = None
    if 'dk' in atlases:
        dk = np.rint(ants.apply_transforms(m, R.to_ants(atlases['dk']), interpolator='genericLabel', **inv).numpy()).astype(np.int16)
    return (c10, dk, dict(t_register=round(t_reg, 1), corr_template=round(corr, 4)))

def pull_synthmorph(a, tdir, pet, atlases, work, key):
    import nibabel as nib
    d = work / key
    d.mkdir(parents=True, exist_ok=True)
    fixed = R.write_nifti(pet, d / 'pet.nii.gz')
    t = time.time()
    fs_run(['mri_synthmorph', 'register', '-m', a.sm_model, '-j', str(a.threads), '-r', str(a.sm_reg), '-t', str(d / 'trans.nii.gz'), '-o', str(d / 'template_moved.nii.gz'), str(tdir / 'template.nii.gz'), str(fixed)], a.threads)
    t_reg = time.time() - t
    pairs = [str(tdir / 'atlas_classes10.nii.gz'), str(d / 'c10.nii.gz')]
    if 'dk' in atlases:
        pairs += [str(tdir / 'atlas_dk.nii.gz'), str(d / 'dk.nii.gz')]
    fs_run(['mri_synthmorph', 'apply', '-m', 'nearest', '-t', 'float32', str(d / 'trans.nii.gz')] + pairs, a.threads)
    out = {}
    for name in ('c10', 'dk'):
        if not (d / f'{name}.nii.gz').exists():
            continue
        img = nib.load(str(d / f'{name}.nii.gz'))
        if img.shape[:3] != (R.FOV,) * 3 or not np.allclose(img.affine, R.A2, atol=0.001):
            raise ValueError(f'SynthMorph output geometry differs: {img.shape} {img.affine}')
        out[name] = np.rint(np.asarray(img.dataobj, np.float32))
    moved = np.asarray(nib.load(str(d / 'template_moved.nii.gz')).dataobj, np.float32)
    corr = float(np.corrcoef(moved.ravel(), pet.ravel())[0, 1])
    return (out['c10'].astype(np.uint8), out['dk'].astype(np.int16) if 'dk' in out else None, dict(t_register=round(t_reg, 1), corr_template=round(corr, 4)))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--template', required=True, help='name under data/baselines/registration/templates/')
    ap.add_argument('--method', required=True, help='prediction folder name, e.g. template_ants_smoke')
    ap.add_argument('--keys', default='smoke', help='smoke | all-val | all | comma-separated keys')
    ap.add_argument('--allow-test', action='store_true', help='final evaluation only')
    ap.add_argument('--engine', choices=['ants', 'synthmorph'], default='ants')
    ap.add_argument('--pullback', choices=['label', 'prob'], default='label')
    ap.add_argument('--transform', default='SyN')
    ap.add_argument('--aff-metric', default='mattes')
    ap.add_argument('--syn-metric', default='mattes')
    ap.add_argument('--syn-sampling', type=int, default=32)
    ap.add_argument('--reg-iterations', type=int, nargs='+', default=[40, 20, 0])
    ap.add_argument('--mask-mm', type=float, default=0.0, help='ants: metric mask = template-space atlas brain grown by this many mm (0 = whole image)')
    ap.add_argument('--sm-model', default='joint', help='SynthMorph model: joint | deform | affine')
    ap.add_argument('--sm-reg', type=float, default=0.5, help='SynthMorph regularisation lambda (0, 1)')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--keep-work', action='store_true')
    a = ap.parse_args()
    R.require_fold(a.method)
    R.setup_env(a.threads)
    import ants
    c = R.common()
    tdir = R.RUNS / 'templates' / a.template
    man = R.manifest()
    if a.keys == 'smoke':
        keys = R.SMOKE_VAL
        if not keys:
            raise SystemExit('--keys smoke needs SMOKE_VAL_KEYS=<comma-separated val keys>; or pass all-val, all or explicit keys')
    elif a.keys == 'all-val':
        keys = man.loc[man.split == 'val', 'key'].tolist()
    elif a.keys == 'all':
        keys = man.loc[man.split.isin(['val', 'test'] if a.allow_test else ['val']), 'key'].tolist()
    else:
        keys = a.keys.split(',')
    if a.allow_test:
        R.allow_test()
    R.check_split(keys, allowed=('train', 'val', 'test') if a.allow_test else ('train', 'val'))
    run = R.RUNS / 'runs' / a.method
    work = R.guarded(run / 'work' / 'x').parent
    template = ants.image_read(str(tdir / 'template.nii.gz'))
    atlases = load_atlases(tdir)
    json.dump(dict(vars(a), template_dir=str(tdir), keys=keys), open(R.guarded(run / 'settings.json'), 'w'), indent=1)
    rows = []
    for key in keys:
        t0 = time.time()
        pet = R.load_pet(key)
        if a.engine == 'ants':
            c10, dk, info = pull_ants(a, tdir, template, pet, atlases, work, key)
        else:
            c10, dk, info = pull_synthmorph(a, tdir, pet, atlases, work, key)
        f = c.guarded(c.PRED / a.method / f'{key}.npz')
        np.savez_compressed(f, samples=c10[None].astype(np.uint8), consensus=c10.astype(np.uint8))
        if dk is not None:
            import nibabel as nib
            img = nib.Nifti1Image(dk.astype(np.int16), R.A2)
            img.set_data_dtype(np.int16)
            nib.save(img, str(c.guarded(R.PARCELS / a.method / f'{key}.nii.gz')))
        row = dict(key=key, engine=a.engine, seconds=round(time.time() - t0, 1), **info, **{f'ml_{k}': round(float((c10 == k).sum()) * 8 / 1000, 1) for k in range(R.N_CLASSES)}, dk_labels=int(len(np.unique(dk))) if dk is not None else 0)
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(R.guarded(run / 'timing.csv'), index=False)
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    print('written', c.PRED / a.method, flush=True)
if __name__ == '__main__':
    main()
