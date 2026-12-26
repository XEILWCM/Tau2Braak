import argparse
import json
import os
from pathlib import Path
import pandas as pd
from models.baselines.common import BOUT, CLASSES, REPO, case_paths, guarded, manifest
NNU = BOUT / 'nnunet'
ENV = {'nnUNet_raw': str(NNU / 'nnUNet_raw'), 'nnUNet_preprocessed': str(NNU / 'nnUNet_preprocessed'), 'nnUNet_results': str(NNU / 'nnUNet_results'), 'TORCH_HOME': str(REPO / '.cache/torch'), 'XDG_CACHE_HOME': str(REPO / '.cache'), 'TORCHINDUCTOR_CACHE_DIR': str(REPO / '.cache/torchinductor'), 'TRITON_CACHE_DIR': str(REPO / '.cache/triton'), 'MPLCONFIGDIR': str(REPO / '.cache/matplotlib'), 'TMPDIR': str(REPO / '.cache/tmp')}
DATASETS = {990: 'Dataset990_TauAnatomySmoke', 501: 'Dataset501_TauAnatomy'}
DATASETS.update({510 + k: f'Dataset{510 + k}_TauAnatomyCVf{k}' for k in range(5)})
SMOKE_REAL, SMOKE_SYN = (8, 4)

def set_env():
    os.environ.update(ENV)
    Path(ENV['TMPDIR']).mkdir(parents=True, exist_ok=True)
    bin_dir = str(REPO / 'envs/baselines/bin')
    if bin_dir not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = bin_dir + os.pathsep + os.environ.get('PATH', '')

def check_fold_manifest(dataset_id):
    if 510 <= dataset_id <= 514:
        fold_dir = f'data/cv/fold{dataset_id - 510}/'
        got = os.environ.get('BASELINE_MANIFEST', '')
        if not (got.endswith(fold_dir + 'crops_manifest.csv') or got.endswith(fold_dir + 'crops_manifest_real.csv')):
            raise SystemExit(f'dataset {dataset_id} needs BASELINE_MANIFEST=<repo>/{fold_dir}crops_manifest[_real].csv')

def train_cases(dataset_id):
    check_fold_manifest(dataset_id)
    man = manifest()
    tr = man[man.split == 'train']
    real, syn = (tr[tr.kind == 'real'], tr[tr.kind == 'syn'])
    assert set(tr.kind) <= {'real', 'syn'} and (not (man[man.kind == 'syn'].split != 'train').any())
    if dataset_id == 990:
        real, syn = (real.head(SMOKE_REAL), syn.head(SMOKE_SYN))
    return (real, syn)

def link(src, dst, overwrite):
    src, dst = (Path(src).resolve(), Path(dst))
    guarded(dst.parent / '.probe')
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return
        if not (overwrite and dst.is_symlink()):
            raise FileExistsError(f'{dst} exists and points elsewhere (use --overwrite to relink)')
        dst.unlink()
    assert src.is_file(), src
    os.symlink(src, dst)

def build(dataset_id, real_repeat, overwrite):
    name = DATASETS[dataset_id]
    root = NNU / 'nnUNet_raw' / name
    real, syn = train_cases(dataset_id)
    rows = []
    for r in real.itertuples():
        rows += [dict(id=f'{r.case}_r{k}', case=r.case, key=r.key, kind='real', repeat=k) for k in range(real_repeat)]
    for r in syn.itertuples():
        rows.append(dict(id=r.case, case=r.case, key=r.key, kind='syn', repeat=0))
    ids = pd.DataFrame(rows)
    assert ids.id.is_unique
    stale = {p.name for p in (root / 'imagesTr').glob('*.nii.gz')} - {f'{i}_0000.nii.gz' for i in ids.id}
    if stale:
        if not overwrite:
            raise FileExistsError(f'{root} holds {len(stale)} ids that are not in this build (use --overwrite)')
        for f in stale:
            for p in (root / 'imagesTr' / f, root / 'labelsTr' / f.replace('_0000.nii.gz', '.nii.gz')):
                if p.is_symlink():
                    p.unlink()
    for r in ids.itertuples():
        pet, lab = case_paths(r.case)
        link(pet, root / 'imagesTr' / f'{r.id}_0000.nii.gz', overwrite)
        link(lab, root / 'labelsTr' / f'{r.id}.nii.gz', overwrite)
    n_real, n_syn = (int((ids.kind == 'real').sum()), int((ids.kind == 'syn').sum()))
    dataset_json = {'channel_names': {'0': 'PET'}, 'labels': {'background': 0, **{CLASSES[k]: k for k in range(1, len(CLASSES))}}, 'numTraining': len(ids), 'file_ending': '.nii.gz', 'name': name, 'description': f"[18F]MK-6240 tau PET (96x112x96 crop at 2 mm, divided by its median head intensity) -> 10-class anatomy (0 outside, 1 other brain, 2-7 Braak I-VI, 8 cerebellar grey matter, 9 off-target). Training split only: {len(real)} real scans x {real_repeat} ids + {len(syn)} synthetic scans (models/baselines/nnunet/prepare.py). Train with fold 'all' only.", 'real_repeat': real_repeat, 'n_real_scans': len(real), 'n_syn_scans': len(syn), 'n_real_ids': n_real, 'n_syn_ids': n_syn}
    with open(guarded(root / 'dataset.json'), 'w') as f:
        json.dump(dataset_json, f, indent=2)
    ids.to_csv(guarded(root / 'ids.csv'), index=False)
    print(f'{name}: {len(ids)} ids = {len(real)} real x {real_repeat} + {len(syn)} synthetic ({n_real / len(ids):.1%} real per uniformly drawn case) -> {root}', flush=True)
    return root

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--real_repeat', type=int, default=3, help='ids per real train scan (default 3, ~28%% real)')
    ap.add_argument('--datasets', type=int, nargs='+', default=[990, 501], choices=sorted(DATASETS))
    ap.add_argument('--overwrite', action='store_true', help='relink / drop our own stale symlinks')
    a = ap.parse_args()
    assert a.real_repeat >= 1
    for d in a.datasets:
        build(d, a.real_repeat, a.overwrite)
    for k in ('nnUNet_preprocessed', 'nnUNet_results'):
        guarded(Path(ENV[k]) / '.probe')
if __name__ == '__main__':
    main()
