import os
import sys
import time
import types
from pathlib import Path
import numpy as np
import pandas as pd
REPO = Path(__file__).resolve().parents[3]
DATA = REPO / 'data/mriless/anatomy_2mm_expert'
LABEL_TABLE = REPO / 'data/roi_masks_expert_2mm_tissue/precompute_real_expert.csv'
RUNS = REPO / 'data/baselines/registration'
PARCELS = RUNS / 'parcels'
TMP = REPO / '.cache/tmp/registration'
SMOKE_VAL = [k for k in os.environ.get('SMOKE_VAL_KEYS', '').split(',') if k]
FOV = 128
N_CLASSES = 10
A1 = np.array([[-1.0, 0, 0, 128], [0, 1.0, 0, -128], [0, 0, 1.0, -128], [0, 0, 0, 1]])
A2 = A1 @ np.array([[2.0, 0, 0, 0.5], [0, 2.0, 0, 0.5], [0, 0, 2.0, 0.5], [0, 0, 0, 1]])

def common():
    if 'models.baselines.common' in sys.modules:
        return sys.modules['models.baselines.common']
    stub = 'torch' not in sys.modules
    if stub:
        try:
            import torch
            stub = False
        except ImportError:
            sys.modules['torch'] = types.ModuleType('torch')
    try:
        from models.baselines import common as c
    finally:
        if stub:
            del sys.modules['torch']
    return c

def guarded(path):
    return common().guarded(path)

def setup_env(threads):
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(int(threads))
    TMP.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(TMP)
    import tempfile
    tempfile.tempdir = str(TMP)

def manifest():
    m = pd.read_csv(os.environ.get('BASELINE_REAL_MANIFEST') or DATA / 'real_manifest.csv')
    fold = os.environ.get('BASELINE_FOLD', '')
    if fold:
        from models.braak_mriless.common import FOLDS_CSV
        roles = pd.read_csv(FOLDS_CSV).set_index('key')[f'role_f{int(fold)}']
        m = m.assign(split=m.key.map(roles))
        if m.split.isna().any():
            raise KeyError(f'no fold-{fold} role for {m.key[m.split.isna()].tolist()}')
    return m

def require_fold(name):
    if '_cv' in name and (not os.environ.get('BASELINE_FOLD', '')):
        raise SystemExit(f"{name} is a cross-validation method: set BASELINE_FOLD=<k> so that only fold k's train scans are used")
_ALLOW_TEST = False

def allow_test():
    global _ALLOW_TEST
    _ALLOW_TEST = True

def check_split(keys, allowed=('train', 'val')):
    if _ALLOW_TEST and 'test' not in allowed:
        allowed = (*allowed, 'test')
    m = manifest().set_index('key')
    bad = [k for k in keys if m.loc[k, 'split'] not in allowed]
    if bad:
        raise PermissionError(f'refusing to read scans outside splits {allowed}: {bad}')
    return m

def train_keys(n=None):
    m = manifest()
    keys = m.loc[m.split == 'train', 'key'].tolist()
    if n is None or n >= len(keys):
        return keys
    idx = np.unique(np.round(np.linspace(0, len(keys) - 1, n)).astype(int))
    return [keys[i] for i in idx]

def normalise(pet):
    pet = np.asarray(pet, np.float32)
    flat = pet.reshape(-1)
    thr = 0.2 * np.quantile(flat[::5], 0.99)
    sel = flat[flat > thr]
    med = float(np.partition(sel, (sel.size - 1) // 2)[(sel.size - 1) // 2]) if sel.size else 1.0
    return np.clip(pet / max(med, 1e-06), 0, 8).astype(np.float32)

def load_pet(key):
    m = check_split([key])
    arr = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    return normalise(arr[int(m.loc[key, 'real_index'])])

def load_lab(key, allowed=('train', 'val')):
    m = check_split([key], allowed)
    arr = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    return np.asarray(arr[int(m.loc[key, 'real_index'])], np.uint8)

def find_seg(mri_file):
    d = os.path.dirname(str(mri_file))
    for name in ('PET2MR_aparc+aseg.nii.gz', 'aparc+aseg.nii.gz'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return ''

def load_aparc(key):
    import nibabel as nib
    check_split([key], allowed=('train',))
    tab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    tab['key'] = tab.subject_id + '_' + tab.scan_identifier
    path = find_seg(tab.set_index('key').loc[key, 'mri_file'])
    img = nib.load(path)
    if img.shape[:3] != (256, 256, 256) or nib.aff2axcodes(img.affine) != ('L', 'A', 'S'):
        raise ValueError(f'{key}: aparc+aseg is not 256^3 LAS: {img.shape} {nib.aff2axcodes(img.affine)}')
    return np.asarray(img.dataobj).astype(np.int32)

def to_ants(arr, aff=A2):
    import ants
    lps = np.diag([-1.0, -1.0, 1.0, 1.0]) @ aff
    sp = np.linalg.norm(lps[:3, :3], axis=0)
    return ants.from_numpy(np.ascontiguousarray(arr, dtype=np.float32), origin=tuple((float(v) for v in lps[:3, 3])), spacing=tuple((float(v) for v in sp)), direction=lps[:3, :3] / sp)

def write_nifti(arr, path, aff=A2, dtype=np.float32):
    import nibabel as nib
    img = nib.Nifti1Image(np.asarray(arr).astype(dtype), aff)
    img.set_data_dtype(dtype)
    p = guarded(path)
    nib.save(img, str(p))
    return p

def read_nifti(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).dataobj)

class Timer:

    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return round(time.time() - self.t0, 1)
