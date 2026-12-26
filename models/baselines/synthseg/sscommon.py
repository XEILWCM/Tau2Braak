import os
import subprocess
import time
from pathlib import Path
import nibabel as nib
import numpy as np
from models.baselines.registration.regutils import A1, A2, REPO, check_split, manifest, normalise, require_fold
FS_HOME = os.environ.get('FREESURFER_HOME', '/usr/local/freesurfer/8.2.0')
OUT = REPO / 'data/baselines/synthseg'
TMP = REPO / '.cache/tmp/synthseg'
LABEL_TABLE = REPO / 'data/roi_masks_expert_2mm_tissue/precompute_real_expert.csv'
DATA = REPO / 'data/mriless/anatomy_2mm_expert'
SMOKE_VAL = [k for k in os.environ.get('SMOKE_VAL_KEYS', '').split(',') if k]
AMYGDALA = (18, 54)
CLASSES = ['outside', 'brain_other', 'braak1', 'braak2', 'braak3', 'braak4', 'braak5', 'braak6', 'cereb_gm', 'off_target']

def guarded(path):
    from models.baselines.common import guarded as g
    return g(path)

def run_synthseg(inputs, outputs, threads=16, parc=True, robust=True, cpu=True, qc=None, vol=None, keepgeom=False):
    TMP.mkdir(parents=True, exist_ok=True)
    stamp = f'{os.getpid()}_{time.time_ns()}'
    fin, fout = (TMP / f'in_{stamp}.txt', TMP / f'out_{stamp}.txt')
    fin.write_text('\n'.join((str(p) for p in inputs)) + '\n')
    fout.write_text('\n'.join((str(guarded(p)) for p in outputs)) + '\n')
    args = ['mri_synthseg', '--i', str(fin), '--o', str(fout), '--threads', str(threads)]
    args += ['--parc'] if parc else []
    args += ['--robust'] if robust else []
    args += ['--cpu'] if cpu else []
    args += ['--keepgeom'] if keepgeom else []
    lists = [fin, fout]
    for flag, folder in (('--qc', qc), ('--vol', vol)):
        if folder:
            fl = TMP / f'{flag[2:]}_{stamp}.txt'
            fl.write_text('\n'.join((str(guarded(Path(folder) / (Path(o).name.split('.nii')[0] + '.csv'))) for o in outputs)) + '\n')
            args += [flag, str(fl)]
            lists.append(fl)
    env = dict(os.environ, FREESURFER_HOME=FS_HOME, TMPDIR=str(TMP), XDG_CACHE_HOME=str(REPO / '.cache'), TF_CPP_MIN_LOG_LEVEL='2', TF_FORCE_GPU_ALLOW_GROWTH='true')
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    t = time.time()
    p = subprocess.run(['bash', '-c', f'source {FS_HOME}/SetUpFreeSurfer.sh >/dev/null 2>&1; ' + ' '.join(args)], env=env, capture_output=True, text=True)
    sec = time.time() - t
    for fl in lists:
        fl.unlink()
    if p.returncode != 0:
        raise RuntimeError(f'mri_synthseg failed ({p.returncode}):\n{p.stdout[-4000:]}\n{p.stderr[-4000:]}')
    return (sec, p.stdout)

def to_grid(seg_img, affine, shape=(256, 256, 256)):
    v2v = np.linalg.inv(seg_img.affine) @ affine
    data = np.asarray(seg_img.dataobj)
    lin, off = (v2v[:3, :3], v2v[:3, 3])
    if np.allclose(lin, np.eye(3), atol=0.0001) and np.allclose(off, np.round(off), atol=0.001):
        out = np.zeros(shape, data.dtype)
        o = np.round(off).astype(int)
        src = [slice(max(o[d], 0), min(o[d] + shape[d], data.shape[d])) for d in range(3)]
        dst = [slice(s.start - o[d], s.stop - o[d]) for d, s in enumerate(src)]
        out[tuple(dst)] = data[tuple(src)]
        return out
    from scipy.ndimage import map_coordinates
    idx = np.indices(shape, dtype=np.float32).reshape(3, -1)
    src = lin @ idx + off[:, None]
    return map_coordinates(data, src, order=0, mode='constant', cval=0).reshape(shape).astype(data.dtype)

def region_map():
    from models.braak_seg3d import hotspot_rule as H
    smap = dict(H.stage_map())
    smap.update({a: 3 for a in AMYGDALA})
    return smap

def classes_2mm(seg_1mm, csf='aseg'):
    from models.braak_mriless.anatomy_data import class_map, pool_labels
    from models.synthetic_data_generator.topology_rule.roi_masks import unified_stage_map
    seg = np.ascontiguousarray(seg_1mm, dtype=np.int32)
    if csf == 'outside':
        seg = np.where(seg == 24, 0, seg)
    braak = unified_stage_map(seg, np.ones(3), region_map())
    return pool_labels(class_map(seg, braak))

def dice(a, b, k):
    x, y = (a == k, b == k)
    s = int(x.sum()) + int(y.sum())
    return round(2 * float((x & y).sum()) / s, 3) if s else float('nan')

def dice_row(pred, truth):
    return {f'dice_{CLASSES[k]}': dice(pred, truth, k) for k in range(1, 10)}

def real_lab(key, allowed=('train', 'val')):
    m = check_split([key], allowed).loc[key]
    return np.asarray(np.load(DATA / 'real_lab.npy', mmap_mode='r')[int(m.real_index)], np.uint8)

def save_prediction(method, key, lab):
    from models.baselines.common import PRED
    f = guarded(PRED / method / f'{key}.npz')
    lab = np.asarray(lab, np.uint8)
    np.savez_compressed(f, samples=lab[None], consensus=lab)
    return f

def write_nifti(arr, path, aff=A2, dtype=np.float32):
    img = nib.Nifti1Image(np.asarray(arr).astype(dtype), aff)
    img.set_data_dtype(dtype)
    p = guarded(path)
    nib.save(img, str(p))
    return p

def label_table():
    import pandas as pd
    tab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    tab['key'] = tab.subject_id + '_' + tab.scan_identifier
    return tab.set_index('key')

def find_seg(mri_file):
    d = os.path.dirname(str(mri_file))
    for name in ('PET2MR_aparc+aseg.nii.gz', 'aparc+aseg.nii.gz'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return ''

def t1_2mm(key):
    check_split([key], allowed=('train',))
    img = nib.load(label_table().loc[key, 'mri_file'])
    if img.shape[:3] != (256, 256, 256) or nib.aff2axcodes(img.affine) != ('L', 'A', 'S'):
        raise ValueError(f'{key}: T1 is not 256^3 LAS')
    t1 = np.asarray(img.dataobj, np.float32)
    return t1.reshape(128, 2, 128, 2, 128, 2).mean(axis=(1, 3, 5))
Path(TMP).mkdir(parents=True, exist_ok=True)
