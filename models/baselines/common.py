import os
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / 'data/mriless/anatomy_2mm_expert'
BOUT = REPO / 'data/baselines'
CROPS = BOUT / 'crops_2mm'
PRED = BOUT / 'predictions'
CLASSES = ['outside', 'brain_other', 'braak1', 'braak2', 'braak3', 'braak4', 'braak5', 'braak6', 'cereb_gm', 'off_target']
K = len(CLASSES)
CROP = (96, 112, 96)
FOV = 128
VOXEL_MM = 2.0
AFFINE = np.diag([VOXEL_MM, VOXEL_MM, VOXEL_MM, 1.0])

def guarded(path):
    p = Path(path).resolve()
    if not str(p).startswith(str(BOUT.resolve()) + os.sep):
        raise PermissionError(f'refusing to write outside {BOUT}: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def manifest():
    return pd.read_csv(os.environ.get('BASELINE_MANIFEST') or CROPS / 'manifest.csv')

def case_paths(case):
    return (CROPS / 'images' / f'{case}_pet.nii.gz', CROPS / 'labels' / f'{case}_lab.nii.gz')

def load_case(case):
    p, l = case_paths(case)
    return (np.asarray(nib.load(p).dataobj, np.float32), np.asarray(nib.load(l).dataobj, np.uint8))

def save_nifti(arr, path):
    nib.Nifti1Image(arr, AFFINE).to_filename(str(guarded(path)))

def center_of(row):
    return torch.tensor([row.cx, row.cy, row.cz], dtype=torch.float32)

def paste(crop, center):
    crop = torch.as_tensor(crop)
    full = torch.zeros((FOV,) * 3, dtype=torch.uint8, device=crop.device)
    dst, src = ([], [])
    for c, n in zip(torch.as_tensor(center).tolist(), CROP):
        lo = int(round(c - 0.5)) - (n // 2 - 1)
        a, b = (max(lo, 0), min(lo + n, FOV))
        dst.append(slice(a, b))
        src.append(slice(a - lo, b - lo))
    full[tuple(dst)] = crop[tuple(src)].to(torch.uint8)
    return full

def save_maps(method, key, crops, center):
    crops = torch.as_tensor(np.asarray(crops))
    if crops.dim() == 3:
        crops = crops[None]
    fov = torch.stack([paste(c, center) for c in crops])
    cons = torch.mode(fov, 0).values
    f = guarded(PRED / method / f'{key}.npz')
    np.savez_compressed(f, samples=fov.cpu().numpy(), consensus=cons.cpu().numpy())
    return f
