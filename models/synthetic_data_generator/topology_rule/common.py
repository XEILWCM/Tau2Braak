import os
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
REPO = Path(__file__).resolve().parents[3]
REAL_CSV = REPO / 'data/master_scans_corrected.csv'
LABEL_CSV = REPO / 'data/master_scans_corrected_relabel_hotspot.csv'
DATA_DIR = REPO / 'data/synthetic_data_topology_rule'
MASK_DIR = REPO / 'data/roi_masks_unified_2mm_tissue'
MASK_DIR_RIM = REPO / 'data/roi_masks_unified_2mm'
ALLOWED_OUTPUT_DIRS = (DATA_DIR, MASK_DIR)
REAL_INPUT_COLS = ['suvr_pet_file', 'mri_file', 'brain_mask_file'] + [f'roi_braak{k}' for k in range(1, 7)]

def guarded(path):
    p = Path(path).resolve()
    if not any((str(p).startswith(str(d.resolve()) + os.sep) for d in ALLOWED_OUTPUT_DIRS)):
        raise PermissionError(f'refusing to write outside the synthetic output folders: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def save_nii(arr, ref_img, path, dtype):
    p = guarded(path)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(dtype)
    nib.save(nib.Nifti1Image(np.asarray(arr).astype(dtype), ref_img.affine, hdr), str(p))
    return p

def load_real(with_labels=True):
    df = pd.read_csv(LABEL_CSV if with_labels else REAL_CSV, dtype={'subject_id': str, 'scan_identifier': str})
    df['key'] = df['subject_id'] + '_' + df['scan_identifier']
    return df

def real_input_files():
    from models.braak_seg3d.synth_vs_real_features import find_seg
    df = load_real(with_labels=False)
    files = set()
    for c in REAL_INPUT_COLS:
        files.update((str(v) for v in df[c].dropna()))
    files.update((find_seg(m) for m in df['mri_file']))
    return sorted((f for f in files if f))

def snapshot_real_files(name):
    rows = []
    for f in real_input_files():
        st = os.stat(f)
        rows.append(dict(path=f, size=st.st_size, mtime_ns=st.st_mtime_ns))
    out = pd.DataFrame(rows)
    out.to_csv(guarded(DATA_DIR / 'integrity' / f'{name}.csv'), index=False)
    return out

def verify_real_files(before_name, after_name):
    a = pd.read_csv(DATA_DIR / 'integrity' / f'{before_name}.csv')
    b = snapshot_real_files(after_name)
    m = a.merge(b, on='path', how='outer', suffixes=('_before', '_after'), indicator=True)
    return m[(m['_merge'] != 'both') | (m['size_before'] != m['size_after']) | (m['mtime_ns_before'] != m['mtime_ns_after'])]
