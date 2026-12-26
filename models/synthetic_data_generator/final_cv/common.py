import os
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from models.braak_mriless.common import load_real
from models.braak_seg3d import hotspot_rule as H
from models.braak_seg3d.synth_vs_real_features import find_seg
REPO = H.REPO
OUT_ROOT = REPO / 'data/synthetic_final_cv'
FIELDS = OUT_ROOT / 'fields'
FOLDS = REPO / 'data/cv/folds_v2.csv'
EXPERT_MASKS = REPO / 'data/roi_masks_expert_2mm_tissue/masks.csv'
QC_MASKS = REPO / 'data/roi_masks_unified_2mm_tissue/masks.csv'
OLD_FIELDS = REPO / 'data/synthetic_expert_transplant/fields'
HUB = os.environ.get('SYNTAUGEN_HUB', '')
N_FOLDS = 5
PER_STAGE = 200
SITES = ('site1', 'site2')

def guarded(path):
    p = Path(path).resolve()
    if not str(p).startswith(str(OUT_ROOT.resolve()) + os.sep):
        raise PermissionError(f'refusing to write outside {OUT_ROOT}: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def save_nii(arr, ref_img, path, dtype):
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(dtype)
    p = guarded(path)
    nib.save(nib.Nifti1Image(np.asfortranarray(np.asarray(arr).astype(dtype)), ref_img.affine, hdr), str(p))
    return str(p)

def brain_geometry(seg_path):
    seg = np.asarray(nib.load(seg_path).dataobj) > 0
    return (float(seg.sum()) / 1000, [float(x) for x in ndi.center_of_mass(seg)])

def load_scans():
    df = pd.read_csv(FOLDS)
    real = load_real().set_index('key')
    expert = pd.read_csv(EXPERT_MASKS).set_index('key')
    qc = pd.read_csv(QC_MASKS).set_index('key')
    df['subject_id'] = df.subject_id.astype(str)
    df['label'] = df.label.astype(int)
    df['pet'] = real.loc[df.key, 'suvr_pet_file'].values
    df['mri'] = real.loc[df.key, 'mri_file'].values
    df['brain_mask'] = real.loc[df.key, 'brain_mask_file'].values
    df['seg'] = [find_seg(m) for m in df.mri]
    df['expert_map'] = expert.loc[df.key, 'stage_map'].values
    df['qc_map'] = qc.loc[df.key, 'stage_map'].values
    geo = OUT_ROOT / 'geometry.csv'
    if geo.exists():
        g = pd.read_csv(geo).set_index('key')
        df['vol'] = g.loc[df.key, 'vol'].values
        df['centre'] = [[float(x) for x in str(c).split(';')] for c in g.loc[df.key, 'centre']]
    return df

def write_geometry(df, workers=32):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        geo = list(ex.map(brain_geometry, df.seg))
    out = pd.DataFrame(dict(key=df.key, vol=[g[0] for g in geo], centre=[';'.join((f'{x:.3f}' for x in g[1])) for g in geo]))
    out.to_csv(guarded(OUT_ROOT / 'geometry.csv'), index=False)
    return out

def train_scans(df, fold):
    return df[df[f'role_f{fold}'] == 'train'].reset_index(drop=True)

def hub_of(df, fold):
    tr = train_scans(df, fold)
    if HUB in set(tr.key):
        return HUB
    g = tr[tr.site == 'site1']
    return str(g.key.iloc[int(np.argmin(np.abs(g.vol - g.vol.median())))])

def field_file(hub, key, kind):
    p = FIELDS / hub / f'{kind}_{key}.npy'
    if p.exists():
        return p
    if hub == HUB and (OLD_FIELDS / f'{kind}_{key}.npy').exists():
        return OLD_FIELDS / f'{kind}_{key}.npy'
    raise FileNotFoundError(f'no field {kind} for {key} -> hub {hub}')

def input_files(df):
    files = set(df.pet) | set(df.seg) | set(df.expert_map) | set(df.qc_map)
    files |= {str(p) for p in OLD_FIELDS.glob('*.npy')}
    return sorted((str(f) for f in files if f))

def snapshot(df, path):
    rows = [dict(path=f, size=os.stat(f).st_size, mtime_ns=os.stat(f).st_mtime_ns) for f in input_files(df)]
    out = pd.DataFrame(rows)
    out.to_csv(guarded(path), index=False)
    return out

def verify(df, before_path, after_path):
    a = pd.read_csv(before_path)
    b = snapshot(df, after_path)
    m = a.merge(b, on='path', how='outer', suffixes=('_b', '_a'), indicator=True)
    return m[(m['_merge'] != 'both') | (m.size_b != m.size_a) | (m.mtime_ns_b != m.mtime_ns_a)]
