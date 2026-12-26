from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from models.braak_seg3d.hotspot_rule import stage_map
from models.braak_seg3d.synth_vs_real_features import find_seg
from models.synthetic_data_generator.topology_rule.common import MASK_DIR, guarded, load_real, save_nii
DILATE_MM = 2.0
NEVER_ROI = [7, 8, 46, 47, 16, 10, 11, 12, 13, 26, 28, 49, 50, 51, 52, 58, 60, 4, 5, 14, 15, 43, 44, 72, 31, 63, 30, 62, 85]
N_WORKERS = 16

def unified_stage_map(seg, vox_mm, smap):
    lut = np.zeros(int(seg.max()) + 1, np.uint8)
    for l, k in smap.items():
        if l < len(lut):
            lut[l] = k
    S = lut[seg]
    dist, idx = ndi.distance_transform_edt(S == 0, sampling=vox_mm, return_indices=True)
    grow = (S == 0) & (dist <= DILATE_MM + 1e-06) & (seg > 0) & ~np.isin(seg, NEVER_ROI)
    S[grow] = S[tuple((i[grow] for i in idx))]
    return S

def _job(r):
    ref = nib.load(r['pet'])
    si = nib.load(r['seg'])
    seg = np.ascontiguousarray(np.asarray(si.dataobj).astype(np.int32))
    if seg.shape != ref.shape[:3] or not np.allclose(si.affine, ref.affine, atol=0.001):
        raise ValueError(f"{r['key']}: aparc+aseg does not match the PET grid")
    vox = np.asarray(ref.header.get_zooms()[:3], float)
    vox_ml = float(np.prod(vox)) / 1000.0
    S = unified_stage_map(seg, vox, r['smap'])
    out = MASK_DIR / r['key']
    row = dict(key=r['key'], stage_map=str(save_nii(S, ref, out / 'braak_stage_map.nii.gz', np.uint8)))
    parcel = np.isin(seg, list(r['smap']))
    for k in range(1, 7):
        m = S == k
        row[f'braak{k}'] = str(save_nii(m, ref, out / f'braak{k}.nii.gz', np.uint8))
        row[f'b{k}_ml'] = float(m.sum() * vox_ml)
        row[f'b{k}_parcel_share'] = float((m & parcel).sum() / max(m.sum(), 1))
        row[f'b{k}_wm_share'] = float((m & np.isin(seg, [2, 41, 77])).sum() / max(m.sum(), 1))
        row[f'b{k}_outside_share'] = float((m & (seg == 0)).sum() / max(m.sum(), 1))
        site = np.asarray(nib.load(r[f'roi{k}']).dataobj) > 0.5
        row[f'b{k}_site_ml'] = float(site.sum() * vox_ml)
        row[f'b{k}_site_dice'] = float(2 * (site & m).sum() / max(site.sum() + m.sum(), 1))
    return row

def main():
    real = load_real()
    smap = stage_map()
    jobs = [dict(key=r.key, pet=r.suvr_pet_file, seg=find_seg(r.mri_file), smap=smap, **{f'roi{k}': getattr(r, f'roi_braak{k}') for k in range(1, 7)}) for r in real.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        rows = list(ex.map(_job, jobs, chunksize=2))
    masks = pd.DataFrame(rows)
    masks.to_csv(guarded(MASK_DIR / 'masks.csv'), index=False)
    ds = real.drop(columns='key').copy()
    m = masks.set_index('key').loc[real['key']]
    for k in range(1, 7):
        ds[f'roi_braak{k}_site'] = ds[f'roi_braak{k}']
        ds[f'roi_braak{k}'] = m[f'braak{k}'].values
    ds['braak_stage_map'] = m['stage_map'].values
    ds.to_csv(guarded(MASK_DIR / 'dataset_unified_roi.csv'), index=False)
    pc = ds.copy()
    pc.insert(pc.columns.get_loc('braak_label') + 1, 'braak_label_original', pc['braak_label'])
    pc['braak_label'] = pc['corrected_label']
    pc.to_csv(guarded(MASK_DIR / 'precompute_real_corrected.csv'), index=False)
    src = real.set_index('key').loc[masks['key'], 'source'].values
    summ = masks.assign(source=src).groupby('source')[[f'b{k}_{s}' for k in range(1, 7) for s in ('ml', 'site_ml', 'site_dice', 'wm_share', 'outside_share')]].median()
    print(summ.T.round(3).to_string())
if __name__ == '__main__':
    main()
