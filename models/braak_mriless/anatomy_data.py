import json
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from models.braak_mriless.common import OUT, guarded, load_real
from models.braak_seg3d import hotspot_rule as H
from models.braak_seg3d.synth_vs_real_features import find_seg
from models.synthetic_data_generator.topology_rule.common import DATA_DIR as TR_DIR, MASK_DIR
CLASSES = ['outside', 'brain_other', 'braak1', 'braak2', 'braak3', 'braak4', 'braak5', 'braak6', 'cereb_gm', 'off_target']
K = len(CLASSES)
CEREB_GM = [8, 47]
OFF = [lab for lab in H.OFF_TARGET if lab not in CEREB_GM]
TIE_BIAS = np.array([0.0, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4, 0.3])
DST = OUT / 'anatomy_2mm'
N_WORKERS = 32

def class_map(seg, braak):
    c = np.zeros(seg.shape, np.uint8)
    c[seg > 0] = 1
    c[np.isin(seg, OFF)] = 9
    c[np.isin(seg, CEREB_GM)] = 8
    b = braak > 0
    c[b] = braak[b] + 1
    return c

def pool_labels(c):
    n = c.shape[0] // 2
    v = c.reshape(n, 2, n, 2, n, 2)
    counts = np.stack([(v == k).sum(axis=(1, 3, 5), dtype=np.uint8) for k in range(K)])
    return (counts + TIE_BIAS[:, None, None, None]).argmax(0).astype(np.uint8)

def pool_pet(p):
    n = p.shape[0] // 2
    return p.reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5)).astype(np.float16)

def _real(r):
    pet = np.asarray(nib.load(r['pet']).dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(r['seg']).dataobj).astype(np.int32)
    braak = np.asarray(nib.load(MASK_DIR / r['key'] / 'braak_stage_map.nii.gz').dataobj).astype(np.uint8)
    assert pet.shape == seg.shape == braak.shape == (256, 256, 256), r['key']
    return (r['key'], pool_pet(pet), pool_labels(class_map(seg, braak)))

def _syn(path):
    pet = np.asarray(nib.load(path).dataobj, dtype=np.float32)
    assert pet.shape == (256, 256, 256), path
    return pool_pet(pet)

def main():
    real = load_real()
    jobs = [dict(key=r.key, pet=r.suvr_pet_file, seg=find_seg(r.mri_file)) for r in real.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = list(ex.map(_real, jobs))
    assert [k for k, _, _ in res] == list(real.key)
    np.save(guarded(DST / 'real_pet.npy'), np.stack([p for _, p, _ in res]))
    lab = np.stack([l for _, _, l in res])
    np.save(guarded(DST / 'real_lab.npy'), lab)
    real[['key', 'subject_id', 'source', 'split', 'braak_label', 'corrected_label', 'suvr_pet_file']].to_csv(guarded(DST / 'real_manifest.csv'), index=True, index_label='real_index')
    idx = pd.read_csv(TR_DIR / 'full_v2' / 'synthetic_master_index.csv')
    pos = {k: i for i, k in enumerate(real.key)}
    idx['real_index'] = idx.canvas_key.str.replace('_stage0', '', regex=False).map(pos)
    assert idx.real_index.notna().all()
    with ProcessPoolExecutor(N_WORKERS) as ex:
        syn = list(ex.map(_syn, idx.synth_pet_path, chunksize=4))
    np.save(guarded(DST / 'syn_pet.npy'), np.stack(syn))
    idx[['sample_id', 'canvas_key', 'real_index', 'new_label', 'source', 'synth_pet_path']].to_csv(guarded(DST / 'syn_manifest.csv'), index=False)
    json.dump({'classes': CLASSES, 'voxel_mm': 2.0, 'fov_vox': 128, 'off_target_labels': OFF, 'cereb_gm_labels': CEREB_GM}, open(guarded(DST / 'classes.json'), 'w'), indent=1)
    frac = np.bincount(lab.ravel(), minlength=K) / lab.size
    print(f'real {len(real)}, synthetic {len(idx)}; class fractions (2 mm, full FOV):', {c: round(float(f), 4) for c, f in zip(CLASSES, frac)})
if __name__ == '__main__':
    main()
