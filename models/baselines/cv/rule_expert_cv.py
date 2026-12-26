import argparse
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from models.baselines.common import BOUT, PRED, guarded
from models.baselines.cv.mrifree_reference import factors, factors_val, val_dir
from models.braak_mriless.common import REPO, load_folds, load_real
from models.braak_mriless.rule_on_anatomy import rule_stage
from models.braak_seg3d import hotspot_rule as H
from models.braak_seg3d.synth_vs_real_features import find_seg
DST = BOUT / 'cv_results' / 'staging'

def job(j):
    img = nib.load(j['pet'])
    vox = np.asarray(img.header.get_zooms()[:3], float)
    pet = np.asarray(img.dataobj, dtype=np.float32) * np.float32(j['factor'])
    if j['map'] is None:
        seg = np.asarray(nib.load(j['seg']).dataobj).astype(np.int32)
        L = H.label_scan(pet, seg, vox, H.stage_map())
    else:
        c = np.load(j['map'])['consensus'].repeat(2, 0).repeat(2, 1).repeat(2, 2)
        L = rule_stage(pet, c, vox)
    return dict(key=j['key'], fold=j['fold'], site=j['site'], label=j['label'], pred=int(L['stage']), **{f'H{k + 1}': float(h) for k, h in enumerate(L['H'])})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--refcal', default='oof', choices=['oof', 'val'], help="val (opt-in): reference calibrated on each fold's validation scans (mrifree_reference.factors_val); only folds with <prefix>_f<k>_val maps; output <source>__rule_valcal_per_scan.csv")
    a = ap.parse_args()
    folds = load_folds()
    real = load_real().set_index('key')
    if a.source == 'mri':
        fac = None
    elif a.refcal == 'oof':
        fac = factors(a.source)
    else:
        fac = {}
        for k in range(5):
            if val_dir(a.source, k).exists():
                fac.update(factors_val(a.source, k))
    jobs = []
    for r in folds.itertuples():
        if fac is not None and r.key not in fac:
            continue
        mp = None
        if a.source != 'mri':
            d = PRED / (f'{a.source}_f{r.test_fold}' if not a.source.endswith('_csfout') else f'{a.source[:-7]}_f{r.test_fold}_csfout')
            mp = d / f'{r.key}.npz'
        jobs.append(dict(key=r.key, fold=r.test_fold, site=r.site, label=int(r.label), pet=real.at[r.key, 'suvr_pet_file'], seg=find_seg(real.at[r.key, 'mri_file']), map=mp, factor=1.0 if fac is None else float(fac[r.key])))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs, chunksize=2))
    out = pd.DataFrame(rows)
    tag = '_valcal' if a.refcal == 'val' else ''
    out.to_csv(guarded(DST / f'{a.source}__rule{tag}_per_scan.csv'), index=False)
    print(f'{a.source}: {len(out)} scans, 7-stage agreement {np.mean(out.pred == out.label) * 100:.1f}%', flush=True)
if __name__ == '__main__':
    main()
