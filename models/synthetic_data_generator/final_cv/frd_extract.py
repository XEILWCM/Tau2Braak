import logging
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'data/synthetic_final_cv' / os.environ.get('FM_OUT', 'metrics')
SETTINGS = dict(binWidth=0.05, resampledPixelSpacing=[2.0, 2.0, 2.0], interpolator='sitkLinear', label=1, geometryTolerance=0.001, minimumROIDimensions=2, minimumROISize=8)
CLASSES = ['firstorder', 'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm']

def extractor():
    from radiomics import featureextractor
    logging.getLogger('radiomics').setLevel(logging.ERROR)
    ex = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    ex.disableAllFeatures()
    for c in CLASSES:
        ex.enableFeatureClassByName(c)
    return ex

def one(job):
    ex = extractor()
    out = {'uid': job['uid']}
    try:
        img = sitk.Cast(sitk.ReadImage(job['pet']), sitk.sitkFloat32)
        seg = sitk.GetArrayFromImage(sitk.ReadImage(job['seg']))
        braak = sitk.GetArrayFromImage(sitk.ReadImage(job['braak']))
        masks = {'brain': seg > 0, **{f'B{k}': braak == k for k in range(1, 7)}}
        for name, m in masks.items():
            mask = sitk.GetImageFromArray(m.astype(np.uint8))
            mask.CopyInformation(img)
            try:
                f = ex.execute(img, mask)
                out.update({f"{name}__{k[len('original_'):]}": float(v) for k, v in f.items() if k.startswith('original_')})
            except Exception as e:
                out[f'{name}__error'] = str(e)[:80]
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'[:200]
    return out

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    jobs = pd.read_csv(OUT / 'frd_jobs.csv').to_dict('records')
    t0 = time.time()
    rows = []
    with Pool(n) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(jobs)} scans ({(time.time() - t0) / 60:.1f} min)', flush=True)
    df = pd.DataFrame(rows)
    df = df[['uid'] + sorted((c for c in df.columns if c != 'uid'))]
    dst = OUT / 'frd_features.csv'
    assert str(dst.resolve()).startswith(str((REPO / 'data/synthetic_final_cv').resolve()))
    df.to_csv(dst, index=False)
    errs = [c for c in df.columns if c.endswith('error')]
    print(f'{len(df)} scans, {len(df.columns) - 1} columns in {(time.time() - t0) / 60:.1f} min; error columns: { {c: int(df[c].notna().sum()) for c in errs}}', flush=True)
if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
