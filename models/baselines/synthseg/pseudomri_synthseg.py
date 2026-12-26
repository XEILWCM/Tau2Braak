import argparse
import time
import nibabel as nib
import pandas as pd
from models.baselines.synthseg import sscommon as S
from models.baselines.synthseg.pix2pix3d import predict
from models.baselines.synthseg.synthseg_pet import keys_from

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='pix2pix3d run name')
    ap.add_argument('--method', default='pseudomri_synthseg_smoke')
    ap.add_argument('--keys', default='smoke')
    ap.add_argument('--allow-test', action='store_true', help='final evaluation only')
    ap.add_argument('--csf', choices=['aseg', 'outside'], default='aseg')
    ap.add_argument('--csf-variant', action='store_true', help='also write <method>_csfout: SynthSeg CSF 24 -> outside before the mapping')
    ap.add_argument('--ngf', type=int, default=64)
    ap.add_argument('--no-test-dropout', action='store_true')
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    S.require_fold(a.method)
    S.require_fold(a.run)
    keys = keys_from(a.keys, a.allow_test)
    run = S.OUT / 'runs' / a.method
    t = time.time()
    t1s = predict(a.run, keys, a.ngf, not a.no_test_dropout)
    t_gen = time.time() - t
    segs = [run / 'seg' / f'{k}_synthseg.nii.gz' for k in keys]
    sec, _ = S.run_synthseg(t1s, segs, threads=a.threads, qc=run / 'qc', vol=run / 'vol')
    print(f'pseudo-T1 for {len(keys)} scans: {t_gen:.0f} s; SynthSeg: {sec:.0f} s', flush=True)
    m = S.manifest().set_index('key')
    rows = []
    for k, s in zip(keys, segs):
        seg = S.to_grid(nib.load(str(s)), S.A1)
        lab = S.classes_2mm(seg, csf=a.csf)
        S.save_prediction(a.method, k, lab)
        if a.csf_variant:
            S.save_prediction(a.method + '_csfout', k, S.classes_2mm(seg, csf='outside'))
        row = dict(key=k, split=m.loc[k, 'split'], generator_seconds_per_scan=round(t_gen / len(keys), 1), synthseg_seconds_per_scan=round(sec / len(keys), 1), **{f'ml_{c}': round(float((lab == i).sum()) * 8 / 1000, 1) for i, c in enumerate(S.CLASSES)})
        if m.loc[k, 'split'] != 'test':
            row.update(S.dice_row(lab, S.real_lab(k)))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(S.guarded(run / 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))
if __name__ == '__main__':
    main()
