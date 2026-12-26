import argparse
import nibabel as nib
import numpy as np
import pandas as pd
from models.baselines.registration import regutils as R
from models.baselines.synthseg import sscommon as S

def keys_from(arg, allow_test=False):
    if allow_test:
        R.allow_test()
    m = S.manifest()
    if arg == 'smoke':
        keys = S.SMOKE_VAL
        if not keys:
            raise SystemExit('--keys smoke needs SMOKE_VAL_KEYS=<comma-separated val keys>; or pass all-val, all or explicit keys')
    elif arg == 'all-val':
        keys = m.loc[m.split == 'val', 'key'].tolist()
    elif arg == 'all':
        keys = m.loc[m.split.isin(['val', 'test'] if allow_test else ['val']), 'key'].tolist()
    else:
        keys = arg.split(',')
    S.check_split(keys, allowed=('train', 'val', 'test') if allow_test else ('train', 'val'))
    return keys

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', default='synthseg_pet_smoke')
    ap.add_argument('--keys', default='smoke')
    ap.add_argument('--allow-test', action='store_true', help='final evaluation only')
    ap.add_argument('--csf', choices=['aseg', 'outside'], default='aseg')
    ap.add_argument('--csf-variant', action='store_true', help='also write <method>_csfout: SynthSeg CSF 24 -> outside before the mapping')
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    S.require_fold(a.method)
    keys = keys_from(a.keys, a.allow_test)
    run = S.OUT / 'runs' / a.method
    m = S.manifest().set_index('key')
    pet_all = np.load(S.DATA / 'real_pet.npy', mmap_mode='r')
    inputs, segs = ([], [])
    for k in keys:
        pet = S.normalise(pet_all[int(m.loc[k, 'real_index'])])
        inputs.append(S.write_nifti(pet, run / 'input' / f'{k}_pet.nii.gz'))
        segs.append(run / 'seg' / f'{k}_synthseg.nii.gz')
    sec, _ = S.run_synthseg(inputs, segs, threads=a.threads, qc=run / 'qc', vol=run / 'vol')
    print(f'SynthSeg on {len(keys)} PETs: {sec:.0f} s ({sec / len(keys):.0f} s per scan incl. model loading)', flush=True)
    rows = []
    for k, s in zip(keys, segs):
        seg = S.to_grid(nib.load(str(s)), S.A1)
        lab = S.classes_2mm(seg, csf=a.csf)
        S.save_prediction(a.method, k, lab)
        if a.csf_variant:
            S.save_prediction(a.method + '_csfout', k, S.classes_2mm(seg, csf='outside'))
        row = dict(key=k, split=m.loc[k, 'split'], synthseg_seconds_per_scan=round(sec / len(keys), 1), **{f'ml_{c}': round(float((lab == i).sum()) * 8 / 1000, 1) for i, c in enumerate(S.CLASSES)})
        if m.loc[k, 'split'] != 'test':
            row.update(S.dice_row(lab, S.real_lab(k)))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(S.guarded(run / 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))
if __name__ == '__main__':
    main()
