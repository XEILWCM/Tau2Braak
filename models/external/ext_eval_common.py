import os
from pathlib import Path
import numpy as np
import pandas as pd
from models.baselines.common import BOUT, PRED, guarded
from models.braak_mriless.common import SITE_NAMES, site_of
REPO = Path(__file__).resolve().parents[2]
FOLD = int(os.environ.get('EXT_FOLD', '0'))
RES = BOUT / 'cv_results' / 'external'
REF_INT = BOUT / 'cv_results' / 'reference'
EPOCHS_DIR = BOUT / 'cv_results' / 'staging' / 'epochs'
CNN_RUN = f'cv_cnn_mri_syn_f{FOLD}'
NOANAT_RUN = f'cv_cnn_noanat_syn_f{FOLD}'
PRIOR = dict(cache=REPO / 'data/cv/cnn_cache_v2')
SITE_C = 'site1'

def _best_epoch(stem):
    e = pd.read_csv(EPOCHS_DIR / f'{stem}_best_val_per_scan.csv').epoch.unique()
    assert len(e) == 1, stem
    return int(e[0])

def epoch(src):
    return _best_epoch(f'{src}__{CNN_RUN}' + ('' if src in ('mri', 'dfm_cv') else '_bl'))

def noanat_epoch():
    return _best_epoch(f'dfm_cv__{NOANAT_RUN}')

def ds_dir(ds):
    return ds if FOLD == 0 else f'{ds}_f{FOLD}'

def crops_manifest(ds):
    return guarded(RES / ds / 'crops_manifest.csv')

def ext_root(ds):
    if ds == 'adni_dryrun':
        return REPO / 'data/external/adni/dryrun_synthseg'
    return REPO / f'data/external/{ds}'

def load_ext(ds):
    d = ext_root(ds) / 'anatomy_2mm_expert'
    man = pd.read_csv(d / 'ext_manifest.csv', dtype={'subject': str})
    man['label'] = man['stage'].astype(int)
    pet2 = np.load(d / 'ext_pet.npy', mmap_mode='r')
    lab2 = np.load(d / 'ext_lab.npy', mmap_mode='r')
    assert len(man) == len(pet2) == len(lab2) and (man.ext_index.values == np.arange(len(man))).all()
    return (man, pet2, lab2)

def pred_dir(src, ds):
    return PRED / f'{src}_f{FOLD}_{ds}'

def res(ds, *parts):
    return guarded(RES.joinpath(ds_dir(ds), *parts))

def site_c(src):
    d = pd.read_csv(REF_INT / f'{src}__valcal_f{FOLD}.csv')
    d = d[(site_of(d.site) == SITE_C) & d.factor.notna() & d.S.notna()]
    c = (d.factor * d.S).to_numpy()
    if not len(c):
        raise SystemExit(f'{src}: no {SITE_C} rows in the valcal file; map the data\'s site names to site1 / site2 in {SITE_NAMES}')
    assert np.allclose(c, c[0], rtol=1e-06), src
    return float(c[0])

def as_real_dir(ds):
    d = RES / ds / 'as_real_arrays'
    os.makedirs(guarded(d / 'x').parent, exist_ok=True)
    src = ext_root(ds) / 'anatomy_2mm_expert'
    for a, b in (('real_pet.npy', 'ext_pet.npy'), ('real_lab.npy', 'ext_lab.npy')):
        if not (d / a).exists():
            os.symlink(src / b, d / a)
    return d
