import functools
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'data/mriless'
LABEL_CSV = REPO / 'data/master_scans_corrected_relabel_hotspot.csv'
LABEL_TABLE = REPO / 'data/roi_masks_expert_2mm_tissue/precompute_real_expert.csv'
FOLDS_CSV = REPO / 'data/cv/folds_v2.csv'
SITE_NAMES = REPO / 'data/site_names.json'
BENCH_RUN = REPO / 'models/benchmark_runs/benchmark_cnn'
G4 = np.array([0, 1, 1, 2, 2, 3, 3])

def guarded(path):
    p = Path(path).resolve()
    if not str(p).startswith(str(OUT.resolve()) + os.sep):
        raise PermissionError(f'refusing to write outside {OUT}: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def load_real():
    df = pd.read_csv(LABEL_CSV, dtype={'subject_id': str, 'scan_identifier': str})
    df['key'] = df['subject_id'] + '_' + df['scan_identifier']
    df['source'] = site_of(df['source'])
    lab = eval_labels()
    df['corrected_label'] = df.key.map(lab).fillna(df.corrected_label).astype(int)
    return df

@functools.lru_cache(None)
def _site_names():
    return json.loads(SITE_NAMES.read_text()) if SITE_NAMES.exists() else {}

def site_of(names):
    m = _site_names()
    return np.array([m.get(s, s) for s in np.asarray(names, dtype=object)], dtype=object)

@functools.lru_cache(None)
def eval_labels():
    folds = pd.read_csv(FOLDS_CSV).set_index('key').label.astype(int)
    tab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    tab.index = tab.subject_id + '_' + tab.scan_identifier
    rule = tab.label_source.astype(str).str.startswith('rule')
    folds.update(tab.loc[rule, 'braak_label_original'].astype(int))
    return folds.astype(int)

def load_folds(path=FOLDS_CSV):
    folds = pd.read_csv(path)
    folds['label'] = folds.key.map(eval_labels()).astype(int)
    folds['site'] = site_of(folds['site'])
    return folds

def bench_cnn_epoch(run=BENCH_RUN):
    return int(json.loads((Path(run) / 'selection_report.json').read_text())['selected_epoch'])

def bench_cnn_ckpt(run=BENCH_RUN):
    ep = bench_cnn_epoch(run)
    found = sorted(Path(run).glob(f'checkpoints/epoch{ep:03d}_*.pth'), key=os.path.getmtime)
    if not found:
        raise FileNotFoundError(f'{run}: no checkpoint for the selected epoch {ep}')
    return (found[-1], ep)

def braak_lut(smap, max_label):
    lut = np.zeros(max(int(max_label), max(smap)) + 1, np.uint8)
    for lab, k in smap.items():
        lut[int(lab)] = k
    return lut

def dice_per_roi(a, b):
    out = {}
    for k in range(1, 7):
        x, y = (a == k, b == k)
        s = int(x.sum()) + int(y.sum())
        out[f'dice_B{k}'] = float(2 * (x & y).sum() / s) if s else np.nan
    return out
