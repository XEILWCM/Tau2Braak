import functools
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from models.baselines.common import BOUT, guarded, load_case, manifest
DS_OUT = BOUT / 'diffseg'
EXTERNAL = Path(__file__).resolve().parents[1] / 'external'
REAL_OVERSAMPLE = 3
SMOKE_VAL_KEYS = [k for k in os.environ.get('SMOKE_VAL_KEYS', '').split(',') if k]

@functools.lru_cache(maxsize=1)
def _man():
    return manifest()

def split_of(case):
    return _man().set_index('case').loc[case, 'split']

def safe_load(case, allow_test=False):
    s = split_of(case)
    if s not in ('train', 'val') and (not allow_test):
        raise PermissionError(f'refusing to read {case} (split {s})')
    return load_case(case)

def train_cases(oversample=REAL_OVERSAMPLE):
    m = _man()
    tr = m[m.split == 'train']
    real = tr[tr.kind == 'real'].case.tolist()
    syn = tr[tr.kind == 'syn'].case.tolist()
    if not os.environ.get('BASELINE_MANIFEST'):
        assert len(real) == 117 and len(syn) == 889, (len(real), len(syn))
    assert real, 'no real training scans'
    return real * oversample + syn

def val_rows(keys=None, split='val'):
    m = _man()
    v = m[(m.kind == 'real') & (m.split == split)]
    if keys is not None:
        v = v.set_index('key').loc[list(keys)].reset_index()
    assert (v.split == split).all()
    return v

def first_val_keys(n=2):
    keys = list(val_rows().key[:n])
    assert not SMOKE_VAL_KEYS or keys == SMOKE_VAL_KEYS[:n], keys
    return keys

def out_dir(run):
    d = guarded(DS_OUT / run / '.keep').parent
    return d

def write_json(obj, path):
    p = guarded(path)
    p.write_text(json.dumps(obj, indent=2))
    return p

class StepTimer:

    def __init__(self, warmup=10):
        self.warmup, self.times, self.t0, self.n = (warmup, [], None, 0)

    def tick(self):
        torch.cuda.synchronize()
        t = time.perf_counter()
        if self.t0 is not None:
            self.n += 1
            if self.n > self.warmup:
                self.times.append(t - self.t0)
        self.t0 = t

    def summary(self):
        a = np.asarray(self.times)
        return dict(n_timed=int(a.size), s_per_iter_mean=float(a.mean()) if a.size else None, s_per_iter_median=float(np.median(a)) if a.size else None)

def gpu_mem():
    return dict(max_allocated_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), max_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
