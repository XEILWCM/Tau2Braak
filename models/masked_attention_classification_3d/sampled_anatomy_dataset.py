import os
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from models.masked_attention_classification_3d.memmap_dataset import MemmapBraakDataset
SYN_ANAT_DIR = os.environ.get('TRAIN_SYN_ANAT_DIR', '')
SYN_ANAT_CONS = float(os.environ.get('TRAIN_SYN_ANAT_CONS', '0') or 0)
NO_PAIR = 255
SYN_ANAT_RULE = os.environ.get('TRAIN_SYN_ANAT_RULE', '')
CONS_M = int(os.environ.get('TRAIN_SYN_ANAT_CONS_M', '1') or 1)

def masked_input(ch0, ch7, lab2):
    n = lab2.shape[0]
    blocks = ch0.reshape(n, 2, n, 2, n, 2)
    out = np.zeros((8, *ch0.shape), dtype=np.float16)
    out[0], out[7] = (ch0, ch7)
    for k in range(1, 7):
        inside = (lab2 == k + 1)[:, None, :, None, :, None]
        out[k] = np.where(inside, blocks, np.float16(0)).reshape(ch0.shape)
    return torch.from_numpy(out).float()

class SampledAnatomyDataset(Dataset):

    def __init__(self, memmap, manifest, indices, labels, anat_dir):
        self.mm = memmap
        self.indices = np.asarray(indices, dtype=np.int64)
        self.ids = manifest.set_index('mm_index').loc[self.indices, 'sample_id'].to_numpy()
        self.labels = np.asarray(labels, dtype=np.int64)
        self.dir = Path(anat_dir)
        missing = [s for s in self.ids if not (self.dir / f'{s}.npz').exists()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} synthetic scans have no predicted anatomy in {self.dir}, e.g. {missing[0]}')
        self.keep = None
        if SYN_ANAT_CONS > 0 and SYN_ANAT_RULE:
            import pandas as pd
            t = pd.read_csv(SYN_ANAT_RULE).set_index('sample_id')
            rc = [c for c in t.columns if c.startswith('r') and c[1:].isdigit()]
            assert set(self.ids) <= set(t.index), 'the rule CSV misses synthetic training scans'
            assert (t.loc[self.ids, 'label'].to_numpy() == self.labels).all(), 'rule CSV labels differ from the manifest'
            R = t.loc[self.ids, rc].to_numpy()
            self.keep = [np.flatnonzero(R[i] == self.labels[i]).tolist() for i in range(len(self.ids))]
        self.rng = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.rng is None:
            self.rng = random.Random(torch.initial_seed())
        maps = np.load(self.dir / f'{self.ids[i]}.npz')['samples']
        ch = np.asarray(self.mm[self.indices[i], [0, 7]])
        a = self.rng.randrange(len(maps))
        x = masked_input(ch[0], ch[1], maps[a])
        y = torch.tensor(int(self.labels[i]), dtype=torch.long)
        if SYN_ANAT_CONS > 0:
            if CONS_M > 1:
                if self.keep is not None:
                    other = [j for j in self.keep[i] if j != a] if a in self.keep[i] else []
                else:
                    other = [j for j in range(len(maps)) if j != a]
                pick = self.rng.sample(other, min(CONS_M, len(other)))
                out = np.full((CONS_M, *maps.shape[1:]), NO_PAIR, dtype=np.uint8)
                for m, j in enumerate(pick):
                    out[m] = maps[j]
                return (x, torch.from_numpy(out), y)
            if self.keep is not None:
                other = [j for j in self.keep[i] if j != a] if a in self.keep[i] else []
                if not other:
                    return (x, torch.full(maps.shape[1:], NO_PAIR, dtype=torch.uint8), y)
                b = self.rng.choice(other)
            else:
                b = self.rng.choice([j for j in range(len(maps)) if j != a]) if len(maps) > 1 else a
            return (x, torch.from_numpy(np.ascontiguousarray(maps[b], dtype=np.uint8)), y)
        return (x, y)

class NoPairDataset(Dataset):

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        n = x.shape[-1] // 2
        shape = (CONS_M, n, n, n) if CONS_M > 1 else (n, n, n)
        return (x, torch.full(shape, NO_PAIR, dtype=torch.uint8), y)

def rebuild_input(x, lab2):
    up = lab2.to(x.device).repeat_interleave(2, 1).repeat_interleave(2, 2).repeat_interleave(2, 3)
    xb = x.clone()
    for k in range(1, 7):
        xb[:, k] = x[:, 0] * (up == k + 1)
    return xb

def synth_train_dataset(synth_mm, manifest, indices, labels, logger=None):
    if not SYN_ANAT_DIR:
        return MemmapBraakDataset(synth_mm, indices, labels)
    ds = SampledAnatomyDataset(synth_mm, manifest, indices, labels, SYN_ANAT_DIR)
    if logger is not None:
        logger.info(f'PREDICTED ANATOMY for the {len(ds)} synthetic training scans: {SYN_ANAT_DIR} (one map drawn per access; real scans and all validation rows keep the cache)')
        if SYN_ANAT_CONS > 0:
            logger.info(f'CROSS-SAMPLE CONSISTENCY: lambda = {SYN_ANAT_CONS} x Cramer distance between the stage CDFs of two anatomy samples of each synthetic training scan (second one without gradient)')
        if ds.keep is not None:
            n = np.array([len(k) for k in ds.keep])
            logger.info(f'RULE-CHECKED PAIRS from {SYN_ANAT_RULE}: {100 * n.sum() / (len(n) * 8):.1f}% of samples keep the label; {100 * np.mean(n >= 2):.1f}% of scans can form a pair')
    return ds
