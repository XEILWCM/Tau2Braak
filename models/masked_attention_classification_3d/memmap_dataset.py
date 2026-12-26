import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class MemmapBraakDataset(Dataset):

    def __init__(self, memmap, indices, labels):
        self.mm = memmap
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        assert len(self.indices) == len(self.labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        arr = np.asarray(self.mm[self.indices[i]]).astype(np.float32)
        return (torch.from_numpy(arr), torch.tensor(int(self.labels[i]), dtype=torch.long))

def open_split(memmap_path, manifest_csv):
    mm = np.load(memmap_path, mmap_mode='r')
    df = pd.read_csv(manifest_csv)
    return (mm, df)

def make_dataset(memmap_path, manifest_csv):
    mm, df = open_split(memmap_path, manifest_csv)
    return (MemmapBraakDataset(mm, df['mm_index'].values, df['label'].values), df)
