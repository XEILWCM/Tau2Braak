from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torchvision.transforms.functional as tf
from torch.utils.data.dataset import Dataset
from models.baselines.common import CROP
from models.baselines.diffseg.shared import safe_load, train_cases, val_rows
NUM_CLASSES = 10
RESOLUTION = 128
BACKGROUND_CLASS = None
AXIAL = 2
PAD = ((RESOLUTION - CROP[0]) // 2, (RESOLUTION - CROP[1]) // 2)

def pad_slice(a):
    out = np.zeros((RESOLUTION, RESOLUTION), dtype=a.dtype)
    out[PAD[0]:PAD[0] + CROP[0], PAD[1]:PAD[1] + CROP[1]] = a
    return out

def unpad(x):
    return x[..., PAD[0]:PAD[0] + CROP[0], PAD[1]:PAD[1] + CROP[1]]

def load_volumes(cases, allow_test=False, threads=16):
    uniq = sorted(set(cases))
    with ThreadPoolExecutor(threads) as ex:
        vols = list(ex.map(lambda c: safe_load(c, allow_test), uniq))
    return dict(zip(uniq, vols))

def one_hot_encoding(arr):
    res = np.zeros(arr.shape + (NUM_CLASSES,), dtype=np.float32)
    h, w = np.ix_(np.arange(arr.shape[0]), np.arange(arr.shape[1]))
    res[h, w, arr] = 1.0
    return res

def to_tensor(arr):
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return torch.from_numpy(arr.transpose((2, 0, 1))).contiguous()

def transform(image, labels):
    labels = labels.astype(int)
    labels = one_hot_encoding(labels)
    image = tf.to_tensor(image.transpose((1, 2, 0))).float()
    labels = to_tensor(labels)
    if torch.rand(1) < 0.5:
        image = tf.hflip(image)
        labels = tf.hflip(labels)
    if torch.rand(1) < 0.5:
        image = tf.vflip(image)
        labels = tf.vflip(labels)
    rots = np.random.randint(0, 4)
    image = torch.rot90(image, rots, [1, 2])
    labels = torch.rot90(labels, rots, [1, 2])
    return (image, labels)

def eval_transform(image, labels):
    image = tf.to_tensor(image.transpose((1, 2, 0))).float()
    return (image, to_tensor(one_hot_encoding(labels.astype(int))))

class AxialSlices(Dataset):

    def __init__(self, cases, transform_fn, allow_test=False):
        self.vols = load_volumes(cases, allow_test)
        self.index = [(c, z) for c in cases for z in range(CROP[AXIAL])]
        self.transform = transform_fn

    def __getitem__(self, i):
        c, z = self.index[i]
        pet, lab = self.vols[c]
        image = pad_slice(pet[:, :, z])[None]
        label = pad_slice(lab[:, :, z])
        return self.transform(image, label)

    def __len__(self):
        return len(self.index)

def scan_slices(case, allow_test=False):
    pet, _ = safe_load(case, allow_test)
    return torch.from_numpy(np.stack([pad_slice(pet[:, :, z]) for z in range(CROP[AXIAL])])[:, None])

def training_dataset():
    return AxialSlices(train_cases(), transform)

def validation_dataset(max_size=100):
    dataset = AxialSlices(list(val_rows().case), eval_transform)
    if max_size is None:
        return dataset
    dataset, _ = torch.utils.data.random_split(dataset, [max_size, len(dataset) - max_size], generator=torch.Generator().manual_seed(1))
    return dataset

def get_num_classes() -> int:
    return NUM_CLASSES

def get_ignore_class() -> int:
    return BACKGROUND_CLASS
