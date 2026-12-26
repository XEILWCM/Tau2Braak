import numpy as np
from sklearn.cluster import MiniBatchKMeans
from models.braak_seg3d import hotspot_rule as H

def pseudo_aparc(classes, smap, seed=0):
    seg = np.zeros(classes.shape, np.int32)
    seg[classes == 1] = 2
    seg[classes == 8] = 8
    seg[classes == 9] = 10
    for k in range(1, 7):
        idx = np.argwhere(classes == k + 1)
        if not len(idx):
            continue
        parcels = sorted((p for p, s in smap.items() if s == k))
        n = min(len(parcels), max(1, len(idx) // 50))
        if n == 1:
            seg[tuple(idx.T)] = parcels[0]
            continue
        rng = np.random.default_rng(seed + k)
        sub = idx[rng.choice(len(idx), min(len(idx), 20000), replace=False)]
        km = MiniBatchKMeans(n_clusters=n, random_state=seed + k, n_init=3, batch_size=4096).fit(sub)
        seg[tuple(idx.T)] = np.asarray(parcels)[km.predict(idx)]
    return seg

def rule_stage(pet, classes, vox, smap=None):
    smap = H.stage_map() if smap is None else smap
    return H.label_scan(pet, pseudo_aparc(classes, smap), vox, smap)
