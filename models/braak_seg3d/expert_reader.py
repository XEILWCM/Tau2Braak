import numpy as np
from scipy import ndimage as ndi
from models.braak_seg3d import hotspot_rule as H
AMYGDALA = (18, 54)
LEFT_ASEG = (17, 18)
MTL_LABELS = (1006, 2006, 17, 53, 18, 54)

def region_map():
    smap = dict(H.stage_map())
    smap.update({a: 3 for a in AMYGDALA})
    return smap

def prepare(pet, seg, smap, vox_mm):
    bb = np.argwhere(seg > 0)
    lo, hi = (np.maximum(bb.min(0) - 12, 0), np.minimum(bb.max(0) + 13, seg.shape))
    crop = tuple((slice(a, b) for a, b in zip(lo, hi)))
    pet, seg = (pet[crop], seg[crop])
    countable = (seg > 0) & ~np.isin(seg, H.OFF_TARGET)
    lut = np.zeros(int(seg.max()) + 1, np.int8)
    for lab, k in smap.items():
        if lab < len(lut):
            lut[lab] = k
    S0 = lut[seg]
    far, idx = ndi.distance_transform_edt(S0 == 0, return_indices=True)
    near = (far * vox_mm <= H.NEAR_MM) & countable
    src = seg[tuple(idx)]
    S = np.where(near, S0[tuple(idx)], 0).astype(np.int8)
    left = (src >= 1000) & (src < 2000) | np.isin(src, LEFT_ASEG)
    mtl = np.isin(src, MTL_LABELS) & near
    del far, idx, src
    wm = ndi.binary_erosion(np.isin(seg, [2, 41]), iterations=3)
    big = ndi.gaussian_filter(pet, 4.0)
    sigma, ps = (H.SIGMA_STEPS[-1], None)
    for sg in H.SIGMA_STEPS:
        sm = ndi.gaussian_filter(pet, sg)
        if float((sm - big)[wm].std()) <= H.NOISE_TARGET:
            sigma, ps = (sg, sm)
            break
    if ps is None:
        ps = ndi.gaussian_filter(pet, sigma)
    ctx = [lab for lab in np.unique(seg) if lab >= 1000]
    background = float(np.percentile(ndi.mean(pet, seg, ctx), 10))
    return dict(seg=seg, ps=ps.astype(np.float32), S=S, left=left, countable=countable, sigma=sigma, background=background, mtl=mtl)

