import numpy as np
from scipy import ndimage as ndi
from models.braak_seg3d import hotspot_rule as H
from models.braak_seg3d.expert_rule import LIMITS, VMIN, core, stage_scan
from models.braak_seg3d.expert_reader import AMYGDALA, prepare, region_map
SMAP = region_map()
KNIFE_EDGE_ML = 0.1

def crop_of(seg):
    bb = np.argwhere(seg > 0)
    lo, hi = (np.maximum(bb.min(0) - 12, 0), np.minimum(bb.max(0) + 13, seg.shape))
    return tuple((slice(int(a), int(b)) for a, b in zip(lo, hi)))

def relaxed_mask(S, sg):
    lut = np.zeros(int(sg.max()) + 1, np.int8)
    for lab, k in SMAP.items():
        if lab < len(lut):
            lut[lab] = k
    _, idx = ndi.distance_transform_edt(lut[sg] == 0, return_indices=True)
    nearest = sg[tuple(idx)]
    return ((S == 1) | np.isin(nearest, AMYGDALA) & (S > 0), nearest)

def counted_in(ps, S, countable, relaxed, vml, core_thr):
    ext = ndi.maximum_filter(np.where(countable, 0.0, ps).astype(np.float32), size=2 * H.EXT_VOX + 1)
    ok = np.where(relaxed, ps >= H.RHO_B1 * ext, ps >= ext)
    counted = (ps >= H.SUVR_T) & countable & (S > 0) & ok
    lab, n = ndi.label(counted, structure=np.ones((3, 3, 3)))
    if n:
        i = np.arange(1, n + 1)
        keep = (ndi.sum(counted, lab, i) * vml >= VMIN) & (ndi.maximum(ps, lab, i) >= core_thr)
        counted &= np.r_[False, keep][lab]
    return counted

def stage_from(V):
    pos = np.asarray(V) >= LIMITS
    return int(6 - np.argmax(pos[::-1])) if pos.any() else 0

def measure(pet, seg, vox):
    vox = np.asarray(vox, float)
    vmm, vml = (float(vox.mean()), float(np.prod(vox)) / 1000.0)
    P = prepare(np.ascontiguousarray(pet, dtype=np.float32), np.ascontiguousarray(seg).astype(np.int32), SMAP, vmm)
    ps, S, countable, sg = (P['ps'], P['S'], P['countable'], P['seg'])
    relaxed, nearest = relaxed_mask(S, sg)
    thr = core(P['background'])
    counted = counted_in(ps, S, countable, relaxed, vml, thr)
    region = np.where(counted, S, 0).astype(np.int8)
    V = np.array([(region == k).sum() * vml for k in range(1, 7)])
    return dict(stage=stage_from(V), V=V, region=region, background=P['background'], sigma=P['sigma'], core=thr, crop=crop_of(seg), S=S, relaxed=relaxed, nearest=nearest, countable=countable, ps=ps, left=P['left'])

class Anatomy:

    def __init__(self, seg, vox):
        self.vox = np.asarray(vox, float)
        self.vmm, self.vml = (float(self.vox.mean()), float(np.prod(self.vox)) / 1000.0)
        seg = np.ascontiguousarray(seg).astype(np.int32)
        self.shape = seg.shape
        self.crop = crop_of(seg)
        sg = seg[self.crop]
        self.sg = sg
        self.countable = (sg > 0) & ~np.isin(sg, H.OFF_TARGET)
        lut = np.zeros(int(sg.max()) + 1, np.int8)
        for lab, k in SMAP.items():
            if lab < len(lut):
                lut[lab] = k
        S0 = lut[sg]
        far, idx = ndi.distance_transform_edt(S0 == 0, return_indices=True)
        near = (far * self.vmm <= H.NEAR_MM) & self.countable
        self.nearest = sg[tuple(idx)]
        self.territory = S0[tuple(idx)]
        self.S = np.where(near, self.territory, 0).astype(np.int8)
        del far, idx
        self.relaxed = (self.S == 1) | np.isin(self.nearest, AMYGDALA) & (self.S > 0)
        self.wm = ndi.binary_erosion(np.isin(sg, [2, 41]), iterations=3)
        self.ctx = [lab for lab in np.unique(sg) if lab >= 1000]

    def evaluate(self, pet):
        p = np.ascontiguousarray(pet, dtype=np.float32)[self.crop]
        big = ndi.gaussian_filter(p, 4.0)
        sigma, ps = (H.SIGMA_STEPS[-1], None)
        for s in H.SIGMA_STEPS:
            sm = ndi.gaussian_filter(p, s)
            if float((sm - big)[self.wm].std()) <= H.NOISE_TARGET:
                sigma, ps = (s, sm)
                break
        if ps is None:
            ps = ndi.gaussian_filter(p, sigma)
        ps = ps.astype(np.float32)
        background = float(np.percentile(ndi.mean(p, self.sg, self.ctx), 10))
        thr = core(background)
        counted = counted_in(ps, self.S, self.countable, self.relaxed, self.vml, thr)
        region = np.where(counted, self.S, 0).astype(np.int8)
        V = np.array([(region == k).sum() * self.vml for k in range(1, 7)])
        return dict(stage=stage_from(V), V=V, region=region, background=background, sigma=sigma, core=thr, crop=self.crop, S=self.S, relaxed=self.relaxed, nearest=self.nearest, countable=self.countable, ps=ps)

    def full(self, cropped, dtype=None):
        out = np.zeros(self.shape, dtype or cropped.dtype)
        out[self.crop] = cropped
        return out

def check_anatomy(pet, seg, vox):
    a, b = (Anatomy(seg, vox).evaluate(pet), stage_scan(pet, seg, vox))
    return a['stage'] == b['stage'] and np.allclose(a['V'], b['V']) and np.array_equal(a['region'], b['region'])

def knife_edge(V, margin=KNIFE_EDGE_ML):
    V = np.asarray(V, float)
    k = stage_from(V)
    alts = set()
    if k > 0 and V[k - 1] < LIMITS[k - 1] + margin:
        h = V.copy()
        h[k - 1] = 0.0
        alts.add(stage_from(h))
    for j in range(k + 1, 7):
        if LIMITS[j - 1] - margin <= V[j - 1] < LIMITS[j - 1]:
            alts.add(j)
    return (k, sorted(alts))

def check_measure(pet, seg, vox):
    a, b = (measure(pet, seg, vox), stage_scan(pet, seg, vox))
    return a['stage'] == b['stage'] and np.allclose(a['V'], b['V']) and np.array_equal(a['region'], b['region'])
