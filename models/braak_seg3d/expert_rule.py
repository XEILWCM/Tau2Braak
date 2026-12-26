import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from models.braak_seg3d import hotspot_rule as H
from models.braak_seg3d.expert_reader import AMYGDALA, prepare, region_map
VMIN = 0.2
LIMITS = np.array([0.35, 0.3, 0.3, 0.3, 0.3, 0.3])

def core(background):
    return max(H.SUVR_T + H.P_DELTA, H.BG_K * background)

def stage_scan(pet, seg, vox, amygdala_relaxed=True):
    vox = np.asarray(vox, float)
    vmm, vml = (float(vox.mean()), float(np.prod(vox)) / 1000.0)
    smap = region_map()
    P = prepare(np.ascontiguousarray(pet, dtype=np.float32), np.ascontiguousarray(seg).astype(np.int32), smap, vmm)
    ps, S, countable, sg = (P['ps'], P['S'], P['countable'], P['seg'])
    relaxed = S == 1
    if amygdala_relaxed:
        lut = np.zeros(int(sg.max()) + 1, np.int8)
        for lab, k in smap.items():
            if lab < len(lut):
                lut[lab] = k
        _, idx = ndi.distance_transform_edt(lut[sg] == 0, return_indices=True)
        relaxed = relaxed | np.isin(sg[tuple(idx)], AMYGDALA) & (S > 0)
    ext = ndi.maximum_filter(np.where(countable, 0.0, ps).astype(np.float32), size=2 * H.EXT_VOX + 1)
    ok = np.where(relaxed, ps >= H.RHO_B1 * ext, ps >= ext)
    counted = (ps >= H.SUVR_T) & countable & (S > 0) & ok
    lab, n = ndi.label(counted, structure=np.ones((3, 3, 3)))
    if n:
        i = np.arange(1, n + 1)
        keep = (ndi.sum(counted, lab, i) * vml >= VMIN) & (ndi.maximum(ps, lab, i) >= core(P['background']))
        counted &= np.r_[False, keep][lab]
    region = np.where(counted, S, 0).astype(np.int8)
    V = np.array([(region == k).sum() * vml for k in range(1, 7)])
    pos = V >= LIMITS
    stage = int(6 - np.argmax(pos[::-1])) if pos.any() else 0
    return dict(stage=stage, V=V, region=region, background=P['background'], sigma=P['sigma'])

def stage_files(pet_path, seg_path, scale=1.0, amygdala_relaxed=True):
    img = nib.load(pet_path)
    return stage_scan(np.asarray(img.dataobj, np.float32) / scale, np.asarray(nib.load(seg_path).dataobj), img.header.get_zooms()[:3], amygdala_relaxed)

