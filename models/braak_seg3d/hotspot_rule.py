import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from models.braak_seg3d.synth_vs_real_features import find_seg
REPO = Path(__file__).resolve().parents[2]
REAL_CSV = REPO / 'data/master_scans_corrected.csv'
OUT = REPO / 'models/braak_seg3d/hotspots'
N_WORKERS = 16
SUVR_T = 1.3
NEAR_MM = 5.0
EXT_VOX = 3
SOURCE_TEST_STAGES = (2, 3, 4, 5, 6)
RHO_B1 = 0.6
OFF_TARGET = [16, 28, 60, 31, 63, 4, 5, 14, 15, 43, 44, 72, 24, 7, 8, 46, 47, 85, 30, 62, 10, 49, 11, 50, 12, 51, 13, 52, 26, 58]
SIGMA_STEPS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
NOISE_TARGET = 0.07
BG_K = 1.625
D_GROW = 10.0
P_DELTA = 0.2
RHO_GRID = (1.0, 1.1)
V_MIN_GRID = (0.1, 0.2, 0.3)
RHO, V_MIN, V_ROI, V_ROI_B1 = (1.0, 0.2, 0.3, 0.35)

def stage_map(n_scans=8):
    path = OUT / 'parcel_stage_map.json'
    if path.exists():
        return {int(k): int(v) for k, v in json.loads(path.read_text()).items()}
    real = pd.read_csv(REAL_CSV)
    votes = {}
    from models.braak_mriless.common import site_of
    for r in real[site_of(real['source']) == 'site1'].head(n_scans).itertuples():
        seg = np.ascontiguousarray(np.asarray(nib.load(find_seg(r.mri_file)).dataobj).astype(np.int32))
        for k in range(1, 7):
            m = np.ascontiguousarray(np.asarray(nib.load(getattr(r, f'roi_braak{k}')).dataobj)) > 0.5
            labs, cnt = np.unique(seg[m], return_counts=True)
            tot = dict(zip(*np.unique(seg[np.isin(seg, labs)], return_counts=True)))
            for l, c in zip(labs, cnt):
                if l >= 1000 or l in (10, 11, 12, 17, 18, 26, 49, 50, 51, 53, 54, 58):
                    votes.setdefault(int(l), np.zeros(7))[k] += c / tot[l]
    mp = {l: int(v.argmax()) for l, v in votes.items() if v.max() > 0.5 * n_scans}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mp, indent=1, sort_keys=True))
    return mp

def prepare(pet, seg, smap, vox_mm=1.0):
    brain = seg > 0
    bb = np.argwhere(brain)
    lo, hi = (np.maximum(bb.min(0) - 10, 0), np.minimum(bb.max(0) + 11, seg.shape))
    crop = tuple((slice(a, b) for a, b in zip(lo, hi)))
    pet, seg = (pet[crop], seg[crop])
    countable = (seg > 0) & ~np.isin(seg, OFF_TARGET)
    lut = np.zeros(int(seg.max()) + 1, np.int8)
    for l, k in smap.items():
        if l < len(lut):
            lut[l] = k
    S = lut[seg]
    far, idx = ndi.distance_transform_edt(S == 0, return_indices=True)
    S = np.where((far * vox_mm <= NEAR_MM) & countable, S[tuple(idx)], 0).astype(np.int8)
    wm = ndi.binary_erosion(np.isin(seg, [2, 41]), iterations=3)
    big = ndi.gaussian_filter(pet, 4.0)
    sigma = SIGMA_STEPS[-1]
    for sg in SIGMA_STEPS:
        if float((ndi.gaussian_filter(pet, sg) - big)[wm].std()) <= NOISE_TARGET:
            sigma = sg
            break
    ctx_labels = [l for l in np.unique(seg) if l >= 1000]
    means = ndi.mean(pet, seg, ctx_labels)
    background = float(np.percentile(means, 10))
    return dict(pet=pet, seg=seg, crop=crop, countable=countable, stage=S, sigma=sigma, background=background)

def core_threshold(P, variant='focal', bg_k=BG_K):
    base = SUVR_T + P_DELTA
    return max(base, bg_k * P['background']) if variant == 'focal' else base

def hot_mask(P, rho, t_core=None, d_grow=D_GROW, vox_mm=1.0):
    ps = ndi.gaussian_filter(P['pet'], P['sigma'])
    hot = (ps >= SUVR_T) & P['countable'] & (P['stage'] > 0)
    if rho > 0:
        ext = ndi.maximum_filter(np.where(P['countable'], 0.0, ps).astype(np.float32), size=2 * EXT_VOX + 1)
        tested = np.isin(P['stage'], SOURCE_TEST_STAGES)
        hot &= np.where(tested, ps >= rho * ext, ps >= RHO_B1 * ext)
    if t_core is not None and np.isfinite(d_grow):
        core = hot & (ps >= t_core)
        hot &= ndi.distance_transform_edt(~core) * vox_mm <= d_grow
    return (hot, ps)

def clusters(P, hot, ps, vox_ml):
    lab, n = ndi.label(hot, structure=np.ones((3, 3, 3)))
    ids, st = (lab[hot], P['stage'][hot].astype(np.int64))
    size = np.bincount(ids, minlength=n + 1) * vox_ml
    peak = np.zeros(n + 1)
    np.maximum.at(peak, ids, ps[hot])
    per = np.bincount(ids * 7 + st, minlength=(n + 1) * 7).reshape(n + 1, 7)[:, 1:] * vox_ml
    return (lab, size, peak, per)

def hotspot_volumes(size, peak, per, v_min, p_min):
    keep = (size >= v_min) & (peak >= p_min)
    keep[0] = False
    return per[keep].sum(0)

def stage_from_volumes(H, v_roi=V_ROI, v_roi_b1=V_ROI_B1):
    thr = np.r_[v_roi_b1, np.full(5, v_roi)]
    pos = np.nonzero(np.asarray(H) >= thr)[0]
    return int(pos.max() + 1) if len(pos) else 0
KNIFE_EDGE_ML = 0.1

def knife_edge(Hv, margin=KNIFE_EDGE_ML):
    lim = np.r_[V_ROI_B1, np.full(5, V_ROI)]
    Hv = np.asarray(Hv, dtype=float)
    k = stage_from_volumes(Hv)
    alts = set()
    if k > 0 and Hv[k - 1] < lim[k - 1] + margin:
        h = Hv.copy()
        h[k - 1] = 0.0
        alts.add(stage_from_volumes(h))
    for j in range(k + 1, 7):
        if lim[j - 1] - margin <= Hv[j - 1] < lim[j - 1]:
            alts.add(j)
    return (k, sorted(alts))

def label_scan(pet, seg, vox, smap=None, margin=KNIFE_EDGE_ML, return_maps=False):
    smap = stage_map() if smap is None else smap
    vox = np.asarray(vox, float)
    vox_ml, vox_mm = (float(np.prod(vox)) / 1000.0, float(np.mean(vox)))
    P = prepare(np.ascontiguousarray(pet, dtype=np.float32), np.ascontiguousarray(seg, dtype=np.int32), smap, vox_mm=vox_mm)
    t = core_threshold(P, 'focal')
    hot, ps = hot_mask(P, RHO, t, D_GROW, vox_mm)
    lab, size, peak, per = clusters(P, hot, ps, vox_ml)
    Hv = hotspot_volumes(size, peak, per, V_MIN, t)
    k, alts = knife_edge(Hv, margin)
    out = dict(stage=k, coin_flip=alts, H=Hv, core_threshold=t, background=P['background'], sigma=P['sigma'])
    if return_maps:
        keep = (size >= V_MIN) & (peak >= t)
        keep[0] = False
        out.update(counted=keep[lab] & hot, crop=P['crop'], stage_voxels=P['stage'])
    return out

def _job(job):
    img = nib.load(job['pet'])
    vox = img.header.get_zooms()[:3]
    vox_ml = float(np.prod(vox)) / 1000.0
    pet = np.ascontiguousarray(np.asarray(img.dataobj, dtype=np.float32))
    seg = np.ascontiguousarray(np.asarray(nib.load(job['seg']).dataobj).astype(np.int32))
    P = prepare(pet, seg, job['smap'], vox_mm=float(np.mean(vox)))
    rows = []
    vox_mm = float(np.mean(vox))
    settings = [('literal', 0.0, np.inf), ('focal', BG_K, D_GROW)]
    for name, bg_k, d in settings:
        t_core = core_threshold(P, name, bg_k)
        hot, ps = hot_mask(P, RHO, t_core, d, vox_mm)
        _, size, peak, per = clusters(P, hot, ps, vox_ml)
        for v in V_MIN_GRID:
            H = hotspot_volumes(size, peak, per, v, t_core)
            rows.append(dict(key=job['key'], variant=name, bg_k=bg_k, d_grow=d, t_core=t_core, background=P['background'], sigma=P['sigma'], v_min=v, **{f'H{k}': H[k - 1] for k in range(1, 7)}))
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    smap = stage_map()
    real = pd.read_csv(REAL_CSV, dtype={'subject_id': str, 'scan_identifier': str})
    real['key'] = real['subject_id'] + '_' + real['scan_identifier']
    jobs = [dict(key=r.key, pet=r.suvr_pet_file, seg=find_seg(r.mri_file), smap=smap, site=r.source) for r in real.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        parts = list(ex.map(_job, jobs, chunksize=2))
    df = pd.DataFrame([r for p in parts for r in p])
    df.to_csv(OUT / 'hotspot_volumes.csv', index=False)
    print(f"{df['key'].nunique()} scans x {len(df) // df['key'].nunique()} settings -> {OUT / 'hotspot_volumes.csv'}")
if __name__ == '__main__':
    main()
