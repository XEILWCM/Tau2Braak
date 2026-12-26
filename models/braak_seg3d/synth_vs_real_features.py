from pathlib import Path
import os
import time
import multiprocessing as mp
from functools import lru_cache
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy import ndimage
REPO = str(Path(__file__).resolve().parents[2])
REAL_CSV = f'{REPO}/data/master_scans_corrected.csv'
SYNTH_SETS = {'synth_topology': f'{REPO}/data/synthetic_data_topology_corrected/synthetic_master_index.csv', 'synth_diffusion': f'{REPO}/data/synthetic_data_topology_corrected_diffusion/synthetic_master_index.csv', 'synth_template': os.environ.get('SVR_TEMPLATE_INDEX', f'{REPO}/data/synthetic_data_template_transfer/synthetic_master_index.csv')}
ONLY = [s for s in os.environ.get('SVR_ONLY', '').split(',') if s]
OUT_DIR = f'{REPO}/models/braak_seg3d/synth_vs_real'
SUVR_THRESH = 1.3
OCC_THRESHOLDS = (1.2, 1.3, 1.5, 2.0)
QUANTILES = (0.5, 0.9, 0.95, 0.99)
NOISE_SIGMA_VOX = 2.0
BRAIN_ERODE_VOX = 3
MIN_CC_VOX = 27
DELTA_EPS = 0.02
CEREB_CORTEX_LABELS = (8, 47)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_WORKERS = 24
CHUNK = 12
LIMIT_GROUPS = int(os.environ.get('SVR_LIMIT_GROUPS', '0')) or None
ROI_COLS = [f'roi_braak{k}' for k in range(1, 7)]

@lru_cache(maxsize=None)
def find_seg(mri_file):
    d = os.path.dirname(str(mri_file))
    for name in ('PET2MR_aparc+aseg.nii.gz', 'aparc+aseg.nii.gz'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return ''

def build_jobs():
    real = pd.read_csv(REAL_CSV, dtype=str, keep_default_na=False)
    split_of = {(r.subject_id, r.scan_identifier): r.split for r in real.itertuples()}
    jobs = []
    for i, r in real.iterrows():
        jobs.append(dict(dataset='real', row=i, subject_id=r.subject_id, scan_id=r.scan_identifier, source=r.source, label=int(r.braak_label), split=r.split, pipeline='real', typical='', did_removal='', subject_braak=int(r.braak_label), pet=r.suvr_pet_file, src_pet=r.suvr_pet_file, rois=tuple((r[c] for c in ROI_COLS)), brain=r.brain_mask_file, seg=find_seg(r.mri_file), mod_mask='', label_path=''))
    for name, path in SYNTH_SETS.items():
        if not os.path.exists(path):
            print(f'  {name}: no index at {path}, skipped')
            continue
        s = pd.read_csv(path, dtype=str, keep_default_na=False)
        for i, r in s.iterrows():
            key = (r.original_subject_id, r.original_scan_id)
            jobs.append(dict(dataset=name, row=i, subject_id=r.original_subject_id, scan_id=r.original_scan_id, source=r.source, label=int(r.new_label), split=split_of.get(key, '?'), pipeline=r.pipeline, typical=r.typical, did_removal=r.did_removal, subject_braak=int(r.subject_braak) if r.subject_braak else -1, pet=r.synth_pet_path, src_pet=r.suvr_pet_file, rois=tuple((r[c] for c in ROI_COLS)), brain=r.brain_mask, seg=find_seg(r.mri_file), mod_mask=r.synth_mask_path, label_path=r.get('label_path', '')))
    return jobs

def make_groups(jobs):
    groups = {}
    for j in jobs:
        groups.setdefault((j['rois'], j['brain'], j['seg'], j['src_pet']), []).append(j)
    return sorted(groups.values(), key=len, reverse=True)

def make_chunks(groups):
    chunks = [g[a:a + CHUNK] for g in groups for a in range(0, len(g), CHUNK)]
    return sorted(chunks, key=len, reverse=True)

def _read(p, dtype=np.float32):
    return np.nan_to_num(np.asarray(nib.load(p).dataobj, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)

def _bbox(mask, margin=4):
    idx = (np.nonzero(mask.any(axis=(1, 2)))[0], np.nonzero(mask.any(axis=(0, 2)))[0], np.nonzero(mask.any(axis=(0, 1)))[0])
    return tuple((slice(max(int(i.min()) - margin, 0), int(i.max()) + margin + 1) for i in idx))

def read_group_masks(j):
    rois = np.stack([_read(p) > 0.5 for p in j['rois']])
    brain = _read(j['brain']) > 0
    if j['seg']:
        cereb = np.isin(np.asarray(nib.load(j['seg']).dataobj), CEREB_CORTEX_LABELS)
    else:
        cereb = np.zeros_like(brain)
    union = rois.any(axis=0)
    bb, ubb = (_bbox(brain), _bbox(union))
    return dict(rois=rois, brain=brain, cereb=cereb, union=union, bb=bb, ubb=ubb, brain_er_bb=ndimage.binary_erosion(brain[bb], iterations=BRAIN_ERODE_VOX), src=_read(j['src_pet']), vox_ml=float(np.prod(nib.load(j['src_pet']).header.get_zooms()[:3])) / 1000.0)

def read_scan_files(j):
    out = {'pet': None if j['pet'] == j['src_pet'] else _read(j['pet'])}
    if j['label_path'] and os.path.exists(j['label_path']):
        out['label'] = np.rint(_read(j['label_path'])).astype(np.int8)
    if j['mod_mask'] and os.path.exists(j['mod_mask']):
        out['mod'] = _read(j['mod_mask']) > 0
    return out

def _quantiles(v, qs=QUANTILES):
    s = torch.sort(v).values
    pos = torch.tensor(qs, device=v.device, dtype=torch.float64) * (v.numel() - 1)
    lo, hi = (pos.floor().long(), pos.ceil().long())
    w = (pos - lo).to(s.dtype)
    return s[lo] * (1 - w) + s[hi] * w

def region_stats(v, prefix, acc, mu=None, sd=None, full=True):
    acc[f'{prefix}_nvox'] = torch.tensor(float(v.numel()), device=v.device)
    if v.numel() == 0:
        return
    vd = v.double()
    m = vd.mean()
    acc[f'{prefix}_mean'] = m
    if full:
        q = _quantiles(v)
        for name, val in zip(('median', 'p90', 'p95', 'p99'), q):
            acc[f'{prefix}_{name}'] = val
        for t in OCC_THRESHOLDS:
            acc[f'{prefix}_occ{int(round(t * 10)):02d}'] = (v >= t).double().mean()
        acc[f'{prefix}_load13'] = (vd - SUVR_THRESH).clamp_min(0).mean()
    else:
        acc[f'{prefix}_p95'] = _quantiles(v, (0.95,))[0]
        acc[f'{prefix}_occ13'] = (v >= SUVR_THRESH).double().mean()
    if mu is not None:
        acc[f'{prefix}_zmean'] = (m - mu) / (sd + 1e-06)

def _gauss_kernel(sigma, device):
    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum(), r)

def gaussian3d(x, sigma):
    k, r = _gauss_kernel(sigma, x.device)
    y = x[None, None]
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = k.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = r
        y = F.conv3d(F.pad(y, pad, mode='reflect'), k.view(shape))
    return y[0, 0]

def to_gpu_group(M):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE, non_blocking=True)
    return dict(rois=t(M['rois']), brain=t(M['brain']), cereb=t(M['cereb']), union=t(M['union']), src=t(M['src']), brain_er_bb=t(M['brain_er_bb']))

@torch.no_grad()
def scan_features(j, M, G, files):
    t0 = time.time()
    out = {k: j[k] for k in ('dataset', 'row', 'subject_id', 'scan_id', 'source', 'label', 'split', 'pipeline', 'typical', 'did_removal', 'subject_braak', 'pet')}
    raw_np = M['src'] if files['pet'] is None else files['pet']
    if raw_np.shape != M['brain'].shape:
        raise ValueError(f"shape {raw_np.shape} != mask {M['brain'].shape}")
    raw = G['src'] if files['pet'] is None else torch.from_numpy(raw_np).to(DEVICE, non_blocking=True)
    acc = {}
    nz = raw[raw > 0].double()
    mu, sd = (nz.mean(), nz.std(correction=0))
    acc.update(znorm_mu=mu, znorm_sd=sd, fov_pos_frac=torch.tensor(nz.numel() / raw.numel(), device=raw.device))
    rois, brain, union = (G['rois'], G['brain'], G['union'])
    for k in range(6):
        region_stats(raw[rois[k]], f'roi{k + 1}', acc, mu, sd)
    region_stats(raw[brain], 'brain', acc, mu, sd)
    region_stats(raw[brain & ~union], 'offroi', acc, mu, sd)
    region_stats(raw[(raw > 0) & ~brain], 'extra', acc, full=False)
    region_stats(raw[G['cereb']], 'cereb', acc, full=False)
    crop = raw[M['bb']]
    hp = crop - gaussian3d(crop, NOISE_SIGMA_VOX)
    acc['noise_brain'] = hp[G['brain_er_bb']].double().std(correction=0)
    cb = G['cereb'][M['bb']]
    if bool(cb.any()):
        acc['noise_cereb'] = hp[cb].double().std(correction=0)
    if files['pet'] is not None:
        d = raw - G['src']
        ad = d.abs()
        off = brain & ~union
        extra = ((raw > 0) | (G['src'] > 0)) & ~brain
        acc.update(d_brain_absmean=ad[brain].double().mean(), d_brain_changed_frac=(ad[brain] > DELTA_EPS).double().mean(), d_offroi_absmean=ad[off].double().mean(), d_offroi_changed_frac=(ad[off] > DELTA_EPS).double().mean(), d_extra_absmean=ad[extra].double().mean())
        for k in range(6):
            acc[f'd_roi{k + 1}_mean'] = d[rois[k]].double().mean()
    if 'mod' in files:
        mm = torch.from_numpy(files['mod']).to(DEVICE)
        n_mm = mm.sum().double()
        acc['mod_nvox'] = n_mm
        if n_mm.item() > 0:
            acc.update(mod_in_union=(mm & union).sum() / n_mm, mod_in_brain=(mm & brain).sum() / n_mm, mod_hot=(raw[mm] >= SUVR_THRESH).double().mean())
    if 'label' in files:
        lab = torch.from_numpy(files['label']).to(DEVICE)
        counts = torch.stack([(lab == s).sum() for s in range(1, 7)]).tolist()
        present = [s for s in range(1, 7) if counts[s - 1] > 0]
        for s in range(1, 7):
            out[f'lab{s}_nvox'] = int(counts[s - 1])
            if counts[s - 1]:
                m = lab == s
                n_s = float(counts[s - 1])
                acc[f'lab{s}_in_roi'] = (m & rois[s - 1]).sum() / n_s
                acc[f'lab{s}_in_brain'] = (m & brain).sum() / n_s
                v = raw[m]
                acc[f'lab{s}_hot'] = (v >= SUVR_THRESH).double().mean()
                acc[f'lab{s}_mean'] = v.double().mean()
        out.update(lab_present=','.join(map(str, present)), lab_max=max(present, default=0), lab_nvox=int(sum(counts)))
    out['has_label_file'] = 'label' in files
    keys = list(acc)
    vals = torch.stack([acc[k].double().reshape(()) for k in keys]).cpu().numpy()
    out.update(zip(keys, vals.tolist()))
    for k in [k for k in keys if k.endswith('_nvox')]:
        out[k] = int(out[k])
    if files['pet'] is None:
        out.update(d_brain_absmean=0.0, d_brain_changed_frac=0.0, d_offroi_absmean=0.0, d_offroi_changed_frac=0.0, d_extra_absmean=0.0, **{f'd_roi{k}_mean': 0.0 for k in range(1, 7)})
    ub = M['ubb']
    hot = (raw_np[ub] >= SUVR_THRESH) & M['union'][ub]
    lab_cc, n = ndimage.label(hot)
    sizes = np.bincount(lab_cc.ravel())[1:] if n else np.array([], dtype=np.int64)
    big = sizes[sizes >= MIN_CC_VOX]
    vox_ml = M['vox_ml']
    out.update(hot_total_ml=float(hot.sum() * vox_ml), hot_ncc=int(big.size), hot_largest_ml=float(big.max() * vox_ml) if big.size else 0.0, hot_ccmean_ml=float(big.mean() * vox_ml) if big.size else 0.0)
    out['secs'] = round(time.time() - t0, 3)
    return out

def _error_row(j, msg):
    return dict(dataset=j['dataset'], row=j['row'], pet=j['pet'], error=msg)

def process_chunk(chunk):
    torch.set_num_threads(1)
    try:
        M = read_group_masks(chunk[0])
        G = to_gpu_group(M)
    except Exception as e:
        return [_error_row(j, f'masks: {e!r}') for j in chunk]
    rows = []
    for j in chunk:
        try:
            rows.append(scan_features(j, M, G, read_scan_files(j)))
        except Exception as e:
            rows.append(_error_row(j, repr(e)))
    return rows

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = build_jobs()
    if ONLY:
        jobs = [j for j in jobs if j['dataset'] in ONLY]
    groups = make_groups(jobs)
    if LIMIT_GROUPS:
        groups = groups[-LIMIT_GROUPS:]
    chunks = make_chunks(groups)
    n_scans = sum((len(c) for c in chunks))
    print(f"{len(jobs)} rows ({pd.Series([j['dataset'] for j in jobs]).value_counts().to_dict()}) -> {len(groups)} source scans, {len(chunks)} tasks, {n_scans} scans | device={DEVICE}, {N_WORKERS} workers")
    rows, t0, next_report = ([], time.time(), 100)
    with mp.get_context('spawn').Pool(N_WORKERS) as pool:
        for res in pool.imap_unordered(process_chunk, chunks):
            rows.extend(res)
            if len(rows) >= next_report or len(rows) == n_scans:
                next_report += 100
                el = time.time() - t0
                print(f'  {len(rows)}/{n_scans} scans  {el / 60:.1f} min elapsed  ~{el / len(rows) * (n_scans - len(rows)) / 60:.1f} min left', flush=True)
    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, 'features_TEST.csv' if LIMIT_GROUPS else 'features.csv')
    if ONLY and (not LIMIT_GROUPS) and os.path.exists(out_csv):
        old = pd.read_csv(out_csv, low_memory=False)
        df = pd.concat([old[~old['dataset'].isin(ONLY)], df], ignore_index=True)
    df = df.sort_values(['dataset', 'row']).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    n_err = int(df['error'].notna().sum()) if 'error' in df.columns else 0
    print(f'\n{len(df)} rows -> {out_csv}  ({n_err} errors, {(time.time() - t0) / 60:.1f} min)')
    if n_err:
        print(df.loc[df['error'].notna(), ['dataset', 'row', 'pet', 'error']].head(20).to_string())
if __name__ == '__main__':
    main()
