import os
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
os.environ.setdefault('HT_DEVICE', os.environ.get('FC_DEVICE', 'cuda'))
import torch
from models.synthetic_data_generator.final_cv import common as C
from models.synthetic_data_generator.expert_transplant import register as R
ALPHA_MAX = 0.4

def hp_std(pet, seg):
    wm = ndi.binary_erosion(np.isin(seg, [2, 41]), iterations=3)
    return (float((pet - ndi.gaussian_filter(pet, 3.0))[wm].std()), float(pet[wm].mean()))

def restore_noise(warped, seg_t, native_std, native_wm_mean, rng):
    cur, wm_mean = hp_std(warped, seg_t)
    if cur >= native_std * 0.99 or cur <= 0:
        return (warped, 1.0)
    add = np.sqrt(max(native_std ** 2 - cur ** 2, 0.0))
    g = ndi.gaussian_filter(rng.standard_normal(warped.shape).astype(np.float32), 1.7)
    wm = ndi.binary_erosion(np.isin(seg_t, [2, 41]), iterations=3)
    g /= float((g - ndi.gaussian_filter(g, 3.0))[wm].std())
    scale = np.sqrt(np.clip(warped, 0.05, None) / max(wm_mean, 0.001))
    return ((warped + add * scale * g).astype(np.float32), cur / native_std)

def wm_core(seg):
    wm = np.isin(seg, [2, 41])
    out = np.zeros(seg.shape, bool)
    idx = np.argwhere(wm)
    if not len(idx):
        return out
    box = tuple((slice(max(int(a) - 2, 0), int(b) + 3) for a, b in zip(idx.min(0), idx.max(0))))
    out[box] = ndi.binary_erosion(wm[box], iterations=3)
    return out

def gauss_gpu(x, sigma):
    import torch.nn.functional as F
    r = int(4.0 * sigma + 0.5)
    k = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k /= k.sum()
    y = x[None, None]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = 2 * r + 1
        pad = [0] * 6
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r
        y = F.conv3d(F.pad(y, pad, mode='replicate'), k.view(shape))
    return y[0, 0]

def hp_std_gpu(x, wm):
    return (float((x - gauss_gpu(x, 3.0))[wm].std()), float(x[wm].mean()))

def restore_noise_gpu(w, wm, native_std, gen):
    cur, wm_mean = hp_std_gpu(w, wm)
    if cur >= native_std * 0.99 or cur <= 0:
        return (w, 1.0)
    add = float(np.sqrt(max(native_std ** 2 - cur ** 2, 0.0)))
    g = gauss_gpu(torch.randn(w.shape, generator=gen, device=w.device), 1.7)
    g /= float((g - gauss_gpu(g, 3.0))[wm].std())
    scale = torch.sqrt(torch.clamp(w, min=0.05) / max(wm_mean, 0.001))
    return (w + add * scale * g, cur / native_std)

def _field(hub, key, kind):
    return torch.from_numpy(np.load(C.field_file(hub, key, kind))).to(R.DEV).float()[None]

def nearest_index(g):
    n = R.N1
    ijk = torch.round((g[0].flip(-1) + 1) / 2 * (n - 1)).long()
    valid = ((ijk >= 0) & (ijk < n)).all(-1)
    ijk.clamp_(0, n - 1)
    return ((ijk[..., 0] * n + ijk[..., 1]) * n + ijk[..., 2], valid)

def take(vol, flat, valid):
    v = torch.from_numpy(np.ascontiguousarray(vol)).to(R.DEV).reshape(-1)
    return torch.where(valid, v[flat], torch.zeros((), dtype=v.dtype, device=R.DEV)).cpu().numpy()

def warp_candidates(S, T, hub, seed, pet_s, seg_s, native_std=None):
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=R.DEV).manual_seed(int(seed) % 2 ** 31)
    maps_s = {name: np.ascontiguousarray(np.asarray(nib.load(S[name]).dataobj), dtype=np.uint8) for name in ('expert_map', 'qc_map')}
    out = []
    with torch.no_grad():
        a_t, b_s = (_field(hub, T['key'], 'a'), _field(hub, S['key'], 'b'))
        grid = R.compose(a_t, b_s)
        del a_t, b_s
        sc = (float(T['vol']) / float(S['vol'])) ** (1 / 3)
        r1 = torch.arange(R.N1, device=R.DEV, dtype=torch.float32)
        P = torch.stack(torch.meshgrid(r1, r1, r1, indexing='ij'), -1)
        c = torch.tensor(T['centre'], device=R.DEV, dtype=torch.float32)
        q = R.to_grid(c + (P - c) * sc, R.N1)[None]
        del P
        grid = torch.nn.functional.grid_sample(grid.permute(0, 4, 1, 2, 3), q, mode='bilinear', padding_mode='border', align_corners=True).permute(0, 2, 3, 4, 1)
        flat, valid = nearest_index(grid)
        inside = torch.from_numpy(take(seg_s, flat, valid) > 0).to(R.DEV).reshape(-1)
        del flat, valid
        Xq = torch.cat([q[0].reshape(-1, 3), torch.ones(q[0].numel() // 3, 1, device=R.DEV)], 1)
        sel = torch.nonzero(inside)[:, 0]
        sel = sel[torch.randperm(len(sel), device=R.DEV, generator=gen)[:300000]]
        A = torch.linalg.lstsq(Xq[sel], grid[0].reshape(-1, 3)[sel]).solution
        affine = (Xq @ A).reshape(grid.shape)
        del q, Xq, inside, sel
        a0 = float(rng.uniform(0, ALPHA_MAX))
        for alpha in (a0, a0 / 2, 0.0):
            g = affine + alpha * (grid - affine)
            w = R.warp(pet_s, g)
            flat, valid = nearest_index(g)
            seg = take(seg_s, flat, valid).astype(np.int32)
            maps = [take(maps_s[n], flat, valid) for n in ('expert_map', 'qc_map')]
            ratio = 1.0
            if native_std is not None:
                w, ratio = restore_noise_gpu(w, torch.from_numpy(wm_core(seg)).to(R.DEV), native_std, gen)
            out.append((round(alpha, 4), w.cpu().numpy(), seg, maps[0], maps[1], round(ratio, 4)))
            del g, flat, valid, w
        del grid, affine
    if R.DEV.type == 'cuda':
        torch.cuda.empty_cache()
    return out
