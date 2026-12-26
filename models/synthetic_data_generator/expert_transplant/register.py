import os
import numpy as np
import torch
import torch.nn.functional as F
DEV = torch.device(os.environ.get('HT_DEVICE', 'cuda'))
DK = [i for i in range(1, 36) if i != 4]
ASEG = [2, 41, 4, 43, 5, 44, 7, 46, 8, 47, 10, 49, 11, 50, 12, 51, 13, 52, 14, 15, 16, 17, 53, 18, 54, 24, 26, 58, 28, 60, 31, 63]
LABELS = ASEG + [1000 + i for i in DK] + [2000 + i for i in DK]
NC = len(LABELS) + 1
N1 = 256
N2 = 128
SCHEDULE = ((8, 120, 0.6, 64), (24, 150, 0.3, 64), (48, 120, 0.2, 128))
SMOOTH = 1.0

def onehot2mm(seg):
    s = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.int64)).to(DEV)
    lut = torch.full((int(s.max().item()) + 2,), NC - 1, dtype=torch.long, device=DEV)
    lab = torch.tensor([l for l in LABELS if l < len(lut) - 1], device=DEV)
    lut[lab] = torch.tensor([LABELS.index(int(l)) for l in lab.tolist()], device=DEV)
    idx = lut[s.clamp(min=0, max=len(lut) - 1)]
    out = torch.empty((NC, N2, N2, N2), dtype=torch.float16, device=DEV)
    for c in range(NC):
        out[c] = F.avg_pool3d((idx == c).half()[None, None], 2)[0, 0]
    return out

def centres_2mm():
    r = torch.arange(N2, device=DEV, dtype=torch.float32) * 2 + 0.5
    g = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1)
    return g.reshape(-1, 3)

def centroids(oh, pts):
    w = oh[:-1].reshape(NC - 1, -1).float()
    vol = w.sum(1)
    return (w @ pts / vol.clamp(min=1e-06)[:, None], vol)

def fit_affine(oh_t, oh_s, pts):
    ct, vt = centroids(oh_t, pts)
    cs, vs = centroids(oh_s, pts)
    ok = (vt > 10) & (vs > 10)
    w = torch.sqrt(torch.minimum(vt[ok], vs[ok]))[:, None]
    X = torch.cat([ct[ok], torch.ones(int(ok.sum()), 1, device=DEV)], 1)
    A = torch.linalg.lstsq(X * w, cs[ok] * w).solution
    return A

def to_grid(p, n):
    step = N1 / n
    j = (p - (step - 1) / 2) / step
    g = j / (n - 1) * 2 - 1
    return g.flip(-1)

def upsample(u, n):
    return F.interpolate(u, size=(n, n, n), mode='trilinear', align_corners=True)

def soft_dice(a, b):
    inter = (a * b).flatten(1).sum(1)
    den = a.flatten(1).sum(1) + b.flatten(1).sum(1)
    present = b.flatten(1).sum(1) > 1
    return (2 * inter / den.clamp(min=1e-06))[present].mean()

def centres(n):
    step = N1 / n
    r = torch.arange(n, device=DEV, dtype=torch.float32) * step + (step - 1) / 2
    return torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)

def register(seg_t, seg_s, schedule=SCHEDULE, smooth=SMOOTH):
    oh_t, oh_s = (onehot2mm(seg_t), onehot2mm(seg_s))
    A = fit_affine(oh_t, oh_s, centres_2mm())
    levels = {}
    for n in sorted({lv[3] for lv in schedule} | {N2}):
        f = N2 // n
        ot = oh_t.float()[None] if f == 1 else F.avg_pool3d(oh_t.float()[None], f)
        os_ = oh_s.float()[None] if f == 1 else F.avg_pool3d(oh_s.float()[None], f)
        pts = centres(n)
        levels[n] = (ot, os_, torch.cat([pts, torch.ones(len(pts), 1, device=DEV)], 1) @ A)
    del oh_t, oh_s

    def warped(u, n):
        ot, os_, base = levels[n]
        p = base + upsample(u, n)[0].permute(1, 2, 3, 0).reshape(-1, 3)
        g = to_grid(p, n).reshape(1, n, n, n, 3)
        return (F.grid_sample(os_, g, mode='bilinear', padding_mode='zeros', align_corners=True), ot)
    with torch.no_grad():
        w, ot = warped(torch.zeros(1, 3, 2, 2, 2, device=DEV), N2)
        dice0 = float(soft_dice(w[0, :-1], ot[0, :-1]))
    u = torch.zeros(1, 3, schedule[0][0], schedule[0][0], schedule[0][0], device=DEV)
    for g, iters, lr, n in schedule:
        u = upsample(u.detach(), g).clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)
        for _ in range(iters):
            opt.zero_grad()
            w, ot = warped(u, n)
            d = soft_dice(w[0], ot[0])
            sm = sum(((torch.diff(u, dim=ax) ** 2).mean() for ax in (2, 3, 4))) * ((g - 1) / N1) ** 2
            loss = 1 - d + smooth * sm
            loss.backward()
            opt.step()
    with torch.no_grad():
        w, ot = warped(u, N2)
        dice1 = float(soft_dice(w[0, :-1], ot[0, :-1]))
        del levels, w, ot
        r = torch.arange(N1, device=DEV, dtype=torch.float32)
        P = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1)
        P = torch.cat([P, torch.ones(N1, N1, N1, 1, device=DEV)], -1) @ A
        P = P + upsample(u, N1)[0].permute(1, 2, 3, 0)
        J = jacobian_det(P)
        folded = float((J <= 0).float().mean())
        del J
        grid = to_grid(P, N1)[None]
    qc = dict(dice_affine=round(dice0, 4), dice_warp=round(dice1, 4), folded=folded)
    return (grid, qc)

def compose(a_t, b_s):
    f = b_s.permute(0, 4, 1, 2, 3)
    return F.grid_sample(f, a_t, mode='bilinear', padding_mode='border', align_corners=True).permute(0, 2, 3, 4, 1)

def jacobian_det(P):
    d = [torch.gradient(P[..., c]) for c in range(3)]
    J = torch.stack([torch.stack(d[c], -1) for c in range(3)], -2)
    return torch.linalg.det(J)

def warp(vol, grid, mode='bilinear', fill=0.0):
    v = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32)).to(DEV)[None, None]
    out = F.grid_sample(v - fill, grid, mode=mode, padding_mode='zeros', align_corners=True)[0, 0] + fill
    return out
