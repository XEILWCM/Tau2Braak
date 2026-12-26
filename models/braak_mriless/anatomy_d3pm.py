import math
import torch
import torch.nn as nn
import torch.nn.functional as F
K = 10
CROP = (96, 112, 96)
FOV = 128

class UniformD3PM:

    def __init__(self, T=100, device='cuda'):
        s = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        self.T = T
        self.abar = (f / f[0]).clamp(min=1e-06).float().to(device)

    def q_sample(self, x0, t):
        ab = self.abar[t].view(-1, *[1] * (x0.dim() - 1))
        keep = torch.rand(x0.shape, device=x0.device) < ab
        return torch.where(keep, x0, torch.randint_like(x0, K))

    def posterior_logits(self, p0, xt, t, s):
        a_ts = (self.abar[t] / self.abar[s]).view(-1, *[1] * (p0.dim() - 1))
        ab_s = self.abar[s].view(-1, *[1] * (p0.dim() - 1))
        onehot = F.one_hot(xt, K).movedim(-1, 1).float()
        fact1 = a_ts * onehot + (1 - a_ts) / K
        fact2 = ab_s * p0 + (1 - ab_s) / K
        return torch.log((fact1 * fact2).clamp(min=1e-12))

def gumbel_argmax(logits, gen=None):
    u = torch.rand(logits.shape, device=logits.device, generator=gen).clamp(1e-09, 1 - 1e-09)
    return (logits - torch.log(-torch.log(u))).argmax(1)

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

class ResBlock(nn.Module):

    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1, self.c1 = (nn.GroupNorm(8, cin), nn.Conv3d(cin, cout, 3, padding=1))
        self.t = nn.Linear(temb, 2 * cout)
        self.n2, self.c2 = (nn.GroupNorm(8, cout), nn.Conv3d(cout, cout, 3, padding=1))
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(temb)[:, :, None, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        return self.c2(F.silu(h)) + self.skip(x)

class Attention(nn.Module):

    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm, self.heads = (nn.GroupNorm(8, ch), heads)
        self.qkv, self.proj = (nn.Conv3d(ch, 3 * ch, 1), nn.Conv3d(ch, ch, 1))

    def forward(self, x):
        B, C, D, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, D * H * W).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(o.transpose(-1, -2).reshape(B, C, D, H, W))

class AnatomyUNet(nn.Module):

    def __init__(self, base=32, mults=(1, 2, 4, 8), temb=128):
        super().__init__()
        chs = [base * m for m in mults]
        self.temb_dim = temb
        self.temb = nn.Sequential(nn.Linear(temb, temb * 2), nn.SiLU(), nn.Linear(temb * 2, temb))
        self.stem = nn.Conv3d(K + 4, chs[0], 3, padding=1)
        self.down, self.pool = (nn.ModuleList(), nn.ModuleList())
        c = chs[0]
        for i, ch in enumerate(chs):
            self.down.append(nn.ModuleList([ResBlock(c, ch, temb), ResBlock(ch, ch, temb)]))
            c = ch
            if i < len(chs) - 1:
                self.pool.append(nn.Conv3d(ch, ch, 3, stride=2, padding=1))
        self.mid1, self.attn, self.mid2 = (ResBlock(c, c, temb), Attention(c), ResBlock(c, c, temb))
        self.up, self.upconv = (nn.ModuleList(), nn.ModuleList())
        for i in reversed(range(len(chs))):
            ch = chs[i]
            self.up.append(nn.ModuleList([ResBlock(c + ch, ch, temb), ResBlock(ch, ch, temb)]))
            c = ch
            if i > 0:
                self.upconv.append(nn.Conv3d(ch, chs[i - 1], 3, padding=1))
                c = chs[i - 1]
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv3d(chs[0], K, 3, padding=1))

    def forward(self, x_onehot, pet, pos, t, T):
        temb = self.temb(timestep_embedding(t.float() / T * 1000, self.temb_dim))
        h = self.stem(torch.cat([x_onehot, pet, pos], 1))
        skips = []
        for i, (r1, r2) in enumerate(self.down):
            h = r2(r1(h, temb), temb)
            skips.append(h)
            if i < len(self.pool):
                h = self.pool[i](h)
        h = self.mid2(self.attn(self.mid1(h, temb)), temb)
        for j, (r1, r2) in enumerate(self.up):
            h = r2(r1(torch.cat([h, skips.pop()], 1), temb), temb)
            if j < len(self.upconv):
                h = self.upconv[j](F.interpolate(h, scale_factor=2, mode='trilinear', align_corners=False))
        return self.out(h)

def head_com(pet):
    B = pet.shape[0]
    flat = pet.reshape(B, -1).float()
    thr = 0.2 * torch.quantile(flat[:, ::7], 0.99, dim=1)
    m = (pet.float() > thr.view(B, 1, 1, 1)).float()
    idx = [torch.arange(n, device=pet.device, dtype=torch.float32) for n in pet.shape[1:]]
    tot = m.sum((1, 2, 3)).clamp(min=1)
    return torch.stack([(m * idx[0].view(-1, 1, 1)).sum((1, 2, 3)) / tot, (m * idx[1].view(1, -1, 1)).sum((1, 2, 3)) / tot, (m * idx[2].view(1, 1, -1)).sum((1, 2, 3)) / tot], 1)

def rotation(angles):
    cx, cy, cz = torch.cos(angles).unbind(1)
    sx, sy, sz = torch.sin(angles).unbind(1)
    one, zero = (torch.ones_like(cx), torch.zeros_like(cx))
    Rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], 1).view(-1, 3, 3)
    Ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).view(-1, 3, 3)
    Rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], 1).view(-1, 3, 3)
    return Rz @ Ry @ Rx

def crop_grid(center, R=None, scale=None):
    B, dev = (center.shape[0], center.device)
    off = [torch.arange(n, device=dev, dtype=torch.float32) - (n - 1) / 2 for n in CROP]
    g = torch.stack(torch.meshgrid(*off, indexing='ij'), -1).view(1, -1, 3).expand(B, -1, -1)
    if scale is not None:
        g = g * scale.view(B, 1, 1)
    if R is not None:
        g = torch.einsum('bij,bnj->bni', R, g)
    g = g + center.view(B, 1, 3)
    g = 2 * g / (FOV - 1) - 1
    return g.flip(-1).view(B, *CROP, 3)

def position_channels(B, device):
    off = [torch.linspace(-1, 1, n, device=device) for n in CROP]
    g = torch.stack(torch.meshgrid(*off, indexing='ij'), 0)
    return g.unsqueeze(0).expand(B, -1, -1, -1, -1)

def normalise(pet_crop):
    B = pet_crop.shape[0]
    flat = pet_crop.reshape(B, -1)
    thr = 0.2 * torch.quantile(flat[:, ::5], 0.99, dim=1)
    med = torch.stack([torch.median(f[f > t]) if (f > t).any() else f.new_tensor(1.0) for f, t in zip(flat, thr)])
    return (pet_crop / med.clamp(min=1e-06).view(B, 1, 1, 1, 1)).clamp(0, 8)

def make_inputs(pet_fov, lab_fov=None, augment=False, gen=None, center=None):
    B, dev = (pet_fov.shape[0], pet_fov.device)
    if center is None:
        center = head_com(pet_fov)
    R = scale = None
    if augment:
        R = rotation((torch.rand(B, 3, device=dev, generator=gen) * 2 - 1) * math.radians(10))
        scale = 0.92 + 0.16 * torch.rand(B, device=dev, generator=gen)
        center = center + (torch.rand(B, 3, device=dev, generator=gen) * 2 - 1) * 4
    else:
        center = center.round() + 0.5
    grid = crop_grid(center, R, scale)
    pet = F.grid_sample(pet_fov[:, None].float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    if augment:
        pet = pet * torch.exp((torch.rand(B, 1, 1, 1, 1, device=dev, generator=gen) * 2 - 1) * math.log(3))
        sig = torch.rand(B, device=dev, generator=gen) * 0.8
        pet = torch.stack([_blur(p, float(s)) for p, s in zip(pet, sig)])
    pet = normalise(pet)
    if augment:
        pet = pet + torch.randn(pet.shape, device=dev, generator=gen) * (torch.rand(B, 1, 1, 1, 1, device=dev, generator=gen) * 0.05)
    lab = None
    if lab_fov is not None:
        lab = F.grid_sample(lab_fov[:, None].float(), grid, mode='nearest', padding_mode='zeros', align_corners=True)[:, 0].long()
    return (pet, lab, center)

def _blur(x, sigma):
    if sigma < 0.05:
        return x
    r = max(int(3 * sigma + 0.5), 1)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    y = x[None]
    for d in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + d] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        y = F.conv3d(F.pad(y, pad, mode='replicate'), k.view(shape))
    return y[0]

@torch.no_grad()
def sample(model, diff, pet, pos, steps=25, gen=None):
    B = pet.shape[0]
    x = torch.randint(0, K, (B, *CROP), device=pet.device, generator=gen)
    ts = torch.linspace(diff.T, 0, steps + 1, device=pet.device).round().long()
    p0 = None
    for i in range(steps):
        t, s = (ts[i].expand(B), ts[i + 1].expand(B))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(F.one_hot(x, K).movedim(-1, 1).float(), pet, pos, t, diff.T)
        p0 = F.softmax(logits.float(), 1)
        if int(ts[i + 1]) == 0:
            x = p0.argmax(1)
            break
        x = gumbel_argmax(diff.posterior_logits(p0, x, t, s), gen)
    return (x, p0)
