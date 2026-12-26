import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.braak_mriless.anatomy_d3pm import K, timestep_embedding
D, DEPTH, HEADS = (384, 8, 6)

def sincos_3d(shape, d, device):
    per = d // 6 * 2
    out = []
    for ax, n in enumerate(shape):
        pos = torch.arange(n, device=device, dtype=torch.float32)
        freq = torch.exp(-math.log(10000.0) * torch.arange(per // 2, device=device) / (per // 2))
        ang = pos[:, None] * freq[None]
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], 1)
        view = [1, 1, 1, per]
        view[ax] = n
        out.append(emb.view(*view).expand(*shape, per))
    e = torch.cat(out, -1).reshape(-1, 3 * per)
    return F.pad(e, (0, d - e.shape[1]))

class DiTBlock(nn.Module):

    def __init__(self, d, heads, mlp=4.0):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-06)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-06)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp)), nn.GELU(approximate='tanh'), nn.Linear(int(d * mlp), d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).unsqueeze(1).chunk(6, -1)
        B, N, Dm = x.shape
        h = self.n1(x) * (1 + sc1) + sh1
        q, k, v = self.qkv(h).view(B, N, 3, self.h, Dm // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, Dm)
        x = x + g1 * self.proj(a)
        x = x + g2 * self.mlp(self.n2(x) * (1 + sc2) + sh2)
        return x

class FiLMConv(nn.Module):

    def __init__(self, c, d):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.conv = nn.Conv3d(c, c, 3, padding=1)
        self.film = nn.Linear(d, 2 * c)

    def forward(self, x, cond):
        s, b = self.film(cond)[:, :, None, None, None].chunk(2, 1)
        return x + self.conv(F.silu(self.n(x) * (1 + s) + b))

class SelfCondDiT(nn.Module):

    def __init__(self, d=D, depth=DEPTH, heads=HEADS):
        super().__init__()
        cin = 2 * K + 4
        self.d = d
        self.temb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.stem2 = nn.Sequential(nn.Conv3d(cin, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv3d(64, 64, 3, padding=1))
        self.stem4 = nn.Sequential(nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv3d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv3d(128, 128, 3, padding=1))
        self.patch = nn.Conv3d(128, d, 2, stride=2)
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-06)
        self.up4 = nn.ConvTranspose3d(d, 128, 2, stride=2)
        self.dec4 = FiLMConv(128, d)
        self.up2 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.dec2 = FiLMConv(64, d)
        self.out = nn.Sequential(nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv3d(64, K, 3, padding=1))

    def forward(self, x_onehot, sc, pet, pos, tau):
        c = self.temb(timestep_embedding((1 - tau).float() * 1000, 256))
        h2 = self.stem2(torch.cat([x_onehot, sc, pet, pos], 1))
        h4 = self.stem4(h2)
        t = self.patch(h4)
        B, Dm, X, Y, Z = t.shape
        tok = t.flatten(2).transpose(1, 2) + sincos_3d((X, Y, Z), Dm, t.device).to(t.dtype)
        for blk in self.blocks:
            tok = blk(tok, c)
        t = self.norm(tok).transpose(1, 2).reshape(B, Dm, X, Y, Z)
        u4 = self.dec4(self.up4(t) + h4, c)
        u2 = self.dec2(self.up2(u4) + h2, c)
        return self.out(u2)
