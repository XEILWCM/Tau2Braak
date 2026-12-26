import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.braak_mriless.anatomy_d3pm import CROP, FOV, K, AnatomyUNet, _blur, gumbel_argmax, normalise, rotation
FLIP_P = 0.5
ELASTIC_P, ELASTIC_MAX_MM, ELASTIC_CTRL = (0.5, 4.0, (6, 7, 6))
VOXEL_MM = 2.0

def kappa(tau):
    return tau

def path_sample(x1, tau, gen=None):
    k = kappa(tau).view(-1, *[1] * (x1.dim() - 1))
    keep = torch.rand(x1.shape, device=x1.device, generator=gen) < k
    return torch.where(keep, x1, torch.randint(0, K, x1.shape, device=x1.device, generator=gen))

class SelfCondUNet(AnatomyUNet):

    def __init__(self, **kw):
        super().__init__(**kw)
        self.stem = nn.Conv3d(2 * K + 4, self.stem.out_channels, 3, padding=1)

    def forward(self, x_onehot, sc, pet, pos, tau):
        return super().forward(torch.cat([x_onehot, sc], 1), pet, pos, 1 - tau, 1.0)

def _crop_grid(center, R, scale, disp):
    B, dev = (center.shape[0], center.device)
    off = [torch.arange(n, device=dev, dtype=torch.float32) - (n - 1) / 2 for n in CROP]
    g = torch.stack(torch.meshgrid(*off, indexing='ij'), -1).view(1, -1, 3).expand(B, -1, -1)
    g = torch.einsum('bij,bnj->bni', R, g * scale.view(B, 1, 1))
    g = g + disp.reshape(B, -1, 3) + center.view(B, 1, 3)
    g = 2 * g / (FOV - 1) - 1
    return g.flip(-1).view(B, *CROP, 3)

def elastic_field(B, dev, gen):
    ctrl = (torch.rand(B, 3, *ELASTIC_CTRL, device=dev, generator=gen) * 2 - 1) * (ELASTIC_MAX_MM / VOXEL_MM)
    on = (torch.rand(B, device=dev, generator=gen) < ELASTIC_P).float()
    strength = torch.rand(B, device=dev, generator=gen) * on
    field = F.interpolate(ctrl, size=CROP, mode='trilinear', align_corners=True) * strength.view(B, 1, 1, 1, 1)
    return field.permute(0, 2, 3, 4, 1)

def make_inputs_train(pet_fov, lab_fov, center, gen):
    B, dev = (pet_fov.shape[0], pet_fov.device)
    flip = torch.rand(B, device=dev, generator=gen) < FLIP_P
    if flip.any():
        pet_fov = torch.where(flip.view(B, 1, 1, 1), pet_fov.flip(1), pet_fov)
        lab_fov = torch.where(flip.view(B, 1, 1, 1), lab_fov.flip(1), lab_fov)
        center = center.clone()
        center[flip, 0] = FOV - 1 - center[flip, 0]
    R = rotation((torch.rand(B, 3, device=dev, generator=gen) * 2 - 1) * math.radians(10))
    scale = 0.92 + 0.16 * torch.rand(B, device=dev, generator=gen)
    center = center + (torch.rand(B, 3, device=dev, generator=gen) * 2 - 1) * 4
    grid = _crop_grid(center, R, scale, elastic_field(B, dev, gen))
    pet = F.grid_sample(pet_fov[:, None].float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    pet = pet * torch.exp((torch.rand(B, 1, 1, 1, 1, device=dev, generator=gen) * 2 - 1) * math.log(3))
    sig = torch.rand(B, device=dev, generator=gen) * 0.8
    pet = torch.stack([_blur(p, float(s)) for p, s in zip(pet, sig)])
    pet = normalise(pet)
    pet = pet + torch.randn(pet.shape, device=dev, generator=gen) * (torch.rand(B, 1, 1, 1, 1, device=dev, generator=gen) * 0.05)
    lab = F.grid_sample(lab_fov[:, None].float(), grid, mode='nearest', padding_mode='zeros', align_corners=True)[:, 0].long()
    return (pet, lab)

def one_hot(x):
    return F.one_hot(x, K).movedim(-1, 1).float()

@torch.no_grad()
def sample_dfm(model, pet, pos, steps=4, gen=None, temp=1.0):
    B = pet.shape[0]
    x = torch.randint(0, K, (B, *CROP), device=pet.device, generator=gen)
    sc = torch.zeros(B, K, *CROP, device=pet.device)
    taus = torch.linspace(0, 1, steps + 1, device=pet.device)
    p1 = None
    for i in range(steps):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(one_hot(x), sc, pet, pos, taus[i].expand(B))
        p1 = F.softmax(logits.float(), 1)
        sc = p1
        if i == steps - 1:
            return (p1.argmax(1), p1)
        k0, k1 = (kappa(taus[i]), kappa(taus[i + 1]))
        lam = float((k1 - k0) / (1 - k0))
        draw = gumbel_argmax(torch.log(p1.clamp(min=1e-12)) / temp, gen)
        x = torch.where(torch.rand(x.shape, device=x.device, generator=gen) < lam, draw, x)
    return (x, p1)
