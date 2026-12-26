import torch
import torch.nn.functional as F
from models.braak_mriless.anatomy_d3pm import CROP, K
from models.braak_mriless.anatomy_dfm import one_hot

def to_state(x1):
    return 2 * one_hot(x1) - 1

def path_sample_rf(x1, t, gen=None):
    y1 = to_state(x1)
    y0 = torch.randn(y1.shape, device=y1.device, generator=gen)
    tt = t.view(-1, 1, 1, 1, 1)
    return (1 - tt) * y0 + tt * y1

@torch.no_grad()
def sample_rf(model, pet, pos, steps=6, gen=None):
    B = pet.shape[0]
    y = torch.randn((B, K, *CROP), device=pet.device, generator=gen)
    sc = torch.zeros(B, K, *CROP, device=pet.device)
    ts = torch.linspace(0, 1, steps + 1, device=pet.device)
    p1 = None
    for i in range(steps):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(y, sc, pet, pos, ts[i].expand(B))
        p1 = F.softmax(logits.float(), 1)
        sc = p1
        if i == steps - 1:
            break
        y1_hat = 2 * p1 - 1
        y = y + (ts[i + 1] - ts[i]) / (1 - ts[i]) * (y1_hat - y)
    return (p1.argmax(1), p1)
