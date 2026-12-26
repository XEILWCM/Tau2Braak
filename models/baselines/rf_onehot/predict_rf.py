import argparse
import numpy as np
import torch
from models.baselines.common import center_of, load_case, manifest, save_maps
from models.baselines.rf_onehot.anatomy_rf import sample_rf
from models.braak_mriless.anatomy_d3pm import position_channels
from models.braak_mriless.anatomy_dfm import SelfCondUNet
DEV = torch.device('cuda')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('method')
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--split', default='val')
    ap.add_argument('--keys', default='')
    a = ap.parse_args()
    model = SelfCondUNet().to(DEV)
    model.load_state_dict(torch.load(a.checkpoint, map_location=DEV, weights_only=False)['ema'])
    model.eval()
    man = manifest()
    rows = man[(man.kind == 'real') & (man.split == a.split)]
    if a.keys:
        rows = rows[rows.key.isin(a.keys.split(','))]
    for r in rows.itertuples():
        pet = torch.from_numpy(load_case(r.case)[0]).to(DEV)[None, None]
        gen = torch.Generator(device=DEV).manual_seed(1000 + int(r.real_index))
        pred, _ = sample_rf(model, pet.expand(a.K, -1, -1, -1, -1).contiguous(), position_channels(a.K, DEV), steps=a.steps, gen=gen)
        save_maps(a.method, r.key, pred.cpu().numpy().astype(np.uint8), center_of(r))
    print(f'{len(rows)} scans -> data/baselines/predictions/{a.method}', flush=True)
if __name__ == '__main__':
    main()
