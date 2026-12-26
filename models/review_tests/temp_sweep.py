import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.braak_mriless import predict_cv_maps as P
from models.braak_mriless.anatomy_d3pm import make_inputs, position_channels
from models.braak_mriless.anatomy_dfm import sample_dfm
from models.braak_mriless.common import load_folds
from models.braak_mriless.dfm_phase2 import DEV
from models.braak_mriless.eval_mriless_staging import paste
OUT = ROOT / 'data/review_tests/temp_sweep'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--temp', type=float, required=True)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--split', default='test', choices=['test', 'val'], help="internal rows: each fold's test scans (default) or its validation scans -> dfm_cv_f<k>_val/, for choosing the temperature on validation")
    ap.add_argument('--fold', type=int, default=0, help='external: the fold model (anatomy_dfm_cv_f<k>)')
    ap.add_argument('--ds', default='', help='adni | nacc: the external cohort, with the --fold model (seeds 1000 + ext_index); output T<temp>/dfm_cv_f<fold>_<ds>/')
    a = ap.parse_args()
    if a.ds:
        return run_external(a)
    folds = load_folds()
    real_pet = np.load(ROOT / 'data/mriless/anatomy_2mm_expert/real_pet.npy', mmap_mode='r')
    t0 = time.time()
    for k in range(5):
        model, _ = P.load_model(SimpleNamespace(run=f'anatomy_dfm_cv_f{k}', kind='dfm', ckpt='best.pt', K=a.K, steps=a.steps))
        dst = OUT / f'T{a.temp:.1f}' / (f'dfm_cv_f{k}' if a.split == 'test' else f'dfm_cv_f{k}_val')
        dst.mkdir(parents=True, exist_ok=True)
        for r in folds[folds[f'role_f{k}'] == a.split].itertuples():
            f = dst / f'{r.key}.npz'
            if f.exists():
                continue
            pet2 = torch.from_numpy(np.asarray(real_pet[r.real_index], np.float32)).to(DEV)[None]
            with torch.inference_mode():
                pet_c, _, center = make_inputs(pet2)
                gen = torch.Generator(device=DEV).manual_seed(1000 + int(r.real_index))
                pred = sample_dfm(model, pet_c.expand(a.K, -1, -1, -1, -1).contiguous(), position_channels(a.K, DEV), steps=a.steps, gen=gen, temp=a.temp)[0]
                fov = torch.stack([paste(p, center[0]) for p in pred])
                cons = torch.mode(fov, 0).values
            np.savez_compressed(f, samples=fov.cpu().numpy().astype(np.uint8), consensus=cons.cpu().numpy().astype(np.uint8))
        del model
        torch.cuda.empty_cache()
        print(f'T{a.temp:.1f} fold {k} done ({(time.time() - t0) / 60:.1f} min)', flush=True)

def run_external(a):
    from models.external.ext_eval_common import load_ext
    man, pet2, _ = load_ext(a.ds)
    model, _ = P.load_model(SimpleNamespace(run=f'anatomy_dfm_cv_f{a.fold}', kind='dfm', ckpt='best.pt', K=a.K, steps=a.steps))
    dst = OUT / f'T{a.temp:.1f}' / f'dfm_cv_f{a.fold}_{a.ds}'
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, r in enumerate(man.itertuples()):
        f = dst / f'{r.key}.npz'
        if f.exists():
            continue
        pet = torch.from_numpy(np.asarray(pet2[r.ext_index], np.float32)).to(DEV)[None]
        with torch.inference_mode():
            pet_c, _, center = make_inputs(pet)
            gen = torch.Generator(device=DEV).manual_seed(1000 + int(r.ext_index))
            pred = sample_dfm(model, pet_c.expand(a.K, -1, -1, -1, -1).contiguous(), position_channels(a.K, DEV), steps=a.steps, gen=gen, temp=a.temp)[0]
            fov = torch.stack([paste(p, center[0]) for p in pred])
            cons = torch.mode(fov, 0).values
        np.savez_compressed(f, samples=fov.cpu().numpy().astype(np.uint8), consensus=cons.cpu().numpy().astype(np.uint8))
        if (n + 1) % 100 == 0:
            print(f'T{a.temp:.1f} {a.ds} f{a.fold} {n + 1}/{len(man)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    print(f'T{a.temp:.1f} {a.ds} f{a.fold} done ({(time.time() - t0) / 60:.1f} min)', flush=True)
if __name__ == '__main__':
    main()
