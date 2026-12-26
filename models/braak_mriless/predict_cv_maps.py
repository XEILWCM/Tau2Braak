import argparse
import time
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from models.baselines.common import PRED, guarded
from models.baselines.rf_onehot.anatomy_rf import sample_rf
from models.braak_mriless.anatomy_data import pool_pet
from models.braak_mriless.anatomy_d3pm import K as NCLS, AnatomyUNet, UniformD3PM, make_inputs, position_channels, sample
from models.braak_mriless.anatomy_dfm import SelfCondUNet, sample_dfm
from models.braak_mriless.anatomy_dit import SelfCondDiT
from models.braak_mriless.common import OUT, REPO, load_folds
from models.braak_mriless.dfm_phase2 import DEV, load
from models.braak_mriless.eval_mriless_staging import paste
DATA = OUT / 'anatomy_2mm_expert'

def load_unet(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = AnatomyUNet().to(DEV)
    m.load_state_dict(ck['ema'])
    return (m.eval(), ck['config']['T'])

def load_model(a):
    if a.kind == 'rf':
        m = SelfCondUNet().to(DEV)
        m.load_state_dict(torch.load(REPO / 'data/baselines/rf_onehot/runs' / a.run / a.ckpt, map_location=DEV, weights_only=False)['ema'])
        return (m.eval(), None)
    run_dir = REPO / 'models/mriless_runs' / a.run
    if a.kind in ('dfm', 'dit'):
        return (load(run_dir / a.ckpt, SelfCondDiT if a.kind == 'dit' else SelfCondUNet)[0], None)
    if a.kind == 'd3pm':
        return load_unet(run_dir / a.ckpt)
    hist = pd.read_csv(run_dir / 'history.csv')
    saved = {int(p.stem[4:]) for p in run_dir.glob('iter*.pt')}
    hist = hist[hist['iter'].isin(saved)]
    it = int(hist.loc[hist.x0_best_score.idxmax(), 'iter'])
    print(f'{a.run}: checkpoint iter{it:06d}.pt (best validation score {hist.x0_best_score.max():.4f})', flush=True)
    return load_unet(run_dir / f'iter{it:06d}.pt')

@torch.inference_mode()
def predict(a, model, T, pet_c, gen):
    k = 1 if a.kind == 'seg' else a.K
    pet = pet_c.expand(k, -1, -1, -1, -1).contiguous()
    pos = position_channels(k, DEV)
    if a.kind in ('dfm', 'dit'):
        return sample_dfm(model, pet, pos, steps=a.steps, gen=gen)[0]
    if a.kind == 'rf':
        return sample_rf(model, pet, pos, steps=a.steps, gen=gen)[0]
    if a.kind == 'd3pm':
        return sample(model, UniformD3PM(T, DEV), pet, pos, steps=a.steps, gen=gen)[0]
    shape = (k, NCLS, *pet_c.shape[2:])
    z = torch.full(shape, 1.0 / NCLS, device=DEV) if a.kind == 'seg' else torch.randn(shape, device=DEV, generator=gen)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(z, pet, pos, torch.full((k,), T, device=DEV), T).argmax(1)

def predict_syntrain(a, model, T):
    man = pd.read_csv(REPO / 'data/cv/cnn_cache_v2' / f'synth_cvf{a.fold}_manifest.csv')
    if a.limit:
        man = man.head(a.limit)
    dst = PRED / f'{a.method}_cv_f{a.fold}_syntrain'
    todo = [r for r in man.itertuples() if not (dst / f'{r.sample_id}.npz').exists()]
    load = lambda r: pool_pet(np.asarray(nib.load(r.pet_path).dataobj, dtype=np.float32))
    times, t_start = ([], time.time())
    with ThreadPoolExecutor(4) as ex:
        for c in range(0, len(todo), 16):
            chunk = todo[c:c + 16]
            for r, pet_np in zip(chunk, ex.map(load, chunk)):
                pet2 = torch.from_numpy(pet_np.astype(np.float32)).to(DEV)[None]
                torch.cuda.synchronize()
                t0 = time.time()
                pet_c, _, center = make_inputs(pet2)
                pred = predict(a, model, T, pet_c, torch.Generator(device=DEV).manual_seed(2000000 + int(r.mm_index)))
                fov = torch.stack([paste(p, center[0]) for p in pred])
                cons = torch.mode(fov, 0).values
                torch.cuda.synchronize()
                times.append(dict(sample_id=r.sample_id, seconds=time.time() - t0, K=len(pred), steps=a.steps))
                np.savez_compressed(guarded(dst / f'{r.sample_id}.npz'), samples=fov.cpu().numpy(), consensus=cons.cpu().numpy())
            print(f'  {min(c + 16, len(todo))}/{len(todo)} synthetic scans ({(time.time() - t_start) / 60:.1f} min)', flush=True)
    if times:
        pd.DataFrame(times).to_csv(guarded(PRED / f'{a.method}_cv_f{a.fold}_syntrain_timing.csv'), index=False)
    print('done', dst, f'{len(man)} synthetic training scans', flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--method', required=True, help='output prefix: <method>_cv_f<fold>')
    ap.add_argument('--kind', default='dfm', choices=['dfm', 'dit', 'd3pm', 'seg', 'gan', 'rf'])
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--steps', type=int, default=0, help='0 = the default: 6 (dfm, dit) or 25 (d3pm)')
    ap.add_argument('--split', default='test', choices=['test', 'val', 'syntrain'], help="val (opt-in): the fold's VALIDATION scans, saved to <method>_cv_f<k>_val, only for the reference calibration (mrifree_reference.factors_val); syntrain (opt-in): the fold's synthetic CNN training scans, saved to <method>_cv_f<k>_syntrain")
    ap.add_argument('--limit', type=int, default=0, help='syntrain smoke test: the first N synthetic scans only')
    a = ap.parse_args()
    a.steps = a.steps or (25 if a.kind == 'd3pm' else 6)
    model, T = load_model(a)
    if a.split == 'syntrain':
        predict_syntrain(a, model, T)
        return
    folds = load_folds()
    test = folds[folds.test_fold == a.fold] if a.split == 'test' else folds[folds[f'role_f{a.fold}'] == 'val']
    sfx = '' if a.split == 'test' else '_val'
    real_pet = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    dst = PRED / f'{a.method}_cv_f{a.fold}{sfx}'
    times = []
    for r in test.itertuples():
        f = dst / f'{r.key}.npz'
        if f.exists():
            continue
        pet2 = torch.from_numpy(np.asarray(real_pet[r.real_index], np.float32)).to(DEV)[None]
        torch.cuda.synchronize()
        t0 = time.time()
        pet_c, _, center = make_inputs(pet2)
        pred = predict(a, model, T, pet_c, torch.Generator(device=DEV).manual_seed(1000 + int(r.real_index)))
        fov = torch.stack([paste(p, center[0]) for p in pred])
        cons = torch.mode(fov, 0).values
        torch.cuda.synchronize()
        times.append(dict(key=r.key, seconds=time.time() - t0, K=len(pred), steps=a.steps))
        np.savez_compressed(guarded(f), samples=fov.cpu().numpy(), consensus=cons.cpu().numpy())
    if times:
        pd.DataFrame(times).to_csv(guarded(PRED / f'{a.method}_cv_f{a.fold}{sfx}_timing.csv'), index=False)
    print('done', dst, f'{len(test)} {a.split} scans', flush=True)
if __name__ == '__main__':
    main()
