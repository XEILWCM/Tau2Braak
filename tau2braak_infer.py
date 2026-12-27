import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path
REPO = Path(__file__).resolve().parent
STAGES = ['0', 'I', 'II', 'III', 'IV', 'V', 'VI']
_RULE = None

def _init_worker():
    global _RULE
    os.environ['OMP_NUM_THREADS'] = '1'
    from models.braak_mriless.rule_on_anatomy import rule_stage
    _RULE = rule_stage

def _rule(job):
    import numpy as np
    name, shape, m = job
    shm = shared_memory.SharedMemory(name=name)
    try:
        suvr = np.ndarray(shape, np.float32, buffer=shm.buf)
        return int(_RULE(suvr, m.repeat(2, 0).repeat(2, 1).repeat(2, 2), 1.0)['stage'])
    finally:
        shm.close()

def main():
    ap = argparse.ArgumentParser(description='Tau2Braak: MRI-free Braak staging from one Tau-PET scan')
    ap.add_argument('--pet', required=True, help='Tau-PET NIfTI, 1 mm, 256^3 (SUV or SUVR)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fold', type=int, default=0, help="which cross-validation fold's models to use")
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--temp', type=float, default=1.5, help="the rule rollouts' sampling temperature")
    ap.add_argument('--weights', default=str(REPO / 'weights'), help='folder with tau2braak_f<fold>.json and the checkpoints it names')
    a = ap.parse_args()
    wdir = Path(a.weights)
    const = json.load(open(wdir / f'tau2braak_f{a.fold}.json'))
    for f in (const['dfm'], const['cnn']):
        if not (wdir / f).exists():
            raise SystemExit(f'{wdir / f} not found: the trained weights are not public at this time (see weights/README.md)')
    sys.path.insert(0, str(REPO))
    pool = mp.get_context('fork').Pool(a.samples, initializer=_init_worker)
    t_all = time.time()
    print('Tau2Braak: MRI-free Braak staging from Tau-PET', flush=True)
    import nibabel as nib
    import numpy as np
    import pandas as pd
    import torch
    from models.braak_mriless.anatomy_d3pm import make_inputs, position_channels
    from models.braak_mriless.anatomy_data import pool_pet
    from models.braak_mriless.anatomy_dfm import SelfCondUNet, sample_dfm
    from models.braak_mriless.dfm_phase2 import load
    from models.braak_mriless.eval_cv_epochs import cum_all
    from models.braak_mriless.eval_ensemble import load_cnn_file
    from models.braak_mriless.eval_mriless_staging import braak_of, paste, to_1mm
    from models.braak_mriless.rule_on_anatomy import pseudo_aparc
    from models.braak_seg3d import hotspot_rule as HR
    from models.braak_mriless.suvr_reference import reference_value, up2
    from models.masked_attention_classification_3d.label_prior import class_probs
    dev = torch.device('cuda')
    sync = torch.cuda.synchronize
    t0 = time.time()
    img = nib.load(a.pet)
    vol = np.asarray(img.dataobj, dtype=np.float32)
    assert vol.shape == (256, 256, 256), 'expects the 1 mm, 256^3 preprocessed space'
    dfm, _ = load(wdir / const['dfm'], SelfCondUNet)
    run, ep = (const['network'], int(const['epoch']))
    cnn = load_cnn_file(wdir / const['cnn'])
    pi_train, pi_real = (np.array(const['prior_train']), np.array(const['prior_real']))
    c = float(const['suvr_constant'])
    pet1 = torch.from_numpy(vol).to(dev)
    pet2 = torch.from_numpy(np.asarray(pool_pet(vol), np.float32)).to(dev)[None]
    pet_c, _, center = make_inputs(pet2)
    with torch.inference_mode():
        zk = torch.zeros((a.samples, 128, 128, 128), dtype=torch.uint8, device=dev)
        sample_dfm(dfm, pet_c.expand(a.samples, -1, -1, -1, -1).contiguous(), position_channels(a.samples, dev), steps=1, gen=torch.Generator(device=dev).manual_seed(0))
        cum_all([cnn], pet1, [braak_of(to_1mm(m)) for m in zk])
        zk[:, 60:68, 60:68, 60:68] = 8
        reference_value(pet1, up2(zk))
    sync()
    print(f'[1/6] Loaded Tau-PET (1 mm, 256^3) and fold-{a.fold} models'.ljust(58) + f'{time.time() - t0:5.1f} s', flush=True)
    t0 = time.time()
    with torch.inference_mode():
        pred, _ = sample_dfm(dfm, pet_c.expand(a.samples, -1, -1, -1, -1).contiguous(), position_channels(a.samples, dev), steps=a.steps, gen=torch.Generator(device=dev).manual_seed(a.seed))
        fov = torch.stack([paste(p, center[0]) for p in pred])
    sync()
    t_samp = time.time() - t0
    print(f'[2/6] Sampled {a.samples} anatomies (discrete flow matching, {a.steps} steps)'.ljust(58) + f'{t_samp:5.1f} s', flush=True)
    t0 = time.time()
    with torch.inference_mode():
        S = reference_value(pet1, up2(fov))
        if not np.isfinite(S):
            S = float(np.nanmedian([reference_value(pet1, up2(f[None])) for f in fov]))
        if not np.isfinite(S):
            raise SystemExit('no cerebellar grey matter in any sampled anatomy: the SUVR reference cannot be computed for this scan')
        suvr = pet1 * (c / S)
    sync()
    t_ref = time.time() - t0
    print('[3/6] SUVR from the predicted cerebellar grey matter'.ljust(58) + f'{t_ref:5.1f} s', flush=True)
    t0 = time.time()
    with torch.inference_mode():
        maps = [braak_of(to_1mm(m)) for m in fov]
        cum = cum_all([cnn], suvr, maps)[0]
    cp = class_probs(pd.DataFrame(cum.mean(0)[None], columns=[f'p_gt{j}' for j in range(6)]))[0]
    cp = cp / cp.sum()
    cp = cp * (pi_real / pi_train)
    cp = cp / cp.sum()
    sync()
    t_stage = time.time() - t0
    stage = int(np.argmax(cp))
    print(f'[4/6] Staged with TauStageCNN ({a.samples} anatomies x 2 flips)'.ljust(58) + f'{t_stage:5.1f} s', flush=True)
    t0 = time.time()
    with torch.inference_mode():
        predT, _ = sample_dfm(dfm, pet_c.expand(a.samples, -1, -1, -1, -1).contiguous(), position_channels(a.samples, dev), steps=a.steps, gen=torch.Generator(device=dev).manual_seed(a.seed), temp=a.temp)
        fovT = torch.stack([paste(p, center[0]) for p in predT])
    sync()
    t_roll_s = time.time() - t0
    print(f'[5/6] Sampled {a.samples} more at temperature {a.temp:g} for rule rollouts'.ljust(58) + f'{t_roll_s:5.1f} s', flush=True)
    t0 = time.time()
    s_np = suvr.cpu().numpy()
    shm = shared_memory.SharedMemory(create=True, size=s_np.nbytes)
    try:
        np.ndarray(s_np.shape, np.float32, buffer=shm.buf)[:] = s_np
        maps = fovT.cpu().numpy()
        rolls = pool.map(_rule, [(shm.name, s_np.shape, maps[i]) for i in range(a.samples)])
    finally:
        shm.close()
        shm.unlink()
        pool.close()
    t_roll_r = time.time() - t0
    print(f'[6/6] Read the expert rule on each sample ({a.samples} CPU workers)'.ljust(58) + f'{t_roll_r:5.1f} s', flush=True)
    certified = len(set(rolls)) == 1
    final = rolls[0] if certified else stage
    with torch.inference_mode():
        cons2 = torch.mode(fov.long(), dim=0).values.to(torch.uint8)
        cons1 = to_1mm(cons2)
    smap = HR.stage_map()
    res = HR.label_scan(suvr.cpu().numpy(), pseudo_aparc(cons1.cpu().numpy(), smap), 1.0, smap, return_maps=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probs = {STAGES[j]: round(float(cp[j]), 4) for j in range(7)}
    json.dump({'stage': STAGES[final], 'certified': certified, 'rollouts': [STAGES[r] for r in rolls], 'network_stage': STAGES[stage], 'probabilities': probs, 'fold': a.fold, 'network': run, 'epoch': ep, 'samples': a.samples, 'steps': a.steps, 'temperature': a.temp, 'seconds': {'sampling': round(t_samp, 2), 'reference': round(t_ref, 2), 'staging': round(t_stage, 2), 'rollout_sampling': round(t_roll_s, 2), 'rollout_rule_reads_cpu': round(t_roll_r, 2)}}, open(out / 'stage.json', 'w'), indent=1)
    H = res.get('H', {})
    json.dump({'rule_stage': int(res['stage']), 'hotspot_ml': {STAGES[int(k)]: round(float(v), 3) for k, v in (H.items() if isinstance(H, dict) else enumerate(H, 1))}}, open(out / 'hotspots.json', 'w'), indent=1)
    braak1 = braak_of(cons1).cpu().numpy().astype(np.uint8)
    hot = np.zeros(vol.shape, np.uint8)
    cr = res['crop']
    hot[cr] = np.where(res['counted'], res['stage_voxels'], 0).astype(np.uint8)
    nib.save(nib.Nifti1Image(hot, img.affine), str(out / 'hotspot_regions.nii.gz'))
    nib.save(nib.Nifti1Image(braak1, img.affine), str(out / 'braak_regions.nii.gz'))
    np.savez_compressed(out / 'samples.npz', samples=fov.cpu().numpy())
    np.savez_compressed(out / f'samples_T{a.temp:g}.npz', samples=fovT.cpu().numpy())
    print('Stage probabilities:  ' + '  '.join((f'{s} {p:.2f}' for s, p in probs.items())), flush=True)
    print(f'Network stage: {STAGES[stage]}   (p = {cp[stage]:.2f})', flush=True)
    agree = max((rolls.count(r) for r in set(rolls)))
    print(f"Rule rollouts: {' '.join((STAGES[r] for r in rolls))}   ({agree}/{a.samples} agree)", flush=True)
    print(f'Braak stage: {STAGES[final]}   ' + ('(certified: all rollouts agree, no MRI needed)' if certified else '(flagged: rollouts split, refer for MRI)'), flush=True)
    print(f'Saved {out.name}/stage.json, braak_regions.nii.gz, hotspots.json', flush=True)
    print(f'Per scan: {t_samp + t_ref + t_stage + t_roll_s:.1f} s GPU + {t_roll_r:.1f} s CPU, no MRI, no FreeSurfer', flush=True)
if __name__ == '__main__':
    main()
