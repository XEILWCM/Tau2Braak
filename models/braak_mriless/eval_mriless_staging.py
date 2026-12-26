import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from models.braak_mriless.anatomy_d3pm import CROP, FOV, K, AnatomyUNet, UniformD3PM, make_inputs, position_channels, sample
from models.braak_mriless.common import G4, OUT, guarded, load_real
from models.braak_seg3d.synth_vs_real_features import find_seg
from models.braak_mriless.phase1_cnn_tolerance import channels, load_model as load_cnn
from models.braak_mriless.rule_on_anatomy import rule_stage
from models.synthetic_data_generator.topology_rule.common import MASK_DIR
DATA = OUT / 'anatomy_2mm'
DEV = torch.device('cuda')
CNN_BATCH = 2
RULE_WORKERS = 24

def paste(crop, center):
    full = torch.zeros((FOV,) * 3, dtype=torch.uint8, device=DEV)
    dst, src = ([], [])
    for c, n in zip(center.tolist(), CROP):
        lo = int(round(c - 0.5)) - (n // 2 - 1)
        a, b = (max(lo, 0), min(lo + n, FOV))
        dst.append(slice(a, b))
        src.append(slice(a - lo, b - lo))
    full[tuple(dst)] = crop[tuple(src)].to(torch.uint8)
    return full

def to_1mm(lab2):
    return lab2.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)

def braak_of(classes):
    return torch.where((classes >= 2) & (classes <= 7), classes - 1, torch.zeros_like(classes)).to(torch.uint8)

def cnn_cum_probs(cnn, raw, maps):
    out = []
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for j in range(0, len(maps), CNN_BATCH):
            x = torch.stack([channels(raw, m) for m in maps[j:j + CNN_BATCH]])
            out.append(torch.cumprod(torch.sigmoid(cnn(x).float()), 1))
    return torch.cat(out)

def site_reference(man, real_pet, real_lab):
    tr = man[man.split == 'train']
    c = [float(np.asarray(real_pet[i], np.float32)[np.asarray(real_lab[i]) == 8].mean()) for i in tr.real_index]
    return pd.Series(c, index=tr.index).groupby(tr.source).mean().to_dict()

def _rule_job(j):
    img = nib.load(j['pet'])
    vox = np.asarray(img.header.get_zooms()[:3], float)
    pet = np.asarray(img.dataobj, dtype=np.float32)
    out = {}
    for suffix, f in [('', 1.0)] + ([('_cersuvr', j['factor'])] if 'factor' in j else []):
        for name in ('consensus', 'oneshot'):
            c = j[name].repeat(2, 0).repeat(2, 1).repeat(2, 2)
            L = rule_stage(pet * np.float32(f), c, vox)
            out[f'stage_rule_{name}{suffix}'] = int(L['stage'])
            out[f'rule_{name}{suffix}_H'] = ' '.join((f'{h:.2f}' for h in L['H']))
    return out

def main():
    ckpt = Path(sys.argv[1])
    n_samp = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    splits = sys.argv[3].split(',') if len(sys.argv) > 3 else ['val']
    save_maps = os.environ.get('EVAL_SAVE_MAPS', '0') == '1'
    map_dir = OUT / 'predictions' / f'{ckpt.parent.name}_{ckpt.stem}'
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    model = AnatomyUNet().to(DEV)
    model.load_state_dict(ck['ema'])
    model.eval()
    diff = UniformD3PM(ck['config']['T'], DEV)
    cnn = load_cnn()
    man = pd.read_csv(DATA / 'real_manifest.csv')
    real_pet = np.load(DATA / 'real_pet.npy', mmap_mode='r')
    real_lab = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    c_site = site_reference(man, real_pet, real_lab)
    print('c_site (train, MRI cerebellar GM mean of the SUVR files):', {s: round(v, 4) for s, v in c_site.items()})
    sel = man[man.split.isin(splits)]
    mri_file = load_real().set_index('key').mri_file
    rows, rule_jobs, reused = ([], [], 0)
    for r in sel.itertuples():
        i = r.real_index
        lab2_true = torch.from_numpy(np.asarray(real_lab[i])).to(DEV)
        saved = map_dir / f'{r.key}.npz'
        z = np.load(saved) if saved.exists() else None
        if z is not None and z['samples'].shape[0] == n_samp:
            fov = torch.from_numpy(z['samples']).to(DEV)
            mode = torch.from_numpy(z['consensus']).to(DEV)
            one = torch.from_numpy(z['oneshot']).to(DEV)
            reused += 1
        else:
            pet2 = torch.from_numpy(np.asarray(real_pet[i], np.float32)).to(DEV)[None]
            pet_c, _, center = make_inputs(pet2)
            gen = torch.Generator(device=DEV).manual_seed(1000 + int(i))
            pred, _ = sample(model, diff, pet_c.expand(n_samp, -1, -1, -1, -1).contiguous(), position_channels(n_samp, DEV), steps=25, gen=gen)
            fov = torch.stack([paste(p, center[0]) for p in pred])
            mode = torch.mode(fov, 0).values
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                x = torch.randint(0, K, pred[:1].shape, device=DEV, generator=gen)
                one = model(F.one_hot(x, K).movedim(-1, 1).float(), pet_c, position_channels(1, DEV), torch.full((1,), diff.T, device=DEV), diff.T).argmax(1)[0]
            one = paste(one, center[0])
            if save_maps:
                np.savez_compressed(guarded(saved), samples=fov.cpu().numpy(), consensus=mode.cpu().numpy(), oneshot=one.cpu().numpy())
        raw = torch.from_numpy(np.asarray(nib.load(r.suvr_pet_file).dataobj, dtype=np.float32)).to(DEV)
        cer_pred, cer_true = (to_1mm(mode) == 8, to_1mm(lab2_true) == 8)
        c_pred = float(raw[cer_pred].mean()) if cer_pred.any() else float('nan')
        c_true = float(raw[cer_true].mean())
        factor = c_site[r.source] / c_pred if np.isfinite(c_pred) else 1.0
        raw_cer = raw * factor
        mri_map = torch.from_numpy(np.asarray(nib.load(MASK_DIR / r.key / 'braak_stage_map.nii.gz').dataobj).astype(np.uint8)).to(DEV)
        maps = [braak_of(to_1mm(f)) for f in fov]
        one_map = [braak_of(to_1mm(one))]
        cum_mri = cnn_cum_probs(cnn, raw, [mri_map])[0]
        cum = cnn_cum_probs(cnn, raw, maps)
        cum_c = cnn_cum_probs(cnn, raw_cer, maps)
        stage_one = int((cnn_cum_probs(cnn, raw, one_map)[0] > 0.5).sum())
        stage_one_c = int((cnn_cum_probs(cnn, raw_cer, one_map)[0] > 0.5).sum())
        brain = torch.from_numpy(np.asarray(nib.load(find_seg(mri_file[r.key])).dataobj) > 0).to(DEV)
        leak = float(((braak_of(to_1mm(mode)) > 0) & ~brain).sum()) / 1000
        stage_samples = (cum > 0.5).sum(1).tolist()
        stage = int((cum.mean(0) > 0.5).sum())
        stage_samples_c = (cum_c > 0.5).sum(1).tolist()
        stage_c = int((cum_c.mean(0) > 0.5).sum())
        dice = {}
        for k in range(1, K):
            p, y = (mode == k, lab2_true == k)
            s = int(p.sum()) + int(y.sum())
            dice[f'dice_{k}'] = 2 * int((p & y).sum()) / s if s else np.nan
        rule_jobs.append(dict(pet=r.suvr_pet_file, consensus=mode.cpu().numpy(), oneshot=one.cpu().numpy(), factor=factor))
        rows.append(dict(key=r.key, split=r.split, site=r.source, label=int(r.corrected_label), stage_mri=int((cum_mri > 0.5).sum()), stage_mriless=stage, stage_oneshot=stage_one, braak_outside_brain_ml=leak, confidence=float(np.mean(np.array(stage_samples) == stage)), stage_samples=' '.join(map(str, stage_samples)), suvr_ratio=c_pred / c_true, stage_mriless_cersuvr=stage_c, stage_oneshot_cersuvr=stage_one_c, confidence_cersuvr=float(np.mean(np.array(stage_samples_c) == stage_c)), stage_samples_cersuvr=' '.join(map(str, stage_samples_c)), cer_suvr_factor=factor, c_pred=c_pred, c_true=c_true, **dice))
        print(f"{r.key}: label {r.corrected_label} | MRI {rows[-1]['stage_mri']} | MRI-free {stage} (samples {rows[-1]['stage_samples']}; one-shot {stage_one}) | cerebellum-SUVR {stage_c} (factor {factor:.3f}) | outside brain {leak:.0f} mL | Dice B1 {dice['dice_2']:.2f} B2 {dice['dice_3']:.2f} B5 {dice['dice_6']:.2f} cereb {dice['dice_8']:.2f}", flush=True)
    print(f'maps loaded from {map_dir}: {reused}/{len(rows)}', flush=True)
    with ProcessPoolExecutor(RULE_WORKERS, mp_context=multiprocessing.get_context('spawn')) as ex:
        for row, res in zip(rows, ex.map(_rule_job, rule_jobs)):
            row.update(res)
    d = pd.DataFrame(rows)
    d.to_csv(ckpt.parent / f"eval_{ckpt.stem}_K{n_samp}_{'-'.join(splits)}.csv", index=False)
    y = d.label.values
    for name, col in (('MRI benchmark (CNN)', 'stage_mri'), ('MRI-free CNN, diffusion samples', 'stage_mriless'), ('MRI-free CNN, one-shot', 'stage_oneshot'), ('MRI-free RULE, sample consensus', 'stage_rule_consensus'), ('MRI-free RULE, one-shot', 'stage_rule_oneshot'), ('cerebellum-SUVR: CNN, samples', 'stage_mriless_cersuvr'), ('cerebellum-SUVR: CNN, one-shot', 'stage_oneshot_cersuvr'), ('cerebellum-SUVR: RULE, consensus', 'stage_rule_consensus_cersuvr'), ('cerebellum-SUVR: RULE, one-shot', 'stage_rule_oneshot_cersuvr')):
        p = d[col].values
        print(f"{name:32s} {'+'.join(splits)} n={len(d)}: 7-stage {np.mean(p == y):.0%} | 4-class {np.mean(G4[p] == G4[y]):.0%} | within 1 {np.mean(np.abs(p - y) <= 1):.0%} | macro-F1 {f1_score(y, p, average='macro', zero_division=0):.3f}")
    names = ['brain_other', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'cereb_gm', 'off_target']
    print('mean Dice:', {n: round(float(d[f'dice_{k}'].mean()), 3) for k, n in zip(range(1, K), names)})
    print(f'Braak outside the true brain (consensus map): median {d.braak_outside_brain_ml.median():.0f} mL')
    print(f'SUVR ratio (predicted / MRI cerebellar GM): mean {d.suvr_ratio.mean():.3f}, sd {d.suvr_ratio.std():.3f}, worst {d.suvr_ratio.sub(1).abs().max():.3f}')
    print(f'cerebellum-SUVR factor (vs the SUVR file): mean {d.cer_suvr_factor.mean():.3f}, sd {d.cer_suvr_factor.std():.3f}, worst {d.cer_suvr_factor.sub(1).abs().max():.3f}')
if __name__ == '__main__':
    main()
