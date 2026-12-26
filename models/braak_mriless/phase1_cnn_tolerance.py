from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
from models.braak_mriless.common import BENCH_RUN, G4, OUT, bench_cnn_ckpt, bench_cnn_epoch, guarded, load_real
from models.masked_attention_classification_3d.train_model_large import Braak3DCNN_L, corn_predict
from models.synthetic_data_generator.topology_rule.common import MASK_DIR
from models.braak_seg3d.synth_vs_real_features import find_seg
LEVELS_MM = (1, 2, 3, 4, 6)
ELASTIC_DRAWS = 2
CTRL_MM = 32.0
SEED = 7
DEV = torch.device('cuda')

def load_model():
    ck = torch.load(bench_cnn_ckpt()[0], map_location='cpu', weights_only=False)
    cfg = ck['config']
    m = Braak3DCNN_L(in_channels=8, base_channels=cfg['base_channels'], dropout=cfg['dropout'], num_classes=ck['num_classes'], drop_path=cfg['drop_path'], grad_checkpoint=False)
    m.load_state_dict(ck['model_state'])
    return m.to(DEV).eval()

def channels(raw, smap):
    nz = raw[raw > 0]
    pet = (raw - nz.mean()) / (nz.std(unbiased=False) + 1e-06)
    out = torch.empty((8, *raw.shape), dtype=torch.float16, device=DEV)
    out[0] = pet
    for k in range(1, 7):
        out[k] = pet * (smap == k)
    out[7] = raw > 1.3
    return out.float()

def warp_nearest(vol, disp_vox):
    X, Y, Z = vol.shape
    idx = torch.stack(torch.meshgrid(*[torch.arange(n, device=DEV, dtype=torch.float32) for n in (X, Y, Z)], indexing='ij'))
    pos = idx + disp_vox
    norm = torch.stack([2 * pos[i] / (n - 1) - 1 for i, n in enumerate((X, Y, Z))])
    grid = norm.flip(0).permute(1, 2, 3, 0)[None]
    out = F.grid_sample(vol[None, None].float(), grid, mode='nearest', padding_mode='zeros', align_corners=True)
    return out[0, 0].to(vol.dtype)

def dice_gpu(a, b):
    out = {}
    for k in range(1, 7):
        x, y = (a == k, b == k)
        s = int(x.sum()) + int(y.sum())
        out[f'dice_B{k}'] = float(2 * int((x & y).sum()) / s) if s else float('nan')
    return out

def elastic_disp(shape, vox, rms_mm, brain, gen):
    ctrl = [max(int(np.ceil(n * v / CTRL_MM)) + 1, 4) for n, v in zip(shape, vox)]
    c = torch.randn((1, 3, *ctrl), generator=gen, device='cpu').to(DEV)
    f = F.interpolate(c, size=shape, mode='trilinear', align_corners=True)[0]
    f = f * (rms_mm / torch.sqrt((f ** 2).sum(0)[brain].mean()))
    return f / torch.tensor(vox, device=DEV, dtype=torch.float32).view(3, 1, 1, 1)

def main():
    model = load_model()
    real = load_real()
    real = real[real.split.isin(['val', 'train'])].reset_index(drop=True)
    ref = pd.read_csv(BENCH_RUN / 'epoch_predictions.csv')
    man = pd.read_csv(str(Path(__file__).resolve().parents[2] / 'data/synthetic_data_topology_rule/full_v2/precomputed/real_val_7c_troi2mm_manifest.csv'))[['sample_id', 'pet_path']]
    ref_sel = ref[(ref.epoch == bench_cnn_epoch()) & (ref.split == 'val')].merge(man, on='sample_id')
    rows, sanity = ([], [])
    for i, r in enumerate(real.itertuples()):
        img = nib.load(r.suvr_pet_file)
        vox = [float(v) for v in img.header.get_zooms()[:3]]
        raw = torch.from_numpy(np.asarray(img.dataobj, dtype=np.float32)).to(DEV)
        smap0 = torch.from_numpy(np.asarray(nib.load(MASK_DIR / r.key / 'braak_stage_map.nii.gz').dataobj).astype(np.uint8)).to(DEV)
        brain = torch.from_numpy(np.asarray(nib.load(find_seg(r.mri_file)).dataobj) > 0).to(DEV)
        gen = torch.Generator().manual_seed(SEED + i)
        conds = [('intact', 0.0, 0, smap0), ('no_roi', 0.0, 0, torch.zeros_like(smap0))]
        for d in LEVELS_MM:
            u = torch.randn(3, generator=gen)
            u = (u / u.norm()).to(DEV) * d / torch.tensor(vox, device=DEV)
            conds.append(('translation', float(d), 0, warp_nearest(smap0, u.view(3, 1, 1, 1).expand(3, *smap0.shape))))
            for k in range(ELASTIC_DRAWS):
                conds.append(('elastic', float(d), k, warp_nearest(smap0, elastic_disp(list(smap0.shape), vox, d, brain, gen))))
        preds = []
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for j in range(0, len(conds), 4):
                x = torch.stack([channels(raw, c[3]) for c in conds[j:j + 4]])
                preds += corn_predict(model(x)).cpu().tolist()
        for (kind, lev, draw, sm), p in zip(conds, preds):
            dice = dice_gpu(sm, smap0) if kind in ('translation', 'elastic') else {f'dice_B{k}': 1.0 if kind == 'intact' else 0.0 for k in range(1, 7)}
            rows.append(dict(key=r.key, split=r.split, site=r.source, label=int(r.corrected_label), kind=kind, level=lev, draw=draw, pred=int(p), **dice))
        if r.split == 'val':
            want = ref_sel[ref_sel.pet_path == r.suvr_pet_file]
            if len(want):
                sanity.append(int(want.pred.iloc[0]) == preds[0])
        if (i + 1) % 20 == 0:
            print(f'{i + 1}/{len(real)} scans', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(guarded(OUT / 'phase1' / 'cnn_tolerance.csv'), index=False)
    intact = d[d.kind == 'intact'].set_index('key').pred
    d['unchanged'] = d.pred.values == intact.loc[d.key].values
    d['acc'] = d.pred == d.label
    d['acc4'] = G4[d.pred.values] == G4[d.label.values]
    summ = d.groupby(['split', 'kind', 'level']).agg(n=('acc', 'size'), pred_unchanged=('unchanged', 'mean'), acc_7=('acc', 'mean'), acc_4=('acc4', 'mean'), dice_B1=('dice_B1', 'mean'), dice_B5=('dice_B5', 'mean'))
    summ.round(3).to_csv(guarded(OUT / 'phase1' / 'cnn_tolerance_summary.csv'))
    pd.set_option('display.width', 200)
    print(f'sanity: intact prediction == stored val prediction of epoch {bench_cnn_epoch()} for {sum(sanity)}/{len(sanity)} val scans')
    print(summ.round(3).to_string())
if __name__ == '__main__':
    main()
