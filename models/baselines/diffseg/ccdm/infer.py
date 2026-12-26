import argparse
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
import torch
from models.baselines.common import center_of, save_maps
from models.baselines.diffseg.ccdm.taupet_slices import NUM_CLASSES, RESOLUTION, scan_slices, unpad
from models.baselines.diffseg.ccdm.train import T, load_params
from models.baselines.diffseg.shared import gpu_mem, out_dir, val_rows, write_json
from ddpm.models.one_hot_categorical import OneHotCategoricalBCHW

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='training run folder under data/baselines/diffseg/')
    ap.add_argument('--ckpt', default='final.pt')
    ap.add_argument('--weights', default='average_model', choices=['average_model', 'model'], help="their evaluation uses the Polyak average; 'model' (raw weights) only for short-run checks")
    ap.add_argument('--method', required=True)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--allow_test', action='store_true')
    ap.add_argument('--n_val', type=int, default=0, help='only the first n scans of the split (0 = all)')
    ap.add_argument('--keys', default='')
    args = ap.parse_args()
    if args.split == 'test' and (not args.allow_test):
        raise SystemExit('test inference needs --allow_test')
    dev = torch.device('cuda')
    params = load_params(args.run, evaluation_vote_strategy='confidence')
    shapes = [(1, RESOLUTION, RESOLUTION), (NUM_CLASSES, RESOLUTION, RESOLUTION)]
    model = T._build_model(params, shapes, shapes[0])
    ck = torch.load(out_dir(args.run) / args.ckpt, map_location=dev, weights_only=False)
    model.unet.load_state_dict(ck[args.weights])
    model.eval()
    rows = val_rows(args.keys.split(',') if args.keys else None, split=args.split)
    if args.n_val:
        rows = rows.iloc[:args.n_val]
    torch.cuda.reset_peak_memory_stats()
    per_scan = []
    for r in rows.itertuples():
        image = scan_slices(r.case, allow_test=args.allow_test).to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        crops = []
        for k in range(args.k):
            torch.manual_seed(args.seed + k)
            with torch.no_grad():
                x = OneHotCategoricalBCHW(logits=torch.zeros((image.shape[0], NUM_CLASSES, RESOLUTION, RESOLUTION), device=dev)).sample()
                pred = model(x, image)['diffusion_out']
            cls = unpad(pred.argmax(dim=1)).permute(1, 2, 0)
            crops.append(cls.to(torch.uint8).cpu().numpy())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        f = save_maps(args.method, r.key, np.stack(crops), center_of(r))
        per_scan.append(dict(key=r.key, seconds=round(dt, 2), s_per_sample=round(dt / args.k, 2)))
        print(r.key, f'{dt:.1f} s for K={args.k}', np.bincount(crops[0].ravel(), minlength=10).tolist(), f, flush=True)
    timing = dict(method=args.method, K=args.k, scans=per_scan, s_per_sample_mean=float(np.mean([p['s_per_sample'] for p in per_scan])), **gpu_mem())
    write_json(timing, out_dir(args.method) / 'sampling_timing.json')
    print(timing)
if __name__ == '__main__':
    main()
