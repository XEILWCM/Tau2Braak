import argparse
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
import torch
from monai.inferers import SlidingWindowInferer
from models.baselines.common import REPO, center_of, save_maps
from models.baselines.diffseg.diffunet.model import PATCH, DiffUNet, decode
from models.baselines.diffseg.diffunet.train import from_zyx, to_zyx
from models.baselines.diffseg.shared import gpu_mem, out_dir, safe_load, val_rows, write_json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--allow_test', action='store_true')
    ap.add_argument('--n_val', type=int, default=0, help='only the first n scans of the split (0 = all)')
    ap.add_argument('--keys', default='', help='comma-separated keys (default: all of the split)')
    args = ap.parse_args()
    if args.split == 'test' and (not args.allow_test):
        raise SystemExit('test inference needs --allow_test')
    dev = torch.device('cuda')
    model = DiffUNet().to(dev)
    ck = torch.load(REPO / args.ckpt if not args.ckpt.startswith('/') else args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model'] if 'model' in ck else ck)
    model.eval()
    infer = SlidingWindowInferer(roi_size=list(PATCH), sw_batch_size=1, overlap=0.6)
    rows = val_rows(args.keys.split(',') if args.keys else None, split=args.split)
    if args.n_val:
        rows = rows.iloc[:args.n_val]
    torch.cuda.reset_peak_memory_stats()
    per_scan = []
    for r in rows.itertuples():
        pet, _ = safe_load(r.case, allow_test=args.allow_test)
        image = torch.from_numpy(to_zyx(pet))[None, None].to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        crops = []
        for k in range(args.k):
            torch.manual_seed(args.seed + k)
            with torch.no_grad():
                fused = infer(image, model, pred_type='ddim_sample')
            crops.append(from_zyx(decode(fused[0])).cpu().numpy())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        f = save_maps(args.method, r.key, np.stack(crops).astype(np.uint8), center_of(r))
        per_scan.append(dict(key=r.key, seconds=round(dt, 2), s_per_sample=round(dt / args.k, 2)))
        print(r.key, f'{dt:.1f} s for K={args.k}', np.bincount(crops[0].ravel(), minlength=10).tolist(), f, flush=True)
    timing = dict(method=args.method, K=args.k, scans=per_scan, s_per_sample_mean=float(np.mean([p['s_per_sample'] for p in per_scan])), **gpu_mem())
    write_json(timing, out_dir(args.method) / 'sampling_timing.json')
    print(timing)
if __name__ == '__main__':
    main()
