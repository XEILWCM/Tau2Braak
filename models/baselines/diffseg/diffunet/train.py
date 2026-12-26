import argparse
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai import transforms
from monai.data import DataLoader
from monai.inferers import SlidingWindowInferer
from monai.losses.dice import DiceLoss
from monai.utils import set_determinism
from models.baselines.diffseg.diffunet.model import N_TARGETS, PATCH, DiffUNet, LinearWarmupCosineAnnealingLR, convert_labels
from models.baselines.diffseg.shared import StepTimer, gpu_mem, guarded, out_dir, safe_load, split_of, train_cases, val_rows, write_json
BTCV_ITERS_PER_EPOCH = 18
MAX_EPOCHS, WARMUP_EPOCHS, VAL_EVERY_EPOCHS = (3000, 100, 100)
FULL_ITERS = MAX_EPOCHS * BTCV_ITERS_PER_EPOCH
WARMUP_ITERS = WARMUP_EPOCHS * BTCV_ITERS_PER_EPOCH
VAL_EVERY = VAL_EVERY_EPOCHS * BTCV_ITERS_PER_EPOCH

def plain(x):
    return x.as_tensor() if hasattr(x, 'as_tensor') else x

def to_zyx(a):
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0)))

def from_zyx(a):
    return a.permute(2, 1, 0) if torch.is_tensor(a) else np.transpose(a, (2, 1, 0))

class CropDataset(torch.utils.data.Dataset):

    def __init__(self, cases, transform=None, allow_test=False):
        bad = [c for c in set(cases) if split_of(c) == 'test' and (not allow_test)]
        assert not bad, bad
        self.cases, self.transform, self.allow_test = (list(cases), transform, allow_test)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        pet, lab = safe_load(self.cases[i], self.allow_test)
        d = {'image': to_zyx(pet)[None].astype(np.float32), 'label': to_zyx(lab)[None].astype(np.int32)}
        return self.transform(d) if self.transform is not None else d

def train_transform():
    return transforms.Compose([transforms.RandCropByPosNegLabeld(keys=['image', 'label'], label_key='label', spatial_size=PATCH, pos=1, neg=1, num_samples=4, image_key='image', image_threshold=0), transforms.RandFlipd(keys=['image', 'label'], prob=0.2, spatial_axis=0), transforms.RandFlipd(keys=['image', 'label'], prob=0.2, spatial_axis=1), transforms.RandFlipd(keys=['image', 'label'], prob=0.2, spatial_axis=2), transforms.RandRotate90d(keys=['image', 'label'], prob=0.2, max_k=3), transforms.RandScaleIntensityd(keys='image', factors=0.1, prob=0.1), transforms.RandShiftIntensityd(keys='image', offsets=0.1, prob=0.1), transforms.ToTensord(keys=['image', 'label'])])

def btcv_dice(test, reference):
    tp = int(((test != 0) & (reference != 0)).sum())
    fp = int(((test != 0) & (reference == 0)).sum())
    fn = int(((test == 0) & (reference != 0)).sum())
    if not test.any() and (not reference.any()):
        return float('nan')
    return 2.0 * tp / (2 * tp + fp + fn)

@torch.no_grad()
def validate(model, rows, dev):
    model.eval()
    infer = SlidingWindowInferer(roi_size=list(PATCH), sw_batch_size=1, overlap=0.5)
    per = []
    for r in rows.itertuples():
        pet, lab = safe_load(r.case)
        image = torch.from_numpy(to_zyx(pet))[None, None].to(dev)
        target = convert_labels(torch.from_numpy(to_zyx(lab).astype(np.int64))[None, None]).numpy()
        out = infer(image, model, pred_type='ddim_sample', fuse_steps=False)
        out = (torch.sigmoid(out) > 0.5).float().cpu().numpy()
        per.append([btcv_dice(out[:, i], target[:, i]) for i in range(N_TARGETS)])
    model.train()
    per = np.asarray(per, dtype=float)
    chan = [float(np.nanmean(per[:, i])) if np.isfinite(per[:, i]).any() else 0.0 for i in range(N_TARGETS)]
    return (float(np.mean(chan)), chan)

def save_replacing(state, folder, prefix, value):
    for old in folder.glob(f'{prefix}*.pt'):
        old.unlink()
    torch.save(state, guarded(folder / f'{prefix}_{value:.4f}.pt'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--iters', type=int, default=FULL_ITERS)
    ap.add_argument('--val_every', type=int, default=VAL_EVERY, help='0 disables validation')
    ap.add_argument('--micro', type=int, default=2, help='patches per forward/backward (gradient accumulation)')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    dev = torch.device('cuda')
    out = out_dir(args.run)
    set_determinism(1234)
    model = DiffUNet().to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.001)
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=WARMUP_ITERS, max_epochs=FULL_ITERS)
    dice_loss, bce, mse = (DiceLoss(sigmoid=True), nn.BCEWithLogitsLoss(), nn.MSELoss())
    it, best, log = (0, 0.0, [])
    if args.resume and (out / 'latest.pt').exists():
        ck = torch.load(out / 'latest.pt', map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        it, best = (ck['iteration'], ck['best'])
        log = pd.read_csv(out / 'train_log.csv').to_dict('records') if (out / 'train_log.csv').exists() else []
        print(f'resumed at iteration {it}', flush=True)
    ds = CropDataset(train_cases(), train_transform())
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.workers, persistent_workers=True)
    val = val_rows()
    print(f'{len(ds)} cases per epoch ({ds.cases.count(ds.cases[0])}x first case), {len(val)} val scans; {args.iters} iterations, warm-up {WARMUP_ITERS}, cosine to {FULL_ITERS}', flush=True)
    timer = StepTimer(warmup=10)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    model.train()
    while it < args.iters:
        for batch in loader:
            image = plain(batch['image']).to(dev)
            label = convert_labels(plain(batch['label']).to(dev)).float()
            for p in model.parameters():
                p.grad = None
            n, total = (image.shape[0], 0.0)
            for s in range(0, n, args.micro):
                img, lab = (image[s:s + args.micro], label[s:s + args.micro])
                x_start = lab * 2 - 1
                x_t, t, noise = model(x=x_start, pred_type='q_sample')
                pred_xstart = model(x=x_t, step=t, image=img, pred_type='denoise')
                loss = dice_loss(pred_xstart, lab) + bce(pred_xstart, lab) + mse(torch.sigmoid(pred_xstart), lab)
                (loss * img.shape[0] / n).backward()
                total += loss.item() * img.shape[0] / n
            optimizer.step()
            lr = optimizer.param_groups[0]['lr']
            scheduler.step()
            it += 1
            timer.tick()
            row = dict(iteration=it, loss=total, lr=lr, patches=n)
            if args.val_every and it % args.val_every == 0:
                mean_dice, chan = validate(model, val, dev)
                row.update(val_mean_dice=mean_dice)
                print(f'iter {it}: val mean dice {mean_dice:.4f} {np.round(chan, 3).tolist()}', flush=True)
                if mean_dice > best:
                    best = mean_dice
                    save_replacing(model.state_dict(), out, 'best_model', mean_dice)
                save_replacing(model.state_dict(), out, 'final_model', mean_dice)
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), iteration=it, best=best), guarded(out / 'latest.pt'))
                timer.t0 = None
            log.append(row)
            if it % 10 == 0 or it == args.iters:
                print(f"iter {it} loss {total:.4f} lr {lr:.3g} {timer.summary()['s_per_iter_median']} s/it {gpu_mem()}", flush=True)
            if it >= args.iters:
                break
    torch.save(model.state_dict(), guarded(out / 'final.pt'))
    pd.DataFrame(log).to_csv(guarded(out / 'train_log.csv'), index=False)
    timing = dict(method='Diff-UNet', run=args.run, iterations=it, micro=args.micro, patches_per_iter=4, wall_s=round(time.time() - t_start, 1), **timer.summary(), **gpu_mem(), full_schedule_iters=FULL_ITERS)
    if timing['s_per_iter_median']:
        timing['full_train_h_est'] = round(timing['s_per_iter_median'] * FULL_ITERS / 3600, 1)
    write_json(timing, out / 'timing.json')
    print(timing, flush=True)
if __name__ == '__main__':
    main()
