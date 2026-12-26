import os
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _var, _sub in (('XDG_CACHE_HOME', ''), ('TORCH_HOME', 'torch'), ('MPLCONFIGDIR', 'matplotlib')):
    os.environ[_var] = str(REPO / '.cache' / _sub)
import argparse
import json
import math
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import monai
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.data import DataLoader, set_track_meta
from monai.networks.nets import DenseNet121, resnet18, resnet50
from monai.transforms import Compose, RandAffine, RandFlip
from models.baselines.common import BOUT, CROP, CROPS, manifest
from models.braak_mriless.common import eval_labels
set_track_meta(False)
DEV = torch.device('cuda', 0)
NUM_CLASSES = 7
OUT = BOUT / 'staging'
SYN_CSV = REPO / 'data/mriless/anatomy_2mm_expert/syn_manifest.csv'
SMOKE_KEYS = [k for k in os.environ.get('SMOKE_VAL_KEYS', '').split(',') if k]
PROB_COLS = [f'p{k}' for k in range(NUM_CLASSES)]
RESNET_CONV1_STRIDE = 2
AUG = dict(flip_axis=0, flip_p=0.5, affine_p=0.5, rotate_deg=10.0, scale=0.1, translate_vox=4)

def out_path(path):
    p = Path(path).resolve()
    if not str(p).startswith(str(OUT.resolve()) + os.sep):
        raise PermissionError(f'refusing to write outside {OUT}: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
ARCHS = {}

def register(name, cite):

    def deco(builder):
        ARCHS[name] = dict(build=builder, cite=cite)
        return builder
    return deco

@register('densenet121', 'MONAI DenseNet121; Huang et al. 2017')
def _densenet121():
    return DenseNet121(spatial_dims=3, in_channels=1, out_channels=NUM_CLASSES)

@register('resnet18', 'MONAI ResNet-18; He et al. 2016; 3D ResNet: Hara et al. 2018')
def _resnet18():
    return resnet18(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=NUM_CLASSES, conv1_t_size=7, conv1_t_stride=RESNET_CONV1_STRIDE)

@register('resnet50', 'MONAI ResNet-50; He et al. 2016; 3D ResNet: Hara et al. 2018')
def _resnet50():
    return resnet50(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=NUM_CLASSES, conv1_t_size=7, conv1_t_stride=RESNET_CONV1_STRIDE)
LABELS_CSV = None

def real_labels(keys):
    if LABELS_CSV:
        lab = pd.read_csv(LABELS_CSV).set_index('key').label.reindex(list(keys))
        if lab.isna().any():
            raise KeyError(f'no label in {LABELS_CSV} for {list(lab.index[lab.isna()])}')
        return lab.astype(int).to_numpy()
    lab = eval_labels().reindex(list(keys))
    if lab.isna().any():
        raise KeyError(f'no reference label for {list(lab.index[lab.isna()])}')
    lab = lab.astype(int)
    assert lab.between(0, NUM_CLASSES - 1).all()
    return lab.to_numpy()

def real_table(splits, keys=None):
    man = manifest()
    t = man[(man.kind == 'real') & man.split.isin(splits)].set_index('key')
    if keys is not None:
        missing = [k for k in keys if k not in t.index]
        if missing:
            raise KeyError(f'not real scans of split(s) {splits}: {missing}')
        t = t.loc[list(keys)]
    t = t.reset_index()[['case', 'key', 'split']]
    t['label'] = real_labels(t.key)
    return t

def syn_table():
    man = manifest()
    s = man[man.kind == 'syn'].reset_index(drop=True)
    sm = pd.read_csv(SYN_CSV)
    assert len(s) == len(sm), (len(s), len(sm))
    assert (s.case == [f'syn_{i:04d}' for i in range(len(sm))]).all(), 'synthetic cases out of order'
    assert (s.key.to_numpy() == sm.sample_id.to_numpy()).all(), 'manifest / syn_manifest mismatch'
    assert (s.split == 'train').all()
    lab = sm.new_label.to_numpy(dtype=float)
    assert np.all(lab == np.round(lab)) and lab.min() >= 0 and (lab.max() <= NUM_CLASSES - 1)
    return pd.DataFrame(dict(case=s.case, key=s.key, split='train', label=lab.astype(int)))

def load_volumes(cases, threads=16):
    cases = list(cases)
    vols = np.empty((len(cases), 1, *CROP), np.float32)

    def load(i):
        v = np.asarray(nib.load(CROPS / 'images' / f'{cases[i]}_pet.nii.gz').dataobj, np.float32)
        assert v.shape == CROP, (cases[i], v.shape)
        vols[i, 0] = v
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(load, range(len(cases))))
    return vols

class Crops(torch.utils.data.Dataset):

    def __init__(self, vols, rows, labels, augment):
        self.vols, self.rows, self.labels = (vols, np.asarray(rows), np.asarray(labels))
        self.tf = None
        if augment:
            self.tf = Compose([RandFlip(prob=AUG['flip_p'], spatial_axis=AUG['flip_axis']), RandAffine(prob=AUG['affine_p'], rotate_range=(math.radians(AUG['rotate_deg']),) * 3, scale_range=(AUG['scale'],) * 3, translate_range=(AUG['translate_vox'],) * 3, mode='bilinear', padding_mode='zeros')])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = torch.from_numpy(self.vols[self.rows[i]])
        if self.tf is not None:
            x = self.tf(x)
        return (torch.as_tensor(x, dtype=torch.float32).contiguous(), int(self.labels[i]))

def class_weights(labels, mode):
    if mode == 'none':
        return None
    n = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    return np.where(n > 0, len(labels) / (NUM_CLASSES * np.maximum(n, 1)), 0.0)

def check_probs(path, keys=None):
    df = pd.read_csv(path, dtype={'key': str})
    assert list(df.columns) == ['key', 'label'] + PROB_COLS, list(df.columns)
    assert len(df) > 0 and df.key.is_unique, 'empty or duplicate keys'
    if keys is not None:
        assert df.key.tolist() == list(keys), 'keys differ from the scored scans'
    assert pd.api.types.is_integer_dtype(df.label) and df.label.between(0, NUM_CLASSES - 1).all(), 'bad labels'
    p = df[PROB_COLS].to_numpy(dtype=float)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), 'probabilities outside [0, 1]'
    assert np.allclose(p.sum(1), 1.0, atol=0.0001), f'rows do not sum to 1: {p.sum(1)}'
    return df

@torch.no_grad()
def predict(model, vols, amp, batch=4):
    model.eval()
    out = []
    for i in range(0, len(vols), batch):
        x = torch.from_numpy(vols[i:i + batch]).to(DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)

def write_probs(run_dir, split, table, probs):
    df = pd.DataFrame(probs, columns=PROB_COLS)
    df.insert(0, 'label', table.label.to_numpy().astype(int))
    df.insert(0, 'key', table.key.to_numpy())
    path = out_path(Path(run_dir) / f'{split}_probs.csv')
    df.to_csv(path, index=False, float_format='%.6f')
    check_probs(path, table.key.tolist())
    pred = probs.argmax(1)
    print(f'{split}: {len(df)} scans -> {path}  (format OK; argmax acc {np.mean(pred == df.label):.3f})', flush=True)
    return path

def score_tables(model, run_dir, tables, amp, suffix=''):
    for split, t in tables.items():
        vols = load_volumes(t.case)
        write_probs(run_dir, split + suffix, t, predict(model, vols, amp))

def gpu_cap(gb):
    total = torch.cuda.get_device_properties(DEV).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb / total), DEV)

def nvsmi_gb():
    try:
        q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout
        for line in q.strip().splitlines():
            pid, mib = [s.strip() for s in line.split(',')]
            if int(pid) == os.getpid():
                return round(int(mib) / 1024, 2)
    except Exception:
        pass
    return None

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_name(a):
    if a.name:
        return a.name
    n = a.arch + ('_syn' if a.with_syn else '') + (f'_x{a.real_repeat}' if a.real_repeat > 1 else '')
    n += '_cw' if a.class_weights != 'none' else ''
    return n + ('_smoke' if a.smoke else '')

def cmd_train(a):
    if a.smoke:
        a.epochs, a.overwrite = (1, True)
    eval_splits = [s for s in a.eval_splits.split(',') if s]
    if 'test' in eval_splits or not set(eval_splits) <= {'train', 'val'}:
        raise SystemExit('train scores only train / val; test is scored once, later, with `score --allow-test`')
    run = run_name(a)
    run_dir = OUT / run
    if (run_dir / 'final.pt').exists() and (not a.overwrite):
        raise FileExistsError(f'{run_dir} already holds a run; use another --name or --overwrite')
    seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    gpu_cap(a.gpu_mem_gb)
    real = real_table(['train'])
    if a.syn_table:
        a.with_syn = True
    syn = (pd.read_csv(a.syn_table)[['case', 'key', 'split', 'label']] if a.syn_table else syn_table()) if a.with_syn else None
    parts = [real] * a.real_repeat + ([syn] if a.with_syn else [])
    train = pd.concat(parts, ignore_index=True)
    uniq = list(dict.fromkeys(train.case))
    t0 = time.time()
    vols = load_volumes(uniq)
    rows = train.case.map({c: i for i, c in enumerate(uniq)}).to_numpy()
    labels = train.label.to_numpy()
    load_s = time.time() - t0
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    print(f"run {run}: {ARCHS[a.arch]['cite']}", flush=True)
    print(f"train samples {len(train)} ({len(real)} real x {a.real_repeat}{(' + %d synthetic' % (len(train) - len(real) * a.real_repeat) if a.with_syn else '')}); stage counts {counts.tolist()}; preload {load_s:.1f} s", flush=True)
    if a.smoke:
        eval_tables = {'val': real_table(['val'], SMOKE_KEYS)}
    else:
        eval_tables = {s: real_table([s]) for s in eval_splits}
    w = class_weights(labels, a.class_weights)
    w_t = None if w is None else torch.tensor(w, dtype=torch.float32, device=DEV)
    ds = Crops(vols, rows, labels, augment=True)
    gen = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=False, num_workers=a.num_workers, pin_memory=True, generator=gen)
    model = ARCHS[a.arch]['build']().to(DEV)
    n_params = sum((p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    iters_per_epoch = len(loader)
    total = a.epochs * iters_per_epoch
    warm = a.warmup_epochs * iters_per_epoch if a.epochs > a.warmup_epochs else 0

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    amp = not a.no_amp
    config = dict(run=run, arch=a.arch, labels_csv=LABELS_CSV, cite=ARCHS[a.arch]['cite'], n_params=n_params, epochs=a.epochs, batch_size=a.batch_size, iters_per_epoch=iters_per_epoch, optimizer='AdamW', lr=a.lr, weight_decay=a.weight_decay, schedule=f'linear warm-up {(a.warmup_epochs if warm else 0)} ep + cosine', loss='cross-entropy', class_weights=a.class_weights, class_weight_values=None if w is None else [round(float(v), 4) for v in w], with_syn=a.with_syn, real_repeat=a.real_repeat, n_train_real=len(real), n_train_samples=len(train), train_stage_counts=counts.tolist(), augmentation=AUG, resnet_conv1_stride=RESNET_CONV1_STRIDE if a.arch.startswith('resnet') else None, amp_bf16=amp, seed=a.seed, num_workers=a.num_workers, smoke=a.smoke, max_iters=a.max_iters, eval={s: t.key.tolist() if a.smoke else len(t) for s, t in eval_tables.items()}, checkpoint='final (no selection)', torch=str(torch.__version__), monai=str(monai.__version__), gpu=torch.cuda.get_device_name(DEV), gpu_mem_cap_gb=a.gpu_mem_gb, command='python -m models.baselines.staging.train_classifier ' + ' '.join(sys.argv[1:]))
    out_path(run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    print(f'{a.arch}: {n_params / 1000000.0:.1f} M parameters; {iters_per_epoch} iterations/epoch x {a.epochs} epochs; bf16 {amp}; class weights {a.class_weights}', flush=True)
    if a.epoch_val:
        vt = real_table(['val'])
        vt_vols = load_volumes(vt.case)
        print(f'per-epoch predictions on {len(vt)} real val scans -> epoch_val_probs.csv', flush=True)
    log, step, t_start = ([], 0, time.time())
    for ep in range(1, a.epochs + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats(DEV)
        t_ep = tic = time.time()
        wait, it_s, loss_sum, correct, seen = (0.0, [], 0.0, 0, 0)
        for x, y in loader:
            t_data = time.time()
            wait += t_data - tic
            x, y = (x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, weight=w_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            loss_sum += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)
            tic = time.time()
            it_s.append(tic - t_data)
            if a.max_iters and step >= a.max_iters:
                break
        torch.cuda.synchronize(DEV)
        sec = time.time() - t_ep
        row = dict(epoch=ep, iters=len(it_s), samples=seen, loss=round(loss_sum / seen, 4), train_acc_aug=round(correct / seen, 4), lr_end=float(f"{opt.param_groups[0]['lr']:.3e}"), sec=round(sec, 1), data_wait_sec=round(wait, 1), gpu_s_per_iter_median=round(float(np.median(it_s[2:] if len(it_s) > 4 else it_s)), 3), peak_alloc_gb=round(torch.cuda.max_memory_allocated(DEV) / 2 ** 30, 2), peak_reserved_gb=round(torch.cuda.max_memory_reserved(DEV) / 2 ** 30, 2), reserved_end_gb=round(torch.cuda.memory_reserved(DEV) / 2 ** 30, 2), nvsmi_end_gb=nvsmi_gb() if ep == 1 else None)
        log.append(row)
        pd.DataFrame(log).to_csv(out_path(run_dir / 'train_log.csv'), index=False)
        print(' | '.join((f'{k} {v}' for k, v in row.items())), flush=True)
        if a.save_epochs:
            ck = out_path(run_dir / 'epochs' / f'epoch{ep:03d}.pt')
            torch.save(dict(model=model.state_dict(), epoch=ep, config=config), ck)
        if a.epoch_val:
            pr = predict(model, vt_vols, amp)
            ed = pd.DataFrame(pr, columns=PROB_COLS)
            for c in ('label', 'split', 'key'):
                ed.insert(0, c, vt[c].to_numpy())
            ed.insert(0, 'epoch', ep)
            ed.to_csv(out_path(run_dir / 'epoch_val_probs.csv'), mode='a', header=ep == 1, index=False, float_format='%.6f')
        if a.max_iters and step >= a.max_iters:
            break
    config.update(train_sec=round(time.time() - t_start, 1), preload_sec=round(load_s, 1))
    out_path(run_dir / 'config.json').write_text(json.dumps(config, indent=1))
    if not a.no_checkpoint:
        ck = out_path(run_dir / 'final.pt')
        torch.save(dict(model=model.state_dict(), config=config), ck)
        print(f'final checkpoint -> {ck}', flush=True)
    score_tables(model, run_dir, eval_tables, amp)

def cmd_score(a):
    splits = [s for s in a.splits.split(',') if s]
    if not set(splits) <= {'train', 'val', 'test'}:
        raise SystemExit(f'unknown split in {splits}')
    if 'test' in splits and (not a.allow_test):
        raise SystemExit('scoring test needs --allow-test: do it once, after the arm is final')
    run_dir = OUT / a.run
    gpu_cap(a.gpu_mem_gb)
    ck_path = run_dir / ('final.pt' if a.epoch is None else f'epochs/epoch{a.epoch:03d}.pt')
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    cfg = ck['config']
    model = ARCHS[cfg['arch']]['build']().to(DEV)
    model.load_state_dict(ck['model'])
    keys = a.keys.split(',') if a.keys else None
    man = manifest()
    split_of = dict(zip(man.key[man.kind == 'real'], man.split[man.kind == 'real']))
    if keys is not None and any((split_of.get(k) not in splits for k in keys)):
        raise SystemExit(f'not real scans of {splits}: {[k for k in keys if split_of.get(k) not in splits]}')
    tables = {}
    for split in splits:
        ks = None if keys is None else [k for k in keys if split_of[k] == split]
        if ks is None or ks:
            tables[split] = real_table([split], ks)
    print(f"scoring {cfg['run']} ({cfg['arch']}, {ck_path.name}) on {[f'{s}:{len(t)}' for s, t in tables.items()]}; labels {LABELS_CSV or 'reference'}", flush=True)
    score_tables(model, run_dir, tables, cfg['amp_bf16'], '' if a.epoch is None else f'_epoch{a.epoch:03d}')

def cmd_check(a):
    for p in a.csv:
        df = check_probs(p)
        print(f'OK {p}: {len(df)} scans, columns {list(df.columns)}')

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train', help='train one baseline (fixed budget, final checkpoint) and score val')
    t.add_argument('--arch', required=True, choices=sorted(ARCHS))
    t.add_argument('--name', default=None, help='run folder name (default: arch [+_syn] [+_xN] [+_cw] [+_smoke])')
    t.add_argument('--epochs', type=int, default=100)
    t.add_argument('--batch-size', type=int, default=8)
    t.add_argument('--lr', type=float, default=0.0001)
    t.add_argument('--weight-decay', type=float, default=0.01)
    t.add_argument('--warmup-epochs', type=int, default=3)
    t.add_argument('--class-weights', choices=['none', 'balanced'], default='none', help='balanced: weight N / (7 n_c) per class, from the training set (default none)')
    t.add_argument('--with-syn', action='store_true', help='add the 889 synthetic training crops (default off)')
    t.add_argument('--syn-table', default='', help='opt-in: CSV (case, key, split, label) of another synthetic set')
    t.add_argument('--epoch-val', action='store_true', help='opt-in: after every epoch, predict the real val scans (best-epoch protocol; test is never used to choose)')
    t.add_argument('--labels-csv', default='', help='opt-in: real labels from this CSV (key, label)')
    t.add_argument('--real-repeat', type=int, default=1, help='each real train scan N times per epoch')
    t.add_argument('--eval-splits', default='val', help='real splits scored with the final model: train,val')
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--num-workers', type=int, default=8)
    t.add_argument('--no-amp', action='store_true', help='fp32 instead of bf16 autocast')
    t.add_argument('--gpu-mem-gb', type=float, default=20.0, help='hard GPU memory cap for this process')
    t.add_argument('--smoke', action='store_true', help='1 epoch; score only the first 2 real val scans')
    t.add_argument('--max-iters', type=int, default=0, help='stop after this many iterations (timing / plumbing)')
    t.add_argument('--no-checkpoint', action='store_true', help='do not save final.pt (timing / plumbing runs)')
    t.add_argument('--save-epochs', action='store_true', help="opt-in: also save every epoch's weights (<run>/epochs/epochNNN.pt) for the best-epoch protocol")
    t.add_argument('--overwrite', action='store_true')
    s = sub.add_parser('score', help="score a finished run's final (or a saved epoch's) checkpoint on real splits")
    s.add_argument('--run', required=True)
    s.add_argument('--epoch', type=int, default=None, help='score <run>/epochs/epochNNN.pt (saved with --save-epochs, chosen on val) instead of final.pt')
    s.add_argument('--labels-csv', default='', help='real labels from this CSV (key, label); default: the labels the run was trained with')
    s.add_argument('--splits', default='val', help='comma list of train,val,test')
    s.add_argument('--keys', default=None, help='comma list of keys (restricts the scored scans)')
    s.add_argument('--allow-test', action='store_true', help='required to read test scans')
    s.add_argument('--gpu-mem-gb', type=float, default=20.0)
    c = sub.add_parser('check', help='verify <split>_probs.csv files')
    c.add_argument('csv', nargs='+')
    a = ap.parse_args()
    global LABELS_CSV
    LABELS_CSV = getattr(a, 'labels_csv', '') or None
    if a.cmd == 'score' and LABELS_CSV is None:
        cfg_file = OUT / a.run / 'config.json'
        LABELS_CSV = json.loads(cfg_file.read_text()).get('labels_csv') if cfg_file.exists() else None
    dict(train=cmd_train, score=cmd_score, check=cmd_check)[a.cmd](a)
if __name__ == '__main__':
    main()
