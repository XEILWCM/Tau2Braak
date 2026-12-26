import os
import copy
import json
import signal
from pathlib import Path
import random
from contextlib import nullcontext
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import mean_squared_error, mean_absolute_error, f1_score, confusion_matrix, cohen_kappa_score, balanced_accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
import logging
from models.masked_attention_classification_3d.memmap_dataset import MemmapBraakDataset, open_split
from models.masked_attention_classification_3d import benchmark_eval
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
torch.backends.cudnn.benchmark = True
logger.info(f"Using device: {DEVICE} | AMP={('on' if USE_AMP else 'off')}")
STAGE_GROUP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3}
BASE_CHANNELS = 32
DROPOUT = 0.5
DROP_PATH = 0.1
GRAD_CHECKPOINT = False
RESUME_CKPT = os.environ.get('TRAIN_RESUME_CKPT', '')
INIT_CKPT = ''
PLATEAU_METRIC = 'real_f1'
PLATEAU_FACTOR = 0.9
PLATEAU_PATIENCE = 5
PLATEAU_THRESHOLD = 0.001
PLATEAU_MIN_LR_FRAC = 0.01
SMOOTH_WINDOW = 5
EARLY_STOP_PATIENCE = 25
EARLY_STOP_MIN_EPOCHS = 40

def collapse4(y):
    return np.array([STAGE_GROUP[int(v)] for v in np.asarray(y)], dtype=int)

def amp_autocast():
    return torch.amp.autocast('cuda') if USE_AMP else nullcontext()

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def count_parameters(model):
    total = sum((p.numel() for p in model.parameters()))
    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    buffers = sum((b.numel() for b in model.buffers()))
    size_mb = (total + buffers) * 4 / 1024 ** 2
    return (total, trainable, buffers, size_mb)

def log_model_summary(model):
    total, trainable, buffers, size_mb = count_parameters(model)
    logger.info('=' * 70)
    logger.info('MODEL SUMMARY')
    logger.info(f'  Total parameters     : {total:,}')
    logger.info(f'  Trainable parameters : {trainable:,}')
    logger.info(f'  Frozen parameters    : {total - trainable:,}')
    logger.info(f'  Buffers              : {buffers:,}')
    logger.info(f'  Approx. size (fp32)  : {size_mb:.2f} MB')
    logger.info('  Per-module breakdown:')
    for name, module in model.named_children():
        n = sum((p.numel() for p in module.parameters()))
        pct = 100.0 * n / max(total, 1)
        logger.info(f'    {name:<10} {n:>12,}  ({pct:5.1f}%)')
    logger.info('=' * 70)

def corn_loss(logits, targets, num_classes):
    num_examples = 0
    total = torch.zeros((), device=logits.device, dtype=logits.dtype)
    for i in range(num_classes - 1):
        mask = targets > i - 1
        if mask.sum() < 1:
            continue
        pred = logits[:, i][mask]
        y_i = (targets[mask] > i).to(logits.dtype)
        num_examples += int(mask.sum().item())
        total = total + -torch.sum(F.logsigmoid(pred) * y_i + (F.logsigmoid(pred) - pred) * (1.0 - y_i))
    return total / max(num_examples, 1)

def corn_predict(logits):
    probas = torch.sigmoid(logits)
    probas = torch.cumprod(probas, dim=1)
    return (probas > 0.5).sum(dim=1)
LOSS = os.environ.get('TRAIN_LOSS', 'corn')
HEAD_NAME = {'corn': 'CORN', 'ce': 'CE', 'mse': 'MSE'}[LOSS]

def head_outputs(num_classes):
    return {'corn': num_classes - 1, 'ce': num_classes, 'mse': 1}[LOSS]

def head_loss(logits, targets, num_classes):
    if LOSS == 'ce':
        return F.cross_entropy(logits.float(), targets)
    if LOSS == 'mse':
        return F.mse_loss(logits[:, 0].float(), targets.float())
    return corn_loss(logits, targets, num_classes)

def head_predict(logits, num_classes):
    if LOSS == 'ce':
        return logits.argmax(1)
    if LOSS == 'mse':
        return logits[:, 0].float().round().clamp(0, num_classes - 1).long()
    return corn_predict(logits)

def head_cum_probs(logits, num_classes):
    if LOSS == 'ce':
        return F.softmax(logits.float(), 1).flip(1).cumsum(1).flip(1)[:, 1:]
    if LOSS == 'mse':
        k = torch.arange(num_classes - 1, device=logits.device, dtype=torch.float32)
        return (logits[:, :1].float() > k + 0.5).float()
    return torch.cumprod(torch.sigmoid(logits.float()), 1)

def _group_norm(channels, max_groups=8):
    g = max_groups
    while channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, channels)

class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(channels, max(channels // reduction, 4)), nn.ReLU(inplace=True), nn.Linear(max(channels // reduction, 4), channels), nn.Sigmoid())

    def forward(self, x):
        gap = x.mean(dim=[2, 3, 4])
        return x * self.fc(gap).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

class DropPath(nn.Module):

    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if not self.training or self.p <= 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep

class ResBlock(nn.Module):

    def __init__(self, in_ch, out_ch, reduction=4, drop_path=0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn1 = _group_norm(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = _group_norm(out_ch)
        self.se = ChannelAttention(out_ch, reduction)
        self.act = nn.ReLU(inplace=True)
        self.drop_path = DropPath(drop_path)
        self.proj = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        idn = self.proj(x)
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + self.drop_path(idn))
        return out

class Braak3DCNN_L(nn.Module):

    def __init__(self, in_channels=8, base_channels=32, dropout=0.5, num_classes=7, drop_path=0.1, grad_checkpoint=False):
        super().__init__()
        C = base_channels
        self.grad_checkpoint = grad_checkpoint
        self.stem = nn.Sequential(nn.Conv3d(in_channels, C, 3, padding=1, bias=False), _group_norm(C), nn.ReLU(inplace=True), nn.Conv3d(C, C, 3, padding=1, bias=False), _group_norm(C), nn.ReLU(inplace=True), nn.MaxPool3d(2))
        self.stem_se = ChannelAttention(C, 4)
        self.stage2 = ResBlock(C, C * 2, drop_path=drop_path * 0.33)
        self.pool2 = nn.MaxPool3d(2)
        self.stage3 = ResBlock(C * 2, C * 4, drop_path=drop_path * 0.66)
        self.pool3 = nn.MaxPool3d(2)
        self.stage4 = ResBlock(C * 4, C * 8, drop_path=drop_path)
        self.pool4 = nn.MaxPool3d(2)
        self.head = nn.Sequential(nn.Linear(C * 8, C * 4), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(C * 4, max(num_classes - 1, 1)))

    def _run(self, module, x):
        if self.grad_checkpoint and self.training and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, x):
        x = self.stem_se(self._run(self.stem, x))
        x = self.pool2(self._run(self.stage2, x))
        x = self.pool3(self._run(self.stage3, x))
        x = self.pool4(self._run(self.stage4, x))
        x = x.mean(dim=[2, 3, 4])
        return self.head(x)

def compute_metrics(labels, preds, losses, num_classes=7):
    labels = np.asarray(labels, int)
    preds = np.asarray(preds, int)
    if num_classes == 7:
        acc4 = float((collapse4(preds) == collapse4(labels)).mean())
    else:
        acc4 = float((preds == labels).mean())
    try:
        qwk = float(cohen_kappa_score(labels, preds, weights='quadratic'))
    except Exception:
        qwk = float('nan')
    try:
        bal = float(balanced_accuracy_score(labels, preds))
    except Exception:
        bal = float('nan')
    return dict(loss=float(np.mean(losses)) if len(losses) else float('nan'), acc=float((preds == labels).mean()), acc4=acc4, adj=float(np.mean(np.abs(labels - preds) <= 1)), f1=float(f1_score(labels, preds, average='macro', zero_division=0)), weighted_f1=float(f1_score(labels, preds, average='weighted', zero_division=0)), bal_acc=bal, qwk=qwk, mae=float(mean_absolute_error(labels, preds)), rmse=float(np.sqrt(mean_squared_error(labels, preds))))

def log_metrics(tag, ep, total, lr, m):
    logger.info(f"Epoch {ep:03d}/{total} | LR={lr:.2e} | {tag}: loss={m['loss']:.4f}, RMSE={m['rmse']:.2f}, MAE={m['mae']:.2f}, F1={m['f1']:.4f}, Acc={m['acc'] * 100:.1f}%, Acc4={m['acc4'] * 100:.1f}%, +/-1={m['adj'] * 100:.1f}%, BalAcc={m['bal_acc'] * 100:.1f}%, QWK={m['qwk']:.4f}")

def log_per_class(labels, preds, num_classes=7):
    p, r, f, s = precision_recall_fscore_support(labels, preds, labels=list(range(num_classes)), zero_division=0)
    df = pd.DataFrame({'stage': list(range(num_classes)), 'precision': p.round(3), 'recall': r.round(3), 'f1': f.round(3), 'support': s})
    logger.info('Per-class (7-stage):\n' + df.to_string(index=False))

def evaluate_loader(model, loader, loss_fn, num_classes, desc='Eval', with_probs=False):
    model.eval()
    losses, preds, labels, probs = ([], [], [], [])
    with torch.no_grad():
        for x, y in tqdm(loader, desc=desc, leave=False):
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            with amp_autocast():
                logits = model(x)
                loss = loss_fn(logits, y)
            losses.append(loss.item())
            preds.extend(head_predict(logits, num_classes).cpu().numpy())
            labels.extend(y.cpu().numpy())
            if with_probs:
                probs.extend(head_cum_probs(logits, num_classes).cpu().numpy())
    out = (np.array(losses), np.array(labels, int), np.array(preds, int))
    return out + (np.array(probs),) if with_probs else out

def _epoch_pred_rows(ep, split, manifest, labels, preds, probs):
    ids = manifest['sample_id'].tolist()
    subj = manifest['subject'].tolist() if 'subject' in manifest.columns else [''] * len(ids)
    return [dict(epoch=ep, split=split, sample_id=s, subject=sb, label=int(y), pred=int(p), **{f'p_gt{k}': float(v) for k, v in enumerate(pr)}) for s, sb, y, p, pr in zip(ids, subj, labels, preds, probs)]

def _set_lr(optimizer, value):
    for g in optimizer.param_groups:
        g['lr'] = value

def _save_best(out_dir, state, num_classes, best_f1, best_epoch, config):
    torch.save({'model_state': state, 'num_classes': num_classes, 'best_real_val_f1': best_f1, 'best_epoch': best_epoch, 'config': config}, Path(out_dir) / 'best_model.pth')

def _pred_frame(split, manifest, labels, preds):
    cols = [c for c in ('sample_id', 'subject', 'pet_path') if c in manifest.columns]
    out = manifest[cols].reset_index(drop=True).copy()
    out.insert(0, 'split', split)
    out['label'], out['pred'] = (labels, preds)
    return out

def train(synth_memmap, synth_manifest, real_val_memmap, real_val_manifest, real_test_memmap, real_test_manifest, output_dir, epochs=60, batch_size=4, lr=7e-05, warmup_epochs=4, seed=42, train_frac=0.8, weight_decay=0.003, num_workers=8, base_channels=BASE_CHANNELS, dropout=DROPOUT, drop_path=DROP_PATH, grad_checkpoint=GRAD_CHECKPOINT, resume_ckpt=None, init_ckpt=None, real_train_memmap=None, real_train_manifest=None, synth_in_train=True, real_train_repeat=1, zero_roi=False, grad_accum=1):
    assert batch_size % grad_accum == 0, 'batch_size must be a multiple of grad_accum'
    set_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _resume = resume_ckpt if resume_ckpt is not None else RESUME_CKPT
    _init = init_ckpt if init_ckpt is not None else INIT_CKPT
    if _resume and _init:
        raise ValueError('Set RESUME_CKPT (continue this run) or INIT_CKPT (warm start), not both.')
    if _resume and Path(_resume).resolve().parent != ckpt_dir.resolve():
        raise ValueError(f"RESUME_CKPT must be a checkpoint of THIS run ({ckpt_dir}). To start a new run from another run's weights, use INIT_CKPT.")
    pred_csv = out_dir / 'epoch_predictions.csv'
    if not _resume and ((out_dir / 'training_history.csv').exists() or pred_csv.exists() or any(ckpt_dir.glob('*.pth'))):
        raise FileExistsError(f'{out_dir} already holds a run. Use a new output_dir, or set RESUME_CKPT to one of its checkpoints to continue it.')
    synth_mm, sdf = open_split(synth_memmap, synth_manifest)
    num_classes = int(sdf['label'].nunique())
    logger.info(f'num_classes={num_classes} (from manifest)\n' + sdf['label'].value_counts().sort_index().to_string())
    if num_classes == 7:
        logger.info('7-class run: Acc4 = collapsed accuracy on 0 | 1+2 | 3+4 | 5+6')
    else:
        logger.info(f'{num_classes}-class run: labels already collapsed, Acc4 == Acc')
    tr_idx, va_idx = ([], [])
    for lab, g in sdf.groupby('label'):
        rows = g.sample(frac=1.0, random_state=seed).reset_index()
        cut = int(round(len(rows) * train_frac))
        tr_idx += rows['mm_index'].iloc[:cut].tolist()
        va_idx += rows['mm_index'].iloc[cut:].tolist()
    tr_lab = sdf.set_index('mm_index').loc[tr_idx, 'label'].values
    va_lab = sdf.set_index('mm_index').loc[va_idx, 'label'].values
    CONS = float(os.environ.get('TRAIN_SYN_ANAT_CONS', '0') or 0) if os.environ.get('TRAIN_SYN_ANAT_DIR', '') else 0.0
    CONS_RAMP = int(os.environ.get('TRAIN_SYN_ANAT_CONS_RAMP', '0') or 0)
    EMA = float(os.environ.get('TRAIN_SYN_ANAT_EMA', '0') or 0) if CONS > 0 else 0.0
    if CONS > 0:
        from models.masked_attention_classification_3d.sampled_anatomy_dataset import NO_PAIR, NoPairDataset, rebuild_input
    if os.environ.get('TRAIN_SYN_ANAT_DIR', ''):
        from models.masked_attention_classification_3d.sampled_anatomy_dataset import synth_train_dataset
        train_ds = synth_train_dataset(synth_mm, sdf, tr_idx, tr_lab, logger)
    else:
        train_ds = MemmapBraakDataset(synth_mm, tr_idx, tr_lab)
    val_ds = MemmapBraakDataset(synth_mm, va_idx, va_lab)
    logger.info(f'Synth train={len(train_ds)} val={len(val_ds)}')
    if not synth_in_train:
        if not real_train_memmap:
            raise ValueError('synth_in_train=False needs the real train scans (TRAIN_WITH_REAL=1)')
        logger.info('ABLATION: the synthetic scans are NOT used for training')
    if real_train_memmap:
        rtr_mm, rtrdf = open_split(real_train_memmap, real_train_manifest)
        real_train_ds = MemmapBraakDataset(rtr_mm, rtrdf['mm_index'].values, rtrdf['label'].values)
        if CONS > 0:
            real_train_ds = NoPairDataset(real_train_ds)
        train_ds = ConcatDataset(([train_ds] if synth_in_train else []) + [real_train_ds] * real_train_repeat)
        logger.info(f'+ real TRAIN={len(real_train_ds)} -> train={len(train_ds)}\n' + rtrdf['label'].value_counts().sort_index().to_string())
    rv_mm, rvdf = open_split(real_val_memmap, real_val_manifest)
    real_val_ds = MemmapBraakDataset(rv_mm, rvdf['mm_index'].values, rvdf['label'].values)
    logger.info(f'Real VAL={len(real_val_ds)}\n' + rvdf['label'].value_counts().sort_index().to_string())
    real_test_ds = None
    if real_test_memmap and os.path.exists(real_test_memmap):
        rt_mm, rtdf = open_split(real_test_memmap, real_test_manifest)
        real_test_ds = MemmapBraakDataset(rt_mm, rtdf['mm_index'].values, rtdf['label'].values)
        logger.info(f'Real TEST={len(real_test_ds)} (recorded each epoch, never used for selection)\n' + rtdf['label'].value_counts().sort_index().to_string())
    lk = dict(num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        lk.update(persistent_workers=True, prefetch_factor=4)
    shuffle_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size // grad_accum, shuffle=True, generator=shuffle_gen, **lk)
    val_loader = DataLoader(val_ds, batch_size=batch_size // grad_accum, shuffle=False, **lk)
    real_val_loader = DataLoader(real_val_ds, batch_size=2, shuffle=False, **lk)
    real_test_loader = DataLoader(real_test_ds, batch_size=2, shuffle=False, **lk) if real_test_ds is not None else None
    model = Braak3DCNN_L(in_channels=8, base_channels=base_channels, dropout=dropout, num_classes=num_classes, drop_path=drop_path, grad_checkpoint=grad_checkpoint).to(DEVICE)
    if LOSS != 'corn':
        model.head[-1] = nn.Linear(model.head[-1].in_features, head_outputs(num_classes)).to(DEVICE)
        logger.info(f'LOSS ABLATION: {HEAD_NAME} head ({head_outputs(num_classes)} outputs) instead of CORN')
    if zero_roi:
        keep = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 1.0], device=DEVICE).view(1, 8, 1, 1, 1)
        model.register_forward_pre_hook(lambda m, args: (args[0] * keep.to(args[0].dtype),) + tuple(args[1:]))
        logger.info('BASELINE B1: Braak ROI channels 1-6 zeroed (the CNN sees the PET and SUVR > 1.3 only)')
    log_model_summary(model)
    logger.info(f'Large model: base_channels={base_channels}, dropout={dropout}, drop_path={drop_path}, lr={lr}, weight_decay={weight_decay}, batch_size={batch_size}, grad_checkpoint={grad_checkpoint}')

    def loss_fn(lg, tg):
        return head_loss(lg, tg, num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, threshold=PLATEAU_THRESHOLD, threshold_mode='rel', min_lr=lr * PLATEAU_MIN_LR_FRAC)
    logger.info(f'LR schedule: linear warmup {warmup_epochs} ep -> ReduceLROnPlateau(mode=max, metric={PLATEAU_METRIC}, factor={PLATEAU_FACTOR}, patience={PLATEAU_PATIENCE}, min_lr={lr * PLATEAU_MIN_LR_FRAC:.2e})')
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    best_f1, best_state, best_path, best_epoch = (-1.0, None, None, -1)
    start_epoch = 0
    history = []
    if _init:
        ck = torch.load(_init, map_location=DEVICE)
        if LOSS != 'corn':
            ck['model_state'] = {k: v for k, v in ck['model_state'].items() if not k.startswith(f'head.{len(model.head) - 1}.')}
            logger.info('warm start: output layer re-initialised for the loss ablation')
        model.load_state_dict(ck['model_state'], strict=LOSS == 'corn')
        logger.info(f'Warm start from {_init} (weights only; fresh optimizer, schedule, best tracking and history)')
    if _resume:
        if not os.path.exists(_resume):
            raise FileNotFoundError(f'RESUME_CKPT not found: {_resume}')
        logger.info(f'Resuming from {_resume}')
        ck = torch.load(_resume, map_location=DEVICE)
        model.load_state_dict(ck['model_state'])
        if 'optimizer_state' in ck:
            optimizer.load_state_dict(ck['optimizer_state'])
        if 'scheduler_state' in ck:
            scheduler.load_state_dict(ck['scheduler_state'])
        if 'scaler_state' in ck:
            scaler.load_state_dict(ck['scaler_state'])
        start_epoch = int(ck.get('epoch', 0))
        best_f1 = float(ck.get('best_real_val_f1', -1.0))
        best_epoch = int(ck.get('best_epoch', -1))
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        hist_csv = out_dir / 'training_history.csv'
        if hist_csv.exists():
            try:
                history = pd.read_csv(hist_csv).to_dict('records')
                history = [h for h in history if int(h.get('epoch', 0)) <= start_epoch]
            except Exception:
                history = []
        if pred_csv.exists():
            _p = pd.read_csv(pred_csv)
            _p[_p['epoch'] <= start_epoch].to_csv(pred_csv, index=False)
        _ck_cfg = ck.get('config', {})
        if _ck_cfg.get('base_channels') not in (None, base_channels):
            logger.warning(f"  checkpoint base_channels={_ck_cfg.get('base_channels')} but this run uses {base_channels}, load will have failed or the model differs.")
        logger.info(f"  resumed at epoch {start_epoch}/{epochs} | best real F1={best_f1:.4f} (epoch {best_epoch}) | LR now {optimizer.param_groups[0]['lr']:.2e}")
        if start_epoch >= epochs:
            logger.warning(f'  start_epoch {start_epoch} >= epochs {epochs}: nothing to train. Raise `epochs` to continue.')
    teacher = None
    if EMA > 0:
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        logger.info(f"EMA TEACHER for the consistency target: decay {EMA}, {os.environ.get('TRAIN_SYN_ANAT_CONS_M', '1')} extra label-preserving samples averaged per scan")
    run_config = {'model': 'Braak3DCNN_L', 'in_channels': 8, 'base_channels': base_channels, 'dropout': dropout, 'drop_path': drop_path, 'head': HEAD_NAME, 'lr': lr, 'weight_decay': weight_decay, 'batch_size': batch_size, 'grad_accum': grad_accum, 'grad_checkpoint': grad_checkpoint, 'seed': seed, 'epochs': epochs, 'synth_memmap': str(synth_memmap), 'init_ckpt': _init or None, 'synth_train_frac': train_frac, 'real_train_memmap': str(real_train_memmap) if real_train_memmap else None, 'synth_in_train': synth_in_train, 'real_train_repeat': real_train_repeat, 'zero_roi': zero_roi, 'syn_anat_dir': os.environ.get('TRAIN_SYN_ANAT_DIR', '') or None, 'syn_anat_cons': CONS, 'syn_anat_cons_ramp': CONS_RAMP, 'syn_anat_rule': os.environ.get('TRAIN_SYN_ANAT_RULE', '') or None, 'syn_anat_ema': EMA, 'syn_anat_cons_m': int(os.environ.get('TRAIN_SYN_ANAT_CONS_M', '1') or 1)}
    stop = {'requested': False}

    def _request_stop(signum, frame):
        if stop['requested']:
            raise KeyboardInterrupt
        stop['requested'] = True
        logger.warning('Stop requested, finishing this epoch, then the final report (send the signal again to abort immediately).')
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    sel_hist = [0.5 * (h['real_acc'] + h['real_f1']) for h in history]
    best_trail, best_trail_ep, early_stopped = (-1.0, 0, False)
    for i in range(SMOOTH_WINDOW, len(sel_hist) + 1):
        t = float(np.mean(sel_hist[i - SMOOTH_WINDOW:i]))
        if t > best_trail + 1e-09:
            best_trail, best_trail_ep = (t, int(history[i - 1]['epoch']))
    for epoch in range(start_epoch, epochs):
        ep = epoch + 1
        if ep <= warmup_epochs:
            _set_lr(optimizer, lr * (0.1 + 0.9 * ep / max(warmup_epochs, 1)))
        cur_lr = optimizer.param_groups[0]['lr']
        model.train()
        tl, tp, tll, tc = ([], [], [], [])
        lam = CONS * min(1.0, (ep - 1) / CONS_RAMP) if CONS_RAMP > 0 else CONS
        with tqdm(train_loader, desc=f'Epoch {ep}/{epochs} [train]', leave=False) as pbar:
            optimizer.zero_grad(set_to_none=True)
            for it, batch in enumerate(pbar, 1):
                x, y = (batch[0], batch[-1])
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                with amp_autocast():
                    logits = model(x)
                    loss = loss_fn(logits, y)
                    if lam > 0:
                        lab_b = batch[1]
                        if lab_b.dim() == 4:
                            lab_b = lab_b[:, None]
                        valid = lab_b.reshape(lab_b.shape[0], lab_b.shape[1], -1)[:, :, 0] != NO_PAIR
                        if valid.any():
                            tsum = torch.zeros(len(x), num_classes - 1, device=DEVICE)
                            tcnt = torch.zeros(len(x), device=DEVICE)
                            net = teacher if teacher is not None else model
                            with torch.no_grad():
                                for m in range(lab_b.shape[1]):
                                    sel = valid[:, m]
                                    if sel.any():
                                        sd = sel.to(DEVICE)
                                        tsum[sd] += head_cum_probs(net(rebuild_input(x[sd], lab_b[sel, m])), num_classes)
                                        tcnt[sd] += 1
                            items = tcnt > 0
                            target = tsum[items] / tcnt[items, None]
                            pa = head_cum_probs(logits[items], num_classes)
                            cons = ((pa - target) ** 2).sum(1).mean()
                            loss = loss + lam * cons
                            tc.append(cons.item())
                scaler.scale(loss / grad_accum).backward()
                if it % grad_accum == 0 or it == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if teacher is not None:
                        with torch.no_grad():
                            for pt, ps in zip(teacher.parameters(), model.parameters()):
                                pt.mul_(EMA).add_(ps.detach(), alpha=1.0 - EMA)
                            for bt, bs in zip(teacher.buffers(), model.buffers()):
                                bt.copy_(bs)
                tl.append(loss.item())
                tp.extend(head_predict(logits, num_classes).detach().cpu().numpy())
                tll.extend((y[:, 0] if y.dim() == 2 else y).detach().cpu().numpy())
                pbar.set_postfix(loss=f'{loss.item():.3f}')
        tm = compute_metrics(tll, tp, tl, num_classes)
        log_metrics('Train     ', ep, epochs, cur_lr, tm)
        if tc:
            logger.info(f'Epoch {ep:03d}/{epochs} | cross-sample consistency (Cramer, {len(tc)} batches with pairs) = {np.mean(tc):.4f}; train loss above includes lambda = {lam:.3f} x this')
        sl, sy, sp = evaluate_loader(model, val_loader, loss_fn, num_classes, desc=f'Epoch {ep}/{epochs} [val synth]')
        sm = compute_metrics(sy, sp, sl, num_classes)
        log_metrics('Val[synth]', ep, epochs, cur_lr, sm)
        rl, ry, rp, rpr = evaluate_loader(model, real_val_loader, loss_fn, num_classes, desc=f'Epoch {ep}/{epochs} [val real]', with_probs=True)
        rm = compute_metrics(ry, rp, rl, num_classes)
        log_metrics('Val[real] ', ep, epochs, cur_lr, rm)
        ep_rows = _epoch_pred_rows(ep, 'val', rvdf, ry, rp, rpr)
        if real_test_loader is not None:
            xl, xy, xp, xpr = evaluate_loader(model, real_test_loader, loss_fn, num_classes, desc=f'Epoch {ep}/{epochs} [test real]', with_probs=True)
            ep_rows += _epoch_pred_rows(ep, 'test', rtdf, xy, xp, xpr)
        pd.DataFrame(ep_rows).to_csv(pred_csv, mode='a', header=not pred_csv.exists(), index=False)
        gap = sm['f1'] - rm['f1']
        if gap > 0.3:
            logger.info(f"  [overfit watch] Val synthF1-realF1 gap = {gap:.3f} (synth={sm['f1']:.3f}, real={rm['f1']:.3f}), if this keeps widening, lower base_channels or raise weight_decay/drop_path")
        is_best = rm['f1'] > best_f1
        if is_best:
            best_f1 = rm['f1']
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ckpt_path = ckpt_dir / f"epoch{ep:03d}_realF1{rm['f1']:.4f}_realAcc{rm['acc'] * 100:.1f}_realAcc4{rm['acc4'] * 100:.1f}_realQWK{rm['qwk']:.3f}_realMAE{rm['mae']:.2f}_synthAcc{sm['acc'] * 100:.1f}_synthF1{sm['f1']:.4f}.pth"
        torch.save({'epoch': ep, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(), 'scaler_state': scaler.state_dict(), 'num_classes': num_classes, 'lr_this_epoch': cur_lr, 'is_best_so_far': bool(is_best), 'selection_metric': 'real_val_macro_f1', 'best_real_val_f1': best_f1, 'best_epoch': best_epoch, 'plateau_metric': PLATEAU_METRIC, 'train_metrics': tm, 'val_synth_metrics': sm, 'val_real_metrics': rm, 'config': run_config}, ckpt_path)
        if is_best:
            best_path = ckpt_path
            _save_best(out_dir, best_state, num_classes, best_f1, best_epoch, run_config)
            logger.info(f'New best real F1={best_f1:.4f} (epoch {ep}) -> {ckpt_path.name}')
        else:
            logger.info(f'Saved {ckpt_path.name}')
        history.append({'epoch': ep, 'lr': cur_lr, **{f'train_{k}': v for k, v in tm.items()}, **{f'synth_{k}': v for k, v in sm.items()}, **{f'real_{k}': v for k, v in rm.items()}, 'synth_real_f1_gap': gap, 'is_best': bool(is_best), 'ckpt': ckpt_path.name})
        if ep > warmup_epochs:
            plateau_val = sm['acc'] if PLATEAU_METRIC == 'synth_acc' else rm['f1']
            prev_lr = optimizer.param_groups[0]['lr']
            scheduler.step(plateau_val)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr < prev_lr - 1e-12:
                logger.info(f'  LR reduced {prev_lr:.2e} -> {new_lr:.2e} (plateau on {PLATEAU_METRIC}={plateau_val:.4f}, best={scheduler.best:.4f})')
        pd.DataFrame(history).to_csv(out_dir / 'training_history.csv', index=False)
        if stop['requested']:
            break
        sel_hist.append(0.5 * (rm['acc'] + rm['f1']))
        if len(sel_hist) >= SMOOTH_WINDOW:
            trail = float(np.mean(sel_hist[-SMOOTH_WINDOW:]))
            if trail > best_trail + 1e-09:
                best_trail, best_trail_ep = (trail, ep)
            logger.info(f'  selection score {sel_hist[-1]:.4f} | trailing {SMOOTH_WINDOW}-ep mean {trail:.4f} (best {best_trail:.4f} @ epoch {best_trail_ep})')
        if ep >= EARLY_STOP_MIN_EPOCHS and best_trail_ep > 0 and (ep - best_trail_ep >= EARLY_STOP_PATIENCE):
            early_stopped = True
            logger.info(f'Early stop at epoch {ep}: the trailing {SMOOTH_WINDOW}-epoch real-val score has not improved for {EARLY_STOP_PATIENCE} epochs')
            break
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    sel_epoch, sel_score, sel_ckpt = (best_epoch, float('nan'), None)
    if pred_csv.exists():
        sel_epoch, sel_score = benchmark_eval.smoothed_pick(benchmark_eval.per_epoch(pd.read_csv(pred_csv)), 'val', SMOOTH_WINDOW)
        sel_ckpt = max(ckpt_dir.glob(f'epoch{sel_epoch:03d}_*.pth'), key=lambda f: f.stat().st_mtime, default=None)
    if sel_ckpt is not None:
        model.load_state_dict(torch.load(sel_ckpt, map_location=DEVICE, weights_only=False)['model_state'])
        logger.info(f'Selected epoch {sel_epoch} (centred {SMOOTH_WINDOW}-epoch real-val score {sel_score:.4f}; raw best real-val F1 was epoch {best_epoch}): {sel_ckpt.name}')
    elif best_state is not None:
        sel_epoch = best_epoch
        model.load_state_dict(best_state)
        logger.info(f"Reloaded best checkpoint (epoch {best_epoch}, real F1={best_f1:.4f}): {(best_path.name if best_path else 'in-memory')}")
    _save_best(out_dir, model.state_dict(), num_classes, best_f1, sel_epoch, run_config)
    vl_, vy, vp_ = evaluate_loader(model, real_val_loader, loss_fn, num_classes, desc='Final [val real]')
    final = {'selected_epoch': sel_epoch, 'selected_smoothed_val_score': sel_score, 'raw_best_val_f1_epoch': best_epoch, 'raw_best_real_val_f1': best_f1, 'epochs_run': int(history[-1]['epoch']) if history else 0, 'early_stopped': early_stopped, 'stop_requested': stop['requested'], 'config': run_config, 'val': compute_metrics(vy, vp_, vl_, num_classes)}
    pred_frames = [_pred_frame('val', rvdf, vy, vp_)]
    if real_test_loader is not None:
        tl_, ty, tp_ = evaluate_loader(model, real_test_loader, loss_fn, num_classes, desc='Final [test real]')
        tmet = compute_metrics(ty, tp_, tl_, num_classes)
        final['test'] = tmet
        pred_frames.append(_pred_frame('test', rtdf, ty, tp_))
        logger.info('=' * 70)
        logger.info(f"FINAL real-TEST (selected model, epoch {sel_epoch}): Acc={tmet['acc'] * 100:.1f}%  Acc4={tmet['acc4'] * 100:.1f}%  F1={tmet['f1']:.4f}  WeightedF1={tmet['weighted_f1']:.4f}  BalAcc={tmet['bal_acc'] * 100:.1f}%  QWK={tmet['qwk']:.4f}  MAE={tmet['mae']:.2f}  +/-1={tmet['adj'] * 100:.1f}%")
        log_per_class(ty, tp_, num_classes)
        logger.info('Real-TEST confusion (rows=true, cols=pred):\n' + str(confusion_matrix(ty, tp_, labels=list(range(num_classes)))))
        if num_classes == 7:
            logger.info('Real-TEST confusion 4-stage (0 | 1+2 | 3+4 | 5+6):\n' + str(confusion_matrix(collapse4(ty), collapse4(tp_), labels=list(range(4)))))
        maj = int(np.bincount(ty, minlength=num_classes).argmax())
        base_preds = np.full_like(ty, maj)
        bmet = compute_metrics(ty, base_preds, [0.0], num_classes)
        logger.info(f"BASELINE always-stage-{maj}: Acc={bmet['acc'] * 100:.1f}%  Acc4={bmet['acc4'] * 100:.1f}%  F1={bmet['f1']:.4f}  QWK={bmet['qwk']:.4f}  (a constant predictor always scores QWK=0; beat BOTH this and QWK>0 for the result to mean anything)")
        logger.info('=' * 70)
        final['test_majority_baseline'] = {'stage': maj, **bmet}
    with open(out_dir / 'final_metrics.json', 'w') as f:
        json.dump(final, f, indent=2)
    pd.concat(pred_frames, ignore_index=True).to_csv(out_dir / 'final_predictions.csv', index=False)
    logger.info(f"Final metrics / predictions -> {out_dir / 'final_metrics.json'}, {out_dir / 'final_predictions.csv'}")
    if pred_csv.exists():
        logger.info('ROBUST SUMMARY: ' + benchmark_eval.summary_line(benchmark_eval.analyze(out_dir, SMOOTH_WINDOW)) + f"  -> {out_dir / 'selection_report.json'}")
    logger.info(f'All epoch checkpoints -> {ckpt_dir}')
    logger.info(f"Per-epoch history     -> {out_dir / 'training_history.csv'}")
if __name__ == '__main__':
    REPO = str(Path(__file__).resolve().parents[2])
    P = os.environ.get('TRAIN_CACHE_DIR', f'{REPO}/data/synthetic_data_template_transfer/precomputed')
    S = os.environ.get('TRAIN_SUFFIX', '_7c_roi2mm')
    SEED = int(os.environ.get('TRAIN_SEED', '42'))
    RUN_NAME = os.environ.get('TRAIN_RUN_NAME', f'template{S}_seed{SEED}')
    WITH_REAL = os.environ.get('TRAIN_WITH_REAL', '0') == '1'
    SYNTH_FRAC = float(os.environ.get('TRAIN_SYNTH_FRAC', '0.98'))
    EPOCHS = int(os.environ.get('TRAIN_EPOCHS', '100'))
    SYNTH_IN_TRAIN = os.environ.get('TRAIN_SYNTH_IN_TRAIN', '1') == '1'
    REAL_REPEAT = int(os.environ.get('TRAIN_REAL_REPEAT', '1'))
    ZERO_ROI = os.environ.get('TRAIN_ZERO_ROI', '0') == '1'
    train(synth_memmap=f'{P}/synth{S}.npy', synth_manifest=f'{P}/synth{S}_manifest.csv', real_val_memmap=f'{P}/real_val{S}.npy', real_val_manifest=f'{P}/real_val{S}_manifest.csv', real_test_memmap=f'{P}/real_test{S}.npy', real_test_manifest=f'{P}/real_test{S}_manifest.csv', real_train_memmap=f'{P}/real_train{S}.npy' if WITH_REAL else None, real_train_manifest=f'{P}/real_train{S}_manifest.csv' if WITH_REAL else None, train_frac=SYNTH_FRAC, output_dir=f'{REPO}/models/benchmark_runs/{RUN_NAME}', epochs=EPOCHS, batch_size=4, lr=8e-05, seed=SEED, grad_checkpoint=os.environ.get('TRAIN_GRAD_CKPT', '0') == '1', resume_ckpt=RESUME_CKPT, init_ckpt=os.environ.get('TRAIN_INIT_CKPT', INIT_CKPT), synth_in_train=SYNTH_IN_TRAIN, real_train_repeat=REAL_REPEAT, zero_roi=ZERO_ROI, grad_accum=int(os.environ.get('TRAIN_ACCUM', '1')))
