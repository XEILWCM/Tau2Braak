import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
SMOOTH_WINDOW = 5
TYPICAL_LAST = 20
N_BOOT = 2000
SEED = 42
G4 = np.array([0, 1, 1, 2, 2, 3, 3])

def metrics(y, p):
    y, p = (np.asarray(y, int), np.asarray(p, int))
    return dict(n=len(y), acc=accuracy_score(y, p), acc4=accuracy_score(G4[y], G4[p]), f1=f1_score(y, p, average='macro', zero_division=0), bal_acc=balanced_accuracy_score(y, p), qwk=cohen_kappa_score(y, p, weights='quadratic', labels=list(range(7))), mae=float(np.abs(y - p).mean()), adj=float((np.abs(y - p) <= 1).mean()))

def selection_score(m):
    return 0.5 * (m['acc'] + m['f1'])

def per_epoch(pred):
    rows = []
    for (ep, split), g in pred.groupby(['epoch', 'split']):
        rows.append(dict(epoch=ep, split=split, **metrics(g['label'], g['pred'])))
    for ep, g in pred.groupby('epoch'):
        rows.append(dict(epoch=ep, split='val+test', **metrics(g['label'], g['pred'])))
    m = pd.DataFrame(rows)
    m['score'] = 0.5 * (m['acc'] + m['f1'])
    return m

def smoothed_pick(m, split, window=SMOOTH_WINDOW):
    s = m[m['split'] == split].set_index('epoch')['score'].sort_index()
    sm = s.rolling(window, center=True, min_periods=min(len(s), max(1, window // 2 + 1))).mean()
    return (int(sm.idxmax()), float(sm.max()))

def bootstrap(y, p, n=N_BOOT, seed=SEED):
    y, p = (np.asarray(y, int), np.asarray(p, int))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    boot = pd.DataFrame([metrics(y[i], p[i]) for i in idx])
    return {k: (float(boot[k].quantile(0.025)), float(boot[k].quantile(0.975))) for k in ('acc', 'acc4', 'f1', 'qwk', 'mae', 'adj')}

def analyze(run_dir, window=SMOOTH_WINDOW):
    run_dir = Path(run_dir)
    pred = pd.read_csv(run_dir / 'epoch_predictions.csv')
    m = per_epoch(pred)
    out = {'run': run_dir.name, 'epochs': int(pred['epoch'].max()), 'selection': f'centred {window}-epoch mean of real-val (acc + macro-F1) / 2'}
    ep, sm = smoothed_pick(m, 'val', window)
    out['selected_epoch'], out['selected_smoothed_val_score'] = (ep, sm)
    at = pred[pred['epoch'] == ep]
    for split, g in [('val', at[at['split'] == 'val']), ('test', at[at['split'] == 'test']), ('val+test', at)]:
        out[f'selected_{split}'] = metrics(g['label'], g['pred'])
        out[f'selected_{split}_ci95'] = bootstrap(g['label'], g['pred'])
    v = m[m['split'] == 'val'].set_index('epoch')
    ep_raw = int(v['f1'].idxmax())
    out['raw_best_val_f1_epoch'] = {'epoch': ep_raw, **v.loc[ep_raw, ['acc', 'acc4', 'f1']].to_dict()}
    last = m[m['epoch'] > m['epoch'].max() - TYPICAL_LAST]
    out['typical_last_epochs'] = {s: last[last['split'] == s][['acc', 'acc4', 'f1', 'qwk', 'mae']].mean().to_dict() for s in ('val', 'test', 'val+test')}
    m.to_csv(run_dir / 'epoch_metrics.csv', index=False)
    with open(run_dir / 'selection_report.json', 'w') as f:
        json.dump(out, f, indent=2, default=float)
    return out

def summary_line(r):
    s, t = (r['selected_test'], r['typical_last_epochs']['val+test'])
    return f"{r['run']}: epoch {r['selected_epoch']} (smoothed) | TEST acc {s['acc']:.0%} acc4 {s['acc4']:.0%} F1 {s['f1']:.3f} QWK {s['qwk']:.3f} | typical val+test acc {t['acc']:.0%} acc4 {t['acc4']:.0%}"

def predictions_from_checkpoints(run_dir, cache_dir, suffix, out_dir, batch_size=2, num_workers=4):
    import torch
    from torch.utils.data import DataLoader
    from models.masked_attention_classification_3d.memmap_dataset import MemmapBraakDataset, open_split
    from models.braak_mriless.eval_ensemble import head_cum
    from models.masked_attention_classification_3d.train_model_large import Braak3DCNN_L, amp_autocast, DEVICE
    run_dir, cache_dir = (Path(run_dir), Path(cache_dir))
    loaders = {}
    for split in ('val', 'test'):
        mm, df = open_split(cache_dir / f'real_{split}{suffix}.npy', cache_dir / f'real_{split}{suffix}_manifest.csv')
        loaders[split] = (df, DataLoader(MemmapBraakDataset(mm, df['mm_index'].values, df['label'].values), batch_size=batch_size, num_workers=num_workers))
    rows = []
    ckpts = sorted(run_dir.glob('checkpoints/epoch*.pth'))
    model = None
    for ck_path in ckpts:
        ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
        if model is None:
            cfg = ck.get('config', {})
            model = Braak3DCNN_L(in_channels=8, base_channels=cfg.get('base_channels', 32), dropout=cfg.get('dropout', 0.5), num_classes=ck.get('num_classes', 7), drop_path=cfg.get('drop_path', 0.1))
            head = cfg.get('head', 'CORN')
            if head != 'CORN':
                model.head[-1] = torch.nn.Linear(model.head[-1].in_features, ck.get('num_classes', 7) if head == 'CE' else 1)
            model.head_kind = head
            if cfg.get('zero_roi'):
                keep = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 1.0]).view(1, 8, 1, 1, 1)
                model.register_forward_pre_hook(lambda m, args: (args[0] * keep.to(args[0].device, args[0].dtype),) + tuple(args[1:]))
            model = model.to(DEVICE)
        model.load_state_dict({k: v for k, v in ck['model_state'].items() if not k.startswith('region_head')})
        model.eval()
        for split, (df, loader) in loaders.items():
            preds, probs = ([], [])
            with torch.no_grad():
                for x, _ in loader:
                    with amp_autocast():
                        lg = model(x.to(DEVICE, non_blocking=True))
                    cum = head_cum(model, lg)
                    preds.extend((lg.float().argmax(1) if model.head_kind == 'CE' else (cum > 0.5).sum(1)).cpu().numpy())
                    probs.extend(cum.cpu().numpy())
            for r, pr, pb in zip(df.itertuples(), preds, probs):
                rows.append(dict(epoch=int(ck['epoch']), split=split, sample_id=r.sample_id, subject=getattr(r, 'subject', ''), label=int(r.label), pred=int(pr), **{f'p_gt{k}': float(v) for k, v in enumerate(pb)}))
        print(f'  {ck_path.name}: done', flush=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / 'epoch_predictions.csv', index=False)
if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0] == '--rebuild':
        predictions_from_checkpoints(args[1], args[2], args[3], args[4])
        args = [args[4]]
    for run in args:
        print(summary_line(analyze(run)))
