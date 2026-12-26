import os
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import linalg
from models.synthetic_data_generator.final_cv import common as C
OUT = C.OUT_ROOT / os.environ.get('FM_OUT', 'metrics')
STEP = os.environ.get('FM_STEP', 'report')
FOLDS = [int(x) for x in os.environ.get('FM_FOLDS', '0,1,2,3,4').split(',')]
SETS = {'final': FOLDS, 'nograph': [int(x) for x in os.environ.get('FM_NOGRAPH_FOLD', '0').split(',')]}
SUBSETS = {'ins': {'G1', 'topology_insert'}, 'rem': {'G1', 'topology_remove'}}
if os.environ.get('FM_SETS'):
    SETS = {s: f for s, f in {**SETS, **{s: FOLDS for s in SUBSETS}}.items() if s in os.environ['FM_SETS'].split(',')}
PER_STAGE = int(os.environ.get('FM_PER_STAGE', '60'))
B = int(os.environ.get('FM_BOOT', '200'))
LIMIT = int(os.environ.get('FM_LIMIT', '0'))
MED3D = C.REPO / 'models/pretrained/medicalnet/resnet_50_23dataset.pth'
SIZE = 128
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def select():
    df = C.load_scans()
    rows = [dict(uid=f'real:{r.key}', kind='real', fold=-1, key=r.key, subject=str(r.subject_id), stage=int(r.label), site=r.site, pet=r.pet, seg=r.seg, braak=r.expert_map, method='real') for r in df.itertuples()]
    for name, folds in SETS.items():
        for k in folds:
            f = C.OUT_ROOT / ('final' if name in SUBSETS else name) / f'fold{k}' / 'synthetic_master_index.csv'
            if not f.exists():
                print(f'{name} fold {k}: no index yet, skipped', flush=True)
                continue
            idx = pd.read_csv(f)
            if name in SUBSETS:
                kinds = np.where(idx.method == 'G1', 'G1', 'topology_' + idx['mode'].astype(str))
                idx = idx[np.isin(kinds, sorted(SUBSETS[name]))]
            pick = pd.concat([g.sample(min(len(g), PER_STAGE), random_state=1000 + k) for _, g in idx.groupby('new_label')])
            rows += [dict(uid=f'{name}:{r.sample_id}', kind=name, fold=k, key=r.sample_id, subject=str(r.original_subject_id), stage=int(r.new_label), site=r.source, pet=r.synth_pet_path, seg=r.seg_file, braak=r.expert_stage_map, method=r.method) for r in pick.itertuples()]
    t = pd.DataFrame(rows)
    t.to_csv(C.guarded(OUT / 'scans.csv'), index=False)
    print(t.groupby(['kind', 'fold']).size().to_string(), flush=True)
    return t

def scans():
    return pd.read_csv(OUT / 'scans.csv')

def load(r):
    pet = np.ascontiguousarray(np.asarray(nib.load(r['pet']).dataobj), dtype=np.float32)
    brain = np.asarray(nib.load(r['seg']).dataobj) > 0
    return (pet, brain)

def med3d():
    from monai.networks.nets import resnet50
    m = resnet50(spatial_dims=3, n_input_channels=1, conv1_t_size=7, conv1_t_stride=2, shortcut_type='B', bias_downsample=False, feed_forward=False)
    sd = torch.load(MED3D, map_location='cpu', weights_only=False)['state_dict']
    missing, unexpected = m.load_state_dict({k.replace('module.', '', 1): v for k, v in sd.items()}, strict=False)
    assert not unexpected and all((k.startswith('fc') for k in missing)), (missing, unexpected)
    return m.to(DEV).eval()

def med3d_input(pet, brain):
    z = np.argwhere(brain)
    lo, hi = (np.maximum(z.min(0) - 4, 0), np.minimum(z.max(0) + 5, brain.shape))
    p, b = (pet[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], brain[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    v = p[b]
    x = np.where(b, (p - v.mean()) / (v.std() + 1e-06), 0.0).astype(np.float32)
    x = torch.from_numpy(x)[None, None].to(DEV)
    return F.interpolate(x, size=(SIZE,) * 3, mode='trilinear', align_corners=False)

def ms_input(pet):
    x = torch.from_numpy(np.clip(pet, 0, 4))[None, None].to(DEV)
    return F.avg_pool3d(x, 2)

def features():
    from concurrent.futures import ThreadPoolExecutor
    t = scans()
    if LIMIT:
        t = t.groupby('kind').head(LIMIT)
    m = med3d()
    feats, small = (np.zeros((len(t), 2048), np.float32), np.zeros((len(t), 128, 128, 128), np.float16))
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for i, (pet, brain) in enumerate(ex.map(load, t.to_dict('records'))):
            feats[i] = m(med3d_input(pet, brain)).float().cpu().numpy()[0]
            small[i] = ms_input(pet)[0, 0].half().cpu().numpy()
            if (i + 1) % 200 == 0:
                print(f'  features {i + 1}/{len(t)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    np.save(C.guarded(OUT / 'med3d_features.npy'), feats)
    np.save(C.guarded(OUT / 'suvr_2mm.npy'), small)
    t.to_csv(C.guarded(OUT / 'features_scans.csv'), index=False)
    print(f'features of {len(t)} scans in {(time.time() - t0) / 60:.1f} min', flush=True)

def frechet(a, b):
    mu1, mu2 = (a.mean(0), b.mean(0))
    a1, a2 = (a - mu1, b - mu2)
    n1, n2 = (len(a), len(b))
    m = a1 @ a2.T
    lam = linalg.eigvalsh(m @ m.T) / ((n1 - 1) * (n2 - 1))
    tr_covmean = np.sqrt(np.clip(lam, 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + (a1 ** 2).sum() / (n1 - 1) + (a2 ** 2).sum() / (n2 - 1) - 2 * tr_covmean)

def kid(a, b):
    d = a.shape[1]
    k = lambda x, y: (x @ y.T / d + 1) ** 3
    m, n = (len(a), len(b))
    kxx, kyy, kxy = (k(a, a), k(b, b), k(a, b))
    return float((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean())

def roles(k):
    return pd.read_csv(C.FOLDS).set_index('key')[f'role_f{k}']

def draws(t, kind, k, rng):
    real = t[t.kind == 'real']
    role = real.key.map(roles(k))
    R = real[role.isin(['val', 'test'])]
    T = real[role == 'train']
    S = t[(t.kind == kind) & (t.fold == k)]
    pools = {name: {st: g.index.values for st, g in P.groupby('stage')} for name, P in (('S', S), ('T', T))}
    out = []
    for _ in range(B):
        r = rng.choice(R.index.values, len(R), replace=True)
        counts = t.loc[r, 'stage'].value_counts()
        pick = {}
        for name in ('S', 'T'):
            sel = []
            for st, n in counts.items():
                pool = pools[name].get(st)
                if pool is None or not len(pool):
                    near = min(pools[name], key=lambda s: abs(s - st))
                    pool = pools[name][near]
                sel.append(rng.choice(pool, n, replace=n > len(pool)))
            pick[name] = np.concatenate(sel)
        out.append((r, pick['S'], pick['T']))
    return out

def summarize(vals):
    v = np.asarray(vals, float)
    return dict(mean=float(np.mean(v)), median=float(np.median(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))

def fid_kid():
    t = pd.read_csv(OUT / 'features_scans.csv')
    f = np.load(OUT / 'med3d_features.npy').astype(np.float64)
    rows = []
    for kind, folds in SETS.items():
        for k in folds:
            if not ((t.kind == kind) & (t.fold == k)).any():
                continue
            rng = np.random.default_rng(7 + k)
            res = {m: [] for m in ('fid_syn', 'fid_real', 'kid_syn', 'kid_real')}
            for r, s, tr in draws(t, kind, k, rng):
                res['fid_syn'].append(frechet(f[s], f[r]))
                res['fid_real'].append(frechet(f[tr], f[r]))
                res['kid_syn'].append(1000 * kid(f[s], f[r]))
                res['kid_real'].append(1000 * kid(f[tr], f[r]))
            for m, v in res.items():
                rows.append(dict(set=kind, fold=k, metric=m, n=B, **summarize(v)))
            print(f"{kind} fold {k}: median FID syn {np.median(res['fid_syn']):.3f} vs real {np.median(res['fid_real']):.3f}; KID syn {np.median(res['kid_syn']):.3f} vs real {np.median(res['kid_real']):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(C.guarded(OUT / 'fid_kid.csv'), index=False)

def msssim():
    from monai.metrics import MultiScaleSSIMMetric
    t = pd.read_csv(OUT / 'features_scans.csv')
    x = np.load(OUT / 'suvr_2mm.npy', mmap_mode='r')
    metric = MultiScaleSSIMMetric(spatial_dims=3, data_range=4.0, kernel_size=7)
    rows = []

    def pairs(idx, rng, n=100):
        idx = np.asarray(idx)
        out = []
        while len(out) < n:
            a, b = rng.choice(idx, 2, replace=False)
            if t.at[a, 'subject'] != t.at[b, 'subject']:
                out.append((a, b))
        return out
    with torch.no_grad():
        for kind, folds in SETS.items():
            for k in folds:
                S = t[(t.kind == kind) & (t.fold == k)].index
                if not len(S):
                    continue
                real = t[t.kind == 'real']
                R = real[real.key.map(roles(k)).isin(['val', 'test'])].index
                rng = np.random.default_rng(11 + k)
                for name, idx in (('syn', S), ('real', R)):
                    vals = []
                    for a, b in pairs(idx, rng):
                        xa = torch.from_numpy(np.asarray(x[a], np.float32))[None, None].to(DEV)
                        xb = torch.from_numpy(np.asarray(x[b], np.float32))[None, None].to(DEV)
                        vals.append(float(metric(xa, xb).mean()))
                    rows.append(dict(set=kind, fold=k, metric=f'msssim_{name}', n=len(vals), **summarize(vals)))
                print(f"{kind} fold {k}: MS-SSIM syn {rows[-2]['mean']:.3f} vs real {rows[-1]['mean']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(C.guarded(OUT / 'msssim.csv'), index=False)

def frd_jobs():
    t = scans()
    if LIMIT:
        t = t.groupby('kind').head(LIMIT)
    t[['uid', 'pet', 'seg', 'braak']].to_csv(C.guarded(OUT / 'frd_jobs.csv'), index=False)
    print(f"{len(t)} FRD jobs -> {OUT / 'frd_jobs.csv'}; run frd_extract.py in envs/frd", flush=True)

def frd():
    t = scans()
    fx = pd.read_csv(OUT / 'frd_features.csv').set_index('uid')
    t = t[t.uid.isin(fx.index)].reset_index(drop=True)
    fx = fx.loc[t.uid]
    num = [c for c in fx.columns if not c.endswith('error')]
    groups = {'brain': [c for c in num if c.startswith('brain__')], 'rois': [c for c in num if c.startswith('B') and '__' in c]}
    rows = []
    for g, cols in groups.items():
        X = fx[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        real = (t.kind == 'real').values
        mu, sd = (X[real].mean(), X[real].std().replace(0, 1.0))
        Z = ((X - mu) / sd).fillna(0.0).values
        for kind, folds in SETS.items():
            for k in folds:
                if not ((t.kind == kind) & (t.fold == k)).any():
                    continue
                rng = np.random.default_rng(13 + k)
                syn, rr = ([], [])
                for r, s, tr in draws(t, kind, k, rng):
                    syn.append(frechet(Z[s], Z[r]))
                    rr.append(frechet(Z[tr], Z[r]))
                rows.append(dict(set=kind, fold=k, metric=f'frd_{g}_syn', n=B, **summarize(syn)))
                rows.append(dict(set=kind, fold=k, metric=f'frd_{g}_real', n=B, **summarize(rr)))
                print(f'{kind} fold {k}: FRD {g} syn {np.mean(syn):.1f} vs real {np.mean(rr):.1f}', flush=True)
    pd.DataFrame(rows).to_csv(C.guarded(OUT / 'frd.csv'), index=False)

class SmallCNN(torch.nn.Module):

    def __init__(self):
        super().__init__()
        ch = [16, 32, 64, 128]
        layers = [torch.nn.Conv3d(1, ch[0], 3, stride=2, padding=1), torch.nn.BatchNorm3d(ch[0]), torch.nn.ReLU(True)]
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [torch.nn.Conv3d(a, b, 3, padding=1), torch.nn.BatchNorm3d(b), torch.nn.ReLU(inplace=True), torch.nn.MaxPool3d(2)]
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3, 4)))[:, 0]

def c2st3d():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    t = pd.read_csv(OUT / 'features_scans.csv')
    x = np.load(OUT / 'suvr_2mm.npy', mmap_mode='r')
    rows = []
    for kind, folds in SETS.items():
        for k in folds:
            S = t[(t.kind == kind) & (t.fold == k)]
            if not len(S):
                continue
            real = t[t.kind == 'real']
            T = real[real.key.map(roles(k)) == 'train']
            rng = np.random.default_rng(17 + k)
            pick = []
            for st, n in T.stage.value_counts().items():
                pool = S[S.stage == st].index.values
                if len(pool):
                    pick.append(rng.choice(pool, min(n, len(pool)), replace=False))
            Sx = t.loc[np.concatenate(pick)]
            d = pd.concat([T.assign(y=0), Sx.assign(y=1)])
            idx, y, grp = (d.index.values, d.y.values, d.subject.values)
            prob = np.zeros(len(d))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=k).split(idx, y, grp):
                torch.manual_seed(k)
                net = SmallCNN().to(DEV)
                opt = torch.optim.AdamW(net.parameters(), 0.001, weight_decay=0.0001)
                for ep in range(25):
                    net.train()
                    for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 8)):
                        xb = torch.from_numpy(np.asarray(x[idx[b]], np.float32))[:, None].to(DEV)
                        if rng.random() < 0.5:
                            xb = torch.flip(xb, dims=[2])
                        loss = F.binary_cross_entropy_with_logits(net(xb), torch.from_numpy(y[b]).float().to(DEV))
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    for b in np.array_split(te, max(1, len(te) // 8)):
                        xb = torch.from_numpy(np.asarray(x[idx[b]], np.float32))[:, None].to(DEV)
                        prob[b] = torch.sigmoid(net(xb)).cpu().numpy()
            auc = roc_auc_score(y, prob)
            rows.append(dict(set=kind, fold=k, metric='c2st3d_auc', n=len(d), mean=auc, lo=np.nan, hi=np.nan))
            print(f'{kind} fold {k}: deep real-vs-synthetic AUC {auc:.3f} ({len(T)} real vs {len(Sx)} synthetic)', flush=True)
    pd.DataFrame(rows).to_csv(C.guarded(OUT / 'c2st3d.csv'), index=False)

def report():
    parts = [pd.read_csv(OUT / f) for f in ('fid_kid.csv', 'msssim.csv', 'frd.csv', 'c2st3d.csv') if (OUT / f).exists()]
    d = pd.concat(parts, ignore_index=True)
    rf = []
    for k in FOLDS if 'final' in SETS else []:
        q = C.OUT_ROOT / 'final' / f'fold{k}' / 'qc' / 'qc.md'
        if q.exists():
            for line in q.read_text().splitlines():
                if line.startswith('| all |'):
                    rf.append(dict(set='final', fold=k, metric='c2st_rf_auc', mean=float(line.split('|')[3].split()[0])))
    if rf:
        d = pd.concat([d, pd.DataFrame(rf)], ignore_index=True)
    d.to_csv(C.guarded(OUT / 'metrics_long.csv'), index=False)
    md = ['# Synthetic-data metrics', '', "Per fold: median [95% interval] over bootstrap draws (C2ST: the AUC); synthetic vs the fold's held-out real scans, and the real training scans vs the same held-out scans (real reference).", '']
    for kind in SETS:
        sub = d[d.set == kind]
        if not len(sub):
            continue
        md += [f'## {kind}', '', '| metric | ' + ' | '.join((f'fold {k}' for k in sorted(sub.fold.unique()))) + ' | mean |', '|---' * (sub.fold.nunique() + 2) + '|']
        for m, g in sub.groupby('metric', sort=False):
            g = g.set_index('fold').sort_index()
            pt = g['median'].where(g['median'].notna(), g['mean']) if 'median' in g else g['mean']
            cells = [f'{pt[r.Index]:.3f}' + (f' [{r.lo:.3f}, {r.hi:.3f}]' if pd.notna(getattr(r, 'lo', np.nan)) else '') for r in g.itertuples()]
            md.append(f'| {m} | ' + ' | '.join(cells) + f' | {pt.mean():.3f} |')
        md.append('')
    C.guarded(OUT / 'metrics.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)

def main():
    steps = {'select': [select], 'features': [features], 'fid': [fid_kid], 'msssim': [msssim], 'frd_jobs': [frd_jobs], 'frd': [frd], 'c2st3d': [c2st3d], 'report': [report], 'gpu': [features, fid_kid, msssim, c2st3d]}
    for fn in steps[STEP]:
        print(f"== {time.strftime('%H:%M')} {fn.__name__}", flush=True)
        fn()
if __name__ == '__main__':
    main()
