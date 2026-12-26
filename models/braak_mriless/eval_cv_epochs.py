import argparse
import glob
import re
import time
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from models.baselines.common import BOUT, guarded
from models.baselines.cv.mrifree_reference import DST as REF
from models.baselines.cv.mrifree_reference import compute_val, pred_dir, val_dir
from models.braak_mriless.common import FOLDS_CSV, OUT, REPO, eval_labels, load_folds, load_real
from models.braak_mriless.eval_ensemble import head_cum, load_cnn
from models.braak_mriless.eval_mriless_staging import braak_of, to_1mm
from models.braak_mriless.phase1_cnn_tolerance import channels
from models.masked_attention_classification_3d.benchmark_eval import SMOOTH_WINDOW, metrics, selection_score, smoothed_pick
from models.masked_attention_classification_3d.label_prior import class_probs, priors, run_priors
DEV = torch.device('cuda')
DST = BOUT / 'cv_results' / 'staging' / 'epochs'
G4 = np.array([0, 1, 1, 2, 2, 3, 3])

def saved_epochs(run):
    files = glob.glob(str(REPO / f'models/benchmark_runs/{run}/checkpoints/epoch*_*.pth'))
    return sorted((int(re.search('epoch(\\d{3})_', f).group(1)) for f in files))

@torch.no_grad()
def cum_all(cnns, raw, maps):
    out = np.zeros((len(cnns), len(maps), 6), dtype=np.float32)
    for j, s in enumerate(maps):
        x = channels(raw, s)[None]
        xf = torch.flip(x, dims=[2])
        for e, cnn in enumerate(cnns):
            with torch.amp.autocast('cuda'):
                out[e, j] = torch.stack([head_cum(cnn, cnn(xx))[0].float() for xx in (x, xf)]).mean(0).cpu().numpy()
    return out

def accs(g, col):
    y, p = (g.label.values, g[col].values)
    return (100 * np.mean(y == p), 100 * np.mean(G4[y] == G4[p]))

def summarize(run, k, tag, sources):
    summary, best, info = ([], {}, {})
    for src in sources:
        files = sorted(glob.glob(str(DST / f'{src}__{run}{tag}_valtest*.csv')))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(['epoch', 'key'])
        df['label'] = df.key.map(eval_labels()).astype(int)
        rows = []
        for ep, g in df.groupby('epoch'):
            row = dict(source=src, epoch=int(ep), n_val=int((g.role == 'val').sum()), n_test=int((g.role == 'test').sum()))
            for name, gg in (('val', g[g.role == 'val']), ('test', g[g.role == 'test']), ('valtest', g)):
                for col, suf in (('pred', ''), ('pred_raw', '_raw')):
                    row[f'{name}_acc7{suf}'], row[f'{name}_acc4{suf}'] = accs(gg, col)
            gv = g[g.role == 'val']
            row['val_score'] = selection_score(metrics(gv.label, gv.pred))
            rows.append(row)
        s = pd.DataFrame(rows)
        best[src], _ = smoothed_pick(s.assign(split='val', score=s.val_score), 'val')
        b = s.set_index('epoch').loc[best[src]]
        info[src] = f'epochs {s.epoch.min()}-{s.epoch.max()} ({len(s)}), {int(b.n_val)} val + {int(b.n_test)} test scans'
        df[df.epoch == best[src]].to_csv(guarded(DST / f'{src}__{run}{tag}_best_val_per_scan.csv'), index=False)
        summary += rows
        print(f'{src}: best epoch on val = {best[src]} (val Acc7 {b.val_acc7:.1f}, Acc4 {b.val_acc4:.1f}; test Acc7 {b.test_acc7:.1f}, Acc4 {b.test_acc4:.1f})', flush=True)
    out = pd.DataFrame(summary)
    out.to_csv(guarded(DST / f'{run}{tag}_valtest_epochs.csv'), index=False)
    md = [f"# {run}: every epoch on fold {k}'s val + test scans", '', 'Acc7 / Acc4 (%), prior-corrected prediction (raw in brackets). Best epoch per source: the pre-declared rule of the training script, the highest centred ' + str(SMOOTH_WINDOW) + '-epoch mean of val (Acc7 + macro-F1) / 2 (test is never used to choose).', '']
    for src in best:
        md += [f'## {src}: best epoch {best[src]} ({info[src]})', '', '| epoch | val | test | val + test |', '|---|---|---|---|']
        for r in out[out.source == src].itertuples():
            cell = lambda p: f"{getattr(r, p + '_acc7'):.1f} / {getattr(r, p + '_acc4'):.1f} [{getattr(r, p + '_acc7_raw'):.1f} / {getattr(r, p + '_acc4_raw'):.1f}]"
            star = ' **best**' if r.epoch == best[src] else ''
            md.append(f"| {r.epoch}{star} | {cell('val')} | {cell('test')} | {cell('valtest')} |")
        md.append('')
    guarded(DST / f'{run}{tag}_valtest_epochs.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--source', action='append', default=None, help='mri and/or dfm_cv (default both)')
    ap.add_argument('--folds-csv', default=str(FOLDS_CSV))
    ap.add_argument('--prior-cache', default=str(REPO / 'data/cv/cnn_cache_v2'), help="the run's cache folder (its synth_cvf<k> and real_train_cvf<k> manifests give the class priors)")
    ap.add_argument('--no-prior', action='store_true', help='opt-out: no prior correction (pred = raw prediction)')
    ap.add_argument('--synth-frac', type=float, default=None, help="override the run's TRAIN_SYNTH_FRAC (default: read from its checkpoint config)")
    ap.add_argument('--real-repeat', type=int, default=None, help="override the run's TRAIN_REAL_REPEAT (default: read from its checkpoint config)")
    ap.add_argument('--epochs', default='', help='comma list (default: every saved epoch, then the summary)')
    ap.add_argument('--summarize', action='store_true', help='only the summary, from the per-scan files on disk')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: the first N val and N test scans only')
    ap.add_argument('--tag', default='', help='suffix for the output names (e.g. smoke)')
    ap.add_argument('--samples', type=int, default=0, help="opt-in (ablation 'one sample, no averaging'): use only the first N anatomy samples of each scan (0 = all); pair it with a --tag")
    ap.add_argument('--zero-roi', action='store_true', help="opt-in (the 'CNN, no anatomy' baseline trained with TRAIN_ZERO_ROI=1): one all-zero anatomy map per scan, so the Braak ROI channels 1-6 are zero as in its training; the source still sets the SUVR scale of the SUVR > 1.3 channel (mri: the MRI reference; dfm_cv: ours)")
    a = ap.parse_args()
    k, sources = (a.fold, a.source or ['mri', 'dfm_cv'])
    tag = f'_{a.tag}' if a.tag else ''
    if a.summarize:
        summarize(a.run, k, tag, sources)
        return
    folds = load_folds(a.folds_csv)
    sel = folds[folds[f'role_f{k}'].isin(['val', 'test'])].copy()
    sel['role'] = sel[f'role_f{k}']
    if a.limit:
        sel = sel.groupby('role').head(a.limit)
    real = load_real().set_index('key')
    lab2 = np.load(OUT / 'anatomy_2mm_expert' / 'real_lab.npy', mmap_mode='r')
    eps = [int(e) for e in a.epochs.split(',')] if a.epochs else saved_epochs(a.run)
    cnns = [load_cnn(a.run, e) for e in eps]
    pi_train = pi_real = None
    if not a.no_prior:
        man = (f'{a.prior_cache}/synth_cvf{k}_manifest.csv', f'{a.prior_cache}/real_train_cvf{k}_manifest.csv')
        if a.synth_frac is None and a.real_repeat is None:
            pi_train, pi_real = run_priors(cnns[0].train_config, *man)
        else:
            cfg = cnns[0].train_config
            pi_train, pi_real = priors(*man, cfg.get('synth_train_frac', 0.98) if a.synth_frac is None else a.synth_frac, cfg.get('real_train_repeat', 1) if a.real_repeat is None else a.real_repeat)
    print(f'{a.run}: epochs {eps}; {len(sel)} scans ({sel.role.value_counts().to_dict()}); sources {sources}', flush=True)
    for src in sources:
        fac = None
        if src != 'mri':
            f = REF / f'{src}__valcal_f{k}.csv'
            ref = pd.read_csv(f) if f.exists() else compute_val(src, k)
            fac = {(r.role, r.key): float(r.factor) for r in ref.itertuples()}
        rows, t0 = ([], time.time())
        for i, r in enumerate(sel.itertuples()):
            if src == 'mri':
                maps2 = [np.asarray(lab2[r.real_index])]
            else:
                d = val_dir(src, k) if r.role == 'val' else pred_dir(src, k)
                maps2 = list(np.load(d / f'{r.key}.npz')['samples'])
                if a.samples:
                    maps2 = maps2[:a.samples]
            if a.zero_roi:
                maps2 = [np.zeros_like(maps2[0])]
            raw = torch.from_numpy(np.asarray(nib.load(real.at[r.key, 'suvr_pet_file']).dataobj, dtype=np.float32)).to(DEV)
            pet = raw if fac is None else raw * fac[r.role, r.key]
            maps = [braak_of(to_1mm(torch.from_numpy(m).to(DEV))) for m in maps2]
            cum = cum_all(cnns, pet, maps)
            for e, ep in enumerate(eps):
                cp = class_probs(pd.DataFrame(cum[e].mean(0)[None], columns=[f'p_gt{j}' for j in range(6)]))[0]
                cp = raw_cp = cp / cp.sum()
                if pi_train is not None:
                    cp = cp * (pi_real / pi_train)
                    cp = cp / cp.sum()
                rows.append(dict(epoch=ep, role=r.role, key=r.key, fold=k, site=r.site, subject=r.subject_id, label=int(r.label), pred=int(cp.argmax()), **{f'p{j}': float(cp[j]) for j in range(7)}, pred_raw=int(raw_cp.argmax()), **{f'r{j}': float(raw_cp[j]) for j in range(7)}, spread=float(cum[e].sum(1).std()), K=len(maps), label_v1=int(r.label_v1) if 'label_v1' in folds.columns else int(r.label)))
            print(f'  {src}: {i + 1}/{len(sel)} scans ({(time.time() - t0) / 60:.1f} min)', flush=True)
        part = f'_e{min(eps)}-{max(eps)}' if a.epochs else ''
        pd.DataFrame(rows).to_csv(guarded(DST / f'{src}__{a.run}{tag}_valtest{part}.csv'), index=False)
        print(f'{src}: epochs {eps} done ({(time.time() - t0) / 60:.1f} min)', flush=True)
    print(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
    if not a.epochs:
        summarize(a.run, k, tag, sources)
if __name__ == '__main__':
    main()
