import glob
import sys
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, f1_score
from models.braak_mriless.common import LABEL_TABLE, OUT, REPO, eval_labels, guarded, site_of
from models.braak_mriless.eval_mriless_staging import braak_of, to_1mm
from models.braak_mriless.phase1_cnn_tolerance import channels
from models.masked_attention_classification_3d.label_prior import class_probs, run_priors
from models.masked_attention_classification_3d.train_model_large import Braak3DCNN_L
import os
DEV = torch.device('cuda')
MAPS = OUT / 'predictions' / os.environ.get('EVAL_MAPS', 'anatomy_dfm_2mm_expert_ft_best_K8s6')
MASKS = os.environ.get('EVAL_MASKS', 'expert')
PRIOR = os.environ.get('EVAL_PRIOR', 'run')
PRE = REPO / 'data/synthetic_expert_transplant/precomputed'
G4 = np.array([0, 1, 1, 2, 2, 3, 3])

def load_cnn(run, epoch):
    path = glob.glob(str(REPO / f'models/benchmark_runs/{run}/checkpoints/epoch{epoch:03d}_*.pth'))[0]
    return load_cnn_file(path)

def load_cnn_file(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['config']
    m = Braak3DCNN_L(in_channels=8, base_channels=cfg['base_channels'], dropout=cfg['dropout'], num_classes=ck['num_classes'], drop_path=cfg['drop_path'])
    head = cfg.get('head', 'CORN')
    if head != 'CORN':
        m.head[-1] = torch.nn.Linear(m.head[-1].in_features, ck['num_classes'] if head == 'CE' else 1)
    state = {k: v for k, v in ck['model_state'].items() if not k.startswith('region_head')}
    m.load_state_dict(state)
    m.head_kind = head
    m.train_config = cfg
    return m.to(DEV).eval()

def head_cum(cnn, logits):
    kind = getattr(cnn, 'head_kind', 'CORN')
    if kind == 'CE':
        return torch.softmax(logits.float(), 1).flip(1).cumsum(1).flip(1)[:, 1:]
    if kind == 'MSE':
        return (logits[:, :1].float() > torch.arange(6, device=logits.device, dtype=torch.float32) + 0.5).float()
    return torch.cumprod(torch.sigmoid(logits.float()), 1)

@torch.no_grad()
def cum_probs(cnn, raw, smaps, tta):
    out = []
    for s in smaps:
        x = channels(raw, s)[None]
        xs = [x, torch.flip(x, dims=[2])] if tta else [x]
        for xx in xs:
            with torch.amp.autocast('cuda'):
                out.append(head_cum(cnn, cnn(xx))[0])
    return torch.stack(out).mean(0).cpu().numpy()

def metrics(y, p):
    y, p = (np.asarray(y, int), np.asarray(p, int))
    labels = sorted(set(y))
    f1s = f1_score(y, p, average=None, labels=labels, zero_division=0)
    return dict(n=len(y), acc=np.mean(y == p) * 100, acc4=np.mean(G4[y] == G4[p]) * 100, f1=f1_score(y, p, average='macro', labels=labels, zero_division=0), wf1=f1_score(y, p, average='weighted', labels=labels, zero_division=0), qwk=cohen_kappa_score(y, p, weights='quadratic'), per_f1=dict(zip(labels, f1s)))

def report(tag, df, comps, prob, md_path):
    y = df.label.values
    md = [f'# {tag}: 50 val + test scans, reference labels (prior-corrected)', '', f"Components: {', '.join(comps)}", '']
    for setting in ('mrifree', 'mri'):
        p = prob[setting].argmax(1)
        df[f'pred_{setting}'] = p
        md += [f"## {('MRI-free (final flow-matching anatomy)' if setting == 'mrifree' else 'MRI ROIs (reference)')}", '', '| scans | n | 7-stage % | 4-class % | macro-F1 | weighted-F1 | QWK |', '|---|---|---|---|---|---|---|']
        for name, m in (('val + test', np.ones(len(df), bool)), ('val', df.split.values == 'val'), ('test', df.split.values == 'test'), ('site1', df.site.values == 'site1'), ('site2', df.site.values == 'site2')):
            r = metrics(y[m], p[m])
            md.append(f"| {name} | {r['n']} | {r['acc']:.1f} | {r['acc4']:.1f} | {r['f1']:.3f} | {r['wf1']:.3f} | {r['qwk']:.3f} |")
        r = metrics(y, p)
        md += ['', 'Per-class F1 (val + test): ' + ', '.join((f'{k}: {v:.2f}' for k, v in r['per_f1'].items())), '']
        ct = pd.crosstab(pd.Series(y, name='label'), pd.Series(p, name='model'))
        md += ['Confusion (rows = reference label):', '', '| label \\ model | ' + ' | '.join(map(str, ct.columns)) + ' |', '|---' * (len(ct.columns) + 1) + '|'] + [f'| {i} | ' + ' | '.join((str(x) for x in row)) + ' |' for i, row in zip(ct.index, ct.values)] + ['']
    err = df[df.pred_mrifree != df.label]
    md += ['## MRI-free errors', '', '| scan | split | site | label | model | P(label) |', '|---|---|---|---|---|---|']
    for r in err.itertuples():
        md.append(f"| {r.key[:6]} | {r.split} | {r.site} | {r.label} | {r.pred_mrifree} | {prob['mrifree'][df.index.get_loc(r.Index), r.label]:.2f} |")
    open(md_path, 'w').write('\n'.join(md) + '\n')
    return '\n'.join(md)

def main():
    tag, spec = (sys.argv[1], sys.argv[2])
    tta = '--tta' in sys.argv
    comps = [(s.split(':')[0], int(s.split(':')[1])) for s in spec.split(',')]
    res = OUT / 'ensemble' / tag
    lab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    lab['key'] = lab.subject_id + '_' + lab.scan_identifier
    lab = lab[lab.split.isin(['val', 'test'])].reset_index(drop=True)
    cfg = load_cnn(*comps[0]).train_config
    if PRIOR == 'realonly':
        cfg = {**cfg, 'synth_in_train': False}
    pt, pr = run_priors(cfg, PRE / 'synth_7c_expert_manifest.csv', PRE / 'real_train_7c_expert_manifest.csv')
    if PRIOR == 'none':
        pt = pr = np.ones(7)
    cums = {'mri': np.zeros((len(comps), len(lab), 6)), 'mrifree': np.zeros((len(comps), len(lab), 6))}
    for ci, (run, ep) in enumerate(comps):
        cnn = load_cnn(run, ep)
        for i, r in lab.iterrows():
            raw = torch.from_numpy(np.asarray(nib.load(r.suvr_pet_file).dataobj, dtype=np.float32)).to(DEV)
            mpath = r.roi_braak1.replace('braak1.nii.gz', 'braak_stage_map.nii.gz')
            if MASKS == 'unified':
                mpath = mpath.replace('roi_masks_expert_2mm_tissue', 'roi_masks_unified_2mm_tissue')
            smap = torch.from_numpy(np.asarray(nib.load(mpath).dataobj).astype(np.uint8)).to(DEV)
            cums['mri'][ci, i] = cum_probs(cnn, raw, [smap], tta)
            z = np.load(MAPS / f'{r.key}.npz')['samples']
            maps = [braak_of(to_1mm(torch.from_numpy(s).to(DEV))) for s in z]
            cums['mrifree'][ci, i] = cum_probs(cnn, raw, maps, tta)
        print(f'component {run}:{ep} done', flush=True)
        del cnn
        torch.cuda.empty_cache()
    prob = {}
    for setting, c in cums.items():
        if PRIOR == 'none':
            st = (c.mean(0) > 0.5).sum(1)
            prob[setting] = np.eye(7)[st]
            continue
        cp = class_probs(pd.DataFrame(c.mean(0), columns=[f'p_gt{k}' for k in range(6)])) * (pr / pt)
        prob[setting] = cp / cp.sum(1, keepdims=True)
    np.savez(guarded(res / 'probs.npz'), **{f'cum_{k}': v for k, v in cums.items()}, keys=lab.key.values, comps=np.array([f'{r}:{e}' for r, e in comps]))
    df = pd.DataFrame(dict(key=lab.key, split=lab.split, site=site_of(lab.source), label=lab.key.map(eval_labels()).astype(int)))
    text = report(tag + (' + flip TTA' if tta else ''), df, [f'{r}:{e}' for r, e in comps], prob, guarded(res / 'report.md'))
    df.to_csv(res / 'per_scan.csv', index=False)
    print(text)
if __name__ == '__main__':
    main()
