import os
import warnings
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from models.synthetic_data_generator.final_cv import common as C
from models.synthetic_data_generator.topology_rule import report as TR
RUN = os.environ.get('FC_RUN', 'pilot')
FOLDS = [int(x) for x in os.environ.get('FC_FOLDS', '0').split(',')]
RUN_DIR = C.OUT_ROOT / RUN
N_WORKERS = int(os.environ.get('FC_QC_WORKERS', '48'))
FEAT_N = int(os.environ.get('FC_QC_FEAT_N', '0'))

def relabel(job):
    warnings.filterwarnings('ignore')
    from models.braak_seg3d.expert_rule import stage_files
    r = stage_files(job['pet'], job['seg'])
    return dict(sample_id=job['key'], stage_from_disk=r['stage'], **{f'disk_B{k}_ml': round(float(r['V'][k - 1]), 3) for k in range(1, 7)})

def feat(job):
    warnings.filterwarnings('ignore')
    return TR.features(job)

def kind(r):
    return 'G1' if r.method == 'G1' else f"topology_{r['mode']}"

def figure(idx, df, path):
    rows = []
    for (st, k), g in idx.groupby(['new_label', 'kind']):
        rows.append(g.iloc[0])
    rows = rows[:24]
    fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3 * len(rows)))
    seg_of = df.set_index('key')
    for i, r in enumerate(rows):
        src = np.asarray(nib.load(seg_of.at[r.source_key, 'pet']).dataobj, dtype=np.float32)
        syn = np.asarray(nib.load(r.synth_pet_path).dataobj, dtype=np.float32)
        seg = np.asarray(nib.load(r.seg_file).dataobj)
        zc = int(np.argwhere(np.isin(seg, [17, 53]))[:, 2].mean())
        for j, (v, z, name) in enumerate(((src, zc, 'source'), (syn, zc, 'synthetic'), (src, zc + 30, 'source +30'), (syn, zc + 30, 'synthetic +30'))):
            axes[i, j].imshow(np.rot90(v[:, :, z]), cmap='jet', vmin=0.0, vmax=4.5)
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_title(f'stage {r.new_label} {r.kind} ({r.source})', fontsize=7, loc='left')
    fig.tight_layout()
    fig.savefig(C.guarded(path), dpi=80)
    plt.close(fig)

def qc_fold(fold, df, real_feats):
    fdir = RUN_DIR / f'fold{fold}'
    out = fdir / 'qc'
    idx = pd.read_csv(fdir / 'synthetic_master_index.csv')
    att = pd.read_csv(fdir / 'all_attempts.csv')
    idx['kind'] = [kind(r) for _, r in idx.iterrows()]
    jobs = [dict(key=r.sample_id, pet=r.synth_pet_path, seg=r.seg_file, stage_map=r.qc_stage_map) for r in idx.itertuples()]
    fidx = idx
    if FEAT_N:
        fidx = pd.concat([g.sample(min(len(g), FEAT_N), random_state=fold) for _, g in idx.groupby(['new_label', 'kind'])])
    fjobs = [j for j in jobs if j['key'] in set(fidx.sample_id)]
    lab_csv, feat_csv = (out / 'labels.csv', out / 'features.csv')
    with ProcessPoolExecutor(N_WORKERS) as ex:
        if not lab_csv.exists():
            pd.DataFrame(list(ex.map(relabel, jobs, chunksize=1))).to_csv(C.guarded(lab_csv), index=False)
        if not feat_csv.exists():
            pd.DataFrame(list(ex.map(feat, fjobs, chunksize=1))).to_csv(C.guarded(feat_csv), index=False)
    lab = pd.read_csv(lab_csv)
    f = pd.read_csv(feat_csv).rename(columns={'key': 'sample_id'})
    idx = idx.merge(lab, on='sample_id')
    rej = att['reject'] if 'reject' in att else pd.Series('', index=att.index)
    md = [f'# QC of the final synthetic set, run `{RUN}`, fold {fold}', '', f'{len(idx)} samples accepted of {len(att)} attempts ({(~att.ok).sum()} rejected: ' + '; '.join((f'{k} {v}' for k, v in rej[~att.ok].fillna('').astype(str).str.split(':').str[0].value_counts().items())) + ').', '', f'**Labels:** the final rule re-run on the saved files gives the label for {int((idx.stage_from_disk == idx.new_label).sum())}/{len(idx)} samples.', '', '## Composition per stage', '', '| stage | n | G1 | insert | remove | site 1 / 2 | typical / atypical | regions bilateral / one-sided | hotspots focal / diffuse | attempts (mean) |', '|---|---|---|---|---|---|---|---|---|---|']
    for st, g in idx.groupby('new_label'):
        t = g[g.method == 'topology']
        md.append(f"| {st} | {len(g)} | {(g.kind == 'G1').sum()} | {(g.kind == 'topology_insert').sum()} | {(g.kind == 'topology_remove').sum()} | {(g.source == 'site1').sum()} / {(g.source == 'site2').sum()} | {(t.pattern == 'typical').sum()} / {(t.pattern == 'atypical').sum()} | {int(t.n_regions_bilateral.sum())} / {int(t.n_regions_onesided.sum())} | {int(t.n_focal.sum())} / {int(t.n_diffuse.sum())} | {t.attempts.mean():.1f} |")
    tr = C.train_scans(df, fold)
    real = real_feats.merge(tr[['key', 'label']], on='key')
    syn = idx[['sample_id', 'original_subject_id', 'source', 'new_label', 'kind']].merge(f, on='sample_id')
    rng = np.random.default_rng(fold)
    md += ['', '## Realism (stage-matched real vs synthetic, 0.5 = indistinguishable)', '', f'Features of {len(f)} samples' + (f' (stratified: up to {FEAT_N} per stage and method).' if FEAT_N else '.'), '', '| set | n | AUC |', '|---|---|---|']
    for name, s in (('all', syn), ('G1', syn[syn.kind == 'G1']), ('topology insert', syn[syn.kind == 'topology_insert']), ('topology remove', syn[syn.kind == 'topology_remove'])):
        if len(s[s.new_label != 2]) < 20:
            md.append(f'| {name} | {len(s)} | (too few) |')
            continue
        auc, sd = TR.c2st(real, s, rng, real_label='label')
        md.append(f'| {name} | {len(s)} | {auc:.3f} +/- {sd:.3f} |')
    figure(idx, df, out / 'examples.png')
    (out / 'qc.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)

def main():
    df = C.load_scans()
    real_feats = pd.read_csv(TR.REF)
    for fold in FOLDS:
        qc_fold(fold, df, real_feats)
if __name__ == '__main__':
    main()
