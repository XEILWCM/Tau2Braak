import os
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from models.braak_seg3d import hotspot_rule as H
from models.braak_seg3d.synth_vs_real_features import find_seg
from models.synthetic_data_generator.topology_rule import common as C
RUN = os.environ.get('TR_RUN', 'pilot')
RUN_DIR = C.DATA_DIR / RUN
REF = C.DATA_DIR / 'reference' / f'real_features_{C.MASK_DIR.name}.csv'
N_WORKERS = int(os.environ.get('TR_WORKERS', '16'))
STAGE_COLORS = ['#2a78d6', '#1baf7a', '#8fc31f', '#eda100', '#eb6834', '#d62f5a']
REAL_COLOR, SYN_COLOR = ('#2a78d6', '#eb6834')

def features(job):
    img = nib.load(job['pet'])
    vox = np.asarray(img.header.get_zooms()[:3], float)
    vox_ml = float(np.prod(vox)) / 1000.0
    pet = np.asarray(img.dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(job['seg']).dataobj).astype(np.int32)
    L = H.label_scan(pet, seg, vox, H.stage_map(), return_maps=True)
    counted = np.zeros(pet.shape, bool)
    counted[L['crop']] = L['counted']
    S = np.asarray(nib.load(job['stage_map']).dataobj)
    ps = ndi.gaussian_filter(pet, L['sigma'])
    tissue = (seg > 0) & ~np.isin(seg, H.OFF_TARGET)
    brain = seg > 0
    rim = (ndi.distance_transform_edt(~brain, sampling=vox) <= 8) & ~brain
    hot = (ps >= H.SUVR_T) & tissue
    lab, n = ndi.label(hot)
    sizes = np.bincount(lab.ravel())[1:] * vox_ml if n else np.zeros(1)
    wm = ndi.binary_erosion(np.isin(seg, [2, 41]), iterations=3)
    out = dict(key=job['key'], rule_stage=L['stage'], diffuse_ml=float((hot & ~counted).sum() * vox_ml), rim_ml=float(((ps >= H.SUVR_T) & rim).sum() * vox_ml), n_hot=int((sizes >= 0.05).sum()), largest_hot_ml=float(sizes.max()), noise_wm=float((pet - ndi.gaussian_filter(pet, 4.0))[wm].std()), cereb=float(pet[np.isin(seg, [8, 47])].mean()), background=L['background'])
    for k in range(1, 7):
        v = pet[S == k]
        out[f'B{k}_counted_ml'] = float(L['H'][k - 1])
        out[f'B{k}_mean'] = float(v.mean())
        out[f'B{k}_p95'] = float(np.percentile(v, 95))
        out[f'B{k}_share13'] = float((v >= H.SUVR_T).mean())
    return out

def real_features():
    if REF.exists():
        return pd.read_csv(REF)
    real = C.load_real()
    masks = pd.read_csv(C.MASK_DIR / 'masks.csv').set_index('key')
    jobs = [dict(key=r.key, pet=r.suvr_pet_file, seg=find_seg(r.mri_file), stage_map=masks.at[r.key, 'stage_map']) for r in real.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        f = pd.DataFrame(list(ex.map(features, jobs, chunksize=2)))
    f = real[['key', 'subject_id', 'source', 'split', 'corrected_label']].merge(f, on='key')
    f.to_csv(C.guarded(REF), index=False)
    return f

def synth_features(idx):
    masks = pd.read_csv(C.MASK_DIR / 'masks.csv').set_index('key')
    base = lambda k: k.replace('_stage0', '')
    jobs = [dict(key=r.sample_id, pet=r.synth_pet_path, seg=r.seg_file, stage_map=masks.at[base(r.canvas_key), 'stage_map']) for r in idx.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        f = pd.DataFrame(list(ex.map(features, jobs, chunksize=2)))
    return idx[['sample_id', 'original_subject_id', 'source', 'new_label', 'pattern', 'canvas_key', 'cereb_spill']].rename(columns={'sample_id': 'key'}).merge(f, on='key')
FEATS = [f'B{k}_{s}' for k in range(1, 7) for s in ('mean', 'p95', 'share13')] + ['diffuse_ml', 'rim_ml', 'n_hot', 'largest_hot_ml', 'noise_wm', 'cereb']

def c2st(real, syn, rng, reps=5, real_label='corrected_label'):
    aucs = []
    for rep in range(reps):
        rows = []
        for (site, stage), g in syn[syn.new_label != 2].groupby(['source', 'new_label']):
            pool = real[(real.source == site) & (real[real_label] == stage)]
            if len(pool) == 0:
                pool = real[real[real_label] == stage]
            if len(pool) == 0:
                continue
            pick = pool.sample(len(g), replace=len(pool) < len(g), random_state=int(rng.integers(1000000000.0)))
            rows.append(pick.assign(y=0, grp=pick.subject_id.astype(str)))
            rows.append(g.assign(y=1, grp=g.original_subject_id.astype(str)))
        d = pd.concat(rows, ignore_index=True)
        X, y, grp = (d[FEATS].values, d.y.values, d.grp.values)
        p = np.zeros(len(d))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, grp):
            m = RandomForestClassifier(300, min_samples_leaf=3, random_state=rep, n_jobs=8)
            p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, p))
    return (float(np.mean(aucs)), float(np.std(aucs)))

def near_limit(real, syn, idx):
    r1, s1 = (real[real.corrected_label == 1], syn[syn.new_label == 1])
    r0, s0 = (real[real.corrected_label == 0], syn[syn.new_label == 0])
    q = lambda v: ' / '.join((f'{x:.2f}' for x in np.quantile(v, [0.05, 0.25, 0.5]))) if len(v) else '-'
    rows = [('stage 1: Braak I counted mL, q5 / q25 / median', q(r1.B1_counted_ml), q(s1.B1_counted_ml)), ('stage 1: share with Braak I < 0.55 mL', f'{(r1.B1_counted_ml < 0.55).mean():.2f}', f'{(s1.B1_counted_ml < 0.55).mean():.2f}'), ('stage 1: share with hippocampal spill (Braak II counted > 0.05 mL)', f'{(r1.B2_counted_ml > 0.05).mean():.2f}', f'{(s1.B2_counted_ml > 0.05).mean():.2f}'), ('stage 0: share with a counted (sub-limit) entorhinal cluster', f'{(r0.B1_counted_ml > 0).mean():.2f}', f'{(s0.B1_counted_ml > 0).mean():.2f}')]
    for site in ('site1', 'site2'):
        r6 = real[(real.corrected_label == 6) & (real.source == site)].B5_counted_ml
        s6 = syn[(syn.new_label == 6) & (syn.source == site)].B5_counted_ml
        rows.append((f'stage 6 {site}: Braak V counted mL, median (n)', f'{r6.median():.1f} ({len(r6)})' if len(r6) else '-', f'{s6.median():.1f} ({len(s6)})'))
    L = ["## Near the rule's size limits (real, all splits | synthetic)\n", '| measure | real | synthetic |', '|---|---|---|']
    L += [f'| {a} | {b} | {c} |' for a, b, c in rows]
    if 'n_specks' in idx:
        L.append(f"\nsamples with near-limit specks: {float((idx.n_specks > 0).mean()):.2f} (by stage: {idx.groupby('new_label').n_specks.apply(lambda v: round(float((v > 0).mean()), 2)).to_dict()})\n")
    return L

def fig_counted(real, syn, path):
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.4), sharey=False)
    for k, ax in zip(range(1, 7), axes):
        col = f'B{k}_counted_ml'
        for off, d, c, lab in ((-0.17, real, REAL_COLOR, 'real'), (0.17, syn, SYN_COLOR, 'synthetic')):
            st = d['corrected_label'] if 'corrected_label' in d else d['new_label']
            x = st + off + np.random.default_rng(0).uniform(-0.08, 0.08, len(d))
            ax.scatter(x, d[col], s=9, color=c, alpha=0.65, label=lab, linewidths=0)
        ax.set_yscale('symlog', linthresh=0.3)
        ax.set_title(f'Braak {k}: counted focal hotspot (mL)', fontsize=9)
        ax.set_xticks(range(7))
        ax.set_xlabel('stage', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e8e8e8', lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.guarded(path), dpi=130)
    plt.close(fig)

def strip(job):
    pet = np.asarray(nib.load(job['pet']).dataobj, dtype=np.float32)
    hot = np.asarray(nib.load(job['hot']).dataobj)
    seg = np.asarray(nib.load(job['seg']).dataobj)
    t1 = np.asarray(nib.load(job['mri']).dataobj, dtype=np.float32)
    ornt = nib.orientations.io_orientation(nib.load(job['pet']).affine)
    ras = lambda v: np.ascontiguousarray(nib.orientations.apply_orientation(v, ornt))
    pet, hot, seg, t1 = map(ras, (pet, hot, seg, t1))
    brain = seg > 0
    cmap = ListedColormap(STAGE_COLORS)
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.6), facecolor='black')
    for ax, a, name in zip(axes[:3], (2, 1, 0), ('MIP axial', 'MIP coronal', 'MIP sagittal')):
        ax.imshow(brain.max(axis=a).T, cmap='gray', vmin=0, vmax=6, origin='lower')
        m = hot.max(axis=a).T.astype(float)
        m[m == 0] = np.nan
        ax.imshow(m, cmap=cmap, vmin=0.5, vmax=6.5, origin='lower', interpolation='nearest')
        ax.set_title(name, color='white', fontsize=7, pad=2)
        ax.axis('off')
    k = int(hot.max())
    zs = np.argwhere(hot == k)[:, 2] if k else np.argwhere(brain)[:, 2]
    lo, hi = np.percentile(t1[brain], [1, 99.5])
    for ax, z in zip(axes[3:], (int(np.median(zs)), int(np.percentile(np.argwhere(brain)[:, 2], 30)))):
        ax.imshow(np.clip((t1[:, :, z].T - lo) / (hi - lo), 0, 1), cmap='gray', origin='lower')
        ax.imshow(np.where(pet[:, :, z].T >= 1.3, pet[:, :, z].T, np.nan), cmap='inferno', vmin=1.3, vmax=3.0, origin='lower', alpha=0.8)
        ax.set_title(f'axial z={z}', color='white', fontsize=7, pad=2)
        ax.axis('off')
    fig.suptitle(job['title'], color='white', fontsize=7.5, x=0.005, ha='left', y=0.99)
    fig.subplots_adjust(left=0.003, right=0.997, bottom=0.01, top=0.84, wspace=0.03)
    fig.savefig(C.guarded(job['out']), dpi=100, facecolor='black')
    plt.close(fig)
    return job['out']

def main():
    idx = pd.read_csv(RUN_DIR / 'synthetic_master_index.csv')
    allj = pd.read_csv(RUN_DIR / 'all_attempts.csv')
    real = real_features()
    syn = synth_features(idx)
    syn.to_csv(C.guarded(RUN_DIR / 'report' / 'synthetic_features.csv'), index=False)
    rng = np.random.default_rng(0)
    auc, sd = c2st(real, syn, rng)
    L = [f'# Rule-faithful topology set: {RUN} report\n']
    L.append(f'- samples accepted: {len(idx)}; jobs that failed all {6} plans (re-planned): {int((~allj.ok).sum())}; attempts per sample: {idx.attempts.value_counts().sort_index().to_dict()}')
    L.append(f'- expert rule (re-measured here) == label: {float((syn.rule_stage == syn.new_label).mean()):.3f}')
    canvas_cereb = syn.canvas_key.str.replace('_stage0', '').map(real.set_index('key').cereb)
    L.append(f'- cerebellar reference vs its background scan: max |change| {float((syn.cereb - canvas_cereb).abs().max()):.5f} SUVR (spill before renormalisation: median {syn.cereb_spill.median():.4f}, max {syn.cereb_spill.max():.4f})')
    L.append(f'- real vs synthetic C2ST AUC (stage-matched, grouped CV): **{auc:.3f}** +/- {sd:.3f} (0.5 = indistinguishable; plan gate <= 0.75)\n')
    L.append('## Median per stage (real, corrected labels | synthetic)\n')
    cols = ['B1_counted_ml', 'B2_counted_ml', 'B3_counted_ml', 'B4_counted_ml', 'B5_counted_ml', 'B6_counted_ml', 'diffuse_ml', 'rim_ml', 'n_hot', 'largest_hot_ml', 'noise_wm']
    for site in ('site1', 'site2'):
        r = real[real.source == site].groupby('corrected_label')[cols].median()
        s = syn[syn.source == site].groupby('new_label')[cols].median()
        t = pd.concat({'real': r, 'synthetic': s}, axis=1).swaplevel(axis=1).sort_index(axis=1)
        t = t[[(c, w) for c in cols for w in ('real', 'synthetic')]]
        t.columns = [f"{c.replace('_counted_ml', '').replace('_ml', '')} {w[:3]}" for c, w in t.columns]
        L.append(f'### {site}\n')
        L.append('| stage | ' + ' | '.join(t.columns) + ' |')
        L.append('|' + '---|' * (len(t.columns) + 1))
        for st, row in t.round(2).iterrows():
            L.append(f'| {st} | ' + ' | '.join(('' if pd.isna(v) else f'{v:g}' for v in row.values)) + ' |')
        L.append('')
    L += near_limit(real, syn, idx)
    (RUN_DIR / 'report').mkdir(parents=True, exist_ok=True)
    fig_counted(real, syn, RUN_DIR / 'report' / 'counted_ml_by_stage.png')
    picks = idx.groupby(['new_label', 'source']).head(1)
    jobs = [dict(pet=r.synth_pet_path, hot=r.hotspot_map_path, seg=r.seg_file, mri=r.mri_file, out=str(RUN_DIR / 'report' / 'strips' / f'{r.sample_id}.png'), title=f'{r.sample_id}  label {r.new_label} ({r.pattern})  rule mL ' + ' '.join((f"B{k}:{getattr(r, f'rule_B{k}_ml'):.1f}" for k in range(1, 7)))) for r in picks.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        paths = list(ex.map(strip, jobs))
    from PIL import Image
    ims = [Image.open(p) for p in paths]
    sheet = Image.new('RGB', (max((i.width for i in ims)), sum((i.height for i in ims))), 'black')
    y = 0
    for im in ims:
        sheet.paste(im, (0, y))
        y += im.height
    sheet.save(C.guarded(RUN_DIR / 'report' / 'review_sheet.png'))
    (RUN_DIR / 'report' / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
if __name__ == '__main__':
    main()
