import warnings
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from models.synthetic_data_generator.final_cv import common as C
from models.synthetic_data_generator.final_cv import rule as R
OUT = C.OUT_ROOT / 'priors'
N_WORKERS = 32

def measure_scan(job):
    warnings.filterwarnings('ignore')
    img = nib.load(job['pet'])
    vox = np.asarray(img.header.get_zooms()[:3], float)
    vml = float(np.prod(vox)) / 1000.0
    pet = np.asarray(img.dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(job['seg']).dataobj).astype(np.int32)
    M = R.measure(pet, seg, vox)
    region, ps, left, nearest = (M['region'], M['ps'], M['left'], M['nearest'])
    counted = region > 0
    lab, n = ndi.label(counted, structure=np.ones((3, 3, 3)))
    clusters = []
    for c in range(1, n + 1):
        m = lab == c
        roi = int(np.bincount(region[m], minlength=7)[1:].argmax() + 1)
        idx = np.argwhere(m) * vox
        rg = float(np.sqrt(((idx - idx.mean(0)) ** 2).sum(1).mean()))
        core_ml = float((ps[m] >= M['core']).sum() * vml)
        nl, nr = (int((m & left).sum()), int((m & ~left).sum()))
        clusters.append(dict(key=job['key'], site=job['site'], stage=M['stage'], roi=roi, hemi='L' if nl > 3 * nr else 'R' if nr > 3 * nl else 'both', vol_ml=float(m.sum() * vml), core_ml=core_ml, peak=float(ps[m].max()), mean=float(ps[m].mean()), core_threshold=M['core'], background=M['background'], spread=float(m.sum() * vml / max(core_ml, vml)), rgyr_mm=rg))
    parcels = []
    for p, k in R.SMAP.items():
        v = float((counted & (nearest == p)).sum() * vml)
        if v > 0:
            parcels.append(dict(key=job['key'], parcel=p, braak=k, ml=v))
    labels = [int(x) for x in np.unique(seg) if x > 0]
    means = ndi.mean(pet, seg, labels)
    ratios = [dict(key=job['key'], site=job['site'], label=lab, ratio=float(m) / M['background']) for lab, m in zip(labels, means)]
    scan = dict(key=job['key'], site=job['site'], stage=M['stage'], label=job['label'], n_clusters=n, background=M['background'], core_threshold=M['core'], sigma=M['sigma'])
    for k in range(1, 7):
        m = region == k
        L, Rr = (float((m & left).sum() * vml), float((m & ~left).sum() * vml))
        scan[f'B{k}_ml'], scan[f'B{k}_L_ml'], scan[f'B{k}_R_ml'] = (L + Rr, L, Rr)
        scan[f'rho{k}'] = min(L, Rr) / max(L, Rr) if L + Rr >= R.LIMITS[k - 1] else np.nan
    return (clusters, parcels, scan, ratios)

def typical(row):
    k = row['stage']
    if k <= 1:
        return np.nan
    return all((row[f'B{j}_ml'] >= 0.1 for j in range(1, k) if j != 2))

def graph_distance(rat, scans):
    import networkx as nx
    bg = scans.set_index('key').background
    m = rat[rat.label.isin(list(R.SMAP))].copy()
    m['suvr'] = m.ratio * bg.loc[m.key].values
    W = m.pivot_table(index='key', columns='label', values='suvr').corr(method='pearson')
    G = nx.Graph()
    labs = list(W.index)
    for a in range(len(labs)):
        for b in range(a + 1, len(labs)):
            w = W.iat[a, b]
            if np.isfinite(w) and w > 0:
                G.add_edge(int(labs[a]), int(labs[b]), weight=1.0 - float(w))
    d = nx.multi_source_dijkstra_path_length(G, sources=[1006, 2006], weight='weight')
    return pd.DataFrame([dict(parcel=p, braak=k, distance=d.get(p, np.nan)) for p, k in R.SMAP.items()])

def fold_priors(fold, df, lib, par, scans, rat):
    keys = set(C.train_scans(df, fold).key)
    lib, par, scans = (lib[lib.key.isin(keys)], par[par.key.isin(keys)], scans[scans.key.isin(keys)])
    healthy = set(scans.key[(scans.stage == 0) & (scans.label == 0)])
    hr = rat[rat.key.isin(healthy)]
    href = pd.concat([hr.groupby('label').ratio.agg(['median', 'size']).reset_index().assign(site='all'), hr.groupby(['site', 'label']).ratio.agg(['median', 'size']).reset_index()], ignore_index=True)
    gd = graph_distance(rat[rat.key.isin(keys)], scans)
    inv = []
    for (site, stage), g in scans.groupby(['site', 'stage']):
        per = par[par.key.isin(set(g.key))].pivot_table(index='key', columns='parcel', values='ml', aggfunc='sum')
        per = per.reindex(index=list(g.key), columns=list(R.SMAP)).fillna(0.0)
        for p, k in R.SMAP.items():
            v = per[p].values
            inv.append(dict(site=site, stage=stage, parcel=p, braak=k, n_scans=len(v), p_involved=float(np.mean(v >= 0.05)), mean_ml=float(np.mean(v))))
    out = OUT / f'fold{fold}'
    lib.to_csv(C.guarded(out / 'hotspot_library.csv'), index=False)
    pd.DataFrame(inv).to_csv(C.guarded(out / 'parcel_involvement.csv'), index=False)
    scans.to_csv(C.guarded(out / 'scan_rois.csv'), index=False)
    href.rename(columns={'median': 'ratio', 'size': 'n_scans'}).to_csv(C.guarded(out / 'healthy_label_ratio.csv'), index=False)
    gd.to_csv(C.guarded(out / 'graph_distance.csv'), index=False)
    return (lib, scans)

def main():
    df = C.load_scans()
    jobs = [dict(key=r.key, site=r.site, label=int(r.label), pet=r.pet, seg=r.seg) for r in df.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = list(ex.map(measure_scan, jobs, chunksize=1))
    lib = pd.DataFrame([c for cl, _, _, _ in res for c in cl])
    par = pd.DataFrame([p for _, pl, _, _ in res for p in pl])
    scans = pd.DataFrame([s for _, _, s, _ in res])
    rat = pd.DataFrame([x for _, _, _, rl in res for x in rl])
    scans['typical'] = scans.apply(typical, axis=1)
    lib.to_csv(C.guarded(OUT / 'real_clusters.csv'), index=False)
    par.to_csv(C.guarded(OUT / 'real_parcels.csv'), index=False)
    rat.to_csv(C.guarded(OUT / 'real_label_ratios.csv'), index=False)
    scans.to_csv(C.guarded(OUT / 'real_scans.csv'), index=False)
    for k in range(C.N_FOLDS):
        flib, fsc = fold_priors(k, df, lib, par, scans, rat)
        print(f'fold {k}: {len(fsc)} train scans, {len(flib)} counted clusters; stages {fsc.stage.value_counts().sort_index().to_dict()}')
        gd = pd.read_csv(OUT / f'fold{k}' / 'graph_distance.csv')
        print('   graph distance from the entorhinal cortex, median per Braak region:', gd.groupby('braak').distance.median().round(3).to_dict())
    print(lib.groupby(['site', 'roi']).agg(n=('vol_ml', 'size'), vol=('vol_ml', 'median'), peak=('peak', 'median'), spread=('spread', 'median')).round(2).to_string())
    rho = scans[[f'rho{k}' for k in range(1, 7)]]
    print('symmetry rho (median, share one-sided) per region:', {k: (round(float(rho[f'rho{k}'].median()), 2), round(float((rho[f'rho{k}'].dropna() == 0).mean()), 2)) for k in range(1, 7)})
if __name__ == '__main__':
    main()
