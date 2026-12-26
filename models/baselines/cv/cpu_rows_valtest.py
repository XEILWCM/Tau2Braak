import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from models.baselines.common import BOUT, PRED, guarded
from models.baselines.cv.tree_regional_cv import features as forest_features
from models.baselines.staging_rule import published_cutoffs as PC
from models.braak_mriless.anatomy_data import class_map, pool_labels, pool_pet
from models.braak_mriless.common import LABEL_TABLE, OUT, REPO, load_folds
DST = BOUT / 'cv_results' / 'staging'
REF = BOUT / 'cv_results' / 'reference'
SYN = REPO / 'data/synthetic_final_cv/final'

def _syn_job(r):
    pet = np.asarray(nib.load(r['pet']).dataobj, np.float32)
    seg = np.asarray(nib.load(r['seg']).dataobj).astype(np.int32)
    braak = np.asarray(nib.load(r['braak']).dataobj).astype(np.uint8)
    assert pet.shape == seg.shape == braak.shape == (256, 256, 256), r['sample_id']
    return forest_features(np.asarray(pool_pet(pet), np.float32), pool_labels(class_map(seg, braak)))

def forest(X, y):
    return RandomForestClassifier(500, min_samples_leaf=2, class_weight='balanced', random_state=0, n_jobs=16).fit(np.asarray(X), np.asarray(y, int))

def proba(clf, X):
    P = np.zeros((len(X), 7))
    P[:, clf.classes_] = clf.predict_proba(np.asarray(X))
    return P

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    k = a.fold
    folds = load_folds()
    role = folds[f'role_f{k}']
    tr = folds[role == 'train'].reset_index(drop=True)
    ev = folds[role.isin(['val', 'test'])].assign(role=role[role.isin(['val', 'test'])]).reset_index(drop=True)
    out = DST / f'cpu_f{k}'

    def save(name, pred, P=None):
        df = ev[['key', 'site', 'role']].assign(fold=k, pred=np.asarray(pred, int))
        if P is not None:
            for j in range(7):
                df[f'p{j}'] = P[:, j]
        df.to_csv(guarded(out / f'{name}_per_scan.csv'), index=False)
        acc = np.mean(df.pred.values == ev.label.values) * 100
        print(f"{name}: {len(df)} scans ({(ev.role == 'val').sum()} val + {(ev.role == 'test').sum()} test), 7-stage {acc:.1f}% against the corrected labels", flush=True)
    tab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    tab = tab.assign(key=tab.subject_id + '_' + tab.scan_identifier).set_index('key')
    rows = tab.loc[pd.concat([tr.key, ev.key])].reset_index()
    F = dict(zip(rows.key, PC.features(rows, 'mri')))
    save('mri__cutoffs', [PC.stage(F[x], PC.PUBLISHED)[0] for x in ev.key])
    Ftr = [F[x] for x in tr.key]
    ok = [i for i, f in enumerate(Ftr) if not np.isnan(f).any()]
    cal = PC.calibrate([Ftr[i] for i in ok], tr.label.values[ok], PC.PUBLISHED)
    json.dump(dict(published=PC.PUBLISHED, refit=cal, refit_on=f'fold {k} train, corrected labels', n_train=len(ok)), open(guarded(out / 'cutoffs_refit.json'), 'w'), indent=1)
    save('mri__cutoffs_refit', [PC.stage(F[x], cal)[0] for x in ev.key])
    pet2 = np.load(OUT / 'anatomy_2mm_expert' / 'real_pet.npy', mmap_mode='r')
    lab2 = np.load(OUT / 'anatomy_2mm_expert' / 'real_lab.npy', mmap_mode='r')
    mri = {r.key: forest_features(np.asarray(pet2[r.real_index], np.float32), np.asarray(lab2[r.real_index])) for r in pd.concat([tr, ev]).itertuples()}
    cache = out / 'syn_features.csv'
    idx = pd.read_csv(SYN / f'fold{k}' / 'synthetic_master_index.csv')
    idx = idx[idx.ok.astype(bool)].reset_index(drop=True)
    if cache.exists():
        syn = pd.read_csv(cache)
        assert list(syn.sample_id) == list(idx.sample_id), 'stale synthetic feature cache'
    else:
        jobs = [dict(sample_id=r.sample_id, pet=r.synth_pet_path, seg=r.seg_file, braak=r.expert_stage_map) for r in idx.itertuples()]
        with ProcessPoolExecutor(a.workers) as ex:
            X = list(ex.map(_syn_job, jobs, chunksize=4))
        syn = pd.DataFrame(X, columns=[f'f{j}' for j in range(18)]).assign(sample_id=idx.sample_id, label=idx.new_label.astype(int))
        syn.to_csv(guarded(cache), index=False)
    print(f'fold {k}: {len(tr)} real train scans + {len(syn)} synthetic scans; {len(ev)} val + test scans', flush=True)
    Xtr, ytr = ([mri[x] for x in tr.key], tr.label.astype(int).values)
    Xev = [mri[x] for x in ev.key]
    both = forest(np.vstack([Xtr, syn[[f'f{j}' for j in range(18)]].values]), np.concatenate([ytr, syn.label.values]))
    P = proba(both, Xev)
    save('mri__forest', P.argmax(1), P)
    real = forest(Xtr, ytr)
    P = proba(real, Xev)
    save('mri__forest_realonly', P.argmax(1), P)
    fac = pd.read_csv(REF / f'dfm_cv__valcal_f{k}.csv').set_index('key').factor
    Xd = []
    for r in ev.itertuples():
        m = np.load(PRED / (f'dfm_cv_f{k}' + ('_val' if r.role == 'val' else '')) / f'{r.key}.npz')['consensus']
        Xd.append(forest_features(np.asarray(pet2[r.real_index], np.float32) * np.float32(fac[r.key]), m))
    P = proba(both, Xd)
    save('dfm_cv__forest', P.argmax(1), P)
    P = proba(real, Xd)
    save('dfm_cv__forest_realonly', P.argmax(1), P)
if __name__ == '__main__':
    main()
