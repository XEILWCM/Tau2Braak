import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from models.baselines.common import BOUT, guarded
from models.baselines.cv.mrifree_reference import factors, pred_dir
from models.braak_mriless.common import OUT, REPO, load_folds
DST = BOUT / 'cv_results' / 'staging'
ML = 0.008

def features(pet, lab):
    f = []
    for c in range(2, 8):
        v = pet[lab == c]
        f += [float(v.mean()), float(np.percentile(v, 95)), float((v >= 1.3).sum() * ML)] if v.size else [0.0] * 3
    return f

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', action='append', required=True)
    a = ap.parse_args()
    folds = load_folds()
    pet2 = np.load(OUT / 'anatomy_2mm_expert' / 'real_pet.npy', mmap_mode='r')
    lab2 = np.load(OUT / 'anatomy_2mm_expert' / 'real_lab.npy', mmap_mode='r')
    mri_feat = {r.key: features(np.asarray(pet2[r.real_index], np.float32), np.asarray(lab2[r.real_index])) for r in folds.itertuples()}
    for src in a.source:
        fac = None if src == 'mri' else factors(src)
        rows = []
        for k in range(5):
            tr = folds[folds[f'role_f{k}'] == 'train']
            clf = RandomForestClassifier(500, min_samples_leaf=2, class_weight='balanced', random_state=0, n_jobs=8)
            clf.fit(np.array([mri_feat[x] for x in tr.key]), tr.label.astype(int).values)
            for r in folds[folds.test_fold == k].itertuples():
                if src == 'mri':
                    x = mri_feat[r.key]
                else:
                    m = np.load(pred_dir(src, k) / f'{r.key}.npz')['consensus']
                    x = features(np.asarray(pet2[r.real_index], np.float32) * np.float32(fac[r.key]), m)
                p = np.zeros(7)
                p[clf.classes_] = clf.predict_proba(np.array([x]))[0]
                rows.append(dict(key=r.key, fold=k, site=r.site, label=int(r.label), pred=int(p.argmax()), **{f'p{j}': float(p[j]) for j in range(7)}))
        out = pd.DataFrame(rows)
        out.to_csv(guarded(DST / f'{src}__tree_per_scan.csv'), index=False)
        print(f'{src}: {len(out)} scans, 7-stage {np.mean(out.pred == out.label) * 100:.1f}%', flush=True)
if __name__ == '__main__':
    main()
