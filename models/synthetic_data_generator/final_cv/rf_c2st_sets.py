import numpy as np
import pandas as pd
from models.synthetic_data_generator.final_cv import common as C
from models.synthetic_data_generator.topology_rule import report as TR
FOLDS = range(5)
SUBSETS = {'ins': {'G1', 'topology_insert'}, 'rem': {'G1', 'topology_remove'}}

def qc_all(run, k):
    q = C.OUT_ROOT / run / f'fold{k}' / 'qc' / 'qc.md'
    if not q.exists():
        return None
    for line in q.read_text().splitlines():
        if line.startswith('| all |'):
            n, val = (line.split('|')[2], line.split('|')[3].split())
            return (float(val[0]), float(val[2]), int(n))
    return None

def main():
    df = C.load_scans()
    real_feats = pd.read_csv(TR.REF)
    rows = []
    for k in FOLDS:
        for run in ('final', 'nograph'):
            r = qc_all(run, k)
            if r is None:
                print(f'{run} fold {k}: no QC report yet', flush=True)
                continue
            rows.append(dict(set=run, fold=k, metric='c2st_rf_auc', mean=r[0], sd=r[1], n=r[2]))
        fdir = C.OUT_ROOT / 'final' / f'fold{k}'
        idx = pd.read_csv(fdir / 'synthetic_master_index.csv')
        idx['kind'] = np.where(idx.method == 'G1', 'G1', 'topology_' + idx['mode'].astype(str))
        f = pd.read_csv(fdir / 'qc' / 'features.csv').rename(columns={'key': 'sample_id'})
        syn = idx[['sample_id', 'original_subject_id', 'source', 'new_label', 'kind']].merge(f, on='sample_id')
        real = real_feats.merge(C.train_scans(df, k)[['key', 'label']], on='key')
        for name, keep in SUBSETS.items():
            s = syn[syn.kind.isin(keep)]
            auc, sd = TR.c2st(real, s, np.random.default_rng(k), real_label='label')
            rows.append(dict(set=name, fold=k, metric='c2st_rf_auc', mean=auc, sd=sd, n=len(s)))
    out = pd.DataFrame(rows)
    out.to_csv(C.guarded(C.OUT_ROOT / 'metrics_rf' / 'c2st_rf.csv'), index=False)
    print(out.pivot(index='set', columns='fold', values='mean').round(3).to_string(), flush=True)
if __name__ == '__main__':
    main()
