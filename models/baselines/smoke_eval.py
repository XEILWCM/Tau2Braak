import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from models.baselines.common import BOUT, CLASSES, DATA, PRED, center_of, guarded, load_case, manifest, save_maps
from models.braak_mriless.common import BENCH_RUN, LABEL_TABLE, bench_cnn_epoch, eval_labels
from models.braak_mriless.eval_ensemble import cum_probs, load_cnn
from models.braak_mriless.eval_mriless_staging import braak_of, to_1mm
DEV = torch.device('cuda')
REPO = Path(__file__).resolve().parents[2]

def dice(a, b, k):
    x, y = (a == k, b == k)
    s = int(x.sum()) + int(y.sum())
    return float(2 * (x & y).sum() / s) if s else float('nan')

def main():
    man = manifest()
    real = man[man.kind == 'real'].set_index('key')
    if sys.argv[1] == '--oracle':
        for key in real.index[real.split == 'val'][:2]:
            r = real.loc[key]
            save_maps('oracle_crop', key, load_case(r.case)[1], center_of(r))
        method_dir, keys = (PRED / 'oracle_crop', list(real.index[real.split == 'val'][:2]))
    else:
        arg = Path(sys.argv[1])
        method_dir = arg if arg.is_absolute() else PRED / sys.argv[1]
        keys = sys.argv[2].split(',') if len(sys.argv) > 2 else list(real.index[real.split == 'val'][:2])
    real_lab = np.load(DATA / 'real_lab.npy', mmap_mode='r')
    tab = pd.read_csv(LABEL_TABLE, dtype={'subject_id': str, 'scan_identifier': str})
    tab['key'] = tab.subject_id + '_' + tab.scan_identifier
    tab = tab.set_index('key')
    cnn = load_cnn(BENCH_RUN.name, bench_cnn_epoch())
    rows = []
    for key in keys:
        z = np.load(method_dir / f'{key}.npz')
        samples, cons = (z['samples'], z['consensus'])
        assert samples.ndim == 4 and samples.shape[1:] == (128, 128, 128) and (samples.dtype == np.uint8), samples.shape
        truth = np.asarray(real_lab[int(real.loc[key, 'real_index'])])
        row = dict(key=key, K=len(samples), label=int(eval_labels()[key]))
        for k in list(range(2, 8)) + [8]:
            row[f'dice_{CLASSES[k]}'] = round(dice(cons, truth, k), 3)
        raw = torch.from_numpy(np.asarray(nib.load(tab.loc[key, 'suvr_pet_file']).dataobj, dtype=np.float32)).to(DEV)
        maps = [braak_of(to_1mm(torch.from_numpy(s).to(DEV))) for s in samples]
        cum = cum_probs(cnn, raw, maps, tta=False)
        row['cnn_stage'] = int((cum > 0.5).sum())
        row['cnn_p_gt'] = ' '.join((f'{v:.2f}' for v in cum))
        rows.append(row)
    df = pd.DataFrame(rows)
    out = guarded(BOUT / 'smoke' / f'{method_dir.name}.csv')
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print('written', out)
if __name__ == '__main__':
    main()
