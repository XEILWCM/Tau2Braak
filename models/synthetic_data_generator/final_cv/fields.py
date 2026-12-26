import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
import pandas as pd
from models.synthetic_data_generator.final_cv import common as C
N_GPU = int(os.environ.get('FC_FIELD_WORKERS', '3'))

def run(args):
    hub, hub_seg, items = args
    import torch
    from models.synthetic_data_generator.expert_transplant import register as R
    ref = np.asarray(nib.load(hub_seg).dataobj).astype(np.int32)
    rows = []
    for key, sp in items:
        t0 = time.time()
        s = np.asarray(nib.load(sp).dataobj).astype(np.int32)
        a, qa = R.register(s, ref)
        np.save(C.guarded(C.FIELDS / hub / f'a_{key}.npy'), a[0].half().cpu().numpy())
        del a
        b, qb = R.register(ref, s)
        np.save(C.guarded(C.FIELDS / hub / f'b_{key}.npy'), b[0].half().cpu().numpy())
        del b
        torch.cuda.empty_cache()
        rows.append(dict(hub=hub, key=key, a_dice_affine=qa['dice_affine'], a_dice=qa['dice_warp'], a_folded=qa['folded'], b_dice_affine=qb['dice_affine'], b_dice=qb['dice_warp'], b_folded=qb['folded'], secs=round(time.time() - t0, 1)))
        print(f"{hub[:6]} {key}: a {qa['dice_warp']:.3f} b {qb['dice_warp']:.3f} ({rows[-1]['secs']} s)", flush=True)
    return rows

def identity(hub):
    import torch
    from models.synthetic_data_generator.expert_transplant import register as R
    r1 = torch.arange(R.N1, dtype=torch.float32)
    P = torch.stack(torch.meshgrid(r1, r1, r1, indexing='ij'), -1)
    ident = R.to_grid(P, R.N1).half().numpy()
    for kind in 'ab':
        np.save(C.guarded(C.FIELDS / hub / f'{kind}_{hub}.npy'), ident)

def main():
    df = C.load_scans()
    if 'vol' not in df:
        C.write_geometry(df)
        df = C.load_scans()
    hubs = {k: C.hub_of(df, k) for k in range(C.N_FOLDS)}
    print('hubs per fold:', hubs, flush=True)
    todo = []
    for k, hub in hubs.items():
        for key in C.train_scans(df, k).key:
            if key == hub:
                continue
            try:
                (C.field_file(hub, key, 'a'), C.field_file(hub, key, 'b'))
            except FileNotFoundError:
                todo.append((hub, key))
    todo = sorted(set(todo))
    print(f'{len(todo)} scans to register ({pd.Series([h for h, _ in todo]).value_counts().to_dict()})', flush=True)
    before = C.snapshot(df, C.FIELDS / 'integrity_before.csv')
    seg_of = df.set_index('key').seg
    jobs = []
    for hub in sorted({h for h, _ in todo}):
        items = [(key, seg_of[key]) for h, key in todo if h == hub]
        jobs += [(hub, seg_of[hub], items[i::N_GPU]) for i in range(N_GPU) if items[i::N_GPU]]
    rows = []
    if jobs:
        with ProcessPoolExecutor(N_GPU, mp_context=mp.get_context('spawn')) as ex:
            rows = [r for part in ex.map(run, jobs) for r in part]
    for hub in set(hubs.values()):
        if hub != C.HUB and (not (C.FIELDS / hub / f'a_{hub}.npy').exists()):
            identity(hub)
    out = C.FIELDS / 'fields.csv'
    new = pd.DataFrame(rows)
    if out.exists() and len(new):
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    elif out.exists():
        new = pd.read_csv(out)
    if len(new):
        new.to_csv(C.guarded(out), index=False)
        print(f"{len(new)} registered; Dice a median {new.a_dice.median():.3f} (min {new.a_dice.min():.3f}), b median {new.b_dice.median():.3f} (min {new.b_dice.min():.3f}); folded max {new[['a_folded', 'b_folded']].max().max():.5f}")
    changed = C.verify(df, C.FIELDS / 'integrity_before.csv', C.FIELDS / 'integrity_after.csv')
    print(f'input files changed: {len(changed)} (of {len(before)})')
if __name__ == '__main__':
    main()
