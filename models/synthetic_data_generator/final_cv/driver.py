import os
os.environ.setdefault('FC_RUN', 'final')
os.environ.setdefault('FC_FOLDS', '0,1,2,3,4')
import json
import multiprocessing as mp
import os
import time
import traceback
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import numpy as np
import pandas as pd
from models.synthetic_data_generator.final_cv import common as C
RUN = os.environ.get('FC_RUN', 'pilot')
FOLDS = [int(x) for x in os.environ.get('FC_FOLDS', '0').split(',')]
PER_STAGE = int(os.environ.get('FC_PER_STAGE', str(C.PER_STAGE)))
DRY = os.environ.get('FC_DRY', '0') == '1'
TOPUP = os.environ.get('FC_TOPUP', '0') == '1'
NO_REANAT = os.environ.get('FC_NO_REANAT', '0') == '1'
TOPUP_TRIES = 12
N_WORKERS = int(os.environ.get('FC_WORKERS', '40'))
GPU_SLOTS = int(os.environ.get('FC_GPU_SLOTS', '8'))
RUN_DIR = C.OUT_ROOT / RUN
SEED = 20261007
G1_SHARE = 0.5
G1_CAP = 20
ATYPICAL_P = 0.1
REMOVE_P = 0.25
MIN_INSERT_POOL = 5
MAX_JOB_TRIES = 6
_SEM = None

def _init(sem):
    global _SEM
    _SEM = sem
    warnings.filterwarnings('ignore')
    import torch
    torch.set_num_threads(2)

def _save(job, out, ref_img, arrays):
    paths = {}
    for name, (arr, dtype) in arrays.items():
        paths[name] = C.save_nii(arr, ref_img, out / (f'{name}.nii' if name == 'pet' else f'{name}.nii.gz'), dtype)
    return paths

def run_job(job):
    import nibabel as nib
    from models.braak_seg3d.expert_rule import stage_scan
    from models.synthetic_data_generator.final_cv import generator as G
    from models.synthetic_data_generator.final_cv import rule as R
    from models.synthetic_data_generator.final_cv import warp as W
    t0 = time.time()
    S, T = (job['S'], job['T'])
    row = dict(job_id=job['job_id'], cell=job['cell'], fold=job['fold'], method=job['method'], mode=job['mode'], new_label=job['stage'], source=job['site'], atypical=job['atypical'], source_key=S['key'], target_key=T['key'], hub=job['hub'], try_no=job['try_no'], seed=job['seed'], ok=False)
    try:
        rng = np.random.default_rng(job['seed'])
        ref_img = nib.load(S['pet'] if NO_REANAT else T['pet'])
        vox = np.asarray(ref_img.header.get_zooms()[:3], float)
        pet_s = np.ascontiguousarray(np.asarray(nib.load(S['pet']).dataobj), dtype=np.float32)
        seg_s = np.ascontiguousarray(np.asarray(nib.load(S['seg']).dataobj), dtype=np.int32)
        if NO_REANAT:
            assert job['method'] != 'G1', 'no re-anatomization: a G1 sample would be a copy of a real scan'
            maps = [np.ascontiguousarray(np.asarray(nib.load(S[n]).dataobj), dtype=np.uint8) for n in ('expert_map', 'qc_map')]
            assert maps[0].shape == maps[1].shape == pet_s.shape == seg_s.shape, (maps[0].shape, pet_s.shape)
            cands = [(0.0, pet_s, seg_s, maps[0], maps[1], 1.0)]
            row.update(t_wait=0.0, t_gpu=0.0, t_prep=round(time.time() - t0, 1))
        else:
            wm_s = W.wm_core(seg_s)
            tw = time.time()
            with _SEM:
                tg = time.time()
                import torch
                nstd, _ = W.hp_std_gpu(torch.from_numpy(pet_s).to(W.R.DEV), torch.from_numpy(wm_s).to(W.R.DEV))
                cands = W.warp_candidates(S, T, job['hub'], job['seed'], pet_s, seg_s, native_std=nstd)
            row.update(t_wait=round(tg - tw, 1), t_gpu=round(time.time() - tg, 1), t_prep=round(tw - t0, 1))
        del pet_s, seg_s
        top = job['top']
        chosen, stages = (None, [])
        for k, (alpha, pet, seg_w, expert_w, qc_w, ratio) in enumerate(cands):
            A = M = None
            if job['method'] == 'G1':
                M = stage_scan(pet, seg_w, vox)
                good = M['stage'] == job['stage']
            else:
                A = R.Anatomy(seg_w, vox)
                M = A.evaluate(pet)
                kk, alts = R.knife_edge(M['V'])
                good = job['mode'] == 'remove' or (kk <= top and (not [a for a in alts if a > top]))
            stages.append(int(M['stage']))
            if good:
                chosen = (alpha, k + 1, pet, seg_w, expert_w, qc_w, ratio, A, M)
                break
        del cands
        if chosen is None:
            row.update(reject=f"{job['method']}/{job['mode']}: rule stages {stages} on the re-anatomized scan at the three alphas (needs {('== ' + str(job['stage']) if job['method'] == 'G1' else '<= ' + str(top))})")
            return row
        alpha, tries, pet, seg, expert_map, qc_map, ratio, A, M = chosen
        row.update(alpha=alpha, alpha_tries=tries, noise_ratio=round(ratio, 4), canvas_label=int(S['label']), warped_rule_stage=int(M['stage']))
        info = {}
        if job['method'] == 'G1':
            res, final = (M, pet)
            row.update(pattern='real', attempts=1)
        else:
            if job['mode'] == 'remove':
                new, rinfo, M2 = G.remove_above(pet, seg, vox, top, job['priors'].healthy(job['site']), A=A, M0=M)
                row.update(rinfo)
                if new is None:
                    row.update(reject=rinfo['reject'])
                    return row
                pet, M = (new, M2)
            canvas = G.Canvas(pet, seg, vox, job['site'], dict(affine=ref_img.affine, key=S['key']), A=A, M=M)
            row.update(canvas_rule_stage=int(canvas.rule['stage']), canvas_core=round(canvas.rule['core'], 3))
            final, res, info = G.make_sample(canvas, job['stage'], job['priors'], rng, job['atypical'])
            if final is None:
                row.update(info, reject=f'topology: no accepted plan in {G.MAX_ATTEMPTS} attempts')
                return row
            spots, sym = (info['spots'], info['symmetry'])
            hot = [s for s in spots if s['kind'] == 'hotspot']
            row.update(pattern='healthy' if job['stage'] == 0 else 'atypical' if job['atypical'] else 'typical', attempts=info['attempts'], cereb_spill=round(info['cereb_spill'], 4), n_hotspots=len(hot), n_mirrors=sum((s['mirror'] for s in hot)), n_diffuse=sum((s['shape'] == 'diffuse' for s in hot)), n_focal=sum((s['shape'] == 'focal' for s in hot)), n_specks=sum((s['kind'] == 'speck' for s in spots)), n_distractors=sum((s['kind'] == 'distractor' for s in spots)), n_regions_bilateral=sum((x['bilateral'] for x in sym)), n_regions_onesided=sum((not x['bilateral'] for x in sym)), rho_mean=round(float(np.mean([x['rho'] for x in sym])), 3) if sym else np.nan, rois_added=''.join(sorted({str(s['roi']) for s in hot})))
        k, alts = R.knife_edge(res['V'])
        hotspots = np.zeros(seg.shape, np.uint8)
        hotspots[R.crop_of(seg)] = res['region']
        out = RUN_DIR / f"fold{job['fold']}" / 'samples' / job['sample_id']
        paths = _save(job, out, ref_img, {'pet': (final, np.float32), 'aparc+aseg': (seg, np.int16), 'braak_stage_map': (expert_map, np.uint8), 'qc_stage_map': (qc_map, np.uint8), 'hotspots': (hotspots, np.uint8)})
        row.update(ok=True, sample_id=job['sample_id'], synth_pet_path=paths['pet'], seg_file=paths['aparc+aseg'], expert_stage_map=paths['braak_stage_map'], qc_stage_map=paths['qc_stage_map'], hotspot_map_path=paths['hotspots'], rule_stage=int(res['stage']), rule_coin_flip=str(alts), rule_core=round(float(max(1.5, 1.625 * res['background'])), 3), original_subject_id=str(S['subject_id']), target_subject_id=str(T['subject_id']), **{f'rule_B{j}_ml': round(float(res['V'][j - 1]), 3) for j in range(1, 7)})
        with open(C.guarded(out / 'sample.json'), 'w') as f:
            json.dump({**row, 'spots': info.get('spots', []), 'symmetry': info.get('symmetry', []), 'S': {c: S[c] for c in ('key', 'subject_id', 'site', 'label')}, 'T': {c: T[c] for c in ('key', 'subject_id', 'site', 'label')}}, f, indent=1, default=str)
    except Exception as e:
        row.update(ok=False, reject=f'error: {type(e).__name__}: {e}', trace=traceback.format_exc()[-800:])
    finally:
        row['secs'] = round(time.time() - t0, 1)
    return row
COLS = ['key', 'subject_id', 'site', 'label', 'pet', 'seg', 'expert_map', 'qc_map', 'vol', 'centre']

class Planner:

    def __init__(self, fold, df, rng, priors):
        self.fold, self.rng, self.priors = (fold, rng, priors)
        self.tr = C.train_scans(df, fold)
        self.hub = C.hub_of(df, fold)
        self.cycles = {}
        self.next_id = 0
        share = self.tr.site.value_counts(normalize=True)
        n_g = int(round(PER_STAGE * share.get('site1', 0.0)))
        self.per_site = {'site1': n_g, 'site2': PER_STAGE - n_g}
        real = self.tr.groupby(['label', 'site']).size()
        self.quota = {(st, site): max(self.per_site[site] - int(real.get((st, site), 0)), 0) for st in range(7) for site in C.SITES}

    def _cycle(self, name, pool):
        if not self.cycles.get(name):
            self.cycles[name] = list(self.rng.permutation(len(pool)))
        return pool.iloc[self.cycles[name].pop()]

    def target(self, S):
        pool = self.tr[self.tr.subject_id != S.subject_id]
        return pool.iloc[int(self.rng.integers(len(pool)))]

    def g1_pool(self, stage, site):
        t = self.tr
        return t[(t.site == site) & (t.label == stage)].reset_index(drop=True)

    def job(self, cell, method, stage, site, S, mode='', atypical=False, top=None, try_no=0):
        T = self.target(S)
        jid = self.next_id
        self.next_id += 1
        sid = f"f{self.fold}_{jid:05d}_{('G1' if method == 'G1' else mode)}_s{stage}_{S.key[:14]}_to_{T.key[:14]}"
        return dict(job_id=jid, cell=cell, fold=self.fold, method=method, mode=mode or 'reanatomized', stage=int(stage), site=site, atypical=bool(atypical), top=stage if top is None else top, try_no=try_no, S={c: S[c] if c != 'centre' else list(S[c]) for c in COLS}, T={c: T[c] if c != 'centre' else list(T[c]) for c in COLS}, hub=self.hub, seed=int(SEED * 1000 + self.fold * 100000 + jid), sample_id=sid, priors=self.priors if method == 'topology' else None)

    def topology_job(self, cell, stage, site, try_no=0):
        atyp = bool(stage >= 3 and self.rng.random() < ATYPICAL_P)
        top = 0 if stage == 0 else 1 if stage == 2 or atyp else stage
        t = self.tr[self.tr.site == site]
        ins = t[t.label <= top].reset_index(drop=True)
        rem = t[(t.label > top) & (t.label <= top + 2)].reset_index(drop=True)
        p_rem = REMOVE_P if len(ins) >= MIN_INSERT_POOL else len(rem) / max(len(ins) + len(rem), 1)
        mode = 'remove' if len(rem) and (not len(ins) or self.rng.random() < p_rem) else 'insert'
        pool = rem if mode == 'remove' else ins
        if not len(pool):
            raise RuntimeError(f'fold {self.fold}: no canvas for stage {stage} {site} (top {top})')
        S = self._cycle(f'{mode}_{site}_{top}', pool)
        return self.job(cell, 'topology', stage, site, S, mode=mode, atypical=atyp, top=top, try_no=try_no)

    def initial(self):
        jobs, cells = ([], [])
        for stage in range(7):
            for site in C.SITES:
                q = self.quota[stage, site]
                if q <= 0:
                    continue
                src = self.g1_pool(stage, site)
                n_g1 = int(min(round(G1_SHARE * q), G1_CAP * len(src)))
                for i in range(q):
                    cell = f's{stage}_{site}_{i:03d}'
                    if i < n_g1:
                        S = self._cycle(f'g1_{stage}_{site}', src)
                        jobs.append(self.job(cell, 'G1', stage, site, S))
                    else:
                        jobs.append(self.topology_job(cell, stage, site))
                    cells.append(dict(cell=cell, stage=stage, site=site, planned=jobs[-1]['method']))
        return (jobs, pd.DataFrame(cells))

    def retry(self, row):
        stage, site, n = (row['new_label'], row['source'], row['try_no'] + 1)
        if row['method'] == 'G1' and n < 3:
            src = self.g1_pool(stage, site)
            S = src[src.key == row['source_key']].iloc[0]
            return self.job(row['cell'], 'G1', stage, site, S, try_no=n)
        return self.topology_job(row['cell'], stage, site, try_no=n)

def run_fold(fold, df, ex):
    from models.synthetic_data_generator.final_cv.generator import Priors
    fdir = RUN_DIR / f'fold{fold}'
    index_csv = fdir / 'synthetic_master_index.csv'
    if index_csv.exists():
        print(f'fold {fold}: {index_csv} exists, skipped', flush=True)
        return pd.read_csv(index_csv)
    rng = np.random.default_rng(SEED + fold)
    P = Planner(fold, df, rng, Priors(fold))
    jobs, cells = P.initial()
    real = P.tr.groupby(['label', 'site']).size().unstack(fill_value=0).reindex(index=range(7), columns=list(C.SITES), fill_value=0)
    syn = cells.groupby(['stage', 'site']).size().unstack(fill_value=0).reindex(index=range(7), columns=list(C.SITES), fill_value=0)
    g1 = cells[cells.planned == 'G1'].groupby('stage').size().reindex(range(7), fill_value=0)
    table = pd.concat([real.add_prefix('real_'), syn.add_prefix('synthetic_'), (real + syn).sum(1).rename('total'), g1.rename('planned_G1')], axis=1)
    print(f"fold {fold}: hub {P.hub}, {len(P.tr)} training scans, target per stage {P.per_site}; {len(jobs)} jobs ({sum((j['method'] == 'G1' for j in jobs))} G1)\n{table.to_string()}", flush=True)
    if DRY:
        return None
    cells.to_csv(C.guarded(fdir / 'plan.csv'), index=False)
    rows, t0 = ([], time.time())
    pending = {ex.submit(run_job, j): j for j in jobs}
    done_cells = set()
    while pending:
        fin, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for f in fin:
            j = pending.pop(f)
            r = f.result()
            rows.append(r)
            if r['ok']:
                done_cells.add(r['cell'])
            elif r['try_no'] + 1 < MAX_JOB_TRIES:
                nj = P.retry(r)
                pending[ex.submit(run_job, nj)] = nj
            if len(rows) % 50 == 0:
                ok = sum((x['ok'] for x in rows))
                print(f'  fold {fold}: {len(rows)} finished, {ok} accepted, {len(pending)} pending, {(time.time() - t0) / 60:.1f} min', flush=True)
    att = pd.DataFrame(rows)
    att.to_csv(C.guarded(fdir / 'all_attempts.csv'), index=False)
    ok = att[att.ok].sort_values('job_id').reset_index(drop=True)
    ok.to_csv(C.guarded(index_csv), index=False)
    missing = sorted(set(cells.cell) - done_cells)
    print(f'fold {fold}: {len(ok)} accepted of {len(att)} attempts in {(time.time() - t0) / 60:.1f} min; cells never filled: {len(missing)}', flush=True)
    print(pd.crosstab(ok.new_label, [ok.method, ok.source]).to_string(), flush=True)
    return ok

def topup_fold(fold, df, ex):
    from models.synthetic_data_generator.final_cv.generator import Priors
    fdir = RUN_DIR / f'fold{fold}'
    att = pd.read_csv(fdir / 'all_attempts.csv')
    cells = pd.read_csv(fdir / 'plan.csv')
    missing = cells[~cells.cell.isin(set(att[att.ok].cell))]
    print(f'fold {fold}: {len(missing)} empty cells {list(missing.cell)}', flush=True)
    if not len(missing):
        return
    P = Planner(fold, df, np.random.default_rng(SEED + 100 * fold + 7), Priors(fold))
    P.next_id = int(att.job_id.max()) + 1
    pending = {}
    for r in missing.itertuples():
        j = P.topology_job(r.cell, int(r.stage), r.site)
        pending[ex.submit(run_job, j)] = j
    rows = []
    while pending:
        fin, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for f in fin:
            pending.pop(f)
            r = f.result()
            r['topup'] = True
            rows.append(r)
            if not r['ok'] and r['try_no'] + 1 < TOPUP_TRIES:
                nj = P.topology_job(r['cell'], int(r['new_label']), r['source'], try_no=r['try_no'] + 1)
                pending[ex.submit(run_job, nj)] = nj
    new = pd.DataFrame(rows)
    att = pd.concat([att, new], ignore_index=True)
    att.to_csv(C.guarded(fdir / 'all_attempts.csv'), index=False)
    ok = att[att.ok].sort_values('job_id').reset_index(drop=True)
    ok.to_csv(C.guarded(fdir / 'synthetic_master_index.csv'), index=False)
    left = sorted(set(cells.cell) - set(ok.cell))
    print(f'fold {fold}: top-up {int(new.ok.sum())} accepted of {len(new)} attempts; {len(ok)} samples; cells still empty: {left}', flush=True)

def main():
    df = C.load_scans()
    if TOPUP:
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(min(N_WORKERS, 12), mp_context=ctx, initializer=_init, initargs=(ctx.Semaphore(GPU_SLOTS),)) as ex:
            for fold in FOLDS:
                topup_fold(fold, df, ex)
        changed = C.verify(df, RUN_DIR / 'integrity_before.csv', RUN_DIR / 'integrity_after_topup.csv')
        print(f'input files changed: {len(changed)}', flush=True)
        return
    if DRY:
        for fold in FOLDS:
            run_fold(fold, df, None)
        return
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    C.snapshot(df, RUN_DIR / 'integrity_before.csv')
    for fold in FOLDS:
        tr = set(C.train_scans(df, fold).key)
        assert C.hub_of(df, fold) in tr
    ctx = mp.get_context('spawn')
    sem = ctx.Semaphore(GPU_SLOTS)
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    with ProcessPoolExecutor(N_WORKERS, mp_context=ctx, initializer=_init, initargs=(sem,)) as ex:
        for fold in FOLDS:
            ok = run_fold(fold, df, ex)
            if ok is None:
                continue
            tr = set(C.train_scans(df, fold).key)
            bad = ok[~ok.source_key.isin(tr) | ~ok.target_key.isin(tr)]
            print(f'fold {fold}: samples with a non-training source or target: {len(bad)}', flush=True)
    changed = C.verify(df, RUN_DIR / 'integrity_before.csv', RUN_DIR / 'integrity_after.csv')
    print(f'input files changed: {len(changed)}', flush=True)
if __name__ == '__main__':
    main()
