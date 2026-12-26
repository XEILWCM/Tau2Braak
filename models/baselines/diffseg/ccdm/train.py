import argparse
import os
import sys
import time
sys.dont_write_bytecode = True
import torch
import yaml
from models.baselines.diffseg.shared import EXTERNAL, StepTimer, gpu_mem, guarded, out_dir, write_json
CCDM = EXTERNAL / 'ccdm-stochastic-segmentation'
if str(CCDM) not in sys.path:
    sys.path.insert(0, str(CCDM))
import ddpm
import ddpm.trainer as T
from ignite.engine import Events
DATASET = 'models.baselines.diffseg.ccdm.taupet_slices'

def load_params(run, **overrides):
    with open(CCDM / 'params.yml') as f:
        params = yaml.safe_load(f)
    params['dataset_file'] = DATASET
    params['output_path'] = str(out_dir(run))
    params.update(overrides)
    return params

def set_param(params, assignment):
    key, value = assignment.split('=', 1)
    *path, last = key.split('.')
    d = params
    for k in path:
        d = d[k]
    print(f"params: {key} = {yaml.safe_load(value)!r} (was {d.get(last, 'unset')!r})", flush=True)
    d[last] = yaml.safe_load(value)

def single_channel_vis(build):

    def wrapped(params):
        encoder, _ = build(params)
        return (encoder, lambda x: x / 2 + 0.5)
    return wrapped

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--iters', type=int, default=0, help='stop after this many iterations (0 = max_epochs)')
    ap.add_argument('--epochs', type=int, default=0, help='max_epochs and optim.epochs (0 = params.yml, 2000)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    args = ap.parse_args()
    params = load_params(args.run)
    if args.epochs:
        params['max_epochs'] = params['optim']['epochs'] = args.epochs
    for a in args.set:
        set_param(params, a)
    os.environ.pop('SLURM_JOBID', None)
    os.environ['WANDB_MODE'] = params['wandb_mode']
    params['num_gpus'] = torch.cuda.device_count()

    def archive_params(path):
        with open(guarded(os.path.join(path, 'params.yml')), 'w') as f:
            yaml.safe_dump(params, f, sort_keys=False)
    T.archive_code = archive_params
    T._build_feature_cond_encoder = single_channel_vis(T._build_feature_cond_encoder)
    state = {}
    timer = StepTimer(warmup=10)
    build_engine = T.build_engine

    def build_engine_hooked(trainer, output_path, train_loader, *a, **kw):
        engine = build_engine(trainer, output_path, train_loader, *a, **kw)
        state.update(trainer=trainer, engine=engine, iters_per_epoch=len(train_loader))
        engine.add_event_handler(Events.ITERATION_COMPLETED, lambda e: timer.tick())
        if args.iters:
            engine.add_event_handler(Events.ITERATION_COMPLETED(once=args.iters), lambda e: e.terminate())
        torch.cuda.reset_peak_memory_stats()
        state['t0'] = time.time()
        return engine
    T.build_engine = build_engine_hooked
    T.run_train(0, params)
    trainer, engine = (state['trainer'], state['engine'])
    to_save = trainer.objects_to_save(engine, weights_only=True)
    torch.save({k: v.state_dict() for k, v in to_save.items()}, guarded(out_dir(args.run) / 'final.pt'))
    timing = dict(method='CCDM', run=args.run, iterations=engine.state.iteration, batch_size=params['batch_size'], iters_per_epoch=state['iters_per_epoch'], max_epochs=params['max_epochs'], wall_s=round(time.time() - state['t0'], 1), **timer.summary(), **gpu_mem())
    timing['full_schedule_iters'] = timing['iters_per_epoch'] * params['max_epochs']
    if timing['s_per_iter_median']:
        timing['full_train_days_est_no_validation'] = round(timing['s_per_iter_median'] * timing['full_schedule_iters'] / 86400, 1)
    write_json(timing, out_dir(args.run) / 'timing.json')
    print(timing, flush=True)
if __name__ == '__main__':
    main()
