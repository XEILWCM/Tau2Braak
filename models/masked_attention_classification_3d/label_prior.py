import numpy as np
import pandas as pd

def priors(synth_manifest, real_train_manifest, synth_frac=0.98, real_repeat=1):
    syn = pd.read_csv(synth_manifest).label.value_counts().reindex(range(7), fill_value=0).values * synth_frac
    real = pd.read_csv(real_train_manifest).label.value_counts().reindex(range(7), fill_value=0).values
    pi_train = (syn + real_repeat * real) / (syn + real_repeat * real).sum()
    pi_real = (real + 0.5) / (real + 0.5).sum()
    return (pi_train, pi_real)

def run_priors(cfg, synth_manifest, real_train_manifest):
    synth_frac = cfg.get('synth_train_frac', 0.98) if cfg.get('synth_in_train', True) else 0.0
    real_repeat = cfg.get('real_train_repeat', 1) if cfg.get('real_train_memmap') else 0
    return priors(synth_manifest, real_train_manifest, synth_frac, real_repeat)

def class_probs(df):
    P = df[[f'p_gt{k}' for k in range(6)]].values
    c = np.zeros((len(df), 7))
    c[:, 0] = 1 - P[:, 0]
    for k in range(1, 6):
        c[:, k] = P[:, k - 1] - P[:, k]
    c[:, 6] = P[:, 5]
    return np.clip(c, 1e-06, None)

def corrected_pred(df, pi_train, pi_real):
    return (class_probs(df) * (pi_real / pi_train)).argmax(1)
