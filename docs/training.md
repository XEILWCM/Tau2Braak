# Training

Training needs the preprocessed data of [Data](data.md), which is not part of this repository. Every step runs per
cross-validation fold and uses only that fold's training scans.

## 1. SynTauGen

```bash
python -m models.synthetic_data_generator.final_cv.driver
```

SynTauGen generates the labeled synthetic scans of every fold; the defaults `FC_RUN=final` and `FC_FOLDS=0,1,2,3,4`
are the paper's settings. It re-anatomizes real training scans into other training scans' head shapes, inserts and
removes hotspots, and keeps a synthetic scan only if the expert rule assigns it exactly its intended stage, until
real and synthetic training scans reach 200 per stage.

| Script | Purpose |
|---|---|
| `final_cv/driver.py` | plans and generates each fold's synthetic set |
| `final_cv/priors.py` | the generator's data-driven priors, from the fold's training scans |
| `final_cv/fields.py` | the registration fields between the fold's training scans |
| `final_cv/qc.py` | quality checks: every label read again with the expert rule, the set's composition and realism |
| `final_cv/metrics.py` | the synthetic-data metrics; the FRD features come from `final_cv/frd_extract.py` in `envs/frd` |
| `final_cv/rf_c2st_sets.py` | the random-forest real-versus-synthetic AUC |

## 2. Anatomy Model

```bash
ANAT_FOLD=0 ANAT_RUN=anatomy_dfm_cv_f0 python -m models.braak_mriless.train_anatomy_dfm
```

This trains fold 0's discrete flow matching model, from the Tau-PET to a 10-class anatomy map at 2 mm, and saves it
in `models/mriless_runs/anatomy_dfm_cv_f0/`. The defaults of `ANAT_DATA`, `ANAT_REAL_SHARE`, `ANAT_MAX_ITERS` and
`ANAT_MAX_HOURS` are the paper's settings. `ANAT_ARCH=dit` swaps the U-Net for the DiT backbone, and
`train_anatomy_d3pm.py` trains the D3PM baseline.

## 3. TauStageCNN

```bash
TRAIN_RUN_NAME=cv_cnn_dfmsamp_f0 python -m models.masked_attention_classification_3d.train_model_large
```

This trains TauStageCNN, a 3D CNN with an ordinal CORN head, from precomputed inputs (`TRAIN_CACHE_DIR`) and saves
its checkpoints in `models/benchmark_runs/<run>/`. Its settings are environment variables (`TRAIN_*`), for example
`TRAIN_EPOCHS` (the paper's runs used 20) and `TRAIN_SYN_ANAT_DIR`, which gives the synthetic scans anatomies sampled
by the anatomy model. Tau2Braak uses the run `cv_cnn_dfmsamp_f<k>` of fold `k`.
