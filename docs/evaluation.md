# Evaluation

Every method is scored in the same five-fold cross-validation, and anything fitted is fitted on the fold's training
scans only. Run the steps below for each fold `k`; the examples use fold 0.

## 1. Anatomy Maps

```bash
python -m models.braak_mriless.predict_cv_maps --run anatomy_dfm_cv_f0 --fold 0 --method dfm --split val
python -m models.braak_mriless.predict_cv_maps --run anatomy_dfm_cv_f0 --fold 0 --method dfm --split test
```

`--kind` selects the anatomy model (`dfm`, `dit`, `d3pm`, `seg`, `gan` or `rf`), and every scan gets `--K 8` samples.

## 2. SUVR Reference

```bash
python -m models.baselines.cv.rule_expert_cv --source dfm_cv --refcal val
```

## 3. Staging

```bash
python -m models.braak_mriless.eval_cv_epochs --run cv_cnn_dfmsamp_f0 --fold 0
```

This scores every saved epoch of the fold's TauStageCNN on the fold's validation and test scans, picks the epoch on
the validation scans and writes that epoch's predictions for each scan.

## 4. Rule Rollouts

```bash
python -m models.review_tests.temp_sweep --temp 1.5
python -m models.review_tests.rule_vote --map-dir data/review_tests/temp_sweep/T1.5 --tag _T1.5
```

`temp_sweep.py` samples 8 anatomies per scan at temperature 1.5, and `rule_vote.py` reads the expert rule on every
sample. A scan is certified when all its rollouts agree. `--ds adni` or `--ds nacc` (`temp_sweep.py`) and
`--cohorts` (`rule_vote.py`) cover the external datasets.

## 5. Baselines

| Method | Script |
|---|---|
| DFM, DiT, D3PM, Plain Segmentation, pix2pix GAN | `models/braak_mriless/predict_cv_maps.py` |
| Rectified Flow | `models/baselines/rf_onehot/predict_rf.py` |
| nnU-Net | `models/baselines/nnunet/prepare.py`, `predict.py` |
| Diff-UNet | `models/baselines/diffseg/diffunet/train.py`, `infer.py` |
| CCDM | `models/baselines/diffseg/ccdm/train.py`, `infer.py` |
| SynthMorph Template, Multi-Atlas | `models/baselines/registration/infer.py`, `multiatlas.py` |
| SynthSeg on PET | `models/baselines/synthseg/synthseg_pet.py` |
| Pseudo-MRI + SynthSeg | `models/baselines/synthseg/pix2pix3d.py`, `pseudomri_synthseg.py` |
| DFM + Expert Rule | `models/baselines/cv/rule_dfm_valtest.py` |
| Regional SUVR Tree | `models/baselines/cv/tree_regional_cv.py` |
| PET-Only Classifiers | `models/baselines/staging/train_classifier.py train`, `score` |
| Published MK-6240 Cut-Offs | `models/baselines/staging_rule/published_cutoffs.py` |
| MRI and Template Readers | `models/baselines/cv/cpu_rows_valtest.py`, `cutoffs_tpl_valtest.py` |

Methods named `*_cv` need `BASELINE_FOLD=k`, and nnU-Net's cross-validation datasets need
`BASELINE_MANIFEST=data/cv/fold<k>/crops_manifest.csv`.

## 6. External Datasets

The fold's models stage the ADNI4 and NACC scans without retraining. `EXT_FOLD=k` selects the fold (default 0).
