# Data

This repository contains no images, no labels and no participant data.

## Input

Tau2Braak reads one [18F]MK-6240 Tau-PET scan as NIfTI, preprocessed as in Section 4.1 of the paper: 1 mm voxels on
a 256^3 grid, as SUV or SUVR.

## Data Layout

Training and evaluation read the preprocessed data from `data/` in the repository:

| Path | Content |
|---|---|
| `data/cv/folds_v1.csv`, `data/cv/folds_v2.csv` | the five cross-validation folds and each scan's role in them (train, val or test); `folds_v2.csv` holds the corrected labels |
| `data/cv/cnn_cache_v2/` | TauStageCNN's precomputed inputs and the manifests of each fold |
| `data/mriless/anatomy_2mm_expert/` | the PET and the 10-class anatomy at 2 mm for the anatomy models |
| `data/roi_masks_expert_2mm_tissue/` | the Braak region masks of each scan |
| `data/synthetic_final_cv/` | the SynTauGen scans of each fold |
| `data/baselines/` | the baselines' input crops, runs and predictions |
| `data/site_names.json` | maps the data's site names to `site1` and `site2` |

## External Datasets

The external evaluation used [18F]MK-6240 scans from ADNI4 (151 scans) and NACC (491 scans). Both are available from
the initiatives under their data use agreements, at [adni.loni.usc.edu](https://adni.loni.usc.edu) and
[naccdata.org](https://naccdata.org). This repository contains none of their data.
