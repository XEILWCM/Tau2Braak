# Code Map

| Path | Content |
|---|---|
| `tau2braak_infer.py` | Tau2Braak on one Tau-PET scan |
| `requirements/` | one file per environment (see [Get Started](get-started.md)) |
| `weights/` | each fold's constants; the checkpoints go here (see [Model Weights](get-started.md#model-weights)) |
| `models/braak_mriless/` | the anatomy models, their training and sampling, and the staging evaluation |
| `models/masked_attention_classification_3d/` | TauStageCNN |
| `models/synthetic_data_generator/` | SynTauGen |
| `models/braak_seg3d/` | the expert rule |
| `models/review_tests/` | the rule rollouts |
| `models/external/` | shared definitions of the external evaluation |
| `models/baselines/` | every baseline and the cross-validation rows |

## Anatomy Models

| File | Content |
|---|---|
| `anatomy_dfm.py` | the discrete flow matching anatomy model and its sampler |
| `anatomy_dit.py` | the 3D DiT backbone for the same model |
| `anatomy_d3pm.py` | the D3PM anatomy model and the shared input helpers |
| `anatomy_data.py` | the PET and anatomy arrays at 2 mm |
| `train_anatomy_dfm.py`, `train_anatomy_d3pm.py` | training of the DFM and D3PM models |
| `predict_cv_maps.py` | cross-validated anatomy maps from any anatomy model |
| `suvr_reference.py` | the SUVR reference in the predicted cerebellar gray matter |
| `rule_on_anatomy.py` | the expert rule on a predicted anatomy |
| `eval_cv_epochs.py` | TauStageCNN on every saved epoch of a fold |
| `eval_mriless_staging.py` | MRI-free staging next to the MRI route |
| `eval_ensemble.py` | scoring of TauStageCNN checkpoints |
| `report_anatomy_models.py` | flow matching, segmentation and GAN anatomy models compared |
| `phase1_cnn_tolerance.py` | how tolerant the staging network is to anatomy errors |
| `dfm_phase0.py`, `dfm_phase2.py` | the DFM sampler and model checks against D3PM |
| `common.py` | shared paths and helpers |

## TauStageCNN

| File | Content |
|---|---|
| `train_model_large.py` | training of TauStageCNN, a 3D CNN with an ordinal CORN head |
| `label_prior.py` | the re-weighting from the training-mix to the real stage frequencies |
| `memmap_dataset.py` | the dataset of precomputed inputs |
| `sampled_anatomy_dataset.py` | synthetic training scans with anatomies sampled by the anatomy model |
| `benchmark_eval.py` | scoring of a training run from its per-epoch predictions |

## SynTauGen

| File | Content |
|---|---|
| `final_cv/driver.py` | plans and generates each fold's synthetic set |
| `final_cv/common.py` | shared definitions of the synthetic set |
| `final_cv/priors.py` | the generator's data-driven priors |
| `final_cv/fields.py` | the registration fields between training scans |
| `final_cv/warp.py` | re-anatomization: one scan deformed into another scan's head shape |
| `final_cv/generator.py` | hotspot insertion, contralateral mirroring and hotspot removal |
| `final_cv/rule.py` | the expert rule with its intermediate maps, for calibration and acceptance |
| `final_cv/qc.py` | quality checks of a synthetic set |
| `final_cv/metrics.py` | the synthetic-data metrics |
| `final_cv/frd_extract.py` | radiomic features for the FRD (in `envs/frd`) |
| `final_cv/rf_c2st_sets.py` | the random-forest real-versus-synthetic AUC |
| `expert_transplant/register.py` | label-driven deformable registration on the GPU |
| `topology_rule/common.py` | shared pieces of the topology generator |
| `topology_rule/roi_masks.py` | one Braak region definition for every scan |
| `topology_rule/report.py` | checks of a synthetic set against the real scans |

## Expert Rule and Rule Rollouts

| File | Content |
|---|---|
| `braak_seg3d/hotspot_rule.py` | the expert's Braak staging rule on hotspots of SUVR >= 1.3 |
| `braak_seg3d/expert_rule.py` | the expert rule on an SUVR image and its anatomy |
| `braak_seg3d/expert_reader.py` | the image measurements behind the expert's reading |
| `braak_seg3d/synth_vs_real_features.py` | tau features of real and synthetic scans |
| `review_tests/temp_sweep.py` | anatomy samples at a sampling temperature |
| `review_tests/rule_vote.py` | the expert rule on every sample |

## Baselines

| File | Content |
|---|---|
| `common.py` | the shared input crops and prediction format of the anatomy baselines |
| `smoke_eval.py` | a check of a baseline's predictions |
| `cv/` | the cross-validation rows: expert rule, SUVR reference, MRI and template readers, regional tree |
| `nnunet/` | nnU-Net v2 |
| `diffseg/` | Diff-UNet and CCDM |
| `rf_onehot/` | rectified flow on one-hot labels |
| `registration/` | the SynthMorph template and multi-atlas registration |
| `synthseg/` | SynthSeg on PET, and pseudo-MRI (pix2pix) + SynthSeg |
| `staging/` | the PET-only 3D classifiers |
| `staging_rule/` | the published MK-6240 cut-offs |
