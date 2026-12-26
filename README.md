# Tau2Braak: MRI-Free Tau-PET Braak Staging via Discrete Flow Matching for Alzheimer's Disease

Saurav Dosi, Wanbin Tan, Hassan Rivaz, Gloria Chiang, Amir H. Goldan

[Paper](https://arxiv.org/abs/2612.38638) | [Project Page](https://xeilwcm.github.io/Tau2Braak/) | [Docs](https://xeilwcm.github.io/Tau2Braak/docs/)

Tau2Braak stages a single [18F]MK-6240 Tau-PET scan from Braak 0 to VI, with no MRI. Discrete flow matching samples
plausible Braak anatomies from the Tau-PET, one ordinal network averages its prediction over them, and rule rollouts
certify the stage when the expert rule agrees on every sample. This repository has the code of Tau2Braak, SynTauGen
and the baselines. The trained weights are not public at this time; images and participant data are not included.

## Setup

```bash
pip install -r requirements/main.txt
export PYTHONPATH=$PWD
```

The baselines use `requirements/baselines.txt`, `registration.txt` and `ccdm.txt` (one environment each, in
`envs/<name>/`) and FreeSurfer 8.2.0; the FRD metric uses `frd.txt`. CCDM and Diff-UNet run from their public code:

```bash
git clone https://github.com/LarsDoorenbos/ccdm-stochastic-segmentation models/baselines/external/ccdm-stochastic-segmentation
git clone https://github.com/ge-xing/Diff-UNet models/baselines/external/Diff-UNet
```

## Usage

| Method | Script |
|---|---|
| Tau2Braak on One Scan | `python tau2braak_infer.py --pet tau_pet.nii.gz --out results` |
| DFM Training | `models/braak_mriless/train_anatomy_dfm.py` |
| SynTauGen | `models/synthetic_data_generator/final_cv/driver.py` |
| TauStageCNN Training | `models/masked_attention_classification_3d/train_model_large.py` |
| TauStageCNN Staging | `models/braak_mriless/eval_cv_epochs.py` |
| Rule Rollouts | `models/review_tests/temp_sweep.py`, `rule_vote.py` |
| DFM, DiT, D3PM, Plain Segmentation, pix2pix GAN | `models/braak_mriless/predict_cv_maps.py` |
| Rectified Flow | `models/baselines/rf_onehot/predict_rf.py` |
| nnU-Net | `models/baselines/nnunet/predict.py` |
| Diff-UNet | `models/baselines/diffseg/diffunet/infer.py` |
| CCDM | `models/baselines/diffseg/ccdm/infer.py` |
| SynthMorph Template, Multi-Atlas | `models/baselines/registration/infer.py`, `multiatlas.py` |
| Pseudo-MRI + SynthSeg | `models/baselines/synthseg/pseudomri_synthseg.py` |
| DFM + Expert Rule | `models/baselines/cv/rule_dfm_valtest.py` |
| PET-Only Classifiers | `models/baselines/staging/train_classifier.py score` |
| MRI and Template Readers | `models/baselines/cv/cpu_rows_valtest.py`, `cutoffs_tpl_valtest.py` |

Run each script from the repository root with `python -m`, e.g. `python -m models.baselines.nnunet.predict --help`.
Scripts expect the preprocessed data under `data/` and trained weights under `models/`. `data/site_names.json` maps
the data's site names to `site1` / `site2`.

Per fold `k`: anatomy maps (`predict_cv_maps --split val` and `--split test`), the SUVR reference
(`rule_expert_cv --refcal val`), staging (`eval_cv_epochs --run <run> --fold k`), then the baseline rows.
Methods named `*_cv` need `BASELINE_FOLD=k`; nnU-Net CV datasets need `BASELINE_MANIFEST=data/cv/fold<k>/crops_manifest.csv`.
The [docs](https://xeilwcm.github.io/Tau2Braak/docs/) describe each step.

## Citation

```bibtex
@misc{dosi2026tau2braakmrifreetaupetbraak,
      title={Tau2Braak: MRI-Free Tau-PET Braak Staging via Discrete Flow Matching for Alzheimer's Disease},
      author={Saurav Dosi and Wanbin Tan and Hassan Rivaz and Gloria Chiang and Amir H. Goldan},
      year={2026},
      eprint={2612.38638},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.38638},
}
```

## License

MIT License (see `LICENSE`). Third-party notices are in `THIRD_PARTY_NOTICES.md`.
