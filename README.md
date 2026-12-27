<div align="center">

<h1>
<img src="docs/assets/tau2braak-wordmark.svg" alt="Tau2Braak" height="60">
</h1>

<h3>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tau2braak-title-dark.svg">
  <img src="docs/assets/tau2braak-title.svg" width="680" alt="Tau2Braak: MRI-Free Tau-PET Braak Staging via Discrete Flow Matching for Alzheimer's Disease">
</picture>
</h3>

<a href="https://sauravdosi.com/">Saurav Dosi</a><sup>1</sup>,
<a href="https://medphysics.med.ufl.edu/division-of-medical-physics/faculty-facilities/residents-2/wanbin-tan-phd/">Wanbin Tan</a><sup>2</sup>,
<a href="https://users.encs.concordia.ca/~hrivaz/">Hassan Rivaz</a><sup>3</sup>,
<a href="https://radiology.weill.cornell.edu/research/brain-health-imaging-institute-bhii/gloria-chiang-laboratory">Gloria Chiang</a><sup>1</sup>,
<a href="https://radiology.weill.cornell.edu/research/x-ray-emission-imaging-laboratory-xeil/amir-h-goldan-laboratory">Amir H. Goldan</a><sup>1</sup>

<sup>1</sup>Weill Cornell Medicine &nbsp;&nbsp; <sup>2</sup>University of Florida &nbsp;&nbsp; <sup>3</sup>Mila - Quebec AI Institute

<br>

<a href="https://arxiv.org/abs/2612.38638"><img src="docs/assets/buttons/arxiv.svg" height="30" alt="arXiv"></a>
<a href="https://xeilwcm.github.io/Tau2Braak/"><img src="docs/assets/buttons/project-page.svg" height="30" alt="Project Page"></a>
<a href="https://xeilwcm.github.io/Tau2Braak/#video"><img src="docs/assets/buttons/video.svg" height="30" alt="Video"></a>
<a href="https://xeilwcm.github.io/Tau2Braak/docs/"><img src="docs/assets/buttons/docs.svg" height="30" alt="Docs"></a>
<a href="#citation"><img src="docs/assets/buttons/bibtex.svg" height="30" alt="BibTeX"></a>

<br>
<br>

<a href="https://xeilwcm.github.io/Tau2Braak/docs/"><img alt="Docs" src="https://img.shields.io/badge/Docs-MkDocs-526CFE?style=flat-square&logo=materialformkdocs&logoColor=white"></a>
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="PyTorch 2.13" src="https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
<img alt="CUDA 13.0" src="https://img.shields.io/badge/CUDA-13.0-76B900?style=flat-square&logo=nvidia&logoColor=white">
<a href="https://github.com/XEILWCM/Tau2Braak/releases"><img alt="Release" src="https://img.shields.io/github/v/release/XEILWCM/Tau2Braak?style=flat-square&label=Release&color=7048E8"></a>
<a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square&logo=opensourceinitiative&logoColor=white"></a>

<br>
<br>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/tau2braak-overview-still.webp">
  <img src="docs/assets/tau2braak-overview.webp" width="95%" alt="Tau2Braak overview: the traditional route segments the subject's MRI with FreeSurfer to place the Braak regions; Tau2Braak drops the MRI, samples plausible Braak anatomies from the Tau-PET with discrete flow matching, and certifies the stage when the expert rule agrees on all eight samples; its internal 7-stage accuracy is 84.9% against 77.8% for the MRI route.">
</picture>

<sub>From one Tau-PET to sampled Braak anatomies, rule rollouts that certify the stage, and accuracy against the MRI route.</sub>

</div>

<br>

Tau2Braak stages a single [<sup>18</sup>F]MK-6240 Tau-PET scan from Braak 0 to VI, with no MRI. Discrete flow matching
samples plausible Braak anatomies from the Tau-PET, one ordinal network averages its prediction over them, and rule
rollouts certify the stage when the expert rule agrees on every sample. This repository has the code of Tau2Braak,
SynTauGen and the baselines. The trained weights are not public at this time; images and participant data are not
included.

<div align="center">

<table>
<tr>
<th width="33%"><img src="docs/assets/icons/mri.svg" width="20" alt=""> MRI-Based Readers</th>
<th width="33%"><img src="docs/assets/icons/template.svg" width="20" alt=""> MRI-Free Methods</th>
<th width="33%"><img src="docs/assets/icons/tau2braak.svg" width="20" alt=""> Tau2Braak</th>
</tr>
<tr>
<td align="center"><i>"Where are this subject's Braak regions?"</i></td>
<td align="center"><i>"Where are an average brain's Braak regions?"</i></td>
<td align="center"><b><i>"Which Braak regions does this PET support?"</i></b></td>
</tr>
<tr>
<td>Use the subject's own regions, but need a second scan, an MRI, which FreeSurfer segments in hours with human intervention.</td>
<td>Replace the subject's anatomy with a template or a learned warp.</td>
<td>Samples the subject's Braak regions from the Tau-PET with discrete flow matching, stages them with one network, and certifies the stage with rule rollouts.</td>
</tr>
<tr>
<td align="center"><sub>Sch&ouml;ll et al. | MK-6240 SUVR cut-offs | THETA</sub></td>
<td align="center"><sub>Tracer-specific templates | Rullmann et al. | Pseudo-MRI</sub></td>
<td align="center"><sub>No MRI | Subject ROIs | Seven stages | Synthetic scans</sub></td>
</tr>
</table>

<table>
<tr>
<td align="center" valign="top" width="25%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/numbers/internal-dark.svg"><img src="docs/assets/numbers/internal.svg" height="44" alt="84.9% internal 7-stage accuracy"></picture><br>Internal 7-Stage Accuracy, Five-Fold Cross-Validation (MRI Route: 77.8%)</td>
<td align="center" valign="top" width="25%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/numbers/adni4-dark.svg"><img src="docs/assets/numbers/adni4.svg" height="44" alt="77.1% ADNI4 7-stage accuracy"></picture><br>ADNI4 7-Stage Accuracy, No Retraining (MRI Route: 70.2%)</td>
<td align="center" valign="top" width="25%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/numbers/nacc-dark.svg"><img src="docs/assets/numbers/nacc.svg" height="44" alt="69.8% NACC 7-stage accuracy"></picture><br>NACC 7-Stage Accuracy, No Retraining (MRI Route: 57.1%)</td>
<td align="center" valign="top" width="25%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/numbers/speed-dark.svg"><img src="docs/assets/numbers/speed.svg" height="44" alt="1.3 s GPU sampling per scan"></picture><br>GPU Sampling of 8 Braak Anatomies per Scan</td>
</tr>
</table>

<sub>From the paper: 7-stage accuracy (Table 3), internal five-fold cross-validation and ADNI4 and NACC with the five fold models, without retraining; the MRI route is MRI + CNN. 1.3 s: discrete flow matching sampling per scan on the GPU; the rule rollouts add 9.0 s on the CPU (Table 4).</sub>

<br>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/tau2braak-results-still.webp">
  <img src="docs/assets/tau2braak-results.webp" width="100%" alt="Held-out internal scans, one per Braak stage from 0 to VI, swept through their slices: the Tau-PET input, the MRI route's Braak regions, and Tau2Braak's regions from the Tau-PET alone, each with its stage and the rule rollouts' Certified or Flagged verdict.">
</picture>

<sub>Held-out internal scans, one per stage: the Tau-PET, the MRI route and Tau2Braak, with each verdict of the rule rollouts. The <a href="https://xeilwcm.github.io/Tau2Braak/#results">project page</a> has the results table, with ADNI4 and NACC.</sub>

<br>

[Citation](#citation) &nbsp;|&nbsp;
[Getting Started](#getting-started) &nbsp;|&nbsp;
[Usage](#usage) &nbsp;|&nbsp;
[Repository Layout](#repository-layout) &nbsp;|&nbsp;
[Documentation](#documentation)

</div>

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

## Getting Started

Tau2Braak runs on Linux with an NVIDIA GPU, Python 3.12 and PyTorch 2.13 (we used CUDA 13.0). Install the PyTorch
wheel that matches your CUDA from [pytorch.org](https://pytorch.org) first, then:

```bash
git clone https://github.com/XEILWCM/Tau2Braak.git
cd Tau2Braak
pip install -r requirements/main.txt
export PYTHONPATH=$PWD
```

The baselines use `requirements/baselines.txt`, `registration.txt` and `ccdm.txt` (one environment each, in
`envs/<name>/`) and FreeSurfer 8.2.0; the FRD metric uses `frd.txt`. CCDM and Diff-UNet run from their public code:

```bash
git clone https://github.com/LarsDoorenbos/ccdm-stochastic-segmentation models/baselines/external/ccdm-stochastic-segmentation
git clone https://github.com/ge-xing/Diff-UNet models/baselines/external/Diff-UNet
```

The trained weights are not public at this time. [`weights/`](weights/README.md) holds each fold's constants, and the
checkpoints go there once they are released.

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
the data's site names to `site1` / `site2`. The [Evaluation](https://xeilwcm.github.io/Tau2Braak/docs/evaluation/)
page lists the cross-validation steps for each fold.

## Repository Layout

| Path | Content |
|---|---|
| `tau2braak_infer.py` | Tau2Braak on one Tau-PET scan |
| `models/braak_mriless/` | the anatomy models, their training and sampling, and the staging evaluation |
| `models/masked_attention_classification_3d/` | TauStageCNN |
| `models/synthetic_data_generator/` | SynTauGen |
| `models/braak_seg3d/` | the expert rule |
| `models/review_tests/` | the rule rollouts |
| `models/external/` | shared definitions of the external evaluation |
| `models/baselines/` | every baseline and the cross-validation rows |
| `requirements/` | one file per environment |
| `weights/` | each fold's constants; the checkpoints go here |
| `docs/` | the documentation site |

## Documentation

The [documentation](https://xeilwcm.github.io/Tau2Braak/docs/) covers
[Get Started](https://xeilwcm.github.io/Tau2Braak/docs/get-started/),
[Running Tau2Braak](https://xeilwcm.github.io/Tau2Braak/docs/running/),
[Evaluation](https://xeilwcm.github.io/Tau2Braak/docs/evaluation/),
[Data](https://xeilwcm.github.io/Tau2Braak/docs/data/),
[Training](https://xeilwcm.github.io/Tau2Braak/docs/training/),
[Code Map](https://xeilwcm.github.io/Tau2Braak/docs/code-map/) and
[Citation and Licenses](https://xeilwcm.github.io/Tau2Braak/docs/citation/).

---

<div align="center">
<sub>
Code under the <a href="LICENSE">MIT License</a>; third-party notices in <a href="THIRD_PARTY_NOTICES.md">THIRD_PARTY_NOTICES.md</a>.
Questions: <a href="https://github.com/XEILWCM/Tau2Braak/issues">open an issue</a> or contact
<a href="https://sauravdosi.com/">Saurav Dosi</a>.
<br>
Built at the <a href="https://radiology.weill.cornell.edu/research/x-ray-emission-imaging-laboratory-xeil">X-Ray &amp; Emission Imaging Laboratory (XEIL)</a>,
Weill Cornell Medicine.
Badge icons from <a href="https://simpleicons.org/">Simple Icons</a> and <a href="https://github.com/jdecked/twemoji">Twemoji</a> (CC-BY 4.0; the brain recolored).
</sub>
</div>
