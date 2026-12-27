# Get Started

## Requirements

- Linux and an NVIDIA GPU with CUDA.
- Python 3.12 and PyTorch 2.13 (we used CUDA 13.0).
- FreeSurfer 8.2.0, only for the SynthSeg and SynthMorph baselines.

## Install

Install the PyTorch wheel that matches your CUDA from [pytorch.org](https://pytorch.org) first, then:

```bash
git clone https://github.com/XEILWCM/Tau2Braak.git
cd Tau2Braak
pip install -r requirements/main.txt
export PYTHONPATH=$PWD
```

Run every script from the repository root: `tau2braak_infer.py` directly and the others as modules, for example

```bash
python -m models.baselines.nnunet.predict --help
```

## Other Environments

The main environment runs Tau2Braak, SynTauGen, the expert rule and the scoring. Some baselines and one metric need
their own environment, created in `envs/<name>/` (some scripts call its `bin/` directly):

| Environment | Requirements | Used By |
|---|---|---|
| `envs/baselines` | `requirements/baselines.txt` | nnU-Net v2, Diff-UNet, pix2pix and the PET-only classifiers |
| `envs/registration` | `requirements/registration.txt` | the PET-template and multi-atlas baselines |
| `envs/ccdm` | `requirements/ccdm.txt` | CCDM |
| `envs/frd` | `requirements/frd.txt` | radiomic features for the FRD metric (Python 3.9) |

CCDM and Diff-UNet run from their authors' code, at the commits we used:

```bash
git clone https://github.com/LarsDoorenbos/ccdm-stochastic-segmentation models/baselines/external/ccdm-stochastic-segmentation
git -C models/baselines/external/ccdm-stochastic-segmentation checkout ceb781d
git clone https://github.com/ge-xing/Diff-UNet models/baselines/external/Diff-UNet
git -C models/baselines/external/Diff-UNet checkout 7fcc6fe
```

## Model Weights

The trained weights are not public at this time. Tau2Braak reads them from `weights/`: for fold `k`,
`tau2braak_f<k>.json` (the fold's constants, already in the repository), `anatomy_dfm_f<k>.pt` (the anatomy model) and
`tau_stage_cnn_f<k>.pth` (TauStageCNN). The training and evaluation scripts keep their runs in
`models/mriless_runs/<run>/` and `models/benchmark_runs/<run>/`.
