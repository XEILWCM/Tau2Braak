# Tau2Braak

**MRI-Free Tau-PET Braak Staging via Discrete Flow Matching for Alzheimer's Disease**

Saurav Dosi, Wanbin Tan, Hassan Rivaz, Gloria Chiang, Amir H. Goldan

[Paper](https://arxiv.org/abs/2612.38638){ .md-button .md-button--primary }
[Project Page](https://xeilwcm.github.io/Tau2Braak/){ .md-button }
[Code](https://github.com/XEILWCM/Tau2Braak){ .md-button }

Tau2Braak stages a single [18F]MK-6240 Tau-PET scan from Braak 0 to VI, with no MRI.

## How It Works

Braak staging reads tau in each subject's own brain regions, so today it needs a second scan, an MRI. Tau2Braak
samples those regions from the Tau-PET itself, stages the scan with one ordinal network, and certifies the stage when
the expert rule agrees on every sample. The paper has three contributions:

1. **MRI-Free Braak Staging.** Discrete flow matching samples plausible Braak anatomies from PET alone, and one
   ordinal network, TauStageCNN, averages its prediction over them.
2. **Generative Anatomy with Rule Rollouts.** Reading the expert rule on every sample certifies the stage when these
   rule rollouts agree and flags the rest for MRI.
3. **Labeled Synthetic Tau-PET Generation (SynTauGen).** Synthetic scans, labeled by the expert rule, balance and
   expand the training set.

## What Is Here

| Page | Content |
|---|---|
| [Get Started](get-started.md) | installation, environments and model weights |
| [Running Tau2Braak](running.md) | staging one Tau-PET scan |
| [Evaluation](evaluation.md) | the cross-validation and every baseline |
| [Data](data.md) | the input and the data layout the scripts expect |
| [Training](training.md) | SynTauGen, the anatomy model and TauStageCNN |
| [Code Map](code-map.md) | what each file does |
| [Citation and Licenses](citation.md) | BibTeX and licenses |

!!! note "Weights and Data"
    The trained weights are not public at this time. This repository contains no images and no participant data.
