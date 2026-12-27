# Running Tau2Braak on a Tau-PET

```bash
python tau2braak_infer.py --pet tau_pet.nii.gz --out results
```

!!! note
    Running Tau2Braak needs the trained weights, which are not public at this time (see
    [Model Weights](get-started.md#model-weights)).

## Input

One [18F]MK-6240 Tau-PET scan as NIfTI, preprocessed as in Section 4.1 of the paper: 1 mm voxels on a 256^3 grid.
SUV and SUVR both work, since Tau2Braak computes its own SUVR reference in the predicted cerebellar gray matter.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--pet` | required | the Tau-PET NIfTI |
| `--out` | required | the output folder |
| `--fold` | `0` | which cross-validation fold's models to use |
| `--seed` | `1000` | the sampler's random seed |
| `--samples` | `8` | sampled anatomies per scan (and CPU workers for the rule) |
| `--steps` | `6` | discrete flow matching steps per sample |
| `--temp` | `1.5` | the rule rollouts' sampling temperature |
| `--weights` | `weights/` | the folder with `tau2braak_f<fold>.json` and the two checkpoints it names |

## Steps

1. Load the scan and the fold's models.
2. Sample 8 anatomies from the Tau-PET with discrete flow matching, 6 steps each.
3. Compute the SUVR with the reference in the predicted cerebellar gray matter.
4. Stage the scan with TauStageCNN, averaged over the 8 anatomies and their left-right flips, with the stage
   probabilities re-weighted by the ratio of the real to the training-mix stage frequencies.
5. Sample 8 more anatomies at temperature 1.5 for the rule rollouts.
6. Read the expert rule on each of them, one CPU worker per sample.

When all rule rollouts agree, the stage is certified and needs no MRI, and Tau2Braak reports the rollouts' stage.
Otherwise the scan is flagged for MRI and Tau2Braak reports TauStageCNN's stage.

## Outputs

| File | Content |
|---|---|
| `stage.json` | the stage, whether it is certified, each rollout's stage, TauStageCNN's stage and probabilities, the settings and the timings |
| `hotspots.json` | the expert rule's stage on the consensus anatomy and the hotspot volume (ml) in each Braak region |
| `braak_regions.nii.gz` | the Braak regions of the consensus anatomy, at 1 mm |
| `hotspot_regions.nii.gz` | the hotspot voxels the expert rule counted, labeled by Braak region |
| `samples.npz` | the 8 sampled anatomies, at 2 mm |
| `samples_T1.5.npz` | the 8 rollout anatomies, at 2 mm |

The consensus anatomy is the voxel-wise most frequent class over the 8 samples.
