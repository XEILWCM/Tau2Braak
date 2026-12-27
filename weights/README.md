# Weights

The trained weights are not public at this time. For cross-validation fold `k`, `tau2braak_infer.py --fold k` reads
three files from this folder:

| File | Content |
|---|---|
| `tau2braak_f<k>.json` | the fold's constants: the checkpoint names, TauStageCNN's epoch, the stage frequencies of the training mix and of the real training scans, and the SUVR calibration constant |
| `anatomy_dfm_f<k>.pt` | the discrete flow matching anatomy model (not public) |
| `tau_stage_cnn_f<k>.pth` | TauStageCNN (not public) |

The JSON files are here; the two checkpoints go next to them once they are released.
