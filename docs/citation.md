# Citation and Licenses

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

## Licenses

The code is under the [MIT License](https://github.com/XEILWCM/Tau2Braak/blob/main/LICENSE).

| Component | License |
|---|---|
| `models/baselines/synthseg/pix2pix3d.py`, adapted from [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) | BSD, notice in [THIRD_PARTY_NOTICES.md](https://github.com/XEILWCM/Tau2Braak/blob/main/THIRD_PARTY_NOTICES.md) |
| [CCDM](https://github.com/LarsDoorenbos/ccdm-stochastic-segmentation), run from its own repository | MIT |
| [Diff-UNet](https://github.com/ge-xing/Diff-UNet), run from its own repository | Apache-2.0 |
| FreeSurfer 8.2.0 (SynthSeg, SynthMorph) and the Python packages in `requirements/` | their own licenses |

The ADNI and NACC data are not part of this repository; their data use agreements govern any use of them.
