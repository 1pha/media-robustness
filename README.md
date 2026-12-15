# Establishing the robustness metric as a scalable proxy for clinical relevance in medical AI explainability

Code for the paper:

> Daehyun Cho, Sung-Hye You, Bo Kyu Kim, Arim Pak, Christian Wallraven.
> *Establishing the robustness metric as a scalable proxy for clinical relevance in medical AI explainability.*
> Medical Image Analysis 113 (2026) 104159. https://doi.org/10.1016/j.media.2026.104159

The paper evaluates seven computational metrics for explainable AI (XAI) applied to eight post-hoc
attribution methods on structural brain MRI (UK Biobank, ADNI), and compares them against clinical
relevance markers.

## Contents

| Path | What it holds |
| --- | --- |
| `train.py`, `inference.py` | Training and inference entry points (Hydra configs in `config/`) |
| `config/` | Hydra configuration: models, datasets, optimizers, schedulers, sweeps |
| `sage/models/` | 3D model architectures (ResNet, DenseNet, ConvNeXt, Swin, SFCN) |
| `sage/data/` | Dataset loaders |
| `sage/trainer/` | Training loop, callbacks, optimizers, schedulers |
| `sage/xai/` | Attribution methods and XAI evaluation metrics |
| `sage/registration/` | Image registration scripts |
| `RQ/` | Analysis scripts for the paper's research questions (alignment, similarity, statistics, plots) |
| `run.py` | Batch script that runs FastSurfer segmentation |

## Setup

```bash
pip install -r requirements.txt
```

## Data

This repository contains no imaging data. UK Biobank and ADNI data must be requested from the
respective providers:

- UK Biobank: https://www.ukbiobank.ac.uk
- ADNI: https://adni.loni.usc.edu

## Citation

```bibtex
@article{cho2026robustness,
  title   = {Establishing the robustness metric as a scalable proxy for clinical relevance in medical AI explainability},
  author  = {Cho, Daehyun and You, Sung-Hye and Kim, Bo Kyu and Pak, Arim and Wallraven, Christian},
  journal = {Medical Image Analysis},
  volume  = {113},
  pages   = {104159},
  year    = {2026},
  doi     = {10.1016/j.media.2026.104159}
}
```

## License

Released under the MIT License (see `LICENSE`). Some files are derived from third-party projects and keep
their original licenses; see `THIRD_PARTY_NOTICES.md`.

## Acknowledgments

This work was supported by the National Research Foundation of Korea and by Institute of Information &
Communications Technology Planning & Evaluation (IITP) grants funded by the Korea government
(No. RS-2026-25522672, Development of Unified Reasoning Technology Mimicking Human Cognition for
Hierarchical Understanding and Unbounded Problem Solving).
