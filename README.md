# EEG Foundation Models: Subject Identity and Task Representations

This repository contains the experiments for *Subject Identity as a Shortcut: Rethinking Self-Supervised Pretraining for EEG Foundation Models*. It audits frozen EEG representations, investigates masking and contrastive pretraining, and evaluates cross-session subject identification. The experiments compare task-label and subject-identity information; they do not by themselves establish the causal mechanisms behind either.

## Experiments

| Directory | Experiment | Purpose |
| --- | --- | --- |
| [Exp_1](Exp_1/) | Released EEG foundation models | Compare frozen BIOT, CBraMod, EEGPT, LaBraM, and REVE with corresponding randomly initialized models. |
| [Exp_2](Exp_2/) | Random-masking MAE | Pretrain masked autoencoders over 15 masking ratios; evaluate frozen encoders and inspect reconstructions. |
| [Exp_3](Exp_3/) | Spatial- and temporal-masking MAE | Compare masking complete channels with masking shared time positions across channels. |
| [Exp_4](Exp_4/) | Euclidean-aligned MAE (EA-MAE) | Train an MAE on raw inputs to reconstruct subject-wise Euclidean-aligned targets. |
| [Exp_5](Exp_5/) | MoCo and same-subject-negative MoCo (SSN-MoCo) | Compare queue-based contrastive pretraining with a subject-conditioned negative queue. |
| [Exp_6](Exp_6/) | Supervised baselines | Train EEGNet, Deep4Net, SPaRCNet, and EEG Conformer end to end from scratch. |

## Documentation

The repository contains dataset preprocessing and the code for all six experiments. The 0.90 random-masking MAE checkpoint is provided for evaluation.

- [Detailed experiment descriptions](ReadMe/ReadMe.md)
- [Evaluation protocol](ReadMe/evaluation.md)
- [Datasets and population decoding](datasets/Data-Description.md)

The paper reports Python 3.12.13 and PyTorch 2.6.0 with CUDA 12.4 on four NVIDIA A800 GPUs (80 GB). Install the Python dependencies with `pip install -r requirements.txt`.

Project code is released under the [MIT License](LICENSE); third-party code, models, weights, and datasets remain subject to their own terms.
