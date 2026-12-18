# EEG-FM-Audit

Code for *Subject Identity as a Shortcut: Rethinking Self-Supervised Pretraining for EEG Foundation Models*.

The repository contains dataset preprocessing and the code for all six experiments. The 0.90 random-masking MAE checkpoint is provided for evaluation.

- [Experiment overview](ReadMe/ReadMe.md)
- [Evaluation protocol](ReadMe/evaluation.md)
- [Datasets and population decoding](datasets/Data-Description.md)

The paper reports Python 3.12.13 and PyTorch 2.6.0 with CUDA 12.4 on four NVIDIA A800 GPUs (80 GB). Install the Python dependencies with `pip install -r requirements.txt`.

Project code is released under the [MIT License](LICENSE); third-party code, models, weights, and datasets remain subject to their own terms.
