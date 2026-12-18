# EEG Foundation Models: Subject Identity and Task Representations

This repository contains the experiments for *Subject Identity as a Shortcut: Rethinking Self-Supervised Pretraining for EEG Foundation Models*. It audits frozen EEG representations, investigates masking and contrastive pretraining, and evaluates cross-session subject identification. The experiments compare task-label and subject-identity information; they do not by themselves establish the causal mechanisms behind either.

## Experiments

| Directory | Experiment | Purpose |
| --- | --- | --- |
| `Exp_1/` | Released EEG foundation models | Compare frozen BIOT, CBraMod, EEGPT, LaBraM, and REVE with corresponding randomly initialized models. |
| `Exp_2/` | Random-masking MAE | Pretrain masked autoencoders over 15 masking ratios; evaluate frozen encoders and inspect reconstructions. |
| `Exp_3/` | Spatial- and temporal-masking MAE | Compare masking complete channels with masking shared time positions across channels. |
| `Exp_4/` | Euclidean-aligned MAE (EA-MAE) | Train an MAE on raw inputs to reconstruct subject-wise Euclidean-aligned targets. |
| `Exp_5/` | MoCo and same-subject-negative MoCo (SSN-MoCo) | Compare queue-based contrastive pretraining with a subject-conditioned negative queue. |
| `Exp_6/` | Supervised baselines | Train EEGNet, Deep4Net, SPaRCNet, and EEG Conformer end to end from scratch. |

## Shared data and evaluation

The current downstream benchmarks are BCI-IV-2a, BigP3BCI-StudyF (code name `NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V, and Tsinghua-RSVP. Their population protocols use separate recording sessions or days for training and testing; see [`datasets/Data-Description.md`](../datasets/Data-Description.md) for the exact splits. Kim2025 and PhysioNet-P3 are retained as legacy initial experiments and are excluded from default batch runs.

The four analyses are **linear probing, variance decomposition, t-SNE, and representational similarity analysis (RSA)**. Read [`ReadMe/evaluation.md`](evaluation.md) for the implemented protocol, source splits, settings, and limitations. Representations are extracted with the frozen encoder and a model-specific readout. The LP task and subject classifiers are fitted separately; the geometric analyses are descriptive.

The controlled MAE and MoCo pretraining corpus combines HBN, M3CV, Stieger21, SEED, SEED-VII, TSU-Benchmark, and XDU-RSVP. Preprocessing, paths, manifests, and data access are described under `datasets/` and the corresponding experiment directories. Data and pretrained weights must be available at the paths expected by the code.

## Exp_1: released EEG foundation models

The evaluation uses [Braindecode](https://braindecode.org/) v1.5.0 implementations and released Hugging Face checkpoints for BIOT, CBraMod, EEGPT, LaBraM, and REVE. `Exp_1/models.py` handles each model's checkpoint, input channels, sample rate, and fixed-length readout; model-specific details and weight paths are in [`Exp_1/Exp_1_Readme.md`](../Exp_1/Exp_1_Readme.md). Checkpoint loading matches parameter names and shapes; review the loading logs when reproducing an experiment.

`run_lp_and_random_init.sh` evaluates frozen pretrained and random-initialized counterparts on task labels and subject identity. `run_representation_analysis.sh` runs variance decomposition, t-SNE and RSA for pretrained models; `run_random_init_representation_analysis.sh` runs the analogous analyses for random initialization. `run_lp_statistics.sh` repeats LP over seeds 0–4, skips completed runs, and stores outputs in `Result_Statistics/`.

## Exp_2: MAE with random masking

`Exp_2/MAE/` contains MAE-style pretraining and `Exp_2/evaluation/` contains linear probing, frozen-representation analyses, and reconstruction visualizations. The experiments use the following random masking ratios:

```text
0.10  0.20  0.30  0.40  0.50  0.60  0.70  0.80  0.90
0.95  0.96  0.97  0.98  0.99  0.995
```

Use [`Exp_2/MAE/MASKING_COMPATIBILITY.md`](../Exp_2/MAE/MASKING_COMPATIBILITY.md) and the checkpoint metadata when reconstructing masked signals. Linear probing uses unmasked input and a frozen encoder.

The MAE-style model pretrained with a random masking ratio of **0.90** is provided at [`Exp_2/MAE/checkpoints/ratio_0.9_pretrain/checkpoint_best_epoch_0100.pth`](../Exp_2/MAE/checkpoints/ratio_0.9_pretrain/checkpoint_best_epoch_0100.pth) to enable verification of its cross-session biometric identification performance.

## Exp_3: MAE with structured masking

`MAE_spatial/` and `evaluation_spatial/` implement spatial masking; `MAE_time/` and `evaluation_time/` implement temporal masking. Spatial masking removes selected channels across time; temporal masking applies the same selected time positions across channels. The experiments use the following masking ratios for **each** strategy:

```text
0.50  0.60  0.70  0.80  0.90  0.95
```

Evaluation discovers available checkpoints.

## Exp_4: MAE with Euclidean-aligned targets

`Exp_4/MAE/` fits or loads subject-specific Euclidean-alignment transforms for the pretraining corpus. The model receives raw EEG, while the reconstruction target is the aligned version; the objective is masked reconstruction. `Exp_4/evaluation/` evaluates the frozen encoder as in the other MAE experiments. The paper's principal MAE versus EA-MAE comparison uses 0.90. Subject identifiers are required to construct the pretraining alignment transforms.

## Exp_5: MoCo and SSN-MoCo

`Random_neg_CL_MoCo_007/` implements MoCo with a momentum encoder and a global negative queue. `sub_conditioned_neg_CL/` implements SSN-MoCo, using subject-specific queues so that eligible negatives share the query's subject identity. Corresponding `evaluation_*` directories evaluate the frozen query encoder; `backbone/` contains shared model components. The current configurations specify temperature 0.07 and queue sizes 65,536 for standard MoCo and 64 per subject for SSN-MoCo. Queue size and negative composition therefore both differ; results cannot isolate subject conditioning from negative-set size. The MAE random-initialized encoder from Exp_2 is the shared random baseline used by the evaluation.

## Exp_6: supervised baselines

`Exp_6/` trains EEGNet, Deep4Net, SPaRCNet, and EEG Conformer from random initialization for task or subject classification. The Braindecode models and classification heads are trained end to end with class-weighted cross-entropy and AdamW. Defaults are 300 epochs, learning rate `5e-4`, weight decay `0.01`, and batch size 256 per GPU; the checkpoint with the highest validation balanced accuracy is tested. See [`Exp_6/README.md`](../Exp_6/README.md).

## Entry points and outputs

Run scripts from the relevant experiment directory and check their `--help` where available. Scripts use the server's paths, GPU configuration, manifests, and locally available checkpoints; review these before launching expensive runs. Most experiment outputs are written under `Results/`; multi-seed LP results are written under `Result_Statistics/`. Existing logs and checkpoints may block non-statistics batch runs; the statistics scripts have completion checks. The scripts do not download EEG datasets or all pretrained checkpoints automatically.

```bash
cd Exp_1
bash run_lp_statistics.sh --dry-run
bash run_representation_analysis.sh --model reve --dataset BCI-IV-2a --gpu 0
```

Five-seed scripts assess LP training variability for their configured seeds; they do not automatically repeat pretraining or all representation analyses. Use the experiment-specific configuration and recorded output metadata when reproducing published results.
