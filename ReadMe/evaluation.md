# Evaluation Protocol

This document describes the current implementation of the shared evaluation code, principally `Exp_1/cached_lp.py`, `Exp_1/evaluate_representations.py`, and `Exp_1/representation_analysis.py`. MAE and contrastive evaluation adapters reuse these functions.

## Data and frozen representations

The default downstream datasets are BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V, and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are retained for legacy analyses. Population manifests and their dataset-specific session/day assignments are documented in [`../datasets/Data-Description.md`](../datasets/Data-Description.md). Inputs are z-scored per trial and channel over time; model-specific channel adaptation and resampling are handled by the adapters.

Exp_1 extracts one fixed-length feature per trial in evaluation mode from pretrained or randomly initialized encoders. Its readout is model-specific: LaBraM uses its CLS token, CBraMod and EEGPT average output features, REVE uses its checkpoint-loaded attention-pooling query, and BIOT returns the model's feature output. In LP the backbone and its readout are frozen. The model-specific readouts are not identical, and REVE's attention pooling is an input-dependent nonlinear aggregation; “linear probe” describes the classifier applied after that readout.

## 1. Linear probing

For each dataset and model, pretrained and randomly initialized counterparts use the same architecture and adapter. The code extracts and caches separate training, validation, and test trial features. Two separate linear heads predict task labels and subject identity under the population protocol. A class-weighted cross-entropy loss uses training-set inverse-frequency weights; AdamW trains the head (`lr=1e-3`, `weight_decay=0.01`, 500 epochs by default). The checkpoint with highest validation balanced accuracy (BA) is evaluated on the test split. BA is mean per-class recall.

The default single-run scripts use seed 42; the separate statistics scripts run seeds 0–4 and retain completed outputs. A seed affects the head and, for random-init comparisons, the encoder initialization. Five-seed results do not imply independent pretraining runs. See `Exp_1/cached_lp.py` and the individual experiment scripts for CLI options, batch sizes, and output paths.

## 2. Variance decomposition

The code uses the union of population train, validation, and test representations, not the t-SNE subsample. Features are L2-normalized per trial by default; this can be disabled with `--no-variance-l2-normalize`. Every subject–task cell has equal total weight, with individual trials weighted by the inverse number of trials in their cell. A complete subject–task crossing is required; missing cells raise an error.

The weighted total squared variation about the grand mean is decomposed into subject, task, subject–task interaction, and within-cell residual components. CSV output records each component's sum of squares and proportion (`pct`), together with diagnostic fields. These are descriptive proportions of the selected representation geometry, not causal or physiological attributions. The derivation is described in [`Embedding-Variance-Partitioning.md`](Embedding-Variance-Partitioning.md).

## 3. t-SNE

For the five current datasets, t-SNE selects trials from the **test split**. It retains at most the first 16 subject IDs and first 16 task IDs before fitting, and samples at most 400 trials per subject–task cell without replacement. Tsinghua-RSVP instead balances selected target trials with eligible non-target trials from the same subject, session and block, with trial-index distance 6–10. The legacy PhysioNet-P3 uses a distance of 3–5; legacy Kim2025 selects from the union of splits. The seed defaults to 0.

The current executable L2-normalizes trial features by default, then uses scikit-learn t-SNE with **cosine distance**, perplexity `min(20, max(1, floor(sqrt(N))), N-1)`, early exaggeration 16, PCA initialization, automatic learning rate, 1,500 iterations, and the selected seed. One fitted embedding is colored separately by task and subject; both plots share the same coordinates. NPZ files record coordinates, selected indices, labels, subjects, and source splits. These visualizations are descriptive, and sampling differs from the all-trial variance and RSA analyses.

## 4. Representational similarity analysis

RSA uses the union of train, validation, and test features. The code L2-normalizes individual embeddings, computes cosine similarities, and aggregates the exact pairwise means by task label and separately by subject. Diagonal cells exclude comparisons of a trial with itself; a group with fewer than two trials has an undefined diagonal entry. Task- and subject-wise matrices are saved with their IDs and displayed with shared color limits. RSA is descriptive and the two matrices need not have the same number of categories.

## Outputs and reproducibility

For Exp_1, LP outputs are saved under `Results/LinearProbe/` and `Results/RandomInit/`. The pretrained analyses use `Results/tSNE/`, `Results/variance_decomposition/`, `Results/representation_similarity/`, and `Results/representation_analysis/`; random-init analyses use the corresponding `randominit_` prefixes. `Result_Statistics/` contains multi-seed LP results. Other experiments use their own evaluation directories and analogous output structures.

For reproducibility, preserve software versions, checkpoint identities, seeds, data manifests and configuration with every result.
