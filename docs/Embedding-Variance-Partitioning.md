# Subject–Task Variance Decomposition of EEG Representations

This document describes the cell-balanced decomposition implemented in [`../Exp_1/representation_analysis.py`](../Exp_1/representation_analysis.py). The entry point for pretrained models is `../Exp_1/run_representation_analysis.sh`; the random-initialization counterpart is `../Exp_1/run_random_init_representation_analysis.sh`. See [evaluation.md](evaluation.md) for the complete evaluation protocol.

The current downstream benchmarks are BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V, and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are retained for legacy experiments. Variance decomposition uses all trials in the population train, validation, and test splits; t-SNE sampling and negative matching do not apply.

## Purpose and data requirements

For a frozen EEG encoder and a fixed model-specific readout, each trial is represented by a vector $z\in\mathbb{R}^D$. The decomposition measures how much variation in this representation space is associated with:

- subject identity;
- task label;
- the subject–task interaction; and
- residual variation within each subject–task cell.

No task classifier is trained for this analysis. The labels group representations to describe their geometry; the resulting proportions are not causal estimates of physiological sources.

The implemented analysis requires a complete crossing of $S$ subjects and $T$ task labels: every subject must have at least one trial for every task. Missing cells cause an error. The number of trials $n_{st}$ may vary between cells; all available trials are used without downsampling. Session, day, and recording conditions may contribute to these components and are not separately decomposed.

## Representation preprocessing

The encoder produces one fixed-length vector per trial. By default each vector is L2-normalized:

```math
z_{str}\leftarrow \frac{z_{str}}{\max(\lVert z_{str}\rVert_2,10^{-12})}.
```

The analysis uses these vectors directly, without t-SNE. The options `--variance-l2-normalize` and `--no-variance-l2-normalize` control this preprocessing independently of the t-SNE normalization options. The CSV records the setting as `l2_normalized`. L2 normalization removes per-vector magnitude; it does not establish that representations from different models have identical geometry.

## Cell weights and means

For subject $s$, task $t$, and trial $r$, let $n_{st}$ be the number of trials in that cell. Each trial receives weight

```math
w_{str}=\frac{1}{n_{st}},\qquad \sum_{r=1}^{n_{st}}w_{str}=1.
```

Thus, every cell contributes total weight one, regardless of its trial count. The cell mean uses every trial in that cell:

```math
\bar z_{st\cdot}=\frac{1}{n_{st}}\sum_{r=1}^{n_{st}}z_{str}.
```

The grand, subject, and task means give equal weight to cell means:

```math
\bar z_{\cdot\cdot\cdot}=\frac{1}{ST}\sum_{s,t}\bar z_{st\cdot},\quad
\bar z_{s\cdot\cdot}=\frac{1}{T}\sum_t\bar z_{st\cdot},\quad
\bar z_{\cdot t\cdot}=\frac{1}{S}\sum_s\bar z_{st\cdot}.
```

All means are $D$-dimensional vectors. For example, individual weights in a cell with 1,000 trials are 0.001; in a cell with 10 trials they are 0.1. Both cells have total weight one.

## Decomposition

With $\lVert v\rVert_2^2=\sum_{j=1}^{D}v_j^2$, the weighted total sum of squares is

```math
SS_{\mathrm{total}}=\sum_{s,t}\frac{1}{n_{st}}\sum_r
\lVert z_{str}-\bar z_{\cdot\cdot\cdot}\rVert_2^2.
```

The subject and task components are

```math
SS_{\mathrm{subject}}=T\sum_s
\lVert\bar z_{s\cdot\cdot}-\bar z_{\cdot\cdot\cdot}\rVert_2^2,
```

```math
SS_{\mathrm{task}}=S\sum_t
\lVert\bar z_{\cdot t\cdot}-\bar z_{\cdot\cdot\cdot}\rVert_2^2.
```

Define the subject–task interaction for each cell as

```math
\delta_{st}=\bar z_{st\cdot}-\bar z_{s\cdot\cdot}
-\bar z_{\cdot t\cdot}+\bar z_{\cdot\cdot\cdot}.
```

The interaction and within-cell residual components are

```math
SS_{\mathrm{interaction}}=\sum_{s,t}\lVert\delta_{st}\rVert_2^2,
\qquad
SS_{\mathrm{residual}}=\sum_{s,t}\frac{1}{n_{st}}\sum_r
\lVert z_{str}-\bar z_{st\cdot}\rVert_2^2.
```

For this complete-crossing, cell-equal design, the four components sum to the total up to numerical precision:

```math
SS_{\mathrm{total}}=SS_{\mathrm{subject}}+SS_{\mathrm{task}}
+SS_{\mathrm{interaction}}+SS_{\mathrm{residual}}.
```

The subject component describes differences between subject means after averaging over tasks; the task component describes differences between task means after averaging over subjects. The interaction describes deviations from those additive effects, and the residual describes variation among trials in the same cell. A small task proportion does not imply that task information cannot be decoded by another readout or a nonlinear classifier.

## Proportions and diagnostic measures

For each component $k$, the reported proportion and variance are

```math
P_k=\frac{SS_k}{SS_{\mathrm{total}}},\qquad
V_k=\frac{SS_k}{ST}.
```

The four proportions sum to one, and the four component variances sum to $V_{\mathrm{total}}$. The CSV field `pct` stores a fraction from 0 to 1, not a percentage from 0 to 100; the total row has `pct=1`.

The implementation reports the subject–task variance ratio and a degrees-of-freedom-normalized diagnostic:

```math
\mathrm{STVR}=\frac{SS_{\mathrm{subject}}}{SS_{\mathrm{task}}+10^{-8}},
\quad
\mathrm{STVR}_{\mathrm{df}}=\frac{MS_{\mathrm{subject}}}{MS_{\mathrm{task}}+10^{-8}},
```

where

```math
MS_{\mathrm{subject}}=\frac{SS_{\mathrm{subject}}}{\max(S-1,1)},\quad
MS_{\mathrm{task}}=\frac{SS_{\mathrm{task}}}{\max(T-1,1)},\quad
MS_{\mathrm{interaction}}=\frac{SS_{\mathrm{interaction}}}{\max((S-1)(T-1),1)}.
```

STVR compares subject and task components; `stvr_df` is an additional diagnostic that accounts for their different numbers of levels. These are descriptive measures, not significance tests.

## Output and interpretation

Each model–dataset combination produces a CSV with five rows: `total`, `subject`, `task`, `interaction`, and `residual`. Pretrained Exp_1 outputs are stored under `Exp_1/Results/variance_decomposition/<dataset>/<model>.csv`; random-initialization outputs use `randominit_variance_decomposition`. Other experiments use their evaluation output directories.

The fields include model and checkpoint metadata; normalization, metric and weighting settings; trial, subject, task, and cell counts; minimum and maximum cell sizes; and missing-cell count. Each row records `component`, `ss`, `variance`, and `pct`. `mean_square` is populated for subject, task, and interaction; `stvr`, `stvr_df`, and `decomposition_error` appear on the total row. The decomposition error is the absolute difference between total SS and the sum of the four components and should be close to zero.

For example, a subject proportion of 0.41 and task proportion of 0.04 mean that 41% and 4% of the **weighted variation in the analyzed representations** are associated with the respective additive effects. These fractions are not fractions of accuracy, and they do not show that a factor caused the learned signal. Normalization, model readout, sample composition, and unmodeled session effects affect interpretation.

The method does not silently fill missing subject–task cells. For an incomplete design, consider a suitable multivariate model or a separately specified variance-partitioning method, and report its assumptions and limitations. A balanced subsampling analysis can be used as a separate sensitivity analysis; it is not part of this implementation.
