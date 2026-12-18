> Dataset scope: The default benchmark uses BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are legacy initial-experiment datasets, retained for reproducibility but excluded from default batch runs.

# Experiment 1

Five frozen EEG foundation models (BIOT, EEGPT, LaBraM, CBraMod, REVE) are
evaluated on task-label decoding, subject identification and representation geometry.
Inputs use the five current population manifests under `../datasets/manifests/population`.
Each EEG trial is z-scored per channel at loading time; source tar files are unchanged.

## Shell Entrypoints

The main shell entrypoints are:

| Entrypoint | Purpose |
| --- | --- |
| `run_lp_and_random_init.sh` | Pretrained and random-initialized frozen-backbone LP, both label/sub targets |
| `run_representation_analysis.sh` | Variance decomposition, RSA/representation similarity, and t-SNE |
| `run_random_init_representation_analysis.sh` | The same representation analyses on randomly initialized backbones |

The first script runs 5 models x 5 datasets x 2 targets x 2 initializations = 100
experiments sequentially. "Together" means one command schedules both conditions,
not that independent training jobs compete concurrently on the same GPU.

```bash
cd Exp_1
bash run_lp_and_random_init.sh --gpus 2 --epochs 500
bash run_representation_analysis.sh --gpu 0
bash run_representation_analysis.sh --model eegpt --dataset Giga_SSVEP --gpu 0
bash run_random_init_representation_analysis.sh --model eegpt --dataset Giga_SSVEP --gpu 0
```

The LP launcher supports `--gpus 1|2|4`, `--epochs`, `--batch-size`, `--workers`.
Its GPU selection is `0` for one GPU, `2,3` for two, and `0,1,2,3` for four;
adjust the script if your machine uses different device indices.
The analysis launcher supports `--model`, `--dataset`, `--gpu`, `--batch-size`,
`--workers`, `--l2-normalize`/`--no-l2-normalize` and independent
`--variance-l2-normalize`/`--no-variance-l2-normalize` switches.
Both launchers accept `PYTHON_BIN` and work from any current directory.
The random analysis launcher accepts `--model-seed` (default 42); its t-SNE
sampling and optimization seed remains 0, matching the pretrained analysis.

## Cached LP

`cached_lp.py` runs the frozen encoder once over train/val/test in eval/inference
mode, caching feature/label/subject tensors in CPU RAM. Subsequent epochs optimize
only the external linear head. Caches are per process, not persistent disk caches;
changing the target or initialization in another run extracts features again.
Pretrained and random encoder results are isolated. Random initialization is seeded.
Training uses AdamW, training-only inverse-frequency class weights, validation BA
checkpoint selection and final test evaluation. CUDA OOM retries halve batch size.
Existing LP logs/checkpoints are not overwritten.

`run_experiment.py --training-mode LP` uses this same cache. FT remains available
through `--training-mode FT`; `run_native_head.py` retains the optional online
model-native-head baseline. `run_random_init.py` uses the shared cached pipeline.
Subject IDs are mapped in natural numeric order, consistent with manifests.

## Representation Analysis

The protocol is documented in `../ReadMe/evaluation.md`. `evaluate_representations.py` extracts all population train+val+test
representations once per model/dataset and initialization using `BackboneAdapter.forward`.
There is no downstream classifier training or t-SNE reduction before statistics.

### Variance Decomposition

All trials contribute. Each subject x task cell has equal total weight; each trial
has weight 1 / cell_size. A complete subject x task crossing is required.
Total SS decomposes into subject, task, interaction and residual SS. CSVs have five
rows: total, subject, task, interaction, residual. They record SS, variance (SS/ST),
proportions in [0,1], STVR, degree-of-freedom diagnostics and decomposition error.
L2 normalization is enabled by default, independent from the t-SNE switch.
This is representation geometry auditing, not a causal physiological decomposition.

### RSA / Representation Similarity

Computes task and subject group-mean cosine similarity matrices.
All trials contribute after L2 normalization; self-pairs are excluded on diagonals.
Group sums compute exact pair means without constructing an N x N trial matrix.
Two heatmaps share a raw-cosine color range, rounded to 0.05 increments.
Numeric matrices and category IDs are also saved as NPZ for inspection.

### t-SNE

Choose source splits, retain the first 16 naturally
indexed subjects and first 16 sorted task labels, and then sample each cell.
t-SNE is fitted ONLY on that selected subset, not on a full embedding followed by
display filtering. Both plots use all fitted points, with only coloring changed.
Giga therefore fits 16 subjects and all 12 task labels. NPZ stores the selected
source indices; `display_rows` spans the complete fitted subset.
No separate `subject_first16` plot is generated by the default analysis.
The retained trial sampling rules are:

- Kim2025 uses train+val+test; every other dataset uses test only.
  Each subject x task cell samples at most 400 trials uniformly without replacement.
  Smaller cells retain all available trials from the selected source.
- Each subject x task cell retains at most 400 trials with seed 0; no replacement.
- RSVP uses same-subject/session/block negatives 6-10 trial indices from a selected
  positive; PhysioNet-P3 uses 3-5. Positives are selected from test only
  and matched to the same number of eligible negatives, without replacement.
- Giga and NEMAR use the generic per-cell cap; no new negative-distance rule is invented.

The t-SNE implementation uses cosine distance, perplexity min(20,max(1,floor(sqrt(N))),N-1),
early exaggeration 16, PCA initialization, automatic learning rate, 1500 iterations
and seed 0. Its L2 normalization switch is enabled by default.
Plots use a 9 x 7 inch canvas, margins .07/.99/.07/.99, 5% coordinate padding,
the original user-specified 40-color palette in utils/colors.py, and alpha=0.75,
no title or axis labels, and 600 DPI. Task and subject plots share one embedding.
Indices, labels, subject IDs, source split names and 2D coordinates are saved as NPZ.

## Results

```text
Results/
  LinearProbe/<model>_<dataset>_<target>.log|pt
  RandomInit/<model>_<dataset>_<target>.log|pt
  FineTune/<model>_<dataset>_<target>.log|pt
  NativeHeadLP/<model>_<dataset>_<target>.log|pt
  tSNE/<dataset>/<model>_task.png
  tSNE/<dataset>/<model>_subject.png
  tSNE/<dataset>/<model>_embedding.npz
  variance_decomposition/<dataset>/<model>.csv
  representation_similarity/<dataset>/<model>.png|npz
  representation_analysis/<dataset>/<model>.json
  randominit_tSNE/<dataset>/<model>_task.png|<model>_subject.png|<model>_embedding.npz
  randominit_variance_decomposition/<dataset>/<model>.csv
  randominit_representation_similarity/<dataset>/<model>.png|npz
  randominit_representation_analysis/<dataset>/<model>.json
```

The analysis JSON records checkpoint/readout, source splits, subject mapping,
task names, normalization switches and seed. Existing old result artifacts are retained.

## Data And Adaptation

| Dataset | Subjects | Samples | Saved EEG channels | Seconds | Classes |
| --- | ---: | ---: | ---: | ---: | ---: |
| BCI-IV-2a | 9 | 5,184 | 22 | 4 | 4 |
| NEMAR_BigP3BCI | 10 | 153,202 | 16 | 1 | 2 |
| Giga_SSVEP | 30 | 14,400 | 33 | 4 | 12 |
| SEED-V | 16 | 29,168 | 62 | 4 | 5 |
| Tsinghua-RSVP | 14 | 117,600 | 62 | 1 | 2 |
| Kim2025 (Legacy) | 40 | 9,600 | 31 | 5 | 40 |
| PhysioNet-P3 (Legacy) | 12 | 28,463 | 64 | 2 | 2 |

Kim2025 is the retained 0.3-89 Hz version. Model adaptations remain in models.py:
EEGPT resamples 200->250 Hz and uses named channels; LaBraM interpolates to its
128-channel layout; CBraMod keeps its adaptive channel layout; REVE uses position-bank
channels and 3D positions; BIOT interpolates standard scalp channels to its 18-channel
TCP montage. Trial duration and each model's existing representation readout are preserved.

Before evaluation, generate the population manifests as described in
[`../datasets/Data-Description.md`](../datasets/Data-Description.md). Pretrained
weights must be placed at the paths listed in `MODEL_PATHS` in `models.py` under
`../Well_Known_FM_Models/`; obtain each checkpoint under its original terms.
Plots use an installed Times New Roman font when available and otherwise use
Matplotlib's DejaVu Serif font.
