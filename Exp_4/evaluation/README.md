> Dataset scope: The default benchmark uses BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are legacy initial-experiment datasets, retained for reproducibility but excluded from default batch runs.

# Experiment 4 evaluation

This directory evaluates the EA-target MAE in ../MAE using the same population
manifests, per-trial channel z-score, cached LP and representation analyses as
Exp_2. The pretrained encoder consumes the original preprocessed signal; no EA
is applied to downstream input. The pretraining decoder targets subject-wise EA.

Run bash run_all.sh for five current datasets, all discovered mask ratios and one
seed-42 random initialization per dataset. Each runs subject and task LP and
the three representation analyses. Defaults: CUDA 0, LP batch 256, 500 epochs.
Options: --gpus 1|2|4, --epochs, --workers. Existing LP outputs stop the run.

Results are written to Results/ under this directory. As in Exp_2, the code
imports shared dataloader, trainer, metrics, plotting and font from ../../Exp_1.
