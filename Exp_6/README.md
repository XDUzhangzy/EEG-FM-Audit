# End-to-end supervised EEG baselines

This experiment trains the four Braindecode models EEGNet, Deep4Net, SPARCNet, and EEGConformer from random initialization, including
their native classification heads.
Both subject classification (sub) and task classification (label) use the
population manifests shared with Exp_1 and per-trial per-channel z-scoring.

Run bash run_all.sh from any directory. By default it runs five current multi-session datasets and
four models for both targets, on GPU 0, for 300 epochs with batch 256 per GPU.
Options: --gpus 1|2|4, --epochs, --batch-size and --workers. The effective
global batch is per-process batch multiplied by the number of GPUs. Existing
logs or checkpoints prevent overwriting.

The encoder and classification head are trained jointly using AdamW with a
default learning rate of 0.0005,
training-split inverse-frequency class weights, and validation balanced
accuracy to select a checkpoint. The test set is evaluated once at the end.
Logs and checkpoints are stored in Results/<model>_<dataset>_<target>.log/.pt.

All models use the installed Braindecode constructor defaults, with dataset
channel count, true trial length, 200 Hz sampling rate and output size supplied.
Braindecode Deep4Net automatically reduces kernel/pooling sizes when the input is shorter
than its default minimum. No artificial padding or resampling is applied here.

The default batch is 256 per GPU; use --batch-size to choose another per-GPU
batch. Multi-GPU training uses
DDP and per-rank BatchNorm statistics.

The current datasets are BCI-IV-2a, NEMAR_BigP3BCI (BigP3BCI-StudyF), Giga_SSVEP, SEED-V and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are retained as legacy datasets and can still be selected explicitly. `run_lp_statistics.sh` runs the four baselines with seeds 0-4 and skips completed runs.
