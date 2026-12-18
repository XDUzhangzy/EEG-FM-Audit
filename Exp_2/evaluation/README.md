> Dataset scope: The default benchmark uses BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are legacy initial-experiment datasets, retained for reproducibility but excluded from default batch runs.

# Experiment 2 evaluation

The MAE model and available checkpoints are read from ../MAE. The evaluation code
uses the population datasets and shared cached-probe and analysis functions
from ../../Exp_1.

Run bash run_all.sh to evaluate the five current datasets, available checkpoints and one
seed-42 random initialization. The released checkpoint uses a 0.90 masking ratio.
Each condition runs subject and task LP and
representation analysis. The defaults are 500 epochs, one GPU (CUDA 0)
and total LP batch 256. Options: --gpus 1|2|4, --epochs, --workers.

Run bash run_reconstruction.sh independently for reconstruction on the five current
downstream test splits and five pretraining datasets. It defaults to GPU 0;
set GPU=2 to select GPU 2. Pass --count to change the number of samples and
--pretrain-root to set the pretraining-data root.

All outputs are saved under Results. Existing LP logs or checkpoints stop
the batch run, consistent with Exp_1. LP checkpoints save the linear head
only; reproducing a random encoder requires the same model configuration and
seed. Each trial uses its actual length, and unsupported MAE vocabulary
channels are logged and excluded before tokenization.
