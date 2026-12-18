> Dataset scope: The default benchmark uses BCI-IV-2a, BigP3BCI-StudyF (`NEMAR_BigP3BCI`), Giga-SSVEP (`Giga_SSVEP`), SEED-V and Tsinghua-RSVP. Kim2025 and PhysioNet-P3 are legacy initial-experiment datasets, retained for reproducibility but excluded from default batch runs.

# Experiment 5 evaluation

This directory evaluates its branch's outputs/checkpoint_best.pth. The query
encoder is strictly loaded; EMA key encoder, projection head and negative
queues are not used for downstream representation extraction.

Run bash run_all.sh for five current population datasets, subject and task cached LP,
and t-SNE, variance decomposition and representation similarity. Defaults are
CUDA 0, total LP batch 256 and 500 epochs. Options: --gpus 1|2|4, --epochs,
--workers. Outputs are saved under Results/ and existing LP outputs are
protected. Shared data loading, LP and plotting functions come from ../../Exp_1.

Input channels are mapped to the pretrained 60-channel vocabulary. Unsupported
channels are reported and excluded. Actual trial length is retained, and the
output is the mean of all unmasked encoder tokens. No random-init or decoder
reconstruction is run here; Exp_2 supplies the shared random-init baseline.
