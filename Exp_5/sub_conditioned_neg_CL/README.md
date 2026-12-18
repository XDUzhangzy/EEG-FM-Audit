# Same-Subject-Negative MoCo Pretraining

This branch implements same-subject-negative MoCo contrastive pretraining using the shared `../backbone/` encoder. The query and momentum-key branches receive views of the same EEG trial. The query view drops channel and time tokens; the key view retains the full input. The current `config/pretrain_moco.yaml` specifies 60 channels, a channel mask ratio of 0.40 and a time mask ratio of 0.15. For 800 samples at patch size 40, the query retains 36 channels and 17 of 20 time patches; the key retains 60 channels and all 20 patches.

Both branches use a 40-sample linear patch projection, channel and temporal embeddings, and the shared six-layer Transformer. The visible encoder tokens are mean-pooled and passed through a projection head for the contrastive loss. During downstream evaluation, only the frozen query encoder is used.

Each subject has a FIFO queue of 64 keys in the current configuration. Valid negatives come from the same subject and exclude unfilled slots and the current sample ID. Temperature is 0.07 and momentum is 0.999.

## Validation and resumption

Validation samples query masks but uses `update_state=False`, leaving the queue and momentum encoder unchanged. Checkpoints store optimizer, scheduler, scaler, per-rank random states and sampler/mask-generator state. Use `--resume-path` to resume at an epoch boundary; distributed resumption requires the same world size. Older checkpoints without `resume_state_by_rank` do not support strict resumption.
