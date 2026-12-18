# EA-MAE: checkpoint masks

The current configuration uses `mask_strategy: random`, masking `floor(C * T * ratio)` channel-time tokens per example globally. An explicit `random` strategy ignores `mask_span`. The `span` strategy samples non-overlapping temporal spans independently per channel. During pretraining, the input is the raw signal and the reconstruction target is subject-wise Euclidean-aligned.

Use the saved checkpoint configuration with the branch's `utils/checkpoint_masking.py`:

```python
from utils.checkpoint_masking import checkpoint_masking_config, build_mask
masking = checkpoint_masking_config(checkpoint)
mask = build_mask(batch_size, num_channels, token_length, device=device, **masking)
```

An explicit `model.mask_strategy` takes precedence. If it is absent, the helper chooses `span` when `model.mask_span` is present and `random` otherwise. The correct helper must be imported from the corresponding experiment branch. Frozen-encoder linear probing uses unmasked downstream input.
