# Random-masking MAE: checkpoint masks

`random` samples `floor(C * T * ratio)` channel-time tokens per example globally. `span` samples non-overlapping spans independently per channel; with span length one, each channel masks `floor(T * ratio)` time tokens. The saved `mask_strategy` and `mask_span` determine which implementation is used. The default is `mask_strategy: random`; `mask_span` does not affect this strategy. Checkpoint configurations determine reconstruction masks.

Use the saved checkpoint configuration with the branch's `utils/checkpoint_masking.py`:

```python
from utils.checkpoint_masking import checkpoint_masking_config, build_mask
masking = checkpoint_masking_config(checkpoint)
mask = build_mask(batch_size, num_channels, token_length, device=device, **masking)
```

An explicit `model.mask_strategy` takes precedence. If it is absent, the helper chooses `span` when `model.mask_span` is present and `random` otherwise. The correct helper must be imported from the corresponding experiment branch. Frozen-encoder linear probing uses unmasked downstream input.
