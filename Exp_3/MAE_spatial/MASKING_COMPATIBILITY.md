# Spatial-masking MAE: checkpoint masks

The spatial configuration uses `mask_strategy: channel`: it samples `floor(C * ratio)` channels per example and masks every time token in each selected channel. This branch also implements `random` and `span` temporal masks shared across channels; choose the strategy from the saved configuration rather than inferring it from the ratio.

Use the saved checkpoint configuration with the branch's `utils/checkpoint_masking.py`:

```python
from utils.checkpoint_masking import checkpoint_masking_config, build_mask
masking = checkpoint_masking_config(checkpoint)
mask = build_mask(batch_size, num_channels, token_length, device=device, **masking)
```

An explicit `model.mask_strategy` takes precedence. If it is absent, the helper chooses `span` when `model.mask_span` is present and `random` otherwise. The correct helper must be imported from the corresponding experiment branch. Frozen-encoder linear probing uses unmasked downstream input.
