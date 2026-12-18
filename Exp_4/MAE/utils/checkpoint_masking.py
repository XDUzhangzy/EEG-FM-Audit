from typing import Mapping
import torch

SPAN = "span"
RANDOM = "random"

def resolve_mask_strategy(model_cfg: Mapping[str, object]) -> str:
    strategy = model_cfg.get("mask_strategy")
    if strategy is None:
        return SPAN if "mask_span" in model_cfg else RANDOM
    strategy = str(strategy).lower()
    if strategy not in {SPAN, RANDOM}:
        raise ValueError(f"Unsupported mask_strategy={strategy!r}")
    return strategy

def checkpoint_masking_config(checkpoint: Mapping[str, object]):
    config = checkpoint.get("config")
    if not isinstance(config, Mapping) or not isinstance(config.get("model"), Mapping):
        raise ValueError("Checkpoint has no saved config.model; cannot infer masking safely")
    model_cfg = config["model"]
    strategy = resolve_mask_strategy(model_cfg)
    result = {"mask_ratio": float(model_cfg["mask_ratio"]), "mask_strategy": strategy}
    if strategy == SPAN:
        result["mask_span"] = int(model_cfg.get("mask_span", 1))
    return result

def build_random_mask(batch_size, num_channels, token_length, mask_ratio, device, generator=None):
    if token_length <= 0:
        raise ValueError("token_length must be positive")
    total_tokens = num_channels * token_length
    target_masked = int(total_tokens * mask_ratio)
    mask = torch.zeros((batch_size, total_tokens), dtype=torch.bool, device=device)
    if target_masked <= 0:
        return mask.view(batch_size, num_channels, token_length)
    if target_masked >= total_tokens:
        return torch.ones_like(mask).view(batch_size, num_channels, token_length)
    scores = torch.rand((batch_size, total_tokens), device=device, generator=generator)
    mask.scatter_(1, scores.topk(target_masked, dim=1, largest=False).indices, True)
    return mask.view(batch_size, num_channels, token_length)

def build_mask(batch_size, num_channels, token_length, mask_ratio, mask_strategy, device, mask_span=1, generator=None):
    if mask_strategy == RANDOM:
        return build_random_mask(batch_size, num_channels, token_length, mask_ratio, device, generator)
    if mask_strategy == SPAN:
        from utils.mask_utils import build_non_overlapping_span_mask
        return build_non_overlapping_span_mask(batch_size, num_channels, token_length, mask_ratio, mask_span, device, generator)
    raise ValueError(f"Unsupported mask_strategy={mask_strategy!r}")
