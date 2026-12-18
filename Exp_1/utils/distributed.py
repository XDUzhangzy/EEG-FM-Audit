from __future__ import annotations
import torch
from torch import nn

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def prepare_model(model: nn.Module, device: torch.device) -> nn.Module:
    """Move a model to the active device and use all visible GPUs when available."""
    model = model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        return nn.DataParallel(model)
    return model

def visible_gpu_count() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0
