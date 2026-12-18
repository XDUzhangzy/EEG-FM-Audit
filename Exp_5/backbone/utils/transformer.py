"""Shared Transformer and fixed time-position utilities."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def sinusoidal_time_embedding(length: int, dimension: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Exp_2/MAE fixed sinusoidal time encoding with shape [length, dimension]."""
    positions = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, dimension, 2, device=device, dtype=dtype) * (-math.log(10_000.0) / dimension))
    encoding = torch.zeros(length, dimension, device=device, dtype=dtype)
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    encoding[:, 1::2] = torch.cos(positions * frequencies[: encoding[:, 1::2].shape[1]])
    return encoding


class TransformerEncoder(nn.Module):
    """The pre-norm GELU Transformer configuration used by Exp_2/MAE."""

    def __init__(self, *, dim: int, depth: int, heads: int, mlp_ratio: float, dropout: float, checkpoint_activations: bool = False) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.checkpoint_activations = bool(checkpoint_activations)

    def forward(self, x: torch.Tensor, *, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if padding_mask is not None or not (self.training and self.checkpoint_activations):
            return self.encoder(x, src_key_padding_mask=padding_mask)
        for layer in self.encoder.layers:
            x = checkpoint(layer, x, use_reentrant=False)
        return self.encoder.norm(x)
