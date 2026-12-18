from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class TransformerEncoder(nn.Module):
    """Thin configuration wrapper around PyTorch's pre-norm Transformer encoder."""

    def __init__(
        self, *, dim: int, depth: int, heads: int, mlp_ratio: float, dropout: float,
        checkpoint_activations: bool,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            norm=nn.LayerNorm(dim),
            enable_nested_tensor=False,
        )
        self.checkpoint_activations = bool(checkpoint_activations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (self.training and self.checkpoint_activations):
            return self.encoder(x)
        for layer in self.encoder.layers:
            x = checkpoint(layer, x, use_reentrant=False)
        return self.encoder.norm(x)
