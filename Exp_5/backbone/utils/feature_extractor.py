"""Exp_2/MAE linear EEG patch feature extractor."""
from __future__ import annotations
import torch
import torch.nn as nn

class LinearPatchFeatureExtractor(nn.Module):
    """Exact encoder-side patch extractor used by Exp_2/MAE."""
    def __init__(self, *, patch_size: int, embed_dim: int, dropout: float = 0.0, patch_norm: bool = False) -> None:
        super().__init__()
        self.patch_size, self.embed_dim, self.patch_norm = int(patch_size), int(embed_dim), bool(patch_norm)
        self.proj = nn.Linear(self.patch_size, self.embed_dim)
        self.dropout = nn.Dropout(float(dropout))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x shape [B, C, T], got {tuple(x.shape)}")
        batch, channels, time_steps = x.shape
        if time_steps % self.patch_size != 0:
            raise ValueError("Exp_2 patch embedding requires T divisible by patch_size; " + f"got T={time_steps}, patch_size={self.patch_size}")
        return x.reshape(batch, channels, time_steps // self.patch_size, self.patch_size)

    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.ndim != 4:
            raise ValueError(f"Expected patches shape [B, C, N, P], got {tuple(patches.shape)}")
        if patches.shape[-1] != self.patch_size:
            raise ValueError(f"Expected patch_size={self.patch_size}, got {patches.shape[-1]}")
        if self.patch_norm:
            patches = torch.layer_norm(patches, (self.patch_size,))
        return self.dropout(self.proj(patches))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project_patches(self.patchify(x))
