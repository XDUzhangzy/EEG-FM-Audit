from __future__ import annotations

import torch
import torch.nn as nn


class LinearPatchFeatureExtractor(nn.Module):
    def __init__(
        self,
        *,
        patch_size: int,
        embed_dim: int,
        dropout: float = 0.0,
        patch_norm: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.patch_norm = bool(patch_norm)
        self.proj = nn.Linear(self.patch_size, self.embed_dim)
        self.dropout = nn.Dropout(float(dropout))

        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x shape [B, C, T], got {tuple(x.shape)}")
        batch, channels, time_steps = x.shape
        if time_steps % self.patch_size != 0:
            raise ValueError(
                f"Input time length must be divisible by patch_size, got {time_steps} and {self.patch_size}"
            )
        num_patches = time_steps // self.patch_size
        return x.reshape(batch, channels, num_patches, self.patch_size)

    def project_patches(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.ndim != 4:
            raise ValueError(f"Expected patches shape [B, C, T, P], got {tuple(patches.shape)}")
        if patches.shape[-1] != self.patch_size:
            raise ValueError(f"Expected patch_size={self.patch_size}, got {patches.shape[-1]}")
        if self.patch_norm:
            patches = torch.layer_norm(patches, (self.patch_size,))
        return self.dropout(self.proj(patches))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patchify(x)
        return self.project_patches(patches)
