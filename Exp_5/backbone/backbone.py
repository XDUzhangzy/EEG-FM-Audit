"""Exp_2/MAE-style Transformer backbone for contrastive EEG pretraining.

The encoder follows the Exp_2 MAE encoder: linear 40-sample patch projection,
learned canonical channel embeddings, fixed sinusoidal time embeddings, and one
six-layer Transformer. The contrastive interface retains physical channel/time
token dropping so the student Transformer sees only visible tokens.
"""
from __future__ import annotations
import torch
import torch.nn as nn

try:
    from .utils.channel_utils import DEFAULT_CHANNEL_LIST, channel_ids_from_names
    from .utils.feature_extractor import LinearPatchFeatureExtractor
    from .utils.transformer import TransformerEncoder, sinusoidal_time_embedding
except ImportError:
    from utils.channel_utils import DEFAULT_CHANNEL_LIST, channel_ids_from_names
    from utils.feature_extractor import LinearPatchFeatureExtractor
    from utils.transformer import TransformerEncoder, sinusoidal_time_embedding

class MultiscaleContrastiveBackbone(nn.Module):
    """Channel-flexible Exp_2/MAE encoder returning a 256-dimensional vector.

    The class name is retained to keep existing MoCo, subject-conditioned, and
    evaluation entry points unchanged.
    """
    def __init__(
        self,
        *,
        patch_size: int = 40,
        embed_dim: int = 256,
        num_channel_types: int = len(DEFAULT_CHANNEL_LIST),
        max_time_patches: int = 50,
        transformer_depth: int = 6,
        transformer_heads: int = 4,
        transformer_mlp_ratio: float = 4.0,
        transformer_dropout: float = 0.05,
        checkpoint_activations: bool = False,
    ) -> None:
        super().__init__()
        if patch_size < 1 or max_time_patches < 1:
            raise ValueError("patch_size and max_time_patches must be positive")
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.max_time_patches = int(max_time_patches)
        self.num_channel_types = int(num_channel_types)
        self.feature_extractor = LinearPatchFeatureExtractor(
            patch_size=self.patch_size, embed_dim=self.embed_dim, dropout=0.0, patch_norm=False
        )
        self.channel_embedding = nn.Embedding(self.num_channel_types, self.embed_dim)
        nn.init.normal_(self.channel_embedding.weight, std=0.02)
        self.register_buffer(
            "time_embedding",
            sinusoidal_time_embedding(self.max_time_patches, self.embed_dim, device=torch.device("cpu"), dtype=torch.float32),
            persistent=False,
        )
        self.main_transformer = TransformerEncoder(
            dim=self.embed_dim, depth=transformer_depth, heads=transformer_heads,
            mlp_ratio=transformer_mlp_ratio, dropout=transformer_dropout,
            checkpoint_activations=checkpoint_activations,
        )

    def _channel_ids(self, x: torch.Tensor, channel_ids: torch.Tensor | None) -> torch.Tensor:
        batch, channels, _ = x.shape
        if channel_ids is None:
            if channels != len(DEFAULT_CHANNEL_LIST):
                raise ValueError("channel_ids are required when C differs from the canonical " + f"{len(DEFAULT_CHANNEL_LIST)}-channel Exp_2 montage")
            channel_ids = torch.arange(channels, device=x.device).unsqueeze(0).expand(batch, -1)
        elif channel_ids.ndim == 1:
            channel_ids = channel_ids.unsqueeze(0).expand(batch, -1)
        if channel_ids.shape != (batch, channels):
            raise ValueError("channel_ids must have shape [C] or [B, C]")
        channel_ids = channel_ids.to(device=x.device, dtype=torch.long)
        if channel_ids.numel() == 0 or channel_ids.min() < 0 or channel_ids.max() >= self.num_channel_types:
            raise ValueError(f"channel_ids must be in [0, {self.num_channel_types - 1}]")
        return channel_ids

    def patch_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return Exp_2 linear patch tokens with shape [B, C, N, 256]."""
        return self.feature_extractor(x)

    def _add_positions(self, x: torch.Tensor, channel_ids: torch.Tensor | None) -> torch.Tensor:
        tokens = self.patch_embeddings(x)
        _, _, patches, _ = tokens.shape
        if patches > self.max_time_patches:
            raise ValueError(f"time patches={patches} exceeds max_time_patches={self.max_time_patches}")
        ids = self._channel_ids(x, channel_ids)
        return tokens + self.channel_embedding(ids).unsqueeze(2) + self.time_embedding[:patches].to(
            device=tokens.device, dtype=tokens.dtype
        ).view(1, 1, patches, self.embed_dim)

    @staticmethod
    def _select_visible_channels(tokens: torch.Tensor, channel_mask: torch.Tensor | None) -> torch.Tensor:
        if channel_mask is None:
            return tokens
        batch, channels, patches, dim = tokens.shape
        if channel_mask.shape != (batch, channels) or channel_mask.dtype is not torch.bool:
            raise ValueError("channel_mask must be bool with shape [B, C]")
        visible_counts = channel_mask.sum(dim=1)
        if visible_counts.min() < 1:
            raise ValueError("every sample must retain at least one electrode")
        if not torch.equal(visible_counts, visible_counts[:1].expand_as(visible_counts)):
            raise ValueError("physical token dropping requires equal visible-channel counts within a batch")
        keep = channel_mask.nonzero(as_tuple=False)[:, 1].reshape(batch, int(visible_counts[0]))
        return tokens.gather(1, keep[:, :, None, None].expand(-1, -1, patches, dim))

    @staticmethod
    def _select_visible_time(tokens: torch.Tensor, time_patch_ids: torch.Tensor | None) -> torch.Tensor:
        if time_patch_ids is None:
            return tokens
        batch, channels, patches, dim = tokens.shape
        if time_patch_ids.ndim != 2 or time_patch_ids.shape[0] != batch:
            raise ValueError("time_patch_ids must have shape [B, visible_patches]")
        ids = time_patch_ids.to(device=tokens.device, dtype=torch.long)
        if ids.numel() == 0 or ids.min() < 0 or ids.max() >= patches:
            raise ValueError("time_patch_ids must index existing temporal patches")
        return tokens.gather(2, ids[:, None, :, None].expand(-1, channels, -1, dim))

    def token_embeddings(
        self,
        x: torch.Tensor,
        *,
        channel_ids: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
        time_patch_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode only visible Exp_2 patch tokens as [B, visible_tokens, 256]."""
        tokens = self._add_positions(x, channel_ids)
        tokens = self._select_visible_channels(tokens, channel_mask)
        tokens = self._select_visible_time(tokens, time_patch_ids)
        batch, channels, patches, dim = tokens.shape
        return self.main_transformer(tokens.reshape(batch, channels * patches, dim))

    def forward(
        self,
        x: torch.Tensor,
        *,
        channel_ids: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
        time_patch_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the mean-pooled visible-token representation [B, 256]."""
        return self.token_embeddings(x, channel_ids=channel_ids, channel_mask=channel_mask, time_patch_ids=time_patch_ids).mean(dim=1)

    def parameter_counts(self) -> dict[str, int]:
        groups = {
            "patch_embedding": list(self.feature_extractor.parameters()),
            "channel_embedding": list(self.channel_embedding.parameters()),
            "main_transformer": list(self.main_transformer.parameters()),
        }
        counts = {name: sum(parameter.numel() for parameter in parameters) for name, parameters in groups.items()}
        counts["total"] = sum(counts.values())
        return counts
