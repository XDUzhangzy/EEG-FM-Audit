from __future__ import annotations

import torch


class StudentChannelTimeTokenMask:
    "Sample random spatial and temporal token masks for the student branch."

    def __init__(self, *, num_channels: int, channel_mask_ratio: float,
                 time_mask_ratio: float, patch_size: int,
                 generator: torch.Generator | None = None) -> None:
        self.num_channels = int(num_channels)
        self.channel_mask_ratio = float(channel_mask_ratio)
        self.time_mask_ratio = float(time_mask_ratio)
        self.patch_size = int(patch_size)
        self.generator = generator
        if self.num_channels < 2:
            raise ValueError("num_channels must be at least 2")
        if not 0.0 < self.channel_mask_ratio < 1.0:
            raise ValueError("channel_mask_ratio must be in (0, 1)")
        if not 0.0 <= self.time_mask_ratio < 1.0:
            raise ValueError("time_mask_ratio must be in [0, 1)")
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")

    def _counts(self, steps: int) -> tuple[int, int, int]:
        dropped_channels = min(max(int(round(self.num_channels * self.channel_mask_ratio)), 1), self.num_channels - 1)
        total_patches = (steps + self.patch_size - 1) // self.patch_size
        dropped_patches = min(int(round(total_patches * self.time_mask_ratio)), total_patches - 1)
        return dropped_channels, total_patches, dropped_patches

    def __call__(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        "Training masks use the rank-specific generator."
        if signal.ndim != 3 or signal.shape[1] != self.num_channels:
            raise ValueError(f"Expected [B, {self.num_channels}, T], got {tuple(signal.shape)}")
        batch, _, steps = signal.shape
        dropped_channels, total_patches, dropped_patches = self._counts(steps)

        channel_order = torch.rand(batch, self.num_channels, device=signal.device, generator=self.generator).argsort(dim=1)
        channel_mask = torch.ones(batch, self.num_channels, dtype=torch.bool, device=signal.device)
        channel_mask.scatter_(1, channel_order[:, :dropped_channels], False)

        patch_ids = torch.arange(total_patches, device=signal.device).expand(batch, -1)
        if dropped_patches == 0:
            return channel_mask, patch_ids
        time_order = torch.rand(batch, total_patches, device=signal.device, generator=self.generator).argsort(dim=1)
        dropped = torch.zeros(batch, total_patches, dtype=torch.bool, device=signal.device)
        dropped.scatter_(1, time_order[:, :dropped_patches], True)
        return channel_mask, patch_ids[~dropped].reshape(batch, total_patches - dropped_patches)


