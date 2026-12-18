from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_EXP5_DIR = Path(__file__).resolve().parent.parent
if str(_EXP5_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP5_DIR))
from backbone.backbone import MultiscaleContrastiveBackbone


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def concat_all_gather(x: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return x
    gathered = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, x.contiguous())
    return torch.cat(gathered, dim=0)


class MoCoEEG(nn.Module):
    """MoCo with a token-dropped student/query view and full EMA teacher/key view."""

    def __init__(self, *, queue_size: int = 65536, momentum: float = 0.999, temperature: float = 0.07,
                 projection_dim: int = 128, projection_hidden_dim: int = 128) -> None:
        super().__init__()
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        encoder = MultiscaleContrastiveBackbone()
        self.encoder_q, self.encoder_k = encoder, copy.deepcopy(encoder)
        self.projector_q = ProjectionHead(encoder.embed_dim, projection_hidden_dim, projection_dim)
        self.projector_k = copy.deepcopy(self.projector_q)
        self.momentum, self.temperature = float(momentum), float(temperature)
        for query, key in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            key.data.copy_(query.data); key.requires_grad_(False)
        for query, key in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            key.data.copy_(query.data); key.requires_grad_(False)
        self.register_buffer("queue", F.normalize(torch.randn(projection_dim, queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def train(self, mode: bool = True) -> "MoCoEEG":
        super().train(mode)
        self.encoder_k.eval(); self.projector_k.eval()
        return self

    @torch.no_grad()
    def momentum_update_key_encoder(self) -> None:
        for query, key in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            key.data.mul_(self.momentum).add_(query.data, alpha=1.0 - self.momentum)
        for query, key in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            key.data.mul_(self.momentum).add_(query.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        keys = concat_all_gather(keys)
        batch_size, queue_size = keys.shape[0], self.queue.shape[1]
        if batch_size >= queue_size:
            self.queue.copy_(keys[-queue_size:].T); self.queue_ptr.zero_(); return
        pointer, end = int(self.queue_ptr.item()), int(self.queue_ptr.item()) + batch_size
        if end <= queue_size:
            self.queue[:, pointer:end] = keys.T
        else:
            first = queue_size - pointer
            self.queue[:, pointer:] = keys[:first].T
            self.queue[:, :end - queue_size] = keys[first:].T
        self.queue_ptr[0] = end % queue_size

    def forward(self, query_signal: torch.Tensor, key_signal: torch.Tensor, *, query_channel_mask: torch.Tensor | None = None,
                key_channel_mask: torch.Tensor | None = None, query_channel_ids: torch.Tensor | None = None,
                key_channel_ids: torch.Tensor | None = None, query_time_patch_ids: torch.Tensor | None = None,
                key_time_patch_ids: torch.Tensor | None = None, update_state: bool = True) -> dict[str, torch.Tensor]:
        query_features = self.encoder_q(query_signal, channel_mask=query_channel_mask, channel_ids=query_channel_ids, time_patch_ids=query_time_patch_ids)
        query = F.normalize(self.projector_q(query_features), dim=1)
        with torch.no_grad():
            if update_state:
                self.momentum_update_key_encoder()
            key_features = self.encoder_k(key_signal, channel_mask=key_channel_mask, channel_ids=key_channel_ids, time_patch_ids=key_time_patch_ids)
            key = F.normalize(self.projector_k(key_features), dim=1)
        positive_logits = torch.einsum("nd,nd->n", query, key).unsqueeze(1)
        negative_logits = torch.einsum("nd,dk->nk", query, self.queue.clone().detach())
        logits = torch.cat([positive_logits, negative_logits], dim=1) / self.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)
        if update_state:
            with torch.no_grad():
                self.dequeue_and_enqueue(key)
        return {"loss": loss, "logits": logits.detach(),
                "positive_similarity": positive_logits.detach().mean(),
                "negative_similarity": negative_logits.detach().mean(),
                "queue_ptr": self.queue_ptr.detach().clone()}
