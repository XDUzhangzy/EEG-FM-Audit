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


class SubjectQueueInfoNCE(nn.Module):
    """EMA contrastive model with one FIFO key queue for each subject."""

    def __init__(self, num_subjects: int, queue_size: int = 64, momentum: float = 0.999,
                 temperature: float = 0.07, projection_dim: int = 128, projection_hidden_dim: int = 128) -> None:
        super().__init__()
        if num_subjects < 1 or queue_size < 1:
            raise ValueError("num_subjects and queue_size must be positive")
        encoder = MultiscaleContrastiveBackbone()
        self.encoder_q, self.encoder_k = encoder, copy.deepcopy(encoder)
        self.head_q = ProjectionHead(encoder.embed_dim, projection_hidden_dim, projection_dim)
        self.head_k = copy.deepcopy(self.head_q)
        self.momentum, self.temperature = float(momentum), float(temperature)
        pairs = list(zip(self.encoder_q.parameters(), self.encoder_k.parameters())) + list(zip(self.head_q.parameters(), self.head_k.parameters()))
        for query, key in pairs:
            key.data.copy_(query.data); key.requires_grad_(False)
        self.register_buffer("queue", F.normalize(torch.randn(num_subjects, queue_size, projection_dim), dim=2))
        self.register_buffer("queue_sample_ids", torch.full((num_subjects, queue_size), -1, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(num_subjects, dtype=torch.long))

    def train(self, mode: bool = True) -> "SubjectQueueInfoNCE":
        super().train(mode)
        self.encoder_k.eval(); self.head_k.eval()
        return self

    def encode_query(self, signal: torch.Tensor, channel_mask: torch.Tensor | None = None, channel_ids: torch.Tensor | None = None, time_patch_ids: torch.Tensor | None = None) -> torch.Tensor:
        return F.normalize(self.head_q(self.encoder_q(signal, channel_mask=channel_mask, channel_ids=channel_ids, time_patch_ids=time_patch_ids)), dim=1)

    @torch.no_grad()
    def encode_key(self, signal: torch.Tensor, channel_mask: torch.Tensor | None = None, channel_ids: torch.Tensor | None = None, time_patch_ids: torch.Tensor | None = None) -> torch.Tensor:
        return F.normalize(self.head_k(self.encoder_k(signal, channel_mask=channel_mask, channel_ids=channel_ids, time_patch_ids=time_patch_ids)), dim=1)

    @torch.no_grad()
    def momentum_update_key_encoder(self) -> None:
        pairs = list(zip(self.encoder_q.parameters(), self.encoder_k.parameters())) + list(zip(self.head_q.parameters(), self.head_k.parameters()))
        for query, key in pairs:
            key.data.mul_(self.momentum).add_(query.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def enqueue(self, keys: torch.Tensor, subjects: torch.Tensor, sample_ids: torch.Tensor) -> None:
        """Append globally gathered keys to their subject-specific FIFO queues.

        The operation preserves the gathered rank/order semantics of the former
        per-sample loop, including batches with repeated subjects, while keeping
        all indexing and writes on the GPU.
        """
        keys = concat_all_gather(keys)
        subjects = concat_all_gather(subjects).to(device=keys.device, dtype=torch.long)
        sample_ids = concat_all_gather(sample_ids).to(device=keys.device, dtype=torch.long)
        if keys.shape[0] == 0:
            return

        queue_size = self.queue.shape[1]
        batch_size = subjects.numel()
        if keys.shape[0] != batch_size or sample_ids.numel() != batch_size:
            raise ValueError("keys, subjects, and sample_ids must have the same length")
        # Sort by (subject, original gathered position), preserving FIFO order
        # for repeated subjects without any CPU scalar work.
        original_order = torch.arange(batch_size, device=keys.device, dtype=torch.long)
        order = torch.argsort(subjects * batch_size + original_order)
        sorted_subjects = subjects[order]
        sorted_keys = keys[order]
        sorted_sample_ids = sample_ids[order]

        sorted_index = torch.arange(batch_size, device=keys.device)
        group_start = torch.ones(batch_size, dtype=torch.bool, device=keys.device)
        group_start[1:] = sorted_subjects[1:] != sorted_subjects[:-1]
        start_index = torch.where(group_start, sorted_index, torch.zeros_like(sorted_index))
        within_subject_rank = sorted_index - torch.cummax(start_index, dim=0).values

        counts = torch.bincount(subjects, minlength=self.queue.shape[0])
        subject_counts = counts[sorted_subjects]
        write_positions = (
            self.queue_ptr[sorted_subjects] + within_subject_rank
        ) % queue_size

        # If one subject contributes more than one full queue in this global
        # batch, FIFO semantics retain only its final queue_size keys.
        keep = within_subject_rank >= (subject_counts - queue_size)
        self.queue[sorted_subjects[keep], write_positions[keep]] = sorted_keys[keep]
        self.queue_sample_ids[sorted_subjects[keep], write_positions[keep]] = sorted_sample_ids[keep]

        active_subjects = counts.nonzero(as_tuple=False).flatten()
        self.queue_ptr[active_subjects] = (
            self.queue_ptr[active_subjects] + counts[active_subjects]
        ) % queue_size

    def forward(self, query_signal: torch.Tensor, key_signal: torch.Tensor, subjects: torch.Tensor, sample_ids: torch.Tensor,
                *, query_channel_mask: torch.Tensor | None = None, key_channel_mask: torch.Tensor | None = None,
                query_channel_ids: torch.Tensor | None = None, key_channel_ids: torch.Tensor | None = None,
                query_time_patch_ids: torch.Tensor | None = None, key_time_patch_ids: torch.Tensor | None = None, update_state: bool = True) -> dict[str, torch.Tensor]:
        query = self.encode_query(query_signal, query_channel_mask, query_channel_ids, query_time_patch_ids)
        with torch.no_grad():
            if update_state:
                self.momentum_update_key_encoder()
            key = self.encode_key(key_signal, key_channel_mask, key_channel_ids, key_time_patch_ids)
        bank, bank_sample_ids = self.queue[subjects].clone().detach(), self.queue_sample_ids[subjects].clone()
        negative_logits = torch.einsum("bd,bkd->bk", query, bank)
        valid_negative = (bank_sample_ids >= 0) & (bank_sample_ids != sample_ids[:, None])
        negative_logits = negative_logits.masked_fill(~valid_negative, float("-inf"))
        positive_logits = (query * key).sum(dim=1, keepdim=True)
        logits = torch.cat((positive_logits, negative_logits), dim=1) / self.temperature
        labels = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
        loss = F.cross_entropy(logits, labels)
        if update_state:
            with torch.no_grad():
                self.enqueue(key, subjects, sample_ids)
        negative_similarity = (
            negative_logits.masked_fill(~valid_negative, 0.0).sum()
            / valid_negative.sum().clamp_min(1)
        )
        return {"loss": loss, "positive_similarity": positive_logits.detach().mean(),
                "negative_similarity": negative_similarity.detach(),
                "valid_negatives": valid_negative.sum(dim=1).float().mean(),
                "queue_fill": (self.queue_sample_ids >= 0).float().mean()}
