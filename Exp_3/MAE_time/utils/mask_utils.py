from __future__ import annotations

import torch


def build_non_overlapping_span_mask(
    batch_size: int,
    num_channels: int,
    token_length: int,
    mask_ratio: float,
    mask_span: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if token_length <= 0:
        raise ValueError("token_length must be positive")

    # Draw one temporal template per sample; every channel shares it.
    mask = torch.zeros((batch_size, token_length), dtype=torch.bool, device=device)
    target_masked = int(token_length * mask_ratio)
    if target_masked <= 0:
        return mask.unsqueeze(1).expand(-1, num_channels, -1)

    span = max(int(mask_span), 1)
    max_start = max(token_length - span + 1, 1)
    max_non_overlapping_spans = max((token_length + span - 1) // span, 1)
    requested_spans = max((target_masked + span - 1) // span, 1)
    num_spans = min(requested_spans, max_non_overlapping_spans)
    span_lengths = torch.full((num_spans,), span, dtype=torch.long, device=device)
    if num_spans > 0:
        span_lengths[-1] = target_masked - span * (num_spans - 1)
    row_count = batch_size

    scores = torch.rand((row_count, max_start), device=device, generator=generator)
    available = torch.ones((row_count, max_start), dtype=torch.bool, device=device)
    selected_starts = torch.full((row_count, num_spans), -1, dtype=torch.long, device=device)

    start_positions = torch.arange(max_start, device=device, dtype=torch.long)
    neg_inf = torch.tensor(float("-inf"), device=device)

    for span_idx in range(num_spans):
        valid_rows = available.any(dim=1)
        if not valid_rows.any():
            break

        masked_scores = torch.where(available, scores, neg_inf)
        chosen = masked_scores.argmax(dim=1)
        chosen = torch.where(valid_rows, chosen, torch.full_like(chosen, -1))
        selected_starts[:, span_idx] = chosen

        if span > 1:
            chosen_clamped = chosen.clamp_min(0)
            left = (chosen_clamped - (span - 1)).unsqueeze(1)
            right = (chosen_clamped + span).unsqueeze(1)
            overlap = (start_positions.unsqueeze(0) >= left) & (start_positions.unsqueeze(0) < right)
            available = available & ~overlap & valid_rows.unsqueeze(1)
        else:
            chosen_clamped = chosen.clamp_min(0).unsqueeze(1)
            available = available.scatter(1, chosen_clamped, False)
        available = available & valid_rows.unsqueeze(1)

    flat_diff = torch.zeros((row_count, token_length + 1), dtype=torch.int32, device=device)
    valid = selected_starts >= 0
    if valid.any():
        valid_indices = valid.nonzero(as_tuple=False)
        row_indices = valid_indices[:, 0]
        span_indices = valid_indices[:, 1]
        start_indices = selected_starts[valid]
        end_indices = (start_indices + span_lengths[span_indices]).clamp_max(token_length)
        flat_diff.index_put_((row_indices, start_indices), torch.ones_like(start_indices, dtype=torch.int32), accumulate=True)
        flat_diff.index_put_((row_indices, end_indices), -torch.ones_like(end_indices, dtype=torch.int32), accumulate=True)

    flat_mask = flat_diff[:, :-1].cumsum(dim=1) > 0
    return flat_mask.view(batch_size, 1, token_length).expand(-1, num_channels, -1)
