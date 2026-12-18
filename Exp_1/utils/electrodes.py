"""Electrode naming, scalp-channel filtering, and model-specific name alignment."""

from __future__ import annotations

import re
from typing import Collection, Sequence

import mne
import torch


def canonical_name(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]", "", str(name)).upper()
    return {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}.get(value, value)


def chs_info(channel_names: Sequence[str]) -> list[dict]:
    positions = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    lookup = {canonical_name(name): value for name, value in positions.items()}
    return [
        {
            "ch_name": canonical_name(name),
            **({"loc": lookup[canonical_name(name)]} if canonical_name(name) in lookup else {}),
        }
        for name in channel_names
    ]


def scalp_eeg_indices(channel_names: Sequence[str]) -> list[int]:
    """Keep only channels with a standard scalp-EEG spatial coordinate."""
    return [index for index, channel in enumerate(chs_info(channel_names)) if "loc" in channel]


def filter_scalp_eeg(signal, channel_names: Sequence[str]):
    indices = scalp_eeg_indices(channel_names)
    return signal[indices], [channel_names[index] for index in indices]


def allowed_channel_indices(
    channel_names: Sequence[str],
    allowed_names: Collection[str],
) -> list[int]:
    """Select channels represented by a model's pretrained name table."""
    allowed = {canonical_name(name) for name in allowed_names}
    return [
        index
        for index, name in enumerate(channel_names)
        if canonical_name(name) in allowed
    ]


def positions_from_reve(model, channel_names: Sequence[str]) -> torch.Tensor:
    """Use exact REVE position-bank spelling after case-insensitive matching.

    The REVE position bank is case-sensitive. Dataset names are canonicalized
    only for matching, then converted to exact bank keys. Missing positions are
    an error, since returning fewer positions would misalign signal and tokens.
    """
    bank_names = model._position_bank.position_names
    lookup = {canonical_name(name): name for name in bank_names}
    missing = [name for name in channel_names if canonical_name(name) not in lookup]
    if missing:
        raise ValueError(f"REVE has no position for channels: {missing}")

    matched_names = [lookup[canonical_name(name)] for name in channel_names]
    positions = model.get_positions(matched_names)
    if positions.shape[0] != len(channel_names):
        raise RuntimeError(
            f"REVE returned {positions.shape[0]} positions for "
            f"{len(channel_names)} signal channels."
        )
    return positions
