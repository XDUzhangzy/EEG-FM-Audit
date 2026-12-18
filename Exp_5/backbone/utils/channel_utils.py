"""Canonical 60-channel EEG vocabulary reused from Exp_2/MAE."""
from __future__ import annotations

from typing import Sequence

import torch

DEFAULT_CHANNEL_LIST: tuple[str, ...] = (
    "fp1", "fpz", "fp2", "af3", "af4", "f7", "f5", "f3", "f1", "fz", "f2", "f4", "f6", "f8",
    "ft7", "fc5", "fc3", "fc1", "fcz", "fc2", "fc4", "fc6", "ft8", "t7", "c5", "c3", "c1", "cz",
    "c2", "c4", "c6", "t8", "tp7", "cp5", "cp3", "cp1", "cpz", "cp2", "cp4", "cp6", "tp8", "p7",
    "p5", "p3", "p1", "pz", "p2", "p4", "p6", "p8", "po7", "po5", "po3", "poz", "po4", "po6",
    "po8", "o1", "oz", "o2",
)
LEGACY_CHANNEL_MAP = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}
CHANNEL_TO_INDEX = {name: index for index, name in enumerate(DEFAULT_CHANNEL_LIST)}


def canonicalize_channel_name(name: str) -> str:
    """Apply Exp_2's EEG channel-name canonicalisation."""
    value = name.strip().lower()
    if value.startswith("eeg "):
        value = value[4:]
    value = value.replace(" ", "")
    value = LEGACY_CHANNEL_MAP.get(value, value)
    if "-" in value:
        left, right = value.split("-", 1)
        value = f"{LEGACY_CHANNEL_MAP.get(left, left)}-{LEGACY_CHANNEL_MAP.get(right, right)}"
    return value


def channel_ids_from_names(names: Sequence[str], *, device: torch.device | None = None) -> torch.Tensor:
    """Map a montage to the canonical Exp_2 indices 0--59."""
    canonical = [canonicalize_channel_name(name) for name in names]
    unknown = sorted({name for name in canonical if name not in CHANNEL_TO_INDEX})
    if unknown:
        raise KeyError(f"Unknown EEG channel names: {unknown}")
    return torch.tensor([CHANNEL_TO_INDEX[name] for name in canonical], dtype=torch.long, device=device)
