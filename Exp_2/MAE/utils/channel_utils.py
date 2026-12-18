from __future__ import annotations

from typing import List, Sequence, Tuple

import torch


DEFAULT_CHANNEL_LIST: List[str] = [
    "fp1", "fpz", "fp2",
    "af3", "af4",
    "f7", "f5", "f3", "f1", "fz", "f2", "f4", "f6", "f8",
    "ft7", "fc5", "fc3", "fc1", "fcz", "fc2", "fc4", "fc6", "ft8",
    "t7", "c5", "c3", "c1", "cz", "c2", "c4", "c6", "t8",
    "tp7", "cp5", "cp3", "cp1", "cpz", "cp2", "cp4", "cp6", "tp8",
    "p7", "p5", "p3", "p1", "pz", "p2", "p4", "p6", "p8",
    "po7", "po5", "po3", "poz", "po4", "po6", "po8",
    "o1", "oz", "o2",
]

LEGACY_CHANNEL_MAP = {
    "t3": "t7",
    "t4": "t8",
    "t5": "p7",
    "t6": "p8",
}

STANDARD_CHANNEL_SET = set(DEFAULT_CHANNEL_LIST)


def canonicalize_channel_name(name: str) -> str:
    value = name.strip().lower()
    if value.startswith("eeg "):
        value = value[4:]
    value = value.replace(" ", "")

    value = LEGACY_CHANNEL_MAP.get(value, value)
    if "-" in value:
        left, right = value.split("-", 1)
        left = LEGACY_CHANNEL_MAP.get(left, left)
        right = LEGACY_CHANNEL_MAP.get(right, right)
        value = f"{left}-{right}"
    return value


def select_standard_channels(
    ch_names: Sequence[str],
) -> Tuple[List[int], List[str], List[str]]:
    keep_indices: List[int] = []
    keep_names: List[str] = []
    dropped_names: List[str] = []

    for index, raw_name in enumerate(ch_names):
        canonical = canonicalize_channel_name(raw_name)
        if canonical in STANDARD_CHANNEL_SET:
            keep_indices.append(index)
            keep_names.append(canonical)
        else:
            dropped_names.append(canonical)
    return keep_indices, keep_names, dropped_names

class ChannelVocabulary:
    def __init__(self, channels: Sequence[str] | None = None) -> None:
        base = list(channels or DEFAULT_CHANNEL_LIST)
        canonical = [canonicalize_channel_name(name) for name in base]
        if len(set(canonical)) != len(canonical):
            raise ValueError("Duplicate channel names detected in master channel list")
        self.channels: List[str] = canonical
        self.channel_to_index = {name: idx + 1 for idx, name in enumerate(self.channels)}

    def __len__(self) -> int:
        return len(self.channels)

    @property
    def vocab_size(self) -> int:
        return len(self.channels) + 1

    def state_dict(self) -> dict[str, List[str]]:
        return {"channels": list(self.channels)}

    def encode(self, names: Sequence[str]) -> List[int]:
        canonical_names = [canonicalize_channel_name(name) for name in names]
        missing = sorted({name for name in canonical_names if name not in self.channel_to_index})
        if missing:
            raise KeyError(
                f"Unknown channel names encountered: {missing}. "
                f"Known channel vocabulary has {len(self.channels)} entries."
            )
        return [self.channel_to_index[name] for name in canonical_names]

    def encode_batch(
        self,
        batch_names: Sequence[Sequence[str]],
        device: torch.device | None = None,
    ) -> torch.Tensor:
        rows = [self.encode(names) for names in batch_names]
        return torch.as_tensor(rows, dtype=torch.long, device=device)
