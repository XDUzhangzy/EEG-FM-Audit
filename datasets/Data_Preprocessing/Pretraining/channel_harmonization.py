from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


TARGET_60_CHS = [
    "FP1", "FPZ", "FP2",
    "AF3", "AF4",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    "O1", "OZ", "O2",
]

TARGET_60_CHS_LOWER = [name.lower() for name in TARGET_60_CHS]

LEGACY_CHANNEL_MAP = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

RSVP_INTERPOLATION_RULES = {
    "FPZ": ("FP1", "FP2"),
    "FCZ": ("FC1", "FC2"),
    "PO5": ("PO3", "PO7"),
    "PO6": ("PO4", "PO8"),
}

M3CV_INTERPOLATION_RULES = {
    "PO5": ("PO3", "PO7"),
    "PO6": ("PO4", "PO8"),
}


def normalize_channel_name(name: object) -> str:
    text = str(name).strip().upper().strip(".")
    text = " ".join(text.split())
    return LEGACY_CHANNEL_MAP.get(text, text)


def normalize_channel_names(names: Iterable[object]) -> List[str]:
    return [normalize_channel_name(name) for name in names]


def align_signal_to_target(
    signal: np.ndarray,
    source_names: Sequence[object],
    target_names: Sequence[str] = TARGET_60_CHS,
    interpolation_rules: Dict[str, Tuple[str, str]] | None = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    interpolation_rules = interpolation_rules or {}
    source_names_norm = normalize_channel_names(source_names)
    source_index = {name: idx for idx, name in enumerate(source_names_norm)}

    aligned_rows = []
    synthesized = []
    missing = []

    for target in target_names:
        if target in source_index:
            aligned_rows.append(signal[source_index[target]])
            continue

        pair = interpolation_rules.get(target)
        if pair is None:
            missing.append(target)
            continue

        left, right = pair
        if left not in source_index or right not in source_index:
            missing.append(target)
            continue

        row = 0.5 * (
            signal[source_index[left]].astype(np.float64, copy=False)
            + signal[source_index[right]].astype(np.float64, copy=False)
        )
        aligned_rows.append(row)
        synthesized.append(target)

    if missing:
        raise ValueError("Missing target channels: %s" % ", ".join(missing))

    aligned = np.stack(aligned_rows, axis=0)
    return aligned, list(target_names), synthesized


def summarize_alignment(
    source_names: Sequence[object],
    target_names: Sequence[str] = TARGET_60_CHS,
    synthesized_channels: Sequence[str] | None = None,
    interpolation_rules: Dict[str, Tuple[str, str]] | None = None,
):
    source_norm = normalize_channel_names(source_names)
    target_set = set(target_names)
    direct_kept = [name for name in source_norm if name in target_set]
    dropped = [name for name in source_norm if name not in target_set]
    synthesized_channels = list(synthesized_channels or [])
    interpolation_rules = interpolation_rules or {}
    synthesized_from = {
        ch: interpolation_rules[ch]
        for ch in synthesized_channels
        if ch in interpolation_rules
    }
    return {
        "source_names": source_norm,
        "source_count": len(source_norm),
        "final_count": len(target_names),
        "direct_kept_count": len(direct_kept),
        "direct_kept": direct_kept,
        "dropped_count": len(dropped),
        "dropped": dropped,
        "synthesized_count": len(synthesized_channels),
        "synthesized_channels": synthesized_channels,
        "synthesized_from": synthesized_from,
    }


def format_alignment_log(summary: dict) -> str:
    synthesized = summary.get("synthesized_from", {})
    if synthesized:
        synth_text = ", ".join(
            "%s<=%s+%s" % (dst, src[0], src[1]) for dst, src in synthesized.items()
        )
    else:
        synth_text = "none"
    dropped = summary.get("dropped", [])
    dropped_text = ", ".join(dropped) if dropped else "none"
    return (
        "orig=%d final=%d direct_kept=%d dropped=[%s] synthesized=[%s]"
        % (
            summary.get("source_count", 0),
            summary.get("final_count", 0),
            summary.get("direct_kept_count", 0),
            dropped_text,
            synth_text,
        )
    )
