"""Manifest-backed downstream EEG datasets for Experiment 1.

Experiment 1 always uses the population protocol. Every returned signal is a
float32 C x T trial with independent z-score normalization along the time axis
for every channel.
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_ROOT = PROJECT_ROOT / "datasets" / "manifests" / "population"

DATA_ROOTS = (
    Path("/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset"),
    Path("/media/ljm/SrvDataDisk/EEG_FM/Downstream"),
    Path("/mnt/SrvDataDisk/EEG_FM/Downstream"),
)

DATASET_NAMES = (
    "BCI-IV-2a",
    "SEED-V",
    "Tsinghua-RSVP",
    "PhysioNet-P3",
    "Kim2025",
    "Giga_SSVEP",
    "NEMAR_BigP3BCI",
)

_OPEN_TARS: dict[str, tarfile.TarFile] = {}
_TAR_CACHE_PID: int | None = None


def resolve_data_root(manifest: dict[str, Any]) -> Path:
    """Resolve the manifest's source root, with the three shared-root fallbacks."""
    declared_root = Path(manifest["data_root"])
    if declared_root.is_dir():
        return declared_root

    directory = manifest["data_directory"]
    for root in DATA_ROOTS:
        if (root / directory).is_dir():
            return root

    raise FileNotFoundError(
        f"Could not find {directory!r} under configured data roots: {DATA_ROOTS}."
    )


def _tar_handle(path: Path) -> tarfile.TarFile:
    """Return a process-local tar handle, recreating the cache after workers fork."""
    global _OPEN_TARS, _TAR_CACHE_PID

    current_pid = os.getpid()
    if _TAR_CACHE_PID != current_pid:
        _OPEN_TARS = {}
        _TAR_CACHE_PID = current_pid

    key = str(path)
    if key not in _OPEN_TARS:
        _OPEN_TARS[key] = tarfile.open(path, "r")
    return _OPEN_TARS[key]


def read_tar_member(shard_path: Path, member_name: str) -> bytes:
    """Read one member from a cached tar shard."""
    handle = _tar_handle(shard_path).extractfile(member_name)
    if handle is None:
        raise KeyError(f"Missing tar member: {shard_path}:{member_name}")
    return handle.read()


def zscore_per_channel(signal: np.ndarray) -> np.ndarray:
    """Apply per-trial, per-channel z-score normalization along the time axis."""
    if signal.ndim != 2:
        raise ValueError(f"Expected a C x T EEG trial, got shape {signal.shape}.")

    signal = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    magnitude = np.abs(signal).max()
    if magnitude > 1e100:
        signal = signal / magnitude

    mean = signal.mean(axis=-1, keepdims=True)
    std = signal.std(axis=-1, keepdims=True)
    normalized = (signal - mean) / np.maximum(std, 1e-6)
    return normalized.astype(np.float32, copy=False)


def decode_signal(payload: bytes) -> np.ndarray:
    """Decode a possibly object-wrapped NumPy signal and normalize each channel."""
    value = np.load(io.BytesIO(payload), allow_pickle=True)
    while isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
        value = value.item()
    return zscore_per_channel(value)


class EEGManifestDataset(Dataset):
    """One split of a population-protocol downstream manifest."""

    def __init__(
        self,
        dataset_name: str,
        split: str,
        manifest_root: Path = MANIFEST_ROOT,
    ) -> None:
        manifest_path = manifest_root / f"{dataset_name}.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Population manifest not found: {manifest_path}. "
                "Run datasets/build_all_manifests.sh first."
            )

        self.dataset_name = dataset_name
        self.split = split
        self.manifest_path = manifest_path
        self.manifest = json.loads(manifest_path.read_text())
        if split not in self.manifest["splits"]:
            raise ValueError(
                f"{dataset_name}: unknown split {split!r}; "
                f"available={sorted(self.manifest['splits'])}."
            )

        self.root = resolve_data_root(self.manifest)
        self.items: list[dict[str, Any]] = self.manifest["splits"][split]
        if not self.items:
            raise ValueError(f"{dataset_name}/{split}: manifest split is empty.")

        self.channels = list(self._metadata(self.items[0])["ch_names"])
        self.subject_to_id = self._build_subject_mapping()
        self.label_names = self._build_label_names()

    def _shard_path(self, item: dict[str, Any]) -> Path:
        return self.root / item["shard"]

    def _metadata(self, item: dict[str, Any]) -> dict[str, Any]:
        raw = read_tar_member(self._shard_path(item), f"{item['key']}.json")
        return json.loads(raw)

    def _build_subject_mapping(self) -> dict[str, int]:
        all_items = [
            item
            for split_items in self.manifest["splits"].values()
            for item in split_items
        ]
        subjects = sorted({item["subject"] for item in all_items},
                          key=lambda value: [int(part) if part.isdigit() else part.lower()
                                             for part in re.split(r"(\d+)", value)])
        return {subject: index for index, subject in enumerate(subjects)}

    def _build_label_names(self) -> dict[int, str]:
        required_labels = {int(item["label"]) for item in self.items}
        label_names: dict[int, str] = {}
        for item in self.items:
            label = int(item["label"])
            if label not in label_names:
                label_names[label] = str(
                    self._metadata(item).get("label_name", label)
                )
            if len(label_names) == len(required_labels):
                break
        return label_names

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        signal = decode_signal(
            read_tar_member(self._shard_path(item), f"{item['key']}.signal.npy")
        )
        return {
            "x": torch.from_numpy(signal),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
            "sub": torch.tensor(
                self.subject_to_id[item["subject"]],
                dtype=torch.long,
            ),
        }


def make_loaders(
    dataset_name: str,
    batch_size: int,
    workers: int = 4,
    splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[dict[str, DataLoader], dict[str, EEGManifestDataset]]:
    """Construct consistently normalized population-protocol split loaders."""
    requested_splits = tuple(splits)
    invalid_splits = set(requested_splits) - {"train", "val", "test"}
    if invalid_splits:
        raise ValueError(f"Unknown split(s): {sorted(invalid_splits)}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, received {batch_size}.")
    if workers < 0:
        raise ValueError(f"workers must be non-negative, received {workers}.")

    datasets = {
        split: EEGManifestDataset(dataset_name, split)
        for split in requested_splits
    }
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
        )
        for split, dataset in datasets.items()
    }
    return loaders, datasets
