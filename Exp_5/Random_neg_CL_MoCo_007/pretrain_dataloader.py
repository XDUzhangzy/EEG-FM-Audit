from __future__ import annotations

import io
from collections import OrderedDict
import json
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from utils.channel_utils import DEFAULT_CHANNEL_LIST


class WorkerTarCache:
    "Per-worker bounded LRU cache of open tar handles."

    def __init__(self, max_open_files: int = 32) -> None:
        self.max_open_files = int(max_open_files)
        self._cache: OrderedDict[str, tarfile.TarFile] = OrderedDict()

    def get(self, tar_path: str) -> tarfile.TarFile:
        handle = self._cache.pop(tar_path, None)
        if handle is None:
            handle = tarfile.open(tar_path, "r")
        self._cache[tar_path] = handle
        while len(self._cache) > self.max_open_files:
            _, stale = self._cache.popitem(last=False)
            stale.close()
        return handle

    def close(self) -> None:
        while self._cache:
            _, handle = self._cache.popitem(last=False)
            handle.close()


_TAR_CACHE = WorkerTarCache()


def _meta_path_from_manifest(manifest_path: str) -> Path:
    path = Path(manifest_path)
    return path.with_suffix(".meta.json")


def _subject_cache_path_from_manifest(manifest_path: str) -> Path:
    path = Path(manifest_path)
    return path.with_suffix(".subjects.json")


def _extract_subject_key(dataset_name: str, meta: Dict[str, object]) -> str:
    subject_id = str(meta.get("subject_id", "")).strip()
    if subject_id:
        return f"{dataset_name}:{subject_id}"
    session_id = str(meta.get("session_id", "")).strip()
    if session_id:
        return f"{dataset_name}:{session_id}"
    raise RuntimeError(
        f"Missing required session_id/subject_id in sample metadata for dataset={dataset_name}"
    )


def build_subject_cache(manifest_path: str, show_progress: bool = False) -> Dict[str, object]:
    manifest = np.load(manifest_path)
    meta = json.loads(_meta_path_from_manifest(manifest_path).read_text(encoding="utf-8"))
    sample_dataset_ids = manifest["sample_dataset_ids"].astype(np.int16)
    sample_tar_ids = manifest["sample_tar_ids"].astype(np.int32)
    sample_keys = list(meta["sample_keys"])
    tar_paths = list(meta["tar_paths"])
    dataset_names = list(meta["dataset_names"])

    sample_subject_keys: List[str | None] = [None] * len(sample_keys)
    indices_by_tar: Dict[int, List[int]] = {}
    for index, tar_id in enumerate(sample_tar_ids.tolist()):
        indices_by_tar.setdefault(int(tar_id), []).append(index)

    tar_items = sorted(indices_by_tar.items())
    iterator = tar_items
    if show_progress and tqdm is not None:
        iterator = tqdm(
            tar_items,
            total=len(tar_items),
            desc="Building subject cache",
            dynamic_ncols=True,
        )

    for tar_id, indices in iterator:
        tar_path = tar_paths[tar_id]
        with tarfile.open(tar_path, "r") as tf:
            for index in indices:
                json_name = f"{sample_keys[index]}.json"
                member = tf.extractfile(json_name)
                if member is None:
                    raise FileNotFoundError(f"Missing {json_name} inside {tar_path}")
                sample_meta = json.loads(member.read().decode("utf-8"))
                dataset_name = dataset_names[int(sample_dataset_ids[index])]
                sample_subject_keys[index] = _extract_subject_key(dataset_name, sample_meta)

    unique_subject_keys = sorted({value for value in sample_subject_keys if value is not None})
    payload = {
        "format": "subject_cache_v3",
        "num_samples": len(sample_subject_keys),
        "sample_subject_keys": sample_subject_keys,
        "unique_subject_keys": unique_subject_keys,
    }
    _subject_cache_path_from_manifest(manifest_path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def load_or_build_subject_cache(manifest_path: str, show_progress: bool = False) -> Dict[str, object]:
    cache_path = _subject_cache_path_from_manifest(manifest_path)
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("format") == "subject_cache_v3":
            return payload
    return build_subject_cache(manifest_path, show_progress=show_progress)


class TarShardDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        max_records: Optional[int] = None,
        seed: int = 42,
        split: str = "train",
    ) -> None:
        super().__init__()
        if split not in {"train", "val"}:
            raise ValueError(f"Unsupported split={split}")

        manifest = np.load(manifest_path)
        meta = json.loads(_meta_path_from_manifest(manifest_path).read_text(encoding="utf-8"))

        sample_dataset_ids = manifest["sample_dataset_ids"].astype(np.int16)
        sample_tar_ids = manifest["sample_tar_ids"].astype(np.int32)
        sample_keys = list(meta["sample_keys"])
        subject_cache = load_or_build_subject_cache(manifest_path)
        sample_subject_keys_all = list(subject_cache["sample_subject_keys"])
        unique_subject_keys = list(subject_cache["unique_subject_keys"])
        if "sample_split_ids" in manifest:
            split_ids = manifest["sample_split_ids"].astype(np.int8)
        else:
            split_ids = np.zeros(len(sample_keys), dtype=np.int8)
        wanted_split_id = 0 if split == "train" else 1
        keep = np.nonzero(split_ids == wanted_split_id)[0]
        self.sample_dataset_ids = sample_dataset_ids[keep]
        self.sample_tar_ids = sample_tar_ids[keep]
        self.sample_keys = [sample_keys[int(i)] for i in keep.tolist()]
        self.sample_subject_keys = [str(sample_subject_keys_all[int(i)]) for i in keep.tolist()]
        self.tar_paths = meta["tar_paths"]
        self.dataset_names = meta["dataset_names"]
        self.split = split
        self.subject_to_index = {key: idx for idx, key in enumerate(unique_subject_keys)}
        self.num_subjects = len(self.subject_to_index)
        self.fixed_ch_names = list(DEFAULT_CHANNEL_LIST[:60])

        if max_records is not None:
            max_records = min(int(max_records), len(self.sample_keys))
            self.sample_dataset_ids = self.sample_dataset_ids[:max_records]
            self.sample_tar_ids = self.sample_tar_ids[:max_records]
            self.sample_keys = self.sample_keys[:max_records]
            self.sample_subject_keys = self.sample_subject_keys[:max_records]

        self.seed = int(seed)

        self.dataset_sample_counts: Dict[str, int] = {}
        dataset_subject_sets: Dict[str, set[str]] = {}
        for dataset_id, subject_key in zip(self.sample_dataset_ids.tolist(), self.sample_subject_keys):
            name = self.dataset_names[int(dataset_id)]
            self.dataset_sample_counts[name] = self.dataset_sample_counts.get(name, 0) + 1
            dataset_subject_sets.setdefault(name, set()).add(subject_key)
        self.dataset_subject_counts: Dict[str, int] = {
            name: len(subject_keys) for name, subject_keys in dataset_subject_sets.items()
        }

    def __len__(self) -> int:
        return len(self.sample_keys)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample_key = self.sample_keys[index]
        subject_key = self.sample_subject_keys[index]
        dataset_id = int(self.sample_dataset_ids[index])
        tar_id = int(self.sample_tar_ids[index])
        tar_path = self.tar_paths[tar_id]
        signal_name = f"{sample_key}.signal.npy"

        tar_handle = _TAR_CACHE.get(tar_path)
        signal_member = tar_handle.extractfile(signal_name)
        if signal_member is None:
            raise FileNotFoundError(f"Missing {signal_name} inside {tar_path}")
        signal = np.load(io.BytesIO(signal_member.read()), allow_pickle=False).astype(np.float32)
        if signal.ndim != 2:
            raise RuntimeError(f"Expected signal.ndim==2 for {signal_name}, got {signal.shape}")
        n_channels = int(signal.shape[0])
        if n_channels < len(self.fixed_ch_names):
            raise RuntimeError(
                f"Expected at least {len(self.fixed_ch_names)} channels for {sample_key}, got {n_channels}"
            )
        signal = signal[: len(self.fixed_ch_names)]

        return {
            "signal": torch.from_numpy(signal),
            "sample_index": index,
            "sample_key": sample_key,
            "subject_key": subject_key,
            "subject_label": self.subject_to_index[subject_key],
            "dataset_id": dataset_id,
            "dataset_name": self.dataset_names[dataset_id],
            "num_channels": n_channels,
            "tar_path": tar_path,
        }


class DatasetBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset_ids: Sequence[int],
        dataset_names: Sequence[str],
        dataset_sample_counts: Sequence[int],
        batch_size: int,
        batches_per_rank: int,
        sampling_alpha: float = 0.5,
        sampling_weights: Dict[str, float] | None = None,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        shuffle: bool = True,
        sort_keys: Sequence[int] | None = None,
        sampling_mode: str = "random",
        sample_tar_ids: Sequence[int] | None = None,
        tar_global_num_tars: int = 64,
    ) -> None:
        self.dataset_ids = np.asarray(dataset_ids, dtype=np.int64)
        self.sort_keys = None if sort_keys is None else np.asarray(sort_keys)
        if self.sort_keys is not None and len(self.sort_keys) != len(self.dataset_ids):
            raise ValueError(
                f"sort_keys length must match dataset_ids length, got {len(self.sort_keys)} vs {len(self.dataset_ids)}"
            )
        self.sample_tar_ids = None if sample_tar_ids is None else np.asarray(sample_tar_ids, dtype=np.int64)
        if self.sample_tar_ids is not None and len(self.sample_tar_ids) != len(self.dataset_ids):
            raise ValueError(
                f"sample_tar_ids length must match dataset_ids length, got {len(self.sample_tar_ids)} vs {len(self.dataset_ids)}"
            )
        self.sampling_mode = str(sampling_mode)
        if self.sampling_mode not in {"random", "tar_local", "tar_global"}:
            raise ValueError(f"Unsupported sampling_mode={self.sampling_mode}")
        if self.sampling_mode in {"tar_local", "tar_global"} and self.sample_tar_ids is None:
            raise ValueError(f"sample_tar_ids is required when sampling_mode={self.sampling_mode!r}")
        self.tar_global_num_tars = int(tar_global_num_tars)
        if self.sampling_mode == "tar_global":
            if self.tar_global_num_tars < 1:
                raise ValueError("tar_global_num_tars must be positive")
            if int(batch_size) % self.tar_global_num_tars != 0:
                raise ValueError(
                    "batch_size must be divisible by tar_global_num_tars "
                    f"({int(batch_size)} vs {self.tar_global_num_tars})"
                )
        self.tar_global_samples_per_tar = int(batch_size) // self.tar_global_num_tars
        self.dataset_names = list(dataset_names)
        self.dataset_sample_counts = torch.as_tensor(dataset_sample_counts, dtype=torch.float32)
        self.dataset_weight_map = {name: 1.0 for name in self.dataset_names}
        if sampling_weights:
            for name, value in sampling_weights.items():
                if name not in self.dataset_weight_map:
                    raise ValueError(f"Unknown dataset name in sampling_weights: {name}")
                self.dataset_weight_map[name] = float(value)
        self.batch_size = int(batch_size)
        self.batches_per_rank = int(batches_per_rank)
        self.sampling_alpha = float(sampling_alpha)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

        self.indices_by_dataset: Dict[int, np.ndarray] = {}
        for dataset_id in sorted(set(self.dataset_ids.tolist())):
            indices = np.nonzero(self.dataset_ids == dataset_id)[0]
            if self.sort_keys is not None:
                order = np.argsort(self.sort_keys[indices], kind="stable")
                indices = indices[order]
            if self.num_replicas > 1:
                indices = indices[self.rank :: self.num_replicas]
            if len(indices) == 0:
                continue
            self.indices_by_dataset[int(dataset_id)] = indices
        self.available_dataset_ids = sorted(self.indices_by_dataset.keys())
        if not self.available_dataset_ids:
            raise RuntimeError("No dataset indices available for DatasetBatchSampler")

        # tar_global uses grouped reads: choose several distinct tar shards for
        # each batch, then read a small contiguous block from every chosen tar.
        self.indices_by_dataset_tar: Dict[int, Dict[int, np.ndarray]] = {}
        if self.sampling_mode == "tar_global":
            for dataset_id, indices in self.indices_by_dataset.items():
                tar_ids = self.sample_tar_ids[indices]
                self.indices_by_dataset_tar[dataset_id] = {
                    int(tar_id): indices[tar_ids == tar_id]
                    for tar_id in np.unique(tar_ids)
                }
        self._position_by_dataset: Dict[int, int] = {dataset_id: 0 for dataset_id in self.available_dataset_ids}
        self._shuffled_indices_by_dataset: Dict[int, np.ndarray] = {}
        self._cycle_by_dataset: Dict[int, int] = {dataset_id: 0 for dataset_id in self.available_dataset_ids}

    def _shuffle_dataset_indices(self, dataset_id: int, generator: torch.Generator) -> None:
        indices = self.indices_by_dataset[dataset_id]
        if self.sampling_mode == "tar_local":
            cycle = self._cycle_by_dataset[dataset_id]
            local_generator = torch.Generator()
            local_generator.manual_seed(self.seed + self.rank * 1009 + dataset_id * 1000003 + cycle * 9176)
            tar_ids = self.sample_tar_ids[indices]
            unique_tar_ids = np.unique(tar_ids)
            tar_perm = torch.randperm(len(unique_tar_ids), generator=local_generator).numpy()
            ordered_chunks: List[np.ndarray] = []
            for tar_id in unique_tar_ids[tar_perm]:
                tar_indices = indices[tar_ids == tar_id]
                if self.shuffle and len(tar_indices) > 1:
                    sample_perm = torch.randperm(len(tar_indices), generator=local_generator).numpy()
                    tar_indices = tar_indices[sample_perm]
                ordered_chunks.append(tar_indices)
            if ordered_chunks:
                self._shuffled_indices_by_dataset[dataset_id] = np.concatenate(ordered_chunks)
            else:
                self._shuffled_indices_by_dataset[dataset_id] = indices
            self._cycle_by_dataset[dataset_id] = cycle + 1
        elif self.shuffle:
            perm = torch.randperm(len(indices), generator=generator).numpy()
            self._shuffled_indices_by_dataset[dataset_id] = indices[perm]
        else:
            self._shuffled_indices_by_dataset[dataset_id] = indices
        self._position_by_dataset[dataset_id] = 0

    def _next_n_indices(self, dataset_id: int, count: int, generator: torch.Generator) -> List[int]:
        shuffled = self._shuffled_indices_by_dataset.get(dataset_id)
        if shuffled is None or len(shuffled) == 0:
            self._shuffle_dataset_indices(dataset_id, generator)
            shuffled = self._shuffled_indices_by_dataset[dataset_id]

        batch: List[int] = []
        while len(batch) < count:
            position = self._position_by_dataset[dataset_id]
            remaining = len(shuffled) - position
            if remaining <= 0:
                self._shuffle_dataset_indices(dataset_id, generator)
                shuffled = self._shuffled_indices_by_dataset[dataset_id]
                position = self._position_by_dataset[dataset_id]
                remaining = len(shuffled) - position

            take = min(count - len(batch), remaining)
            batch.extend(int(x) for x in shuffled[position : position + take])
            self._position_by_dataset[dataset_id] = position + take
        return batch

    def _tar_global_batch(self, generator: torch.Generator) -> List[int]:
        """Draw a batch from distinct tar shards, retaining within-tar locality."""
        blocks = self.tar_global_num_tars
        if len(self.available_dataset_ids) == 1:
            dataset_choices = [self.available_dataset_ids[0]] * blocks
        else:
            probabilities = self._build_sampling_probabilities_tensor()
            choice_indices = torch.multinomial(
                probabilities, num_samples=blocks, replacement=True, generator=generator
            ).tolist()
            dataset_choices = [self.available_dataset_ids[index] for index in choice_indices]

        batch: List[int] = []
        used_tars: set[int] = set()
        for dataset_id in dataset_choices:
            tar_to_indices = self.indices_by_dataset_tar[dataset_id]
            candidate_tars = [tar_id for tar_id in tar_to_indices if tar_id not in used_tars]
            # Very small datasets may have fewer available shards than blocks.
            # In that rare case, permit a repeated tar rather than failing.
            if not candidate_tars:
                candidate_tars = list(tar_to_indices)

            weights = torch.as_tensor(
                [len(tar_to_indices[tar_id]) for tar_id in candidate_tars],
                dtype=torch.float32,
            )
            chosen_index = int(torch.multinomial(weights, 1, generator=generator).item())
            tar_id = candidate_tars[chosen_index]
            used_tars.add(tar_id)
            indices = tar_to_indices[tar_id]

            if len(indices) >= self.tar_global_samples_per_tar:
                positions = torch.randperm(len(indices), generator=generator)[:self.tar_global_samples_per_tar]
            else:
                positions = torch.randint(
                    len(indices), (self.tar_global_samples_per_tar,), generator=generator
                )
            # Keep each shard's samples consecutive: one DataLoader worker can
            # reuse its open tar handle for the complete local block.
            batch.extend(int(indices[int(position)]) for position in positions)
        return batch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.batches_per_rank

    def state_dict(self) -> Dict[str, object]:
        return {
            "epoch": int(self.epoch),
            "sampling_mode": self.sampling_mode,
            "position_by_dataset": {str(k): int(v) for k, v in self._position_by_dataset.items()},
            "cycle_by_dataset": {str(k): int(v) for k, v in self._cycle_by_dataset.items()},
            "shuffled_indices_by_dataset": {
                str(k): v.copy() for k, v in self._shuffled_indices_by_dataset.items()
            },
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if not state:
            return
        self.epoch = int(state.get("epoch", self.epoch))
        position_by_dataset = state.get("position_by_dataset", {})
        if isinstance(position_by_dataset, dict):
            for key, value in position_by_dataset.items():
                dataset_id = int(key)
                if dataset_id in self._position_by_dataset:
                    self._position_by_dataset[dataset_id] = int(value)
        cycle_by_dataset = state.get("cycle_by_dataset", {})
        if isinstance(cycle_by_dataset, dict):
            for key, value in cycle_by_dataset.items():
                dataset_id = int(key)
                if dataset_id in self._cycle_by_dataset:
                    self._cycle_by_dataset[dataset_id] = int(value)
        shuffled_indices_by_dataset = state.get("shuffled_indices_by_dataset", {})
        if isinstance(shuffled_indices_by_dataset, dict):
            for key, value in shuffled_indices_by_dataset.items():
                dataset_id = int(key)
                if dataset_id in self.indices_by_dataset:
                    self._shuffled_indices_by_dataset[dataset_id] = np.asarray(value, dtype=np.int64)

    def _build_sampling_probabilities_tensor(self) -> torch.Tensor:
        counts = self.dataset_sample_counts[self.available_dataset_ids]
        base = counts.pow(self.sampling_alpha)
        weight_values = torch.tensor(
            [self.dataset_weight_map[self.dataset_names[idx]] for idx in self.available_dataset_ids],
            dtype=torch.float32,
        )
        base_probs = base * weight_values
        return base_probs / base_probs.sum()

    def get_sampling_probabilities(self) -> Dict[str, float]:
        if len(self.available_dataset_ids) == 1:
            dataset_id = self.available_dataset_ids[0]
            return {self.dataset_names[dataset_id]: 1.0}

        probs = self._build_sampling_probabilities_tensor()
        return {self.dataset_names[idx]: float(prob) for idx, prob in zip(self.available_dataset_ids, probs.tolist())}

    def __iter__(self) -> Iterable[List[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1009 + self.rank)
        if self.sampling_mode == "random":
            for dataset_id in self.available_dataset_ids:
                self._shuffle_dataset_indices(dataset_id, generator)
        elif self.sampling_mode == "tar_local":
            for dataset_id in self.available_dataset_ids:
                if dataset_id not in self._shuffled_indices_by_dataset:
                    self._shuffle_dataset_indices(dataset_id, generator)
        # tar_global samples tar blocks directly and intentionally avoids a
        # full-dataset permutation at the start of every epoch.

        if len(self.available_dataset_ids) == 1:
            dataset_prob = torch.ones(1, dtype=torch.float32)
        else:
            dataset_prob = self._build_sampling_probabilities_tensor()

        for _ in range(self.batches_per_rank):
            if self.sampling_mode == "tar_global":
                yield self._tar_global_batch(generator)
                continue
            if len(self.available_dataset_ids) == 1:
                yield self._next_n_indices(self.available_dataset_ids[0], self.batch_size, generator)
                continue

            dataset_choices = torch.multinomial(
                dataset_prob,
                num_samples=self.batch_size,
                replacement=True,
                generator=generator,
            )
            choice_counts = torch.bincount(dataset_choices, minlength=len(self.available_dataset_ids))
            buffered_indices: Dict[int, List[int]] = {}
            offsets: Dict[int, int] = {}
            for choice_idx, count in enumerate(choice_counts.tolist()):
                if count <= 0:
                    continue
                dataset_id = self.available_dataset_ids[choice_idx]
                buffered_indices[choice_idx] = self._next_n_indices(dataset_id, int(count), generator)
                offsets[choice_idx] = 0

            batch: List[int] = []
            for choice_idx in dataset_choices.tolist():
                offset = offsets[choice_idx]
                batch.append(buffered_indices[choice_idx][offset])
                offsets[choice_idx] = offset + 1
            yield batch


class SequentialDatasetBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset_ids: Sequence[int],
        dataset_names: Sequence[str],
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        sort_keys: Sequence[int] | None = None,
    ) -> None:
        self.dataset_ids = np.asarray(dataset_ids, dtype=np.int64)
        self.dataset_names = list(dataset_names)
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.sort_keys = None if sort_keys is None else np.asarray(sort_keys)
        if self.sort_keys is not None and len(self.sort_keys) != len(self.dataset_ids):
            raise ValueError(
                f"sort_keys length must match dataset_ids length, got {len(self.sort_keys)} vs {len(self.dataset_ids)}"
            )

        self.batches: List[List[int]] = []
        indices = np.arange(len(self.dataset_ids), dtype=np.int64)
        if self.sort_keys is not None:
            order = np.argsort(self.sort_keys, kind="stable")
            indices = indices[order]
        if self.num_replicas > 1:
            indices = indices[self.rank :: self.num_replicas]
        for start in range(0, len(indices), self.batch_size):
            batch = [int(x) for x in indices[start : start + self.batch_size]]
            if batch:
                self.batches.append(batch)
        if not self.batches:
            raise RuntimeError("No dataset indices available for SequentialDatasetBatchSampler")

    def __len__(self) -> int:
        return len(self.batches)

    def set_epoch(self, epoch: int) -> None:
        pass

    def __iter__(self) -> Iterable[List[int]]:
        yield from self.batches


def collate_fn(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    if not batch:
        raise ValueError("Empty batch")

    num_channels = {int(item["num_channels"]) for item in batch}
    if len(num_channels) != 1:
        raise RuntimeError(f"Batch contains multiple channel counts: {sorted(num_channels)}")

    signals = torch.stack([item["signal"] for item in batch], dim=0)
    return {
        "signal": signals,
        "subject_label": torch.as_tensor([int(item["subject_label"]) for item in batch], dtype=torch.int64),
        "sample_id": torch.as_tensor([int(item["sample_index"]) for item in batch], dtype=torch.int64),
    }
