from __future__ import annotations

import json
import tarfile
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

DEFAULT_IGNORE_DIR_NAMES = ["_done", "__pycache__", "tmp", "cache"]
DEFAULT_IGNORE_FILE_SUFFIXES = [".txt", ".sh", ".done", ".log"]
SKIP_BROKEN_TARS = True
VAL_RATIO = 0.05
VAL_SPLIT_SEED = 42
VAL_SPLIT_MODE = "group_random"
VAL_GROUP_MODE = "session_or_subject"


@dataclass
class DatasetSpec:
    name: str
    root: str
    enabled: bool = True
    shard_glob: str = "*.tar"
    include_top_level_dirs: tuple[str, ...] = tuple()
    ignore_dir_names: tuple[str, ...] = tuple(DEFAULT_IGNORE_DIR_NAMES)
    ignore_file_suffixes: tuple[str, ...] = tuple(DEFAULT_IGNORE_FILE_SUFFIXES)


def _meta_path_from_manifest(manifest_path: str) -> Path:
    path = Path(manifest_path)
    return path.with_suffix(".meta.json")


def _summary_path_from_manifest(manifest_path: str) -> Path:
    path = Path(manifest_path)
    return path.with_suffix(".summary.json")


def load_dataset_registry(registry_path: str) -> List[DatasetSpec]:
    path = Path(registry_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    specs: List[DatasetSpec] = []
    for item in data.get("datasets", []):
        if not item.get("enabled", True):
            continue
        specs.append(
            DatasetSpec(
                name=item["name"],
                root=item["root"],
                enabled=bool(item.get("enabled", True)),
                shard_glob=item.get("shard_glob", "*.tar"),
                include_top_level_dirs=tuple(str(x) for x in item.get("include_top_level_dirs", [])),
                ignore_dir_names=tuple(item.get("ignore_dir_names", DEFAULT_IGNORE_DIR_NAMES)),
                ignore_file_suffixes=tuple(item.get("ignore_file_suffixes", DEFAULT_IGNORE_FILE_SUFFIXES)),
            )
        )
    if not specs:
        raise RuntimeError(f"No enabled datasets found in registry: {registry_path}")
    return specs


def _is_ignored_path(path: Path, ignore_dir_names: Sequence[str], ignore_file_suffixes: Sequence[str]) -> bool:
    if any(part in ignore_dir_names for part in path.parts):
        return True
    name = path.name
    return any(name.endswith(suffix) for suffix in ignore_file_suffixes)


def discover_tar_paths(spec: DatasetSpec) -> List[Path]:
    root_path = Path(spec.root)
    if not root_path.exists():
        print(f"[warn] dataset root does not exist: {spec.root}")
        return []
    include_top_level_dirs = set(spec.include_top_level_dirs)
    tar_paths = []
    for path in root_path.rglob(spec.shard_glob):
        if not path.is_file():
            continue
        if _is_ignored_path(path, spec.ignore_dir_names, spec.ignore_file_suffixes):
            continue
        if not path.name.endswith(".tar"):
            continue
        if include_top_level_dirs:
            rel_parts = path.relative_to(root_path).parts
            if not rel_parts or rel_parts[0] not in include_top_level_dirs:
                continue
        tar_paths.append(path)
    return sorted(tar_paths)


def build_sample_group_key(dataset_name: str, sample_meta: Dict[str, object]) -> str:
    subject_id = str(sample_meta.get("subject_id", "")).strip()
    session_id = str(sample_meta.get("session_id", "")).strip()
    if VAL_GROUP_MODE == "session_or_subject" and session_id:
        return "%s:%s" % (dataset_name, session_id)
    if subject_id:
        return "%s:%s" % (dataset_name, subject_id)
    if session_id:
        return "%s:%s" % (dataset_name, session_id)
    raise KeyError(
        "Sample metadata is missing both subject_id and session_id for dataset %s" % dataset_name
    )


def build_dataset_splits(
    sample_dataset_ids: Sequence[int],
    sample_group_keys: Sequence[str],
    dataset_names: Sequence[str],
    dataset_sample_counts: Dict[str, int],
) -> tuple[np.ndarray, Dict[str, Dict[str, int]]]:
    split_ids = np.zeros(len(sample_dataset_ids), dtype=np.int8)
    split_summary: Dict[str, Dict[str, int]] = {}
    rng = np.random.default_rng(VAL_SPLIT_SEED)
    sample_dataset_ids_array = np.asarray(sample_dataset_ids, dtype=np.int64)
    sample_group_keys_array = np.asarray(sample_group_keys, dtype=object)

    for dataset_id, name in enumerate(dataset_names):
        indices = np.nonzero(sample_dataset_ids_array == dataset_id)[0]
        num_samples = int(dataset_sample_counts.get(name, len(indices)))
        if num_samples <= 0:
            split_summary[name] = {"train": 0, "val": 0, "num_groups": 0}
            continue
        if VAL_SPLIT_MODE != "group_random":
            raise ValueError(f"Unsupported VAL_SPLIT_MODE={VAL_SPLIT_MODE!r}")
        dataset_group_keys = sample_group_keys_array[indices]
        unique_group_keys = sorted(set(str(key) for key in dataset_group_keys))
        val_chunks = []
        for group_key in unique_group_keys:
            group_mask = dataset_group_keys == group_key
            group_indices = indices[group_mask]
            group_size = int(len(group_indices))
            if group_size <= 0:
                continue
            requested_val = int(math.ceil(group_size * VAL_RATIO))
            requested_val = min(max(requested_val, 1), group_size)
            if requested_val >= group_size:
                selected = group_indices
            else:
                selected = rng.choice(group_indices, size=requested_val, replace=False)
            val_chunks.append(np.asarray(selected, dtype=np.int64))
        if val_chunks:
            val_indices = np.concatenate(val_chunks)
            val_indices.sort()
        else:
            val_indices = np.asarray([], dtype=np.int64)
        split_ids[val_indices] = 1
        split_summary[name] = {
            "train": int(num_samples - len(val_indices)),
            "val": int(len(val_indices)),
            "num_groups": int(len(unique_group_keys)),
        }
    return split_ids, split_summary


def build_manifest_from_registry(registry_path: str, manifest_path: str, show_progress: bool = True) -> Dict[str, object]:
    specs = load_dataset_registry(registry_path)
    dataset_names = [spec.name for spec in specs]
    dataset_name_to_id = {name: idx for idx, name in enumerate(dataset_names)}

    tar_paths: List[str] = []
    tar_path_to_id: Dict[str, int] = {}

    sample_keys: List[str] = []
    sample_dataset_ids: List[int] = []
    sample_tar_ids: List[int] = []
    sample_group_keys: List[str] = []

    dataset_sample_counts: Dict[str, int] = {}
    broken_tars: List[Dict[str, str]] = []

    for spec in specs:
        dataset_id = dataset_name_to_id[spec.name]
        tar_list = discover_tar_paths(spec)
        if show_progress:
            print(
                f"[manifest] dataset={spec.name} num_tars={len(tar_list)} root={spec.root}",
                flush=True,
            )
        for tar_idx, tar_path in enumerate(tar_list, start=1):
            if show_progress and (tar_idx == 1 or tar_idx % 10 == 0 or tar_idx == len(tar_list)):
                print(
                    f"[manifest] dataset={spec.name} tar={tar_idx}/{len(tar_list)} path={tar_path.name} "
                    f"samples_so_far={len(sample_keys)}",
                    flush=True,
                )
            tar_path_str = str(tar_path)
            tar_id = tar_path_to_id.get(tar_path_str)
            if tar_id is None:
                tar_id = len(tar_paths)
                tar_paths.append(tar_path_str)
                tar_path_to_id[tar_path_str] = tar_id

            try:
                with tarfile.open(tar_path, "r") as tf:
                    member_names = tf.getnames()
                    signal_names = sorted(name for name in member_names if name.endswith(".signal.npy"))
                    json_names = {name for name in member_names if name.endswith(".json")}
                    for signal_name in signal_names:
                        sample_key = signal_name[: -len(".signal.npy")]
                        json_name = f"{sample_key}.json"
                        if json_name not in json_names:
                            raise FileNotFoundError(f"Missing {json_name} inside {tar_path}")
                        with tf.extractfile(json_name) as handle:
                            if handle is None:
                                raise FileNotFoundError(f"Could not read {json_name} inside {tar_path}")
                            sample_meta = json.load(handle)
                        sample_group_key = build_sample_group_key(spec.name, sample_meta)
                        sample_keys.append(sample_key)
                        sample_dataset_ids.append(dataset_id)
                        sample_tar_ids.append(tar_id)
                        sample_group_keys.append(sample_group_key)

                        dataset_sample_counts[spec.name] = dataset_sample_counts.get(spec.name, 0) + 1
            except (tarfile.TarError, OSError, EOFError, json.JSONDecodeError) as exc:
                message = f"{type(exc).__name__}: {exc}"
                if not SKIP_BROKEN_TARS:
                    raise RuntimeError(f"Failed while reading tar shard {tar_path}: {message}") from exc
                broken_tars.append(
                    {
                        "dataset": spec.name,
                        "tar_path": tar_path_str,
                        "error": message,
                    }
                )
                print(
                    f"[manifest][warn] skipping broken tar dataset={spec.name} path={tar_path_str} error={message}",
                    flush=True,
                )
                if tar_id == len(tar_paths) - 1:
                    tar_paths.pop()
                    tar_path_to_id.pop(tar_path_str, None)
                continue

        if show_progress:
            print(
                f"[manifest] dataset={spec.name} done: samples={dataset_sample_counts.get(spec.name, 0)}",
                flush=True,
            )

    out_path = Path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    split_ids, split_summary = build_dataset_splits(
        sample_dataset_ids,
        sample_group_keys,
        dataset_names,
        dataset_sample_counts,
    )

    np.savez_compressed(
        out_path,
        sample_dataset_ids=np.asarray(sample_dataset_ids, dtype=np.int16),
        sample_tar_ids=np.asarray(sample_tar_ids, dtype=np.int32),
        sample_split_ids=split_ids,
    )

    meta = {
        "format": "stage1_manifest_compact_sample_v2",
        "registry_path": registry_path,
        "manifest_path": manifest_path,
        "dataset_names": dataset_names,
        "tar_paths": tar_paths,
        "sample_keys": sample_keys,
        "sample_group_keys": sample_group_keys,
    }
    _meta_path_from_manifest(manifest_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "registry_path": registry_path,
        "manifest_path": manifest_path,
        "num_records": len(sample_keys),
        "num_unique_samples": len(sample_keys),
        "num_unique_tars": len(tar_paths),
        "dataset_sample_counts": dataset_sample_counts,
        "split_names": ["train", "val"],
        "split_policy": {
            "mode": VAL_SPLIT_MODE,
            "group_mode": VAL_GROUP_MODE,
            "val_ratio": VAL_RATIO,
            "seed": VAL_SPLIT_SEED,
        },
        "dataset_split_counts": split_summary,
        "num_broken_tars": len(broken_tars),
        "broken_tars": broken_tars,
    }
    _summary_path_from_manifest(manifest_path).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if show_progress:
        print(
            f"[manifest] finished: num_records={summary['num_records']} "
            f"num_unique_tars={summary['num_unique_tars']}",
            flush=True,
        )
    return summary
