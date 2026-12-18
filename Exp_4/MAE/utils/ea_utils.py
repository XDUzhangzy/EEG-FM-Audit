"""Subject-wise Euclidean Alignment utilities for raw-to-EA MAE targets."""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


def _meta_path(manifest_path: str) -> Path:
    return Path(manifest_path).with_suffix(".meta.json")


def _subject_cache_path(manifest_path: str) -> Path:
    return Path(manifest_path).with_suffix(".subjects.json")


def _resolve_tar_paths(meta: Dict[str, object], data_root: Optional[str]) -> List[str]:
    tar_paths = [str(path) for path in meta["tar_paths"]]
    if meta.get("tar_path_root") == "data_root":
        if not data_root:
            raise ValueError("Relative tar paths require data_root")
        root = Path(data_root).expanduser()
        return [str(root / path) for path in tar_paths]

    if not data_root:
        return tar_paths

    root = Path(data_root).expanduser()
    resolved: List[str] = []
    for raw_tar_path in tar_paths:
        path = Path(raw_tar_path).expanduser()
        if path.is_file() or not path.is_absolute():
            resolved.append(str(path))
            continue
        root_indices = [index for index, part in enumerate(path.parts) if part.endswith("_webdataset")]
        if len(root_indices) != 1:
            raise ValueError(
                f"Cannot rebase legacy tar path {raw_tar_path!r} under data_root={data_root!r}"
            )
        resolved.append(str(root / Path(*path.parts[root_indices[0] :])))
    return resolved


def _load_subject_keys(manifest_path: str, expected_samples: int) -> List[str]:
    path = _subject_cache_path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Subject cache is required for EA transform fitting: {path}. "
            "Build it from the raw manifest before training."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = [str(value) for value in payload["sample_subject_keys"]]
    if len(values) != expected_samples or any(not value for value in values):
        raise RuntimeError("Subject cache does not match the raw manifest")
    return values


def trial_covariance(signal: np.ndarray) -> np.ndarray:
    """Uncentered trial covariance for inputs already z-scored per channel."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.shape != (60, 800):
        raise RuntimeError(f"Expected every raw EA trial to have shape (60, 800), got {signal.shape}")
    if not np.isfinite(signal).all():
        raise RuntimeError("Raw signal contains NaN or infinity")
    return signal @ signal.T / (signal.shape[1] - 1)


def fit_subject_ea_transforms(
    manifest_path: str,
    data_root: Optional[str],
    subject_to_index: Dict[str, int],
    show_progress: bool = True,
    relative_eigenvalue_floor: float = 1e-8,
) -> np.ndarray:
    """Fit one uncentered EA transform per dataset_name + subject_id from raw trials."""
    manifest = np.load(manifest_path, allow_pickle=False)
    meta = json.loads(_meta_path(manifest_path).read_text(encoding="utf-8"))
    tar_paths = _resolve_tar_paths(meta, data_root)
    dataset_names = list(meta["dataset_names"])
    sample_dataset_ids = manifest["sample_dataset_ids"].astype(np.int16)
    sample_tar_ids = manifest["sample_tar_ids"].astype(np.int32)
    sample_keys = list(meta["sample_keys"])
    sample_subject_keys = _load_subject_keys(manifest_path, len(sample_keys))

    sums = np.zeros((len(subject_to_index), 60, 60), dtype=np.float64)
    counts = np.zeros(len(subject_to_index), dtype=np.int64)
    indices_by_tar: Dict[int, List[int]] = {}
    tar_dataset_ids: Dict[int, int] = {}
    for index, (dataset_id, tar_id) in enumerate(zip(sample_dataset_ids.tolist(), sample_tar_ids.tolist())):
        tar_id = int(tar_id)
        dataset_id = int(dataset_id)
        indices_by_tar.setdefault(tar_id, []).append(index)
        previous = tar_dataset_ids.setdefault(tar_id, dataset_id)
        if previous != dataset_id:
            raise RuntimeError(f"Tar id {tar_id} contains multiple datasets")

    for dataset_id, dataset_name in enumerate(dataset_names):
        tar_items = [
            (tar_id, indices_by_tar[tar_id])
            for tar_id in sorted(indices_by_tar)
            if tar_dataset_ids[tar_id] == dataset_id
        ]
        if not tar_items:
            continue
        print(f"[EA target] start dataset={dataset_name} tars={len(tar_items)}", flush=True)
        iterator = tar_items
        if show_progress and tqdm is not None:
            iterator = tqdm(
                tar_items,
                total=len(tar_items),
                desc=f"EA target {dataset_name}",
                unit="tar",
                dynamic_ncols=True,
            )
        dataset_subjects: set[int] = set()
        dataset_samples = 0
        for tar_position, (tar_id, indices) in enumerate(iterator, start=1):
            if tar_position == 1 or tar_position % 10 == 0 or tar_position == len(tar_items):
                print(
                    f"[EA target] dataset={dataset_name} tar={tar_position}/{len(tar_items)} "
                    f"path={Path(tar_paths[tar_id]).name}",
                    flush=True,
                )
            with tarfile.open(tar_paths[tar_id], "r") as archive:
                for index in indices:
                    signal_name = f"{sample_keys[index]}.signal.npy"
                    member = archive.extractfile(signal_name)
                    if member is None:
                        raise FileNotFoundError(f"Missing {signal_name} inside {tar_paths[tar_id]}")
                    subject_key = sample_subject_keys[index]
                    subject_index = subject_to_index.get(subject_key)
                    if subject_index is None:
                        raise RuntimeError(f"Unknown subject key {subject_key!r}")
                    signal = np.load(io.BytesIO(member.read()), allow_pickle=False)
                    sums[subject_index] += trial_covariance(signal)
                    counts[subject_index] += 1
                    dataset_subjects.add(subject_index)
                    dataset_samples += 1
        print(
            f"[EA target] complete dataset={dataset_name} samples={dataset_samples} "
            f"subjects={len(dataset_subjects)}",
            flush=True,
        )

    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise RuntimeError(f"EA transform fit missed subject indices: {missing[:10]}")
    transforms = np.empty_like(sums, dtype=np.float32)
    print(f"[EA target] factorizing subjects={len(subject_to_index)}", flush=True)
    for subject_index, reference in enumerate(sums / counts[:, None, None]):
        eigenvalues, eigenvectors = np.linalg.eigh(reference)
        largest = float(eigenvalues[-1])
        if not np.isfinite(largest) or largest <= 0:
            raise RuntimeError(f"Invalid EA reference for subject index {subject_index}")
        eigenvalues = np.maximum(eigenvalues, largest * relative_eigenvalue_floor)
        transforms[subject_index] = (
            (eigenvectors * (eigenvalues ** -0.5)) @ eigenvectors.T
        ).astype(np.float32)
    print(
        f"[EA target] transform bank ready subjects={len(subject_to_index)} "
        f"shape={tuple(transforms.shape)}",
        flush=True,
    )
    return transforms



def transform_cache_path(manifest_path: str) -> Path:
    return Path(manifest_path).with_suffix(".ea_transforms.npz")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered_subject_keys(subject_to_index: Dict[str, int]) -> np.ndarray:
    values: List[Optional[str]] = [None] * len(subject_to_index)
    for key, index in subject_to_index.items():
        if index < 0 or index >= len(values):
            raise RuntimeError(f"Invalid subject index {index} for {key!r}")
        values[index] = key
    if any(not key for key in values):
        raise RuntimeError("Subject indices are not a complete zero-based range")
    return np.asarray(values, dtype=str)


def _cache_fingerprints(manifest_path: str) -> Dict[str, str]:
    manifest = Path(manifest_path)
    sources = {
        "manifest_sha256": manifest,
        "meta_sha256": _meta_path(manifest_path),
        "subjects_sha256": _subject_cache_path(manifest_path),
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot fingerprint EA cache inputs; missing: {missing}")
    return {name: _sha256(path) for name, path in sources.items()}


def load_or_fit_subject_ea_transforms(
    manifest_path: str,
    data_root: Optional[str],
    subject_to_index: Dict[str, int],
    show_progress: bool = True,
) -> np.ndarray:
    """Load a validated transform cache, or fit and atomically save it."""
    cache_path = transform_cache_path(manifest_path)
    subject_keys = _ordered_subject_keys(subject_to_index)
    fingerprints = _cache_fingerprints(manifest_path)
    definition = "uncentered_zscore_covariance_divide_by_T_minus_1_v1"
    print(f"[EA target] cache path={cache_path}", flush=True)

    if cache_path.is_file():
        print(f"[EA target] cache found; validating={cache_path}", flush=True)
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                transforms = np.asarray(cache["transforms"], dtype=np.float32)
                cached_subject_keys = np.asarray(cache["subject_keys"], dtype=str)
                valid = (
                    transforms.shape == (len(subject_keys), 60, 60)
                    and np.isfinite(transforms).all()
                    and np.array_equal(cached_subject_keys, subject_keys)
                    and str(cache["definition"].item()) == definition
                    and all(str(cache[name].item()) == value for name, value in fingerprints.items())
                )
            if valid:
                print(
                    f"[EA target] cache hit; reusing transforms "
                    f"subjects={len(subject_keys)} shape={tuple(transforms.shape)}",
                    flush=True,
                )
                return transforms
            print("[EA target] cache invalid; rebuilding transforms", flush=True)
        except (OSError, KeyError, ValueError) as exc:
            print(f"[EA target] cache unreadable ({type(exc).__name__}); rebuilding transforms", flush=True)
    else:
        print("[EA target] cache miss; fitting transforms from raw data", flush=True)

    transforms = fit_subject_ea_transforms(
        manifest_path,
        data_root,
        subject_to_index,
        show_progress=show_progress,
    )
    temporary_path = cache_path.with_name(f".{cache_path.name}.tmp-{os.getpid()}")
    try:
        with temporary_path.open("wb") as handle:
            np.savez(
                handle,
                transforms=transforms,
                subject_keys=subject_keys,
                definition=np.asarray(definition),
                **{name: np.asarray(value) for name, value in fingerprints.items()},
            )
        os.replace(temporary_path, cache_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    print(
        f"[EA target] cache saved path={cache_path} size_mb={cache_path.stat().st_size / 1024**2:.1f}",
        flush=True,
    )
    return transforms
