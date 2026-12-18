#!/usr/bin/env python3
"""Build deterministic JSON manifests for downstream EEG datasets.

The input datasets are WebDataset tar shards containing ``*.signal.npy`` and
matching ``*.json`` metadata files.  The output manifest never copies signals;
it only stores shard-relative references and split assignments.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any


DATA_ROOTS = (
    Path("/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset"),
    Path("/media/ljm/SrvDataDisk/EEG_FM/Downstream"),
    Path("/mnt/SrvDataDisk/EEG_FM/Downstream"),
)

DATASETS: dict[str, dict[str, Any]] = {
    "Giga_SSVEP": {
        "directories": ("Giga_SSVEP",),
        "cross_counts": (12, 9, 9),
    },
    "NEMAR_BigP3BCI": {
        "directories": ("NEMAR_BigP3BCI",),
        "cross_counts": (4, 3, 3),
    },
    "BCI-IV-2a": {
        "directories": ("BCI-IV-2a", "BCI_IV_2a", "bci_iv_2a"),
        "cross_counts": (4, 2, 3),
    },
    "SEED-V": {
        "directories": ("SEED-V", "SEED_V", "seedv"),
        "cross_counts": (8, 4, 4),
    },
    "Kim2025": {
        "directories": ("SSVEP_40class", "Kim2025", "Kim_2025", "Kim2025-SSVEP"),
        "cross_counts": (20, 10, 10),
        "within_ratios": (2, 2, 2),
    },
    "PhysioNet-P3": {
        "directories": ("PhysioNet-P3", "PhysioNet_P3", "physionet_p3"),
        "cross_counts": (6, 3, 3),
    },
    "Tsinghua-RSVP": {
        "directories": ("RSVP", "Tsinghua-RSVP", "rsvp_tsinghua"),
        "cross_counts": (7, 3, 4),
    },
}

SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test", "testing": "test"}
SUBJECT_KEYS = ("subject", "subject_id", "participant", "participant_id", "sub", "person")
LABEL_KEYS = ("label", "label_id", "class", "target", "y")
SPLIT_KEYS = ("split", "dataset_default_split", "partition", "set")


def natural_key(value: str) -> list[Any]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", str(value))]


def first_value(metadata: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in metadata:
            return metadata[key]
    return None


def infer_subject(sample_key: str, dataset: str) -> str:
    if dataset == "Tsinghua-RSVP":
        match = re.search(r"(?:^|_)(S[ab])(?:_|$)", sample_key, re.IGNORECASE)
        if match:
            return match.group(1)
    # BCI-IV-2a keys such as A01T_trial000; generic keys often start with ID.
    match = re.match(r"([^_]+)", sample_key)
    if not match:
        raise ValueError(f"Cannot infer subject from sample key: {sample_key}")
    subject = match.group(1)
    if dataset == "BCI-IV-2a":
        subject = re.sub(r"[TE]$", "", subject)
    return subject


def normalize_source_split(value: Any) -> str | None:
    if value is None:
        return None
    return SPLIT_NAMES.get(str(value).strip().lower())


def find_dataset_dir(dataset: str, roots: tuple[Path, ...]) -> tuple[Path, Path]:
    for root in roots:
        for directory in DATASETS[dataset]["directories"]:
            candidate = root / directory
            if candidate.is_dir() and any(candidate.glob("*.tar")):
                return root, candidate
    candidates = ", ".join(str(root) for root in roots)
    raise FileNotFoundError(f"{dataset} was not found below: {candidates}")


def load_samples(dataset: str, data_dir: Path, data_root: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for shard in sorted(data_dir.glob("*.tar")):
        with tarfile.open(shard, "r") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                metadata = json.load(handle)
                key = member.name.removesuffix(".json")
                subject = first_value(metadata, SUBJECT_KEYS)
                label = first_value(metadata, LABEL_KEYS)
                if subject is None:
                    subject = infer_subject(key, dataset)
                if label is None:
                    raise ValueError(f"Missing label for {shard}:{key}")
                samples.append({
                    "shard": shard.relative_to(data_root).as_posix(),
                    "key": key,
                    "subject": str(subject),
                    "label": label,
                    "source_split": normalize_source_split(first_value(metadata, SPLIT_KEYS)),
                    "session_id": metadata.get("session_id"),
                    "day_id": metadata.get("day_id"),
                    "population_split": metadata.get("population_split"),
                    "subject_index": metadata.get("subject_index"),
                    "run_id": metadata.get("run_id"),
                    "band": metadata.get("band"),
                })
    if not samples:
        raise ValueError(f"No JSON sample metadata found in {data_dir}")
    return samples


def split_group(samples: list[dict[str, Any]], ratios: tuple[int, int, int]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(samples, key=lambda item: natural_key(item["key"]))
    total = sum(ratios)
    train_end = len(ordered) * ratios[0] // total
    val_end = train_end + len(ordered) * ratios[1] // total
    return {"train": ordered[:train_end], "val": ordered[train_end:val_end], "test": ordered[val_end:]}


def default_subject_splits(dataset: str, samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    declared = {sample["source_split"] for sample in samples if sample["source_split"]}
    output: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    if {"train", "val", "test"}.issubset(declared):
        for sample in samples:
            if sample["source_split"] in output:
                output[sample["source_split"]].append(sample)
        return output

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    if "test" in declared and "train" in declared:
        for sample in samples:
            if sample["source_split"] == "test":
                output["test"].append(sample)
            elif sample["source_split"] == "train":
                groups[(sample["subject"], str(sample["label"]))].append(sample)
        ratios = (3, 1, 0)
    else:
        for sample in samples:
            groups[(sample["subject"], str(sample["label"]))].append(sample)
        ratios = DATASETS[dataset].get("within_ratios", (4, 1, 3))
    for group in groups.values():
        assigned = split_group(group, ratios)
        for split, entries in assigned.items():
            output[split].extend(entries)
    return output


def split_train_validation(
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split one subject-label group into train/validation without a test remainder."""
    ordered = sorted(samples, key=lambda item: natural_key(item["key"]))
    train_end = len(ordered) * 3 // 4
    return ordered[:train_end], ordered[train_end:]


def population_splits(
    dataset: str,
    samples: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Apply dataset-defined session partitions before pooling all subjects."""
    output: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    if dataset in ("Giga_SSVEP", "NEMAR_BigP3BCI"):
        for sample in samples:
            split = sample.get("population_split")
            if split not in output:
                raise ValueError(f"Missing/invalid population_split for {sample['key']}")
            output[split].append(sample)
        return output

    if dataset == "SEED-V":
        session_to_split = {"1": "train", "2": "val", "3": "test"}
        for sample in samples:
            session_id = str(sample.get("session_id") or "")
            match = re.search(r"_(\d+)$", session_id)
            if match is None or match.group(1) not in session_to_split:
                raise ValueError(
                    f"SEED-V sample {sample['key']} has invalid session_id={session_id!r}"
                )
            output[session_to_split[match.group(1)]].append(sample)
        return output

    if dataset == "Tsinghua-RSVP":
        d1_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for sample in samples:
            day_id = str(sample.get("day_id") or "").upper()
            if day_id == "D2":
                output["test"].append(sample)
            elif day_id == "D1":
                d1_groups[(sample["subject"], str(sample["label"]))].append(sample)
            else:
                raise ValueError(
                    f"Tsinghua-RSVP sample {sample['key']} has invalid day_id={day_id!r}"
                )
        for group in d1_groups.values():
            train, validation = split_train_validation(group)
            output["train"].extend(train)
            output["val"].extend(validation)
        return output

    return default_subject_splits(dataset, samples)


def within_subject_splits(dataset: str, samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Use population assignments; downstream trains/evaluates each subject separately."""
    return population_splits(dataset, samples)


def cross_subject_splits(dataset: str, samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    subjects = sorted({sample["subject"] for sample in samples}, key=natural_key)
    if dataset == "Tsinghua-RSVP":
        train_subjects = [subject for subject in subjects if subject.lower() == "sa" or "_sa" in subject.lower()]
        sb_subjects = [subject for subject in subjects if subject not in train_subjects]
        if len(train_subjects) != 7 or len(sb_subjects) != 7:
            raise ValueError(f"Expected 7 Sa and 7 Sb RSVP subjects, found Sa={train_subjects}, Sb={sb_subjects}")
        mapping = {subject: "train" for subject in train_subjects}
        mapping.update({subject: "val" for subject in sb_subjects[:3]})
        mapping.update({subject: "test" for subject in sb_subjects[3:]})
    else:
        if "cross_counts" not in DATASETS[dataset]:
            raise ValueError(
                f"{dataset} has no cross_sub subject-count configuration. "
                "Set cross_counts after final preprocessing."
            )
        expected = sum(DATASETS[dataset]["cross_counts"])
        if len(subjects) != expected:
            raise ValueError(f"{dataset} requires {expected} subjects for cross_sub, found {len(subjects)}: {subjects}")
        train_n, val_n, _ = DATASETS[dataset]["cross_counts"]
        mapping = {subject: "train" for subject in subjects[:train_n]}
        mapping.update({subject: "val" for subject in subjects[train_n:train_n + val_n]})
        mapping.update({subject: "test" for subject in subjects[train_n + val_n:]})
    output = {"train": [], "val": [], "test": []}
    for sample in samples:
        output[mapping[sample["subject"]]].append(sample)
    return output


def write_manifest(dataset: str, protocol: str, roots: tuple[Path, ...], output_dir: Path) -> Path:
    data_root, data_dir = find_dataset_dir(dataset, roots)
    completion = None
    if dataset in ("Giga_SSVEP", "NEMAR_BigP3BCI"):
        completion_file = data_dir / "preprocessing_complete.json"
        if not completion_file.is_file():
            raise ValueError(f"{dataset}: no full preprocessing completion record; do not index partial/running output")
        completion = json.loads(completion_file.read_text())
    samples = load_samples(dataset, data_dir, data_root)
    if completion is not None and (completion["dataset"] != dataset or completion["total_samples"] != len(samples)):
        raise ValueError(f"{dataset}: completion record does not match tar contents")
    if protocol == "cross_sub":
        splits = cross_subject_splits(dataset, samples)
    elif protocol == "population":
        splits = population_splits(dataset, samples)
    else:
        splits = within_subject_splits(dataset, samples)
    subjects = sorted({sample["subject"] for sample in samples}, key=natural_key)
    subject_indices = {subject: index for index, subject in enumerate(subjects)}
    identities = set()
    for entries in splits.values():
        for sample in entries:
            identity = (sample["shard"], sample["key"])
            if identity in identities:
                raise ValueError(f"Duplicate sample across splits: {identity}")
            identities.add(identity)
            sample["subject_index"] = subject_indices[sample["subject"]]
    if len(identities) != len(samples):
        raise ValueError(f"Unassigned samples in {dataset}/{protocol}")
    if protocol == "cross_sub":
        subject_sets = [{s["subject"] for s in entries} for entries in splits.values()]
        if any(subject_sets[i] & subject_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Subject overlap in cross_sub")
    payload = {
        "dataset": dataset,
        "protocol": protocol,
        "data_root": str(data_root),
        "data_directory": data_dir.relative_to(data_root).as_posix(),
        "split_counts": {name: len(entries) for name, entries in splits.items()},
        "subject_ids": subjects,
        "subject_indices": subject_indices,
        "subject_split_counts": {
            subject: {split: sum(s["subject"] == subject for s in entries)
                      for split, entries in splits.items()} for subject in subjects
        },
        "usage": "Train one model per subject, filtering each split by subject" if protocol == "within_sub"
                 else "Pool subjects within each split",
        "splits": splits,
    }
    destination = output_dir / protocol / f"{dataset}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("within_sub", "population", "cross_sub"))
    parser.add_argument("--dataset", choices=tuple(DATASETS), action="append", help="Generate only this dataset; repeatable. Legacy datasets require explicit selection.")
    parser.add_argument("--data-root", action="append", type=Path, help="Additional data root searched before built-in roots; repeatable.")
    parser.add_argument("--manifest-dir", type=Path, default=Path(__file__).parent / "manifests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = tuple(args.data_root or []) + DATA_ROOTS
    datasets = args.dataset or ["BCI-IV-2a", "NEMAR_BigP3BCI", "Giga_SSVEP", "SEED-V", "Tsinghua-RSVP"]
    for dataset in datasets:
        destination = write_manifest(dataset, args.protocol, roots, args.manifest_dir)
        print(destination)


if __name__ == "__main__":
    main()
