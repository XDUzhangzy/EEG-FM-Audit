from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pretrain_dataloader import build_subject_cache  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build subject cache for EEG2Vec-SA pretraining manifest.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "pretrain_eeg2vec.yaml"),
        help="Path to pretraining yaml config. Used when --manifest-path is not given.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default=None,
        help="Explicit manifest path. Overrides --config.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress display.",
    )
    return parser


def resolve_manifest_path(args: argparse.Namespace) -> Path:
    if args.manifest_path:
        return Path(args.manifest_path).expanduser().resolve()

    config_path = Path(args.config).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    manifest_path = Path(cfg["data"]["manifest_path"])
    if not manifest_path.is_absolute():
        manifest_path = (PROJECT_ROOT / manifest_path).resolve()
    return manifest_path


def summarize_subjects(cache_payload: dict[str, object]) -> dict[str, int]:
    counts: dict[str, set[str]] = defaultdict(set)
    for subject_key in cache_payload["sample_subject_keys"]:
        if subject_key is None:
            continue
        dataset_name, subject_id = str(subject_key).split(":", 1)
        counts[dataset_name].add(subject_id)
    return {name: len(subject_ids) for name, subject_ids in sorted(counts.items())}


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = resolve_manifest_path(args)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    payload = build_subject_cache(
        str(manifest_path),
        show_progress=not args.no_progress,
    )
    cache_path = manifest_path.with_suffix(".subjects.json")
    if not cache_path.exists():
        raise FileNotFoundError(f"Subject cache was not written: {cache_path}")

    subject_counts = summarize_subjects(payload)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"subject_cache: {cache_path}", flush=True)
    print(f"num_samples: {payload['num_samples']}", flush=True)
    print(f"num_subjects: {len(payload['unique_subject_keys'])}", flush=True)
    for dataset_name, count in subject_counts.items():
        print(f"[Dataset_Subjects] {dataset_name}: num_subjects={count}", flush=True)

    cache_meta = json.loads(cache_path.read_text(encoding="utf-8"))
    if int(cache_meta.get("num_samples", -1)) != int(payload["num_samples"]):
        raise RuntimeError("Subject cache validation failed: num_samples mismatch")


if __name__ == "__main__":
    main()
