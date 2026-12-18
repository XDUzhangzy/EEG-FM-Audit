#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from manifest_builder import build_manifest_from_registry


def main() -> None:
    dataset_dir = Path(__file__).resolve().parent
    registry_path = str(dataset_dir / "dataset_registry_all.json")
    manifest_path = str(dataset_dir / "manifests" / "manifest_all.npz")
    summary = build_manifest_from_registry(registry_path, manifest_path, show_progress=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
