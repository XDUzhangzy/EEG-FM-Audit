"""BigP3BCI Study F BIDS: 0.3-75 Hz, 60 Hz notch, 200 Hz, [0, 1) s.

Population: ses-0=train, ses-1=val, ses-2=test. All 16 EEG channels.
Float64 tar samples without normalization, baseline correction or rereferencing.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import mne
import numpy as np

from tar_shard_utils import TarShardWriter, as_ch_names_lower

RAW_DIR = "/media/zhangzy/Data-4T/Zhangzy/Datasets/NEMAR_BigP3BCI/nm000191-v1.0.2"
OUTPUT_DIR = "/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/NEMAR_BigP3BCI"


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=RAW_DIR)
    parser.add_argument("--processed", default=OUTPUT_DIR)
    parser.add_argument("--samples-per-shard", type=int, default=6000)
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args()
    root = Path(args.raw)
    subjects = sorted((p for p in root.glob("sub-*") if p.is_dir()), key=lambda p: int(p.name[4:]))
    if not subjects:
        raise FileNotFoundError(root)
    records = []
    for subject_index, subject in enumerate(subjects):
        for session in range(3):
            files = sorted((subject / f"ses-{session}" / "eeg").glob("*_eeg.bdf"),
                           key=lambda p: int(re.search(r"_run-(\d+)_", p.name).group(1)))
            if not files:
                raise FileNotFoundError(f"Missing session {session}: {subject}")
            records.extend((subject_index, session, path) for path in files)
    if args.max_files is not None:
        records = records[:args.max_files]
    writer = TarShardWriter(args.processed, "nemar_bigp3bci", args.samples_per_shard)
    counts = Counter()
    try:
        for file_index, (subject_index, session, path) in enumerate(records):
            stem = path.name.removesuffix("_eeg.bdf")
            events_path = path.with_name(stem + "_events.tsv")
            channels = read_tsv(path.with_name(stem + "_channels.tsv"))
            sidecar = json.loads(path.with_suffix(".json").read_text())
            raw = mne.io.read_raw_bdf(str(path), preload=True, verbose=False)
            sfreq = float(raw.info["sfreq"])
            if not np.isclose(sfreq, sidecar["SamplingFrequency"]):
                raise ValueError(f"Sampling frequency mismatch: {path}")
            names = [row["name"] for row in channels if row["type"].upper() == "EEG"]
            if len(names) != 16:
                raise ValueError(f"Expected 16 EEG channels: {path}")
            # Use array filters: the BDF's 58/62 Hz header entries are ambiguous
            # acquisition metadata, not a reliable statement of a band-pass.
            data = raw.get_data(picks=names)
            data = mne.filter.filter_data(data, sfreq, 0.3, 75.0, method="iir", n_jobs=1, verbose=False)
            data = mne.filter.notch_filter(data, Fs=sfreq, freqs=60.0, method="iir", n_jobs=1, verbose=False)
            data = mne.filter.resample(data, up=200, down=sfreq, axis=-1, verbose=False)
            subject_id = path.parents[2].name
            run = int(re.search(r"_run-(\d+)_", path.name).group(1))
            split = ("train", "val", "test")[session]
            saved = 0
            skipped = 0
            for event_index, event in enumerate(read_tsv(events_path)):
                name = event["trial_type"]
                if name not in ("NonTarget", "Target"):
                    raise ValueError(f"Unknown event: {event}")
                label = int(name == "Target")
                code = int(float(event["value"]))
                if code != label + 1:
                    raise ValueError(f"Event code/label mismatch: {event}")
                onset_sec = float(event["onset"])
                onset_original = int(event["sample"])
                if abs(onset_original / sfreq - onset_sec) > 1 / sfreq:
                    raise ValueError(f"Event timing mismatch: {event}")
                start = int(round(onset_sec * 200))
                end = start + 200
                if start < 0 or end > data.shape[1]:
                    skipped += 1
                    continue
                key = f"{stem}_event{event_index:06d}"
                meta = {
                    "dataset_name": "NEMAR_BigP3BCI", "study": "F", "nemar_id": "nm000191",
                    "dataset_version": "1.0.2", "moabb_dataset": "Mainsah2025_F",
                    "subject_id": subject_id, "subject_index": subject_index,
                    "subject_number": int(subject_id[4:]),
                    "session_id": f"ses-{session}", "session_index": session,
                    "day_id": None, "band": None, "run_id": f"run-{run}", "run_index": run,
                    "trial_index": saved, "event_index": event_index,
                    "onset_sec": onset_sec, "onset_sample_original": onset_original,
                    "onset_sample_resampled": start, "original_event_duration_sec": float(event["duration"]),
                    "original_label": code, "original_label_name": name,
                    "label_id": label, "label_name": name, "n_classes": 2,
                    "source_file": str(path.relative_to(root)), "events_file": str(events_path.relative_to(root)),
                    "sample_key": key, "dataset_default_split": "none", "population_split": split,
                    "population_split_basis": "ses-0=train; ses-1=val; ses-2=test",
                    "sample_rate": 200, "original_sample_rate": sfreq,
                    "n_channels": 16, "n_samples": 200, "window_seconds": 1.0,
                    "epoch_start_sec": 0.0, "epoch_end_sec": 1.0,
                    "epoch_basis": "MOABB Mainsah2025 interval=[0,1.0]; half-open for 200 points",
                    "ch_names": as_ch_names_lower(names), "original_ch_names": raw.ch_names,
                    "source_channel_status": {row["name"]: row["status"] for row in channels},
                    "signal_unit": "V", "original_signal_unit": {row["name"]: row["units"] for row in channels},
                    "reference": "as_distributed_no_rereference", "source_reference": sidecar.get("EEGReference"),
                    "source_header_highpass_hz": raw.info["highpass"],
                    "source_header_lowpass_hz": raw.info["lowpass"],
                    "source_hardware_filters": sidecar.get("HardwareFilters"),
                    "source_software_filters": sidecar.get("SoftwareFilters"),
                    "source_powerline_hz": sidecar.get("PowerLineFrequency"),
                    "filter": {"bandpass_hz": [0.3, 75.0], "notch_hz": 60.0, "method": "iir"},
                    "zscore_per_channel": False, "baseline_correction": False, "signal_dtype": "float64",
                }
                writer.write(key, data[:, start:end], meta)
                counts[split] += 1
                saved += 1
            print(f"[{file_index+1}/{len(records)}] {stem} split={split} saved={saved} boundary_skipped={skipped}", flush=True)
    finally:
        writer.close()
    print(f"Saved: {dict(counts)}; output={args.processed}")
    if args.max_files is None:
        (Path(args.processed) / "preprocessing_complete.json").write_text(
            json.dumps({"dataset": "NEMAR_BigP3BCI", "records": len(records),
                        "split_counts": dict(counts), "total_samples": sum(counts.values())}),
            encoding="utf-8")


if __name__ == "__main__":
    main()
