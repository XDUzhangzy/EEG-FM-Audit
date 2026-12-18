"""Giga SSVEP: continuous IIR filtering, [1, 5) s epochs, 12 classes.

Population: Day1 block 1=train, Day1 block 2=val, all Day2=test.
Keep the 33 recorded EEG channels and their acquisition reference (FCz).
No normalization or baseline correction; float64, 200 Hz tar samples.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import mne
import numpy as np

from tar_shard_utils import TarShardWriter, as_ch_names_lower

RAW_DIR = "/media/zhangzy/Data-4T/Zhangzy/Datasets/Giga_SSVEP/Giga_SSVEP"
OUTPUT_DIR = "/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/Giga_SSVEP"
BANDS = ("LOW", "MID", "HIGH")
AUX = ("Respiratory", "Gyro", "Temperature", "EMG1", "EMG2", "ECG1")


def read_strings(handle, key):
    return ["".join(chr(int(c)) for c in handle[ref][()].ravel())
            for ref in handle[key][()].ravel()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=RAW_DIR)
    parser.add_argument("--processed", default=OUTPUT_DIR)
    parser.add_argument("--samples-per-shard", type=int, default=6000)
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args()
    root = Path(args.raw)
    subjects = sorted((p for p in root.glob("S*") if p.is_dir()), key=lambda p: int(p.name[1:]))
    if not subjects:
        raise FileNotFoundError(root)
    records = []
    for subject_index, subject in enumerate(subjects):
        for day in (1, 2):
            for band in BANDS:
                for block in (1, 2):
                    path = subject / f"Day{day}" / f"cnt_{band}({block}).mat"
                    marker = path.with_name(f"mrk_{band}({block}).mat")
                    if not path.is_file() or not marker.is_file():
                        raise FileNotFoundError(f"Missing cnt/mrk pair: {path}")
                    records.append((subject_index, day, band, block, path, marker))
    if args.max_files is not None:
        records = records[:args.max_files]
    writer = TarShardWriter(args.processed, "giga_ssvep", args.samples_per_shard)
    counts = Counter()
    try:
        for file_index, (subject_index, day, band, block, path, marker) in enumerate(records):
            with h5py.File(path) as f:
                names = read_strings(f, "cnt/clab")
                sfreq = float(f["cnt/fs"][()].item())
                unit = "".join(chr(int(c)) for c in f["cnt/yUnit"][()].ravel())
                data = np.asarray(f["cnt/x"][()], dtype=np.float64)
            if sfreq != 200 or data.shape[0] != len(names):
                raise ValueError(f"Unexpected sampling rate/channel axis: {path}")
            picks = [i for i, name in enumerate(names) if name not in AUX]
            if len(picks) != 33:
                raise ValueError(f"Expected 33 EEG channels: {path}")
            data = data[picks]
            if unit != "uV":
                raise ValueError(f"Unrecognized signal unit: {unit}")
            data *= 1e-6
            data = mne.filter.filter_data(data, sfreq, 0.3, 75.0, method="iir", n_jobs=1, verbose=False)
            data = mne.filter.notch_filter(data, Fs=sfreq, freqs=50.0, method="iir", n_jobs=1, verbose=False)
            with h5py.File(marker) as f:
                times = f["mrk/time"][()].ravel()
                codes = f["mrk/event/desc"][()].ravel().astype(int)
                class_names = read_strings(f, "mrk/className")
            if len(times) != len(codes) or not np.isin(codes, [1, 2, 3, 4, 5]).all():
                raise ValueError(f"Invalid markers: {marker}")
            split = "test" if day == 2 else ("train" if block == 1 else "val")
            subject_id = path.parent.parent.name
            saved = 0
            skipped = 0
            for event_index, (time, code) in enumerate(zip(times, codes)):
                if code == 5:
                    continue
                # mrk.time contains 1-based sample positions at the distributed 200 Hz rate.
                onset_sec = (float(time) - 1.0) / sfreq
                onset = int(round(onset_sec * sfreq))
                start = onset + 200
                end = start + 800
                if start < 0 or end > data.shape[1]:
                    skipped += 1
                    continue
                label = BANDS.index(band) * 4 + code - 1
                key = f"{subject_id}_day{day}_{band.lower()}_block{block}_event{event_index:04d}"
                meta = {
                    "dataset_name": "Giga_SSVEP", "subject_id": subject_id,
                    "subject_index": subject_index, "subject_number": int(subject_id[1:]),
                    "session_id": f"Day{day}", "day_id": f"Day{day}", "day_index": day - 1,
                    "run_id": f"{band}({block})", "run_index": BANDS.index(band) * 2 + block - 1,
                    "band": band, "band_index": BANDS.index(band), "block_index": block - 1,
                    "trial_index": saved, "event_index": event_index,
                    "onset_sec": onset_sec, "onset_sample_resampled": onset,
                    "original_marker_time": float(time), "original_marker_sample_rate": sfreq,
                    "original_marker_time_unit": "samples_1_based",
                    "original_label": int(code), "original_label_name": class_names[code - 1],
                    "position_label_id": int(code - 1), "label_id": int(label),
                    "label_name": f"{band}_{class_names[code - 1]}", "n_classes": 12,
                    "source_file": str(path.relative_to(root)), "marker_file": str(marker.relative_to(root)),
                    "sample_key": key, "dataset_default_split": "none", "population_split": split,
                    "population_split_basis": "Day1 block1=train; Day1 block2=val; Day2 all=test",
                    "sample_rate": 200, "original_sample_rate": sfreq,
                    "acquisition_sample_rate": 1000, "n_channels": 33, "n_samples": 800,
                    "window_seconds": 4.0, "epoch_start_sec": 1.0, "epoch_end_sec": 5.0,
                    "ch_names": as_ch_names_lower([names[i] for i in picks]),
                    "original_ch_names": names, "dropped_aux_channels": list(AUX),
                    "signal_unit": "V", "original_signal_unit": unit,
                    "reference": "acquisition_FCz_no_rereference",
                    "filter": {"bandpass_hz": [0.3, 75.0], "notch_hz": 50.0, "method": "iir"},
                    "zscore_per_channel": False, "baseline_correction": False, "signal_dtype": "float64",
                }
                writer.write(key, data[:, start:end], meta)
                counts[split] += 1
                saved += 1
            print(f"[{file_index+1}/{len(records)}] {path.relative_to(root)} split={split} saved={saved} boundary_skipped={skipped}", flush=True)
    finally:
        writer.close()
    print(f"Saved: {dict(counts)}; output={args.processed}")
    if args.max_files is None:
        (Path(args.processed) / "preprocessing_complete.json").write_text(
            json.dumps({"dataset": "Giga_SSVEP", "records": len(records),
                        "split_counts": dict(counts), "total_samples": sum(counts.values())}),
            encoding="utf-8")


if __name__ == "__main__":
    main()
