"""
PhysioNet P300 speller preprocessing for downstream use.

Pipeline:
    EDF+ recordings -> EARL/EARR reference -> keep 64 scalp EEG channels
    -> 0.3-75 Hz band-pass -> 50 Hz notch -> resample 2048 Hz to 200 Hz
    -> epoch [-0.7, 1.3) s relative to each row/column intensification
    -> save WebDataset-style tar shards.

Each epoch is labeled as binary target/non-target:
    label_id = 1 if the flashed row/column contains the target character,
    label_id = 0 otherwise.

Signals are saved as float64 without z-score normalization.
"""

import argparse
import os
import re
from pathlib import Path

import mne
import numpy as np

from tar_shard_utils import TarShardWriter, as_ch_names_lower


DATASET_NAME = "PhysioNet-P3"
RAW_DIR = "/media/zhangzy/Data-4T/Zhangzy/Datasets/PhysioNet-P3/files"
OUTPUT_DIR = "/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/PhysioNet-P3"

ORIG_SFREQ = 2048
TARGET_SFREQ = 200
EPOCH_START = -0.7
EPOCH_END = 1.3
EPOCH_SECONDS = EPOCH_END - EPOCH_START
EPOCH_POINTS = int(EPOCH_SECONDS * TARGET_SFREQ)

REFERENCE_CHANNELS = ("EARL", "EARR")
EOG_CHANNELS = ("VEOGL", "VEOGR", "HEOGL", "HEOGR")
AUX_CHANNELS = REFERENCE_CHANNELS + EOG_CHANNELS

TARGET_RE = re.compile(r"^#Tgt(?P<char>.)_RC(?P<run>\d+)_SOA(?P<soa>\d+)$")
FLASH_RE = re.compile(r"^[A-Z0-9_]{6}$")


parser = argparse.ArgumentParser()
parser.add_argument("--raw", type=str, default=RAW_DIR)
parser.add_argument("--processed", type=str, default=OUTPUT_DIR)
parser.add_argument("--samples-per-shard", type=int, default=6000)
parser.add_argument("--l-freq", type=float, default=0.3)
parser.add_argument("--h-freq", type=float, default=75.0)
parser.add_argument("--notch-freq", type=float, default=50.0)
parser.add_argument("--max-files", type=int, default=None)
args = parser.parse_args()


def list_edf_files(raw_dir):
    return sorted(Path(raw_dir).glob("s*/rc*.edf"))


def parse_subject_run(edf_path):
    subject_id = edf_path.parent.name
    run_id = edf_path.stem
    return subject_id, run_id


def parse_target_annotation(raw):
    for annotation in raw.annotations:
        match = TARGET_RE.match(str(annotation["description"]))
        if match is not None:
            return match.group("char"), match.group("run"), match.group("soa")
    raise RuntimeError("Could not find #Tgt*_RC*_SOA* annotation")


def preprocess_raw(edf_path):
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)

    missing_aux = [ch for ch in AUX_CHANNELS if ch not in raw.ch_names]
    if missing_aux:
        raise RuntimeError(f"{edf_path} is missing expected auxiliary channels: {missing_aux}")

    channel_types = {ch: "eog" for ch in EOG_CHANNELS}
    channel_types.update({ch: "misc" for ch in REFERENCE_CHANNELS})
    raw.set_channel_types(channel_types, verbose=False)

    eeg_ch_names = [ch for ch in raw.ch_names if ch not in AUX_CHANNELS]
    if len(eeg_ch_names) != 64:
        raise RuntimeError(f"Expected 64 scalp EEG channels in {edf_path}, got {len(eeg_ch_names)}")

    eeg = raw.copy().pick(eeg_ch_names).get_data()
    ref = raw.copy().pick(list(REFERENCE_CHANNELS)).get_data().mean(axis=0, keepdims=True)
    eeg = eeg - ref

    eeg = mne.filter.filter_data(
        eeg,
        sfreq=raw.info["sfreq"],
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        method="iir",
        n_jobs=1,
        verbose=False,
    )
    eeg = mne.filter.notch_filter(
        eeg,
        Fs=raw.info["sfreq"],
        freqs=args.notch_freq,
        method="iir",
        n_jobs=1,
        verbose=False,
    )
    eeg = mne.filter.resample(
        eeg,
        down=int(raw.info["sfreq"]),
        up=TARGET_SFREQ,
        axis=1,
        verbose=False,
    )
    return raw, eeg, as_ch_names_lower(eeg_ch_names)


def iter_flash_epochs(raw, eeg, target_char):
    start_offset = int(round(EPOCH_START * TARGET_SFREQ))
    onset_scale = TARGET_SFREQ / raw.info["sfreq"]

    for annotation_index, annotation in enumerate(raw.annotations):
        description = str(annotation["description"])
        if FLASH_RE.match(description) is None:
            continue

        onset_sample_original = int(round(float(annotation["onset"]) * raw.info["sfreq"]))
        onset_sample_resampled = int(round(float(annotation["onset"]) * onset_scale * raw.info["sfreq"]))
        start = onset_sample_resampled + start_offset
        end = start + EPOCH_POINTS
        if start < 0 or end > eeg.shape[1]:
            continue

        epoch = eeg[:, start:end]
        if epoch.shape != (64, EPOCH_POINTS):
            continue

        label = int(target_char in description)
        yield annotation_index, description, onset_sample_original, onset_sample_resampled, label, epoch


def main():
    edf_files = list_edf_files(args.raw)
    if not edf_files:
        raise FileNotFoundError(f"No EDF files found under {args.raw}")
    if args.max_files is not None:
        edf_files = edf_files[: args.max_files]

    shard_writer = TarShardWriter(args.processed, "physionet_p3", args.samples_per_shard)
    total = 0
    try:
        for file_idx, edf_path in enumerate(edf_files, start=1):
            subject_id, run_id = parse_subject_run(edf_path)
            print(f"[PhysioNet-P3] file {file_idx}/{len(edf_files)}: {edf_path.relative_to(args.raw)}")

            raw, eeg, ch_names = preprocess_raw(edf_path)
            target_char, target_run, soa_tag = parse_target_annotation(raw)

            file_saved = 0
            for flash_idx, flash_group, onset_orig, onset_resampled, label, epoch in iter_flash_epochs(
                raw, eeg, target_char
            ):
                sample_key = f"{subject_id}_{run_id}_flash{file_saved:04d}"
                meta = {
                    "dataset_name": DATASET_NAME,
                    "subject_id": subject_id,
                    "session_id": run_id,
                    "source_file": str(edf_path.relative_to(args.raw)),
                    "sample_key": sample_key,
                    "dataset_default_split": "none",
                    "sample_rate": TARGET_SFREQ,
                    "original_sample_rate": int(raw.info["sfreq"]),
                    "n_channels": len(ch_names),
                    "n_samples": EPOCH_POINTS,
                    "window_seconds": EPOCH_SECONDS,
                    "epoch_start_sec": EPOCH_START,
                    "epoch_end_sec": EPOCH_END,
                    "target_char": target_char,
                    "target_run": target_run,
                    "soa_tag": soa_tag,
                    "flash_group": flash_group,
                    "annotation_index": int(flash_idx),
                    "trial_index": int(file_saved),
                    "onset_sample_original": int(onset_orig),
                    "onset_sample_resampled": int(onset_resampled),
                    "label_id": int(label),
                    "label_name": "target" if label == 1 else "non_target",
                    "reference": "average_EARL_EARR",
                    "dropped_aux_channels": list(AUX_CHANNELS),
                    "channel_policy": "original_64_scalp_eeg_no_harmonization",
                    "zscore_per_channel": False,
                    "signal_dtype": "float64",
                    "ch_names": ch_names,
                }
                shard_writer.write(sample_key, epoch, meta)
                file_saved += 1

            total += file_saved
            print(f"[PhysioNet-P3] done {edf_path.name}: {file_saved} flashes")
    finally:
        shard_writer.close()

    print(f"Total saved epochs: {total}")
    print(f"Output path: {args.processed}")


if __name__ == "__main__":
    main()
