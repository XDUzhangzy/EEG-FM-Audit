"""
RSVP Tsinghua preprocessing for downstream use.

Pipeline follows the reference script:
    Sa/Sb continuous data -> 0.3-75 Hz band-pass -> 50 Hz notch
    -> resample 1000 Hz to 200 Hz -> epoch [-0.2, 0.8] s
    -> save WebDataset-style tar shards.

Signals are saved as float64 without z-score normalization.
"""

import argparse
import os
from pathlib import Path

import mne
import numpy as np
import scipy.io

from tar_shard_utils import TarShardWriter


DATASET_NAME = "RSVP_Tsinghua"
DATA_DIR = "/media/zhangzy/Data-4T/Zhangzy/Datasets/RSVP/RSVP_Tsinghua_new/origin_data"
OUTPUT_DIR = "/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/RSVP"
CHANNEL_LOC_PATH = "/media/zhangzy/Data-4T/Zhangzy/Datasets/RSVP/RSVP_Tsinghua_new/code/62-channels.loc"

ORIG_FS = 1000
TARGET_FS = 200
EPOCH_START = -0.2
EPOCH_END = 0.8
EPOCH_SECONDS = EPOCH_END - EPOCH_START
EPOCH_POINTS = int(EPOCH_SECONDS * TARGET_FS)
NUM_CHANNELS = 62

parser = argparse.ArgumentParser()
parser.add_argument("--raw", type=str, default=DATA_DIR)
parser.add_argument("--channel-loc", type=str, default=CHANNEL_LOC_PATH)
parser.add_argument("--processed", type=str, default=OUTPUT_DIR)
parser.add_argument("--samples-per-shard", type=int, default=6000)
args = parser.parse_args()


def load_channel_names(loc_path):
    ch_names = []
    with open(loc_path, "r") as file_obj:
        for line in file_obj:
            parts = line.split()
            if parts:
                ch_names.append(parts[-1].lower())
    if len(ch_names) != NUM_CHANNELS:
        raise RuntimeError(f"Expected {NUM_CHANNELS} channel names, got {len(ch_names)} from {loc_path}")
    return ch_names


def get_reference_split(file_name):
    group_idx = int(file_name.split("D")[0][1:])
    if group_idx <= 3:
        return "train"
    if group_idx <= 5:
        return "val"
    return "test"


def preprocess_continuous_signal(eeg):
    eeg = np.asarray(eeg, dtype=np.float64)
    eeg = mne.filter.filter_data(eeg, sfreq=ORIG_FS, l_freq=0.3, h_freq=75.0, verbose=False)
    eeg = mne.filter.notch_filter(eeg, Fs=ORIG_FS, freqs=50.0, verbose=False)
    eeg = mne.filter.resample(eeg, down=ORIG_FS, up=TARGET_FS, axis=1, verbose=False)
    return eeg


def parse_group_day(file_name):
    stem = Path(file_name).stem
    group = stem.split("D")[0]
    day = "D" + stem.split("D")[1] if "D" in stem else "none"
    return group, day


def process_subject_block(subject_data, ch_names):
    eeg = np.asarray(subject_data[:NUM_CHANNELS, :], dtype=np.float64)
    trigger_channel = subject_data[NUM_CHANNELS, :]
    trigger_indices_orig = np.where((trigger_channel == 1) | (trigger_channel == 2))[0]
    labels = (2 - trigger_channel[trigger_indices_orig]).astype(int)

    eeg = preprocess_continuous_signal(eeg)
    trigger_indices = np.round(trigger_indices_orig * TARGET_FS / ORIG_FS).astype(int)
    start_offset = int(EPOCH_START * TARGET_FS)

    samples = []
    metas = []
    for trigger_idx_orig, trigger_idx, label in zip(trigger_indices_orig, trigger_indices, labels):
        start = int(trigger_idx + start_offset)
        end = start + EPOCH_POINTS
        if start < 0 or end > eeg.shape[1]:
            continue
        sample = eeg[:, start:end]
        if sample.shape != (len(ch_names), EPOCH_POINTS):
            continue
        samples.append(sample)
        metas.append(
            {
                "trigger_sample_original": int(trigger_idx_orig),
                "trigger_sample_resampled": int(trigger_idx),
                "label_id": int(label),
            }
        )
    return samples, metas


def main():
    files = sorted(file_name for file_name in os.listdir(args.raw) if file_name.endswith(".mat"))
    if not files:
        raise FileNotFoundError(f"No .mat files found under {args.raw}")
    ch_names = load_channel_names(args.channel_loc)

    shard_writer = TarShardWriter(args.processed, "rsvp_tsinghua", args.samples_per_shard)
    total = 0
    try:
        for file_idx, file_name in enumerate(files, start=1):
            reference_split = get_reference_split(file_name)
            group_id, day_id = parse_group_day(file_name)
            print(f"[RSVP_Tsinghua] file {file_idx}/{len(files)}: {file_name}")
            mat = scipy.io.loadmat(os.path.join(args.raw, file_name))
            file_saved = 0

            for subject_tag in ["Sa", "Sb"]:
                subject_cells = mat[subject_tag]
                subject_id = f"{group_id}_{subject_tag}"
                for block_idx in range(subject_cells.shape[1]):
                    subject_data = subject_cells[0, block_idx]
                    samples, sample_metas = process_subject_block(subject_data, ch_names)
                    for sample_idx, (sample, sample_meta) in enumerate(zip(samples, sample_metas)):
                        sample_key = f"{Path(file_name).stem}_{subject_tag}_b{block_idx + 1:02d}_{sample_idx:05d}"
                        meta = {
                            "dataset_name": DATASET_NAME,
                            "subject_id": subject_id,
                            "session_id": f"{Path(file_name).stem}_{subject_tag}",
                            "source_file": file_name,
                            "sample_key": sample_key,
                            "dataset_default_split": "none",
                            "reference_split": reference_split,
                            "sample_rate": TARGET_FS,
                            "original_sample_rate": ORIG_FS,
                            "n_channels": len(ch_names),
                            "n_samples": EPOCH_POINTS,
                            "window_seconds": EPOCH_SECONDS,
                            "group_id": group_id,
                            "day_id": day_id,
                            "subject_tag": subject_tag,
                            "block_index": int(block_idx + 1),
                            "trial_index": int(sample_idx),
                            "epoch_start_sec": EPOCH_START,
                            "epoch_end_sec": EPOCH_END,
                            "label_id": int(sample_meta["label_id"]),
                            "label_name": str(int(sample_meta["label_id"])),
                            "trigger_sample_original": sample_meta["trigger_sample_original"],
                            "trigger_sample_resampled": sample_meta["trigger_sample_resampled"],
                            "channel_policy": "original_62_eeg_no_harmonization",
                            "zscore_per_channel": False,
                            "signal_dtype": "float64",
                            "ch_names": ch_names,
                        }
                        shard_writer.write(sample_key, sample, meta)
                        file_saved += 1
            total += file_saved
            print(f"[RSVP_Tsinghua] done {file_name}: {file_saved} epochs")
    finally:
        shard_writer.close()

    print(f"Total saved epochs: {total}")
    print(f"Output path: {args.processed}")


if __name__ == "__main__":
    main()
