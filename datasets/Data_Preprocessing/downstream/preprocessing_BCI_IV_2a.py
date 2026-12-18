"""
BCI Competition IV 2a preprocessing for downstream use.

Pipeline:
    .gdf -> filter 0.3-75 Hz -> 50 Hz notch
    -> resample 250 Hz to 200 Hz
    -> extract [2, 6) seconds after event 768
    -> read labels from labels/*.mat
    -> WebDataset-style tar shards.

Each sample inside a shard contains:
    <sample_key>.signal.npy
    <sample_key>.json

Notes:
    - Signals are saved as float64.
    - No z-score or other normalization is applied.
    - No 60-channel harmonization is applied.
    - The original T/E split is recorded in metadata as dataset_default_split.
"""

import argparse
import os
import warnings
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

from tar_shard_utils import TarShardWriter


parser = argparse.ArgumentParser()
parser.add_argument(
    "--raw",
    type=str,
    default="/media/zhangzy/Data-4T/Zhangzy/Datasets/BCI_Competition/BCI_Comp_IV_2a/dataset",
    help="Raw .gdf data directory",
)
parser.add_argument(
    "--labels",
    type=str,
    default="/media/zhangzy/Data-4T/Zhangzy/Datasets/BCI_Competition/BCI_Comp_IV_2a/labels",
    help="Label .mat directory",
)
parser.add_argument(
    "--processed",
    type=str,
    default="/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/BCI-IV-2a",
    help="Output tar shard directory",
)
parser.add_argument(
    "--samples-per-shard",
    type=int,
    default=6000,
    help="Maximum number of samples per tar shard",
)
args = parser.parse_args()

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", message="Channel names are not unique.*", category=RuntimeWarning)

DATASET_NAME = "BCI-IV-2a"
RAW_SFREQ = 250
TARGET_SFREQ = 200
TRIAL_START_EVENT = 768
WINDOW_START_SEC = 2.0
WINDOW_END_SEC = 6.0
WINDOW_SECONDS = WINDOW_END_SEC - WINDOW_START_SEC
WINDOW_POINTS = int(WINDOW_SECONDS * TARGET_SFREQ)

BCI_IV_2A_CH_NAMES = [
    "fz", "fc3", "fc1", "fcz", "fc2", "fc4",
    "c5", "c3", "c1", "cz", "c2", "c4", "c6",
    "cp3", "cp1", "cpz", "cp2", "cp4",
    "p1", "pz", "p2", "poz",
]

LABEL_ID_TO_NAME = {
    0: "left_hand",
    1: "right_hand",
    2: "feet",
    3: "tongue",
}


def load_trial_labels(label_dir, gdf_file_name):
    label_file = os.path.join(label_dir, gdf_file_name.replace(".gdf", ".mat"))
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Label file not found: {label_file}")

    mat = loadmat(label_file)
    if "classlabel" not in mat:
        raise KeyError(f"'classlabel' not found in {label_file}")

    labels_original = np.asarray(mat["classlabel"]).reshape(-1).astype(np.int64)
    labels_zero_based = labels_original - 1
    return labels_zero_based, labels_original


def get_dataset_default_split(file_name):
    stem = Path(file_name).stem
    if stem.endswith("T"):
        return "train"
    if stem.endswith("E"):
        return "test"
    return "none"


def parse_subject_id(file_name):
    return Path(file_name).stem[:3]


def get_trial_start_code(event_id, file_name):
    for desc, code in event_id.items():
        if desc.isdigit() and int(desc) == TRIAL_START_EVENT:
            return code
    raise RuntimeError(f"event {TRIAL_START_EVENT} not found in event_id for {file_name}")


def process_file(gdf_path, label_dir, shard_writer):
    file_name = gdf_path.name
    dataset_default_split = get_dataset_default_split(file_name)
    subject_id = parse_subject_id(file_name)

    print(f"Processing {file_name} ({dataset_default_split})...")
    raw = mne.io.read_raw_gdf(str(gdf_path), preload=True, verbose="ERROR")
    raw.pick("eeg")

    raw.filter(l_freq=0.3, h_freq=75.0, verbose=False)
    raw.notch_filter(freqs=50.0, verbose=False)
    raw.resample(TARGET_SFREQ, verbose=False)

    raw_data = raw.get_data(units="uV")[: len(BCI_IV_2A_CH_NAMES)]
    ch_names_lower = list(BCI_IV_2A_CH_NAMES)

    events, event_id = mne.events_from_annotations(raw)
    print(f"Events found after resampling: {events.shape[0]}")
    trial_labels, trial_labels_original = load_trial_labels(label_dir, file_name)

    try:
        trial_start_code = get_trial_start_code(event_id, file_name)
    except RuntimeError as exc:
        print(f"Warning: {exc}. Skipping.")
        return 0

    trial_events = [int(event[0]) for event in events if event[2] == trial_start_code]
    print(f"Usable 768 trial events: {len(trial_events)}")
    if len(trial_events) != len(trial_labels):
        print(
            f"Warning: 768 event count ({len(trial_events)}) does not match label count "
            f"({len(trial_labels)}) in {file_name}. Using the minimum count."
        )

    num_trials = min(len(trial_events), len(trial_labels))
    saved = 0
    for trial_idx in range(num_trials):
        start_idx = trial_events[trial_idx]
        label_id = int(trial_labels[trial_idx])
        label_original = int(trial_labels_original[trial_idx])
        window_start = start_idx + int(WINDOW_START_SEC * TARGET_SFREQ)
        window_end = start_idx + int(WINDOW_END_SEC * TARGET_SFREQ)
        if window_end > raw_data.shape[-1]:
            print(f"Warning: trial window exceeds signal length in {file_name}, trial {trial_idx}. Skipping.")
            continue

        signal = raw_data[:, window_start:window_end]
        if signal.shape != (len(ch_names_lower), WINDOW_POINTS):
            print(f"Warning: unexpected signal shape {signal.shape} in {file_name}, trial {trial_idx}. Skipping.")
            continue

        sample_key = f"{gdf_path.stem}_trial{trial_idx:03d}"
        meta = {
            "dataset_name": DATASET_NAME,
            "subject_id": subject_id,
            "session_id": gdf_path.stem,
            "source_file": file_name,
            "sample_key": sample_key,
            "dataset_default_split": dataset_default_split,
            "sample_rate": TARGET_SFREQ,
            "original_sample_rate": RAW_SFREQ,
            "n_channels": len(ch_names_lower),
            "n_samples": WINDOW_POINTS,
            "window_seconds": WINDOW_SECONDS,
            "event_code": TRIAL_START_EVENT,
            "trial_index": trial_idx,
            "label_id": label_id,
            "label_original": label_original,
            "label_name": LABEL_ID_TO_NAME.get(label_id, "unknown"),
            "trial_event_sample": start_idx,
            "window_start_sec_after_event": WINDOW_START_SEC,
            "window_end_sec_after_event": WINDOW_END_SEC,
            "channel_policy": "original_22_eeg_no_harmonization",
            "zscore_per_channel": False,
            "signal_dtype": "float64",
            "ch_names": ch_names_lower,
        }
        shard_writer.write(sample_key, signal, meta)
        saved += 1

    print(f"{file_name}: saved {saved} trials.")
    return saved


def main():
    raw_dir = Path(args.raw)
    label_dir = Path(args.labels)
    save_path = Path(args.processed)

    gdf_files = sorted(raw_dir.glob("*.gdf"))
    if not gdf_files:
        raise FileNotFoundError(f"No .gdf files found under {raw_dir}")

    os.makedirs(str(save_path), exist_ok=True)
    shard_writer = TarShardWriter(save_path, "bci_iv_2a", args.samples_per_shard)

    total_trials = 0
    processed_files = 0
    try:
        for gdf_path in gdf_files:
            try:
                saved = process_file(gdf_path, label_dir, shard_writer)
                total_trials += saved
                processed_files += 1
                shard_info = shard_writer.get_progress_info()
                print(
                    "Shard %s: %d/%d"
                    % (
                        shard_info["shard_name"],
                        shard_info["samples_in_shard"],
                        shard_info["samples_per_shard"],
                    )
                )
            except Exception as exc:
                print(f"Failed on {gdf_path.name}: {exc}")
    finally:
        shard_writer.close()

    print("========================================")
    print(f"Processed files: {processed_files}/{len(gdf_files)}")
    print(f"Total saved trials: {total_trials}")
    print(f"Output path: {save_path}")


if __name__ == "__main__":
    main()
