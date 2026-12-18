"""
SSVEP 40-class beta-range speller preprocessing with 0.3 Hz low cutoff for downstream use.

Pipeline:
    raw MATLAB files -> average M1/M2 reference -> keep 31 scalp EEG channels
    -> 0.3-89 Hz band-pass + 60 Hz notch on the full [-2, 5] s epoch
    -> resample 1024 Hz to 200 Hz
    -> crop stimulus interval [0, 5) s -> save WebDataset-style tar shards.

Signals are saved as float64 without z-score normalization.
"""

import argparse
from pathlib import Path

import mne
import numpy as np
import scipy.io

from tar_shard_utils import TarShardWriter, as_ch_names_lower


DATASET_NAME = "Kim2025"
RAW_DIR = "/media/zhangzy/Data-4T/Zhangzy/Datasets/SSVEP_40class_dataset/SSVEP_data"
OUTPUT_DIR = "/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/SSVEP_40class"

ORIG_SFREQ = 1024
TARGET_SFREQ = 200
RAW_WINDOW_MS = (-2000, 5000)
EPOCH_START_SEC = 0.0
EPOCH_END_SEC = 5.0
EPOCH_SECONDS = EPOCH_END_SEC - EPOCH_START_SEC
EPOCH_POINTS = int(EPOCH_SECONDS * TARGET_SFREQ)
N_EEG_CHANNELS = 31
AUX_CHANNELS = ("M1", "M2")


parser = argparse.ArgumentParser()
parser.add_argument("--raw", type=str, default=RAW_DIR)
parser.add_argument("--processed", type=str, default=OUTPUT_DIR)
parser.add_argument("--samples-per-shard", type=int, default=6000)
parser.add_argument("--l-freq", type=float, default=0.3)
parser.add_argument("--h-freq", type=float, default=89.0)
parser.add_argument("--notch-freq", type=float, default=60.0)
parser.add_argument("--max-files", type=int, default=None)
args = parser.parse_args()


def list_mat_files(raw_dir):
    return sorted(Path(raw_dir).glob("raw_eeg_ssvep_subj_*.mat"))


def load_subject_file(mat_path):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    if "eeg" not in mat:
        raise RuntimeError(f"{mat_path} does not contain an 'eeg' struct")
    eeg = mat["eeg"]
    data = np.asarray(eeg.data, dtype=np.float64)
    if data.shape != (33, 7168, 40, 6):
        raise RuntimeError(f"Unexpected eeg.data shape in {mat_path}: {data.shape}")

    ch_names = [str(ch) for ch in np.asarray(eeg.chan_locs).tolist()]
    if len(ch_names) != 33:
        raise RuntimeError(f"Expected 33 channel names in {mat_path}, got {len(ch_names)}")
    if tuple(ch_names[-2:]) != AUX_CHANNELS:
        raise RuntimeError(f"Expected trailing M1/M2 channels in {mat_path}, got {ch_names[-2:]}")

    freqs = np.asarray(eeg.freq, dtype=np.float64)
    phases = np.asarray(eeg.phase, dtype=np.float64)
    if freqs.shape[0] != 40 or phases.shape[0] != 40:
        raise RuntimeError(f"Expected 40 frequencies/phases in {mat_path}")

    window_ms = tuple(int(x) for x in np.asarray(eeg.window).tolist())
    if window_ms != RAW_WINDOW_MS:
        raise RuntimeError(f"Expected raw window {RAW_WINDOW_MS} ms in {mat_path}, got {window_ms}")

    subject_id = str(getattr(eeg, "subj", mat_path.stem.split("_")[-1]))
    return data, ch_names, freqs, phases, window_ms, subject_id


def preprocess_trial(trial_33ch):
    eeg = np.asarray(trial_33ch[:N_EEG_CHANNELS, :], dtype=np.float64)
    mastoid_ref = np.asarray(trial_33ch[N_EEG_CHANNELS:, :], dtype=np.float64).mean(axis=0, keepdims=True)
    eeg = eeg - mastoid_ref

    eeg = mne.filter.filter_data(
        eeg,
        sfreq=ORIG_SFREQ,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        method="iir",
        n_jobs=1,
        verbose=False,
    )
    if args.notch_freq is not None:
        eeg = mne.filter.notch_filter(
            eeg,
            Fs=ORIG_SFREQ,
            freqs=args.notch_freq,
            method="iir",
            n_jobs=1,
            verbose=False,
        )

    eeg = mne.filter.resample(
        eeg,
        down=ORIG_SFREQ,
        up=TARGET_SFREQ,
        axis=1,
        verbose=False,
    )

    raw_start_sec = RAW_WINDOW_MS[0] / 1000.0
    crop_start = int(round((EPOCH_START_SEC - raw_start_sec) * TARGET_SFREQ))
    crop_end = crop_start + EPOCH_POINTS
    eeg = eeg[:, crop_start:crop_end]
    if eeg.shape != (N_EEG_CHANNELS, EPOCH_POINTS):
        raise RuntimeError(f"Unexpected cropped trial shape: {eeg.shape}")
    return eeg


def main():
    mat_files = list_mat_files(args.raw)
    if not mat_files:
        raise FileNotFoundError(f"No raw_eeg_ssvep_subj_*.mat files found under {args.raw}")
    if args.max_files is not None:
        mat_files = mat_files[: args.max_files]

    shard_writer = TarShardWriter(args.processed, "ssvep_40class", args.samples_per_shard)
    total = 0
    try:
        for file_idx, mat_path in enumerate(mat_files, start=1):
            print(f"[SSVEP_40class] file {file_idx}/{len(mat_files)}: {mat_path.name}")
            data, ch_names_all, freqs, phases, window_ms, subject_id = load_subject_file(mat_path)
            ch_names = as_ch_names_lower(ch_names_all[:N_EEG_CHANNELS])

            file_saved = 0
            for target_idx in range(data.shape[2]):
                label_id = int(target_idx)
                for block_idx in range(data.shape[3]):
                    trial_33ch = data[:, :, target_idx, block_idx]
                    sample = preprocess_trial(trial_33ch)
                    sample_key = f"{subject_id}_target{target_idx + 1:02d}_block{block_idx + 1:02d}"
                    meta = {
                        "dataset_name": DATASET_NAME,
                        "subject_id": subject_id,
                        "session_id": f"block{block_idx + 1:02d}",
                        "source_file": mat_path.name,
                        "sample_key": sample_key,
                        "dataset_default_split": "none",
                        "sample_rate": TARGET_SFREQ,
                        "original_sample_rate": ORIG_SFREQ,
                        "n_channels": len(ch_names),
                        "n_samples": EPOCH_POINTS,
                        "window_seconds": EPOCH_SECONDS,
                        "raw_window_ms": list(window_ms),
                        "epoch_start_sec": EPOCH_START_SEC,
                        "epoch_end_sec": EPOCH_END_SEC,
                        "target_index": int(target_idx + 1),
                        "block_index": int(block_idx + 1),
                        "trial_index": int(file_saved),
                        "label_id": label_id,
                        "label_name": str(label_id),
                        "stim_frequency_hz": float(freqs[target_idx]),
                        "stim_phase_rad": float(phases[target_idx]),
                        "reference": "average_M1_M2",
                        "dropped_aux_channels": list(AUX_CHANNELS),
                        "channel_policy": "31_eeg_mastoid_rereferenced_no_harmonization",
                        "filter": {
                            "bandpass_hz": [args.l_freq, args.h_freq],
                            "notch_hz": args.notch_freq,
                        },
                        "zscore_per_channel": False,
                        "signal_dtype": "float64",
                        "ch_names": ch_names,
                    }
                    shard_writer.write(sample_key, sample, meta)
                    file_saved += 1

            total += file_saved
            print(f"[SSVEP_40class] done {mat_path.name}: {file_saved} trials")
    finally:
        shard_writer.close()

    print(f"Total saved trials: {total}")
    print(f"Output path: {args.processed}")


if __name__ == "__main__":
    main()
