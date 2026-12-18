"""
SEED-V preprocessing for downstream use.

Pipeline follows the reference script:
    .cnt -> drop M1/M2/VEO/HEO -> resample to 200 Hz
    -> filter 0.3-75 Hz -> 50 Hz notch
    -> slice annotated trials -> 4 s windows
    -> save WebDataset-style tar shards.

Signals are saved as float64 without z-score normalization.
"""

import argparse
import os
import sys
from pathlib import Path

import mne
import numpy as np

from tar_shard_utils import TarShardWriter, as_ch_names_lower


PRETRAINING_DIR = Path(__file__).resolve().parents[1] / "Pretraining"
if str(PRETRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(PRETRAINING_DIR))
from preprocessing_SEED_for_pretraining import patch_mne_cnt_integer_overflow  # noqa: E402


DATASET_NAME = "SEED-V"
ROOT_DIR = "/media/zhangzy/Data-4T/Zhangzy/Datasets/SEED/SEED-V/EEG_raw"
OUTPUT_DIR = "/media/zhangzy/Data-4T/Zhangzy/DownstreamDataset/SEED-V"
TARGET_SFREQ = 200
WINDOW_SECONDS = 4.0
WINDOW_POINTS = int(WINDOW_SECONDS * TARGET_SFREQ)
DROP_CHANNELS = ["M1", "M2", "VEO", "HEO"]

TRIALS_OF_SESSIONS = {
    "1": {"start": [30, 132, 287, 555, 773, 982, 1271, 1628, 1730, 2025, 2227, 2435, 2667, 2932, 3204],
          "end": [102, 228, 524, 742, 920, 1240, 1568, 1697, 1994, 2166, 2401, 2607, 2901, 3172, 3359]},
    "2": {"start": [30, 299, 548, 646, 836, 1000, 1091, 1392, 1657, 1809, 1966, 2186, 2333, 2490, 2741],
          "end": [267, 488, 614, 773, 967, 1059, 1331, 1622, 1777, 1908, 2153, 2302, 2428, 2709, 2817]},
    "3": {"start": [30, 353, 478, 674, 825, 908, 1200, 1346, 1451, 1711, 2055, 2307, 2457, 2726, 2888],
          "end": [321, 418, 643, 764, 877, 1147, 1284, 1418, 1679, 1996, 2275, 2425, 2664, 2857, 3066]},
}
LABELS_OF_SESSIONS = {
    "1": [4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0],
    "2": [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
    "3": [2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0],
}

parser = argparse.ArgumentParser()
parser.add_argument("--raw", type=str, default=ROOT_DIR)
parser.add_argument("--processed", type=str, default=OUTPUT_DIR)
parser.add_argument("--samples-per-shard", type=int, default=6000)
parser.add_argument("--max-files", type=int, default=None)
args = parser.parse_args()


def parse_subject_session(file_name):
    parts = Path(file_name).stem.split("_")
    subject_id = parts[0] if parts else Path(file_name).stem
    session_index = parts[1] if len(parts) > 1 else "none"
    return subject_id, session_index


def main():
    patch_mne_cnt_integer_overflow()
    files = sorted(file_name for file_name in os.listdir(args.raw) if file_name.endswith(".cnt"))
    if not files:
        raise FileNotFoundError(f"No .cnt files found under {args.raw}")
    if args.max_files is not None:
        files = files[: args.max_files]

    shard_writer = TarShardWriter(args.processed, "seedv", args.samples_per_shard)
    total = 0
    try:
        for file_idx, file_name in enumerate(files, start=1):
            print(f"[SEED-V] file {file_idx}/{len(files)}: {file_name}")
            file_path = os.path.join(args.raw, file_name)
            raw = mne.io.read_raw_cnt(file_path, preload=True, verbose=False)
            orig_sfreq = float(raw.info["sfreq"])
            raw.drop_channels([ch for ch in DROP_CHANNELS if ch in raw.ch_names])
            raw.resample(TARGET_SFREQ, verbose=False)
            raw.filter(l_freq=0.3, h_freq=75.0, verbose=False)
            raw.notch_filter(freqs=50.0, verbose=False)

            data_matrix = raw.get_data(units="uV")
            ch_names = as_ch_names_lower(raw.ch_names)
            subject_id, session_index = parse_subject_session(file_name)
            labels = LABELS_OF_SESSIONS[session_index]

            saved = 0
            for trial_idx in range(15):
                start_sec = TRIALS_OF_SESSIONS[session_index]["start"][trial_idx]
                end_sec = TRIALS_OF_SESSIONS[session_index]["end"][trial_idx]
                start = int(start_sec * TARGET_SFREQ)
                end = int(end_sec * TARGET_SFREQ)
                trial_data = data_matrix[:, start:end]
                usable = (trial_data.shape[1] // WINDOW_POINTS) * WINDOW_POINTS
                trial_data = trial_data[:, :usable]
                if usable < WINDOW_POINTS:
                    continue
                windows = trial_data.reshape(len(ch_names), -1, WINDOW_POINTS).transpose(1, 0, 2)
                label = int(labels[trial_idx])
                for window_idx, sample in enumerate(windows):
                    sample_key = f"{Path(file_name).stem}_trial{trial_idx:02d}_window{window_idx:04d}"
                    meta = {
                        "dataset_name": DATASET_NAME,
                        "subject_id": subject_id,
                        "session_id": f"{subject_id}_{session_index}",
                        "source_file": file_name,
                        "sample_key": sample_key,
                        "dataset_default_split": "none",
                        "sample_rate": TARGET_SFREQ,
                        "original_sample_rate": orig_sfreq,
                        "n_channels": len(ch_names),
                        "n_samples": WINDOW_POINTS,
                        "window_seconds": WINDOW_SECONDS,
                        "trial_index": int(trial_idx),
                        "trial_start_sec": float(start_sec),
                        "trial_end_sec": float(end_sec),
                        "window_index_within_trial": int(window_idx),
                        "label_id": label,
                        "label_name": str(label),
                        "channel_policy": "original_eeg_drop_m1_m2_veo_heo_no_harmonization",
                        "zscore_per_channel": False,
                        "signal_dtype": "float64",
                        "ch_names": ch_names,
                    }
                    shard_writer.write(sample_key, sample, meta)
                    saved += 1
            total += saved
            print(f"[SEED-V] done {file_name}: {saved} windows")
    finally:
        shard_writer.close()

    print(f"Total saved windows: {total}")
    print(f"Output path: {args.processed}")


if __name__ == "__main__":
    main()
