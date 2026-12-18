"""
TSU SSVEP preprocessing script for pretraining.

Processing order:
    load 6 s epoch
    -> harmonize channels to target-60
    -> 0.3-75 Hz bandpass filter
    -> 50 Hz notch filter
    -> resample 250 Hz to 200 Hz
    -> keep the 5 s stimulation interval
    -> export two 4 s windows: [0 s, 4 s] and [1 s, 5 s]
    -> z-score per channel per window

Output format:
    WebDataset-style tar shards.

Each sample inside a shard contains:
    <sample_key>.signal.npy
    <sample_key>.json
"""

import io
import json
import os
import re
import tarfile
from pathlib import Path
from typing import Dict, List

import mne
import numpy as np
from mne.filter import resample as mne_resample
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm

from channel_harmonization import (
    TARGET_60_CHS,
    TARGET_60_CHS_LOWER,
    align_signal_to_target,
    format_alignment_log,
    summarize_alignment,
)


RAW_DATA_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/Datasets/TSU_SSVEP")
CHANNEL_LOC_PATH = RAW_DATA_PATH / "64-channels.loc"
FREQ_PHASE_PATH = RAW_DATA_PATH / "Freq_Phase.mat"
SUB_INFO_PATH = RAW_DATA_PATH / "Sub_info.txt"
SAVE_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/PretrainingDataset/TSU_SSVEP_webdataset")

# preprocessing parameters
l_freq = 0.3
h_freq = 75.0
notch_freq = 50.0
orig_sfreq = 250
rsfreq = 200
epoch_seconds = 6.0
stimulus_seconds = 5.0
window_seconds = 4.0
epoch_length = int(epoch_seconds * orig_sfreq)  # 1500
resampled_epoch_length = int(epoch_seconds * rsfreq)  # 1200
window_length = int(window_seconds * rsfreq)  # 800

# The stored epoch is [-0.5 s, +5.5 s] around stimulation onset.
# We first keep the 5 s stimulation interval [0 s, 5 s], then export
# two 4 s windows relative to stimulation onset: [0 s, 4 s] and [1 s, 5 s].
stim_start_idx = int(0.5 * rsfreq)  # 100
stim_end_idx = stim_start_idx + int(stimulus_seconds * rsfreq)  # 1100
stim_length = stim_end_idx - stim_start_idx  # 1000
window_specs = [
    {"tag": "w0_4", "start_idx": 0, "end_idx": window_length, "relative_seconds": [0.0, 4.0]},
    {"tag": "w1_5", "start_idx": int(1.0 * rsfreq), "end_idx": int(5.0 * rsfreq), "relative_seconds": [1.0, 5.0]},
]

dataset_name = "TSU-SSVEP"
samples_per_shard = 4000


class TarShardWriter:
    def __init__(self, output_dir, prefix, max_count):
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.max_count = max_count
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tar = None
        self.shard_id = self._find_last_shard_id()
        self.count_in_shard = 0
        self.current_shard_name = None
        self._open_new_shard()

    def _find_last_shard_id(self):
        existing = sorted(self.output_dir.glob("%s-*.tar" % self.prefix))
        if not existing:
            return -1
        last_name = existing[-1].stem
        try:
            return int(last_name.rsplit("-", 1)[-1])
        except ValueError:
            return -1

    def _open_new_shard(self):
        if self.tar is not None:
            self.tar.close()
        self.shard_id += 1
        shard_path = self.output_dir / ("%s-%06d.tar" % (self.prefix, self.shard_id))
        self.tar = tarfile.open(shard_path, "w")
        self.count_in_shard = 0
        self.current_shard_name = shard_path.name

    def _add_bytes(self, arcname, payload):
        info = tarfile.TarInfo(name=arcname)
        info.size = len(payload)
        self.tar.addfile(info, io.BytesIO(payload))

    def write(self, sample_key, signal, meta):
        if self.count_in_shard >= self.max_count:
            self._open_new_shard()

        signal_buffer = io.BytesIO()
        np.save(signal_buffer, signal.astype(np.float16), allow_pickle=False)
        self._add_bytes("%s.signal.npy" % sample_key, signal_buffer.getvalue())
        self._add_bytes(
            "%s.json" % sample_key,
            json.dumps(meta, ensure_ascii=True).encode("utf-8"),
        )
        self.count_in_shard += 1

    def close(self):
        if self.tar is not None:
            self.tar.close()
            self.tar = None

    def get_progress_info(self):
        return {
            "shard_name": self.current_shard_name,
            "samples_in_shard": self.count_in_shard,
            "samples_per_shard": self.max_count,
        }


def zscore_per_channel(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (signal - mean) / std


def load_channel_names(channel_loc_path: Path) -> List[str]:
    channel_names = []
    with channel_loc_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            channel_names.append(parts[-1])
    if len(channel_names) != 64:
        raise ValueError("Expected 64 channel names, got %d" % len(channel_names))
    return channel_names


def load_freq_phase(freq_phase_path: Path):
    mat = loadmat(str(freq_phase_path), squeeze_me=True, struct_as_record=False)
    freqs = np.asarray(mat["freqs"], dtype=np.float64).reshape(-1)
    phases = np.asarray(mat["phases"], dtype=np.float64).reshape(-1)
    if freqs.shape[0] != 40 or phases.shape[0] != 40:
        raise ValueError("Expected 40 freqs/phases, got %s and %s" % (freqs.shape, phases.shape))
    return freqs, phases


def load_subject_info(sub_info_path: Path) -> Dict[str, Dict[str, object]]:
    subject_info = {}
    with sub_info_path.open("r", encoding="utf-8") as f:
        lines = [line.rstrip() for line in f if line.strip()]

    for line in lines[1:]:
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) < 5:
            continue
        subject_id, gender, age, handedness, group = parts[:5]
        subject_info[subject_id] = {
            "gender": gender,
            "age": int(age),
            "handedness": handedness,
            "group": group,
        }
    return subject_info


def iter_subject_files(root: Path) -> List[Path]:
    paths = []
    for path in sorted(root.glob("S*.mat")):
        if re.fullmatch(r"S\d+\.mat", path.name):
            paths.append(path)
    return paths


def canonical_subject_id(mat_path: Path) -> str:
    match = re.fullmatch(r"S(\d+)\.mat", mat_path.name)
    if match is None:
        raise ValueError("Unexpected subject filename: %s" % mat_path.name)
    return "S%02d" % int(match.group(1))


def preprocess_trial(
    trial_signal: np.ndarray,
    source_channel_names: List[str],
    sos_bp,
):
    if trial_signal.shape != (len(source_channel_names), epoch_length):
        raise ValueError("Expected trial shape %s, got %s" % ((len(source_channel_names), epoch_length), trial_signal.shape))

    x = np.asarray(trial_signal, dtype=np.float64)
    x, _, synthesized = align_signal_to_target(x, source_channel_names)
    x = sosfiltfilt(sos_bp, x, axis=1)
    x = mne.filter.notch_filter(
        x,
        Fs=orig_sfreq,
        freqs=notch_freq,
        method="iir",
        n_jobs=1,
        verbose=False,
    )
    x = mne_resample(x, up=rsfreq, down=orig_sfreq, npad="auto")
    if x.shape != (len(TARGET_60_CHS), resampled_epoch_length):
        raise RuntimeError("Unexpected resampled epoch shape: %s" % (str(x.shape),))
    x = x[:, stim_start_idx:stim_end_idx]
    if x.shape != (len(TARGET_60_CHS), stim_length):
        raise RuntimeError("Unexpected stimulation shape: %s" % (str(x.shape),))
    return x, synthesized


def process_subject(
    mat_path: Path,
    shard_writer: TarShardWriter,
    source_channel_names: List[str],
    freqs: np.ndarray,
    phases: np.ndarray,
    subject_info_map: Dict[str, Dict[str, object]],
    sos_bp,
) -> int:
    subject_id = canonical_subject_id(mat_path)
    subject_mat = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    data = np.asarray(subject_mat["data"], dtype=np.float64)
    if data.shape != (64, 1500, 40, 6):
        raise ValueError("Unexpected data shape in %s: %s" % (mat_path.name, data.shape))

    info = subject_info_map.get(subject_id, {})
    saved = 0
    alignment_summary = format_alignment_log(
        summarize_alignment(source_channel_names, TARGET_60_CHS, synthesized_channels=[])
    )
    print("[TSU_SSVEP][channels] %s -> %s" % (mat_path.name, alignment_summary))

    for target_idx in range(data.shape[2]):
        freq_hz = float(freqs[target_idx])
        phase_rad = float(phases[target_idx])
        for block_idx in range(data.shape[3]):
            trial_signal = data[:, :, target_idx, block_idx]
            stim_signal, synthesized = preprocess_trial(trial_signal, source_channel_names, sos_bp)
            for window_spec in window_specs:
                start_idx = window_spec["start_idx"]
                end_idx = window_spec["end_idx"]
                signal = stim_signal[:, start_idx:end_idx]
                if signal.shape != (len(TARGET_60_CHS), window_length):
                    raise RuntimeError("Unexpected window shape: %s" % (str(signal.shape),))
                signal = zscore_per_channel(signal).astype(np.float16)
                rel_start_sec, rel_end_sec = window_spec["relative_seconds"]
                sample_key = "%s_blk%02d_tgt%02d_%s" % (
                    subject_id,
                    block_idx + 1,
                    target_idx + 1,
                    window_spec["tag"],
                )
                meta = {
                    "dataset_name": dataset_name,
                    "source_file": mat_path.name,
                    "sample_key": sample_key,
                    "subject_id": subject_id,
                    "session_id": "%s_block%02d" % (subject_id, block_idx + 1),
                    "block_index": block_idx + 1,
                    "target_index": target_idx + 1,
                    "stimulus_frequency_hz": freq_hz,
                    "stimulus_phase_rad": phase_rad,
                    "sample_rate": rsfreq,
                    "orig_sfreq": orig_sfreq,
                    "n_channels": len(TARGET_60_CHS),
                    "n_samples": window_length,
                    "window_seconds": window_seconds,
                    "orig_epoch_seconds": epoch_seconds,
                    "stimulus_seconds": stimulus_seconds,
                    "crop_policy": "keep_5s_stimulation_then_export_w0_4_and_w1_5",
                    "stim_window_epoch_seconds": [stim_start_idx / rsfreq, stim_end_idx / rsfreq],
                    "crop_window_relative_to_stim_onset_seconds": [rel_start_sec, rel_end_sec],
                    "window_tag": window_spec["tag"],
                    "channel_policy": "harmonized_target_60_drop_m1_m2_cb1_cb2",
                    "synthesized_channels": synthesized,
                    "task_family": "ssvep_speller",
                    "gender": info.get("gender"),
                    "age": info.get("age"),
                    "handedness": info.get("handedness"),
                    "subject_group": info.get("group"),
                    "zscore_per_channel": True,
                    "signal_dtype": "float16",
                    "ch_names": TARGET_60_CHS_LOWER,
                }
                shard_writer.write(sample_key, signal, meta)
                saved += 1

    print("%s: saved %d windows." % (mat_path.name, saved))
    return saved


def main():
    subject_files = iter_subject_files(RAW_DATA_PATH)
    if not subject_files:
        raise FileNotFoundError("No subject .mat files found under %s" % RAW_DATA_PATH)

    os.makedirs(str(SAVE_PATH), exist_ok=True)
    source_channel_names = load_channel_names(CHANNEL_LOC_PATH)
    freqs, phases = load_freq_phase(FREQ_PHASE_PATH)
    subject_info_map = load_subject_info(SUB_INFO_PATH)
    sos_bp = butter(4, [l_freq, h_freq], btype="band", fs=orig_sfreq, output="sos")
    shard_writer = TarShardWriter(SAVE_PATH, "tsu_ssvep", samples_per_shard)
    total_saved = 0

    try:
        pbar = tqdm(subject_files, desc="Processing TSU_SSVEP", ncols=120)
        for mat_path in pbar:
            try:
                saved = process_subject(
                    mat_path,
                    shard_writer,
                    source_channel_names,
                    freqs,
                    phases,
                    subject_info_map,
                    sos_bp,
                )
                total_saved += saved
                shard_info = shard_writer.get_progress_info()
                pbar.set_postfix(
                    file=mat_path.name,
                    windows=saved,
                    shard=shard_info["shard_name"],
                    shard_fill="%d/%d" % (
                        shard_info["samples_in_shard"],
                        shard_info["samples_per_shard"],
                    ),
                )
            except Exception as exc:
                tqdm.write("Failed on %s: %s" % (mat_path.name, exc))
    finally:
        shard_writer.close()

    print("========================================")
    print("Processed files: %d" % len(subject_files))
    print("Total saved 4s windows: %d" % total_saved)
    print("Output path: %s" % SAVE_PATH)


if __name__ == "__main__":
    main()
