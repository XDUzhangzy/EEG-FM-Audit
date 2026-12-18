"""
M3CV preprocessing script for pretraining.

Processing:
    keep the original 64 EEG channels from epoch_data
    -> remove the MARKER channel
    -> 0.3-75 Hz bandpass filter
    -> 50 Hz notch filter
    -> resample 250 Hz to 200 Hz

Output format:
    WebDataset-style tar shards.

Each sample inside a shard contains:
    <sample_key>.signal.npy
    <sample_key>.json
"""

import io
import json
import os
import tarfile
import csv
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import scipy.io as sio
import mne
from mne.filter import resample as mne_resample
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm

from channel_harmonization import (
    M3CV_INTERPOLATION_RULES,
    TARGET_60_CHS,
    TARGET_60_CHS_LOWER,
    align_signal_to_target,
    format_alignment_log,
    summarize_alignment,
)


RAW_DATA_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/Datasets/M3CV")
EPOCH_DATA_PATH = RAW_DATA_PATH / "archives"
SAVE_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/PretrainingDataset/M3CV_webdataset")

# preprocessing parameters
l_freq = 0.3
h_freq = 75.0
notch_freq = 50.0
orig_sfreq = 250
rsfreq = 200
window_seconds = 4.0
orig_window_length = int(window_seconds * orig_sfreq)  # 1000
window_length = int(window_seconds * rsfreq)  # 800

dataset_name = "M3CV"
samples_per_shard = 4000
subsets = ["Calibration", "Enrollment", "Testing"]
subset_info_files = {
    "Calibration": "Calibration_Info.csv",
    "Enrollment": "Enrollment_Info.csv",
    "Testing": "Testing_Info.csv",
}

source_channel_names = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8", "FZ", "CZ", "PZ", "FC1",
    "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6", "FT9", "FT10",
    "TP9", "TP10", "F1", "F2", "C1", "C2", "P1", "P2", "AF3", "AF4",
    "FC3", "FC4", "CP3", "CP4", "PO3", "PO4", "F5", "F6", "C5", "C6",
    "P5", "P6", "AF7", "AF8", "FT7", "FT8", "TP7", "TP8", "PO7", "PO8",
    "FPZ", "CPZ", "POZ", "OZ", "FCZ",
    "MARKER",
]
eeg_channel_names = source_channel_names[:64]
eeg_channel_names_lower = [name.lower() for name in eeg_channel_names]
source_channel_index = {ch: i for i, ch in enumerate(source_channel_names)}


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
        pattern = "%s-*.tar" % self.prefix
        existing = sorted(self.output_dir.glob(pattern))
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
        shard_path = self.output_dir / f"{self.prefix}-{self.shard_id:06d}.tar"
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


def make_done_marker_path(done_root: Path, mat_path: Path) -> Path:
    safe_rel = "__".join(mat_path.parts[-2:])
    return Path(done_root) / (safe_rel + ".done")


def is_file_done(done_root: Path, mat_path: Path) -> bool:
    return make_done_marker_path(done_root, mat_path).exists()


def mark_file_done(done_root: Path, mat_path: Path) -> None:
    marker_path = make_done_marker_path(done_root, mat_path)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text("done\n", encoding="utf-8")


def load_processed_files(progress_file: Path) -> set:
    if not progress_file.exists():
        return set()
    with progress_file.open("r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def append_processed_file(progress_file: Path, mat_path: Path) -> None:
    with progress_file.open("a", encoding="utf-8") as f:
        f.write(str(mat_path) + "\n")


def zscore_per_channel(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (signal - mean) / std


def remove_marker_channel(epoch_data: np.ndarray) -> np.ndarray:
    if epoch_data.shape != (65, orig_window_length):
        raise ValueError("Expected epoch_data shape (65, 1000), got %s" % (str(epoch_data.shape),))
    return epoch_data[:64].astype(np.float64, copy=False)


def preprocess_epoch(epoch_data: np.ndarray, sos_bp):
    x = remove_marker_channel(np.asarray(epoch_data, dtype=np.float64))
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
    if x.shape != (len(eeg_channel_names), window_length):
        raise RuntimeError("Unexpected resampled shape: %s" % (str(x.shape),))
    x, _, synthesized = align_signal_to_target(
        x,
        eeg_channel_names,
        interpolation_rules=M3CV_INTERPOLATION_RULES,
    )
    if x.shape != (len(TARGET_60_CHS), window_length):
        raise RuntimeError("Unexpected harmonized shape: %s" % (str(x.shape),))
    return zscore_per_channel(x).astype(np.float16), synthesized


def load_epoch_data(mat_path: Path) -> np.ndarray:
    mat = sio.loadmat(str(mat_path), simplify_cells=True)
    if "epoch_data" not in mat:
        raise KeyError("epoch_data not found in %s" % mat_path)
    return np.asarray(mat["epoch_data"], dtype=np.float32)


def _find_required_column(fieldnames: List[str], candidates: List[str], csv_path: Path) -> str:
    lookup = {name.lower(): name for name in fieldnames}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise KeyError("Missing required columns %s in %s" % (candidates, csv_path))


def resolve_info_csv_path(root: Path, info_name: str) -> Path:
    candidates = [
        root / info_name,
        root / "archives" / info_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Missing M3CV info file: %s (checked %s)" % (info_name, candidates))


def load_subject_maps(root: Path) -> Dict[str, Dict[str, str]]:
    subject_maps: Dict[str, Dict[str, str]] = {}
    for subset, info_name in subset_info_files.items():
        csv_path = resolve_info_csv_path(root, info_name)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise RuntimeError("Empty CSV header in %s" % csv_path)
            epoch_col = _find_required_column(list(reader.fieldnames), ["EpochID", "Row"], csv_path)
            subject_col = _find_required_column(list(reader.fieldnames), ["SubjectID", "subject"], csv_path)
            subset_map: Dict[str, str] = {}
            for row in reader:
                epoch_id = str(row.get(epoch_col, "")).strip()
                subject_id = str(row.get(subject_col, "")).strip()
                if not epoch_id:
                    continue
                if not subject_id or subject_id.lower() == "none":
                    continue
                subset_map[epoch_id] = subject_id
            subject_maps[subset] = subset_map
    return subject_maps


def iter_mat_files(root: Path) -> Iterable[Path]:
    for subset in subsets:
        subset_dir = root / subset
        if not subset_dir.exists():
            continue
        for mat_path in sorted(subset_dir.glob("*.mat")):
            yield mat_path


def process_file(
    mat_path: Path,
    shard_writer: TarShardWriter,
    sos_bp,
    subject_maps: Dict[str, Dict[str, str]],
) -> int:
    subset = mat_path.parent.name
    subject_id = subject_maps.get(subset, {}).get(mat_path.stem)
    if subject_id is None:
        return 0
    epoch_data = load_epoch_data(mat_path)
    signal, synthesized = preprocess_epoch(epoch_data, sos_bp)
    print(
        "[M3CV][channels] %s -> %s"
        % (
            mat_path.name,
            format_alignment_log(
                summarize_alignment(
                    eeg_channel_names,
                    TARGET_60_CHS,
                    synthesized,
                    M3CV_INTERPOLATION_RULES,
                )
            ),
        )
    )

    sample_key = "%s_%s_%s" % (subject_id, subset.lower(), mat_path.stem)
    meta = {
        "dataset_name": dataset_name,
        "source_file": mat_path.name,
        "source_subset": subset,
        "source_epoch_id": mat_path.stem,
        "sample_key": sample_key,
        "subject_id": subject_id,
        "session_id": "%s_%s" % (subject_id, subset.lower()),
        "task_family": "eeg_biometric",
        "orig_sfreq": orig_sfreq,
        "sample_rate": rsfreq,
        "n_channels": len(TARGET_60_CHS),
        "n_samples": window_length,
        "window_seconds": window_seconds,
        "orig_n_channels": 65,
        "orig_n_samples": orig_window_length,
        "bandpass_hz": [l_freq, h_freq],
        "notch_filter": notch_freq,
        "po5_po6_interpolated": bool(synthesized),
        "dropped_channels": ["MARKER"],
        "channel_policy": "harmonized_target_60_remove_marker_then_interpolate_if_needed",
        "synthesized_channels": synthesized,
        "resample_method": "mne.filter.resample",
        "resample_up": rsfreq,
        "resample_down": orig_sfreq,
        "zscore_per_channel": True,
        "signal_dtype": "float16",
        "reference_implementation": "CoMET-style target-60 harmonization from M3CV source montage",
        "ch_names": TARGET_60_CHS_LOWER,
    }
    shard_writer.write(sample_key, signal, meta)
    return 1


def main():
    mat_files = list(iter_mat_files(EPOCH_DATA_PATH))
    if not mat_files:
        raise FileNotFoundError("No .mat files found under %s/{%s}" % (EPOCH_DATA_PATH, ",".join(subsets)))

    os.makedirs(str(SAVE_PATH), exist_ok=True)
    progress_file = SAVE_PATH / "_processed_files.txt"
    done_root = SAVE_PATH / "_done"
    processed_files = load_processed_files(progress_file)
    if processed_files:
        print("Resuming M3CV, skip %d processed files." % len(processed_files))

    sos_bp = butter(4, [l_freq, h_freq], btype="band", fs=orig_sfreq, output="sos")
    subject_maps = load_subject_maps(RAW_DATA_PATH)
    shard_writer = TarShardWriter(SAVE_PATH, "m3cv", samples_per_shard)
    total_saved = 0
    processed_count = 0
    skipped_no_subject = 0

    try:
        pbar = tqdm(mat_files, desc="Processing M3CV", ncols=120)
        for mat_path in pbar:
            if is_file_done(done_root, mat_path) or str(mat_path) in processed_files:
                continue
            try:
                saved_count = process_file(mat_path, shard_writer, sos_bp, subject_maps)
                total_saved += saved_count
                processed_count += 1
                if saved_count == 0:
                    skipped_no_subject += 1
                mark_file_done(done_root, mat_path)
                append_processed_file(progress_file, mat_path)
                shard_info = shard_writer.get_progress_info()
                pbar.set_postfix(
                    file="%s/%s" % (mat_path.parent.name, mat_path.name),
                    shard=shard_info["shard_name"],
                    shard_fill="%d/%d" % (
                        shard_info["samples_in_shard"],
                        shard_info["samples_per_shard"],
                    ),
                )
            except Exception as exc:
                tqdm.write("Failed on %s: %s" % (mat_path, exc))
    finally:
        shard_writer.close()

    print("========================================")
    print("Processed files this run: %d" % processed_count)
    print("Skipped without subject_id: %d" % skipped_no_subject)
    print("Total saved M3CV epochs this run: %d" % total_saved)
    print("Output path: %s" % SAVE_PATH)


if __name__ == "__main__":
    main()
