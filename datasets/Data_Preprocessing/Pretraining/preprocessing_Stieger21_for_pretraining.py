"""
Stieger21 preprocessing script for pretraining.

Processing order:
    0.3-75 Hz IIR filter -> 60 Hz IIR notch -> resample 1000 Hz to 200 Hz
    -> keep the last 4 seconds of each trial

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
from typing import Dict, Iterable, List, Tuple

import mne
import numpy as np
import scipy.io as sio
from mne.filter import resample as mne_resample
from tqdm import tqdm

from channel_harmonization import (
    TARGET_60_CHS,
    TARGET_60_CHS_LOWER,
    align_signal_to_target,
    format_alignment_log,
    summarize_alignment,
)


RAW_DATA_PATH = Path("/mnt/SrvDataDisk/EEG_FM/Pretraining/Stieger21_raw")
SAVE_PATH = Path("/mnt/SrvDataDisk/EEG_FM/Pretraining/Preprocessed/Stieger21_webdataset")

# preprocessing parameters
l_freq = 0.3
h_freq = 75.0
notch_freq = 60.0
orig_sfreq = 1000
rsfreq = 200
window_seconds = 4.0
window_length = int(window_seconds * rsfreq)

dataset_name = "Stieger21"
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
    return Path(done_root) / (mat_path.name + ".done")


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


def parse_subject_session(file_name: str) -> Tuple[str, int]:
    match = re.fullmatch(r"S(\d+)_Session_(\d+)\.mat", file_name)
    if match is None:
        raise ValueError("Unsupported Stieger21 filename: %s" % file_name)
    return "S%s" % match.group(1), int(match.group(2))


def normalize_channel_names(labels: Iterable[object]) -> List[str]:
    return [str(label).strip().lower() for label in labels]


def load_bci_struct(mat_path: Path) -> Dict[str, object]:
    mat = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    return mat["BCI"]


def get_bci_field(bci, field_name: str):
    if isinstance(bci, dict):
        return bci[field_name]
    return getattr(bci, field_name)


def trialdata_to_dict(trial_data) -> Dict[str, object]:
    if isinstance(trial_data, dict):
        return trial_data
    if hasattr(trial_data, "_fieldnames"):
        return {name: getattr(trial_data, name) for name in trial_data._fieldnames}
    return {}


def scalar_or_none(value):
    try:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            value = value.reshape(-1)[0]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and np.isnan(value):
            return None
        return value
    except Exception:
        return None


def preprocess_trial(trial: np.ndarray, source_ch_names) -> np.ndarray:
    x = np.asarray(trial, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected 2D trial data, got shape %s" % (str(x.shape),))
    if x.shape[0] != 62 and x.shape[1] == 62:
        x = x.T
    if x.shape[0] != 62:
        raise ValueError("Expected 62 channels, got shape %s" % (str(x.shape),))

    x = mne.filter.filter_data(
        x,
        sfreq=orig_sfreq,
        l_freq=l_freq,
        h_freq=h_freq,
        method="iir",
        n_jobs=1,
        verbose=False,
    )
    x = mne.filter.notch_filter(
        x,
        Fs=orig_sfreq,
        freqs=notch_freq,
        method="iir",
        n_jobs=1,
        verbose=False,
    )
    x = mne_resample(x, up=rsfreq, down=orig_sfreq, npad="auto")
    if x.shape[1] < window_length:
        raise ValueError(
            "Resampled trial has %d samples, shorter than %d"
            % (x.shape[1], window_length)
        )
    x = x[:, -window_length:]
    x, _, synthesized = align_signal_to_target(x, source_ch_names)
    if x.shape[0] != len(TARGET_60_CHS):
        raise ValueError("Expected %d harmonized channels, got %s" % (len(TARGET_60_CHS), str(x.shape)))
    return zscore_per_channel(x).astype(np.float16), synthesized


def process_file(mat_path: Path, shard_writer: TarShardWriter) -> int:
    subject_id, session_id = parse_subject_session(mat_path.name)
    bci = load_bci_struct(mat_path)
    trials = np.asarray(get_bci_field(bci, "data"), dtype=object).reshape(-1)
    times = np.asarray(get_bci_field(bci, "time"), dtype=object).reshape(-1)
    trial_data = np.asarray(get_bci_field(bci, "TrialData"), dtype=object).reshape(-1)
    chaninfo = get_bci_field(bci, "chaninfo")
    metadata = get_bci_field(bci, "metadata")

    labels = get_bci_field(chaninfo, "label")
    ch_names_lower = normalize_channel_names(labels)
    if len(ch_names_lower) != 62:
        raise ValueError("Expected 62 channel labels, got %d" % len(ch_names_lower))
    print(
        "[Stieger21][channels] %s -> %s"
        % (
            mat_path.name,
            format_alignment_log(summarize_alignment(ch_names_lower, TARGET_60_CHS)),
        )
    )

    saved_count = 0
    skipped_count = 0
    for trial_index, trial in enumerate(trials, start=1):
        td = trialdata_to_dict(trial_data[trial_index - 1])
        try:
            signal, synthesized = preprocess_trial(trial, ch_names_lower)
        except Exception as exc:
            skipped_count += 1
            tqdm.write(
                "Skipping %s trial %d: %s" % (mat_path.name, trial_index, exc)
            )
            continue

        if signal.shape != (len(TARGET_60_CHS), window_length):
            raise RuntimeError(
                "Unexpected output shape for %s trial %d: %s"
                % (mat_path.name, trial_index, str(signal.shape))
            )

        time_vec = np.asarray(times[trial_index - 1]).reshape(-1)
        sample_key = "%s_Ses%d_Tr%04d" % (subject_id, session_id, trial_index)
        meta = {
            "dataset_name": dataset_name,
            "source_file": mat_path.name,
            "sample_key": sample_key,
            "subject_id": subject_id,
            "session_id": "%s_ses%d" % (subject_id, int(session_id)),
            "trial_index": int(trial_index),
            "task_family": "bci_meditation",
            "tasknumber": scalar_or_none(td.get("tasknumber")),
            "runnumber": scalar_or_none(td.get("runnumber")),
            "trialnumber": scalar_or_none(td.get("trialnumber")),
            "targetnumber": scalar_or_none(td.get("targetnumber")),
            "triallength": scalar_or_none(td.get("triallength")),
            "artifact": scalar_or_none(td.get("artifact")),
            "forcedresult": scalar_or_none(td.get("forcedresult")),
            "resultind": scalar_or_none(td.get("resultind")),
            "orig_sfreq": orig_sfreq,
            "sample_rate": rsfreq,
            "n_channels": len(TARGET_60_CHS),
            "n_samples": window_length,
            "window_seconds": window_seconds,
            "original_time_start_ms": scalar_or_none(time_vec[0]) if time_vec.size else None,
            "original_time_end_ms": scalar_or_none(time_vec[-1]) if time_vec.size else None,
            "crop_strategy": "last_4s_after_resample",
            "reference_implementation": "CoMET Stieger21Preprocessor",
            "bandpass_hz": [l_freq, h_freq],
            "notch_filter": notch_freq,
            "resample_method": "mne.filter.resample",
            "resample_up": rsfreq,
            "resample_down": orig_sfreq,
            "channel_policy": "harmonized_target_60_drop_cb1_cb2",
            "synthesized_channels": synthesized,
            "zscore_per_channel": True,
            "signal_dtype": "float16",
            "ch_names": TARGET_60_CHS_LOWER,
        }
        if isinstance(metadata, dict):
            meta["subject_metadata"] = {
                key: scalar_or_none(value)
                for key, value in metadata.items()
                if key in ("MBSRsubject", "meditationpractice", "handedness", "gender", "age", "date", "day")
            }
        shard_writer.write(sample_key, signal, meta)
        saved_count += 1

    print("%s: saved %d trials, skipped %d." % (mat_path.name, saved_count, skipped_count))
    return saved_count


def main():
    mat_files = sorted(RAW_DATA_PATH.glob("S*_Session_*.mat"))
    if not mat_files:
        raise FileNotFoundError("No S*_Session_*.mat files found under %s" % RAW_DATA_PATH)

    os.makedirs(str(SAVE_PATH), exist_ok=True)
    progress_file = SAVE_PATH / "_processed_files.txt"
    done_root = SAVE_PATH / "_done"
    processed_files = load_processed_files(progress_file)
    if processed_files:
        print("Resuming Stieger21, skip %d processed files." % len(processed_files))

    shard_writer = TarShardWriter(SAVE_PATH, "stieger21", samples_per_shard)
    total_saved = 0
    processed_count = 0

    try:
        pbar = tqdm(mat_files, desc="Processing Stieger21", ncols=120)
        for mat_path in pbar:
            if is_file_done(done_root, mat_path) or str(mat_path) in processed_files:
                continue
            try:
                saved_count = process_file(mat_path, shard_writer)
                total_saved += saved_count
                processed_count += 1
                mark_file_done(done_root, mat_path)
                append_processed_file(progress_file, mat_path)
                shard_info = shard_writer.get_progress_info()
                pbar.set_postfix(
                    file=mat_path.name,
                    trials=saved_count,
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
    print("Processed files this run: %d" % processed_count)
    print("Total saved 4s trials this run: %d" % total_saved)
    print("Output path: %s" % SAVE_PATH)


if __name__ == "__main__":
    main()
