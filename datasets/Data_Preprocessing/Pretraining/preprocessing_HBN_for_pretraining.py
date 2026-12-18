"""
HBN preprocessing script for pretraining.

Processing:
    EEGLAB .set files from selected HBN releases
    -> rename EGI HydroCel channels to 10-20/10-10 channels following CoMET
    -> keep the shared 60-channel target montage
    -> 0.3-75 Hz 4th-order Butterworth IIR band-pass
    -> 60/120/180 Hz spectrum-fit notch filter
    -> resample to 200 Hz
    -> sliding windows following CoMET HBN segmentation: 4 s window, 5 s step
    -> WebDataset-style tar shards

Each sample inside a shard contains:
    <sample_key>.signal.npy
    <sample_key>.json
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import mne
import numpy as np
from tqdm import tqdm

from channel_harmonization import (
    TARGET_60_CHS,
    TARGET_60_CHS_LOWER,
    format_alignment_log,
    summarize_alignment,
)


warnings.filterwarnings(
    "ignore",
    message="The data contains 'boundary' events.*",
    category=RuntimeWarning,
)


RAW_DATA_PATH = Path("/mnt/SrvDataDisk/EEG_FM/Pretraining/HBN_raw/releases")
SAVE_PATH = Path("/mnt/SrvDataDisk/EEG_FM/Pretraining/Preprocessed/HBN_webdataset")

# Select the HBN releases to process.
RELEASES_TO_PROCESS = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]

# preprocessing parameters
l_freq = 0.3
h_freq = 75.0
notch_freqs = (60.0,)
rsfreq = 200
window_seconds = 4.0
step_seconds = 5.0
window_length = int(window_seconds * rsfreq)
step_length = int(step_seconds * rsfreq)

dataset_name = "HBN"
samples_per_shard = 4000

DESIRED_CHS = TARGET_60_CHS
CH_NAMES = TARGET_60_CHS_LOWER

# CoMET HBNPreprocessor mapping from EGI HydroCel-129 labels to 10-20/10-10 names.
EGI_TO_1020 = {
    "E22": "FP1", "E14": "FPZ", "E9": "FP2",
    "E26": "AF7", "E23": "AF3", "E3": "AF4", "E2": "AF8",
    "E33": "F7", "E27": "F5", "E24": "F3", "E19": "F1",
    "E11": "FZ", "E4": "F2", "E124": "F4", "E123": "F6", "E122": "F8",
    "E34": "FT7", "E28": "FC5", "E29": "FC3", "E13": "FC1", "E6": "FCZ",
    "E112": "FC2", "E111": "FC4", "E117": "FC6", "E116": "FT8",
    "E45": "T7", "E41": "C5", "E36": "C3", "E30": "C1", "Cz": "CZ",
    "E105": "C2", "E104": "C4", "E103": "C6", "E108": "T8",
    "E46": "TP7", "E47": "CP5", "E42": "CP3", "E37": "CP1", "E55": "CPZ",
    "E87": "CP2", "E93": "CP4", "E98": "CP6", "E102": "TP8",
    "E58": "P7", "E51": "P5", "E52": "P3", "E60": "P1", "E62": "PZ",
    "E85": "P2", "E92": "P4", "E97": "P6", "E96": "P8",
    "E65": "PO7", "E66": "PO5", "E67": "PO3", "E72": "POZ", "E77": "PO4",
    "E84": "PO6", "E90": "PO8",
    "E70": "O1", "E75": "OZ", "E83": "O2",
}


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


def make_done_marker_path(done_root: Path, set_path: Path) -> Path:
    safe_rel = "__".join(set_path.parts[-4:])
    return Path(done_root) / (safe_rel + ".done")


def is_file_done(done_root: Path, set_path: Path) -> bool:
    return make_done_marker_path(done_root, set_path).exists()


def mark_file_done(done_root: Path, set_path: Path) -> None:
    marker_path = make_done_marker_path(done_root, set_path)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text("done\n", encoding="utf-8")


def load_processed_files(progress_file: Path) -> set:
    if not progress_file.exists():
        return set()
    with progress_file.open("r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def append_processed_file(progress_file: Path, set_path: Path) -> None:
    with progress_file.open("a", encoding="utf-8") as f:
        f.write(str(set_path) + "\n")


def zscore_per_channel(signal: np.ndarray) -> np.ndarray:
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (signal - mean) / std


def iter_set_files(root: Path, releases: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for release in releases:
        release_dir = root / release
        if not release_dir.exists():
            print("Missing HBN release directory: %s" % release_dir)
            continue
        files.extend(sorted(release_dir.glob("sub-*/eeg/*_eeg.set")))
    return files


def parse_bids_fields(set_path: Path) -> Dict[str, object]:
    subject_id = set_path.parts[-3]
    release = set_path.parts[-4]
    stem = set_path.name
    task_match = re.search(r"_task-([^_]+)", stem)
    run_match = re.search(r"_run-([^_]+)", stem)
    return {
        "release": release,
        "subject_id": subject_id,
        "task_name": task_match.group(1) if task_match else None,
        "run": run_match.group(1) if run_match else None,
    }


def load_sidecar_json(set_path: Path) -> Dict[str, object]:
    json_path = set_path.with_name(set_path.name.replace("_eeg.set", "_eeg.json"))
    if not json_path.exists():
        return {}
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sanitize_sample_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def build_session_id(subject_id: str, release: str, task_name: object, run: object) -> str:
    session_parts = [subject_id, "release-%s" % release]
    if task_name:
        session_parts.append("task-%s" % str(task_name))
    if run:
        session_parts.append("run-%s" % str(run))
    return sanitize_sample_key("_".join(session_parts))


def valid_notch_freqs(sfreq: float) -> Tuple[float, ...]:
    nyquist = sfreq / 2.0
    return tuple(freq for freq in notch_freqs if freq < nyquist)


def get_data_uv(raw: mne.io.BaseRaw) -> np.ndarray:
    try:
        return raw.get_data(units="uV")
    except TypeError:
        return raw.get_data()


def preprocess_set(set_path: Path) -> Tuple[np.ndarray, float, Tuple[float, ...], Dict[str, object]]:
    sidecar = load_sidecar_json(set_path)
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    raw.pick("eeg")
    raw.set_montage(
        mne.channels.make_standard_montage("GSN-HydroCel-129"),
        on_missing="ignore",
        verbose=False,
    )
    raw.rename_channels(EGI_TO_1020)

    missing_channels = [ch for ch in DESIRED_CHS if ch not in raw.ch_names]
    if missing_channels:
        raise ValueError("missing mapped 10-20 channels: %s" % ", ".join(missing_channels))
    alignment_summary = summarize_alignment(raw.ch_names, DESIRED_CHS)
    print("[HBN][channels] %s -> %s" % (set_path.name, format_alignment_log(alignment_summary)))

    raw.pick(DESIRED_CHS)
    orig_sfreq = float(raw.info["sfreq"])
    freqs = valid_notch_freqs(orig_sfreq)

    raw.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        picks="eeg",
        method="iir",
        iir_params=dict(order=4, ftype="butter"),
        n_jobs=1,
        verbose=False,
    )
    if freqs:
        raw.notch_filter(
            freqs=freqs,
            notch_widths=2,
            picks="eeg",
            method="iir",
            n_jobs=1,
            verbose=False,
        )
    raw.resample(rsfreq, npad="auto", n_jobs=1, verbose=False)
    data = get_data_uv(raw)
    return data, orig_sfreq, freqs, sidecar


def iter_segments(data: np.ndarray) -> Iterable[Tuple[int, np.ndarray]]:
    for start in range(0, data.shape[1] - window_length + 1, step_length):
        segment = data[:, start:start + window_length]
        if segment.shape == (len(CH_NAMES), window_length):
            yield start, segment


def process_file(set_path: Path, shard_writer: TarShardWriter) -> int:
    bids = parse_bids_fields(set_path)
    data, orig_sfreq, freqs, sidecar = preprocess_set(set_path)
    saved_count = 0

    for start_idx, segment in iter_segments(data):
        signal = zscore_per_channel(segment).astype(np.float16)
        sample_key = sanitize_sample_key(
            "%s_%s_%06d" % (bids["release"], set_path.stem, saved_count)
        )
        meta = {
            "dataset_name": dataset_name,
            "source_file": str(set_path),
            "source_set": set_path.name,
            "sample_key": sample_key,
            "release": bids["release"],
            "subject_id": bids["subject_id"],
            "session_id": build_session_id(
                bids["subject_id"],
                bids["release"],
                bids["task_name"],
                bids["run"],
            ),
            "task_name": bids["task_name"],
            "run": bids["run"],
            "task_family": "hbn_pretraining",
            "orig_sfreq": orig_sfreq,
            "sample_rate": rsfreq,
            "n_channels": len(CH_NAMES),
            "n_samples": window_length,
            "window_seconds": window_seconds,
            "step_seconds": step_seconds,
            "relative_start_seconds": float(start_idx) / rsfreq,
            "relative_end_seconds": float(start_idx + window_length) / rsfreq,
            "bandpass_hz": [l_freq, h_freq],
            "bandpass_filter": "butterworth_iir_order4",
            "notch_filter": list(freqs),
            "notch_method": "iir",
            "notch_widths": 2,
            "resample_method": "mne.io.Raw.resample",
            "reference": sidecar.get("EEGReference"),
            "recording_type": sidecar.get("RecordingType"),
            "recording_duration": sidecar.get("RecordingDuration"),
            "sidecar_task_name": sidecar.get("TaskName"),
            "power_line_frequency": sidecar.get("PowerLineFrequency"),
            "channel_policy": "harmonized_target_60_keep_mapped",
            "reference_implementation": "CoMET-style HBN mapping into shared target-60 montage",
            "zscore_per_channel": True,
            "signal_dtype": "float16",
            "ch_names": CH_NAMES,
        }
        shard_writer.write(sample_key, signal, meta)
        saved_count += 1

    print("%s: saved %d windows." % (set_path.name, saved_count))
    return saved_count


def main():
    set_files = iter_set_files(RAW_DATA_PATH, RELEASES_TO_PROCESS)
    if not set_files:
        raise FileNotFoundError(
            "No HBN .set files found under %s for releases %s"
            % (RAW_DATA_PATH, RELEASES_TO_PROCESS)
        )

    os.makedirs(str(SAVE_PATH), exist_ok=True)
    progress_file = SAVE_PATH / "_processed_files.txt"
    done_root = SAVE_PATH / "_done"
    processed_files = load_processed_files(progress_file)
    if processed_files:
        print("Resuming HBN, skip %d processed files." % len(processed_files))

    shard_writer = TarShardWriter(SAVE_PATH, "hbn", samples_per_shard)
    total_saved = 0
    processed_count = 0

    try:
        pbar = tqdm(set_files, desc="Processing HBN", ncols=120)
        for set_path in pbar:
            if is_file_done(done_root, set_path) or str(set_path) in processed_files:
                continue
            try:
                saved_count = process_file(set_path, shard_writer)
                total_saved += saved_count
                processed_count += 1
                mark_file_done(done_root, set_path)
                append_processed_file(progress_file, set_path)
                shard_info = shard_writer.get_progress_info()
                pbar.set_postfix(
                    file="%s/%s" % (set_path.parts[-3], set_path.name),
                    windows=saved_count,
                    shard=shard_info["shard_name"],
                    shard_fill="%d/%d" % (
                        shard_info["samples_in_shard"],
                        shard_info["samples_per_shard"],
                    ),
                )
            except Exception as exc:
                tqdm.write("Failed on %s: %s" % (set_path, exc))
    finally:
        shard_writer.close()

    print("========================================")
    print("Configured releases: %s" % ", ".join(RELEASES_TO_PROCESS))
    print("Processed files this run: %d" % processed_count)
    print("Total saved HBN windows this run: %d" % total_saved)
    print("Output path: %s" % SAVE_PATH)


if __name__ == "__main__":
    main()
