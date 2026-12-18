"""
RSVP MyData preprocessing script for pretraining.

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
from typing import List, Tuple

import mne
import numpy as np
from tqdm import tqdm

from channel_harmonization import (
    RSVP_INTERPOLATION_RULES,
    TARGET_60_CHS,
    TARGET_60_CHS_LOWER,
    align_signal_to_target,
    format_alignment_log,
    summarize_alignment,
)


RAW_DATA_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/Datasets/RSVP/RSVP_MyData_0.08")
SAVE_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/PretrainingDataset/RSVP_MyData_webdataset")

# preprocessing parameters
l_freq = 0.3
h_freq = 75.0
notch_freq = 50.0
rsfreq = 200

segment_windows_sec = [
    (1.0, 5.0),
    (2.0, 6.0),
]
segment_length = int((segment_windows_sec[0][1] - segment_windows_sec[0][0]) * rsfreq)  # 800

dataset_name = "RSVP_MyData"
target_event_names = {"Stimulus/S8", "S8", "Stimulus/S20", "S20"}
samples_per_shard = 4000


def normalize_event_name(name):
    return name.replace(" ", "")


class TarShardWriter:
    def __init__(self, output_dir, prefix, max_count):
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.max_count = max_count
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tar = None
        self.shard_id = -1
        self.count_in_shard = 0
        self.current_shard_name = None
        self._open_new_shard()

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

    def write(self, sample_key, signal, ch_names, meta):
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


def preprocessing_brainvision(vhdr_path, l_freq=0.1, h_freq=75.0, sfreq=200):
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)

    raw.filter(l_freq=l_freq, h_freq=h_freq, n_jobs=1, verbose=False)
    raw.notch_filter(freqs=notch_freq, n_jobs=1, verbose=False)
    raw.resample(sfreq, n_jobs=1, verbose=False)

    eeg_data = raw.get_data(units="uV")
    ch_names = list(raw.ch_names)
    events, event_id = mne.events_from_annotations(raw, verbose=False)

    target_ids = []
    for event_name, event_code in event_id.items():
        if normalize_event_name(event_name) in target_event_names:
            target_ids.append(event_code)

    return eeg_data, ch_names, events, target_ids


def extract_segments(eeg_data, events, target_ids):
    segments = []
    window_offsets = [
        (int(start_sec * rsfreq), int(end_sec * rsfreq), start_sec, end_sec)
        for start_sec, end_sec in segment_windows_sec
    ]

    for event in events:
        if int(event[2]) not in target_ids:
            continue

        onset = int(event[0])
        for start_offset, end_offset, start_sec, end_sec in window_offsets:
            start = onset + start_offset
            end = onset + end_offset
            if end > eeg_data.shape[1]:
                continue

            segment = eeg_data[:, start:end]
            if segment.shape[1] == segment_length:
                segments.append((segment, start_sec, end_sec))

    return segments


def zscore_per_channel(signal):
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (signal - mean) / std


def parse_subject_session(vhdr_path: Path):
    match = re.fullmatch(r"(sub_[^_]+)_RSVP_([^_]+)_(pre|post)", vhdr_path.stem)
    if match is not None:
        return match.group(1), match.group(2), match.group(3)
    return vhdr_path.stem, None, None


def process_file(vhdr_path, shard_writer):
    eeg_data, ch_names, events, target_ids = preprocessing_brainvision(
        vhdr_path, l_freq=l_freq, h_freq=h_freq, sfreq=rsfreq
    )
    subject_id, rate_tag, session_id = parse_subject_session(vhdr_path)
    alignment_summary = summarize_alignment(
        ch_names,
        TARGET_60_CHS,
        list(RSVP_INTERPOLATION_RULES.keys()),
        RSVP_INTERPOLATION_RULES,
    )
    print("[RSVP][channels] %s -> %s" % (vhdr_path.name, format_alignment_log(alignment_summary)))

    if not target_ids:
        print("Skipping %s: no S  8 event found." % vhdr_path.name)
        return 0, 0

    segments = extract_segments(eeg_data, events, target_ids)
    saved_count = 0

    for i, (signal, window_start_sec, window_end_sec) in enumerate(segments):
        if signal.shape != (len(ch_names), segment_length):
            raise RuntimeError(
                "Unexpected shape for %s: %s" % (vhdr_path.name, str(signal.shape))
            )
        signal, _, synthesized = align_signal_to_target(
            signal,
            ch_names,
            interpolation_rules=RSVP_INTERPOLATION_RULES,
        )
        if signal.shape != (len(TARGET_60_CHS), segment_length):
            raise RuntimeError(
                "Unexpected harmonized shape for %s: %s"
                % (vhdr_path.name, str(signal.shape))
            )
        signal = zscore_per_channel(signal).astype(np.float16)

        window_tag = "w%d_%d" % (int(window_start_sec), int(window_end_sec))
        sample_key = "%s_%s_%06d" % (vhdr_path.stem, window_tag, saved_count)
        meta = {
            "dataset_name": dataset_name,
            "subject_id": subject_id,
            "session_id": ("%s_%s" % (subject_id, session_id)) if session_id else subject_id,
            "stimulus_rate_tag": rate_tag,
            "source_file": vhdr_path.name,
            "sample_key": sample_key,
            "sample_rate": rsfreq,
            "n_channels": len(TARGET_60_CHS),
            "n_samples": segment_length,
            "window_seconds": float(window_end_sec - window_start_sec),
            "event_name": "S  8 or S 20",
            "segment_window_after_event_sec": [window_start_sec, window_end_sec],
            "segment_index": i,
            "channel_policy": "harmonized_target_60_interpolate_fpz_fcz_po5_po6",
            "synthesized_channels": synthesized,
            "zscore_per_channel": True,
            "signal_dtype": "float16",
            "ch_names": TARGET_60_CHS_LOWER,
        }
        shard_writer.write(sample_key, signal, TARGET_60_CHS_LOWER, meta)
        saved_count += 1

    print(
        "%s: found %d segments, saved %d samples."
        % (vhdr_path.name, len(segments), saved_count)
    )
    return len(segments), saved_count


def main():
    vhdr_files = sorted(RAW_DATA_PATH.glob("*.vhdr"))
    if not vhdr_files:
        raise FileNotFoundError("No .vhdr files found under %s" % RAW_DATA_PATH)

    os.makedirs(str(SAVE_PATH), exist_ok=True)
    shard_writer = TarShardWriter(SAVE_PATH, "rsvp-mydata", samples_per_shard)

    total_segments = 0
    total_samples = 0
    try:
        pbar = tqdm(vhdr_files, desc="Processing RSVP MyData")
        for vhdr_path in pbar:
            try:
                num_segments, num_samples = process_file(vhdr_path, shard_writer)
                total_segments += num_segments
                total_samples += num_samples
                shard_info = shard_writer.get_progress_info()
                pbar.set_postfix(
                    file=vhdr_path.name,
                    samples=num_samples,
                    shard=shard_info["shard_name"],
                    shard_fill="%d/%d" % (
                        shard_info["samples_in_shard"],
                        shard_info["samples_per_shard"],
                    ),
                )
            except Exception as exc:
                tqdm.write("Failed on %s: %s" % (vhdr_path.name, exc))
    finally:
        shard_writer.close()

    print("========================================")
    print("Processed files: %d" % len(vhdr_files))
    print("Total 4s segments: %d" % total_segments)
    print("Total saved 4s samples: %d" % total_samples)
    print("Output path: %s" % SAVE_PATH)


if __name__ == "__main__":
    main()
