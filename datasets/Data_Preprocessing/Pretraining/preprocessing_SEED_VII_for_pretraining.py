"""
SEED-VII preprocessing script for pretraining.

Processing order:
    filter -> 50 Hz notch -> resample -> detect raw trigger 1/2 pairs -> split into 4s windows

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
import warnings
from pathlib import Path
from typing import List, Sequence, Tuple

import mne
import numpy as np
from tqdm import tqdm

from channel_harmonization import (
    TARGET_60_CHS,
    TARGET_60_CHS_LOWER,
    align_signal_to_target,
    format_alignment_log,
    summarize_alignment,
)


RAW_DATA_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/Datasets/SEED/SEED-VII/EEG_raw")
SAVE_PATH = Path("/media/zhangzy/Data-4T/Zhangzy/PretrainingDataset/SEED_VII_webdataset")

# preprocessing parameters
l_freq = 0.3
h_freq = 75.0
notch_freq = 50.0
rsfreq = 200
window_seconds = 4.0
window_length = int(window_seconds * rsfreq)

dataset_name = "SEED-VII"
samples_per_shard = 4000
drop_channels = {"M1", "M2", "HEO", "VEO", "ECG"}
session_label_ids = [
    [4, 3, 0, 2, 5, 5, 2, 0, 3, 4, 4, 3, 0, 2, 5, 5, 2, 0, 3, 4],
    [5, 2, 1, 3, 6, 6, 3, 1, 2, 5, 5, 2, 1, 3, 6, 6, 3, 1, 2, 5],
    [4, 6, 0, 1, 5, 5, 1, 0, 6, 4, 4, 6, 0, 1, 5, 5, 1, 0, 6, 4],
    [0, 2, 1, 6, 4, 4, 6, 1, 2, 0, 0, 2, 1, 6, 4, 4, 6, 1, 2, 0],
]
label_id_to_name = {
    0: "Disgust",
    1: "Fear",
    2: "Sad",
    3: "Neutral",
    4: "Happy",
    5: "Anger",
    6: "Surprise",
}


def patch_mne_cnt_integer_overflow() -> None:
    import mne.io.cnt.cnt as cnt_mod

    if getattr(cnt_mod, "_eegfm_cnt_int_patch", False):
        return

    original_get_cnt_info = cnt_mod._get_cnt_info

    def _get_cnt_info_safe(input_fname, eog, ecg, emg, misc, data_format, date_format, header):
        data_offset = 900
        cnt_info = dict()
        with open(input_fname, "rb", buffering=0) as fid:
            fid.seek(21)
            patient_id = cnt_mod.read_str(fid, 20)
            patient_id = int(patient_id) if patient_id.isdigit() else 0
            fid.seek(121)
            patient_name = cnt_mod.read_str(fid, 20).split()
            last_name = patient_name[0] if len(patient_name) > 0 else ""
            first_name = patient_name[-1] if len(patient_name) > 0 else ""
            fid.seek(2, 1)
            sex = cnt_mod.read_str(fid, 1)
            if sex == "M":
                sex = cnt_mod.FIFF.FIFFV_SUBJ_SEX_MALE
            elif sex == "F":
                sex = cnt_mod.FIFF.FIFFV_SUBJ_SEX_FEMALE
            else:
                sex = cnt_mod.FIFF.FIFFV_SUBJ_SEX_UNKNOWN
            hand = cnt_mod.read_str(fid, 1)
            if hand == "R":
                hand = cnt_mod.FIFF.FIFFV_SUBJ_HAND_RIGHT
            elif hand == "L":
                hand = cnt_mod.FIFF.FIFFV_SUBJ_HAND_LEFT
            else:
                hand = None
            fid.seek(205)
            session_label = cnt_mod.read_str(fid, 20)

            session_date = f"{cnt_mod.read_str(fid, 10)} {cnt_mod.read_str(fid, 12)}"
            meas_date = cnt_mod._session_date_2_meas_date(session_date, date_format)

            fid.seek(370)
            n_channels = int(np.fromfile(fid, dtype="<u2", count=1).item())
            fid.seek(376)
            sfreq = float(int(np.fromfile(fid, dtype="<u2", count=1).item()))
            if eog == "header":
                fid.seek(402)
                eog = [int(idx) for idx in np.fromfile(fid, dtype="i2", count=2) if idx >= 0]
            fid.seek(438)
            lowpass_toggle = int(np.fromfile(fid, "i1", count=1).item())
            highpass_toggle = int(np.fromfile(fid, "i1", count=1).item())

            fid.seek(864)
            n_samples = int(np.fromfile(fid, dtype="<u4", count=1).item())
            n_samples_header = n_samples
            fid.seek(869)
            lowcutoff = np.fromfile(fid, dtype="f4", count=1).item()
            fid.seek(2, 1)
            highcutoff = np.fromfile(fid, dtype="f4", count=1).item()

            event_offset = int(
                cnt_mod._compute_robust_event_table_position(fid=fid, data_format=data_format)
            )
            fid.seek(890)
            cnt_info["continuous_seconds"] = np.fromfile(fid, dtype="<f4", count=1).item()

            if event_offset < data_offset:
                data_size = int(n_samples * n_channels)
            else:
                data_size = int(event_offset - (data_offset + 75 * n_channels))

            cnt_mod._check_option("data_format", data_format, ["auto", "int16", "int32"])
            if data_format == "auto":
                bytes_per_sample = data_size // max(n_samples * n_channels, 1) if n_samples else 0
                if n_samples == 0 or bytes_per_sample not in [2, 4]:
                    warnings.warn(
                        "Could not define the number of bytes automatically. Defaulting to 2.",
                        RuntimeWarning,
                    )
                    n_bytes = 2
                    n_samples = data_size // max(n_bytes * n_channels, 1)
                    annotations = cnt_mod._read_annotations_cnt(input_fname, data_format="int16")
                    if len(annotations) and annotations.onset[-1] * sfreq > n_samples:
                        n_bytes = 4
                        n_samples = n_samples_header
                        warnings.warn(
                            "Annotations are outside data range. Changing data format to 'int32'.",
                            RuntimeWarning,
                        )
                else:
                    n_bytes = int(bytes_per_sample)
            else:
                n_bytes = 2 if data_format == "int16" else 4
                n_samples = data_size // max(n_bytes * n_channels, 1)
                if n_samples_header != 0:
                    n_samples = n_samples_header

            cnt_info["channel_offset"] = int(np.fromfile(fid, dtype="<i4", count=1).item())
            if cnt_info["channel_offset"] > 1:
                cnt_info["channel_offset"] //= n_bytes
            else:
                cnt_info["channel_offset"] = 1

            ch_names, cals, baselines, chs, pos = (list(), list(), list(), list(), list())
            bads = list()
            cnt_mod._validate_type(header, str, "header")
            cnt_mod._check_option("header", header, ("auto", "new", "old"))
            for ch_idx in range(n_channels):
                fid.seek(data_offset + 75 * ch_idx)
                ch_name = cnt_mod.read_str(fid, 10)
                ch_names.append(ch_name)

                if header in ("new", "auto"):
                    fid.seek(data_offset + 75 * ch_idx + 14)
                    if np.fromfile(fid, dtype="u1", count=1).item():
                        bads.append(ch_name)
                if header in ("old", "auto"):
                    fid.seek(data_offset + 75 * ch_idx + 4)
                    if np.fromfile(fid, dtype="u1", count=1).item():
                        bads.append(ch_name)

                fid.seek(data_offset + 75 * ch_idx + 19)
                xy = np.fromfile(fid, dtype="f4", count=2)
                xy[1] *= -1
                pos.append(xy)
                fid.seek(data_offset + 75 * ch_idx + 47)
                baselines.append(int(np.fromfile(fid, dtype="i2", count=1).item()))
                fid.seek(data_offset + 75 * ch_idx + 59)
                sensitivity = np.fromfile(fid, dtype="f4", count=1).item()
                fid.seek(data_offset + 75 * ch_idx + 71)
                cal = np.fromfile(fid, dtype="f4", count=1).item()
                cals.append(cal * sensitivity * 1e-6 / 204.8)

        info = cnt_mod._empty_info(sfreq)
        if lowpass_toggle == 1:
            info["lowpass"] = highcutoff
        if highpass_toggle == 1:
            info["highpass"] = lowcutoff
        subject_info = {
            "hand": hand,
            "id": patient_id,
            "sex": sex,
            "first_name": first_name,
            "last_name": last_name,
        }
        subject_info = {key: val for key, val in subject_info.items() if val is not None}

        if eog == "auto":
            eog = cnt_mod._find_channels(ch_names, "EOG")
        if ecg == "auto":
            ecg = cnt_mod._find_channels(ch_names, "ECG")
        if emg == "auto":
            emg = cnt_mod._find_channels(ch_names, "EMG")

        chs = cnt_mod._create_chs(
            ch_names,
            cals,
            cnt_mod.FIFF.FIFFV_COIL_EEG,
            cnt_mod.FIFF.FIFFV_EEG_CH,
            eog,
            ecg,
            emg,
            misc,
        )
        eegs = [
            idx
            for idx, ch in enumerate(chs)
            if ch["coil_type"] == cnt_mod.FIFF.FIFFV_COIL_EEG
        ]
        coords = cnt_mod._topo_to_sphere(pos, eegs)
        locs = np.full((len(chs), 12), np.nan)
        locs[:, :3] = coords
        dig = cnt_mod._make_dig_points(
            dig_ch_pos=dict(zip(ch_names, coords)),
            coord_frame="head",
            add_missing_fiducials=True,
        )
        for ch, loc in zip(chs, locs):
            ch.update(loc=loc)

        cnt_info.update(baselines=np.array(baselines), n_samples=int(n_samples), n_bytes=int(n_bytes))

        session_label = None if str(session_label) == "" else str(session_label)
        info.update(
            meas_date=meas_date,
            dig=dig,
            description=session_label,
            subject_info=subject_info,
            chs=chs,
        )
        info._unlocked = False
        info._update_redundant()
        info["bads"] = bads
        return info, cnt_info

    cnt_mod._get_cnt_info = _get_cnt_info_safe
    cnt_mod._eegfm_cnt_int_patch = True
    cnt_mod._eegfm_original_get_cnt_info = original_get_cnt_info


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


def zscore_per_channel(signal):
    mean = signal.mean(axis=1, keepdims=True)
    std = signal.std(axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (signal - mean) / std


def preprocessing_cnt(cnt_path, l_freq=0.1, h_freq=75.0, sfreq=200):
    patch_mne_cnt_integer_overflow()
    raw = mne.io.read_raw_cnt(cnt_path, preload=True, verbose=False)

    keep_channels = [ch for ch in raw.ch_names if ch not in drop_channels]
    raw.pick(keep_channels)

    raw.filter(l_freq=l_freq, h_freq=h_freq, n_jobs=1, verbose=False)
    raw.notch_filter(freqs=notch_freq, n_jobs=1, verbose=False)
    raw.resample(sfreq, n_jobs=1, verbose=False)

    eeg_data = raw.get_data(units="uV")
    raw_ch_names = list(raw.ch_names)
    eeg_data, _, synthesized = align_signal_to_target(eeg_data, raw_ch_names)
    annotations = list(zip(raw.annotations.description, raw.annotations.onset))
    return eeg_data, TARGET_60_CHS, annotations, synthesized, raw_ch_names


def extract_trial_ranges_from_annotations(
    annotations: Sequence[Tuple[str, float]],
    sfreq: int,
) -> List[Tuple[int, int, float, float]]:
    trial_ranges: List[Tuple[int, int, float, float]] = []
    current_start_sec = None

    for description, onset_sec in annotations:
        description = str(description).strip()
        if description == "1":
            current_start_sec = float(onset_sec)
        elif description == "2":
            if current_start_sec is None:
                continue
            end_sec = float(onset_sec)
            if end_sec > current_start_sec:
                start_idx = int(round(current_start_sec * sfreq))
                end_idx = int(round(end_sec * sfreq))
                if end_idx > start_idx:
                    trial_ranges.append((start_idx, end_idx, current_start_sec, end_sec))
            current_start_sec = None
        else:
            continue

    return trial_ranges


def trim_to_tail_aligned_windows(signal: np.ndarray, window_size: int) -> np.ndarray:
    usable_length = (signal.shape[1] // window_size) * window_size
    if usable_length < window_size:
        return signal[:, :0]
    return signal[:, signal.shape[1] - usable_length :]


def parse_subject_session(cnt_path: Path):
    parts = cnt_path.stem.split("_")
    if len(parts) >= 3:
        return parts[0], parts[2], parts[1]
    if len(parts) >= 2:
        return parts[0], parts[1], None
    return cnt_path.stem, None, None


def process_file(cnt_path, shard_writer):
    eeg_data, ch_names, annotations, synthesized, raw_ch_names = preprocessing_cnt(
        cnt_path, l_freq=l_freq, h_freq=h_freq, sfreq=rsfreq
    )
    subject_id, session_id, recording_date = parse_subject_session(cnt_path)
    session_index = int(cnt_path.stem.rsplit("_", 1)[-1]) - 1
    if session_index < 0 or session_index >= len(session_label_ids):
        raise RuntimeError("Unsupported session index for %s" % cnt_path.name)
    trial_label_ids = session_label_ids[session_index]
    trial_ranges = extract_trial_ranges_from_annotations(annotations, rsfreq)
    if not trial_ranges:
        tqdm.write("Skipping %s because no valid trigger 1->2 pairs were found." % cnt_path.name)
        return 0
    if len(trial_ranges) > len(trial_label_ids):
        raise RuntimeError("Too many trial ranges in %s: %d > %d" % (cnt_path.name, len(trial_ranges), len(trial_label_ids)))
    print(
        "[SEED_VII][channels] %s -> %s"
        % (
            cnt_path.name,
            format_alignment_log(summarize_alignment(raw_ch_names, TARGET_60_CHS, synthesized)),
        )
    )

    ch_names_lower = TARGET_60_CHS_LOWER
    total_windows = 0

    for trial_idx, (start_idx, end_idx, start_sec, end_sec) in enumerate(trial_ranges, start=1):
        label_id = trial_label_ids[trial_idx - 1]
        label_name = label_id_to_name[label_id]
        trial_signal = eeg_data[:, start_idx:end_idx]
        trial_signal = trim_to_tail_aligned_windows(trial_signal, window_length)
        if trial_signal.shape[1] < window_length:
            continue

        num_windows = trial_signal.shape[1] // window_length
        trial_offset_sec = end_sec - (trial_signal.shape[1] / rsfreq)

        for window_idx in range(num_windows):
            window_start = window_idx * window_length
            window_end = (window_idx + 1) * window_length
            signal = trial_signal[:, window_start:window_end]
            signal = zscore_per_channel(signal).astype(np.float16)

            sample_key = "%s_trial%02d_%06d" % (cnt_path.stem, trial_idx, total_windows)
            meta = {
                "dataset_name": dataset_name,
                "subject_id": subject_id,
                "session_id": ("%s_%s" % (subject_id, session_id)) if session_id else subject_id,
                "recording_date": recording_date,
                "source_file": cnt_path.name,
                "sample_key": sample_key,
                "sample_rate": rsfreq,
                "n_channels": len(TARGET_60_CHS),
                "n_samples": window_length,
                "window_seconds": window_seconds,
                "trial_index": trial_idx,
                "label_name": label_name,
                "label_id": label_id,
                "trial_start_sec": start_sec,
                "trial_end_sec": end_sec,
                "window_index_within_trial": window_idx,
                "window_start_sec_within_trial": trial_offset_sec + window_idx * window_seconds,
                "window_end_sec_within_trial": trial_offset_sec + (window_idx + 1) * window_seconds,
                "tail_aligned_windowing": True,
                "trigger_pair": ["1", "2"],
                "channel_policy": "harmonized_target_60_drop_cb1_cb2",
                "synthesized_channels": synthesized,
                "zscore_per_channel": True,
                "signal_dtype": "float16",
                "ch_names": ch_names_lower,
            }
            shard_writer.write(sample_key, signal, ch_names_lower, meta)
            total_windows += 1

    print("%s: found %d trials, saved %d windows." % (cnt_path.name, len(trial_ranges), total_windows))
    return total_windows


def main():
    cnt_files = sorted(RAW_DATA_PATH.glob("*.cnt"))
    if not cnt_files:
        raise FileNotFoundError("No .cnt files found under %s" % RAW_DATA_PATH)

    os.makedirs(str(SAVE_PATH), exist_ok=True)
    shard_writer = TarShardWriter(SAVE_PATH, "seedvii", samples_per_shard)

    total_windows = 0
    try:
        pbar = tqdm(cnt_files, desc="Processing SEED-VII")
        for cnt_path in pbar:
            try:
                num_windows = process_file(cnt_path, shard_writer)
                total_windows += num_windows
                shard_info = shard_writer.get_progress_info()
                pbar.set_postfix(
                    file=cnt_path.name,
                    windows=num_windows,
                    shard=shard_info["shard_name"],
                    shard_fill="%d/%d" % (
                        shard_info["samples_in_shard"],
                        shard_info["samples_per_shard"],
                    ),
                )
            except Exception as exc:
                tqdm.write("Failed on %s: %s" % (cnt_path.name, exc))
    finally:
        shard_writer.close()

    print("========================================")
    print("Processed files: %d" % len(cnt_files))
    print("Total saved 4s windows: %d" % total_windows)
    print("Output path: %s" % SAVE_PATH)


if __name__ == "__main__":
    main()
