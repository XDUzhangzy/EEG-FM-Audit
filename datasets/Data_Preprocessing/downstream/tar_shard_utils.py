import io
import json
import tarfile
import fcntl
from pathlib import Path

import numpy as np


class TarShardWriter:
    def __init__(self, output_dir, prefix, max_count):
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.max_count = int(max_count)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = (self.output_dir / ".preprocessing.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"Another preprocessing writer is using {self.output_dir}")
        if any(self.output_dir.glob(f"{prefix}-*.tar")):
            self._lock.close()
            raise FileExistsError(f"Existing {prefix} tar shards in {self.output_dir}; use a fresh --processed directory")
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

    def write(self, sample_key, signal, meta):
        if self.count_in_shard >= self.max_count:
            self._open_new_shard()
        signal = np.asarray(signal)
        if signal.ndim > 2:
            signal = signal.reshape(signal.shape[0], -1)

        signal_buffer = io.BytesIO()
        np.save(signal_buffer, signal.astype(np.float64), allow_pickle=False)
        self._add_bytes(f"{sample_key}.signal.npy", signal_buffer.getvalue())
        self._add_bytes(
            f"{sample_key}.json",
            json.dumps(meta, ensure_ascii=True).encode("utf-8"),
        )
        self.count_in_shard += 1

    def close(self):
        if self.tar is not None:
            self.tar.close()
            self.tar = None
        if not self._lock.closed:
            self._lock.close()

    def get_progress_info(self):
        return {
            "shard_name": self.current_shard_name,
            "samples_in_shard": self.count_in_shard,
            "samples_per_shard": self.max_count,
        }


def as_ch_names_lower(ch_names):
    return [str(ch).strip().lower() for ch in ch_names]
