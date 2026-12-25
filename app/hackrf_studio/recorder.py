"""IQ recording (SigMF) and audio recording (WAV), written on a background thread."""
from __future__ import annotations

import datetime as _dt
import json
import queue
import threading
import wave

import numpy as np

from . import __version__


class _BackgroundWriter:
    """Blocks pushed from the radio thread are written by a thread of their own.

    A write error (disk full, USB drive pulled out) sets `error`; later blocks are
    ignored and the file is still closed properly by close()."""

    MAX_QUEUED_BYTES = 512 << 20     # a slow disk drops blocks instead of filling the memory

    def __init__(self):
        self.q: queue.Queue = queue.Queue(maxsize=512)
        self.dropped = 0
        self.error: str | None = None
        self._queued_bytes = 0
        self._bytes_lock = threading.Lock()
        self._t = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._t.start()

    def push(self, block) -> None:
        if self.error is not None:
            return
        nbytes = getattr(block, "nbytes", 0)
        with self._bytes_lock:
            if self._queued_bytes + nbytes > self.MAX_QUEUED_BYTES:
                self.dropped += 1
                return
            self._queued_bytes += nbytes
        try:
            self.q.put_nowait(block)
        except queue.Full:
            with self._bytes_lock:
                self._queued_bytes -= nbytes
            self.dropped += 1  # disk too slow; better to drop than stall the radio

    def _run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                with self._bytes_lock:
                    self._queued_bytes -= getattr(item, "nbytes", 0)
                if self.error is None:
                    try:
                        self._write(item)
                    except Exception as e:  # noqa: BLE001
                        self.error = f"{type(e).__name__}: {e}"
        finally:
            try:
                self._finish()
            except Exception as e:  # noqa: BLE001
                if self.error is None:
                    self.error = f"{type(e).__name__}: {e}"

    def close(self):
        # the writer thread keeps draining the queue (even after an error), so this can't block for long
        try:
            self.q.put(None, timeout=10)
        except queue.Full:
            pass
        self._t.join(timeout=10)

    def _write(self, item): ...
    def _finish(self): ...


class IQRecorder(_BackgroundWriter):
    """Writes <base>.sigmf-data + <base>.sigmf-meta.

    fmt "ci8" (HackRF-native 8-bit, 2 bytes/sample) or "cf32" (8 bytes/sample).
    """

    def __init__(self, base_path: str, sample_rate: float, center_freq: float, fmt: str = "ci8",
                 description: str = ""):
        self.base = base_path
        self.fmt = fmt
        self.samples = 0
        self.meta = {
            "global": {
                "core:datatype": f"{fmt}_le" if fmt != "ci8" else "ci8",
                "core:sample_rate": float(sample_rate),
                "core:version": "1.0.0",
                "core:hw": "HackRF One",
                "core:recorder": f"HackRF Studio {__version__}",
                "core:description": description,
            },
            "captures": [{
                "core:sample_start": 0,
                "core:frequency": float(center_freq),
                "core:datetime": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            }],
            "annotations": [],
        }
        self.f = open(base_path + ".sigmf-data", "wb")
        super().__init__()

    def _write(self, iq: np.ndarray):
        if self.fmt == "ci8":
            v = iq.view(np.float32) * 128.0  # same scaling hackrf_transfer uses
            np.clip(np.rint(v), -128, 127).astype(np.int8).tofile(self.f)
        else:
            iq.astype(np.complex64).tofile(self.f)
        self.samples += iq.size

    def _finish(self):
        try:
            self.f.close()
        finally:   # the metadata makes the recording playable even if the last write failed
            with open(self.base + ".sigmf-meta", "w", encoding="utf-8") as m:
                json.dump(self.meta, m, indent=2)

    @property
    def seconds(self) -> float:
        return self.samples / self.meta["global"]["core:sample_rate"]


class WavRecorder(_BackgroundWriter):
    def __init__(self, path: str, rate: int):
        self.path = path
        self.rate = rate
        self.samples = 0
        self.w = wave.open(path, "wb")
        self.w.setnchannels(1)
        self.w.setsampwidth(2)
        self.w.setframerate(rate)
        super().__init__()

    def _write(self, audio: np.ndarray):
        self.w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        self.samples += audio.size

    def _finish(self):
        self.w.close()

    @property
    def seconds(self) -> float:
        return self.samples / self.rate
