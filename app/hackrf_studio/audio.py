"""Speaker output through the sounddevice library (PortAudio)."""
from __future__ import annotations

import collections
import threading

import numpy as np

from .dsp import AUDIO_RATE


class AudioOutput:
    """Small jitter buffer feeding a PortAudio callback stream."""

    def __init__(self, rate: int = AUDIO_RATE, max_latency_s: float = 0.5):
        self.rate = rate
        self.volume = 0.5
        self.muted = False
        self.max_samples = int(rate * max_latency_s)
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._count = 0
        self._lock = threading.Lock()
        self._stream = None
        self.error: str | None = None
        try:
            import sounddevice as sd
            self._stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                           blocksize=1024, callback=self._callback)
            self._stream.start()
        except Exception as e:  # no audio device, PortAudio missing, ...
            self.error = str(e)
            self._stream = None

    @property
    def available(self) -> bool:
        return self._stream is not None

    tap = None      # optional callable(audio, rate): the phone remote's audio (webremote.py)

    last_rms = 0.0  # loudness of the last block (the vintage VU meter)

    def write(self, audio: np.ndarray) -> None:
        if audio.size:
            self.last_rms = float(np.sqrt(np.mean(np.square(audio[::4], dtype=np.float32))))
        tap = self.tap
        if tap is not None and audio.size:
            try:
                tap(audio, self.rate)
            except Exception:
                pass
        if not self.available or audio.size == 0:
            return
        with self._lock:
            self._chunks.append(audio)
            self._count += audio.size
            # if we fall behind (e.g. clock drift), drop the oldest audio
            while self._count > self.max_samples and self._chunks:
                self._count -= self._chunks.popleft().size

    def _callback(self, outdata, frames, _time, _status):
        out = np.zeros(frames, np.float32)
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                c = self._chunks[0]
                take = min(frames - filled, c.size)
                out[filled:filled + take] = c[:take]
                filled += take
                if take == c.size:
                    self._chunks.popleft()
                else:
                    self._chunks[0] = c[take:]
                self._count -= take
        gain = 0.0 if self.muted else self.volume
        outdata[:, 0] = out * gain

    def clear(self):
        with self._lock:
            self._chunks.clear()
            self._count = 0

    def close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001 - e.g. the headset was unplugged; nothing left to release
                pass
