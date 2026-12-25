"""Audio tones to frequency: the first step for slow-scan TV, weather fax and other tone-shift signals."""
from __future__ import annotations

import math

import numpy as np

from ..dsp import FirDecimator, Mixer, lowpass_taps


class ToneFrequency:
    """Audio in, the tone's momentary frequency (Hz) out, at a quarter of the audio rate."""

    DECIM = 4

    def __init__(self, fs: float, centre: float = 1900.0, half_width: float = 1000.0):
        self.fs = fs / self.DECIM
        self.centre = centre
        self.mixer = Mixer(fs, centre)
        self.fir = FirDecimator(lowpass_taps(half_width / fs, 500.0 / fs), self.DECIM)
        self.prev = np.complex64(1.0)

    def process(self, audio: np.ndarray) -> np.ndarray:
        z = self.fir.process(self.mixer.process(np.asarray(audio, np.float32)).astype(np.complex64))
        if not z.size:
            return np.zeros(0)
        d = z * np.conj(np.concatenate(([self.prev], z[:-1])))
        self.prev = z[-1]
        return self.centre + np.angle(d) * self.fs / (2 * math.pi)


class Track:
    """A growing record of frequency samples that gives fast averages over any time span."""

    def __init__(self, fs: float):
        self.fs = fs
        self.start = 0                          # sample number of the first value kept
        self.n = 0
        self.sums = np.zeros(1 << 16)           # running totals; sums[0] = 0, then one per sample

    @property
    def end(self) -> int:
        return self.start + self.n

    def add(self, f: np.ndarray) -> None:
        need = self.n + f.size + 1
        if need > self.sums.size:
            self.sums = np.concatenate((self.sums[:self.n + 1], np.zeros(max(self.sums.size, need))))
        self.sums[self.n + 1:need] = self.sums[self.n] + np.cumsum(f)
        self.n = need - 1

    def drop_before(self, sample: int) -> None:
        k = min(max(0, int(sample) - self.start), self.n)
        if k:
            left = self.sums[k:self.n + 1] - self.sums[k]
            self.n -= k
            self.sums[:self.n + 1] = left
            self.start += k

    def _total(self, x):
        x = np.clip(np.asarray(x, float) - self.start, 0, self.n)
        i = np.minimum(x.astype(np.int64), max(self.n - 1, 0))
        return self.sums[i] + (x - i) * (self.sums[i + 1] - self.sums[i])

    def mean(self, a, b) -> np.ndarray:
        """Average frequency between sample positions a and b (numbers or arrays, fractions allowed)."""
        return (self._total(b) - self._total(a)) / np.maximum(np.asarray(b, float) - np.asarray(a, float), 1e-9)


def tones(freqs, seconds, fs: float) -> np.ndarray:
    """Phase-continuous audio for a list of tones; exact timing, so long pictures do not drift."""
    edges = np.concatenate(([0.0], np.cumsum(np.asarray(seconds, float)))) * fs
    n = int(edges[-1])
    # the phase at each tone's edge, then a straight line between edges
    phase = np.concatenate(([0.0], np.cumsum(np.asarray(freqs, float) * np.diff(edges)))) * 2 * math.pi / fs
    return np.sin(np.interp(np.arange(n), edges, phase)).astype(np.float32)
