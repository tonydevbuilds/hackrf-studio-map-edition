"""Audio FSK demodulator (Bell 202 for APRS/AX.25, and SAME weather alerts)."""
from __future__ import annotations

import math

import numpy as np

from ..dsp import Resampler, dc_block
from .common import ClockRecovery, lowpass


class AfskDemod:
    """Discriminator/audio samples in, hard bits (0 = space, 1 = mark) out."""

    def __init__(self, fs_in: float, baud: float, mark: float, space: float, spb: int = 16):
        self.baud = baud
        self.fs = baud * spb
        top = max(mark, space) + baud
        # an FM discriminator's output carries the carrier's frequency error as DC (a few
        # kHz with a HackRF), which leaks into the tone correlators: block it
        self.dcb = dc_block(fs_in, min(100.0, 0.1 * min(mark, space)))
        self.pre = lowpass(fs_in, min(top, 0.45 * self.fs), 63)
        self.res = Resampler(fs_in, self.fs)
        self.mark, self.space = mark, space
        self.spb = spb
        self.hist = np.zeros(spb - 1)
        self.t = 0                      # sample counter for the local oscillators
        self.post = lowpass(self.fs, baud * 0.75, 31)
        self.clock = ClockRecovery(spb, gain=0.3)
        self.level = 0.0                # recent input power (for squelch)

    def soft(self, x: np.ndarray) -> np.ndarray:
        y = self.res.process(self.pre.process(self.dcb.process(np.asarray(x, np.float64))))
        if y.size == 0:
            return y
        self.level = 0.9 * self.level + 0.1 * float(np.mean(y * y))
        yy = np.concatenate((self.hist, y))
        self.hist = yy[-(self.spb - 1):]
        n = self.t + np.arange(yy.size) - (self.spb - 1)
        # correlate against one bit of each tone: |sum x * e^-jwt| over a sliding window
        osc_m = np.exp(-2j * math.pi * self.mark * n / self.fs)
        osc_s = np.exp(-2j * math.pi * self.space * n / self.fs)
        box = np.ones(self.spb)
        m = np.abs(np.convolve(yy * osc_m, box, mode="valid"))
        s = np.abs(np.convolve(yy * osc_s, box, mode="valid"))
        self.t += y.size
        d = (m - s) / (m + s + 1e-9)
        return self.post.process(d)

    def process(self, x: np.ndarray) -> list[int]:
        d = self.soft(x)
        return self.clock.process(d)


def afsk_modulate(bits, fs: float, baud: float, mark: float, space: float, phase: float = 0.0) -> np.ndarray:
    """Continuous-phase AFSK audio for a bit/level list (1 = mark)."""
    spb = fs / baud
    n = int(round(len(bits) * spb))
    idx = np.minimum((np.arange(n) / spb).astype(np.int64), len(bits) - 1)
    f = np.where(np.asarray(bits)[idx] == 1, mark, space)
    ph = phase + 2 * math.pi * np.cumsum(f) / fs
    return np.sin(ph)
