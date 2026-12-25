"""VOR navigation beacons (108-118 MHz): which direction from the beacon you are in.

A VOR sends two 30 Hz tones.  One is the same all around; the other is delayed by your compass
direction from the beacon.  The delay is the "radial".  For learning only, never for navigation.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .morse import MorseDecoder

SUBCARRIER = 9960.0
NEED_HZ = 21_000                    # channel width that lets the 9960 Hz tone through


class VorDecoder:
    """process(envelope of the AM signal, rate) and ident(audio); emits ("VOR", text, radial=degrees)."""

    name = "VOR"
    BLOCK_S, EVERY = 1.0, 3

    def __init__(self, fs: float, fs_audio: float = 48_000.0, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.fs = fs
        self.n = int(round(fs * self.BLOCK_S))
        self.buf = np.zeros(0)
        self.lp = signal.firwin(int(fs / 1000) * 2 + 1, 1000.0 / (fs / 2))
        self.win = np.hanning(self.n)
        t = np.arange(self.n) / fs
        self.tone30 = self.win * np.exp(-2j * math.pi * 30.0 * t)
        self.down = np.exp(-2j * math.pi * SUBCARRIER * t)
        self.recent: list[complex] = []
        self.blocks = 0
        self.name_seen = ""
        self.morse = MorseDecoder(fs_audio, self._morse, tone=1020.0)

    def process(self, envelope: np.ndarray) -> None:
        self.buf = np.concatenate((self.buf, envelope))
        while self.buf.size >= self.n:
            x, self.buf = self.buf[:self.n], self.buf[self.n:]
            self._measure(x)

    def ident(self, audio: np.ndarray, gain: float = 1.0) -> None:
        self.morse.process(audio, gain)

    def _morse(self, _kind, text, **_kw) -> None:
        # the three-letter name repeats; take a word seen in clean Morse
        for w in text.split():
            if len(w) == 3 and w.isalpha():
                self.name_seen = w

    def _measure(self, x: np.ndarray) -> None:
        dc = float(x.mean())
        if dc <= 0:
            return
        x = x / dc - 1.0
        scale = 2.0 / self.win.sum()
        var = np.sum(x * self.tone30) * scale
        z = np.convolve(x * self.down, self.lp, mode="same")
        depth = 2 * float(np.median(np.abs(z)))
        f = np.angle(z[1:] * np.conj(z[:-1])) * self.fs / (2 * math.pi)
        ref = np.sum(f * self.tone30[1:]) * scale * np.exp(1j * math.pi * 30.0 / self.fs)
        # a real VOR: about 30 % of each tone, and 480 Hz of swing on the 9960 Hz one
        if not (0.1 < abs(var) < 0.6 and 0.08 < depth < 0.6 and 300 < abs(ref) < 650):
            self.recent.clear()
            self.blocks = 0
            return
        self.recent.append(ref * np.conj(var) / abs(ref * var))
        del self.recent[:-5]
        self.blocks += 1
        if self.blocks % self.EVERY == 0:
            mean = sum(self.recent) / len(self.recent)
            radial = math.degrees(math.atan2(mean.imag, mean.real)) % 360
            if abs(mean) > 0.95:
                who = f"{self.name_seen}: " if self.name_seen else ""
                self.emit("VOR", f"{who}radial {radial:.0f}° (you are {_compass(radial)} of the beacon)",
                          radial=radial, ident=self.name_seen)


def _compass(deg: float) -> str:
    return ("north", "northeast", "east", "southeast", "south", "southwest", "west",
            "northwest")[int((deg + 22.5) // 45) % 8]


def vor_envelope(radial: float, seconds: float, fs: float, ident: np.ndarray | None = None) -> np.ndarray:
    """The AM envelope of a VOR heard on a radial (for tests)."""
    t = np.arange(int(seconds * fs)) / fs
    w = 2 * math.pi * 30.0 * t
    x = 1 + 0.3 * np.cos(w - math.radians(radial)) + 0.3 * np.cos(2 * math.pi * SUBCARRIER * t + 16 * np.sin(w))
    if ident is not None:
        x[:ident.size] += 0.08 * ident[:x.size]
    return x
