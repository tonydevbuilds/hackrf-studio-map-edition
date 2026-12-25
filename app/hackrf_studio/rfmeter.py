"""Signal-strength helpers that run on the radio thread (engine.tool).

ChannelPowerScan steps the HackRF through a list of channels (the FPV video
channels of a band) and measures how much power each one has.
PowerTrack holds one frequency and reports a smoothed strength, with an
optional pitch tone, for finding a transmitter with a directional antenna.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .dsp import AUDIO_RATE, psd_db

DC_GUARD = 250e3        # ignore the HackRF's centre spike


def band_power(iq: np.ndarray, fs: float, center: float, freq: float, bw: float,
               nfft: int = 1024) -> tuple[float, float, float]:
    """(total dBFS in freq +- bw/2, peak bin dBFS there, noise estimate in dBFS for the same
    bandwidth: the median bin of the whole block times the number of bins)."""
    p = psd_db(iq, nfft)
    if p is None:
        return -200.0, -200.0, -200.0
    df = fs / nfft
    f = center + (np.arange(nfft) - nfft / 2) * df
    sel = (np.abs(f - freq) <= bw / 2) & (np.abs(f - center) > DC_GUARD)
    sel[:nfft // 40] = False                    # the HackRF filter roll-off at the edges
    sel[-nfft // 40:] = False
    med = float(np.median(p))
    nsel = int(sel.sum())
    if not nsel:
        return -200.0, -200.0, med
    lin = 10 ** (p[sel] / 10)
    # psd_db is normalised per bin: total power in the band = sum over its bins
    total_db = 10 * math.log10(float(np.sum(lin)) + 1e-30)
    return total_db, float(np.max(p[sel])), med + 10 * math.log10(nsel)


class ChannelPowerScan:
    """Visit each channel (centre the HackRF on it) and record its power."""

    SETTLE_BLOCKS = 2
    MEASURE_BLOCKS = 2

    def __init__(self, channels: list[tuple[str, float]], bw: float = 8e6, passes: int = 1):
        self.channels = list(channels)          # [(label, Hz)]
        self.bw = bw
        self.passes = passes
        self.levels: dict[float, float] = {}    # Hz -> dBFS (strongest seen)
        self.floor: dict[float, float] = {}     # Hz -> median dBFS of that tuning (noise estimate)
        self.i = -1
        self.pass_no = 0
        self.done = False
        self._settle = 0
        self._acc: list[float] = []
        self._flo: list[float] = []
        self.lock = threading.Lock()
        self.started = time.monotonic()

    def progress(self) -> tuple[int, int]:
        return max(0, self.i) + self.pass_no * len(self.channels), len(self.channels) * self.passes

    def results(self) -> list[tuple[str, float, float, float]]:
        """[(label, Hz, level dBFS, level above the noise dB)], strongest first."""
        with self.lock:
            if not self.levels:
                return []
            # A wide video signal fills most of its own tuning, so that tuning's median says little
            # about the noise: use the quieter tunings (a low percentile over all channels) instead.
            ref = float(np.percentile(list(self.floor.values()), 25)) if self.floor else min(self.levels.values())
            out = [(lab, f, self.levels[f], self.levels[f] - ref)
                   for lab, f in self.channels if f in self.levels]
        return sorted(out, key=lambda r: -r[3])

    def _tune(self, engine, src):
        _lab, f = self.channels[self.i]
        src.set_center_freq(f)
        engine._retune_demod()
        self._settle = self.SETTLE_BLOCKS
        self._acc, self._flo = [], []

    def step(self, engine, src, iq) -> None:
        if self.done or not self.channels:
            self.done = True
            return
        if self.i < 0:
            self.i = 0
            self._tune(engine, src)
            return
        if self._settle > 0:
            self._settle -= 1
            return
        _lab, f = self.channels[self.i]
        total_db, _pk, noise_db = band_power(iq, src.sample_rate, src.center_freq, f, self.bw)
        self._acc.append(total_db)
        self._flo.append(noise_db)
        if len(self._acc) < self.MEASURE_BLOCKS:
            return
        with self.lock:
            lv = max(self._acc)
            self.levels[f] = max(lv, self.levels.get(f, -200.0)) if self.pass_no else lv
            self.floor[f] = float(np.median(self._flo))
        self.i += 1
        if self.i >= len(self.channels):
            self.pass_no += 1
            if self.pass_no >= self.passes:
                self.done = True
                return
            self.i = 0
        self._tune(engine, src)


WIDE_REF_DB = -90.0     # reference for the meter of wide signals (no noise beside them to compare)


class PowerTrack:
    """Hold `freq` and measure its strength every block (a 'hot/cold' meter).

    Wide signals (video links) are measured as total power in `bw`; narrow or
    hopping ones as the strongest bin, with a slow decay so short bursts show.
    """

    def __init__(self, freq: float, bw: float, tone: bool = False):
        self.freq = float(freq)
        self.bw = float(bw)
        self.tone = tone
        self.level = -200.0        # smoothed dBFS
        self.peak = -200.0         # highest smoothed level since reset
        self.floor = -200.0        # rough noise estimate (dBFS in the same bandwidth)
        self.history: list[float] = []
        self.lock = threading.Lock()
        self._phase = 0.0
        self.centered = False

    def center_for(self, fs: float) -> float:
        """Where to put the HackRF: on the signal for wide ones, beside it for narrow ones."""
        if self.bw >= 4e6:
            return self.freq
        return self.freq + min(fs / 4, self.bw / 2 + 2e6)

    def reset_peak(self):
        with self.lock:
            self.peak = self.level

    def step(self, engine, src, iq) -> None:
        fs = src.sample_rate
        if not self.centered and getattr(src, "can_tune", True):
            c = self.center_for(fs)
            if src.center_freq != c:
                src.set_center_freq(c)
                engine._retune_demod()
            self.centered = True
            return
        nfft = 2048
        total_db, pk, noise_db = band_power(iq, fs, src.center_freq, self.freq, self.bw, nfft=nfft)
        narrow = self.bw < 4e6
        raw = pk if narrow else total_db
        nsel = max(1.0, self.bw / (fs / nfft))
        flo = noise_db - 10 * math.log10(nsel) if narrow else noise_db
        with self.lock:
            if self.level <= -199:
                self.level = raw
            elif narrow and raw < self.level:
                self.level = max(raw, self.level - 1.5)          # slow decay so short bursts show
            else:
                self.level = 0.6 * self.level + 0.4 * raw
            if narrow:
                self.floor = flo if self.floor <= -199 else 0.95 * self.floor + 0.05 * flo
            else:
                # A wide signal fills the whole tuning, so there's no noise beside it to compare
                # with: show its absolute level against a fixed -90 dBFS reference instead.
                self.floor = WIDE_REF_DB
            self.peak = max(self.peak, self.level)
            self.history.append(self.level)
            del self.history[:-600]
            lvl = self.level - self.floor
            if not narrow:
                lvl /= 2.0          # 0..80 dB of absolute range onto the tone's 0..40 dB scale
        if self.tone and engine.audio is not None:
            n = int(iq.size * AUDIO_RATE / fs)
            pitch = 300.0 + 40.0 * max(0.0, min(40.0, lvl))        # 300 Hz (nothing) .. 1900 Hz (strong)
            ph = self._phase + 2 * np.pi * pitch * np.arange(1, n + 1) / AUDIO_RATE
            self._phase = float(ph[-1] % (2 * np.pi))
            engine.audio.write((0.25 * np.sin(ph)).astype(np.float32))

    def snapshot(self) -> dict:
        with self.lock:
            return {"freq": self.freq, "bw": self.bw, "level": self.level, "peak": self.peak,
                    "floor": self.floor, "above": self.level - self.floor, "history": list(self.history),
                    "ref": "noise" if self.bw < 4e6 else "absolute"}
