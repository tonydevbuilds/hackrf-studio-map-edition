"""Shared pieces for the digital decoders: filters, resampling, clock recovery, HDLC."""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from ..dsp import IIR, DecimationChain, Resampler


class RealDecimator:
    """Low-pass and decimate a real signal to roughly `target` samples/s."""

    def __init__(self, fs_in: float, target: float, cutoff: float):
        self.chain = DecimationChain(fs_in, target, 2.0 * cutoff)
        self.out_rate = self.chain.out_rate

    def process(self, x: np.ndarray) -> np.ndarray:
        return self.chain.process(np.asarray(x, np.float32).astype(np.complex64)).real.astype(np.float64)


class ComplexResampler:
    """Linear-interpolation resampler for band-limited complex signals."""

    def __init__(self, fs_in: float, fs_out: float):
        self.re = Resampler(fs_in, fs_out)
        self.im = Resampler(fs_in, fs_out)

    def process(self, x: np.ndarray) -> np.ndarray:
        r = self.re.process(x.real)
        i = self.im.process(x.imag)
        n = min(r.size, i.size)
        return (r[:n] + 1j * i[:n]).astype(np.complex64)


class Fir:
    """Stateful FIR filter for real signals."""

    def __init__(self, taps):
        self.f = IIR(np.asarray(taps, float), [1.0])

    def process(self, x):
        return self.f.process(np.asarray(x, float))


def lowpass(fs: float, cutoff: float, ntaps: int = 63) -> Fir:
    return Fir(signal.firwin(ntaps, min(cutoff / (fs / 2), 0.99)))


class ClockRecovery:
    """Transition-tracking bit clock (a simple digital PLL).

    Feed it a real "soft bit" signal whose sign is the bit value; it returns the
    sampled bits as a list of 0/1 and keeps its phase between calls.
    """

    def __init__(self, samples_per_bit: float, gain: float = 0.25):
        self.spb = float(samples_per_bit)
        self.gain = gain
        self.t_next = self.spb / 2.0   # next sampling instant, in samples of the current block
        self.prev = 0.0                # last sample of the previous block

    def process(self, x: np.ndarray) -> list[int]:
        n = x.size
        if n == 0:
            return []
        xx = np.concatenate(([self.prev], x))
        s = xx > 0
        # transitions between xx[i] and xx[i+1]  -> position (i - 1) + frac in block coordinates
        idx = np.nonzero(s[1:] != s[:-1])[0]
        a = xx[idx]
        b = xx[idx + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(a != b, a / (a - b), 0.5)
        trans = (idx - 1 + frac).tolist()
        bits = []
        t = self.t_next
        spb, half, g = self.spb, self.spb / 2.0, self.gain
        sbits = s[1:]
        for tr in trans:
            while t < tr:
                k = int(t + 0.5)
                bits.append(1 if sbits[min(max(k, 0), n - 1)] else 0)
                t += spb
            # a transition should fall half a bit before the next sampling instant
            err = tr - (t - half)
            if -half < err < half:
                t += g * err
        while t < n - 0.5:
            k = int(t + 0.5)
            bits.append(1 if sbits[min(k, n - 1)] else 0)
            t += spb
        self.t_next = t - n
        self.prev = float(x[-1])
        return bits


# --------------------------------------------------------------------------
# HDLC (AX.25, AIS): NRZI, flags, bit stuffing, CRC-16/X.25
# --------------------------------------------------------------------------
def _crc_table():
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
        t.append(c)
    return t


_CRC = _crc_table()


def crc16_x25(data: bytes) -> int:
    c = 0xFFFF
    for b in data:
        c = (c >> 8) ^ _CRC[(c ^ b) & 0xFF]
    return c ^ 0xFFFF


class Hdlc:
    """NRZI-decode raw channel bits and return frames whose FCS is good.

    Frames are returned as bytes without the FCS. `min_len`/`max_len` bound
    the payload size (bytes, without FCS).
    """

    def __init__(self, min_len: int, max_len: int):
        self.min_len, self.max_len = min_len, max_len
        self.last_level = 0
        self.shift = 0
        self.ones = 0
        self.bits: list[int] | None = None   # bits of the frame being collected

    def process(self, raw_bits) -> list[bytes]:
        frames = []
        last = self.last_level
        shift, ones, bits = self.shift, self.ones, self.bits
        maxbits = (self.max_len + 2) * 8 + 8
        for lvl in raw_bits:
            b = 1 if lvl == last else 0       # NRZI: no change = 1
            last = lvl
            shift = ((shift << 1) | b) & 0xFF
            if shift == 0x7E:                 # flag 01111110 (in arrival order)
                if bits is not None:
                    f = self._finish(bits[:-7])
                    if f is not None:
                        frames.append(f)
                bits = []
                ones = 0
                continue
            if bits is None:
                continue
            if b:
                ones += 1
                if ones > 6:                  # abort / idle
                    bits = None
                    ones = 0
                    continue
                bits.append(1)
            else:
                if ones == 5:                 # stuffed zero
                    ones = 0
                    continue
                ones = 0
                bits.append(0)
            if len(bits) > maxbits:
                bits = None
        self.last_level, self.shift, self.ones, self.bits = last, shift, ones, bits
        return frames

    def _finish(self, bits: list[int]) -> bytes | None:
        nbytes = len(bits) // 8
        if nbytes < self.min_len + 2 or nbytes > self.max_len + 2 or len(bits) % 8:
            return None
        out = bytearray(nbytes)
        for i in range(nbytes):
            v = 0
            for j in range(8):                # LSB first
                v |= bits[i * 8 + j] << j
            out[i] = v
        data, fcs = bytes(out[:-2]), out[-2] | (out[-1] << 8)
        if crc16_x25(data) != fcs:
            return None
        return data


def hdlc_encode(payload: bytes, preamble_flags: int = 8, postamble_flags: int = 2,
                lead_bits: list[int] | None = None) -> list[int]:
    """Frame `payload` (FCS added) and return NRZI channel levels (for tests and the simulator)."""
    fcs = crc16_x25(payload)
    data = payload + bytes([fcs & 0xFF, fcs >> 8])
    bits = []
    ones = 0
    for byte in data:
        for j in range(8):
            b = (byte >> j) & 1
            bits.append(b)
            if b:
                ones += 1
                if ones == 5:
                    bits.append(0)
                    ones = 0
            else:
                ones = 0
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    raw = list(lead_bits or []) + flag * preamble_flags + bits + flag * postamble_flags
    levels = []
    lvl = 0
    for b in raw:
        if b == 0:
            lvl ^= 1
        levels.append(lvl)
    return levels


def fm_modulate(baseband: np.ndarray, fs: float, deviation: float, offset: float = 0.0,
                phase: float = 0.0) -> np.ndarray:
    """Frequency-modulate a real baseband (peak 1.0 -> `deviation` Hz)."""
    inst = offset + deviation * baseband
    ph = phase + 2 * math.pi * np.cumsum(inst) / fs
    return np.exp(1j * ph).astype(np.complex64)


class ChannelAfc:
    """Frequency correction shared by the channels of one channelizer.

    A HackRF's crystal is off by up to ~20 ppm (17 kHz at 850 MHz): more than a 12.5 kHz
    channel filter lets through, so a control channel can sit right at its filter edge.
    The error is the same (in ppm) for every channel of one tuning, so one correction is
    kept for all of them: every WINDOW_S of channel samples the mean frequency of the
    channels (phase of the lag-1 autocorrelation, i.e. power weighted) is measured, and
    when two windows in a row agree that it is more than thresh_hz off, the
    channelizer's shift moves (chz.set_shift).  The demodulators cope with a few kHz
    themselves and a step in mid-frame costs that frame, so thresh_hz is set just
    under what they tolerate: corrections are rare and only made when needed.  Channels that decoded something lately
    are measured alone, so an idle neighbour can't drag a locked channel away.  The
    shift is kept across gaps and retunes (it is the radio's error, not the signal's)."""

    WINDOW_S = 0.25
    GAIN = 0.8

    def __init__(self, chz, freqs=(), thresh_hz: float = 4000.0):
        self.chz = chz
        self.fs = float(chz.fs_out)
        f = max((abs(float(v)) for v in freqs), default=0.0)
        self.max_hz = 25e-6 * f if f > 1e6 else 20e3
        self.thresh = max(float(thresh_hz), 0.75 * chz.bin_hz)
        self._r = np.zeros(0, np.complex128)
        self._n = 0
        self._pending = 0.0
        self._good: dict[int, int] = {}      # row -> windows left in which it counts as locked

    @property
    def shift_hz(self) -> float:
        return self.chz.shift_hz

    def feed(self, y: np.ndarray, good_rows=()) -> None:
        """y: the channelizer's (C, n) output; good_rows: rows that decoded something in it."""
        if y.ndim != 2 or y.shape[1] < 2:
            return
        for r in good_rows:
            self._good[int(r)] = 2
        r1 = np.einsum("ij,ij->i", y[:, 1:], np.conj(y[:, :-1]), dtype=np.complex128)
        if self._r.size != r1.size:
            self._r = np.zeros(r1.size, np.complex128)
        self._r += r1
        self._n += y.shape[1]
        if self._n < self.WINDOW_S * self.fs:
            return
        rows = [r for r in self._good if r < self._r.size]
        tot = complex(self._r[rows].sum()) if rows else complex(self._r.sum())
        self._r[:] = 0
        self._n = 0
        self._good = {r: k - 1 for r, k in self._good.items() if k > 1}
        if not (abs(tot) > 0 and math.isfinite(tot.real) and math.isfinite(tot.imag)):
            return
        est = math.atan2(tot.imag, tot.real) * self.fs / (2 * math.pi)
        if abs(est) < self.thresh:
            self._pending = 0.0
            return
        if self._pending == 0.0 or (self._pending > 0) != (est > 0):
            self._pending = est
            return
        self._pending = 0.0
        new = min(max(self.chz.shift_hz + self.GAIN * est, -self.max_hz), self.max_hz)
        if abs(new - self.chz.shift_hz) >= 0.5 * self.chz.bin_hz:
            self.chz.set_shift(new)
