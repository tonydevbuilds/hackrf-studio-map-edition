"""Sub-audible tone codes on narrowband FM: CTCSS tones, DCS codes, and DTMF keypad tones."""
from __future__ import annotations

import math
import time

import numpy as np

from ..dsp import Resampler
from .common import ClockRecovery, RealDecimator, lowpass

CTCSS = [67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2, 110.9,
         114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 150.0, 151.4, 156.7, 159.8, 162.2, 165.5,
         167.9, 171.3, 173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5, 206.5, 210.7,
         218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1]
# FRS/GMRS radios number the first 38 of these "privacy codes" 1-38
FRS_CODES = [67.0, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2, 110.9,
             114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 151.4, 156.7, 162.2, 167.9, 173.8, 179.9,
             186.2, 192.8, 203.5, 210.7, 218.1, 225.7, 233.6, 241.8, 250.3]

DCS_CODES = [int(c, 8) for c in (
    "023 025 026 031 032 036 043 047 051 053 054 065 071 072 073 074 114 115 116 122 125 131 132 134 143 145 "
    "152 155 156 162 165 172 174 205 212 223 225 226 243 244 245 246 251 252 255 261 263 265 266 271 274 306 "
    "311 315 325 331 332 343 346 351 356 364 365 371 411 412 413 423 431 432 445 446 452 454 455 462 464 465 "
    "466 503 506 516 523 526 532 546 565 606 612 624 627 631 632 654 662 664 703 712 723 731 732 734 743 754"
).split()]
DCS_RATE = 134.4


def golay23(data12: int) -> int:
    """Systematic Golay(23,12) codeword: 11 check bits above the 12 data bits (poly 0xC75)."""
    cw = data12
    for _ in range(12):
        if cw & 1:
            cw ^= 0xC75
        cw >>= 1
    return (cw << 12) | data12


def dcs_word(code: int) -> int:
    return golay23(0x800 | code)


_DCS_BY_WORD = {}
for _c in DCS_CODES:
    _DCS_BY_WORD[dcs_word(_c)] = _c


def _dcs_aliases() -> dict[tuple[int, bool], tuple[int, bool]]:
    """Each code read with the other polarity, a few bits later, looks like another code."""
    m = 0x7FFFFF
    out = {}
    for c in DCS_CODES:
        w = dcs_word(c)
        for r in range(1, 23):
            rw = ((w >> r) | (w << (23 - r))) & m
            other = _DCS_BY_WORD.get(rw ^ m)
            if other is not None:
                out[(c, False)] = (other, True)
                out[(other, True)] = (c, False)
    return out


DCS_ALIAS = _dcs_aliases()


def dcs_label(code: int, inverted: bool) -> str:
    s = f"DCS {code:03o}{'I' if inverted else 'N'}"
    a = DCS_ALIAS.get((code, inverted))
    if a:
        s += f" (same signal as {a[0]:03o}{'I' if a[1] else 'N'})"
    return s


def ctcss_label(f: float) -> str:
    s = f"CTCSS {f:.1f} Hz"
    if f in FRS_CODES:
        s += f" (FRS/GMRS privacy code {FRS_CODES.index(f) + 1})"
    return s


class ToneDecoder:
    """CTCSS and DCS from the FM discriminator output."""
    name = "TONES"
    FS = DCS_RATE * 8          # 1075.2 Hz

    def __init__(self, fs_in: float, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.dec = RealDecimator(fs_in, 2_000.0, 300.0)
        self.res = Resampler(self.dec.out_rate, self.FS)
        self.buf = np.zeros(0)
        self.since = 0
        n = int(self.FS)
        self.win = np.hanning(n)
        k = np.arange(n)
        self.basis = np.exp(-2j * math.pi * np.outer(CTCSS, k) / self.FS) * self.win
        self.clock = ClockRecovery(8.0, gain=0.2)
        self.bits = 0
        self.nbits = 0
        self.dcs_hits: dict[tuple[int, bool], list[int]] = {}
        self.ctcss_count: dict[float, int] = {}
        self.current: str = ""
        self.last_seen = 0.0

    def process(self, discr: np.ndarray) -> None:
        y = self.res.process(self.dec.process(discr))
        if y.size == 0:
            return
        self.buf = np.concatenate((self.buf, y))[-int(self.FS * 2):]
        self.since += y.size
        # DCS: slice around the recent mean and look for valid 23-bit words
        mean = float(np.mean(self.buf[-int(self.FS):]))
        for b in self.clock.process(y - mean):
            self._dcs_bit(b)
        if self.since >= self.FS / 4 and self.buf.size >= self.basis.shape[1]:
            self.since = 0
            self._ctcss(self.buf[-self.basis.shape[1]:])
        if self.current and time.monotonic() - self.last_seen > 2.0:
            self.current = ""

    def _ctcss(self, x: np.ndarray):
        x = x - np.mean(x)
        p = np.abs(self.basis @ x) ** 2
        spec = np.abs(np.fft.rfft(x * self.win)) ** 2
        f = np.fft.rfftfreq(x.size, 1 / self.FS)
        band = float(np.sum(spec[(f > 60) & (f < 260)])) + 1e-20
        i = int(np.argmax(p))
        # a pure in-band tone puts nearly all the band energy into its own bin
        ratio = p[i] / band        # about 0.67 for a clean tone (Hann window spreads it over 3 bins)
        if ratio > 0.35:
            tone = CTCSS[i]
            c = self.ctcss_count.get(tone, 0) + 1
            self.ctcss_count = {tone: c}
            if c >= 2:
                self._report(ctcss_label(tone), tone=tone)
        else:
            self.ctcss_count = {}

    def _dcs_bit(self, b: int):
        self.bits = ((self.bits << 1) | b) & 0x7FFFFF      # newest bit at bit 0
        self.nbits += 1
        if self.nbits < 23:
            return
        w = self.bits
        # transmitted LSB of the codeword first, so the oldest bit here is bit 0 of the word
        rev = int(f"{w:023b}"[::-1], 2)
        found = None
        for word, inv in ((rev, False), (rev ^ 0x7FFFFF, True), (w, False), (w ^ 0x7FFFFF, True)):
            code = _DCS_BY_WORD.get(word)
            if code is not None:
                found = (code, inv)
                break
        if found is None:
            return
        n = self.nbits
        self.dcs_hits = {k: v for k, v in self.dcs_hits.items() if n - v[-1] < 60}
        hits = self.dcs_hits.setdefault(found, [])
        hits.append(n)
        del hits[:-3]
        # every DCS code also reads as another code with the opposite polarity
        # (023N = 047I), so report the normal-polarity one when both are present
        good = [k for k, v in self.dcs_hits.items() if len(v) >= 2 and n - v[-2] < 60]
        if good:
            code, inv = sorted(good, key=lambda k: k[1])[0]
            self._report(dcs_label(code, inv), dcs=code, inverted=inv)

    def _report(self, text: str, **kw):
        self.last_seen = time.monotonic()
        if text != self.current:
            self.current = text
            self.emit("Tones", text, **kw)


# --------------------------------------------------------------------------
# DTMF
# --------------------------------------------------------------------------
ROWS = [697.0, 770.0, 852.0, 941.0]
COLS = [1209.0, 1336.0, 1477.0, 1633.0]
KEYS = ["123A", "456B", "789C", "*0#D"]


class DtmfDecoder:
    """Keypad tones from 48 kHz audio."""
    name = "DTMF"

    def __init__(self, fs_audio: float = 48_000.0, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.decim = int(round(fs_audio / 8000.0))
        self.fs = fs_audio / self.decim
        self.lp = lowpass(fs_audio, 3_400.0, 63)
        self.phase = 0
        self.n = int(self.fs * 0.0256)          # 25.6 ms analysis window ...
        self.hop = self.n // 2                  # ... every 12.8 ms
        self.buf = np.zeros(0)
        k = np.arange(self.n)
        freqs = ROWS + COLS
        self.basis = np.exp(-2j * math.pi * np.outer(freqs, k) / self.fs)
        self.last = None
        self.count = 0
        self.held = None
        self.gap = 0
        self.digits = ""
        self.quiet_blocks = 0

    def process(self, audio: np.ndarray) -> None:
        y = self.lp.process(audio)
        y = y[(self.decim - self.phase) % self.decim::self.decim]
        self.phase = (self.phase + audio.size) % self.decim
        self.buf = np.concatenate((self.buf, y))
        while self.buf.size >= self.n:
            self._block(self.buf[:self.n])
            self.buf = self.buf[self.hop:]

    def _block(self, x: np.ndarray):
        e = float(np.sum(x * x)) * self.n / 2 + 1e-20
        p = np.abs(self.basis @ x) ** 2
        r, c = int(np.argmax(p[:4])), int(np.argmax(p[4:]))
        pr, pc = p[r], p[4 + c]
        key = None
        if (pr + pc) / e > 0.6 and 0.16 < pr / (pc + 1e-20) < 6.3:
            others = np.delete(p[:4], r).max(), np.delete(p[4:], c).max()
            if others[0] < pr / 8 and others[1] < pc / 8:
                key = KEYS[r][c]
        if key is not None and key == self.last:
            self.count += 1
        else:
            self.count = 1 if key else 0
        self.last = key
        if key and self.count == 2 and key != self.held:   # ~40 ms of the same key
            self.held = key
            self.digits += key
            self.gap = 0
        if key is None:
            self.gap += 1
            if self.gap >= 4:
                self.held = None
            if self.digits and self.gap >= 80:          # ~1 s of no tones ends the sequence
                self.emit("DTMF", f"DTMF digits: {self.digits}", digits=self.digits)
                self.digits = ""


def dtmf_tones(keys: str, fs: float, on: float = 0.08, off: float = 0.08) -> np.ndarray:
    out = []
    for ch in keys:
        for r, row in enumerate(KEYS):
            if ch in row:
                c = row.index(ch)
                t = np.arange(int(fs * on)) / fs
                out.append(0.5 * np.sin(2 * math.pi * ROWS[r] * t) + 0.5 * np.sin(2 * math.pi * COLS[c] * t))
                out.append(np.zeros(int(fs * off)))
    return np.concatenate(out) if out else np.zeros(0)


def dcs_levels(code: int, n_words: int, inverted: bool = False) -> list[int]:
    w = dcs_word(code)
    bits = [(w >> i) & 1 for i in range(23)] * n_words
    return [1 - b for b in bits] if inverted else bits
