"""Radioteletype (RTTY): text sent by switching between two tones, five bits a letter."""
from __future__ import annotations

import math

import numpy as np

from .common import lowpass

LETTERS = "\0E\nA SIU\rDRJNFCKTZLWHYPQOBG\x0eMXV\x0f"
FIGURES = "\x003\n- '87\r$4\a,!:(5\")2#6019?&\x0e./;\x0f"
TO_FIGURES, TO_LETTERS = 0x1B, 0x1F
BAUDS = (45.45, 50.0, 75.0)
SHIFTS = (170.0, 450.0, 850.0)


class Baudot:
    """Bits of one receive clock to letters: start bit, five data bits, stop bit."""

    def __init__(self, fs: float, baud: float, sign: int):
        self.spb = fs / baud
        self.baud, self.sign = baud, sign
        self.buf = np.zeros(0)
        self.figures = False
        self.quality = 0.0                       # how often letters are framed right, 0 to 1
        self.text: list[str] = []

    def process(self, soft: np.ndarray) -> None:
        """soft: above 0 for mark, below for space."""
        x = self.buf = np.concatenate((self.buf, soft * self.sign))
        spb = self.spb
        i, end = 1, x.size - int(7.6 * spb) - 1
        while i < end:
            down = np.nonzero((x[i:end] < 0) & (x[i - 1:end - 1] >= 0))[0]
            if not down.size:
                i = end
                break
            i += int(down[0])
            at = (i + (np.arange(7) + 0.5) * spb).astype(int)
            v = x[at]
            if v[0] >= 0:                         # a click, not a start bit
                i += 1
                continue
            good = v[6] > 0 and x[int(i + 6.9 * spb)] > 0
            self.quality += 0.08 * (float(good) - self.quality)
            if good:
                self._letter(sum(1 << k for k in range(5) if v[k + 1] > 0))
                i = int(i + 6.6 * spb)
            else:
                i = int(i + spb)
        self.buf = x[max(i - 1, 0):]

    def _letter(self, code: int) -> None:
        if code == TO_FIGURES:
            self.figures = True
        elif code == TO_LETTERS:
            self.figures = False
        else:
            c = (FIGURES if self.figures else LETTERS)[code]
            if c == " ":
                self.figures = False              # most stations expect letters after a space
            if c >= " " or c == "\n":
                self.text.append(c)
                del self.text[:-400]


class RttyDecoder:
    name = "RTTY"
    RATE = 6000.0
    MIN_QUALITY = 0.85

    def __init__(self, fs_audio: float = 48_000.0, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.decim = int(round(fs_audio / self.RATE))
        self.fs = fs_audio / self.decim
        self.lp = lowpass(fs_audio, 2700.0, 95)
        self.phase = 0
        self.hist = np.zeros(0)
        self.since = 0
        self.tones: tuple[float, float] | None = None
        self.readers: list[Baudot] = []
        self.best: Baudot | None = None
        self.line = ""
        self.misses = 0

    def process(self, audio: np.ndarray) -> None:
        y = self.lp.process(audio)
        first = (-self.phase) % self.decim
        self.phase = (self.phase + y.size) % self.decim
        y = y[first::self.decim]
        self.hist = np.concatenate((self.hist, y))[-int(4 * self.fs):]
        self.since += y.size
        if self.since >= self.fs:
            self.since = 0
            self._find_tones()
        if self.tones and y.size:
            soft = self._soft(y)
            for r in self.readers:
                r.process(soft)
            self._read()

    # ---- the two tones -----------------------------------------------------------
    def _find_tones(self) -> None:
        n = 1024
        if self.hist.size < 2 * n:
            return
        frames = np.lib.stride_tricks.sliding_window_view(self.hist, n)[::n // 2] * np.hanning(n)
        p = np.mean(np.abs(np.fft.rfft(frames)) ** 2, axis=0) + 1e-20
        hz = np.arange(p.size) * self.fs / n
        band = (hz > 300) & (hz < 2700)
        floor = np.median(p[band])
        best = None
        for shift in SHIFTS:
            f = np.arange(400.0, 2600.0 - shift, 5.0)
            a, b = np.interp(f, hz, p), np.interp(f + shift, hz, p)
            mid = np.interp(f + shift / 2, hz, p)
            score = np.minimum(a, b) / np.maximum(floor, 0.5 * mid)
            i = int(np.argmax(score))
            if score[i] > 6 and min(a[i], b[i]) > 0.02 * max(a[i], b[i]) and (best is None or score[i] > best[0]):
                best = float(score[i]), float(f[i]), float(f[i] + shift)
        if best is None:
            self.misses += 1
            if self.misses >= 4 and self.tones:
                self._flush()
                self.tones, self.best = None, None
            return
        self.misses = 0
        lo, hi = best[1:]
        if self.tones is None or abs(lo - self.tones[0]) > 40 or abs(hi - self.tones[1]) > 40:
            if self.best is not None and self.best.quality > self.MIN_QUALITY:
                return                            # reading fine: don't jump to another signal
            self._start(lo, hi)

    def _start(self, lo: float, hi: float) -> None:
        self._flush()
        self.tones, self.best = (lo, hi), None
        self.readers = [Baudot(self.fs, b, s) for b in BAUDS for s in (1, -1)]
        self.win = int(self.fs / 60.0)
        self.carry = np.zeros(self.win - 1)
        self.count = 0
        self.level = [1e-9, 1e-9]
        self.smooth = lowpass(self.fs, 60.0, 31)

    def _soft(self, y: np.ndarray) -> np.ndarray:
        x = np.concatenate((self.carry, y))
        t = self.count + np.arange(x.size)
        self.count += y.size
        self.carry = x[-(self.win - 1):]
        out = []
        for k, hz in enumerate(self.tones):
            s = np.concatenate(([0], np.cumsum(x * np.exp(-2j * math.pi * hz * t / self.fs))))
            m = np.abs(s[self.win:] - s[:-self.win])
            top = float(np.percentile(m, 90))     # fading often hits one tone more than the other
            self.level[k] += 0.1 * (top - self.level[k]) if self.level[k] > 1e-8 else top
            out.append(m / max(self.level[k], 1e-9))
        return out[1] - out[0]                    # the high tone counts as mark; readers try both ways

    # ---- text ---------------------------------------------------------------------
    def _read(self) -> None:
        r = max(self.readers, key=lambda r: r.quality)
        if self.best is None or self.best.quality < self.MIN_QUALITY - 0.1:
            if r.quality < self.MIN_QUALITY:
                return
            self.best = r
            lo, hi = self.tones
            self.emit("RTTY", f"[{r.baud:g} baud, {hi - lo:.0f} Hz shift]")
        text, self.best.text = self.best.text, []
        for r in self.readers:
            if r is not self.best:
                del r.text[:-40]
        for c in text:
            if c == "\n":
                self._flush()
            else:
                self.line += c
                if len(self.line) >= 72 and c == " " or len(self.line) > 100:
                    self._flush()

    def _flush(self) -> None:
        line, self.line = self.line.strip(), ""
        if line:
            self.emit("RTTY", line)

    def finish(self) -> None:
        self._flush()


def rtty_encode(text: str, fs: float = 48_000.0, baud: float = 45.45, shift: float = 170.0,
                mark: float = 2125.0) -> np.ndarray:
    """Audio for a line of text, for a transmitter in LSB: the space tone is `shift` above mark."""
    codes, figures = [TO_LETTERS, TO_LETTERS], False
    for c in text.upper().replace("\n", "\r\n"):
        table = FIGURES if figures else LETTERS
        if c not in table:
            other = LETTERS if figures else FIGURES
            if c not in other:
                continue
            figures = not figures
            codes.append(TO_FIGURES if figures else TO_LETTERS)
            table = other
        codes.append(table.index(c))
        if c == " ":
            figures = False
    from .audiofm import tones
    freqs, secs = [mark], [0.5]
    for code in codes:
        bits = [0, *((code >> k) & 1 for k in range(5)), 1]
        freqs += [mark if b else mark + shift for b in bits]
        secs += [1 / baud] * 6 + [1.5 / baud]
    return tones([*freqs, mark], [*secs, 0.3], fs)
