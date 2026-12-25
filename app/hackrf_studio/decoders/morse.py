"""Morse code (CW) decoder working on demodulated audio.

Finds the strongest tone between 300 and 1500 Hz by itself, so it also
reads keyed-tone Morse on AM or FM (beacon idents, code practice).
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .common import lowpass

STEP = 0.004                                    # seconds per level step
LOOKAHEAD = 125                                 # steps (0.5 s) each step is judged late

CODE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H", "..": "I",
    ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4", ".....": "5", "-....": "6",
    "--...": "7", "---..": "8", "----.": "9", ".-.-.-": ".", "--..--": ",", "..--..": "?", "-..-.": "/",
    "-...-": "=", ".-.-.": "+", "-....-": "-", ".--.-.": "@", "---...": ":", "-.--.": "(", "-.--.-": ")",
    ".----.": "'", ".-..-.": '"', "...-.-": "<SK>", "-.-.-": "<KA>", "........": "<ERR>",
}
ENCODE = {v: k for k, v in CODE.items() if len(v) == 1}


class MorseDecoder:
    name = "CW"

    def __init__(self, fs_audio: float = 48_000.0, emit=None, tone: float | None = None):
        """tone: the pitch to read (CW mode: 700 Hz), or None to find it automatically."""
        self.emit = emit or (lambda *a, **k: None)
        self.fixed_tone = tone
        self.decim = int(round(fs_audio / 8000.0))
        self.fs = fs_audio / self.decim
        self.lp = lowpass(fs_audio, 2_000.0, 63)
        self.phase = 0
        self.buf = np.zeros(0)
        self.hist = np.zeros(0)                     # ~2 s of audio for finding the tone
        self.tone = tone or 700.0
        self.avg_spec = None
        self.block = int(self.fs * STEP)            # 4 ms steps ...
        self.win = int(self.fs * 0.016)             # ... of a 16 ms analysis window
        self.basis = None
        self.basis_tone = 0.0
        self.since_tone = 0
        self.peak: float | None = None              # key-down level, dB
        self.floor = 0.0                            # key-up (noise) level, dB
        self.levels = collections.deque(maxlen=750 + LOOKAHEAD)
        self.nstep = 0
        self.key = False
        self.run = 0                                # steps in the current state
        self.events: list[list] = []                # [is_mark, steps] since the line began
        self.dot = 15.0                             # dot length in steps (20 WPM = 60 ms)

    @property
    def wpm(self) -> float:
        return 1.2 / (self.dot * STEP)

    def process(self, audio: np.ndarray, gain: float = 1.0) -> None:
        """audio: demodulated audio; gain: the AGC gain that was applied to it (undone here
        so that the noise does not rise between transmissions)."""
        y = self.lp.process(np.asarray(audio, np.float64) / max(gain, 1e-9))
        y = y[(self.decim - self.phase) % self.decim::self.decim]
        self.phase = (self.phase + audio.size) % self.decim
        self.hist = np.concatenate((self.hist, y))[-int(self.fs * 2):]
        self.since_tone += y.size
        if self.since_tone > self.fs / 4 and self.hist.size >= 4096:
            self.since_tone = 0
            self._find_tone()
        self.buf = np.concatenate((self.buf, y))
        n, w = self.block, self.win
        ahead = int(self.fs * 0.6)       # look at audio 0.6 s late, when its tone is already known
        while self.buf.size >= w + ahead:
            seg = self.buf[:w]
            self.buf = self.buf[n:]
            if self.basis is None or self.basis_tone != self.tone:
                self._make_basis()
            p = float(np.abs(self.basis @ seg) ** 2)
            self._step(10.0 * math.log10(p + 1e-30))

    def _make_basis(self):
        k = np.arange(self.win)
        h = np.hanning(self.win)
        self.basis = np.exp(-2j * math.pi * self.tone * k / self.fs) * h / h.sum()
        self.basis_tone = self.tone

    def _find_tone(self):
        if self.fixed_tone:
            return
        x = self.hist[-4096:]
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        self.avg_spec = spec if self.avg_spec is None else 0.7 * self.avg_spec + 0.3 * spec
        f = np.fft.rfftfreq(x.size, 1 / self.fs)
        band = (f > 300) & (f < 1500)
        sp = np.where(band, self.avg_spec, 0)
        i = int(np.argmax(sp))
        near = (np.abs(f - f[i]) > 60) & (np.abs(f - f[i]) < 160)
        # a keyed carrier is a narrow line; noise through a filter is a broad hump
        if sp[i] > 6 * np.mean(self.avg_spec[near]):
            self.tone = float(f[i])

    def _step(self, db: float):
        """One 4 ms step of the tone level (dB).

        Each step is judged half a second late, against the key-up and key-down
        levels of the 3.5 s around it, so the first letter of a transmission is
        read with the right threshold too.
        """
        self.levels.append(db)
        self.nstep += 1
        if len(self.levels) <= LOOKAHEAD:
            return
        if self.peak is None or self.nstep % 8 == 0:
            lv = np.asarray(self.levels)
            self.floor, self.peak = float(np.percentile(lv, 15)), float(np.percentile(lv, 92))
        span = self.peak - self.floor
        if span < 15.0:              # no clear keyed tone (plain noise spreads ~10 dB here)
            self._key_step(False)
            return
        # 6 dB under the key-down level is where a 16 ms window half covers the
        # tone, so marks and gaps come out at their true lengths
        thr = self.peak - min(6.0, 0.5 * span)
        db = self.levels[-1 - LOOKAHEAD]
        self._key_step(db > thr - 1.5 if self.key else db > thr + 1.5)

    def _key_step(self, key: bool):
        if key == self.key:
            self.run += 1
            if not key and self.run > min(25 * self.dot, 625):   # long silence ends the line
                if self.events:
                    self._end_line()
            return
        if self.run:
            self.events.append([self.key, self.run])
            if self.key and len(self.events) % 8 == 1:
                # follow the speed as it is sent, for the end-of-line timing
                marks = [n for m, n in self.events[-200:] if m and n >= 3]
                if len(marks) >= 6:
                    self.dot = fit_dot(marks, [], self.dot) or self.dot
        self.key = key
        self.run = 1
        if not key and len(self.events) > 500:
            self._end_line(keep_tail=True)

    # ----------------------------------------------------------------- decoding

    def _end_line(self, keep_tail: bool = False):
        ev = self.events
        if keep_tail:
            # cut at the last word space so that a word is not split
            cut = max((i for i, (m, n) in enumerate(ev) if not m and n > 5 * self.dot), default=0)
            if cut == 0:
                return
            ev, self.events = ev[:cut], ev[cut:]
        else:
            self.events = []
        if sum(1 for m, n in ev if m) < 2:
            return
        text, dot = decode_events(ev, self.dot)
        letters = text.replace(" ", "")
        if dot <= 5.2 or (len(letters) >= 4 and sum(c in "ETI" for c in letters) > 0.6 * len(letters)):
            return                     # clicks or noise, not Morse
        if text:
            self.dot = dot
            self.emit("CW", f"Morse ({self.wpm:.0f} WPM, {self.tone:.0f} Hz): {text}", decoded=text, wpm=self.wpm)


def _clean(ev: list, min_len: float) -> list:
    """Merge marks and gaps shorter than min_len into their neighbours."""
    out: list[list] = []
    for m, n in ev:
        if out and (n < min_len or out[-1][0] == m):
            out[-1][1] += n          # a click or a drop-out: absorb it
        else:
            out.append([m, n])
    while out and not out[0][0]:     # start at the first mark
        out.pop(0)
    return out


def fit_dot(marks, gaps, prior: float = 15.0) -> float | None:
    """Dot length (in steps) that best explains the mark and gap lengths.

    Marks are 1 or 3 dots; gaps are 1 (inside a letter), 3 (between letters)
    or 7+ dots (between words).
    """
    marks = np.asarray(marks, float)
    if marks.size < 2:
        return None
    d = np.geomspace(5.0, 62.5, 120)                     # 60 to 5 WPM
    lm = np.log(marks)[:, None] - np.log(d)[None, :]
    cost = np.minimum(np.abs(lm), np.abs(lm - math.log(3))).clip(max=0.7).sum(0)
    gaps = np.asarray(gaps, float)
    if gaps.size:
        lg = np.log(gaps)[:, None] - np.log(d)[None, :]
        cg = np.minimum(np.minimum(np.abs(lg), np.abs(lg - math.log(3))),
                        np.maximum(math.log(6) - lg, 0)).clip(max=0.7)
        cost = cost + 0.5 * cg.sum(0)
    cost = cost + 0.05 * np.abs(np.log(d / prior))
    return float(d[int(np.argmin(cost))])


def decode_events(ev: list, dot: float = 15.0) -> tuple[str, float]:
    """Text of a list of [is_mark, steps], and the dot length used."""
    ev = _clean(ev, 3)
    for _ in range(2):
        marks = [n for m, n in ev if m]
        gaps = [n for m, n in ev[:-1] if not m]
        dot = fit_dot(marks, gaps, dot) or dot
        ev = _clean(ev, max(3.0, 0.3 * dot))
    text, sym = "", ""
    for m, n in ev:
        if m:
            sym += "." if n < 2 * dot else "-"
            continue
        if n >= 2 * dot and sym:
            text += CODE.get(sym, "?" if len(sym) < 9 else "")
            sym = ""
        if n >= 5 * dot and text and not text.endswith(" "):
            text += " "
    if sym:
        text += CODE.get(sym, "?" if len(sym) < 9 else "")
    return text.strip(), dot
