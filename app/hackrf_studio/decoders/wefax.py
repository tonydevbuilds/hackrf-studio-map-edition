"""Weather fax: charts the Coast Guard and weather services send to ships on shortwave.

Black is 1500 Hz and white 2300 Hz, at 120 lines a minute.  A chart starts with 5 s of 300 Hz
flicker and 30 s of lines that show where the left edge is, and ends with 450 Hz flicker.
Tune 1.9 kHz below the published frequency, in USB.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .audiofm import ToneFrequency, Track, tones

BLACK, WHITE = 1500.0, 2300.0
WIDTH = 1810                        # dots in a line (index of cooperation 576)
LINE_S = 0.5
START_HZ, STOP_HZ = 300.0, 450.0
MAX_LINES = 2600                    # about 22 minutes


class WefaxDecoder:
    """Give it audio.  Emits ("FAX", text, picture=grey array, done=bool) as the chart builds up."""

    name = "FAX"
    STEP_S, UPDATE_S = 0.5, 5.0

    def __init__(self, fs_audio: float = 48_000.0, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.tone = ToneFrequency(fs_audio)
        self.fs = self.tone.fs
        self.track = Track(self.fs)
        self.pending = np.zeros(0)
        self.state = "wait"             # wait, phase, lines
        self.hits = 0
        self.t0 = 0.0                   # left edge of the first line, s
        self.phase_from = 0.0
        self.rows: list[np.ndarray] = []
        self.shown = 0
        self.start_now = False          # set by the "Start now" button

    def process(self, audio: np.ndarray) -> None:
        f = self.tone.process(audio)
        self.track.add(f)
        self.pending = np.concatenate((self.pending, f))
        n = int(self.STEP_S * self.fs)
        while self.pending.size >= n:
            block, self.pending = self.pending[:n], self.pending[n:]
            self._step(self._flicker(block), (self.track.end - self.pending.size) / self.fs)

    def _flicker(self, f: np.ndarray) -> str:
        """"start", "stop" or "": black/white flicker at 300 or 450 Hz."""
        x = np.clip(f, BLACK - 100, WHITE + 100)
        x = x - x.mean()
        total = float(np.mean(x * x))
        if total < 150.0 ** 2:
            return ""
        t = np.arange(x.size) / self.fs
        for name, hz in (("start", START_HZ), ("stop", STOP_HZ)):
            # a little tolerance around the exact rate
            power = max(2 * abs(np.mean(x * np.exp(-2j * math.pi * h * t))) ** 2 for h in (hz - 1, hz, hz + 1))
            if power > 0.5 * total:
                return name
        return ""

    def _step(self, flicker: str, now: float) -> None:
        if self.start_now:
            self.start_now = False
            if self.state != "lines":
                self._begin(now, "Weather fax picture started by hand")
        if flicker == "start":
            self.hits += 1
            if self.hits == 3 and self.state != "phase":
                if self.rows:
                    self._finish()
                self.state, self.phase_from = "phase", now
                self.emit("FAX", "Weather fax start signal heard")
            elif self.state == "phase":
                self.phase_from = now
            return
        self.hits = self.hits - 1 if self.hits and flicker != "start" else 0
        if self.state == "phase":
            if now - self.phase_from >= 12.0:
                self._begin(self._left_edge(self.phase_from + 1.0, 20), "Weather fax picture started")
        elif self.state == "lines":
            self._lines(now)
            if flicker == "stop":
                self.stops += 1
                if self.stops >= 3:
                    del self.rows[-5:]             # the flicker itself
                    self._finish()
            else:
                self.stops = 0
                if len(self.rows) >= MAX_LINES:
                    self._finish()
        else:
            self.track.drop_before(self.track.end - int(2 * self.fs))

    def _begin(self, t0: float, text: str) -> None:
        self.state, self.t0, self.rows, self.shown, self.stops = "lines", t0, [], 0, 0
        self.emit("FAX", text)

    def _left_edge(self, t: float, lines: int) -> float:
        """The phasing lines are one shade with a short bar of the other: the bar's middle is the edge."""
        n = 500
        edges = (t + np.arange(lines * n + 1) * LINE_S / n) * self.fs
        px = self.track.mean(edges[:-1], edges[1:]).reshape(lines, n)
        row = np.median(px, axis=0) - np.median(px)
        bar = np.abs(np.where(np.abs(row) > 200, row, 0))
        if not bar.any():
            return t + lines * LINE_S
        at = np.angle(np.sum(bar * np.exp(2j * math.pi * np.arange(n) / n))) / (2 * math.pi) % 1.0
        return t + (lines + at) * LINE_S

    def _lines(self, now: float) -> None:
        while self.t0 + (len(self.rows) + 1) * LINE_S < now and len(self.rows) < MAX_LINES:
            a = self.t0 + len(self.rows) * LINE_S
            edges = (a + LINE_S * np.arange(WIDTH + 1) / WIDTH) * self.fs
            v = (self.track.mean(edges[:-1], edges[1:]) - BLACK) * 255 / (WHITE - BLACK)
            self.rows.append(np.clip(v, 0, 255).astype(np.uint8))
        self.track.drop_before(int((self.t0 + len(self.rows) * LINE_S - 1.0) * self.fs))
        if len(self.rows) - self.shown >= self.UPDATE_S / LINE_S:
            self.shown = len(self.rows)
            self.emit("FAX", "", picture=np.array(self.rows), name="Weather fax", done=False)

    def _finish(self) -> None:
        rows, self.rows, self.state = self.rows, [], "wait"
        if len(rows) >= 20:
            self.emit("FAX", f"Weather fax finished ({len(rows)} lines)", picture=np.array(rows),
                      name="Weather fax", done=True)

    def finish(self) -> None:
        """Keep what has arrived so far (the radio is being stopped or retuned)."""
        if self.state == "lines":
            self._finish()


def wefax_encode(picture: np.ndarray, fs: float = 48_000.0, phasing_s: float = 30.0) -> np.ndarray:
    """Audio of a whole transmission for a grey picture (rows x 1810)."""
    px = np.asarray(picture, float)
    if px.ndim != 2 or px.shape[1] != WIDTH:
        raise ValueError(f"weather fax lines have {WIDTH} dots")

    def flicker(hz, seconds):
        n = int(seconds * hz)
        return np.tile([WHITE, BLACK], n), np.full(2 * n, 0.5 / hz)
    n = int(phasing_s / LINE_S)
    parts = [flicker(START_HZ, 5.0),
             (np.tile([WHITE, BLACK, WHITE], n), np.tile([0.025 * LINE_S, 0.95 * LINE_S, 0.025 * LINE_S], n)),
             (BLACK + px.ravel() * (WHITE - BLACK) / 255, np.full(px.size, LINE_S / WIDTH)),
             flicker(STOP_HZ, 5.0), (np.array([BLACK]), np.array([10.0]))]
    return tones(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), fs)


def file_name(when: float | None = None) -> str:
    return time.strftime("wefax_%Y%m%d_%H%M%S.png", time.localtime(when))
