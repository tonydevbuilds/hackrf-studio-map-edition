"""Slow-scan TV: still pictures that hams (and at times the space station) send as audio tones.

1500 Hz is black, 2300 Hz is white and 1200 Hz marks each line.  A digital header names the
picture format.  `SstvDecoder` finds the header by itself; `sstv_encode` makes the same audio.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .audiofm import ToneFrequency, Track, tones

BLACK, WHITE, SYNC = 1500.0, 2300.0, 1200.0


@dataclass(frozen=True)
class Mode:
    name: str
    vis: int
    width: int
    height: int
    parts: tuple            # (what, milliseconds) for one group of lines
    lines: int = 1          # picture lines in a group
    lead: float = 0.0       # an extra sync before the first line, ms

    @property
    def period(self) -> float:
        return sum(ms for _, ms in self.parts) / 1000.0

    @property
    def groups(self) -> int:
        return self.height // self.lines

    def spans(self) -> list[tuple[str, float, float]]:
        out, t = [], 0.0
        for what, ms in self.parts:
            out.append((what, t / 1000.0, ms / 1000.0))
            t += ms
        return out


def _martin(name, vis, scan):
    gap = ("black", 0.572)
    return Mode(name, vis, 320, 256, (("sync", 4.862), gap, ("G", scan), gap, ("B", scan), gap, ("R", scan), gap))


def _scottie(name, vis, scan):
    gap = ("black", 1.5)
    return Mode(name, vis, 320, 256, (gap, ("G", scan), gap, ("B", scan), ("sync", 9.0), gap, ("R", scan)), lead=9.0)


def _pd(name, vis, w, h, scan):
    return Mode(name, vis, w, h, (("sync", 20.0), ("black", 2.08), ("Y0", scan), ("Cr", scan), ("Cb", scan),
                                  ("Y1", scan)), lines=2)


_HEAD = (("sync", 9.0), ("black", 3.0))
MODES = [
    _martin("Martin M1", 44, 146.432), _martin("Martin M2", 40, 73.216),
    _scottie("Scottie S1", 60, 138.240), _scottie("Scottie S2", 56, 88.064), _scottie("Scottie DX", 76, 345.6),
    Mode("Robot 36", 8, 320, 240, (*_HEAD, ("Y0", 88.0), ("black", 4.5), ("grey", 1.5), ("Cr", 44.0),
                                   *_HEAD, ("Y1", 88.0), ("white", 4.5), ("grey", 1.5), ("Cb", 44.0)), lines=2),
    Mode("Robot 72", 12, 320, 240, (*_HEAD, ("Y0", 138.0), ("black", 4.5), ("grey", 1.5), ("Cr", 69.0),
                                    ("white", 4.5), ("grey", 1.5), ("Cb", 69.0))),
    _pd("PD50", 93, 320, 256, 91.520), _pd("PD90", 99, 320, 256, 170.240), _pd("PD120", 95, 640, 496, 121.600),
    _pd("PD160", 98, 512, 400, 195.584), _pd("PD180", 96, 640, 496, 183.040), _pd("PD240", 97, 640, 496, 244.480),
    _pd("PD290", 94, 800, 616, 228.800),
]
BY_VIS = {m.vis: m for m in MODES}
BY_NAME = {m.name: m for m in MODES}

LEADER_S, BREAK_S, BIT_S = 0.300, 0.010, 0.030
HEADER_S = 2 * LEADER_S + BREAK_S + 10 * BIT_S
FIXED = {"sync": SYNC, "black": BLACK, "white": WHITE, "grey": 1900.0}


def _rgb(y, cr, cb):
    r = y + 1.402 * (cr - 128)
    g = y - 0.714136 * (cr - 128) - 0.344136 * (cb - 128)
    b = y + 1.772 * (cb - 128)
    return np.stack((r, g, b), -1)


def _ycc(rgb):
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 128 + (r - y) / 1.402, 128 + (b - y) / 1.772


def render(mode: Mode, track: Track, t0: float, period: float, groups: int) -> np.ndarray:
    """Picture (height x width x 3) from the first `groups` groups of lines."""
    fs, w = track.fs, mode.width
    out = np.zeros((mode.height, w, 3), np.uint8)
    if groups <= 0:
        return out
    start = t0 + np.arange(groups)[:, None] * period
    stretch = period / mode.period
    planes = {}
    for what, at, length in mode.spans():
        if what in FIXED:
            continue
        edges = (start + (at + length * np.arange(w + 1) / w) * stretch) * fs
        planes[what] = np.clip((track.mean(edges[:, :-1], edges[:, 1:]) - BLACK) * 255 / (WHITE - BLACK), 0, 255)
    n = groups * mode.lines
    if "G" in planes:
        px = np.stack([planes[c] for c in "RGB"], -1)
    else:
        px = np.zeros((n, w, 3))
        for k in range(mode.lines):
            px[k::mode.lines] = _rgb(planes[f"Y{k}"], planes["Cr"], planes["Cb"])
    out[:n] = np.clip(px + 0.5, 0, 255)
    return out


class SstvDecoder:
    """Give it audio.  `emit("SSTV", text, picture=array, name=..., done=bool)` as a picture builds up."""

    name = "SSTV"
    UPDATE_S = 2.0

    def __init__(self, fs_audio: float = 48_000.0, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.tone = ToneFrequency(fs_audio)
        self.track = Track(self.tone.fs)
        self.seek = 0                    # next sample to look for a header at
        self.mode: Mode | None = None
        self.t0 = 0.0                    # when the first group of lines began, s
        self.shown = 0.0

    def process(self, audio: np.ndarray) -> None:
        self.track.add(self.tone.process(audio))
        if self.mode is None:
            self._find_header()
        if self.mode is not None:
            self._draw()

    # ---- header ----------------------------------------------------------------
    def _find_header(self) -> None:
        fs, tr = self.track.fs, self.track
        step = int(0.002 * fs)
        a = np.arange(max(self.seek, tr.start), tr.end - int((HEADER_S + 0.01) * fs), step)
        if not a.size:
            return
        self.seek = int(a[-1]) + step

        def mean(t, length):                      # the middle of a tone, away from its edges
            return tr.mean(a + (t + 0.15 * length) * fs, a + (t + 0.85 * length) * fs)
        first, second = mean(0, LEADER_S), mean(LEADER_S + BREAK_S, LEADER_S)
        bits = 2 * LEADER_S + BREAK_S
        marks = mean(bits, BIT_S), mean(bits + 9 * BIT_S, BIT_S)
        shift = (first + second) / 2 - 1900.0     # a mistuned radio moves every tone
        ok = (np.abs(shift) < 120) & (np.abs(first - second) < 30)
        for m in marks:
            ok &= np.abs(m - shift - SYNC) < 40
        for i in np.nonzero(ok)[0]:
            f = np.array([mean(bits + (k + 1) * BIT_S, BIT_S)[i] for k in range(8)]) - shift[i]
            if np.any(np.minimum(np.abs(f - 1100), np.abs(f - 1300)) > 60):
                continue
            b = f < 1200
            vis = sum(1 << k for k in range(7) if b[k])
            if int(b.sum()) % 2 or vis not in BY_VIS:
                continue
            self.mode = BY_VIS[vis]
            # the start bit's edge gives the exact time
            edge = self._edge(a[i] + bits * fs)
            self.t0 = edge / fs + 10 * BIT_S + self.mode.lead / 1000.0
            self.shown = 0.0
            self.emit("SSTV", f"{self.mode.name} picture started ({self.mode.groups * self.mode.period:.0f} s)")
            return
        tr.drop_before(self.seek - int(0.1 * fs))

    def _edge(self, near: float) -> float:
        """Where the tone drops from 1900 to 1200 Hz, to a fraction of a sample."""
        fs = self.track.fs
        n = int(0.012 * fs)
        x = near + np.arange(-n, n)
        w = 0.008 * fs
        k = int(np.argmax(self.track.mean(x - w, x) - self.track.mean(x, x + w)))
        return float(x[k])

    # ---- picture ---------------------------------------------------------------
    def _timing(self, groups: int) -> tuple[float, float]:
        """Start and length of the line groups, from the sync pulses (sender's clock may differ)."""
        m, fs = self.mode, self.track.fs
        at, length = next((t, d) for what, t, d in m.spans() if what == "sync")
        if groups < 16:
            return self.t0, m.period
        k = np.arange(groups)
        expect = self.t0 + k * m.period + at
        reach = min(0.012, 0.4 * m.period)
        off = np.arange(-reach, reach, 1 / fs)
        a = (expect[:, None] + off) * fs
        f = self.track.mean(a, a + length * fs)
        best = np.argmin(f, axis=1)
        good = f[k, best] < 1350.0
        if good.sum() < max(8, groups // 4):
            return self.t0, m.period
        x, y = k[good], off[best][good]
        for _ in range(4):                        # line fit that ignores the odd bad pulse
            slope, icpt = np.polyfit(x, y, 1)
            err = np.abs(y - slope * x - icpt)
            keep = err <= max(2.5 * np.median(err), 1.5 / fs)
            if keep.all() or keep.sum() < 8:
                break
            x, y = x[keep], y[keep]
        return self.t0 + icpt, m.period + slope

    def _draw(self) -> None:
        m, fs = self.mode, self.track.fs
        have = self.track.end / fs - self.t0
        groups = min(m.groups, int((have - 0.02) / m.period))
        done = have > m.groups * m.period + 0.05
        if groups < 1 or not done and have - self.shown < self.UPDATE_S:
            return
        self.shown = have
        picture = render(m, self.track, *self._timing(groups), groups)
        text = f"{m.name} picture finished" if done else ""
        self.emit("SSTV", text, picture=picture, name=m.name, done=done, percent=100 * groups // m.groups)
        if done:
            self.mode = None
            self.seek = self.track.end - int(0.1 * fs)
            self.track.drop_before(self.seek)


def sstv_encode(picture: np.ndarray, mode: Mode | str = "Martin M1", fs: float = 48_000.0) -> np.ndarray:
    """Audio for a picture (height x width x 3, already the mode's size)."""
    m = BY_NAME[mode] if isinstance(mode, str) else mode
    px = np.asarray(picture)[..., :3]
    if px.shape[:2] != (m.height, m.width):
        raise ValueError(f"{m.name} pictures are {m.width} x {m.height}")
    bits = [(m.vis >> k) & 1 for k in range(7)]
    bits.append(sum(bits) % 2)
    freqs = [[1900.0, SYNC, 1900.0, SYNC, *(1100.0 if b else 1300.0 for b in bits), SYNC]]
    secs = [[LEADER_S, BREAK_S, LEADER_S, *[BIT_S] * 10]]
    if m.lead:
        freqs.append([SYNC])
        secs.append([m.lead / 1000.0])
    n = m.lines
    planes = {c: px[..., i].astype(float) for i, c in enumerate("RGB")}
    y, cr, cb = _ycc(px)
    planes["Cr"] = cr.reshape(m.groups, n, m.width).mean(1)
    planes["Cb"] = cb.reshape(m.groups, n, m.width).mean(1)
    for k in range(n):
        planes[f"Y{k}"] = y[k::n]
    for g in range(m.groups):
        for what, ms in m.parts:
            if what in FIXED:
                freqs.append([FIXED[what]])
                secs.append([ms / 1000.0])
            else:
                freqs.append(BLACK + np.clip(planes[what][g], 0, 255) * (WHITE - BLACK) / 255)
                secs.append(np.full(m.width, ms / 1000.0 / m.width))
    freqs.append([1900.0])
    secs.append([0.1])
    return tones(np.concatenate(freqs), np.concatenate(secs), fs)


def file_name(mode_name: str, when: float | None = None) -> str:
    return time.strftime("sstv_%Y%m%d_%H%M%S_", time.localtime(when)) + mode_name.replace(" ", "") + ".png"
