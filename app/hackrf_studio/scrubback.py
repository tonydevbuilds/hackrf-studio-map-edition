"""Scrub-back: the last N minutes of the waterfall (and a short IQ ring) kept in RAM.

`ScrubBuffer` keeps
* every spectrum row the app shows (dB, quantised to uint8: 0.6 dB steps from
  -150 to +3 dBFS) for `minutes` (default 10), with its time, centre frequency
  and sample rate, so a retune or a rate change is drawn where it happened;
* optionally the raw IQ of the last `iq_seconds` (default 30) as 8-bit IQ (like
  hackrf_transfer), capped at `iq_max_mb` of RAM (default 512 MB: about 13 s at
  20 Msps, 30 s at 8 Msps or less).

`ScrubBackView` is the widget: a waterfall with a time slider to scrub back
through the history, a *Live* switch, and a click on the picture picks a time and
a frequency; *Save IQ* writes that slice (time window x bandwidth, mixed down and
decimated) as SigMF, *Identify* runs the signal identifier (sigid.py) on it.

Thread safety: push() (GUI thread, with the spectra the app takes from the
engine) and push_iq() (radio thread, see EngineTap) may run concurrently with
the widget's reads; one lock guards the rings.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import threading
import time
from collections import deque

import numpy as np

__all__ = ["ScrubBuffer", "EngineTap", "ScrubBackView", "DB_MIN", "DB_MAX", "quantize_db", "dequantize"]

DB_MIN = -150.0
DB_MAX = 3.0
_SCALE = 255.0 / (DB_MAX - DB_MIN)
SEG_ROWS = 512                  # spectrum rows per storage block


def quantize_db(db) -> np.ndarray:
    a = np.asarray(db, np.float32)
    return np.clip(np.rint((a - DB_MIN) * _SCALE), 0, 255).astype(np.uint8)


def dequantize(q) -> np.ndarray:
    return np.asarray(q, np.float32) / _SCALE + DB_MIN


class _Seg:
    """A block of spectrum rows with the same centre, rate and width."""
    __slots__ = ("center", "fs", "width", "rows", "t", "n")

    def __init__(self, center: float, fs: float, width: int):
        self.center, self.fs, self.width = float(center), float(fs), int(width)
        self.rows = np.zeros((SEG_ROWS, self.width), np.uint8)
        self.t = np.zeros(SEG_ROWS, np.float64)
        self.n = 0

    def shrink(self) -> None:
        """Give back the unused rows of a block that won't grow any more. While a scan retunes
        every few rows, most blocks end nearly empty: kept at full size, ten minutes of them
        would take gigabytes."""
        if self.n < self.rows.shape[0]:
            self.rows = self.rows[:self.n].copy()
            self.t = self.t[:self.n].copy()


class _IqChunk:
    __slots__ = ("t0", "center", "fs", "data")

    def __init__(self, t0: float, center: float, fs: float, data: np.ndarray):
        self.t0, self.center, self.fs, self.data = float(t0), float(center), float(fs), data

    @property
    def n(self) -> int:
        return self.data.size // 2

    @property
    def t1(self) -> float:
        return self.t0 + self.n / self.fs


class ScrubBuffer:
    def __init__(self, minutes: float = 10.0, iq_seconds: float = 30.0, iq_max_mb: float = 512.0,
                 keep_iq: bool = True):
        self.minutes = float(minutes)
        self.iq_seconds = float(iq_seconds)
        self.iq_max_bytes = int(iq_max_mb * (1 << 20))
        self.keep_iq = bool(keep_iq)
        self._segs: deque[_Seg] = deque()
        self._iq: deque[_IqChunk] = deque()
        self._iq_bytes = 0
        self._lock = threading.Lock()
        self.rows_total = 0

    # ---- writers -------------------------------------------------------------------------
    def push(self, psd_rows, center: float, fs: float, t: float | None = None, dt: float | None = None) -> None:
        """One spectrum row (1-D dB array, fft-shifted, as psd_db makes) or several (2-D, oldest
        first).  t: time of the last row (default now); dt: spacing of several rows (default
        1/30 s)."""
        a = np.asarray(psd_rows, np.float32)
        if a.ndim == 1:
            a = a[None, :]
        if a.size == 0:
            return
        t = time.time() if t is None else float(t)
        dt = 1 / 30 if dt is None else float(dt)
        q = quantize_db(a)
        ts = t - dt * np.arange(q.shape[0] - 1, -1, -1)
        with self._lock:
            for row, tr in zip(q, ts):
                seg = self._segs[-1] if self._segs else None
                if seg is None or seg.n >= SEG_ROWS or seg.width != row.size or seg.center != center \
                        or seg.fs != fs:
                    if seg is not None:
                        seg.shrink()
                    seg = _Seg(center, fs, row.size)
                    self._segs.append(seg)
                seg.rows[seg.n] = row
                seg.t[seg.n] = tr
                seg.n += 1
                self.rows_total += 1
            self._trim_rows(t)

    def push_iq(self, iq, center: float, fs: float, t: float | None = None) -> None:
        """Raw IQ (complex64, any length).  t: time of the first sample (default: now minus
        the block's duration)."""
        if not self.keep_iq or self.iq_seconds <= 0:
            return
        x = np.asarray(iq)
        if x.size == 0:
            return
        fs = float(fs)
        t = (time.time() - x.size / fs) if t is None else float(t)
        v = x.astype(np.complex64, copy=False).view(np.float32)
        q = np.clip(np.rint(v * 128.0), -128, 127).astype(np.int8)
        with self._lock:
            last = self._iq[-1] if self._iq else None
            if last is not None and (last.center != center or last.fs != fs or abs(t - last.t1) > 0.05):
                pass                                   # a new run (retune, gap)
            elif last is not None:
                t = last.t1                            # keep contiguous chunks gap-free in time
            self._iq.append(_IqChunk(t, center, fs, q))
            self._iq_bytes += q.nbytes
            self._trim_iq()

    def clear(self) -> None:
        with self._lock:
            self._segs.clear()
            self._iq.clear()
            self._iq_bytes = 0

    def set_limits(self, minutes: float | None = None, iq_seconds: float | None = None,
                   iq_max_mb: float | None = None) -> None:
        with self._lock:
            if minutes is not None:
                self.minutes = float(minutes)
            if iq_seconds is not None:
                self.iq_seconds = float(iq_seconds)
                self.keep_iq = self.iq_seconds > 0
            if iq_max_mb is not None:
                self.iq_max_bytes = int(iq_max_mb * (1 << 20))
            if self._segs:
                self._trim_rows(max(s.t[s.n - 1] for s in self._segs if s.n))
            self._trim_iq()

    def _trim_rows(self, now: float) -> None:
        lim = now - self.minutes * 60.0
        while self._segs and self._segs[0].n and self._segs[0].t[self._segs[0].n - 1] < lim:
            self._segs.popleft()            # whole blocks only: rows_between/render cut by time

    def _trim_iq(self) -> None:
        if not self._iq:
            return
        newest = self._iq[-1].t1
        while self._iq and (self._iq_bytes > self.iq_max_bytes or self._iq[0].t1 < newest - self.iq_seconds):
            c = self._iq.popleft()
            self._iq_bytes -= c.data.nbytes

    # ---- readers ---------------------------------------------------------------------------
    @property
    def iq_bytes(self) -> int:
        return self._iq_bytes

    def time_range(self) -> tuple[float, float] | None:
        """(oldest, newest) row time, or None."""
        with self._lock:
            segs = [s for s in self._segs if s.n]
            if not segs:
                return None
            newest = float(segs[-1].t[segs[-1].n - 1])
            return max(float(segs[0].t[0]), newest - self.minutes * 60.0), newest

    def iq_range(self) -> tuple[float, float] | None:
        with self._lock:
            if not self._iq:
                return None
            return self._iq[0].t0, self._iq[-1].t1

    def iq_seconds_possible(self, fs: float) -> float:
        """How many seconds of IQ the RAM cap holds at this rate."""
        return min(self.iq_seconds, self.iq_max_bytes / (2.0 * max(1.0, fs)))

    def rows_between(self, t0: float, t1: float) -> list[tuple[float, float, float, np.ndarray]]:
        """[(t, center, fs, dB row)] with t0 <= t <= t1, oldest first."""
        out = []
        with self._lock:
            for s in self._segs:
                if not s.n or s.t[0] > t1 or s.t[s.n - 1] < t0:
                    continue
                sel = np.flatnonzero((s.t[:s.n] >= t0) & (s.t[:s.n] <= t1))
                for i in sel:
                    out.append((float(s.t[i]), s.center, s.fs, dequantize(s.rows[i])))
        return out

    def render(self, t_end: float, span_s: float, height: int = 300, width: int = 1024,
               f_range: tuple[float, float] | None = None) -> tuple[np.ndarray, tuple[float, float]] | None:
        """Waterfall picture of [t_end - span_s, t_end]: uint8 (height x width, newest row at
        the top, 0 = no data) and its frequency range (lo, hi) in Hz.  The range is the union of
        the tunings in the window unless f_range is given."""
        t0 = t_end - span_s
        with self._lock:
            segs = [s for s in self._segs if s.n and s.t[0] <= t_end and s.t[s.n - 1] >= t0]
            if not segs:
                return None
            if f_range is None:
                lo = min(s.center - s.fs / 2 for s in segs)
                hi = max(s.center + s.fs / 2 for s in segs)
            else:
                lo, hi = f_range
            img = np.zeros((height, width), np.uint8)
            fx = lo + (np.arange(width) + 0.5) * (hi - lo) / width
            for s in segs:
                sel = np.flatnonzero((s.t[:s.n] >= t0) & (s.t[:s.n] <= t_end))
                if not sel.size:
                    continue
                y = ((t_end - s.t[sel]) / span_s * height).astype(np.int64)
                ok = (y >= 0) & (y < height)
                sel, y = sel[ok], y[ok]
                col = np.floor((fx - (s.center - s.fs / 2)) / s.fs * s.width).astype(np.int64)
                inx = (col >= 0) & (col < s.width)
                if not inx.any():
                    continue
                cols = col[inx]
                rows = np.maximum(s.rows[sel][:, cols], 1)        # 0 is reserved for "no data"
                # several rows can land on one pixel row: keep the strongest
                for yy in np.unique(y):
                    m = y == yy
                    img[yy, inx] = np.maximum(img[yy, inx], rows[m].max(axis=0))
            # fill pixel rows between sparse spectrum rows (fewer rows than pixels)
            filled = img.any(axis=1)
            if filled.any() and not filled.all():
                idx = np.flatnonzero(filled)
                nearest = idx[np.clip(np.searchsorted(idx, np.arange(height)), 0, idx.size - 1)]
                prev = idx[np.clip(np.searchsorted(idx, np.arange(height)) - 1, 0, idx.size - 1)]
                pick = np.where(np.abs(nearest - np.arange(height)) <= np.abs(prev - np.arange(height)),
                                nearest, prev)
                gap = np.abs(pick - np.arange(height)) <= max(2, height // 60)
                img[~filled & gap] = img[pick[~filled & gap]]
            return img, (float(lo), float(hi))

    def extract_iq(self, t0: float, t1: float, f_lo: float | None = None, f_hi: float | None = None
                   ) -> tuple[np.ndarray, float, float, float] | None:
        """IQ between t0 and t1 (seconds, wall clock) from one contiguous tuning, optionally cut to
        [f_lo, f_hi] (mixed down to its middle and decimated).  Returns (iq complex64, centre Hz,
        sample rate, time of the first sample) or None when that time is not in the IQ ring."""
        with self._lock:
            chunks = [c for c in self._iq if c.t1 > t0 and c.t0 < t1]
            if not chunks:
                return None
            # the tuning that covers the middle of the request
            mid = 0.5 * (t0 + t1)
            ref = min(chunks, key=lambda c: 0 if c.t0 <= mid < c.t1 else min(abs(c.t0 - mid), abs(c.t1 - mid)))
            run = [c for c in chunks if c.center == ref.center and c.fs == ref.fs]
            parts, start = [], None
            for c in run:
                a = int(max(0, math.floor((t0 - c.t0) * c.fs)))
                b = int(min(c.n, math.ceil((t1 - c.t0) * c.fs)))
                if b <= a:
                    continue
                if start is None:
                    start = c.t0 + a / c.fs
                parts.append(c.data[2 * a:2 * b])
            if not parts:
                return None
            raw = np.concatenate(parts)
            center, fs = ref.center, ref.fs
        iq = (raw.astype(np.float32) / 128.0).view(np.complex64)
        if f_lo is not None and f_hi is not None and f_hi > f_lo:
            iq, center, fs = _cut_band(iq, center, fs, f_lo, f_hi)
        return iq, center, fs, float(start)

    def save_sigmf(self, base_path: str, t0: float, t1: float, f_lo: float | None = None,
                   f_hi: float | None = None, description: str = "", fmt: str = "ci8") -> dict | None:
        """Write the slice as <base>.sigmf-data + .sigmf-meta.  Returns {"data", "meta",
        "samples", "center", "fs", "t0"} or None when there's no IQ for that time."""
        got = self.extract_iq(t0, t1, f_lo, f_hi)
        if got is None:
            return None
        iq, center, fs, ts = got
        return write_sigmf(base_path, iq, center, fs, ts, description or
                           f"Scrub-back slice {fs / 1e3:g} kHz around {center / 1e6:.4f} MHz", fmt)


def _cut_band(iq: np.ndarray, center: float, fs: float, f_lo: float, f_hi: float
              ) -> tuple[np.ndarray, float, float]:
    """Mix [f_lo, f_hi] to 0 Hz, low-pass and decimate by an integer factor."""
    from scipy import signal as ssig
    f_lo = max(f_lo, center - fs / 2)
    f_hi = min(f_hi, center + fs / 2)
    bw = max(1.0, f_hi - f_lo)
    fc = 0.5 * (f_lo + f_hi)
    n = np.arange(iq.size)
    y = iq * np.exp(-2j * np.pi * (fc - center) / fs * n).astype(np.complex64)
    D = max(1, int(fs // (1.25 * bw)))
    if D > 1:
        y = ssig.resample_poly(y, 1, D, window=("kaiser", 6.0)).astype(np.complex64)
    return y, float(fc), float(fs / D)


def write_sigmf(base_path: str, iq: np.ndarray, center: float, fs: float, t0: float | None = None,
                description: str = "", fmt: str = "ci8") -> dict:
    """Same layout as recorder.IQRecorder (ci8 like hackrf_transfer, or cf32_le)."""
    try:
        from . import __version__ as ver
    except Exception:
        ver = "?"
    if base_path.endswith(".sigmf-data") or base_path.endswith(".sigmf-meta"):
        base_path = base_path[:-11]
    d = os.path.dirname(base_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(base_path + ".sigmf-data", "wb") as f:
        if fmt == "ci8":
            v = np.asarray(iq, np.complex64).view(np.float32) * 128.0
            np.clip(np.rint(v), -128, 127).astype(np.int8).tofile(f)
        else:
            np.asarray(iq, np.complex64).tofile(f)
    when = _dt.datetime.fromtimestamp(t0 if t0 is not None else time.time(), _dt.timezone.utc)
    meta = {
        "global": {"core:datatype": "ci8" if fmt == "ci8" else "cf32_le", "core:sample_rate": float(fs),
                   "core:version": "1.0.0", "core:hw": "HackRF One",
                   "core:recorder": f"HackRF Studio {ver} (scrub-back)", "core:description": description},
        "captures": [{"core:sample_start": 0, "core:frequency": float(center),
                      "core:datetime": when.isoformat().replace("+00:00", "Z")}],
        "annotations": [],
    }
    with open(base_path + ".sigmf-meta", "w", encoding="utf-8") as m:
        json.dump(meta, m, indent=2)
    return {"data": base_path + ".sigmf-data", "meta": base_path + ".sigmf-meta", "samples": int(iq.size),
            "center": float(center), "fs": float(fs), "t0": when.timestamp()}


class EngineTap:
    """Feeds the IQ ring from the radio thread.  Put it in `engine.extra` (it passes every
    call on to `inner`, the receiver that was there, so LoRa / weather satellites keep
    working): engine.extra = EngineTap(buffer, engine, engine.extra).  The tap reads the
    centre and rate from engine.source on each block (same thread as the source)."""

    def __init__(self, buffer: ScrubBuffer, engine, inner=None):
        self.buffer, self.engine, self.inner = buffer, engine, inner

    def process(self, iq) -> None:
        src = getattr(self.engine, "source", None)
        if src is not None:
            self.buffer.push_iq(iq, src.center_freq, src.sample_rate)
        if self.inner is not None:
            self.inner.process(iq)

    def gap(self) -> None:
        if self.inner is not None and hasattr(self.inner, "gap"):
            self.inner.gap()

    def __getattr__(self, name):              # take_frames(), stats()... of the wrapped receiver
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


# ======================================================================================
# widget
# ======================================================================================
try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:          # pragma: no cover - headless use of ScrubBuffer
    QtCore = QtGui = QtWidgets = None


def _lut() -> list[int]:
    """0 = no data (dark grey), then a blue-green-yellow-white ramp."""
    out = [QtGui.qRgb(25, 25, 28)]
    stops = [(0.0, (0, 0, 30)), (0.35, (0, 40, 140)), (0.55, (0, 160, 170)), (0.7, (60, 200, 60)),
             (0.85, (240, 220, 40)), (1.0, (255, 255, 255))]
    for i in range(1, 256):
        x = i / 255.0
        for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
            if x <= x1:
                u = (x - x0) / (x1 - x0) if x1 > x0 else 0
                out.append(QtGui.qRgb(*[int(c0[k] + u * (c1[k] - c0[k])) for k in range(3)]))
                break
    return out


if QtWidgets is not None:
    class _Picture(QtWidgets.QWidget):
        clicked = QtCore.Signal(float, float)       # (x fraction, y fraction)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.img: QtGui.QImage | None = None
            self.sel: tuple[float, float, float, float] | None = None   # x0, x1, y0, y1 fractions
            self.setMinimumHeight(180)
            self.setCursor(QtCore.Qt.CrossCursor)

        def paintEvent(self, _e):
            p = QtGui.QPainter(self)
            p.fillRect(self.rect(), QtGui.QColor(25, 25, 28))
            if self.img is not None:
                p.drawImage(self.rect(), self.img)
            if self.sel is not None:
                x0, x1, y0, y1 = self.sel
                w, h = self.width(), self.height()
                p.setPen(QtGui.QPen(QtGui.QColor(255, 80, 80), 2))
                p.drawRect(QtCore.QRectF(x0 * w, y0 * h, max(2.0, (x1 - x0) * w), max(2.0, (y1 - y0) * h)))
            p.end()

        def mousePressEvent(self, e):
            pos = e.position() if hasattr(e, "position") else e.pos()
            self.clicked.emit(pos.x() / max(1, self.width()), pos.y() / max(1, self.height()))

    class ScrubBackView(QtWidgets.QWidget):
        """Waterfall history with a time slider.  Signals: saved(path), identified(dict)."""

        saved = QtCore.Signal(str)
        identified = QtCore.Signal(dict)

        SPANS = [("10 s", 10), ("30 s", 30), ("1 min", 60), ("2 min", 120), ("5 min", 300), ("10 min", 600)]

        def __init__(self, buffer: ScrubBuffer, settings=None, folder: str | None = None, parent=None):
            super().__init__(parent)
            self.buffer = buffer
            self.settings = settings
            self.folder = folder or os.path.join(os.path.expanduser("~"), "HackRF Recordings")
            self.pick: tuple[float, float] | None = None       # (time, Hz)
            self._lut = _lut()
            self._f_range = (0.0, 1.0)
            self._t_end = 0.0
            self._span = 60.0
            lay = QtWidgets.QVBoxLayout(self)
            top = QtWidgets.QHBoxLayout()
            self.live = QtWidgets.QCheckBox("Live")
            self.live.setChecked(True)
            self.span = QtWidgets.QComboBox()
            for lab, s in self.SPANS:
                self.span.addItem(lab, s)
            self.span.setCurrentIndex(2)
            self.dur = QtWidgets.QDoubleSpinBox()
            self.dur.setRange(0.05, 30.0)
            self.dur.setValue(2.0)
            self.dur.setSuffix(" s")
            self.bw = QtWidgets.QDoubleSpinBox()
            self.bw.setRange(1.0, 20000.0)
            self.bw.setValue(200.0)
            self.bw.setSuffix(" kHz")
            self.btn_save = QtWidgets.QPushButton("💾 Save IQ")
            self.btn_id = QtWidgets.QPushButton("🔎 Identify")
            for w in (self.btn_save, self.btn_id):
                w.setEnabled(False)
            self.btn_lib = QtWidgets.QPushButton("📚 My signals…")
            self.btn_lib.setToolTip("Signals you've named with “Save to My signals…” in the identify result:\n"
                                    "see, rename, delete or export them")
            top.addWidget(self.live)
            top.addWidget(QtWidgets.QLabel("Show"))
            top.addWidget(self.span)
            top.addSpacing(12)
            top.addWidget(QtWidgets.QLabel("Slice"))
            top.addWidget(self.dur)
            top.addWidget(QtWidgets.QLabel("×"))
            top.addWidget(self.bw)
            top.addWidget(self.btn_save)
            top.addWidget(self.btn_id)
            top.addWidget(self.btn_lib)
            top.addStretch(1)
            lay.addLayout(top)
            self.pic = _Picture()
            lay.addWidget(self.pic, 1)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.slider.setRange(0, 1000)
            self.slider.setValue(1000)
            lay.addWidget(self.slider)
            self.axis = QtWidgets.QLabel("")
            self.status = QtWidgets.QLabel("Click the waterfall to pick a time and a frequency.")
            self.status.setWordWrap(True)
            lay.addWidget(self.axis)
            lay.addWidget(self.status)
            self.slider.valueChanged.connect(self._on_slider)
            self.span.currentIndexChanged.connect(lambda _i: self.refresh())
            self.live.toggled.connect(lambda on: on and self.slider.setValue(1000))
            self.pic.clicked.connect(self._on_click)
            self.btn_save.clicked.connect(lambda: self.save_pick())
            self.btn_id.clicked.connect(lambda: self.identify_pick())
            self.btn_lib.clicked.connect(self.open_library)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(250)

        # ---- drawing ----------------------------------------------------------------------
        def _on_slider(self, v: int) -> None:
            if v < 1000 and self.live.isChecked():
                self.live.blockSignals(True)
                self.live.setChecked(False)
                self.live.blockSignals(False)
            self.refresh()

        def refresh(self) -> None:
            rng = self.buffer.time_range()
            self._span = float(self.span.currentData() or 60)
            if rng is None:
                self.pic.img = None
                self.axis.setText("No history yet: start the radio.")
                self.pic.update()
                return
            t_old, t_new = rng
            if self.live.isChecked():
                t_end = t_new
            else:
                lo = min(t_old + self._span, t_new)
                t_end = lo + (t_new - lo) * self.slider.value() / 1000.0
            self._t_end = t_end
            h = max(60, min(600, self.pic.height()))
            w = max(200, min(2048, self.pic.width()))
            got = self.buffer.render(t_end, self._span, h, w)
            if got is None:
                self.pic.img = None
            else:
                img, self._f_range = got
                img = np.ascontiguousarray(img)
                q = QtGui.QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QtGui.QImage.Format_Indexed8)
                q.setColorTable(self._lut)
                self.pic.img = q.copy()
            ago = time.time() - t_end
            when = _dt.datetime.fromtimestamp(t_end).strftime("%H:%M:%S")
            lo, hi = self._f_range
            iq = self.buffer.iq_range()
            iq_txt = (f" · IQ kept: last {iq[1] - iq[0]:.0f} s" if iq else " · no IQ kept")
            self.axis.setText(f"{lo / 1e6:.3f} – {hi / 1e6:.3f} MHz · top row {when}"
                              f" ({'live' if ago < 1.5 else f'{ago:.0f} s ago'}), bottom {self._span:g} s earlier"
                              + iq_txt)
            self._update_sel()
            self.pic.update()

        def _update_sel(self) -> None:
            if self.pick is None:
                self.pic.sel = None
                return
            t, f = self.pick
            lo, hi = self._f_range
            d = self.dur.value()
            bw = self.bw.value() * 1e3
            x0 = (f - bw / 2 - lo) / max(1.0, hi - lo)
            x1 = (f + bw / 2 - lo) / max(1.0, hi - lo)
            y0 = (self._t_end - (t + d / 2)) / self._span
            y1 = (self._t_end - (t - d / 2)) / self._span
            self.pic.sel = (x0, x1, y0, y1)

        # ---- picking ------------------------------------------------------------------------
        def _on_click(self, xf: float, yf: float) -> None:
            lo, hi = self._f_range
            f = lo + xf * (hi - lo)
            t = self._t_end - yf * self._span
            self.set_pick(t, f)

        def set_pick(self, t: float, f: float) -> None:
            self.pick = (float(t), float(f))
            iq = self.buffer.iq_range()
            have = iq is not None and iq[0] <= t <= iq[1]
            self.btn_save.setEnabled(have)
            self.btn_id.setEnabled(have)
            when = _dt.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-4]
            self.status.setText(f"Picked {f / 1e6:.4f} MHz at {when}" +
                                ("" if have else " — no IQ kept for that moment (only the waterfall)."))
            self._update_sel()
            self.pic.update()

        def _slice(self):
            if self.pick is None:
                return None
            t, f = self.pick
            d = self.dur.value()
            bw = self.bw.value() * 1e3
            return t - d / 2, t + d / 2, f - bw / 2, f + bw / 2

        def save_pick(self, base_path: str | None = None) -> str | None:
            s = self._slice()
            if s is None:
                return None
            t0, t1, f_lo, f_hi = s
            if base_path is None:
                stamp = _dt.datetime.fromtimestamp(t0).strftime("%Y%m%d_%H%M%S")
                base_path = os.path.join(self.folder, f"iq_{stamp}_{0.5 * (f_lo + f_hi) / 1e6:.4f}MHz")
            info = self.buffer.save_sigmf(base_path, t0, t1, f_lo, f_hi)
            if info is None:
                self.status.setText("No IQ kept for that moment.")
                return None
            self.status.setText(f"Saved {info['samples'] / info['fs']:.2f} s at {info['fs'] / 1e3:g} ksps: "
                                f"{os.path.basename(info['data'])}")
            self.saved.emit(info["data"])
            return info["data"]

        def identify_pick(self) -> dict | None:
            s = self._slice()
            if s is None:
                return None
            t0, t1, f_lo, f_hi = s
            f = 0.5 * (f_lo + f_hi)
            got = self.buffer.extract_iq(t0, t1, f - max(f_hi - f_lo, 50e3), f + max(f_hi - f_lo, 50e3))
            if got is None:
                self.status.setText("No IQ kept for that moment.")
                return None
            from . import sigid, siglib_view
            iq, center, fs, _ts = got
            res = sigid.identify(iq, fs, center, f, search_hz=(f_hi - f_lo) / 2, library=siglib_view.library())
            self.status.setText("Identify: " + sigid.summary_line(res))
            self.identified.emit(res)
            return res

        def open_library(self):
            """My signals (saved with “Save to My signals…” in the identify result)."""
            from . import siglib_view
            d = siglib_view.LibraryDialog(self, siglib_view.library())
            d.exec()
            return d
else:                                         # pragma: no cover
    ScrubBackView = None
