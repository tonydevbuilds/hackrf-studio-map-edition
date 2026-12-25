"""Spectrum plot + waterfall, sharing one frequency axis (in MHz), with the scopes beside them.

Everything you can adjust (palette, contrast, waterfall speed and length, traces and
their colours, line width, fill, the splitters, the scopes) lives in a
`displays.DisplaySettings`; `apply_options()` applies one. The skin (Skins menu) gives
the default colours: any colour left empty in the settings follows the skin.

Zoom: the mouse wheel zooms the frequency axis, dragging pans it, a double click (or
`reset_zoom()`) shows the whole band again. A single click tunes, as before.
"""
from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from . import displays as D

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)


class SpectrumView(QtWidgets.QWidget):
    """Emits `tuneRequested(hz)` when the user clicks or drags the tuning line,
    `bandChanged(center, rate)` when the band on screen changes and `optionsChanged()`
    when the user changes something here (splitters, scope controls) that should be saved."""

    tuneRequested = QtCore.Signal(float)
    bandChanged = QtCore.Signal(float, float)
    optionsChanged = QtCore.Signal()

    def __init__(self, parent=None, opts: D.DisplaySettings | None = None):
        super().__init__(parent)
        self.opts = opts or D.DisplaySettings()
        self.gpu = False
        self.skin = None
        self.center = 100e6
        self.rate = 2.4e6
        self.nbins = 0
        self.history = 400
        self.traces = D.Traces()
        self.rowdec = D.RowDecimator()
        self.wf: np.ndarray | None = None
        self._pool = 1                        # spectrum bins per waterfall column
        self._x = None
        self._shown = {"peak": False, "min": False, "avg": False}
        self.wf_levels = (-100.0, -40.0)

        self.hsplit = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.split = split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.hsplit)
        self.hsplit.addWidget(split)

        # --- spectrum ---------------------------------------------------------
        self.spec = pg.PlotWidget()
        self.spec.setLabel("left", "Power", units="dBFS")
        self.spec.setLabel("bottom", "Frequency (MHz)")
        self.spec.showGrid(x=True, y=True, alpha=0.25)
        self.spec.setYRange(-110, -10)
        self.spec.setMouseEnabled(x=True, y=False)
        self.spec.getPlotItem().getAxis("bottom").enableAutoSIPrefix(False)
        self.spec.getPlotItem().setMenuEnabled(False)
        self.avg_curve = self.spec.plot(pen=pg.mkPen("#e0e0e0", width=1))
        self.min_curve = self.spec.plot(pen=pg.mkPen("#81c784", width=1))
        self.curve = self.spec.plot(pen=pg.mkPen("#4fc3f7", width=1), fillLevel=-200,
                                    brush=pg.mkBrush(79, 195, 247, 40))
        self.peak_curve = self.spec.plot(pen=pg.mkPen("#ffb74d", width=1))
        for c in (self.curve, self.peak_curve, self.min_curve, self.avg_curve):
            c.setClipToView(True)
            c.setDownsampling(auto=True, method="peak")    # 65536-bin spectra stay quick to draw
        self.channel = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(255, 255, 255, 30),
                                           pen=pg.mkPen(None))
        self.channel.setZValue(-10)
        self.spec.addItem(self.channel)
        self.tune_line = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#ff5252", width=1.5),
                                         hoverPen=pg.mkPen("#ff8a80", width=3))
        self.tune_line.sigPositionChangeFinished.connect(
            lambda l: self.tuneRequested.emit(l.value() * 1e6))
        self.spec.addItem(self.tune_line)
        split.addWidget(self.spec)

        # --- waterfall --------------------------------------------------------
        self.wfw = pg.PlotWidget()
        self.wfw.hideAxis("left")
        self.wfw.setMouseEnabled(x=True, y=False)
        self.wfw.setXLink(self.spec)
        self.wfw.getPlotItem().getAxis("bottom").enableAutoSIPrefix(False)
        self.wfw.getPlotItem().setMenuEnabled(False)
        self.img = pg.ImageItem()
        self.img.setColorMap(pg.colormap.get("inferno"))
        self.wfw.addItem(self.img)
        self.wf_line = pg.InfiniteLine(angle=90, movable=False,
                                       pen=pg.mkPen((255, 82, 82, 140), width=1, style=QtCore.Qt.DashLine))
        self.wfw.addItem(self.wf_line)
        split.addWidget(self.wfw)
        split.setSizes([300, 500])

        # --- scopes -----------------------------------------------------------
        from .scopes import ScopeArea
        self.scopes = ScopeArea(self)
        self.scopes.optionsChanged.connect(self.optionsChanged)
        self.hsplit.addWidget(self.scopes)
        self.hsplit.setStretchFactor(0, 3)
        self.hsplit.setStretchFactor(1, 2)

        split.splitterMoved.connect(lambda *_: self._splitter_moved())
        self.hsplit.splitterMoved.connect(lambda *_: self._splitter_moved())
        for w in (self.spec, self.wfw):
            w.scene().sigMouseClicked.connect(lambda ev, w=w: self._clicked(ev, w))
        self.apply_options(self.opts, self.gpu)

    # ------------------------------------------------------------------ options
    @property
    def avg_alpha(self) -> float:
        return self.traces.alpha

    @avg_alpha.setter
    def avg_alpha(self, a: float):
        self.traces.alpha = float(a)

    @property
    def peak_hold(self) -> bool:
        return self.opts.peak

    @peak_hold.setter
    def peak_hold(self, on: bool):
        self.opts.peak = bool(on)

    def apply_options(self, opts: D.DisplaySettings, gpu: bool | None = None) -> None:
        """Apply every display setting (cheap; call it after any change)."""
        self.opts = opts
        if gpu is not None:
            self.gpu = bool(gpu)
        t = self.traces
        t.fps = opts.fps
        t.avg_time_s = opts.avg_time_s
        t.peak_decay = opts.peak_decay_db_s
        self.rowdec.rate = min(opts.wf_rate, D.limits(self.gpu)["fps"])
        self.rowdec.merge = opts.wf_merge
        rows = D.history_rows(self.rowdec.rate, opts.wf_span_s, self.gpu)
        if rows != self.history:
            self.history = rows
            self.wf = None
            self.set_band(self.center, self.rate)
        elif self.nbins and self._pool_for(self.nbins) != self._pool:
            self.wf = None
            self.set_band(self.center, self.rate)
        self._apply_pens()
        self._apply_lut()
        sizes = D.parse_sizes(opts.split, 2)
        if sizes:
            self.split.setSizes(sizes)
        self.scopes.configure(opts, self.gpu)
        sizes = D.parse_sizes(opts.scope_split, 2)
        if self.scopes.isVisible() or self.scopes.wanted():
            if sizes and sizes[1] > 0:
                self.hsplit.setSizes(sizes)

    def apply_skin(self, skin) -> None:
        """Called by skins.apply_spectrum after it set the skin's colours."""
        self.skin = skin
        self._apply_pens()
        self._apply_lut()
        self.scopes.apply_skin(skin)

    def _col(self, own: str, skin_attr: str, fallback: str) -> str:
        if own:
            return own
        return getattr(self.skin, skin_attr, None) or fallback

    def _apply_pens(self) -> None:
        o = self.opts
        w = o.line_width
        trace = self._col(o.trace_color, "trace", "#4fc3f7")
        self.curve.setPen(pg.mkPen(trace, width=w))
        if o.fill:
            c = pg.mkColor(trace)
            if not o.trace_color and self.skin is not None:
                c = pg.mkColor(self.skin.fill[:3])
            c.setAlpha(o.fill_alpha)
            self.curve.setFillLevel(-200)
            self.curve.setBrush(pg.mkBrush(c))
        else:
            self.curve.setFillLevel(None)
            self.curve.setBrush(None)
        self.peak_curve.setPen(pg.mkPen(self._col(o.peak_color, "peak", "#ffb74d"), width=w))
        self.min_curve.setPen(pg.mkPen(o.min_color or "#81c784", width=w))
        self.avg_curve.setPen(pg.mkPen(o.avg_color or "#e0e0e0", width=w))

    def _apply_lut(self) -> None:
        skin_stops = self.skin.waterfall if self.skin is not None else ("inferno",)
        rgb = D.stops_to_rgb(D.palette_stops(self.opts.palette, skin_stops))
        self._lut = D.gamma_lut(rgb, self.opts.gamma)
        self.img.setLookupTable(self._lut)
        self.scopes.set_lut(self._lut)

    def _splitter_moved(self) -> None:
        self.opts.split = ",".join(str(s) for s in self.split.sizes())
        if self.scopes.isVisible():
            self.opts.scope_split = ",".join(str(s) for s in self.hsplit.sizes())
        self.optionsChanged.emit()

    # ------------------------------------------------------------------ setup
    def _pool_for(self, nbins: int) -> int:
        cols = D.limits(self.gpu)["wf_cols"]
        return max(1, int(np.ceil(nbins / cols)))

    def set_band(self, center: float, rate: float, nbins: int | None = None):
        changed = (nbins is not None and nbins != self.nbins) or rate != self.rate
        moved = center != self.center
        self.center, self.rate = center, rate
        if nbins is not None:
            self.nbins = nbins
        if self.nbins:
            self._x = (center + (np.arange(self.nbins) - self.nbins / 2) * rate / self.nbins) / 1e6
        if changed or moved or self.wf is None:
            self.traces.clear()
            self.rowdec.reset()
            self._pool = self._pool_for(self.nbins) if self.nbins else 1
            cols = max(1, self.nbins // self._pool)
            self.wf = np.full((self.history, cols), -300.0, np.float32)   # below any floor: darkest colour
            self._place_image()
            self.scopes.band_changed()
            lo, hi = (center - rate / 2) / 1e6, (center + rate / 2) / 1e6
            self.spec.setLimits(xMin=lo, xMax=hi, minXRange=max(rate / 1e6 / 2000, 1e-4))
            self.wfw.setLimits(xMin=lo, xMax=hi)
            self.spec.setXRange(lo, hi, padding=0)
            if changed or moved:
                self.bandChanged.emit(center, rate)

    def reset_zoom(self) -> None:
        lo, hi = (self.center - self.rate / 2) / 1e6, (self.center + self.rate / 2) / 1e6
        self.spec.setXRange(lo, hi, padding=0)

    def _place_image(self):
        lo = (self.center - self.rate / 2) / 1e6
        width = self.rate / 1e6
        if self.nbins and self.wf is not None:
            width *= self.wf.shape[1] * self._pool / self.nbins
        self.img.setRect(QtCore.QRectF(lo, 0, width, self.history))
        self.wfw.setYRange(0, self.history, padding=0)

    def set_channel(self, listen_hz: float, bw_hz: float, mode: str):
        f = listen_hz / 1e6
        if mode == "USB":
            lo, hi = f, f + bw_hz / 1e6
        elif mode == "LSB":
            lo, hi = f - bw_hz / 1e6, f
        else:
            lo, hi = f - bw_hz / 2e6, f + bw_hz / 2e6
        self.channel.setRegion((lo, hi))
        if not self.tune_line.moving:
            self.tune_line.setValue(f)
        self.wf_line.setValue(f)

    def set_levels(self, lo: float, hi: float):
        self.wf_levels = (lo, hi)
        self.spec.setYRange(lo - 10, hi + 10)
        self.scopes.set_levels(lo, hi)
        if self.wf is not None:
            self.img.setLevels(self.wf_levels)

    def reset_peak(self):
        self.traces.reset(peak=True, minimum=True, long=False)

    # ------------------------------------------------------------------ data
    def push(self, spectra: list[np.ndarray]):
        if not spectra:
            return
        if spectra[-1].size != self.nbins:
            self.set_band(self.center, self.rate, spectra[-1].size)
        spectra = [p for p in spectra if p.size == self.nbins]     # skip rows from before an FFT size change
        if not spectra:
            return
        o, t = self.opts, self.traces
        for p in spectra:
            t.push(p, want_peak=o.peak, want_min=o.minhold, want_long=o.average)
        self.curve.setData(self._x, t.live)
        for key, on, curve, data in (("peak", o.peak, self.peak_curve, t.peak),
                                     ("min", o.minhold, self.min_curve, t.min),
                                     ("avg", o.average, self.avg_curve, t.long)):
            if on and data is not None:
                curve.setData(self._x, data)
                self._shown[key] = True
            elif self._shown[key]:
                curve.setData([], [])
                self._shown[key] = False
        if not o.peak:
            t.peak = None
        if not o.minhold:
            t.min = None
        if not o.average:
            t.long = None
        rows = self.rowdec.feed(spectra, time.monotonic())
        if rows:
            k = min(len(rows), self.history)                      # scroll once per batch, not per row
            block = np.asarray(rows[-k:], np.float32)
            if self._pool > 1:
                block = D.pool_bins(block, self.wf.shape[1])
            if block.shape[1] == self.wf.shape[1]:
                self.wf[:-k] = self.wf[k:]
                self.wf[-k:] = block
                self.img.setImage(self.wf, autoLevels=False, levels=self.wf_levels)
                self._place_image()
        self.scopes.push_spectra(spectra)

    def auto_levels(self) -> tuple[float, float] | None:
        live = self.traces.live
        if live is None:
            return None
        floor = float(np.percentile(live, 20))
        top = float(np.max(live))
        return floor - 5, max(top + 5, floor + 30)

    # ------------------------------------------------------------------ mouse
    def _clicked(self, ev, w):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        vb = w.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        if ev.double():
            self.reset_zoom()
            return
        x = vb.mapSceneToView(ev.scenePos()).x()
        self.tuneRequested.emit(x * 1e6)
