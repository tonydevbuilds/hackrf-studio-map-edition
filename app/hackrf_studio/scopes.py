"""Scopes beside the spectrum and waterfall: oscilloscope, IQ constellation, persistence
(density) spectrum, audio spectrum and (GPU edition) a 3D waterfall.

Up to two scope panels (`ScopeArea`), each with its own type and a few controls in its
header row. They refresh on their own timer (Display settings: 2-30 a second, 15 by
default) from data the app already has:

* spectra: what the main view draws (persistence, 3D waterfall),
* IQ: the newest samples of the History tab's IQ ring (scrubback.ScrubBuffer), mixed
  down to the channel you're listening to (oscilloscope I/Q, constellation),
* audio: the speaker output (displays.AudioTap).

A hidden scope costs nothing: the timer only runs while one is showing.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import displays as D

try:                                   # 3D waterfall: on the graphics card if PyOpenGL is installed
    from .wf3d import HAVE_GL
except Exception:  # noqa: BLE001 - no PyOpenGL / no OpenGL driver: the 2.5D drawing instead
    HAVE_GL = False


class _Ctx:
    """What a scope may read: set by ScopeArea.attach()."""
    engine = None
    tap: D.AudioTap | None = None

    @property
    def scrub(self):
        """The History tab's buffer (its IQ ring), which the app hands to the engine."""
        return getattr(self.engine, "scrub", None)


def _plot() -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.getPlotItem().setMenuEnabled(False)
    w.showGrid(x=True, y=True, alpha=0.2)
    for ax in ("left", "bottom"):
        w.getPlotItem().getAxis(ax).enableAutoSIPrefix(False)
    return w


def _msg_item(plot: pg.PlotWidget) -> pg.TextItem:
    t = pg.TextItem("", color="#b0b0b0", anchor=(0.5, 0.5))
    t.setZValue(100)
    plot.addItem(t, ignoreBounds=True)
    return t


def _channel(engine):
    """(offset Hz from the hardware centre, channel bandwidth Hz) of what's being listened to."""
    from .dsp import MODES
    src = getattr(engine, "source", None)
    if src is None:
        return None
    mode = getattr(engine, "mode", "WFM")
    bw = getattr(engine, "bandwidth", None) or MODES.get(mode, (0, 200e3))[1]
    return engine.listen_freq - src.center_freq, float(bw)


class _Scope(QtWidgets.QWidget):
    kind = "off"
    uses_spectra = False
    changed = QtCore.Signal()

    def __init__(self, area: ScopeArea):
        super().__init__()
        self.area = area
        self.opts = area.opts
        self.gpu = area.gpu
        self.skin = None
        self.head = QtWidgets.QHBoxLayout()
        self.head.setContentsMargins(0, 0, 0, 0)
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(2)
        self.lay.addLayout(self.head)

    def configure(self, opts, gpu):
        self.opts, self.gpu = opts, gpu

    def apply_skin(self, skin):
        self.skin = skin
        from . import skins
        for p in self.findChildren(pg.PlotWidget):
            skins.apply_plot(p, skin)

    def trace_color(self) -> str:
        return self.opts.trace_color or (self.skin.trace if self.skin is not None else "#4fc3f7")

    def set_lut(self, lut):
        pass

    def set_levels(self, lo, hi):
        pass

    def band_changed(self):
        pass

    def refresh(self, ctx: _Ctx, spectra: list):
        pass

    def _changed(self):
        self.changed.emit()


# ------------------------------------------------------------------------------------------
class OscScope(_Scope):
    kind = "scope"

    def __init__(self, area):
        super().__init__(area)
        self.src = QtWidgets.QComboBox()
        self.src.addItem("I/Q (channel)", "iq")
        self.src.addItem("Audio", "audio")
        self.src.setToolTip("I/Q: the channel you're listening to, mixed down to 0 Hz.\nAudio: what goes to the speaker.")
        self.span = QtWidgets.QDoubleSpinBox()
        self.span.setRange(0.1, 200.0)
        self.span.setDecimals(1)
        self.span.setSuffix(" ms")
        self.span.setToolTip("Time across the screen")
        self.trig = QtWidgets.QCheckBox("Trigger")
        self.trig.setToolTip("Start each sweep on a rising zero crossing, so steady tones stand still")
        for w in (self.src, self.span, self.trig):
            self.head.addWidget(w)
        self.head.addStretch(1)
        self.plot = _plot()
        self.plot.setLabel("bottom", "Time (ms)")
        self.plot.setMouseEnabled(x=False, y=False)
        self.ci = self.plot.plot(pen=pg.mkPen("#4fc3f7", width=1))
        self.cq = self.plot.plot(pen=pg.mkPen("#ffb74d", width=1))
        self.msg = _msg_item(self.plot)
        self.lay.addWidget(self.plot, 1)
        self._ymax = 0.1
        self.configure(self.opts, self.gpu)
        self.src.currentIndexChanged.connect(self._ui)
        self.span.valueChanged.connect(self._ui)
        self.trig.toggled.connect(self._ui)

    def configure(self, opts, gpu):
        super().configure(opts, gpu)
        for w in (self.src, self.span, self.trig):
            w.blockSignals(True)
        self.src.setCurrentIndex(max(0, self.src.findData(opts.osc_source)))
        self.span.setValue(opts.osc_ms)
        self.trig.setChecked(opts.osc_trigger)
        self.trig.setEnabled(opts.osc_source == "audio")
        for w in (self.src, self.span, self.trig):
            w.blockSignals(False)

    def apply_skin(self, skin):
        super().apply_skin(skin)
        self.ci.setPen(pg.mkPen(self.trace_color(), width=1))
        self.cq.setPen(pg.mkPen(self.opts.peak_color or skin.peak, width=1))

    def _ui(self):
        self.opts.osc_source = self.src.currentData()
        self.opts.osc_ms = self.span.value()
        self.opts.osc_trigger = self.trig.isChecked()
        self.trig.setEnabled(self.opts.osc_source == "audio")
        self._ymax = 0.05
        self._changed()

    def refresh(self, ctx, spectra):
        o = self.opts
        if o.osc_source == "audio":
            tap = ctx.tap
            rate = tap.rate if tap else 48000
            n = max(8, int(o.osc_ms / 1000 * rate))
            a = tap.latest(3 * n) if tap else np.zeros(0)
            if a.size < n:
                self._show(None, "No audio yet: press Start and listen to something.")
                return
            i0 = D.rising_trigger(a, n) if o.osc_trigger else a.size - n
            y = a[i0:i0 + n]
            t = np.arange(y.size) / rate * 1000
            self._show((t, y, None), "")
            return
        ch = _channel(ctx.engine) if ctx.engine is not None else None
        if ch is None:
            self._show(None, "Press Start to see the signal.")
            return
        off, bw = ch
        got = D.latest_iq(ctx.scrub, 1)
        if got is None:
            self._show(None, "Needs IQ history: switch it on in the History tab.")
            return
        fs = got[2]
        d = max(1, int(fs / max(1.0, 2 * bw)))
        n_out = max(16, int(o.osc_ms / 1000 * fs / d))
        n_in = min(1 << 21, n_out * d)
        iq, _c, fs = D.latest_iq(ctx.scrub, n_in)
        z, rate = D.channel_iq(iq, fs, off, bw, max_out=n_out)
        t = np.arange(z.size) / rate * 1000
        self._show((t, z.real, z.imag), "")

    def _show(self, data, msg):
        self.msg.setText(msg)
        if data is None:
            self.ci.setData([], [])
            self.cq.setData([], [])
            self.msg.setPos(0.5, 0)
            self.plot.setXRange(0, 1)
            self.plot.setYRange(-1, 1)
            return
        t, a, b = data
        self.ci.setData(t, a)
        self.cq.setData([], []) if b is None else self.cq.setData(t, b)
        peak = float(max(np.max(np.abs(a)) if a.size else 0, np.max(np.abs(b)) if b is not None and b.size else 0))
        self._ymax = max(peak * 1.15, self._ymax * 0.97, 1e-4)
        self.plot.setYRange(-self._ymax, self._ymax, padding=0)
        if t.size:
            self.plot.setXRange(0, float(t[-1]), padding=0)


# ------------------------------------------------------------------------------------------
class ConstellationScope(_Scope):
    kind = "constellation"

    def __init__(self, area):
        super().__init__(area)
        self.pts = QtWidgets.QSpinBox()
        self.pts.setRange(64, 65536)
        self.pts.setSingleStep(512)
        self.pts.setSuffix(" points")
        self.dens = QtWidgets.QCheckBox("Density")
        self.dens.setToolTip("Draw how often each spot is hit (a heat map) instead of dots")
        self.head.addWidget(self.pts)
        self.head.addWidget(self.dens)
        self.head.addStretch(1)
        self.plot = _plot()
        self.plot.setAspectLocked(True)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setXRange(-1.3, 1.3, padding=0)
        self.plot.setYRange(-1.3, 1.3, padding=0)
        self.plot.setLabel("bottom", "I")
        self.plot.setLabel("left", "Q")
        self.scatter = pg.ScatterPlotItem(size=2, pen=None, brush=pg.mkBrush(79, 195, 247, 160), pxMode=True)
        self.plot.addItem(self.scatter)
        self.img = pg.ImageItem()
        self.img.setRect(QtCore.QRectF(-1.3, -1.3, 2.6, 2.6))
        self.plot.addItem(self.img)
        self.msg = _msg_item(self.plot)
        self.lay.addWidget(self.plot, 1)
        self.configure(self.opts, self.gpu)
        self.pts.valueChanged.connect(self._ui)
        self.dens.toggled.connect(self._ui)

    def configure(self, opts, gpu):
        super().configure(opts, gpu)
        for w in (self.pts, self.dens):
            w.blockSignals(True)
        self.pts.setValue(opts.const_points)
        self.dens.setChecked(opts.const_density)
        for w in (self.pts, self.dens):
            w.blockSignals(False)

    def apply_skin(self, skin):
        super().apply_skin(skin)
        c = pg.mkColor(self.trace_color())
        c.setAlpha(160)
        self.scatter.setBrush(pg.mkBrush(c))

    def set_lut(self, lut):
        self.img.setLookupTable(lut)

    def _ui(self):
        self.opts.const_points = self.pts.value()
        self.opts.const_density = self.dens.isChecked()
        self._changed()

    def refresh(self, ctx, spectra):
        ch = _channel(ctx.engine) if ctx.engine is not None else None
        got = D.latest_iq(ctx.scrub, 1) if ch is not None else None
        if ch is None or got is None:
            self.scatter.setData([], [])
            self.img.clear()
            self.msg.setText("Press Start to see the signal." if ch is None
                             else "Needs IQ history: switch it on in the History tab.")
            return
        self.msg.setText("")
        off, bw = ch
        fs = got[2]
        n = self.opts.const_points
        d = max(1, int(fs / max(1.0, 2 * bw)))
        iq, _c, fs = D.latest_iq(ctx.scrub, min(1 << 21, n * d))
        z, _r = D.channel_iq(iq, fs, off, bw, max_out=n)
        if self.opts.const_density:
            self.scatter.setData([], [])
            size = 192 if self.gpu else 128
            self.img.setImage(D.constellation_density(z, size), autoLevels=False, levels=(0, 1))
            return
        self.img.clear()
        r = float(np.percentile(np.abs(z), 99)) if z.size else 1.0
        z = z / (r or 1.0)
        self.scatter.setData(z.real, z.imag)


# ------------------------------------------------------------------------------------------
class PersistenceScope(_Scope):
    kind = "persistence"
    uses_spectra = True

    def __init__(self, area):
        super().__init__(area)
        self.fade = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.fade.setRange(50, 99)
        self.fade.setToolTip("How long traces stay on screen (right = longer)")
        self.smooth = QtWidgets.QCheckBox("Smooth")
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(lambda: self.pers.clear())
        self.head.addWidget(QtWidgets.QLabel("Fade"))
        self.head.addWidget(self.fade, 1)
        self.head.addWidget(self.smooth)
        self.head.addWidget(clear)
        self.plot = _plot()
        self.plot.setLabel("left", "dBFS")
        self.plot.setLabel("bottom", "Frequency (MHz)")
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.getPlotItem().vb.disableAutoRange()   # x follows the main spectrum (linked), y is set
        self.plot.setXLink(area.view.spec)
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self.lay.addWidget(self.plot, 1)
        self.pers = D.Persistence(xp=self._xp())
        self.configure(self.opts, self.gpu)
        self.fade.valueChanged.connect(self._ui)
        self.smooth.toggled.connect(self._ui)

    def _xp(self):
        if self.gpu:
            try:
                from . import accel
                return accel.xp() or np
            except Exception:  # noqa: BLE001
                return np
        return np

    def configure(self, opts, gpu):
        changed = gpu != self.gpu
        super().configure(opts, gpu)
        lim = D.limits(gpu)
        if changed:
            self.pers = D.Persistence(xp=self._xp())
        self.pers.decay = opts.persist_decay
        self.fade.blockSignals(True)
        self.fade.setValue(int(round(opts.persist_decay * 100)))
        self.fade.blockSignals(False)
        self.smooth.blockSignals(True)
        self.smooth.setChecked(opts.smooth and gpu)
        self.smooth.setEnabled(gpu)
        self.smooth.setToolTip("Blur the picture into a smooth glow." if gpu else D.gpu_reason())
        self.smooth.blockSignals(False)
        self._lim = lim
        self.band_changed()

    def _ui(self):
        self.opts.persist_decay = self.fade.value() / 100.0
        self.pers.decay = self.opts.persist_decay
        if self.gpu:
            self.opts.smooth = self.smooth.isChecked()
        self._changed()

    def set_lut(self, lut):
        self.img.setLookupTable(lut)

    def set_levels(self, lo, hi):
        self.pers.lo, self.pers.hi = lo - 10, hi + 10
        self.pers.clear()
        self.plot.setYRange(self.pers.lo, self.pers.hi, padding=0)
        self._place()

    def band_changed(self):
        v = self.area.view
        cols = min(self._lim["persist_cols"], max(64, v.nbins or 1024))
        self.pers.resize(self._lim["persist_rows"], cols)
        self.pers.clear()
        self._place()

    def _place(self):
        v = self.area.view
        lo = (v.center - v.rate / 2) / 1e6
        self.img.setRect(QtCore.QRectF(lo, self.pers.lo, v.rate / 1e6, self.pers.hi - self.pers.lo))

    def refresh(self, ctx, spectra):
        if spectra:
            self.pers.add(spectra)
        self.img.setImage(self.pers.image(smooth=self.gpu and self.opts.smooth), autoLevels=False, levels=(0, 1))
        self._place()


# ------------------------------------------------------------------------------------------
class AudioScope(_Scope):
    kind = "audio"

    def __init__(self, area):
        super().__init__(area)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Spectrum line", "line")
        self.mode.addItem("Spectrogram", "spectrogram")
        self.head.addWidget(self.mode)
        self.head.addStretch(1)
        self.plot = _plot()
        self.plot.setLabel("bottom", "Audio frequency (kHz)")
        self.plot.setMouseEnabled(x=True, y=False)
        self.curve = self.plot.plot(pen=pg.mkPen("#4fc3f7", width=1), fillLevel=-140,
                                    brush=pg.mkBrush(79, 195, 247, 40))
        self.peak = self.plot.plot(pen=pg.mkPen("#ffb74d", width=1))
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self.msg = _msg_item(self.plot)
        self.lay.addWidget(self.plot, 1)
        self._avg = None
        self._pk = None
        self._sg = None
        self.configure(self.opts, self.gpu)
        self.mode.currentIndexChanged.connect(self._ui)

    def configure(self, opts, gpu):
        super().configure(opts, gpu)
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(max(0, self.mode.findData(opts.audio_spec_mode)))
        self.mode.blockSignals(False)
        self._layout_mode()

    def _layout_mode(self):
        sg = self.opts.audio_spec_mode == "spectrogram"
        self.curve.setVisible(not sg)
        self.peak.setVisible(not sg)
        self.img.setVisible(sg)
        self.plot.setLabel("left", "Time" if sg else "dB")
        if not sg:
            self.plot.setYRange(-110, 0, padding=0)

    def apply_skin(self, skin):
        super().apply_skin(skin)
        c = self.trace_color()
        self.curve.setPen(pg.mkPen(c, width=1))
        b = pg.mkColor(c)
        b.setAlpha(40)
        self.curve.setBrush(pg.mkBrush(b))
        self.peak.setPen(pg.mkPen(self.opts.peak_color or skin.peak, width=1))

    def set_lut(self, lut):
        self.img.setLookupTable(lut)

    def _ui(self):
        self.opts.audio_spec_mode = self.mode.currentData()
        self._layout_mode()
        self._changed()

    def refresh(self, ctx, spectra):
        tap = ctx.tap
        a = tap.latest(4096) if tap is not None else np.zeros(0)
        if a.size < 512:
            self.msg.setText("No audio yet: press Start and listen to something.")
            self.msg.setPos(12, -55)
            return
        self.msg.setText("")
        nfft = 4096 if self.gpu else 2048
        f, db = D.audio_spectrum(a, tap.rate, nfft)
        f = f / 1000.0
        if self._avg is None or self._avg.shape != db.shape:
            self._avg, self._pk = db.copy(), db.copy()
        self._avg += 0.5 * (db - self._avg)
        self._pk = np.maximum(self._pk - 0.5, self._avg)
        if self.opts.audio_spec_mode == "spectrogram":
            rows = 200
            if self._sg is None or self._sg.shape[1] != db.size:
                self._sg = np.full((rows, db.size), -120, np.float32)
            self._sg[:-1] = self._sg[1:]
            self._sg[-1] = db
            self.img.setImage(self._sg, autoLevels=False, levels=(-100, -20))
            self.img.setRect(QtCore.QRectF(0, 0, float(f[-1]), rows))
            self.plot.setYRange(0, rows, padding=0)
        else:
            self.curve.setData(f, self._avg)
            self.peak.setData(f, self._pk)
        self.plot.setLimits(xMin=0, xMax=float(f[-1]))


# ------------------------------------------------------------------------------------------
class RidgeWidget(QtWidgets.QWidget):
    """3D waterfall drawn in perspective with QPainter (when OpenGL isn't available):
    the newest spectrum in front, older ones stepping back and up, hidden-line style."""

    def __init__(self):
        super().__init__()
        self.rows: np.ndarray | None = None      # (n, cols) 0..1, oldest first
        self.lut = None
        self.bg = QtGui.QColor("#000000")
        self.setMinimumHeight(120)

    def set_rows(self, rows):
        self.rows = rows
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), self.bg)
        r = self.rows
        if r is None or r.size == 0:
            p.setPen(QtGui.QColor("#b0b0b0"))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "Press Start to see the 3D waterfall.")
            p.end()
            return
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        n, cols = r.shape
        depth_x, depth_y = 0.22 * w, 0.55 * h       # how far the back row moves right / up
        amp = 0.35 * h
        xs = np.linspace(0.04 * w, 0.96 * w - depth_x, cols)
        lut = self.lut
        for i in range(n):                          # back to front
            k = i / max(1, n - 1)                   # 0 = oldest (back), 1 = newest (front)
            back = 1 - k
            x0 = xs + back * depth_x
            base = h - 8 - back * depth_y
            ys = base - r[i] * amp * (0.6 + 0.4 * k)
            poly = QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in zip(x0, ys)])
            poly.append(QtCore.QPointF(float(x0[-1]), base))
            poly.append(QtCore.QPointF(float(x0[0]), base))
            fill = QtGui.QColor(self.bg)
            p.setBrush(fill)
            lvl = 0.3 + 0.7 * k                     # older rows darker along the palette
            if lut is not None:
                c = lut[int(lvl * (len(lut) - 1))]
                col = QtGui.QColor(int(c[0]), int(c[1]), int(c[2]))
            else:
                col = QtGui.QColor("#4fc3f7")
            col.setAlphaF(0.35 + 0.65 * k)
            p.setPen(QtGui.QPen(col, 1.2 if i == n - 1 else 1.0))
            p.drawPolygon(poly)
        p.end()


class Waterfall3DScope(_Scope):
    """The 3D waterfall. On the graphics card (wf3d.py: shaders, millions of triangles, orbit,
    a big pop-out window) when OpenGL works; otherwise the 2.5D drawing above."""
    kind = "3d"
    uses_spectra = True

    def __init__(self, area):
        super().__init__(area)
        self._lut = None
        self._lo, self._hi = -100.0, -40.0
        self.view3d = None
        self.big = None
        self.ridge = None
        self._rows: list[np.ndarray] = []
        self.note = QtWidgets.QLabel("")
        self.note.setStyleSheet("color:#8a96a8;")
        self.note.setWordWrap(True)
        if HAVE_GL:
            try:
                from .wf3d import Waterfall3DView
                self.view3d = Waterfall3DView(self._settings())
                self.view3d.failed.connect(self._gpu_failed)
                self.view3d.big_btn.clicked.connect(self.open_big)
                self.lay.addWidget(self.view3d, 1)
            except Exception as e:  # noqa: BLE001 - no OpenGL context: 2.5D drawing
                self.view3d = None
                self.note.setText(f"3D on the graphics card isn't available ({e}); showing the simple drawing.")
        if self.view3d is None:
            self._use_ridge()
        self.lay.addWidget(self.note)

    @staticmethod
    def _settings():
        try:
            from . import edition
            return edition.settings()
        except Exception:  # noqa: BLE001
            return None

    def _use_ridge(self):
        if self.ridge is not None:
            return
        self.depth = QtWidgets.QSpinBox()
        self.depth.setRange(10, 80)
        self.depth.setSuffix(" rows")
        self.depth.setValue(60)
        self.depth.setToolTip("How many spectra deep the 3D waterfall is")
        self.head.addWidget(QtWidgets.QLabel("3D"))
        self.head.addWidget(self.depth)
        self.head.addStretch(1)
        self.ridge = RidgeWidget()
        self.ridge.lut = self._lut
        if self.skin is not None:
            self.ridge.bg = QtGui.QColor(self.skin.plot_bg)
        self.lay.insertWidget(1, self.ridge, 1)

    def _gpu_failed(self, why: str):
        if self.view3d is not None:
            self.view3d.setVisible(False)
        self.note.setText(f"The graphics card couldn't draw the 3D waterfall ({why}). Showing the simple drawing; "
                          "an up-to-date graphics driver usually fixes this.")
        self._use_ridge()

    def open_big(self):
        from .wf3d import Waterfall3DWindow
        if self.big is None:
            self.big = Waterfall3DWindow(self._settings())
            if self._lut is not None:
                self.big.view.set_lut(self._lut)
            if self.skin is not None:
                self.big.view.set_background(self.skin.plot_bg)
            for r in self.view3d.item.history()[-self.big.view.item.rows:]:   # start with what's on screen
                self.big.view.push(r)
        self.big.show()
        self.big.raise_()
        self.big.activateWindow()

    def _views(self):
        out = []
        if self.view3d is not None and self.ridge is None:      # (the ridge takes over if the card fails)
            out.append(self.view3d)
        if self.big is not None and self.big.isVisible():
            out.append(self.big.view)
        return out

    def set_lut(self, lut):
        self._lut = lut
        if self.ridge is not None:
            self.ridge.lut = lut
        for v in (self.view3d, self.big.view if self.big else None):
            if v is not None:
                v.set_lut(lut)

    def apply_skin(self, skin):
        super().apply_skin(skin)
        if self.ridge is not None:
            self.ridge.bg = QtGui.QColor(skin.plot_bg)
            self.ridge.update()
        for v in (self.view3d, self.big.view if self.big else None):
            if v is not None:
                v.set_background(skin.plot_bg)

    def set_levels(self, lo, hi):
        self._lo, self._hi = lo, hi

    def band_changed(self):
        self._rows = []
        for v in (self.view3d, self.big.view if self.big else None):
            if v is not None:
                v.clear()

    def refresh(self, ctx, spectra):
        if not spectra:
            return
        avg = np.mean(np.asarray(spectra[-4:], np.float32), axis=0)      # one row per refresh: a steady scroll
        z = np.clip((avg - self._lo) / max(1e-6, self._hi - self._lo), 0, 1)
        span = None
        src = getattr(ctx.engine, "source", None) if ctx is not None else None
        fc, fs = getattr(src, "center_freq", None), getattr(src, "sample_rate", None)
        if fc and fs:
            span = (float(fc) - float(fs) / 2, float(fc) + float(fs) / 2)
        for v in self._views():
            v.push(D.pool_bins(z, v.item.cols), span)
        if self.ridge is not None and self.ridge.isVisible():
            row = D.pool_bins(z, 384)
            if self._rows and self._rows[-1].size != row.size:
                self._rows = []
            self._rows.append(row)
            self._rows = self._rows[-self.depth.value():]
            self.ridge.set_rows(np.asarray(self._rows))


SCOPE_CLASSES = {c.kind: c for c in (OscScope, ConstellationScope, PersistenceScope, AudioScope,
                                     Waterfall3DScope)}


# ------------------------------------------------------------------------------------------
class ScopePanel(QtWidgets.QFrame):
    """One scope with a type selector."""
    changed = QtCore.Signal()

    def __init__(self, area: ScopeArea, key: str):
        super().__init__()
        self.area, self.key = area, key
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        row = QtWidgets.QHBoxLayout()
        self.type = QtWidgets.QComboBox()
        self.type.setToolTip("What this scope shows")
        row.addWidget(self.type, 1)
        lay.addLayout(row)
        self.body = QtWidgets.QVBoxLayout()
        lay.addLayout(self.body, 1)
        self.scope: _Scope | None = None
        self.fill_types(area.gpu)
        self.type.currentIndexChanged.connect(self._picked)

    def fill_types(self, gpu: bool):
        self.type.blockSignals(True)
        self.type.clear()
        for k in D.SCOPES:
            self.type.addItem(D.SCOPE_LABELS[k], k)
            if k in D.GPU_ONLY_SCOPES and not gpu:
                it = self.type.model().item(self.type.count() - 1)
                it.setEnabled(False)
                it.setToolTip(D.gpu_reason())
        self.type.setCurrentIndex(max(0, self.type.findData(getattr(self.area.opts, self.key))))
        self.type.blockSignals(False)

    def _picked(self):
        setattr(self.area.opts, self.key, self.type.currentData())
        self.area.rebuild()
        self.changed.emit()

    def set_kind(self, kind: str):
        if self.scope is not None and self.scope.kind == kind:
            return
        if self.scope is not None:
            self.scope.setParent(None)
            self.scope.deleteLater()
            self.scope = None
        cls = SCOPE_CLASSES.get(kind)
        if cls is not None:
            self.scope = cls(self.area)
            self.scope.changed.connect(self.changed)
            self.body.addWidget(self.scope, 1)
            if self.area.skin is not None:
                self.scope.apply_skin(self.area.skin)
            if self.area.lut is not None:
                self.scope.set_lut(self.area.lut)
            self.scope.set_levels(*self.area.view.wf_levels)


class ScopeArea(QtWidgets.QWidget):
    """The (up to two) scope panels on the right of the spectrum / waterfall."""
    optionsChanged = QtCore.Signal()

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.opts = view.opts
        self.gpu = view.gpu
        self.skin = None
        self.lut = None
        self.ctx = _Ctx()
        self._pending: list[np.ndarray] = []
        self.setMinimumWidth(220)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.split)
        self.panels = [ScopePanel(self, "scope1"), ScopePanel(self, "scope2")]
        for p in self.panels:
            p.changed.connect(self.optionsChanged)
            self.split.addWidget(p)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.setVisible(False)

    def attach(self, engine=None, tap=None):
        self.ctx.engine, self.ctx.tap = engine, tap

    def wanted(self) -> bool:
        return self.opts.scope1 != "off" or self.opts.scope2 != "off"

    def configure(self, opts, gpu):
        gpu_changed = gpu != self.gpu
        self.opts, self.gpu = opts, gpu
        if not gpu:
            for k in ("scope1", "scope2"):
                if getattr(opts, k) in D.GPU_ONLY_SCOPES:
                    setattr(opts, k, "off")
        for p in self.panels:
            if gpu_changed or p.type.currentData() != getattr(opts, p.key):
                p.fill_types(gpu)
        self.rebuild()
        for p in self.panels:
            if p.scope is not None:
                p.scope.configure(opts, gpu)

    def rebuild(self):
        o = self.opts
        self.panels[0].set_kind(o.scope1)
        self.panels[1].set_kind(o.scope2)
        # an "Off" panel stays visible (to pick a type) only when the other one is on
        self.panels[0].setVisible(o.scope1 != "off" or o.scope2 == "off")
        self.panels[1].setVisible(o.scope2 != "off" or o.scope1 != "off")
        show = self.wanted()
        was = self.isVisible()
        self.setVisible(show)
        if show and not was:
            sizes = D.parse_sizes(o.scope_split, 2)
            total = max(600, sum(self.view.hsplit.sizes()))
            self.view.hsplit.setSizes(sizes if sizes and sizes[1] > 0 else [int(total * 0.62), int(total * 0.38)])
        self._timer_state()

    def _timer_state(self):
        on = self.wanted() and self.isVisible()
        ms = int(1000 / max(1.0, self.opts.scope_rate))
        if on:
            if not self.timer.isActive() or self.timer.interval() != ms:
                self.timer.start(ms)
        else:
            self.timer.stop()
            self._pending = []

    def showEvent(self, ev):
        super().showEvent(ev)
        self._timer_state()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        self.timer.stop()

    def apply_skin(self, skin):
        self.skin = skin
        for p in self.panels:
            if p.scope is not None:
                p.scope.apply_skin(skin)

    def set_lut(self, lut):
        self.lut = lut
        for p in self.panels:
            if p.scope is not None:
                p.scope.set_lut(lut)

    def set_levels(self, lo, hi):
        for p in self.panels:
            if p.scope is not None:
                p.scope.set_levels(lo, hi)

    def band_changed(self):
        self._pending = []
        for p in self.panels:
            if p.scope is not None:
                p.scope.band_changed()

    def push_spectra(self, spectra):
        if not self.timer.isActive():
            return
        if any(p.scope is not None and p.scope.uses_spectra for p in self.panels):
            self._pending.extend(spectra)
            if len(self._pending) > 64:
                self._pending = self._pending[-64:]

    def _tick(self):
        spectra, self._pending = self._pending, []
        for p in self.panels:
            if p.scope is not None and p.isVisible():
                try:
                    p.scope.refresh(self.ctx, spectra)
                except Exception as e:  # noqa: BLE001 - a scope bug must never stop the app
                    import traceback
                    traceback.print_exc()
                    self.view.window().statusBar().showMessage(f"Scope error: {type(e).__name__}: {e}", 8000) \
                        if hasattr(self.view.window(), "statusBar") else None
