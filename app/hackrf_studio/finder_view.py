"""Drone signal finder: sweep the drone bands, show what's there, and track one
signal's strength (hot/cold) to find it with a directional antenna."""
from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .dronefinder import (FINDER_BANDS, SimFinderSweep, accumulator_for, analyze,
                          finder_args)
from .survey import find_hackrf_sweep, stop_process

BIN_CHOICES = [("250 kHz", 250_000), ("500 kHz", 500_000), ("1 MHz", 1_000_000)]
KIND_COLOR = {"analog": "#a5d6a7", "digital": "#90caf9", "control": "#ffcc80", "wifi": "#b39ddb", "other": ""}
TRACK_BW = [("Auto (from the signal)", 0.0), ("20 MHz (video links)", 20e6), ("10 MHz", 10e6),
            ("2 MHz", 2e6), ("500 kHz (control links, peak)", 0.5e6)]


class FinderView(QtWidgets.QWidget):
    deviceNeeded = QtCore.Signal()                 # stop the radio so hackrf_sweep can use the HackRF
    watchRequested = QtCore.Signal(float)          # Hz: show this analog video channel
    trackRequested = QtCore.Signal(float, float, bool)   # Hz, bandwidth Hz, tone
    trackStopRequested = QtCore.Signal()
    toneChanged = QtCore.Signal(bool)
    peakResetRequested = QtCore.Signal()

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.proc: QtCore.QProcess | None = None
        self.sim: SimFinderSweep | None = None
        self.acc = None
        self.simulate = False
        self.rows: list[dict] = []
        self.tracking = False
        self._buf = b""
        self._err = b""                            # the end of hackrf_sweep's messages, for errors
        self._dirty = False
        self._started = 0.0
        self._retried = False
        self._keys: list[str] = []

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        bar = QtWidgets.QHBoxLayout()
        self.band_chk = {}
        saved = str(settings.value("finder_bands", ",".join(k for k, *_ in FINDER_BANDS))).split(",")
        for k, label, lo, hi in FINDER_BANDS:
            c = QtWidgets.QCheckBox(label)
            c.setToolTip(f"{lo}-{hi} MHz")
            c.setChecked(k in saved)
            self.band_chk[k] = c
            bar.addWidget(c)
        bar.addSpacing(8)
        bar.addWidget(QtWidgets.QLabel("Resolution"))
        self.bin = QtWidgets.QComboBox()
        for name, hz in BIN_CHOICES:
            self.bin.addItem(name, hz)
        bar.addWidget(self.bin)
        bar.addWidget(QtWidgets.QLabel("LNA"))
        self.lna = QtWidgets.QSpinBox()
        self.lna.setRange(0, 40)
        self.lna.setSingleStep(8)
        self.lna.setSuffix(" dB")
        self.lna.setValue(int(settings.value("finder_lna", 32)))
        bar.addWidget(self.lna)
        bar.addWidget(QtWidgets.QLabel("VGA"))
        self.vga = QtWidgets.QSpinBox()
        self.vga.setRange(0, 62)
        self.vga.setSingleStep(2)
        self.vga.setSuffix(" dB")
        self.vga.setValue(int(settings.value("finder_vga", 24)))
        bar.addWidget(self.vga)
        self.amp = QtWidgets.QCheckBox("Amp")
        self.amp.setChecked(str(settings.value("finder_amp", "false")).lower() == "true")
        bar.addWidget(self.amp)
        self.run_btn = QtWidgets.QPushButton("▶ Start finder")
        self.run_btn.setCheckable(True)
        self.run_btn.setToolTip("Sweeps the selected drone bands again and again with hackrf_sweep\n"
                                "(the normal radio view pauses while it runs).")
        self.run_btn.toggled.connect(lambda on: self.start() if on else self.stop())
        bar.addWidget(self.run_btn)
        reset = QtWidgets.QPushButton("Reset")
        reset.setToolTip("Forget the max-hold and the averages")
        reset.clicked.connect(self._reset)
        bar.addWidget(reset)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        v.addLayout(bar)

        # per-band strength
        grid = QtWidgets.QGridLayout()
        self.bars = {}
        for r, (k, label, lo, hi) in enumerate(FINDER_BANDS):
            name = QtWidgets.QLabel(f"<b>{label}</b>")
            bar_w = QtWidgets.QProgressBar()
            bar_w.setRange(0, 50)
            bar_w.setFormat("%v dB")
            bar_w.setMinimumWidth(200)
            bar_w.setMaximumWidth(260)
            txt = QtWidgets.QLabel("")
            txt.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            grid.addWidget(name, r, 0)
            grid.addWidget(bar_w, r, 1)
            grid.addWidget(txt, r, 2)
            self.bars[k] = (bar_w, txt)
        grid.setColumnStretch(2, 1)
        v.addLayout(grid)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        plot_box = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(plot_box)
        pv.setContentsMargins(0, 0, 0, 0)
        zrow = QtWidgets.QHBoxLayout()
        zrow.addWidget(QtWidgets.QLabel("Show"))
        self.zoom = QtWidgets.QComboBox()
        for k, label, lo, hi in FINDER_BANDS:
            self.zoom.addItem(label, (lo, hi))
        self.zoom.setCurrentIndex(len(FINDER_BANDS) - 1)
        self.zoom.currentIndexChanged.connect(self._zoom)
        zrow.addWidget(self.zoom)
        zrow.addStretch(1)
        pv.addLayout(zrow)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setLabel("left", "Level", units="dB")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.addLegend(offset=(-10, 10))
        self.c_peak = self.plot.plot(pen=pg.mkPen("#ffb74d", width=1), name="Max hold")
        self.c_avg = self.plot.plot(pen=pg.mkPen("#4fc3f7", width=1), name="Average")
        pv.addWidget(self.plot)
        split.addWidget(plot_box)

        lower = QtWidgets.QWidget()
        lh = QtWidgets.QHBoxLayout(lower)
        lh.setContentsMargins(0, 0, 0, 0)
        tv = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["MHz", "Band", "Width", "Above noise", "On air", "Best guess"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._act(r))
        self.table.itemSelectionChanged.connect(self._sel_changed)
        self.table.setToolTip("Double-click: watch analog video, or track the signal's strength.")
        tv.addWidget(self.table, 1)
        brow = QtWidgets.QHBoxLayout()
        self.watch_btn = QtWidgets.QPushButton("📹 Watch video")
        self.watch_btn.setEnabled(False)
        self.watch_btn.clicked.connect(lambda: self._act(self.table.currentRow(), "watch"))
        self.track_btn = QtWidgets.QPushButton("🎯 Track strength")
        self.track_btn.setEnabled(False)
        self.track_btn.setToolTip("Holds the HackRF on this signal and shows a big strength meter:\n"
                                  "turn a directional antenna (or walk) until it peaks.")
        self.track_btn.clicked.connect(lambda: self._act(self.table.currentRow(), "track"))
        brow.addWidget(self.watch_btn)
        brow.addWidget(self.track_btn)
        brow.addStretch(1)
        note = QtWidgets.QLabel("Guesses come from the spectrum only. Digital video links are encrypted "
                                "and are never decoded.")
        note.setStyleSheet("color: #9e9e9e")
        brow.addWidget(note)
        tv.addLayout(brow)
        lh.addLayout(tv, 3)

        # track panel
        self.track_box = QtWidgets.QGroupBox("Strength tracker")
        tb = QtWidgets.QVBoxLayout(self.track_box)
        frow = QtWidgets.QHBoxLayout()
        self.track_mhz = QtWidgets.QDoubleSpinBox()
        self.track_mhz.setRange(1.0, 6000.0)
        self.track_mhz.setDecimals(3)
        self.track_mhz.setSuffix(" MHz")
        self.track_mhz.setValue(float(settings.value("track_mhz", 5800.0)))
        self.track_bw = QtWidgets.QComboBox()
        for name, hz in TRACK_BW:
            self.track_bw.addItem(name, hz)
        frow.addWidget(self.track_mhz)
        frow.addWidget(self.track_bw)
        tb.addLayout(frow)
        self.meter = QtWidgets.QProgressBar()
        self.meter.setRange(0, 50)
        self.meter.setFormat("%v dB over noise")
        self.meter.setMinimumHeight(54)
        self.meter.setStyleSheet("QProgressBar { font: bold 18px; text-align: center; }"
                                 "QProgressBar::chunk { background: #66bb6a; }")
        tb.addWidget(self.meter)
        self.track_lbl = QtWidgets.QLabel("")
        tb.addWidget(self.track_lbl)
        self.spark = pg.PlotWidget()
        self.spark.setMaximumHeight(110)
        self.spark.hideAxis("bottom")
        self.spark.setLabel("left", "dB")
        self.spark.getAxis("left").enableAutoSIPrefix(False)
        self.spark_curve = self.spark.plot(pen=pg.mkPen("#66bb6a", width=2))
        tb.addWidget(self.spark)
        trow = QtWidgets.QHBoxLayout()
        self.track_go = QtWidgets.QPushButton("🎯 Track")
        self.track_go.setCheckable(True)
        self.track_go.toggled.connect(self._track_toggled)
        self.tone = QtWidgets.QCheckBox("Tone (pitch rises with strength)")
        self.tone.toggled.connect(self.toneChanged.emit)
        self.peak_btn = QtWidgets.QPushButton("Reset peak")
        self.peak_btn.clicked.connect(self.peakResetRequested.emit)
        trow.addWidget(self.track_go)
        trow.addWidget(self.peak_btn)
        tb.addLayout(trow)
        tb.addWidget(self.tone)
        tb.addStretch(1)
        lh.addWidget(self.track_box, 2)
        split.addWidget(lower)
        split.setSizes([300, 320])
        v.addWidget(split, 1)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)

    # ---- sweeping -------------------------------------------------------------------
    def selected_bands(self) -> list[str]:
        return [k for k, c in self.band_chk.items() if c.isChecked()]

    def is_running(self) -> bool:
        return self.proc is not None or self.sim is not None

    def _set_btn(self, on: bool):
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop finder" if on else "▶ Start finder")
        self.run_btn.blockSignals(False)

    def _reset(self):
        if self.acc is not None:
            self.acc = accumulator_for(self._keys, self.acc.bin)
            self.rows = []
            self.table.setRowCount(0)

    def start(self, retry: bool = False):
        self._retried = retry
        keys = self.selected_bands()
        if not keys:
            QtWidgets.QMessageBox.information(self, "Signal finder", "Pick at least one band.")
            self._set_btn(False)
            return
        if self.tracking:
            self.track_go.setChecked(False)
        self.settings.setValue("finder_bands", ",".join(keys))
        self.settings.setValue("finder_lna", self.lna.value())
        self.settings.setValue("finder_vga", self.vga.value())
        self.settings.setValue("finder_amp", self.amp.isChecked())
        self._keys = keys
        bin_hz = self.bin.currentData()
        self.acc = accumulator_for(keys, bin_hz)
        self._buf = self._err = b""
        self.rows = []
        self.table.setRowCount(0)
        self._started = time.monotonic()
        self.deviceNeeded.emit()
        if self.simulate:
            self.sim = SimFinderSweep(keys, bin_hz)
        else:
            exe = find_hackrf_sweep()
            if not exe:
                QtWidgets.QMessageBox.warning(self, "Signal finder", "hackrf_sweep was not found. It comes with "
                                              "the HackRF tools (it's included in the Windows download).")
                self._set_btn(False)
                return
            self.proc = QtCore.QProcess(self)
            self.proc.readyReadStandardOutput.connect(self._read)
            self.proc.readyReadStandardError.connect(self._read_err)
            self.proc.finished.connect(self._finished)
            self.proc.start(exe, finder_args(keys, bin_hz, self.lna.value(), self.vga.value(), self.amp.isChecked()))
            if not self.proc.waitForStarted(3000):
                QtWidgets.QMessageBox.warning(self, "Signal finder",
                                              f"Couldn't start hackrf_sweep:\n{self.proc.errorString()}")
                self.proc.deleteLater()
                self.proc = None
                self._set_btn(False)
                return
        self._zoom()
        self.timer.start(150)
        self._set_btn(True)
        self.stat.setText("Sweeping…")

    def stop(self):
        self.timer.stop()
        if self.proc is not None:
            p, self.proc = self.proc, None
            p.finished.disconnect(self._finished)
            stop_process(p)
        self.sim = None
        self._set_btn(False)
        if self.acc is not None and self.acc.sweeps:
            self.stat.setText(f"Stopped after {self.acc.sweeps} sweeps")

    def _finished(self, code, _status):
        if self.proc is not None:
            self._read_err()
            self.proc.deleteLater()
        err = self._err.decode(errors="replace").strip()
        self.proc = None
        self.timer.stop()
        if code != 0 and not self._retried and time.monotonic() - self._started < 3.0:
            # Windows can take a moment to hand the HackRF over after the radio closed it:
            # hackrf_sweep then fails at once ("busy" / not found). Try once more.
            QtCore.QTimer.singleShot(1500, self, lambda: self.run_btn.isChecked() and not self.is_running()
                                     and self.start(retry=True))
            return
        self._set_btn(False)
        if code != 0:
            msg = "\n".join(err.splitlines()[-3:]) or f"exit code {code}"
            QtWidgets.QMessageBox.warning(self, "Signal finder stopped", f"hackrf_sweep stopped:\n{msg}\n\n"
                                          "Is the HackRF plugged in and not used by another program?")

    def _read_err(self):
        # hackrf_sweep reports progress on stderr every second: keep only the end of it
        if self.proc is not None:
            self._err = (self._err + bytes(self.proc.readAllStandardError()))[-2000:]

    def _read(self):
        if self.proc is None or self.acc is None:
            return
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for ln in lines:
            self.acc.feed_line(ln.decode(errors="replace"))
        self._dirty = True

    def _tick(self):
        if self.sim is not None and self.acc is not None:
            span = sum(self.sim.parts[i].f_hi - self.sim.parts[i].f_lo for i in range(len(self.sim.parts)))
            for ln in self.sim.lines(max(5, int(span / 5e6 / 6))):
                self.acc.feed_line(ln)
            self._dirty = True
        if self._dirty:
            self._dirty = False
            self._redraw()

    def _zoom(self, *_):
        lo, hi = self.zoom.currentData()
        self.plot.setXRange(lo * 1e6, hi * 1e6, padding=0)

    def _redraw(self):
        a = self.acc
        if a is None:
            return
        f = a.freqs()
        step = max(1, a.n // 8000)
        self.c_avg.setData(f[::step], a.avg[::step], connect="finite")
        self.c_peak.setData(f[::step], a.peak[::step], connect="finite")
        el = time.monotonic() - self._started
        per = f", {el / a.sweeps:.1f} s per sweep" if a.sweeps else ""
        self.stat.setText(f"{a.sweeps} sweeps{per}" + ("  (simulated)" if self.sim is not None else ""))
        if a.sweeps >= 1:
            self.rows, summary = analyze(a, self._keys)
            self._fill(summary)

    def _fill(self, summary: dict):
        for k, (bar_w, txt) in self.bars.items():
            s = summary.get(k)
            if s is None:
                bar_w.setValue(0)
                txt.setText("(not swept)")
                continue
            bar_w.setValue(int(max(0, min(50, s["above"]))))
            if s["freq"] is None:
                txt.setText("nothing above the noise")
            else:
                txt.setText(f"{s['freq'] / 1e6:.1f} MHz: {s['text']}")
        sel = self.table.currentRow()
        sel_f = self.rows_at(sel)
        rows = self.rows[:60]
        self.table.setRowCount(len(rows))
        for r, p in enumerate(rows):
            w = p["width"]
            on_air = "always" if p["steady_db"] <= 6 else "bursts"
            vals = [f"{p['freq'] / 1e6:.2f}", dict((k, lab) for k, lab, *_ in FINDER_BANDS).get(p["band_key"], ""),
                    f"{w / 1e6:.1f} MHz" if w >= 1e6 else f"{w / 1e3:.0f} kHz", f"{p['above']:.0f} dB", on_air,
                    p["guess"]]
            color = KIND_COLOR.get(p["kind"], "")
            for c, val in enumerate(vals):
                it = self.table.item(r, c)
                if it is None:
                    it = QtWidgets.QTableWidgetItem()
                    self.table.setItem(r, c, it)
                it.setText(val)
                it.setForeground(QtGui.QBrush(QtGui.QColor(color)) if color else QtGui.QBrush())
            self.table.item(r, 0).setData(QtCore.Qt.UserRole, r)
        if sel_f is not None:
            for r, p in enumerate(rows):
                if abs(p["freq"] - sel_f) < 2e6:
                    self.table.selectRow(r)
                    break
        self._sel_changed()

    def rows_at(self, r: int):
        if 0 <= r < len(self.rows):
            return self.rows[r]["freq"]
        return None

    def _sel_changed(self):
        r = self.table.currentRow()
        ok = 0 <= r < len(self.rows)
        self.watch_btn.setEnabled(ok and self.rows[r]["kind"] == "analog")
        self.track_btn.setEnabled(ok)

    def _act(self, r: int, what: str | None = None):
        if not 0 <= r < len(self.rows):
            return
        p = self.rows[r]
        if what is None:
            what = "watch" if p["kind"] == "analog" else "track"
        if what == "watch":
            self.stop()
            self.watchRequested.emit(p["freq"])
            return
        self.track_mhz.setValue(p["freq"] / 1e6)
        bw = 20e6 if p["width"] >= 8e6 else (10e6 if p["width"] >= 2.5e6 else 0.5e6)
        i = self.track_bw.findData(bw)
        self.track_bw.setCurrentIndex(i if i >= 0 else 0)
        if self.track_go.isChecked():
            self.track_go.setChecked(False)
        self.track_go.setChecked(True)

    # ---- tracking ---------------------------------------------------------------------
    def _track_bw(self) -> float:
        bw = self.track_bw.currentData()
        if bw:
            return bw
        hz = self.track_mhz.value() * 1e6
        for p in self.rows:
            if abs(p["freq"] - hz) < max(p["width"] / 2, 1e6):
                return 20e6 if p["width"] >= 8e6 else (10e6 if p["width"] >= 2.5e6 else 0.5e6)
        return 10e6

    def _track_toggled(self, on: bool):
        if on:
            self.stop()
            self.tracking = True
            self.settings.setValue("track_mhz", self.track_mhz.value())
            self.track_go.setText("■ Stop tracking")
            self.trackRequested.emit(self.track_mhz.value() * 1e6, self._track_bw(), self.tone.isChecked())
        else:
            self.tracking = False
            self.track_go.setText("🎯 Track")
            self.trackStopRequested.emit()

    def set_tracking(self, on: bool):
        """The main window stopped (or started) tracking."""
        self.track_go.blockSignals(True)
        self.track_go.setChecked(on)
        self.track_go.setText("■ Stop tracking" if on else "🎯 Track")
        self.track_go.blockSignals(False)
        self.tracking = on
        if not on:
            self.meter.setValue(0)

    def show_track(self, snap: dict):
        above = snap["above"]
        ref = snap.get("ref", "noise")
        if ref == "noise":
            self.meter.setRange(0, 50)
            self.meter.setFormat("%v dB over noise")
            self.meter.setValue(int(max(0, min(50, round(above)))))
            hot = max(0.0, min(1.0, above / 35.0))
        else:   # wide signal: absolute level (-90 dBFS = empty bar, -10 dBFS = full)
            self.meter.setRange(0, 80)
            self.meter.setFormat(f"{snap['level']:.0f} dBFS")
            self.meter.setValue(int(max(0, min(80, round(above)))))
            hot = max(0.0, min(1.0, (above - 20) / 50.0))
        col = QtGui.QColor.fromHsvF(0.33 * (1 - hot), 0.8, 0.85).name()
        self.meter.setStyleSheet("QProgressBar { font: bold 18px; text-align: center; }"
                                 f"QProgressBar::chunk {{ background: {col}; }}")
        self.track_lbl.setText(f"{snap['freq'] / 1e6:.3f} MHz, {snap['bw'] / 1e6:g} MHz wide: "
                               f"{snap['level']:.1f} dBFS (peak {snap['peak']:.1f}, "
                               + (f"noise {snap['floor']:.1f})" if ref == "noise" else "higher = closer)"))
        h = snap["history"]
        if h:
            fl = snap["floor"]
            self.spark_curve.setData(np.asarray(h[-300:]) - fl)
