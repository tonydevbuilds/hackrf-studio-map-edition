"""Band survey tab: hackrf_sweep over a wide range, with a peaks table."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .catalog import find_nearest
from .survey import SimSweep, SweepAccumulator, find_hackrf_sweep, stop_process, sweep_args

BIN_CHOICES = [("100 kHz", 100_000), ("250 kHz", 250_000), ("500 kHz", 500_000), ("1 MHz", 1_000_000)]
QUICK = [("Everything (1 MHz to 6 GHz)", 1, 6000), ("FM broadcast (88-108)", 88, 108),
         ("VHF (30-300)", 30, 300), ("UHF (300-1000)", 300, 1000), ("Cellular bands (600-2700)", 600, 2700),
         ("Wi-Fi / ISM 2.4 GHz", 2400, 2500), ("Wi-Fi 5 GHz", 5100, 5900)]
WF_ROWS = 150
WF_COLS = 3000


class SurveyView(QtWidgets.QWidget):
    tuneRequested = QtCore.Signal(float)        # Hz
    deviceNeeded = QtCore.Signal()              # stop the radio so hackrf_sweep can open the HackRF

    def __init__(self, presets_provider, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.presets_provider = presets_provider    # () -> list of catalog Presets, for naming peaks
        self.settings = settings
        self.proc: QtCore.QProcess | None = None
        self.sim: SimSweep | None = None
        self.acc: SweepAccumulator | None = None
        self.simulate = False
        self._buf = b""
        self._err = b""                         # the end of hackrf_sweep's messages, for errors
        self._dirty = False
        self._wf = None
        self._wf_due = False                    # a sweep finished since the last waterfall row
        self._table_at = 0.0
        self._started = 0.0
        self._retried = False

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        bar = QtWidgets.QHBoxLayout()
        self.quick = QtWidgets.QComboBox()
        for name, lo, hi in QUICK:
            self.quick.addItem(name, (lo, hi))
        self.quick.addItem("Custom…", None)
        self.quick.currentIndexChanged.connect(self._quick)
        bar.addWidget(self.quick)
        self.f_lo = QtWidgets.QSpinBox()
        self.f_lo.setRange(1, 5999)
        self.f_lo.setSuffix(" MHz")
        self.f_lo.setValue(int(settings.value("survey_lo", 1)))
        self.f_hi = QtWidgets.QSpinBox()
        self.f_hi.setRange(2, 6000)
        self.f_hi.setSuffix(" MHz")
        self.f_hi.setValue(int(settings.value("survey_hi", 6000)))
        bar.addWidget(QtWidgets.QLabel("from"))
        bar.addWidget(self.f_lo)
        bar.addWidget(QtWidgets.QLabel("to"))
        bar.addWidget(self.f_hi)
        bar.addSpacing(10)
        bar.addWidget(QtWidgets.QLabel("Resolution"))
        self.bin = QtWidgets.QComboBox()
        for name, hz in BIN_CHOICES:
            self.bin.addItem(name, hz)
        self.bin.setCurrentIndex(1)
        bar.addWidget(self.bin)
        bar.addSpacing(10)
        bar.addWidget(QtWidgets.QLabel("LNA"))
        self.lna = QtWidgets.QSpinBox()
        self.lna.setRange(0, 40)
        self.lna.setSingleStep(8)
        self.lna.setValue(int(settings.value("survey_lna", 32)))
        self.lna.setSuffix(" dB")
        bar.addWidget(self.lna)
        bar.addWidget(QtWidgets.QLabel("VGA"))
        self.vga = QtWidgets.QSpinBox()
        self.vga.setRange(0, 62)
        self.vga.setSingleStep(2)
        self.vga.setValue(int(settings.value("survey_vga", 20)))
        self.vga.setSuffix(" dB")
        bar.addWidget(self.vga)
        self.amp = QtWidgets.QCheckBox("Amp")
        self.amp.setToolTip("The HackRF's 14 dB RF amplifier. Leave off near strong transmitters.")
        bar.addWidget(self.amp)
        bar.addSpacing(10)
        self.run_btn = QtWidgets.QPushButton("▶ Start survey")
        self.run_btn.setCheckable(True)
        self.run_btn.setToolTip("Sweeps the range again and again with hackrf_sweep.\n"
                                "The normal radio view stops while the survey runs.")
        self.run_btn.toggled.connect(self._toggled)
        bar.addWidget(self.run_btn)
        reset = QtWidgets.QPushButton("Reset max")
        reset.clicked.connect(lambda: self.acc and (self.acc.reset_peaks(), self._redraw()))
        bar.addWidget(reset)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        v.addLayout(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.setLabel("left", "Level", units="dB")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.addLegend(offset=(-10, 10))
        self.c_peak = self.plot.plot(pen=pg.mkPen("#ffb74d", width=1), name="Max hold")
        self.c_avg = self.plot.plot(pen=pg.mkPen("#4fc3f7", width=1), name="Average")
        self.c_live = self.plot.plot(pen=pg.mkPen((180, 255, 180, 120), width=1), name="Latest sweep")
        self.plot.scene().sigMouseClicked.connect(self._plot_clicked)
        split.addWidget(self.plot)

        self.wf = pg.PlotWidget()
        self.wf.hideAxis("left")
        self.wf.hideAxis("bottom")
        self.wf.setXLink(self.plot)
        self.img = pg.ImageItem()
        self.img.setColorMap(pg.colormap.get("inferno"))
        self.wf.addItem(self.img)
        self.wf.invertY(True)
        split.addWidget(self.wf)

        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["MHz", "Level (dB)", "Above noise (dB)", "Width", "Band",
                                              "Probably (from the frequency list)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(self._row_activated)
        self.table.setToolTip("Double-click a signal to stop the survey and listen to it.")
        split.addWidget(self.table)
        split.setSizes([360, 160, 220])
        v.addWidget(split)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._quick_sync()

    # ------------------------------------------------------------------
    def _quick(self, i):
        r = self.quick.itemData(i)
        if r:
            self.f_lo.setValue(r[0])
            self.f_hi.setValue(r[1])

    def _quick_sync(self):
        for i in range(self.quick.count()):
            r = self.quick.itemData(i)
            if r and r == (self.f_lo.value(), self.f_hi.value()):
                self.quick.setCurrentIndex(i)
                return
        self.quick.setCurrentIndex(self.quick.count() - 1)

    def set_range(self, lo_mhz: int, hi_mhz: int):
        self.f_lo.setValue(lo_mhz)
        self.f_hi.setValue(hi_mhz)
        self._quick_sync()

    def is_running(self) -> bool:
        return self.proc is not None or self.sim is not None

    def _toggled(self, on: bool):
        if on:
            self.start()
        else:
            self.stop()

    def start(self, retry: bool = False):
        self._retried = retry
        lo, hi = self.f_lo.value(), self.f_hi.value()
        if hi <= lo:
            hi = lo + 1
            self.f_hi.setValue(hi)
        for k, w in (("survey_lo", lo), ("survey_hi", hi), ("survey_lna", self.lna.value()),
                     ("survey_vga", self.vga.value())):
            self.settings.setValue(k, w)
        bin_hz = self.bin.currentData()
        self.acc = SweepAccumulator(lo * 1e6, hi * 1e6, bin_hz)
        self._wf = np.full((WF_ROWS, min(WF_COLS, self.acc.n)), np.nan, np.float32)
        self._buf = self._err = b""
        self._wf_due = False
        self._table_at = 0.0
        self.table.setRowCount(0)
        self._started = QtCore.QDateTime.currentMSecsSinceEpoch() / 1000.0
        self.deviceNeeded.emit()        # the app frees the HackRF (and says whether it's simulated)
        if self.simulate:
            self.sim = SimSweep(lo, hi, bin_hz)
        else:
            exe = find_hackrf_sweep()
            if not exe:
                QtWidgets.QMessageBox.warning(
                    self, "Band survey", "hackrf_sweep was not found. It comes with the HackRF tools "
                    "(it's included in the Windows download of HackRF Studio).")
                self._set_btn(False)
                return
            self.proc = QtCore.QProcess(self)
            self.proc.readyReadStandardOutput.connect(self._read)
            self.proc.readyReadStandardError.connect(self._read_err)
            self.proc.finished.connect(self._finished)
            args = sweep_args(lo, hi, bin_hz, self.lna.value(), self.vga.value(), self.amp.isChecked(), False)
            self.proc.start(exe, args)
            if not self.proc.waitForStarted(3000):
                QtWidgets.QMessageBox.warning(self, "Band survey", f"Couldn't start hackrf_sweep:\n{self.proc.errorString()}")
                self.proc.deleteLater()
                self.proc = None
                self._set_btn(False)
                return
        self.plot.setXRange(lo * 1e6, hi * 1e6, padding=0)
        self.img.setRect(QtCore.QRectF(lo * 1e6, 0, (hi - lo) * 1e6, WF_ROWS))
        self.timer.start(100)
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

    def _set_btn(self, on: bool):
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop survey" if on else "▶ Start survey")
        self.run_btn.blockSignals(False)

    def _finished(self, code, _status):
        if self.proc is not None:
            self._read_err()
            self.proc.deleteLater()
        err = self._err.decode(errors="replace").strip()
        self.proc = None
        self.timer.stop()
        if code != 0 and not self._retried and QtCore.QDateTime.currentMSecsSinceEpoch() / 1000.0 - self._started < 3.0:
            # Windows can take a moment to hand the HackRF over after the radio closed it:
            # hackrf_sweep then fails at once ("busy" / not found). Try once more.
            QtCore.QTimer.singleShot(1500, self, lambda: self.run_btn.isChecked() and not self.is_running()
                                     and self.start(retry=True))
            return
        self._set_btn(False)
        if code != 0:
            last = err.splitlines()[-3:] if err else []
            msg = "\n".join(last) or f"exit code {code}"
            if "busy" in msg.lower() or "-1000" in msg or "not found" in msg.lower():
                msg += "\n\nIs the HackRF plugged in and not used by another program?"
            QtWidgets.QMessageBox.warning(self, "Band survey stopped", f"hackrf_sweep stopped:\n{msg}")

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
            if self.acc.feed_line(ln.decode(errors="replace")):
                self._wf_due = True
        self._dirty = True

    def _tick(self):
        if self.sim is not None and self.acc is not None:
            n = max(5, int(self.acc.n * self.acc.bin / 5e6 / 10))      # about a sweep a second
            for ln in self.sim.lines(n):
                if self.acc.feed_line(ln):
                    self._wf_due = True
            self._dirty = True
        # a narrow range sweeps hundreds of times a second on a real HackRF: one waterfall
        # row per tick is all the screen can show anyway
        if self._wf_due:
            self._wf_due = False
            self._push_wf()
        if self._dirty:
            self._dirty = False
            self._redraw()

    def _push_wf(self):
        a = self.acc
        if a is None or self._wf is None:
            return
        cols = self._wf.shape[1]
        live = np.where(np.isnan(a.live), np.nanmin(a.live) if np.isfinite(a.live).any() else -100, a.live)
        k = a.n // cols
        row = live[:k * cols].reshape(cols, k).max(axis=1) if k > 1 else np.interp(
            np.linspace(0, a.n - 1, cols), np.arange(a.n), live)
        self._wf = np.roll(self._wf, 1, axis=0)
        self._wf[0] = row
        lv = np.nanpercentile(self._wf, [5, 99.7]) if np.isfinite(self._wf).any() else (-90, -30)
        self.img.setImage(np.nan_to_num(self._wf, nan=float(lv[0])), autoLevels=False,
                          levels=(float(lv[0]), float(lv[1]) + 3))

    def _redraw(self):
        a = self.acc
        if a is None:
            return
        f = a.freqs()
        step = max(1, a.n // 6000)
        self.c_live.setData(f[::step], np.nan_to_num(a.live, nan=-120)[::step])
        self.c_avg.setData(f[::step], np.nan_to_num(a.avg, nan=-120)[::step])
        self.c_peak.setData(f[::step], np.nan_to_num(a.peak, nan=-120)[::step])
        el = QtCore.QDateTime.currentMSecsSinceEpoch() / 1000.0 - self._started
        per = f", {el / a.sweeps:.1f} s per sweep" if a.sweeps else ""
        self.stat.setText(f"{a.sweeps} sweeps{per}" + ("  (simulated)" if self.sim is not None else ""))
        now = QtCore.QDateTime.currentMSecsSinceEpoch() / 1000.0
        if a.sweeps and (a.sweeps <= 2 or now - self._table_at >= 2.0):
            self._table_at = now
            self._fill_table()

    def _fill_table(self):
        a = self.acc
        peaks = a.peaks(min_above_db=8.0, count=60)
        presets = self.presets_provider()
        self.table.setRowCount(len(peaks))
        for r, p in enumerate(peaks):
            near = find_nearest(presets, p["freq"], max(a.bin * 0.75, 12_500))
            likely = f"{near.name} ({near.category})" if near else ""
            w = p["width"]
            vals = [f"{p['freq'] / 1e6:.3f}", f"{p['level']:.1f}", f"{p['above']:.1f}",
                    f"{w / 1e6:.2f} MHz" if w >= 1e6 else f"{w / 1e3:.0f} kHz", p["band"], likely]
            for c, val in enumerate(vals):
                it = self.table.item(r, c)
                if it is None:
                    it = QtWidgets.QTableWidgetItem()
                    self.table.setItem(r, c, it)
                it.setText(val)
            self.table.item(r, 0).setData(QtCore.Qt.UserRole, near.freq if near else p["freq"])

    def _row_activated(self, row, _col):
        it = self.table.item(row, 0)
        if it is not None:
            self.stop()
            self.tuneRequested.emit(float(it.data(QtCore.Qt.UserRole)))

    def _plot_clicked(self, ev):
        if ev.double():
            pos = self.plot.plotItem.vb.mapSceneToView(ev.scenePos())
            self.stop()
            self.tuneRequested.emit(float(pos.x()))
