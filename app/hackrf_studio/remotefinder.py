"""Remote frequency finder (a page of the Sensors tab): hold a remote near the antenna, press its
button, and see which frequency it uses.

hackrf_sweep sweeps 300-930 MHz several times a second.  The first sweeps learn what is on the air
anyway; after that only what stands well above it counts.  Receive only: the finder shows a
frequency and hands it to the sensor receiver, which names the type of remote.
"""
from __future__ import annotations

import time

import numpy as np
from PySide6 import QtCore, QtWidgets

from .survey import SimSweep, SweepAccumulator, find_hackrf_sweep, stop_process, sweep_args

RANGE_MHZ = (300, 930)
BIN_HZ = 100_000
LEARN_SWEEPS = 12               # sweeps that learn the background
MIN_RISE_DB = 14.0
COMMON = [(300.0, "older US garage doors"), (303.875, "US ceiling fans and gates"),
          (310.0, "US garage doors and gates"), (314.95, "US car keys and garage doors"),
          (315.0, "US car keys, garage doors and tyre sensors"), (318.0, "US gates and alarms"),
          (345.0, "US alarm sensors"), (390.0, "US garage doors"), (418.0, "gates and industrial remotes"),
          (433.92, "remotes, doorbells and sensors"), (434.42, "European car keys and gates"),
          (868.35, "European gates, blinds and alarms"), (902.3, "US alarms and new remotes"),
          (915.0, "US outlets, new remotes and smart meters")]


def likely_use(hz: float) -> str:
    mhz = hz / 1e6
    f, text = min(COMMON, key=lambda c: abs(c[0] - mhz))
    if abs(f - mhz) <= 0.6:
        return text
    return "US 915 MHz license-free band" if 902 <= mhz <= 928 else ""


class PressDetector:
    """Learns the background, then reports what appears above it."""

    def __init__(self, lo_mhz: int = RANGE_MHZ[0], hi_mhz: int = RANGE_MHZ[1], bin_hz: float = BIN_HZ):
        self.acc = SweepAccumulator(lo_mhz * 1e6, hi_mhz * 1e6, bin_hz)
        self.background = np.full(self.acc.n, np.nan)
        self.sum_db = np.full(self.acc.n, -np.inf)
        self.seen = np.zeros(self.acc.n, np.int32)
        self.hits: list[dict] = []

    @property
    def learning(self) -> bool:
        return self.acc.sweeps < LEARN_SWEEPS

    def forget(self) -> None:
        self.__init__(self.acc.f_lo / 1e6, self.acc.f_hi / 1e6, self.acc.bin)

    def feed_line(self, line: str) -> None:
        if not self.acc.feed_line(line):
            return
        live = self.acc.live                        # one whole sweep
        if self.acc.sweeps < LEARN_SWEEPS:
            self.background = np.fmax(self.background, live)
            return
        floor = float(np.nanmedian(self.acc.avg))
        base = np.fmax(self.background, floor + 3.0)
        # neighbouring bins too: a strong carrier wanders by a bin between sweeps
        base = np.fmax(base, np.fmax(np.roll(base, 1), np.roll(base, -1)))
        rise = np.where(np.isfinite(live), live - base, -np.inf)
        new = rise >= MIN_RISE_DB
        if new.sum() > 0.2 * new.size:              # everything jumped: the gain or the antenna changed
            return
        self.seen[new] += 1
        self.sum_db = np.where(new, np.maximum(self.sum_db, rise), self.sum_db)
        if new.any():
            self.hits = self._collect()

    def _collect(self) -> list[dict]:
        f = self.acc.freqs()
        left = self.sum_db.copy()
        out = []
        while len(out) < 8:
            i = int(np.argmax(left))
            if not np.isfinite(left[i]):
                break
            k = slice(max(0, i - 5), i + 6)         # 0.5 MHz either side is the same transmitter
            w = np.where(np.isfinite(left[k]), 10 ** (np.minimum(left[k], 60) / 10), 0.0)
            out.append({"freq": float((f[k] * w).sum() / w.sum()), "above": float(left[i]),
                        "seen": int(self.seen[k].max())})
            left[k] = -np.inf
        best = out[0]["above"]
        # a strong remote also shows up weakly elsewhere (mixing in the receiver)
        return [h for h in out if h["above"] > best - 25]


class RemoteFinderView(QtWidgets.QWidget):
    deviceNeeded = QtCore.Signal()              # stop the radio so hackrf_sweep can use the HackRF
    nameRequested = QtCore.Signal(float)        # Hz: run the sensor receiver there

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.simulate = False
        self.proc: QtCore.QProcess | None = None
        self.sim: SimSweep | None = None
        self.det: PressDetector | None = None
        self._buf = self._err = b""
        self._started = 0.0

        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "<b>Which frequency does my remote use?</b> Press Start, wait until it says <i>Press the remote</i>, "
            "then hold the button about a foot from the antenna. Works from 300 to 930 MHz. Receive only.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        bar = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("▶ Start finding")
        self.run_btn.setCheckable(True)
        self.run_btn.setToolTip("Sweeps 300-930 MHz again and again (the normal radio view pauses while it runs).")
        self.run_btn.toggled.connect(lambda on: self.start() if on else self.stop())
        bar.addWidget(self.run_btn)
        self.again_btn = QtWidgets.QPushButton("Learn the background again")
        self.again_btn.setToolTip("Use this after moving the antenna, or to try another remote.")
        self.again_btn.clicked.connect(self._again)
        bar.addWidget(self.again_btn)
        self.name_btn = QtWidgets.QPushButton("Name this remote")
        self.name_btn.setToolTip("Listens on the selected frequency with the sensor receiver and names the type\n"
                                 "of remote. Its code is never shown or kept.")
        self.name_btn.clicked.connect(self._name)
        self.name_btn.setEnabled(False)
        bar.addWidget(self.name_btn)
        bar.addStretch(1)
        v.addLayout(bar)
        self.big = QtWidgets.QLabel("")
        self.big.setAlignment(QtCore.Qt.AlignCenter)
        self.big.setStyleSheet("font-size: 30px; font-weight: bold; padding: 18px")
        self.big.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(self.big)
        self.stat = QtWidgets.QLabel("Not running")
        self.stat.setAlignment(QtCore.Qt.AlignCenter)
        v.addWidget(self.stat)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Frequency", "Over the background", "Sweeps", "Often used for"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda *_: self._name())
        v.addWidget(self.table, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)

    # ---- run ---------------------------------------------------------------------
    def is_running(self) -> bool:
        return self.proc is not None or self.sim is not None

    def _set_btn(self, on: bool):
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop finding" if on else "▶ Start finding")
        self.run_btn.blockSignals(False)

    def start(self, retry: bool = False):
        self.det = PressDetector()
        self._buf = self._err = b""
        self._started = time.monotonic()
        self.table.setRowCount(0)
        self.name_btn.setEnabled(False)
        self.deviceNeeded.emit()
        if self.simulate:
            self.sim = SimSweep(*RANGE_MHZ, BIN_HZ)
        else:
            exe = find_hackrf_sweep()
            if not exe:
                self._fail("hackrf_sweep was not found. It comes with the HackRF tools (it's included in the "
                           "Windows download).")
                return
            self.proc = QtCore.QProcess(self)
            self.proc.readyReadStandardOutput.connect(self._read)
            self.proc.readyReadStandardError.connect(self._read_err)
            self.proc.finished.connect(lambda code, _s: self._finished(code, retry))
            self.proc.start(exe, sweep_args(*RANGE_MHZ, BIN_HZ, 24, 20, False, False))
            if not self.proc.waitForStarted(3000):
                err = self.proc.errorString()
                self.proc.deleteLater()
                self.proc = None
                self._fail(f"Couldn't start hackrf_sweep: {err}")
                return
        self.timer.start(100)
        self._set_btn(True)
        self._show()

    def stop(self):
        self.timer.stop()
        if self.proc is not None:
            p, self.proc = self.proc, None
            p.finished.disconnect()
            stop_process(p)
        self.sim = None
        self._set_btn(False)
        self.stat.setText("Stopped")

    def _fail(self, text: str):
        self.timer.stop()
        self._set_btn(False)
        self.big.setText("")
        self.stat.setText(text)

    def _finished(self, code: int, retried: bool):
        if self.proc is None:
            return
        self._read_err()
        self.proc.deleteLater()
        self.proc = None
        self.timer.stop()
        if code != 0 and not retried and time.monotonic() - self._started < 3.0:
            # Windows can take a moment to hand the HackRF over after the radio closed it
            QtCore.QTimer.singleShot(1500, self, lambda: self.run_btn.isChecked() and not self.is_running()
                                     and self.start(retry=True))
            return
        tail = " ".join(self._err.decode(errors="replace").strip().splitlines()[-2:]) or f"exit code {code}"
        self._fail(f"The sweep stopped ({tail}). Is the HackRF plugged in and not used by another program?")

    def _read_err(self):
        if self.proc is not None:
            self._err = (self._err + bytes(self.proc.readAllStandardError()))[-2000:]

    def _read(self):
        if self.proc is None or self.det is None:
            return
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for ln in lines:
            self.det.feed_line(ln.decode(errors="replace"))

    def _tick(self):
        if self.sim is not None and self.det is not None:
            for ln in self.sim.lines(130):
                self.det.feed_line(ln)
        self._show()

    def _again(self):
        if self.det is not None:
            self.det.forget()
        self.table.setRowCount(0)
        self.name_btn.setEnabled(False)
        self._show()

    def _show(self):
        d = self.det
        if d is None:
            return
        if d.learning:
            self.big.setText("Don't press yet…")
            self.stat.setText("Learning what is on the air anyway")
            return
        self.stat.setText(f"{d.acc.sweeps} sweeps" + ("  (simulated)" if self.sim is not None else ""))
        if not d.hits:
            self.big.setText("Press the remote")
            return
        self.big.setText(f"{d.hits[0]['freq'] / 1e6:.2f} MHz")
        row = max(0, self.table.currentRow())
        self.table.setRowCount(len(d.hits))
        for r, h in enumerate(d.hits):
            for c, text in enumerate((f"{h['freq'] / 1e6:.2f} MHz", f"+{h['above']:.0f} dB", str(h["seen"]),
                                      likely_use(h["freq"]))):
                it = QtWidgets.QTableWidgetItem(text)
                it.setData(QtCore.Qt.UserRole, h["freq"])
                self.table.setItem(r, c, it)
        self.table.setCurrentCell(min(row, len(d.hits) - 1), 0)
        self.name_btn.setEnabled(True)

    def _name(self):
        it = self.table.item(max(0, self.table.currentRow()), 0)
        if it is None:
            return
        hz = float(it.data(QtCore.Qt.UserRole))
        self.stop()
        self.nameRequested.emit(hz)
