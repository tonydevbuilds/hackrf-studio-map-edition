"""Scanner tab: pick what to scan, watch hits, and scan on a schedule."""
from __future__ import annotations

import csv
import datetime as _dt
import os

from PySide6 import QtCore, QtGui, QtWidgets

from .dsp import MODES
from .scanner import (Channel, Run, ScanSchedule, ScanWindow, Scanner, append_log, channels_from_presets, log_path,
                      when_text)

CUSTOM = "Custom range…"
LOG_FOLDER = "Scanner logs"


class WindowDialog(QtWidgets.QDialog):
    """Add or change one scheduled scan: which days, from when to when, and which group."""

    def __init__(self, parent, groups: list[str], w: ScanWindow | None = None):
        super().__init__(parent)
        self.setWindowTitle("Scheduled scan")
        w = w or ScanWindow(group=groups[0] if groups else "")
        f = QtWidgets.QFormLayout(self)
        self.days = QtWidgets.QComboBox()
        self.days.addItems(["Every day", "One date"])
        self.date = QtWidgets.QDateEdit()
        self.date.setCalendarPopup(True)
        self.date.setDisplayFormat("ddd d MMM yyyy")
        self.date.setDate(QtCore.QDate.fromString(w.date, "yyyy-MM-dd") if w.date else QtCore.QDate.currentDate())
        self.days.setCurrentIndex(1 if w.date else 0)
        self.date.setEnabled(bool(w.date))
        self.days.currentIndexChanged.connect(self._days_changed)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.days)
        row.addWidget(self.date, 1)
        f.addRow("Days", row)
        self.start = QtWidgets.QTimeEdit(QtCore.QTime.fromString(w.start, "HH:mm"))
        self.end = QtWidgets.QTimeEdit(QtCore.QTime.fromString(w.end, "HH:mm"))
        for t in (self.start, self.end):
            t.setDisplayFormat("HH:mm")
        f.addRow("From", self.start)
        f.addRow("To", self.end)
        hint = QtWidgets.QLabel("An end before the start runs past midnight (22:00 to 06:00 is overnight).")
        hint.setStyleSheet("color: gray")
        hint.setWordWrap(True)
        f.addRow(hint)
        self.group = QtWidgets.QComboBox()
        self.group.addItems(groups)
        if w.group and self.group.findText(w.group) < 0:
            self.group.addItem(w.group)            # a group that has gone: keep it visible
        self.group.setCurrentText(w.group)
        f.addRow("Scan", self.group)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(bool(groups or w.group))
        f.addRow(bb)
        self._enabled = w.enabled

    def _days_changed(self, i: int):
        self.date.setEnabled(i == 1)

    def scan_window(self) -> ScanWindow:
        return ScanWindow(start=self.start.time().toString("HH:mm"), end=self.end.time().toString("HH:mm"),
                          group=self.group.currentText(),
                          date=self.date.date().toString("yyyy-MM-dd") if self.days.currentIndex() == 1 else "",
                          enabled=self._enabled)


class ScannerView(QtWidgets.QWidget):
    """Scanner tab. The schedule starts and stops scans through the same Start scanning button
    the user presses: the app takes over the radio for it exactly as it would by hand (it stops
    ADS-B, AIS, drone and other receivers), but never while `radio_busy()` says no (an update
    or a firmware read/write): then it waits and tries again."""
    startRequested = QtCore.Signal(object)       # Scanner
    stopRequested = QtCore.Signal()
    tuneRequested = QtCore.Signal(object)        # Channel
    scheduleNote = QtCore.Signal(str)            # what the schedule just did (for the status bar)

    RETRY_S = 60                                 # a scheduled start that failed is tried again this often

    def __init__(self, groups_provider, settings: QtCore.QSettings, parent=None, log_folder=None,
                 radio_busy=None):
        super().__init__(parent)
        self.groups_provider = groups_provider    # () -> [(name, [Preset])]
        self.settings = settings
        self.log_folder = log_folder              # () -> folder of the daily logs (None: recordings folder)
        self.radio_busy = radio_busy              # () -> why the radio mustn't start now ("" = it may)
        self.clock = _dt.datetime.now             # tests turn the clock
        self.scanner: Scanner | None = None
        self.schedule = ScanSchedule.from_json(settings.value("scan_schedule", "") or "")
        self._run: Run | None = None              # the scheduled run that is on now
        self._sched_scan: Scanner | None = None   # the scan the schedule started (or picked up again)
        self._hand_stop = False                   # Stop scanning pressed during this run: leave it alone
        self._gave_up = False                     # something else took the radio: don't take it back
        self._waiting = ""                        # why the run hasn't started (logged once)
        self._retry_at: _dt.datetime | None = None
        self._pending: list[dict] = []            # hits of the scheduled scan not yet in the log
        self._user_stop = self._ending = self._starting = False
        self._log_error = ""

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        top = QtWidgets.QGroupBox("What to scan")
        g = QtWidgets.QGridLayout(top)
        self.what = QtWidgets.QComboBox()
        self.what.currentIndexChanged.connect(self._what_changed)
        g.addWidget(self.what, 0, 0, 1, 6)
        self.lo = QtWidgets.QDoubleSpinBox()
        self.hi = QtWidgets.QDoubleSpinBox()
        for w in (self.lo, self.hi):
            w.setRange(1.0, 6000.0)
            w.setDecimals(4)
            w.setSuffix(" MHz")
        self.lo.setValue(float(settings.value("scan_lo", 462.5625)))
        self.hi.setValue(float(settings.value("scan_hi", 467.7125)))
        self.step = QtWidgets.QDoubleSpinBox()
        self.step.setRange(1.0, 1000.0)
        self.step.setDecimals(3)
        self.step.setSuffix(" kHz")
        self.step.setValue(float(settings.value("scan_step", 12.5)))
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems([m for m in MODES])
        self.mode.setCurrentText(str(settings.value("scan_mode", "NFM")))
        self.custom_row = [QtWidgets.QLabel("From"), self.lo, QtWidgets.QLabel("to"), self.hi,
                           QtWidgets.QLabel("step"), self.step, QtWidgets.QLabel("mode"), self.mode]
        row = QtWidgets.QHBoxLayout()
        for w in self.custom_row:
            row.addWidget(w)
        row.addStretch(1)
        g.addLayout(row, 1, 0, 1, 6)
        self.info = QtWidgets.QLabel("")
        self.info.setStyleSheet("color: gray")
        g.addWidget(self.info, 2, 0, 1, 6)
        v.addWidget(top)
        v.addWidget(self._build_schedule())

        ctl = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("▶ Start scanning")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        ctl.addWidget(self.run_btn)
        self.hold_btn = QtWidgets.QPushButton("Hold")
        self.hold_btn.setCheckable(True)
        self.hold_btn.setToolTip("Stay on the current channel")
        self.hold_btn.toggled.connect(lambda on: self.scanner and setattr(self.scanner, "hold", on))
        self.skip_btn = QtWidgets.QPushButton("Skip")
        self.skip_btn.setToolTip("Move on now and ignore this channel for 10 seconds")
        self.skip_btn.clicked.connect(lambda: self.scanner and setattr(self.scanner, "skip", True))
        self.lock_btn = QtWidgets.QPushButton("Lock out")
        self.lock_btn.setToolTip("Never stop on this channel again (until the scan is restarted)")
        self.lock_btn.clicked.connect(self._lockout)
        for b in (self.hold_btn, self.skip_btn, self.lock_btn):
            ctl.addWidget(b)
        ctl.addSpacing(16)
        ctl.addWidget(QtWidgets.QLabel("Stop when a channel is"))
        self.thr = QtWidgets.QSpinBox()
        self.thr.setRange(3, 40)
        self.thr.setSuffix(" dB")
        self.thr.setValue(int(settings.value("scan_thr", 10)))
        self.thr.setToolTip("How far above the noise a channel must be to count as busy")
        self.thr.valueChanged.connect(lambda x: self.scanner and setattr(self.scanner, "threshold_db", float(x)))
        ctl.addWidget(self.thr)
        ctl.addWidget(QtWidgets.QLabel("above noise; wait"))
        self.hang = QtWidgets.QDoubleSpinBox()
        self.hang.setRange(0.0, 15.0)
        self.hang.setSingleStep(0.5)
        self.hang.setSuffix(" s")
        self.hang.setValue(float(settings.value("scan_hang", 2.0)))
        self.hang.setToolTip("How long to stay after the channel goes quiet (for replies)")
        self.hang.valueChanged.connect(lambda x: self.scanner and setattr(self.scanner, "hang_s", float(x)))
        ctl.addWidget(self.hang)
        ctl.addWidget(QtWidgets.QLabel("after it goes quiet"))
        ctl.addStretch(1)
        v.addLayout(ctl)

        self.status = QtWidgets.QLabel("Not scanning")
        f = self.status.font()
        f.setPointSize(f.pointSize() + 3)
        f.setBold(True)
        self.status.setFont(f)
        v.addWidget(self.status)

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Activity log (double-click to listen):"))
        bar.addStretch(1)
        exp = QtWidgets.QPushButton("Export CSV…")
        exp.clicked.connect(self._export)
        clr = QtWidgets.QPushButton("Clear")
        clr.clicked.connect(lambda: self.table.setRowCount(0))
        bar.addWidget(exp)
        bar.addWidget(clr)
        v.addLayout(bar)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Time", "MHz", "Channel", "Mode", "Strength (dB)", "Seconds"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(self._row_activated)
        v.addWidget(self.table, 1)
        self.reload_groups()

    # ------------------------------------------------------------------
    def reload_groups(self):
        cur = self.what.currentText()
        self.what.blockSignals(True)
        self.what.clear()
        for name, presets in self.groups_provider():
            n = len(channels_from_presets(presets))
            if n:
                self.what.addItem(f"{name} ({n} channels)", name)
        self.what.addItem(CUSTOM, None)
        i = self.what.findText(cur)
        saved = self.settings.value("scan_what", "")
        if i < 0 and saved:
            i = self.what.findData(saved)
        self.what.setCurrentIndex(max(0, i))
        self.what.blockSignals(False)
        self._what_changed()
        if hasattr(self, "sched_table"):
            self._fill_schedule()                  # mark windows whose group has gone

    def _what_changed(self, _i=None):
        custom = self.what.currentData() is None
        for w in self.custom_row:
            w.setVisible(custom)
        chans = self.channels()
        text = f"{len(chans)} channels" + (
            f", {chans[0].freq / 1e6:.4f} to {chans[-1].freq / 1e6:.4f} MHz" if chans else "")
        if chans and chans[-1].freq - chans[0].freq > 1.5e6:
            text += ".  A higher sample rate checks more of them at once."
        self.info.setText(text)

    def channels(self) -> list[Channel]:
        name = self.what.currentData()
        if name is None:
            lo, hi = self.lo.value() * 1e6, self.hi.value() * 1e6
            step = self.step.value() * 1e3
            if hi < lo:
                lo, hi = hi, lo
            n = min(20000, int(round((hi - lo) / step)) + 1)
            mode = self.mode.currentText()
            bw = min(MODES[mode][1], step)
            return [Channel(lo + i * step, mode, bw, f"{(lo + i * step) / 1e6:.4f}") for i in range(n)]
        for gname, presets in self.groups_provider():
            if gname == name:
                return sorted(channels_from_presets(presets), key=lambda c: c.freq)
        return []

    def select(self, name: str | None, lo=None, hi=None, step=None, mode=None):
        """Pick a group (or a custom range) from outside, e.g. a right-click."""
        if name is not None:
            i = self.what.findData(name)
            if i >= 0:
                self.what.setCurrentIndex(i)
                return
        self.what.setCurrentIndex(self.what.count() - 1)
        if lo is not None:
            self.lo.setValue(lo / 1e6)
            self.hi.setValue(hi / 1e6)
            self.step.setValue(step / 1e3)
            if mode in MODES:
                self.mode.setCurrentText(mode)
        self._what_changed()

    def _toggled(self, on: bool):
        if not on:
            self._user_stop = True
            try:
                self.stopRequested.emit()
            finally:
                self._user_stop = False
            return
        chans = self.channels()
        if not chans:
            self.set_running(None)
            return
        for k, val in (("scan_lo", self.lo.value()), ("scan_hi", self.hi.value()), ("scan_step", self.step.value()),
                       ("scan_mode", self.mode.currentText()), ("scan_thr", self.thr.value()),
                       ("scan_hang", self.hang.value()), ("scan_what", self.what.currentData() or "")):
            self.settings.setValue(k, val)
        label = self.what.currentText() if self.what.currentData() else \
            f"{self.lo.value():.4f}–{self.hi.value():.4f} MHz"
        sc = Scanner(chans, label, float(self.thr.value()), float(self.hang.value()))
        self.startRequested.emit(sc)

    def set_running(self, sc: Scanner | None):
        old = self.scanner
        if old is not None and old is not sc:
            self.refresh()                         # its last hits: into the table (and the log)
        self.scanner = sc
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(sc is not None)
        self.run_btn.setText("■ Stop scanning" if sc else "▶ Start scanning")
        self.run_btn.blockSignals(False)
        self.hold_btn.setChecked(False)
        if sc is None:
            self.status.setText("Not scanning")
        if old is not None and old is not sc and old is self._sched_scan:
            self._scheduled_scan_ended(sc)
        if sc is not None and sc is not self._sched_scan:
            self._maybe_adopt(sc)
        self._show_schedule()

    def _lockout(self):
        sc = self.scanner
        if sc and sc.current:
            sc.lockout.add(sc.current.freq)
            sc.skip = True

    def refresh(self):
        sc = self.scanner
        if sc is None:
            return
        for hit in sc.take_new_hits():
            if sc is self._sched_scan:
                self._pending.append(hit)
            r = self.table.rowCount()
            self.table.insertRow(r)
            ts = _dt.datetime.fromtimestamp(hit["time"]).strftime("%H:%M:%S")
            vals = [ts, f"{hit['freq'] / 1e6:.4f}", hit["name"], hit["mode"], f"{hit['snr']:.0f}", ""]
            for c, val in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(val))
            self.table.item(r, 0).setData(QtCore.Qt.UserRole, hit)
            self.table.scrollToBottom()
        # update the duration of the latest hits
        for r in range(max(0, self.table.rowCount() - 5), self.table.rowCount()):
            hit = self.table.item(r, 0).data(QtCore.Qt.UserRole)
            if isinstance(hit, dict):
                self.table.item(r, 5).setText(f"{hit['duration']:.0f}")
        if self._pending:
            self._flush_log()
        st = sc.status()
        c = st["current"]
        if st["state"] == "listening" and c is not None:
            extra = " (hold)" if sc.hold else ""
            self.status.setText(f"🔊 {c.name}  {c.freq / 1e6:.4f} MHz {c.mode}  +{st['snr']:.0f} dB{extra}")
        else:
            where = f", tuning {st['window'] + 1} of {st['windows']}" if st["windows"] > 1 else ""
            self.status.setText(f"Scanning {sc.label}{where}  (pass {st['sweeps'] + 1})")

    def _row_activated(self, row, _col):
        hit = self.table.item(row, 0).data(QtCore.Qt.UserRole)
        if isinstance(hit, dict):
            self.tuneRequested.emit(Channel(hit["freq"], hit["mode"], 0.0, hit["name"]))

    def _export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export scanner log", "scanner_log.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([self.table.horizontalHeaderItem(c).text() for c in range(self.table.columnCount())])
            for r in range(self.table.rowCount()):
                w.writerow([self.table.item(r, c).text() for c in range(self.table.columnCount())])

    # ---- schedule ------------------------------------------------------------------
    def _build_schedule(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Scan on a schedule")
        box.setCheckable(True)
        box.setChecked(self.schedule.enabled)
        box.setToolTip("Scan a group at set times, every day or on one date, for example overnight while\n"
                       "you're away. Every hit goes into a daily log in the recordings folder\n"
                       f"({LOG_FOLDER}\\scan-YYYY-MM-DD.csv) so you can read it later.\n"
                       "Untick to pause the whole schedule.")
        box.toggled.connect(self._schedule_switched)
        self.sched_box = box
        lay = QtWidgets.QGridLayout(box)
        self.sched_table = QtWidgets.QTableWidget(0, 3)
        self.sched_table.setHorizontalHeaderLabels(["On", "When", "Scan"])
        self.sched_table.verticalHeader().setVisible(False)
        self.sched_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.sched_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        h = self.sched_table.horizontalHeader()
        h.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        h.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        h.setStretchLastSection(True)
        self.sched_table.setMaximumHeight(110)
        self.sched_table.itemChanged.connect(self._sched_item_changed)
        self.sched_table.cellDoubleClicked.connect(self._sched_double_clicked)
        lay.addWidget(self.sched_table, 0, 0, 3, 1)
        add = QtWidgets.QPushButton("Add…")
        add.setToolTip("Scan a group at set times")
        add.clicked.connect(self._add_window)
        edit = QtWidgets.QPushButton("Change…")
        edit.clicked.connect(self._edit_current)
        rm = QtWidgets.QPushButton("Remove")
        rm.clicked.connect(self._remove_current)
        logs = QtWidgets.QPushButton("Open logs")
        logs.setToolTip("Open the folder with the daily scanner logs")
        logs.clicked.connect(self._open_logs)
        self.sched_logs_btn = logs
        col = QtWidgets.QVBoxLayout()
        for b in (add, edit, rm, logs):
            col.addWidget(b)
        col.addStretch(1)
        lay.addLayout(col, 0, 1, 3, 1)
        self.sched_next = QtWidgets.QLabel("")
        self.sched_next.setWordWrap(True)
        self.sched_last = QtWidgets.QLabel("")
        self.sched_last.setStyleSheet("color: gray")
        self.sched_last.setWordWrap(True)
        lay.addWidget(self.sched_next, 3, 0, 1, 2)
        lay.addWidget(self.sched_last, 4, 0, 1, 2)
        lay.setColumnStretch(0, 1)
        self._sched_timer = QtCore.QTimer(self)
        self._sched_timer.timeout.connect(self.schedule_tick)
        self._sched_timer.start(5000)
        QtCore.QTimer.singleShot(3000, self.schedule_tick)     # after start-up (FM radio, settings)
        return box

    def group_names(self) -> list[str]:
        return [self.what.itemData(i) for i in range(self.what.count()) if self.what.itemData(i)]

    def _fill_schedule(self):
        t = self.sched_table
        t.blockSignals(True)
        t.setRowCount(len(self.schedule.windows))
        for r, w in enumerate(self.schedule.windows):
            on = QtWidgets.QTableWidgetItem()
            on.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsSelectable)
            on.setCheckState(QtCore.Qt.Checked if w.enabled else QtCore.Qt.Unchecked)
            t.setItem(r, 0, on)
            t.setItem(r, 1, QtWidgets.QTableWidgetItem(w.when_text()))
            g = QtWidgets.QTableWidgetItem(w.group)
            if w.group not in self.group_names():
                g.setText(f"{w.group} (not in the frequency list)")
                g.setForeground(QtGui.QColor("#ff8a80"))
            t.setItem(r, 2, g)
        t.blockSignals(False)
        self._show_schedule()

    def _save_schedule(self):
        self.settings.setValue("scan_schedule", self.schedule.to_json())
        self._fill_schedule()
        self.schedule_tick()

    def add_window(self, w: ScanWindow):
        self.schedule.windows.append(w)
        self._save_schedule()

    def set_window(self, i: int, w: ScanWindow):
        if 0 <= i < len(self.schedule.windows):
            self.schedule.windows[i] = w
            self._save_schedule()

    def remove_window(self, i: int):
        if 0 <= i < len(self.schedule.windows):
            del self.schedule.windows[i]
            self._save_schedule()

    def _add_window(self):
        d = WindowDialog(self, self.group_names())
        if d.exec() == QtWidgets.QDialog.Accepted:
            self.add_window(d.scan_window())

    def _sched_double_clicked(self, row: int, _col: int):
        self._edit_window(row)

    def _edit_current(self):
        self._edit_window(self.sched_table.currentRow())

    def _remove_current(self):
        self.remove_window(self.sched_table.currentRow())

    def _edit_window(self, i: int):
        if 0 <= i < len(self.schedule.windows):
            d = WindowDialog(self, self.group_names(), self.schedule.windows[i])
            if d.exec() == QtWidgets.QDialog.Accepted:
                self.set_window(i, d.scan_window())

    def _sched_item_changed(self, it: QtWidgets.QTableWidgetItem):
        r = it.row()
        if it.column() == 0 and 0 <= r < len(self.schedule.windows):
            self.schedule.windows[r].enabled = it.checkState() == QtCore.Qt.Checked
            self.settings.setValue("scan_schedule", self.schedule.to_json())
            self.schedule_tick()

    def _schedule_switched(self, on: bool):
        self.sched_logs_btn.setEnabled(True)       # the logs can be read while the schedule is paused
        self.schedule.enabled = on
        self.settings.setValue("scan_schedule", self.schedule.to_json())
        self.schedule_tick()

    def logs_dir(self) -> str:
        if self.log_folder is not None:
            return self.log_folder()
        rec = (str(self.settings.value("rec_dir", "") or "")
               or os.path.join(os.path.expanduser("~"), "HackRF Recordings"))
        return os.path.join(rec, LOG_FOLDER)

    def _open_logs(self):
        d = self.logs_dir()
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    # the timer -----------------------------------------------------------------------
    def schedule_tick(self, now: _dt.datetime | None = None):
        """Start or stop the scheduled scan if a window has begun or ended (every 5 s)."""
        now = now or self.clock()
        run = self.schedule.active(now)
        if run != self._run:
            prev, self._run = self._run, run
            self._hand_stop = self._gave_up = False
            self._waiting, self._retry_at = "", None
            if prev is not None:
                self._end_scheduled(prev)
        if run is not None and self._sched_scan is None and not (self._hand_stop or self._gave_up):
            if self._retry_at is None or now >= self._retry_at:
                self._start_scheduled(run, now)
        self._show_schedule(now)

    def _start_scheduled(self, run: Run, now: _dt.datetime):
        g = run.window.group
        busy = self.radio_busy() if self.radio_busy is not None else ""
        if busy:
            if self._waiting != busy:                # logged once; tried again every tick
                self._waiting = busy
                self.note(f"Waiting to scan {g}: {busy}. It starts when that's done.")
            return
        i = self.what.findData(g)
        if i < 0:
            self._gave_up = True
            self.note(f"Skipped the {run.window.start} scan of {g}: it isn't in the frequency list "
                      "(or has no channels the scanner can use).")
            return
        if self.scanner is not None:                 # a scan started by hand: the schedule takes over
            self._ending = True
            try:
                self.stopRequested.emit()
            finally:
                self._ending = False
        self.what.setCurrentIndex(i)
        # nobody may be there to close a pop-up: collect what would have shown (as the start-up FM does)
        mb = QtWidgets.QMessageBox
        saved = mb.warning, mb.critical, mb.information
        errors: list[str] = []

        def quiet(_parent, title, text, *_a, **_k):
            errors.append(f"{title}: {text}")
            return mb.Ok
        mb.warning = mb.critical = mb.information = quiet
        self._starting = True
        try:
            self.run_btn.setChecked(True)            # the same path as pressing Start scanning
        finally:
            mb.warning, mb.critical, mb.information = saved
            self._starting = False
        if self._sched_scan is None:
            why = (errors[0] if errors else "the radio didn't start").replace("\n", " ")
            if why != self._waiting:
                self._waiting = why
                self.note(f"Couldn't start the scheduled scan of {g}: {why} Trying again every minute.")
            self._retry_at = now + _dt.timedelta(seconds=self.RETRY_S)
            if self.scanner is None:
                self.set_running(None)

    def _end_scheduled(self, prev: Run):
        sc = self._sched_scan
        if sc is None:
            return
        self._ending = True
        try:
            if self.scanner is sc:
                self.stopRequested.emit()
                if self.scanner is sc:             # nobody stopped it (not connected to the app)
                    self.set_running(None)
            if self._sched_scan is sc:
                self._flush_log(everything=True)
                self._sched_scan = None
        finally:
            self._ending = False
        self.note(f"The scheduled scan of {prev.window.group} ended ({prev.window.when_text()}).")

    def _maybe_adopt(self, sc: Scanner):
        """A scan just started: it's the schedule's if a run is on and it scans that run's group."""
        run = self._run
        if run is None or self._hand_stop or self.what.currentData() != run.window.group:
            return
        again = not self._starting
        self._sched_scan = sc
        self._gave_up, self._waiting, self._retry_at = False, "", None
        self.note(("Scanning " if not again else "Scanning again: ") +
                  f"{run.window.group} on schedule until {run.end:%H:%M}. Hits go to the daily log "
                  f"({os.path.basename(log_path(self.logs_dir(), self.clock().date()))}, a new file each day).")

    def _scheduled_scan_ended(self, new: Scanner | None):
        self._flush_log(everything=True)
        self._sched_scan = None
        if self._ending or self._run is None:
            return
        g = self._run.window.group
        if self._user_stop:
            self._hand_stop = True
            self.note(f"Scheduled scan of {g} stopped by hand: the schedule leaves it until the next window.")
        else:
            self._gave_up = True
            self.note(f"Scheduled scan of {g} stopped early: something else took the radio, or it was reset.")

    # the log ---------------------------------------------------------------------------
    def note(self, text: str):
        """Something the schedule did: shown in the tab, the status bar and the daily log."""
        now = self.clock()
        self.sched_last.setText(f"{now:%H:%M}  {text}")
        self.scheduleNote.emit(text)
        self._write_log([{"time": now.timestamp(), "note": text}])

    def _flush_log(self, everything: bool = False):
        sc = self._sched_scan
        done = [h for h in self._pending if everything or sc is None or not sc.hit_open(h)]
        if not done:
            return
        ids = {id(h) for h in done}
        self._pending = [h for h in self._pending if id(h) not in ids]
        self._write_log(done)

    def _write_log(self, rows: list[dict]):
        try:
            append_log(self.logs_dir(), rows)
            self._log_error = ""
        except OSError as e:
            msg = f"Couldn't write the scanner log in {self.logs_dir()}: {e}"
            if msg != self._log_error:
                self._log_error = msg
                self.sched_last.setText(msg)
                self.scheduleNote.emit(msg)

    def _show_schedule(self, now: _dt.datetime | None = None):
        if not hasattr(self, "sched_next"):
            return
        now = now or self.clock()
        sch = self.schedule
        if not sch.windows:
            self.sched_next.setText("Nothing scheduled. Press Add… to scan a group at set times, "
                                    "for example overnight.")
            return
        if not sch.enabled:
            self.sched_next.setText("Schedule paused (tick the heading to turn it back on).")
            return
        parts = []
        run = self._run
        if run is not None:
            ev = sch.next_event(now)
            until = ev[0] if ev else run.end
            state = ("scanning" if self._sched_scan is not None else
                     "stopped by hand" if self._hand_stop else
                     "something else has the radio" if self._gave_up else
                     f"waiting ({self._waiting})" if self._waiting else "starting")
            parts.append(f"<b>On now:</b> {run.window.group} until {when_text(until, now)} ({state}).")
        nxt = sch.next_start(now)
        if nxt is not None:
            parts.append(f"<b>Next scheduled scan:</b> {when_text(nxt.start, now)} to {nxt.end:%H:%M}, "
                         f"{nxt.window.group}.")
        elif run is None:
            parts.append("No scheduled scan in the next week.")
        self.sched_next.setText(" ".join(parts))
