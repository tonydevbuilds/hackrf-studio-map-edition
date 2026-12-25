"""Railroad & vehicles tab.  Receive only.

Three sub-tabs, each a panel in the house pattern (startRequested / stopRequested
signals, set_running(bool), refresh(stats)), so the app wires each one to its own
receiver on engine.extra:

* EotPanel      - End-of-Train / Head-of-Train telemetry (decoders.eot.EotReceiver,
                  plan_tuning(kinds)); startRequested(list of "EOT"/"HOT").
* ChannelsPanel - AAR railroad channels and the defect detector recorder
                  (railroad.DefectDetectorRecorder, railroad.plan_tuning);
                  startRequested({"channels": [AAR numbers], "folder", "squelch_db",
                  "monitor"}); squelchChanged(float) while it runs.
* ActivityPanel - PTC, toll-tag and key-fob activity (decoders.activity.ActivityMonitor,
                  activity.plan_tuning(kind, wide)); startRequested({"kind", "wide"}).
                  Only the fact that something transmitted is shown, never content.
"""
from __future__ import annotations

import csv
import datetime as _dt
import os
import time

from PySide6 import QtCore, QtGui, QtWidgets

from . import railroad as R
from .decoders import activity as A
from .decoders import eot as E

INTRO = ("<b>Railroad &amp; vehicles</b>: train End-of-Train telemetry, railroad radio channels with a "
         "defect-detector recorder, and activity of PTC, toll-tag and key-fob transmitters. Receive only.")

EOT_HELP = ("The device on the last car of a freight train (EOT) reports its brake-pipe pressure, whether "
            "the train is moving, the marker light and its battery about once a minute and whenever "
            "something changes, on <b>457.9375 MHz</b>; the locomotive's HOT unit sends status requests and "
            "emergency-brake commands on <b>452.9375 MHz</b>. Both at once need 8 Msps; one alone 2 Msps. "
            "Antenna: about <b>16 cm</b> (quarter wave at 458 MHz), near a line with freight traffic.")
CHAN_HELP = ("Railroads talk on 91 channels from 160.215 to 161.565 MHz (AAR 07-97). Wayside "
             "<b>defect detectors</b> announce what they measured when a train passes; each transmission on "
             "the ticked channels is saved as a WAV clip (and a line in <i>railroad_clips.csv</i>) in the "
             "folder below. Ticking every channel needs 4 Msps; a few neighbouring ones fit in 2 Msps. "
             "Antenna: about <b>46 cm</b>.")
ACT_HELP = ("These monitors only show <b>that</b> something transmitted: when, on which frequency, how long "
            "and how strong. Nothing is decoded: no PTC messages, no toll-tag IDs, and no key-fob codes "
            "(they are never demodulated, stored or shown, and nothing is captured for replay). "
            "Any short burst on 315/433.92 MHz counts as a fob press - weather sensors and tyre sensors look "
            "the same here (the Sensors tab can tell them apart).")

EOT_UNIT_COLS = ["Type", "Unit", "Brake pipe (psi)", "Motion", "Marker light", "Battery", "Arm status",
                 "Emergency", "Last seen", "Count", "SNR (dB)"]
EOT_LOG_COLS = ["Time", "Type", "Unit", "Brake pipe (psi)", "Motion", "Marker light", "Battery", "Arm status",
                "Command / emergency", "Bits fixed", "SNR (dB)", "Raw"]
CLIP_COLS = ["Time", "Channel", "MHz", "Length (s)", "Level (dBFS)", "SNR (dB)", "File"]
ACT_CH_COLS = ["Channel", "Events", "Bursts", "Airtime (ms)", "Last seen", "Last (dBFS)", "Peak (dBFS)"]
ACT_LOG_COLS = ["Time", "What", "Frequency (MHz)", "Length (ms)", "Bursts", "Signal (dBFS)", "SNR (dB)"]
MAX_ROWS = 3000

ACT_CHOICES = [("PTC (ITCM 220-222 MHz, 4 Msps)", "ptc", False),
               ("Toll tags 909.5-918.5 MHz (10 Msps)", "toll", False),
               ("Toll tags 906-924 MHz (20 Msps)", "toll", True),
               ("Key fobs 315 MHz (2 Msps)", "fob315", False),
               ("Key fobs 433.92 MHz (2 Msps)", "fob433", False)]


def _ts(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _dts(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _ago(t, now: float) -> str:
    if t is None:
        return ""
    d = max(0, int(now - float(t)))
    rel = f"{d} s ago" if d < 60 else (f"{d // 60} min ago" if d < 3600 else f"{d // 3600} h {d % 3600 // 60} min ago")
    return f"{_ts(t)} ({rel})"


def _yn(v, yes="Yes", no="No") -> str:
    if v is None:
        return ""
    return yes if v else no


class _NumItem(QtWidgets.QTableWidgetItem):
    def __lt__(self, other):
        a = self.data(QtCore.Qt.UserRole)
        b = other.data(QtCore.Qt.UserRole)
        if a is None:
            return False
        if b is None:
            return True
        try:
            return float(a) < float(b)
        except (TypeError, ValueError):
            return str(a) < str(b)


def _item(text, value=None) -> QtWidgets.QTableWidgetItem:
    it = _NumItem("" if text is None else str(text))
    it.setData(QtCore.Qt.UserRole, value if value is not None else (text if text not in ("", None) else None))
    return it


def _table(cols, sortable=True) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.setWordWrap(False)
    t.setSortingEnabled(sortable)
    return t


def _fill(t: QtWidgets.QTableWidget, rows: list[list]):
    sort_col = t.horizontalHeader().sortIndicatorSection()
    sort_ord = t.horizontalHeader().sortIndicatorOrder()
    sorting = t.isSortingEnabled()
    t.setSortingEnabled(False)
    t.setRowCount(len(rows))
    for r, cells in enumerate(rows):
        for c, it in enumerate(cells):
            t.setItem(r, c, it if isinstance(it, QtWidgets.QTableWidgetItem) else _item(it))
    t.setSortingEnabled(sorting)
    if sorting and sort_col >= 0:
        t.sortItems(sort_col, sort_ord)


def _prepend(t: QtWidgets.QTableWidget, rows: list[list]):
    """Insert rows on top (oldest first in `rows`, so the newest ends on top)."""
    for cells in rows:
        t.insertRow(0)
        for c, v in enumerate(cells):
            t.setItem(0, c, v if isinstance(v, QtWidgets.QTableWidgetItem) else QtWidgets.QTableWidgetItem(
                "" if v is None else str(v)))
    if t.rowCount() > MAX_ROWS:
        t.setRowCount(MAX_ROWS)


def _left_panel(widgets) -> QtWidgets.QScrollArea:
    left = QtWidgets.QWidget()
    lv = QtWidgets.QVBoxLayout(left)
    lv.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        if isinstance(w, QtWidgets.QLayout):
            lv.addLayout(w)
        elif w is None:
            lv.addStretch(1)
        else:
            lv.addWidget(w)
    scroll = QtWidgets.QScrollArea()
    scroll.setWidget(left)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setMaximumWidth(400)
    scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    return scroll


def _help(text) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet("color: #9e9e9e")
    return lbl


def _open_path(path: str) -> bool:
    return QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))


# ---------------------------------------------------------------------------
# EOT / HOT
# ---------------------------------------------------------------------------
class EotPanel(QtWidgets.QWidget):
    startRequested = QtCore.Signal(object)       # list of "EOT" / "HOT"
    stopRequested = QtCore.Signal()

    def __init__(self, tracker: E.EotTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_seq = 0
        self._last_fill = 0.0
        self._stats: dict | None = None
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        g = QtWidgets.QGroupBox("Listen to")
        gv = QtWidgets.QVBoxLayout(g)
        self.eot_cb = QtWidgets.QCheckBox("EOT (rear of train) 457.9375 MHz")
        self.hot_cb = QtWidgets.QCheckBox("HOT (locomotive) 452.9375 MHz")
        self.eot_cb.setChecked(str(settings.value("rail_eot", "true")).lower() == "true")
        self.hot_cb.setChecked(str(settings.value("rail_hot", "false")).lower() == "true")
        for cb in (self.eot_cb, self.hot_cb):
            cb.toggled.connect(self._selection_changed)
            gv.addWidget(cb)
        self.plan_lbl = QtWidgets.QLabel("")
        self.plan_lbl.setWordWrap(True)
        self.plan_lbl.setStyleSheet("color: #9e9e9e")
        gv.addWidget(self.plan_lbl)
        self.run_btn = QtWidgets.QPushButton("▶ Start EOT receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        h.addWidget(_left_panel([g, self.run_btn, self.counts_lbl, _help(EOT_HELP), None]))

        right = QtWidgets.QVBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        self.unit_table = _table(EOT_UNIT_COLS)
        self.log_table = _table(EOT_LOG_COLS, sortable=False)
        self.tabs.addTab(self.unit_table, "🚂 Units")
        self.tabs.addTab(self.log_table, "📜 Log")
        right.addWidget(self.tabs, 1)
        bar = QtWidgets.QHBoxLayout()
        exp = QtWidgets.QPushButton("Export log…")
        exp.clicked.connect(self._export)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(exp)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        self._selection_changed()

    def selected_kinds(self) -> list[str]:
        return [k for k, cb in (("EOT", self.eot_cb), ("HOT", self.hot_cb)) if cb.isChecked()]

    def _selection_changed(self, *_):
        self.settings.setValue("rail_eot", self.eot_cb.isChecked())
        self.settings.setValue("rail_hot", self.hot_cb.isChecked())
        kinds = self.selected_kinds()
        self.run_btn.setEnabled(bool(kinds) or self.running)
        if not kinds:
            self.plan_lbl.setText("Tick at least one.")
            return
        try:
            centre, fs, _ = E.plan_tuning(kinds)
            self.plan_lbl.setText(f"Tunes to {centre / 1e6:.3f} MHz at {fs / 1e6:g} Msps.")
        except ValueError as e:
            self.plan_lbl.setText(str(e))

    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(self.selected_kinds())
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop EOT receiver" if on else "▶ Start EOT receiver")
        self.run_btn.blockSignals(False)
        self.eot_cb.setEnabled(not on)
        self.hot_cb.setEnabled(not on)
        if not on:
            self._stats = None
        self._update_counts()

    def _clear(self):
        self.tracker.clear()
        self.unit_table.setRowCount(0)
        self.log_table.setRowCount(0)
        self._version = -1
        self._last_seq = 0
        self._update_counts()

    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: EotReceiver.stats())."""
        if stats is not None:
            self._stats = stats
        now = time.time()
        if self.tracker.version != self._version or now - self._last_fill > 10:
            snap = self.tracker.snapshot()
            self._version = snap["version"]
            self._last_fill = now
            self._add_log(snap["log"])
            self._fill_units(snap["units"], now)
        self._update_counts()

    def _fill_units(self, units, now):
        rows = []
        for u in units:
            hot = u.get("kind") == "HOT"
            emerg = _item("EMERGENCY" if u.get("emergency") else "", int(bool(u.get("emergency"))))
            if u.get("emergency"):
                emerg.setForeground(QtCore.Qt.red)
            rows.append([u.get("kind"), _item(u.get("unit_address"), u.get("unit_address")),
                         _item("" if hot else u.get("pressure_psi"), None if hot else u.get("pressure_psi")),
                         "" if hot else _yn(u.get("motion"), "Moving", "Stopped"),
                         "" if hot else _yn(u.get("marker_light"), "On", "Off"),
                         "" if hot else f"{u.get('battery', '')} {u.get('battery_charge_pct', '')}%".strip(),
                         u.get("command_name", "") if hot else u.get("arm_status", ""), emerg,
                         _item(_ago(u.get("last_seen"), now), u.get("last_seen")),
                         _item(u.get("count"), u.get("count")), _item(u.get("snr_db"), u.get("snr_db"))])
        _fill(self.unit_table, rows)

    def _log_row(self, e) -> list:
        hot = e.get("kind") == "HOT"
        cmd = e.get("command_name", "") if hot else ("EMERGENCY" if e.get("emergency") else "")
        return [_ts(e.get("time")), e.get("kind"), e.get("unit_address"), "" if hot else e.get("pressure_psi"),
                "" if hot else _yn(e.get("motion"), "Moving", "Stopped"),
                "" if hot else _yn(e.get("marker_light"), "On", "Off"),
                "" if hot else f"{e.get('battery', '')} {e.get('battery_charge_pct', '')}%",
                "" if hot else e.get("arm_status", ""), cmd, e.get("corrected_bits"), e.get("snr_db"), e.get("raw")]

    def _add_log(self, log):
        new = [e for e in log if e.get("seq", 0) > self._last_seq]
        if new:
            self._last_seq = new[-1]["seq"]
            _prepend(self.log_table, [self._log_row(e) for e in new])

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            n = len(self.tracker.units)
        parts = [f"{n} unit{'s' if n != 1 else ''}, {c.get('frames', 0)} frames "
                 f"({c.get('EOT', 0)} EOT, {c.get('HOT', 0)} HOT)"]
        if c.get("emergency"):
            parts.append(f"<span style='color:#ff5252'>{c['emergency']} emergency</span>")
        st = self._stats
        if self.running and st:
            parts.append(f"{st.get('bch_errors', 0)} failed checks, CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{n} units · {c.get('frames', 0)} frames")

    def save_log_csv(self, path: str) -> int:
        log = self.tracker.snapshot()["log"]
        cols = ["time", "kind", "freq", "unit_address", "pressure_psi", "motion", "marker_light",
                "marker_battery_weak", "battery", "battery_charge_pct", "arm_status", "message_type", "command",
                "command_name", "emergency", "valve_circuit_ok", "turbine", "confirm", "chaining",
                "corrected_bits", "rssi_db", "snr_db", "raw"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for e in log:
                w.writerow([_dts(e.get("time")) if k == "time" else e.get(k, "") for k in cols])
        return len(log)

    def _export(self):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save EOT log", f"eot-log-{stamp}.csv", "CSV (*.csv)")
        if path:
            try:
                self.stat.setText(f"Saved {self.save_log_csv(path)} rows to {path}")
            except OSError as e:
                QtWidgets.QMessageBox.warning(self, "Save failed", str(e))


# ---------------------------------------------------------------------------
# railroad channels + defect detector recorder
# ---------------------------------------------------------------------------
class ChannelsPanel(QtWidgets.QWidget):
    startRequested = QtCore.Signal(object)       # {"channels", "folder", "squelch_db", "monitor"}
    stopRequested = QtCore.Signal()
    squelchChanged = QtCore.Signal(float)
    listenRequested = QtCore.Signal(float)       # double-click a channel: the app may tune NFM there

    def __init__(self, tracker: R.ClipTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._stats: dict | None = None
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        g = QtWidgets.QGroupBox("Channels to record")
        gv = QtWidgets.QVBoxLayout(g)
        self.chan_list = QtWidgets.QListWidget()
        self.chan_list.setMinimumHeight(180)
        saved = str(settings.value("rail_channels", "") or "")
        chosen = {int(x) for x in saved.split(",") if x.strip().isdigit()}
        for n, f in R.AAR_CHANNELS.items():
            it = QtWidgets.QListWidgetItem(f"{R.channel_name(n)} — {f / 1e6:.3f} MHz")
            it.setData(QtCore.Qt.UserRole, n)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if n in chosen else QtCore.Qt.Unchecked)
            self.chan_list.addItem(it)
        self.chan_list.itemChanged.connect(self._selection_changed)
        self.chan_list.itemDoubleClicked.connect(
            lambda it: self.listenRequested.emit(R.aar_freq(int(it.data(QtCore.Qt.UserRole)))))
        gv.addWidget(self.chan_list)
        row = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("All")
        b_all.clicked.connect(lambda: self._check_all(True))
        b_none = QtWidgets.QPushButton("None")
        b_none.clicked.connect(lambda: self._check_all(False))
        row.addWidget(b_all)
        row.addWidget(b_none)
        row.addStretch(1)
        gv.addLayout(row)
        self.plan_lbl = QtWidgets.QLabel("")
        self.plan_lbl.setWordWrap(True)
        self.plan_lbl.setStyleSheet("color: #9e9e9e")
        gv.addWidget(self.plan_lbl)

        g2 = QtWidgets.QGroupBox("Recorder")
        form = QtWidgets.QFormLayout(g2)
        self.squelch = QtWidgets.QDoubleSpinBox()
        self.squelch.setRange(3.0, 40.0)
        self.squelch.setSingleStep(1.0)
        self.squelch.setSuffix(" dB above noise")
        try:
            self.squelch.setValue(float(settings.value("rail_squelch_db", 10.0) or 10.0))
        except (TypeError, ValueError):
            self.squelch.setValue(10.0)
        self.squelch.valueChanged.connect(self._squelch_changed)
        form.addRow("Squelch", self.squelch)
        frow = QtWidgets.QHBoxLayout()
        self.folder_edit = QtWidgets.QLineEdit(self.default_folder())
        self.folder_edit.editingFinished.connect(
            lambda: self.settings.setValue("rail_folder", self.folder_edit.text()))
        browse = QtWidgets.QPushButton("…")
        browse.setMaximumWidth(30)
        browse.clicked.connect(self._browse)
        frow.addWidget(self.folder_edit, 1)
        frow.addWidget(browse)
        form.addRow("Folder", frow)
        self.monitor_cb = QtWidgets.QCheckBox("Listen while recording")
        self.monitor_cb.setChecked(str(settings.value("rail_monitor", "true")).lower() == "true")
        self.monitor_cb.toggled.connect(lambda on: self.settings.setValue("rail_monitor", bool(on)))
        form.addRow(self.monitor_cb)

        self.run_btn = QtWidgets.QPushButton("▶ Start recorder")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        self.counts_lbl = QtWidgets.QLabel("Not recording")
        self.counts_lbl.setWordWrap(True)
        h.addWidget(_left_panel([g, g2, self.run_btn, self.counts_lbl, _help(CHAN_HELP), None]))

        right = QtWidgets.QVBoxLayout()
        self.clip_table = _table(CLIP_COLS, sortable=False)
        self.clip_table.doubleClicked.connect(lambda *_: self._play())
        right.addWidget(QtWidgets.QLabel("<b>Clips</b> (newest on top; double-click to play)"))
        right.addWidget(self.clip_table, 1)
        bar = QtWidgets.QHBoxLayout()
        play = QtWidgets.QPushButton("▶ Play")
        play.clicked.connect(self._play)
        opn = QtWidgets.QPushButton("📂 Open folder")
        opn.clicked.connect(self._open_folder)
        clear = QtWidgets.QPushButton("Clear list")
        clear.setToolTip("Clears the list; the files stay in the folder.")
        clear.clicked.connect(self._clear)
        for b in (play, opn, clear):
            bar.addWidget(b)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        self.load_existing()
        self._selection_changed()

    # ---- selection ----------------------------------------------------------------------
    def default_folder(self) -> str:
        f = str(self.settings.value("rail_folder", "") or "")
        if f:
            return f
        base = str(self.settings.value("rec_dir", "") or os.path.join(os.path.expanduser("~"), "HackRF Recordings"))
        return os.path.join(base, "Railroad")

    def folder(self) -> str:
        return self.folder_edit.text().strip() or self.default_folder()

    def selected_channels(self) -> list[int]:
        out = []
        for i in range(self.chan_list.count()):
            it = self.chan_list.item(i)
            if it.checkState() == QtCore.Qt.Checked:
                out.append(int(it.data(QtCore.Qt.UserRole)))
        return out

    def set_selected_channels(self, aars):
        want = set(int(a) for a in aars)
        self.chan_list.blockSignals(True)
        for i in range(self.chan_list.count()):
            it = self.chan_list.item(i)
            it.setCheckState(QtCore.Qt.Checked if int(it.data(QtCore.Qt.UserRole)) in want else QtCore.Qt.Unchecked)
        self.chan_list.blockSignals(False)
        self._selection_changed()

    def _check_all(self, on: bool):
        self.set_selected_channels(R.AAR_CHANNELS if on else [])

    def _selection_changed(self, *_):
        chans = self.selected_channels()
        self.settings.setValue("rail_channels", ",".join(str(c) for c in chans))
        self.run_btn.setEnabled(bool(chans) or self.running)
        if not chans:
            self.plan_lbl.setText("Tick the channels to record (your local road and dispatcher channels, "
                                  "or All).")
            return
        try:
            centre, fs, _ = R.plan_tuning(chans)
            self.plan_lbl.setText(f"{len(chans)} channel{'s' if len(chans) != 1 else ''}: tunes to "
                                  f"{centre / 1e6:.3f} MHz at {fs / 1e6:g} Msps.")
        except ValueError as e:
            self.plan_lbl.setText(str(e))

    def _squelch_changed(self, v: float):
        self.settings.setValue("rail_squelch_db", float(v))
        self.squelchChanged.emit(float(v))

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for railroad clips", self.folder())
        if d:
            self.folder_edit.setText(d)
            self.settings.setValue("rail_folder", d)
            self.load_existing()

    # ---- run -------------------------------------------------------------------------------
    def request(self) -> dict:
        return {"channels": self.selected_channels(), "folder": self.folder(), "squelch_db": self.squelch.value(),
                "monitor": self.monitor_cb.isChecked()}

    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(self.request())
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop recorder" if on else "▶ Start recorder")
        self.run_btn.blockSignals(False)
        self.chan_list.setEnabled(not on)
        self.folder_edit.setEnabled(not on)
        self.monitor_cb.setEnabled(not on)
        if not on:
            self._stats = None
        self._update_counts()

    # ---- clips ------------------------------------------------------------------------------
    def load_existing(self, limit: int = 500) -> int:
        """List the clips already in the folder (from its railroad_clips.csv)."""
        folder = self.folder()
        path = os.path.join(folder, R.LOG_NAME)
        self.tracker.clear()
        self.clip_table.setRowCount(0)
        self._version = -1
        n = 0
        try:
            with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
                rows = list(csv.DictReader(fh))[-limit:]
        except (OSError, csv.Error):
            rows = []
        for r in rows:
            try:
                t = _dt.datetime.fromisoformat(r["time"]).timestamp()
                f = float(r["freq_mhz"]) * 1e6
                fp = os.path.join(folder, r["file"])
                if not os.path.exists(fp):
                    continue
                aar = int(r["aar_channel"]) if r.get("aar_channel") else None
                self.tracker.handle({"time": t, "aar": aar, "freq": f, "name": R.channel_name(aar) if aar else "",
                                     "duration_s": float(r.get("duration_s") or 0),
                                     "level_dbfs": float(r["level_dbfs"]) if r.get("level_dbfs") else None,
                                     "snr_db": float(r["snr_db"]) if r.get("snr_db") else None, "path": fp})
                n += 1
            except (KeyError, ValueError, TypeError):     # a short or hand-edited row
                continue
        self.refresh()
        return n

    def selected_clip(self) -> str | None:
        r = self.clip_table.currentRow()
        if r < 0:
            return None
        it = self.clip_table.item(r, len(CLIP_COLS) - 1)
        return None if it is None else it.data(QtCore.Qt.UserRole)

    def _play(self):
        p = self.selected_clip()
        if p and os.path.exists(p):
            _open_path(p)
        elif p:
            self.stat.setText("That file is gone.")

    def _open_folder(self):
        f = self.folder()
        os.makedirs(f, exist_ok=True)
        _open_path(f)

    def _clear(self):
        self.tracker.clear()
        self.clip_table.setRowCount(0)
        self._version = -1
        self._update_counts()

    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: DefectDetectorRecorder.stats())."""
        if stats is not None:
            self._stats = stats
        if self.tracker.version != self._version:
            snap = self.tracker.snapshot()
            self._version = snap["version"]
            rows = []
            for c in reversed(snap["clips"]):
                fi = QtWidgets.QTableWidgetItem(os.path.basename(c.get("path", "")))
                fi.setData(QtCore.Qt.UserRole, c.get("path"))
                rows.append([_dts(c.get("time")), c.get("name") or (R.channel_name(c["aar"]) if c.get("aar") else ""),
                             f"{c.get('freq', 0) / 1e6:.3f}", c.get("duration_s"), c.get("level_dbfs"),
                             c.get("snr_db"), fi])
            _fill(self.clip_table, rows)
        self._update_counts()

    def _update_counts(self):
        n = len(self.tracker.clips)
        parts = [f"{n} clip{'s' if n != 1 else ''} in the list"]
        st = self._stats
        if self.running and st:
            rec = [R.channel_name(a) for a in st.get("recording", []) if a]
            parts.append("Recording now: " + (", ".join(rec) if rec else "—"))
            parts.append(f"{st.get('clips', 0)} saved this run, noise {st.get('noise_floor_dbfs', '?')} dBFS, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("last_error"):
                parts.append(f"<span style='color:#ff5252'>Can't write: {st['last_error']}</span>")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not recording")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(self.folder())


# ---------------------------------------------------------------------------
# activity (PTC, toll, fobs)
# ---------------------------------------------------------------------------
class ActivityPanel(QtWidgets.QWidget):
    startRequested = QtCore.Signal(object)       # {"kind": "ptc"|"toll"|"fob315"|"fob433", "wide": bool}
    stopRequested = QtCore.Signal()

    def __init__(self, tracker: A.ActivityTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_seq = 0
        self._last_fill = 0.0
        self._stats: dict | None = None
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        g = QtWidgets.QGroupBox("Watch")
        gv = QtWidgets.QVBoxLayout(g)
        self.kind = QtWidgets.QComboBox()
        for label, kind, wide in ACT_CHOICES:
            self.kind.addItem(label, (kind, wide))
        i = self.kind.findText(str(settings.value("rail_activity", ACT_CHOICES[0][0]) or ""))
        self.kind.setCurrentIndex(max(0, i))
        self.kind.currentIndexChanged.connect(self._selection_changed)
        gv.addWidget(self.kind)
        self.plan_lbl = QtWidgets.QLabel("")
        self.plan_lbl.setWordWrap(True)
        self.plan_lbl.setStyleSheet("color: #9e9e9e")
        gv.addWidget(self.plan_lbl)
        self.run_btn = QtWidgets.QPushButton("▶ Start monitor")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        h.addWidget(_left_panel([g, self.run_btn, self.counts_lbl, _help(ACT_HELP), None]))

        right = QtWidgets.QVBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        self.ch_table = _table(ACT_CH_COLS)
        self.log_table = _table(ACT_LOG_COLS, sortable=False)
        self.tabs.addTab(self.ch_table, "📶 Channels")
        self.tabs.addTab(self.log_table, "📜 Log")
        right.addWidget(self.tabs, 1)
        bar = QtWidgets.QHBoxLayout()
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        self._selection_changed()

    def selected(self) -> dict:
        kind, wide = self.kind.currentData()
        return {"kind": kind, "wide": bool(wide)}

    def _selection_changed(self, *_):
        self.settings.setValue("rail_activity", self.kind.currentText())
        sel = self.selected()
        centre, fs, _ = A.plan_tuning(sel["kind"], sel["wide"])
        n = len(A.channels_for(sel["kind"], centre, fs))
        what = "slots" if sel["kind"] != "toll" else "250 kHz slices"
        extra = f", {n} {what}" if n > 1 else ""
        self.plan_lbl.setText(f"Tunes to {centre / 1e6:.3f} MHz at {fs / 1e6:g} Msps{extra}.")
        self._version = -1
        self._last_seq = 0
        self.log_table.setRowCount(0)
        self.refresh()

    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(self.selected())
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop monitor" if on else "▶ Start monitor")
        self.run_btn.blockSignals(False)
        self.kind.setEnabled(not on)
        if not on:
            self._stats = None
        self._update_counts()

    def _clear(self):
        self.tracker.clear()
        self.ch_table.setRowCount(0)
        self.log_table.setRowCount(0)
        self._version = -1
        self._last_seq = 0
        self._update_counts()

    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: ActivityMonitor.stats())."""
        if stats is not None:
            self._stats = stats
        now = time.time()
        if self.tracker.version != self._version or now - self._last_fill > 10:
            snap = self.tracker.snapshot(self.selected()["kind"])
            self._version = snap["version"]
            self._last_fill = now
            new = [e for e in snap["log"] if e.get("seq", 0) > self._last_seq]
            if new:
                self._last_seq = new[-1]["seq"]
                _prepend(self.log_table, [[_ts(e.get("time")), e.get("label"), f"{e.get('freq', 0) / 1e6:.3f}",
                                           e.get("duration_ms"), e.get("bursts"), e.get("rssi_db"), e.get("snr_db")]
                                          for e in new])
            _fill(self.ch_table, [[_item(c.get("channel"), c.get("freq")), _item(c.get("events"), c.get("events")),
                                   _item(c.get("bursts"), c.get("bursts")),
                                   _item(f"{c.get('airtime_ms', 0.0):.1f}", c.get("airtime_ms")),
                                   _item(_ago(c.get("last_seen"), now), c.get("last_seen")),
                                   _item(c.get("last_rssi_db"), c.get("last_rssi_db")),
                                   _item(c.get("peak_rssi_db"), c.get("peak_rssi_db"))] for c in snap["channels"]])
        self._update_counts()

    def _update_counts(self):
        kind = self.selected()["kind"]
        with self.tracker.lock:
            n = self.tracker.counts.get(kind, 0)
        what = "presses" if kind.startswith("fob") else "events"
        parts = [f"{n} {what}"]
        st = self._stats
        if self.running and st:
            parts.append(f"{st.get('bursts', 0)} bursts, noise {st.get('noise_floor_dbfs', '?')} dBFS, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{n} {what}")


# ---------------------------------------------------------------------------
# the tab
# ---------------------------------------------------------------------------
class RailView(QtWidgets.QWidget):
    """"Railroad & vehicles" tab: .eot, .channels and .activity panels."""

    def __init__(self, eot_tracker: E.EotTracker, clip_tracker: R.ClipTracker, activity_tracker: A.ActivityTracker,
                 settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.tabs = QtWidgets.QTabWidget()
        self.eot = EotPanel(eot_tracker, settings)
        self.channels = ChannelsPanel(clip_tracker, settings)
        self.activity = ActivityPanel(activity_tracker, settings)
        self.tabs.addTab(self.eot, "🚂 End-of-Train")
        self.tabs.addTab(self.channels, "📻 Railroad channels")
        self.tabs.addTab(self.activity, "📶 Activity (PTC, toll, fobs)")
        v.addWidget(self.tabs, 1)

    def panel(self, kind: str):
        """The panel for an engine.extra kind: "eot", "rail" or "activity"."""
        return {"eot": self.eot, "rail": self.channels, "activity": self.activity}[kind]

    def set_running(self, on: bool, kind: str | None = None):
        for k in ("eot", "rail", "activity"):
            if kind is None or k == kind:
                self.panel(k).set_running(on)

    def refresh(self, stats: dict | None = None, kind: str | None = None):
        for k in ("eot", "rail", "activity"):
            self.panel(k).refresh(stats if k == kind else None)
