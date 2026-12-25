"""Utility meters tab: unencrypted 900 MHz consumption broadcasts from electric, gas
and water meters (Itron ERT SCM / SCM+ / IDM, Neptune R900), like rtlamr.  Receive only.

The app owns the radio: it listens to startRequested(), tunes with
decoders.meters.plan_tuning(rates) (the whole 910-920 MHz band on a HackRF), feeds
a decoders.meters.MeterReceiver, hands its take_events() to the shared MeterTracker
(which also writes the daily CSV in <recordings>/Meters) and calls
refresh(receiver.stats()) about twice a second.  Everything is kept in memory for
the run, plus the CSV.
"""
from __future__ import annotations

import csv
import datetime as _dt
import os
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .decoders import meters as M

INTRO = ("<b>Utility meters</b>: many electric, gas and water meters broadcast their reading on "
         "910-920 MHz every few seconds so the utility can read them by driving past (Itron ERT "
         "SCM, SCM+ and IDM, Neptune R900). This tab shows those readings, like rtlamr. Receive only.")

HELP = ("<b>Antenna</b>: about <b>8 cm</b> (a quarter wave at 915 MHz); a window facing the street helps. "
        "<b>Readings</b> are the meter's own counter: the unit (kWh, cubic feet, gallons…) and where the "
        "decimal point goes depend on the meter, so compare with the dial on yours. Your neighbours' meters "
        "show up too; the IDs are printed on the meter's label. "
        "<b>Encrypted meters</b> (most newer smart-grid / mesh meters) are never decoded; their traffic is only "
        "counted below as <i>other 900 MHz traffic</i>, together with any other device on the band.")

METER_COLS = ["Meter ID", "Type", "Message", "Latest reading", "Change since first seen", "Last heard", "Count",
              "Signal (dB)", "Frequency (MHz)", "Flags"]
LOG_COLS = ["Time", "Message", "Meter ID", "Type", "Reading", "Change", "Frequency (MHz)", "Signal (dB)",
            "SNR (dB)", "Flags"]
MAX_LOG_ROWS = 3000
COMMODITY_ICON = {"electric": "⚡ electric", "gas": "🔥 gas", "water": "💧 water", "gas or electric": "gas or electric"}


def _ts(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _ago(t, now: float) -> str:
    if t is None:
        return ""
    d = max(0, int(now - float(t)))
    if d < 60:
        rel = f"{d} s ago"
    elif d < 3600:
        rel = f"{d // 60} min ago"
    else:
        rel = f"{d // 3600} h {d % 3600 // 60} min ago"
    return f"{_ts(t)} ({rel})"


def type_text(d: dict) -> str:
    c = d.get("commodity") or "unknown"
    txt = COMMODITY_ICON.get(c, c)
    if d.get("ert_type") is not None:
        txt += f" (ERT {int(d['ert_type'])})"
    return txt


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


def _item(text: str, value=None) -> QtWidgets.QTableWidgetItem:
    it = _NumItem(text)
    it.setData(QtCore.Qt.UserRole, value if value is not None else (text or None))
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


class MetersView(QtWidgets.QWidget):
    startRequested = QtCore.Signal()
    stopRequested = QtCore.Signal()
    bcdChanged = QtCore.Signal(bool)          # the app may pass it to MeterReceiver.r900_bcd

    def __init__(self, tracker: M.MeterTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_log_seq = 0
        self._last_t = 0.0
        self._stats: dict | None = None

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(400)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lv.addWidget(intro)
        g = QtWidgets.QGroupBox("Coverage")
        gl = QtWidgets.QVBoxLayout(g)
        self.cover_lbl = QtWidgets.QLabel("910-920 MHz at 12.5 Msps on a HackRF (the whole band ERT meters hop "
                                          "across); narrower radios listen around 912.6 MHz.")
        self.cover_lbl.setWordWrap(True)
        self.cover_lbl.setStyleSheet("color: #9e9e9e")
        gl.addWidget(self.cover_lbl)
        lv.addWidget(g)
        self.bcd_cb = QtWidgets.QCheckBox("R900 readings are BCD (R900 BCD meters)")
        self.bcd_cb.setToolTip("Some Neptune R900 meters send their reading as decimal digits. Tick this if the "
                               "water readings don't match the dial (affects new readings).")
        self.bcd_cb.setChecked(str(settings.value("meters_r900_bcd", "false")).lower() == "true")
        self.bcd_cb.toggled.connect(self._bcd_toggled)
        lv.addWidget(self.bcd_cb)
        self.run_btn = QtWidgets.QPushButton("▶ Start meter receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        lv.addWidget(self.run_btn)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        lv.addWidget(self.counts_lbl)
        self.other_lbl = QtWidgets.QLabel("")
        self.other_lbl.setWordWrap(True)
        self.other_lbl.setToolTip("Bursts on the band that aren't an unencrypted meter message: encrypted smart "
                                  "meters, mesh networks, toll tags, LoRa and other devices. Only counted, never "
                                  "decoded.")
        lv.addWidget(self.other_lbl)
        help_lbl = QtWidgets.QLabel(HELP)
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: #9e9e9e")
        lv.addWidget(help_lbl)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMaximumWidth(420)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        right = QtWidgets.QVBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        self.meter_table = _table(METER_COLS)
        self.tabs.addTab(self.meter_table, "🔌 Meters")
        self.log_table = _table(LOG_COLS, sortable=False)
        self.tabs.addTab(self.log_table, "📜 Log")
        right.addWidget(self.tabs, 1)
        bar = QtWidgets.QHBoxLayout()
        logs = QtWidgets.QPushButton("Open log folder")
        logs.setToolTip("Every reading is also saved, one CSV per day, in the Meters folder next to your recordings.")
        logs.clicked.connect(self._open_logs)
        exp = QtWidgets.QPushButton("Export meters…")
        exp.setToolTip("Save the meter list as CSV.")
        exp.clicked.connect(self._export)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(logs)
        bar.addWidget(exp)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        self._update_counts()

    # ---- run --------------------------------------------------------------------------
    def r900_bcd(self) -> bool:
        return self.bcd_cb.isChecked()

    def _bcd_toggled(self, on: bool):
        self.settings.setValue("meters_r900_bcd", bool(on))
        self.bcdChanged.emit(bool(on))

    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit()
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop meter receiver" if on else "▶ Start meter receiver")
        self.run_btn.blockSignals(False)
        if not on:
            self._stats = None
        self._update_counts()

    def set_coverage(self, lo: float, hi: float, fs: float):
        self.cover_lbl.setText(f"Listening to {lo / 1e6:.2f}-{hi / 1e6:.2f} MHz "
                               f"(tuned to {(lo + hi) / 2e6:.2f} MHz at {fs / 1e6:g} Msps).")

    def _clear(self):
        self.tracker.clear()
        self.meter_table.setRowCount(0)
        self.log_table.setRowCount(0)
        self._version = -1
        self._last_log_seq = 0
        self._update_counts()

    def _open_logs(self):
        d = self.tracker.log_dir
        if not d:
            QtWidgets.QMessageBox.information(self, "Meter logs", "Start the meter receiver once to create the log.")
            return
        os.makedirs(d, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    # ---- refresh --------------------------------------------------------------------------
    def refresh(self, stats: dict | None = None):
        if stats is not None:
            self._stats = stats
        now = time.time()
        if self.tracker.version != self._version:
            self._version = self.tracker.version
            snap = self.tracker.snapshot()
            self._add_log(snap["log"])
            self._fill(snap["meters"], now)
            self._last_t = now
        elif now - self._last_t > 10.0:
            self._fill(self.tracker.snapshot()["meters"], now)
            self._last_t = now
        self._update_counts()

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            n = len(self.tracker.meters)
            other_last = self.tracker.other_last
            by = dict(self.tracker.other_by_mhz)
        parts = [f"{n} meter{'s' if n != 1 else ''}, {c.get('messages', 0)} reading"
                 f"{'s' if c.get('messages', 0) != 1 else ''}"]
        st = self._stats
        if self.running and st:
            parts.append(f"SCM {st.get('scm', 0)} · SCM+ {st.get('scm+', 0)} · IDM {st.get('idm', 0)} · "
                         f"R900 {st.get('r900', 0)}")
            parts.append(f"bursts heard {st.get('bursts', 0)}, noise floor {st.get('noise_floor_dbfs', '?')} dBFS, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        oc = c.get("other", 0)
        if oc:
            busiest = ", ".join(f"{m} MHz" for m, _ in sorted(by.items(), key=lambda kv: -kv[1])[:3])
            self.other_lbl.setText(f"Other 900 MHz meter traffic (not decodable): <b>{oc}</b> burst"
                                   f"{'s' if oc != 1 else ''}, last at {_ts(other_last)}"
                                   + (f"; busiest {busiest}" if busiest else ""))
        else:
            self.other_lbl.setText("Other 900 MHz meter traffic (not decodable): none yet")
        self.stat.setText(f"{n} meters · {c.get('messages', 0)} readings")

    def _fill(self, ms: list[dict], now: float):
        t = self.meter_table
        sc = t.horizontalHeader().sortIndicatorSection()
        so = t.horizontalHeader().sortIndicatorOrder()
        t.setSortingEnabled(False)
        t.setRowCount(len(ms))
        for r, d in enumerate(ms):
            f = d.get("freq_hz")
            ch = d.get("change") or 0
            cells = [
                _item(str(d.get("id", "")), d.get("id")),
                _item(type_text(d), d.get("commodity")),
                _item(", ".join(d.get("protocols", []))),
                _item(f"{d.get('reading', '')}", d.get("reading")),
                _item(f"{ch:+d}" if ch else "0", ch),
                _item(_ago(d.get("last_seen"), now), d.get("last_seen")),
                _item(str(d.get("count", 0)), d.get("count", 0)),
                _item("" if d.get("level_db") is None else f"{d['level_db']:.1f}", d.get("level_db")),
                _item("" if not f else f"{f / 1e6:.3f}", f),
                _item(d.get("flags", "")),
            ]
            if d.get("flags"):
                cells[9].setForeground(QtGui.QColor("#ffab91"))
            for c, it in enumerate(cells):
                t.setItem(r, c, it)
        t.setSortingEnabled(True)
        if sc >= 0:
            t.sortItems(sc, so)

    def _add_log(self, log: list[dict]):
        new = [e for e in log if e.get("seq", 0) > self._last_log_seq]
        if not new:
            return
        self._last_log_seq = new[-1]["seq"]
        t = self.log_table
        for e in new:
            f = e.get("freq_hz")
            ch = e.get("change") or 0
            t.insertRow(0)
            vals = [_ts(e.get("time")), str(e.get("protocol", "")), str(e.get("id", "")), type_text(e),
                    str(e.get("consumption", "")), f"{ch:+d}" if ch else "0", "" if not f else f"{f / 1e6:.3f}",
                    "" if e.get("level_db") is None else f"{e['level_db']:.1f}",
                    "" if e.get("snr_db") is None else f"{e['snr_db']:.1f}",
                    M.flags_text(str(e.get("protocol", "")), e.get("fields", {}))]
            for c, v in enumerate(vals):
                t.setItem(0, c, QtWidgets.QTableWidgetItem(v))
        if t.rowCount() > MAX_LOG_ROWS:
            t.setRowCount(MAX_LOG_ROWS)

    # ---- export ---------------------------------------------------------------------------
    def _export(self):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save meters", f"meters-{stamp}.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            n = self.save_meters_csv(path)
            self.stat.setText(f"Saved {n} meters to {path}")
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Save failed", str(e))

    def save_meters_csv(self, path: str) -> int:
        ms = self.tracker.snapshot()["meters"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["meter_id", "commodity", "ert_type", "messages", "first_reading", "reading", "change",
                        "first_seen", "last_seen", "count", "level_db", "frequency_mhz", "flags"])
            for d in ms:
                w.writerow([d.get("id"), d.get("commodity"), d.get("ert_type"), " ".join(d.get("protocols", [])),
                            d.get("first_reading"), d.get("reading"), d.get("change"),
                            _dt.datetime.fromtimestamp(d["first_seen"]).isoformat(timespec="seconds"),
                            _dt.datetime.fromtimestamp(d["last_seen"]).isoformat(timespec="seconds"),
                            d.get("count"), d.get("level_db"),
                            f"{d['freq_hz'] / 1e6:.3f}" if d.get("freq_hz") else "", d.get("flags", "")])
        return len(ms)
