"""Trunking tab: P25 Phase 1 control channel activity.  Receive only.

Shows the system's identity (WACN, system id, NAC, RFSS/site), which
talkgroups are active, on which voice frequency and from which radio unit, and
a call log.  Voice is not decoded; calls flagged encrypted are shown as
"encrypted" and nothing more.

The app owns the radio: it listens to startRequested(channels) (dicts with an
absolute "freq" in Hz and a "label"), tunes (decoders.p25.plan_tuning), feeds a
decoders.p25.P25Receiver, hands its messages to the shared TrunkTracker and
calls refresh(stats) about twice a second.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .decoders import p25

INTRO = ("<b>P25 trunking</b> (Project 25 Phase 1 control channel): a trunked radio system's control "
         "channel announces which talkgroup gets which voice frequency, and from which radio. This tab shows "
         "that activity: talkgroups, radio ids, frequencies and the system's identity. Voice is not decoded; "
         "encrypted calls are only marked as encrypted. Receive only.")

HELP = ("<b>Finding a control channel</b>: look up your area's P25 system on RadioReference.com "
        "(the control channels are the frequencies marked <i>c</i> or in red), type one in and press Start. "
        "On the waterfall a control channel is the signal that is on all the time. "
        "<b>Talkgroup names</b>: on RadioReference, export the system's talkgroups as CSV and import them "
        "here; double-click a name in the table to edit it. "
        "<b>Several control channels</b>: add each one to the list (other sites or systems); all are "
        "monitored at once when they fit in the radio's width (up to 20 MHz apart on a HackRF). "
        "<b>Log</b>: every talkgroup call is saved with its date and time in "
        "<i>Trunking\\p25_calls_&lt;date&gt;.csv</i> in your recordings folder (opens in Excel). "
        "<b>Antenna</b>: one cut for the band (about 8 cm for 800 MHz, 16 cm for 450 MHz, 50 cm for 150 MHz). "
        "Simulcast (LSM) systems may not decode.")

# placeholders only: the user's own system's control channels go here
PRESETS = [("Choose an example…", None),
           ("800 MHz band example: 851.0125 MHz", 851.0125e6),
           ("700 MHz band example: 769.40625 MHz", 769.40625e6),
           ("UHF example: 453.2125 MHz", 453.2125e6),
           ("VHF example: 155.4750 MHz", 155.475e6)]

TG_COLS = ["Talkgroup", "Name", "Last source", "Frequency (MHz)", "Calls", "Last seen", "Encrypted", "Heard on"]
CALL_COLS = ["Time", "Talkgroup", "Name", "Source", "Frequency (MHz)", "Length (s)", "Encrypted", "Heard on"]
SITE_COLS = ["System", "RFSS", "Site", "Control channel (MHz)", "Last heard"]
MAX_CALL_ROWS = 500


def _ts(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _ts_full(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%Y-%m-%d %H:%M:%S")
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


def _mhz(f) -> str:
    return f"{f / 1e6:.5f}" if f else ""


class _NumItem(QtWidgets.QTableWidgetItem):
    """Sorts by the number in UserRole (empty cells last)."""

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


def _table(cols, sortable=True) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.setWordWrap(False)
    t.setSortingEnabled(sortable)
    return t


class TrunkView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(list)       # [{"freq": Hz, "label": str}]
    stopRequested = QtCore.Signal()

    def __init__(self, tracker: p25.TrunkTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_tg_t = 0.0
        self._stats: dict | None = None
        self._filling = False
        try:
            names = json.loads(str(settings.value("p25_talkgroup_names", "") or "{}"))
            if isinstance(names, dict) and names:
                tracker.set_names({int(k): v for k, v in names.items()})
        except (ValueError, TypeError):
            pass

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left: control channel, start/stop, counters, help --------------------------
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lv.addWidget(intro)

        g = QtWidgets.QGroupBox("Control channels")
        form = QtWidgets.QFormLayout(g)
        self.freq_box = QtWidgets.QDoubleSpinBox()
        self.freq_box.setDecimals(5)
        self.freq_box.setRange(25.0, 1300.0)
        self.freq_box.setSingleStep(0.00625)
        self.freq_box.setSuffix(" MHz")
        try:
            self.freq_box.setValue(float(settings.value("p25_control_mhz", 851.0125)))
        except (TypeError, ValueError):
            self.freq_box.setValue(851.0125)
        self.freq_box.valueChanged.connect(self._freq_changed)
        add_row = QtWidgets.QHBoxLayout()
        add_row.addWidget(self.freq_box, 1)
        self.add_btn = QtWidgets.QPushButton("＋ Add")
        self.add_btn.setToolTip("Add this control channel to the list. All of them are monitored at once\n"
                                "when they fit in the radio's bandwidth (20 MHz on a HackRF).")
        self.add_btn.clicked.connect(lambda: self.add_frequency(self.freq_box.value() * 1e6))
        add_row.addWidget(self.add_btn)
        form.addRow("Frequency", add_row)
        self.chan_list = QtWidgets.QListWidget()
        self.chan_list.setMaximumHeight(120)
        self.chan_list.setToolTip("Control channels to monitor together. Select one and press Remove to drop it.")
        form.addRow(self.chan_list)
        self.del_btn = QtWidgets.QPushButton("Remove selected")
        self.del_btn.clicked.connect(self._remove_selected)
        self.paste_btn = QtWidgets.QPushButton("Add several…")
        self.paste_btn.setToolTip("Paste a list of frequencies in MHz (e.g. copied from RadioReference).")
        self.paste_btn.clicked.connect(self._paste_many)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(self.paste_btn)
        row2.addWidget(self.del_btn)
        form.addRow(row2)
        self.preset_combo = QtWidgets.QComboBox()
        for text, f in PRESETS:
            self.preset_combo.addItem(text, f)
        self.preset_combo.setToolTip("Example frequencies only: use your own system's control channel.")
        self.preset_combo.activated.connect(self._preset_chosen)
        form.addRow("Examples", self.preset_combo)
        lv.addWidget(g)

        self.run_btn = QtWidgets.QPushButton("▶ Start trunking receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        lv.addWidget(self.run_btn)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        lv.addWidget(self.counts_lbl)

        help_lbl = QtWidgets.QLabel(HELP)
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: #9e9e9e")
        lv.addWidget(help_lbl)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMaximumWidth(400)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        # ---- right: system line, talkgroups / calls / sites ---------------------------------
        right = QtWidgets.QVBoxLayout()
        self.system_lbl = QtWidgets.QLabel("No system heard yet")
        f = self.system_lbl.font()
        f.setBold(True)
        self.system_lbl.setFont(f)
        self.system_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        right.addWidget(self.system_lbl)
        self.tabs = QtWidgets.QTabWidget()
        self.tg_table = _table(TG_COLS)
        self.tg_table.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked
                                      | QtWidgets.QAbstractItemView.EditKeyPressed)
        self.tg_table.itemChanged.connect(self._tg_item_changed)
        self.tg_table.setToolTip("Most recent first. Double-click a name to edit it. Bold = active now.")
        self.tabs.addTab(self.tg_table, "Talkgroups")
        self.call_table = _table(CALL_COLS, sortable=False)
        self.call_table.setToolTip("Newest first. One row per call (a voice channel grant).")
        self.tabs.addTab(self.call_table, "Call log")
        self.site_table = _table(SITE_COLS)
        self.site_table.setToolTip("Neighbouring sites announced by this site.")
        self.tabs.addTab(self.site_table, "Sites")
        right.addWidget(self.tabs, 1)

        bar = QtWidgets.QHBoxLayout()
        imp = QtWidgets.QPushButton("Import talkgroup names…")
        imp.setToolTip("CSV with talkgroup,name, or a RadioReference talkgroup export.")
        imp.clicked.connect(self._import_clicked)
        exp = QtWidgets.QPushButton("Export names…")
        exp.clicked.connect(self._export_clicked)
        save = QtWidgets.QPushButton("💾 Save call log…")
        save.clicked.connect(self._save_clicked)
        clear = QtWidgets.QPushButton("Clear")
        clear.setToolTip("Clears activity and system info (names are kept).")
        clear.clicked.connect(self._clear)
        logs = QtWidgets.QPushButton("📂 Open call logs")
        logs.setToolTip("The folder with the daily CSV logs of every talkgroup call.")
        logs.clicked.connect(self._open_logs)
        for b in (imp, exp, save, logs, clear):
            bar.addWidget(b)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        try:
            for f in json.loads(str(settings.value("p25_control_list", "") or "[]")):
                self.add_frequency(float(f))
        except (ValueError, TypeError):
            pass
        self._update_counts()

    # ---- control channel ----------------------------------------------------------------
    def control_channels(self) -> list[dict]:
        """Every listed control channel, or the frequency box when the list is empty."""
        fs = self.frequencies() or [round(self.freq_box.value() * 1e6)]
        return [{"freq": float(f), "label": f"P25 control {f / 1e6:.5f} MHz"} for f in fs]

    def frequencies(self) -> list[float]:
        return [float(self.chan_list.item(i).data(QtCore.Qt.UserRole)) for i in range(self.chan_list.count())]

    def add_frequency(self, hz: float) -> None:
        hz = float(round(hz / 125) * 125)
        if any(abs(hz - f) < 1000 for f in self.frequencies()):
            return
        it = QtWidgets.QListWidgetItem(f"{hz / 1e6:.5f} MHz")
        it.setData(QtCore.Qt.UserRole, hz)
        self.chan_list.addItem(it)
        self.chan_list.sortItems()
        self._store_channels()

    def add_many(self, text: str) -> int:
        """Adds every frequency in MHz found in `text` (25-1300 MHz). Returns how many were added."""
        import re
        n = 0
        for m in re.findall(r"\d{2,4}\.\d+", text):
            f = float(m)
            if 25.0 <= f <= 1300.0:
                before = self.chan_list.count()
                self.add_frequency(f * 1e6)
                n += self.chan_list.count() - before
        return n

    def _paste_many(self):
        text, ok = QtWidgets.QInputDialog.getMultiLineText(
            self, "Add control channels", "Paste frequencies in MHz, one per line or separated by spaces:")
        if ok and text.strip():
            n = self.add_many(text)
            self.stat.setText(f"Added {n} control channel{'s' if n != 1 else ''}.")

    def _remove_selected(self):
        for it in self.chan_list.selectedItems():
            self.chan_list.takeItem(self.chan_list.row(it))
        self._store_channels()

    def _store_channels(self):
        self.settings.setValue("p25_control_list", json.dumps(self.frequencies()))

    def _open_logs(self):
        d = getattr(self.tracker, "log_dir", None)
        if not d:
            QtWidgets.QMessageBox.information(self, "Call logs", "Start the trunking receiver once to create the log.")
            return
        os.makedirs(d, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def set_frequency(self, hz: float) -> None:
        self.freq_box.setValue(float(hz) / 1e6)

    def _freq_changed(self, v: float):
        self.settings.setValue("p25_control_mhz", float(v))

    def _preset_chosen(self, i: int):
        f = self.preset_combo.itemData(i)
        if f:
            self.set_frequency(f)
        self.preset_combo.setCurrentIndex(0)

    # ---- run --------------------------------------------------------------------------
    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(self.control_channels())
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = bool(on)
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(self.running)
        self.run_btn.setText("■ Stop trunking receiver" if self.running else "▶ Start trunking receiver")
        self.run_btn.blockSignals(False)
        self.freq_box.setEnabled(not self.running)
        for w in (self.add_btn, self.del_btn, self.paste_btn, self.chan_list):
            w.setEnabled(not self.running)
        self.preset_combo.setEnabled(not self.running)
        if not self.running:
            self._stats = None
        self._update_counts()

    # ---- names ----------------------------------------------------------------------------
    def _store_names(self):
        with self.tracker.lock:
            names = {str(k): v for k, v in self.tracker.names.items()}
        self.settings.setValue("p25_talkgroup_names", json.dumps(names))

    def import_names(self, path: str) -> int:
        n = self.tracker.load_names_csv(path)
        self._store_names()
        self.refresh()
        return n

    def _import_clicked(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import talkgroup names", "",
                                                        "CSV (*.csv);;All files (*)")
        if not path:
            return
        try:
            n = self.import_names(path)
        except (OSError, csv.Error, UnicodeError) as e:
            QtWidgets.QMessageBox.warning(self, "Trunking", f"Couldn't read the file:\n{e}")
            return
        self.stat.setText(f"Read {n} talkgroup names")

    def _export_clicked(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export talkgroup names", "talkgroups.csv",
                                                        "CSV (*.csv)")
        if not path:
            return
        try:
            n = self.tracker.save_names_csv(path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Trunking", f"Couldn't save:\n{e}")
            return
        self.stat.setText(f"Saved {n} names to {path}")

    def _tg_item_changed(self, it: QtWidgets.QTableWidgetItem):
        if self._filling or it.column() != 1:
            return
        tg_item = self.tg_table.item(it.row(), 0)
        if tg_item is None:
            return
        self.tracker.set_name(int(tg_item.data(QtCore.Qt.UserRole)), it.text())
        self._store_names()

    # ---- call log --------------------------------------------------------------------------
    def _save_clicked(self):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save call log", f"p25-calls-{stamp}.csv",
                                                        "CSV (*.csv)")
        if not path:
            return
        try:
            n = self.save_log(path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Trunking", f"Couldn't save the log:\n{e}")
            return
        self.stat.setText(f"Saved {n} calls to {path}")

    def save_log(self, path: str) -> int:
        """Writes the call log (oldest first) as CSV; returns how many calls."""
        calls = list(reversed(self.tracker.snapshot()["calls"]))
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "talkgroup", "name", "source", "freq_mhz", "channel", "length_s", "encrypted"])
            for c in calls:
                w.writerow([_ts_full(c["time"]), c["talkgroup"], c.get("name", ""), c.get("source") or "",
                            _mhz(c.get("freq")), p25.channel_str(c.get("channel")), c.get("duration", 0),
                            "encrypted" if c.get("encrypted") else ""])
        return len(calls)

    def _clear(self):
        self.tracker.clear()
        for t in (self.tg_table, self.call_table, self.site_table):
            t.setRowCount(0)
        self._version = -1
        self.refresh()

    # ---- refresh ------------------------------------------------------------------------------
    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: P25Receiver.stats())."""
        if stats is not None:
            self._stats = stats
        now = time.time()
        version = self.tracker.version
        if version != self._version or now - self._last_tg_t > 5.0:
            snap = self.tracker.snapshot()
            self._version = version
            self._last_tg_t = now
            self.system_lbl.setText(self.tracker.system_line())
            self._fill_talkgroups(snap["talkgroups"], now)
            self._fill_calls(snap["calls"])
            self._fill_sites(snap["neighbors"], now)
        self._update_counts()

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            n_tg = len(self.tracker.talkgroups)
        parts = [f"{c.get('calls', 0)} call{'s' if c.get('calls', 0) != 1 else ''} on {n_tg} talkgroup"
                 f"{'s' if n_tg != 1 else ''} ({c.get('encrypted_calls', 0)} encrypted)",
                 f"{c.get('tsbks', 0)} control messages, {c.get('registrations', 0)} registrations, "
                 f"{c.get('affiliations', 0)} affiliations"]
        st = self._stats
        if self.running and st:
            ch = (st.get("channels") or [{}])[0]
            if st.get("locked"):
                lvl = ch.get("level_db")
                parts.insert(0, "<span style='color:#a5d6a7'>Decoding the control channel</span>"
                             + (f" ({lvl:.0f} dBFS)" if lvl is not None else ""))
            else:
                parts.insert(0, "<span style='color:#ffab91'>No P25 control channel heard (yet)</span>")
            parts.append(f"frames {st.get('frames', 0)}, failed checks {st.get('crc_errors', 0)}, "
                         f"repaired {st.get('corrected', 0)}, CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{c.get('calls', 0)} calls · {n_tg} talkgroups")

    def _set_cells(self, t: QtWidgets.QTableWidget, r: int, cells, bold=False, editable_col=None):
        for col, (text, val, num) in enumerate(cells):
            it = t.item(r, col)
            if it is None or isinstance(it, _NumItem) != num:
                it = _NumItem() if num else QtWidgets.QTableWidgetItem()
                t.setItem(r, col, it)
            it.setText(text)
            it.setData(QtCore.Qt.UserRole, val if num else text)
            flags = it.flags()
            if col == editable_col:
                it.setFlags(flags | QtCore.Qt.ItemIsEditable)
            else:
                it.setFlags(flags & ~QtCore.Qt.ItemIsEditable)
            fnt = it.font()
            if fnt.bold() != bold:
                fnt.setBold(bold)
                it.setFont(fnt)

    def _fill_talkgroups(self, tgs: list[dict], now: float):
        t = self.tg_table
        if t.state() == QtWidgets.QAbstractItemView.EditingState:
            return                                  # don't pull the name editor away
        self._filling = True
        sel = None
        row = t.currentRow()
        if row >= 0 and t.item(row, 0):
            sel = t.item(row, 0).text()
        t.setSortingEnabled(False)
        t.setRowCount(len(tgs))
        for r, g in enumerate(tgs):
            cells = [(str(g["talkgroup"]), g["talkgroup"], True), (g.get("name", ""), None, False),
                     (str(g["source"]) if g.get("source") else "", g.get("source"), True),
                     (_mhz(g.get("freq")) or p25.channel_str(g.get("channel")), g.get("freq"), True),
                     (str(g["count"]), g["count"], True), (_ago(g["last"], now), g["last"], True),
                     ("encrypted" if g.get("encrypted") else "", None, False)]
            self._set_cells(t, r, cells, bold=bool(g.get("active")), editable_col=1)
            t.item(r, 0).setToolTip(f"Talkgroup {g['talkgroup']} (hex {g['talkgroup']:04X})")
        t.setSortingEnabled(True)
        if sel:
            for r in range(t.rowCount()):
                if t.item(r, 0) and t.item(r, 0).text() == sel:
                    t.selectRow(r)
                    break
        self._filling = False

    def _fill_calls(self, calls: list[dict]):
        t = self.call_table
        rows = calls[:MAX_CALL_ROWS]
        t.setUpdatesEnabled(False)
        t.setRowCount(len(rows))
        for r, c in enumerate(rows):
            cells = [(_ts(c["time"]), None, False), (str(c["talkgroup"]), None, False),
                     (c.get("name", ""), None, False), (str(c["source"]) if c.get("source") else "", None, False),
                     (_mhz(c.get("freq")) or p25.channel_str(c.get("channel")), None, False),
                     (f"{c.get('duration', 0):.0f}", None, False),
                     ("encrypted" if c.get("encrypted") else "", None, False),
                     (c.get("site", ""), None, False)]
            self._set_cells(t, r, cells)
            for col in range(t.columnCount()):
                if c.get("emergency"):
                    t.item(r, col).setForeground(QtGui.QColor("#ef9a9a"))
                else:
                    t.item(r, col).setData(QtCore.Qt.ForegroundRole, None)
        t.setUpdatesEnabled(True)

    def _fill_sites(self, sites: list[dict], now: float):
        t = self.site_table
        t.setSortingEnabled(False)
        t.setRowCount(len(sites))
        for r, s in enumerate(sites):
            cells = [(f"{s['system_id']:03X}", None, False), (str(s["rfss"]), s["rfss"], True),
                     (str(s["site"]), s["site"], True),
                     (_mhz(s.get("freq")) or p25.channel_str(s.get("channel")), s.get("freq"), True),
                     (_ago(s.get("last"), now), s.get("last"), True)]
            self._set_cells(t, r, cells)
        t.setSortingEnabled(True)
