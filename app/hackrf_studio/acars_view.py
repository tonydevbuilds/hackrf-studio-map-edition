"""ACARS tab: short text messages between airliners and their airlines (VHF AM,
129-137 MHz).  Shows each message with flight, registration, label meaning and
text, a per-aircraft summary, and puts aircraft that report a position on the
map.  Receive only.

The app owns the radio: it listens to startRequested(channels) (dicts with an
absolute "freq" in Hz), tunes (decoders.acars.plan_tuning picks a centre and a
sample rate), feeds a decoders.acars.AcarsReceiver, hands its messages to the
shared AcarsTracker and calls refresh(stats) about twice a second.
"""
from __future__ import annotations

import csv
import datetime as _dt
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .decoders import acars
from .decoders import acars_labels

INTRO = ("<b>ACARS</b> (aircraft data link, 129-137 MHz AM): airliners and their airlines swap short "
         "operational texts: position and weather reports, gate and fuel reports, clearances. Shows the "
         "flight, the aircraft registration, what the label means and the text. Aircraft that report a "
         "position appear on the map. Receive only.")

HELP = ("<b>Antenna</b>: an airband antenna (118-137 MHz), or the telescopic one pulled out to about "
        "55 cm (a quarter wave), vertical, as high and clear of buildings as you can. "
        "<b>Range</b>: aircraft in the air are heard up to about 200 miles away; aircraft on the ground "
        "only from a few miles (near an airport you hear gate and taxi traffic). "
        "<b>What to expect</b>: messages are short and bursty; 131.550 MHz is the busiest channel. Many "
        "texts are airline codes; labels such as H1 (onboard systems), Q0 (link test), 5Z (airline "
        "downlink), SA (media advisory), _d (no-information acknowledgement) are explained in the list. "
        "Some 136.x channels carry VDL Mode 2 (digital, a different system) in parts of the US; those "
        "bursts don't decode here.")

MSG_COLS = ["Time", "Freq (MHz)", "Dir", "Flight", "Registration", "Label", "Meaning", "Text", "Level (dBFS)"]
AC_COLS = ["Registration", "Flight", "Last heard", "Messages", "Last label", "Position", "Altitude (ft)",
           "Route", "Freq (MHz)", "Last text"]
MAX_MSG_ROWS = 2000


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


def _one_line(text: str, n: int = 140) -> str:
    t = " ⏎ ".join(s for s in (text or "").splitlines() if s.strip())
    return t if len(t) <= n else t[:n - 1] + "…"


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


def message_details(m: dict) -> str:
    """Plain-text description of one message (details pane and text log)."""
    p = m.get("parsed") or {}
    lines = [
        f"Time:          {_ts_full(m.get('time'))}",
        f"Frequency:     {m.get('freq', 0) / 1e6:.3f} MHz" if m.get("freq") else "Frequency:     ",
        f"Direction:     {'aircraft → ground' if m.get('direction') == 'air->ground' else 'ground → aircraft'}",
        f"Registration:  {m.get('registration', '')}",
        f"Flight:        {m.get('flight', '')}",
        f"Label:         {m.get('label', '')}  ({m.get('label_name', '')})",
        f"Mode:          {m.get('mode', '')}    Block id: {m.get('block_id', '')}    "
        f"Ack: {m.get('ack', '')}    Message no: {m.get('msg_no', '')}",
    ]
    chk = "OK" if m.get("crc_ok", True) else "FAILED (text may be garbled)"
    if m.get("crc_ok", True) and m.get("corrected_bits"):
        chk += f" after correcting {m['corrected_bits']} bit(s)"
    if m.get("blocks", 1) > 1:
        chk += f"; joined from {m['blocks']} blocks"
    lines.append(f"Check (CRC):   {chk}")
    if m.get("level_db") is not None:
        lines.append(f"Level:         {m['level_db']:.1f} dBFS" + (f", SNR {m['snr_db']:.0f} dB"
                                                                  if m.get("snr_db") is not None else ""))
    if p.get("lat") is not None:
        what = "Ground station" if p.get("kind") == "ground_station" else "Position"
        s = f"{what}:      {p['lat']:.4f}, {p['lon']:.4f}"
        if p.get("alt") is not None:
            s += f"   altitude {p['alt']} ft"
        if p.get("format"):
            s += f"   [{p['format']}]"
        lines.append(s)
    if p.get("origin") or p.get("destination"):
        lines.append(f"Route:         {p.get('origin', '?')} → {p.get('destination', '?')}")
    if p.get("station"):
        lines.append(f"Station:       {p['station']}")
    lines.append("")
    lines.append(m.get("text") or "(no text)")
    return "\n".join(lines)


class AcarsView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(list)       # [{"freq": Hz, "label": str}]
    stopRequested = QtCore.Signal()
    showOnMap = QtCore.Signal(float, float)    # lat, lon

    def __init__(self, tracker: acars.AcarsTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_seq = 0
        self._revs: dict[int, int] = {}
        self._msgs_by_seq: dict[int, dict] = {}
        self._last_ac_t = 0.0
        self._stats: dict | None = None

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left: channels, start/stop, counters, help ---------------------------------
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lv.addWidget(intro)

        g = QtWidgets.QGroupBox("US ACARS channels")
        grid = QtWidgets.QGridLayout(g)
        self.all_box = QtWidgets.QCheckBox("All")
        self.all_box.setTristate(False)
        self.all_box.clicked.connect(self._all_clicked)
        grid.addWidget(self.all_box, 0, 0, 1, 2)
        saved = str(settings.value("acars_channels", "") or "")
        chosen = {s for s in saved.split(",") if s} if saved else {f"{f / 1e6:.3f}" for f in acars.MAIN_CHANNELS}
        self.chan_boxes: list[tuple[float, QtWidgets.QCheckBox]] = []
        self.chan_counts: dict[float, QtWidgets.QLabel] = {}
        for i, c in enumerate(acars.US_CHANNELS):
            f = float(c["freq"])
            cb = QtWidgets.QCheckBox(f"{f / 1e6:.3f} MHz")
            cb.setChecked(f"{f / 1e6:.3f}" in chosen)
            cb.setToolTip(c.get("note", ""))
            cb.toggled.connect(self._selection_changed)
            note = QtWidgets.QLabel(c.get("note", ""))
            note.setStyleSheet("color: #9e9e9e")
            cnt = QtWidgets.QLabel("")
            cnt.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            grid.addWidget(cb, i + 1, 0)
            grid.addWidget(note, i + 1, 1)
            grid.addWidget(cnt, i + 1, 2)
            self.chan_boxes.append((f, cb))
            self.chan_counts[f] = cnt
        lv.addWidget(g)

        self.span_lbl = QtWidgets.QLabel("")
        self.span_lbl.setWordWrap(True)
        lv.addWidget(self.span_lbl)

        self.run_btn = QtWidgets.QPushButton("▶ Start ACARS receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        lv.addWidget(self.run_btn)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        lv.addWidget(self.counts_lbl)

        self.hide_empty = QtWidgets.QCheckBox("Hide empty/ack-only messages")
        self.hide_empty.setToolTip("Hides acknowledgements (_d), link tests (Q0) and blocks without text.")
        self.hide_empty.setChecked(str(settings.value("acars_hide_empty", "true")).lower() == "true")
        self.hide_empty.toggled.connect(self._filter_changed)
        lv.addWidget(self.hide_empty)
        self.show_bad = QtWidgets.QCheckBox("Show messages that failed the check")
        self.show_bad.setToolTip("Blocks whose CRC didn't check (weak signal); their text may be garbled.")
        self.show_bad.setChecked(str(settings.value("acars_show_bad", "false")).lower() == "true")
        self.show_bad.toggled.connect(self._filter_changed)
        lv.addWidget(self.show_bad)

        help_lbl = QtWidgets.QLabel(HELP)
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: #9e9e9e")
        lv.addWidget(help_lbl)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMaximumWidth(440)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        # ---- right: messages + details, aircraft ---------------------------------------
        right = QtWidgets.QVBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.msg_table = _table(MSG_COLS, sortable=False)
        self.msg_table.horizontalHeader().setSectionResizeMode(7, QtWidgets.QHeaderView.Stretch)
        self.msg_table.horizontalHeader().setStretchLastSection(False)
        self.msg_table.itemSelectionChanged.connect(self._msg_selected)
        self.msg_table.cellDoubleClicked.connect(self._msg_activated)
        self.msg_table.setToolTip("Newest first. Double-click a message with a position to show it on the map.")
        split.addWidget(self.msg_table)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Select a message to see all of it.")
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.details.setFont(mono)
        split.addWidget(self.details)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        self.tabs.addTab(split, "✉ Messages")
        self.ac_table = _table(AC_COLS)
        self.ac_table.cellDoubleClicked.connect(self._ac_activated)
        self.ac_table.setToolTip("Double-click an aircraft with a position to show it on the map.")
        self.tabs.addTab(self.ac_table, "✈ Aircraft")
        right.addWidget(self.tabs, 1)

        bar = QtWidgets.QHBoxLayout()
        map_btn = QtWidgets.QPushButton("🗺 Show on map")
        map_btn.setToolTip("Shows the selected aircraft or message (or the newest position) on the map.")
        map_btn.clicked.connect(self._map_clicked)
        save = QtWidgets.QPushButton("💾 Save log…")
        save.setToolTip("Saves every message heard so far as text or CSV.")
        save.clicked.connect(self._save_clicked)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(map_btn)
        bar.addWidget(save)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)

        self._selection_changed()

    # ---- selection -----------------------------------------------------------------
    def selected_channels(self) -> list[dict]:
        return [{"freq": f, "label": f"ACARS {f / 1e6:.3f} MHz"} for f, cb in self.chan_boxes if cb.isChecked()]

    def _all_clicked(self, on: bool):
        for _f, cb in self.chan_boxes:
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self._selection_changed()

    def _selection_changed(self, *_):
        chans = self.selected_channels()
        self.settings.setValue("acars_channels", ",".join(f"{c['freq'] / 1e6:.3f}" for c in chans))
        self.all_box.blockSignals(True)
        self.all_box.setChecked(len(chans) == len(self.chan_boxes))
        self.all_box.blockSignals(False)
        if not chans:
            self.span_lbl.setText("<span style='color:#ffab91'>Pick at least one channel.</span>")
            self.run_btn.setEnabled(self.running)
            return
        try:
            centre, fs, _ = acars.plan_tuning(chans)
        except ValueError:
            self.span_lbl.setText("<span style='color:#ffab91'>These channels don't fit in one tuning.</span>")
            self.run_btn.setEnabled(self.running)
            return
        n = len(chans)
        self.span_lbl.setText(f"{n} channel{'s' if n != 1 else ''}: tuned to {centre / 1e6:.3f} MHz at "
                              f"{fs / 1e6:g} Msps"
                              + (" (all 12 channels need 10 Msps; more CPU)" if fs >= 10e6 else ""))
        self.run_btn.setEnabled(True)

    def _filter_changed(self, *_):
        self.settings.setValue("acars_hide_empty", self.hide_empty.isChecked())
        self.settings.setValue("acars_show_bad", self.show_bad.isChecked())
        self._rebuild_messages()

    # ---- run ----------------------------------------------------------------------
    def _toggled(self, on: bool):
        if on:
            chans = self.selected_channels()
            if not chans:
                self.set_running(False)
                return
            self.startRequested.emit(chans)
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = bool(on)
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(self.running)
        self.run_btn.setText("■ Stop ACARS receiver" if self.running else "▶ Start ACARS receiver")
        self.run_btn.blockSignals(False)
        self.all_box.setEnabled(not self.running)
        for _f, cb in self.chan_boxes:
            cb.setEnabled(not self.running)
        if not self.running:
            self._stats = None
            self._selection_changed()
        self._update_counts()

    # ---- map ------------------------------------------------------------------------
    def _msg_position(self, row: int):
        it = self.msg_table.item(row, 0) if row >= 0 else None
        if it is None:
            return None
        m = self._msgs_by_seq.get(it.data(QtCore.Qt.UserRole))
        p = (m or {}).get("parsed") or {}
        if p.get("lat") is not None:
            return p["lat"], p["lon"]
        return None

    def _msg_activated(self, row: int, _col: int):
        pos = self._msg_position(row)
        if pos:
            self.showOnMap.emit(float(pos[0]), float(pos[1]))

    def _ac_activated(self, row: int, _col: int):
        it = self.ac_table.item(row, 0)
        pos = it.data(QtCore.Qt.UserRole + 1) if it else None
        if pos:
            self.showOnMap.emit(float(pos[0]), float(pos[1]))

    def _map_clicked(self):
        if self.tabs.currentIndex() == 1:
            row = self.ac_table.currentRow()
            if row >= 0:
                it = self.ac_table.item(row, 0)
                pos = it.data(QtCore.Qt.UserRole + 1) if it else None
                if pos:
                    self.showOnMap.emit(float(pos[0]), float(pos[1]))
                    return
        else:
            pos = self._msg_position(self.msg_table.currentRow())
            if pos:
                self.showOnMap.emit(float(pos[0]), float(pos[1]))
                return
        ps = sorted(self.tracker.positions(), key=lambda p: -(p["time"] or 0))
        if ps:
            self.showOnMap.emit(float(ps[0]["lat"]), float(ps[0]["lon"]))

    # ---- log --------------------------------------------------------------------------
    def _save_clicked(self):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path, flt = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save ACARS log", f"acars-{stamp}.txt", "Text (*.txt);;CSV (*.csv)")
        if not path:
            return
        try:
            n = self.save_log(path, csv_format=path.lower().endswith(".csv") or "CSV" in flt)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "ACARS", f"Couldn't save the log:\n{e}")
            return
        self.stat.setText(f"Saved {n} messages to {path}")

    def save_log(self, path: str, csv_format: bool | None = None) -> int:
        """Writes every message (oldest first) as text or CSV; returns how many."""
        if csv_format is None:
            csv_format = path.lower().endswith(".csv")
        msgs = list(reversed(self.tracker.snapshot()["messages"]))
        if csv_format:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "freq_mhz", "direction", "mode", "registration", "flight", "label",
                            "label_meaning", "block_id", "msg_no", "crc_ok", "level_dbfs", "lat", "lon",
                            "alt_ft", "text"])
                for m in msgs:
                    p = m.get("parsed") or {}
                    w.writerow([_ts_full(m.get("time")), f"{(m.get('freq') or 0) / 1e6:.3f}", m.get("direction", ""),
                                m.get("mode", ""), m.get("registration", ""), m.get("flight", ""), m.get("label", ""),
                                m.get("label_name", ""), m.get("block_id", ""), m.get("msg_no", ""),
                                int(bool(m.get("crc_ok", True))), m.get("level_db", ""), p.get("lat", ""),
                                p.get("lon", ""), p.get("alt", ""), m.get("text", "")])
        else:
            with open(path, "w", encoding="utf-8") as fh:
                for m in msgs:
                    fh.write(message_details(m))
                    fh.write("\n" + "-" * 72 + "\n")
        return len(msgs)

    def _clear(self):
        self.tracker.clear()
        self.msg_table.setRowCount(0)
        self.ac_table.setRowCount(0)
        self.details.clear()
        self._version = -1
        self._last_seq = 0
        self._revs.clear()
        self._msgs_by_seq.clear()
        self._update_counts()

    # ---- refresh --------------------------------------------------------------------------
    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: AcarsReceiver.stats())."""
        if stats is not None:
            self._stats = stats
        now = time.time()
        version = self.tracker.version
        if version != self._version:
            snap = self.tracker.snapshot()
            self._version = version
            self._update_messages(snap["messages"])
            self._fill_aircraft(snap["aircraft"], now)
            self._last_ac_t = now
        elif now - self._last_ac_t > 10.0:
            self._fill_aircraft(self.tracker.snapshot()["aircraft"], now)
            self._last_ac_t = now
        self._update_counts()

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            n_ac = len(self.tracker.aircraft)
            n_pos = sum(1 for a in self.tracker.aircraft.values() if a.get("lat") is not None)
        parts = [f"{c.get('messages', 0)} message{'s' if c.get('messages', 0) != 1 else ''} "
                 f"({c.get('downlinks', 0)} from aircraft, {c.get('uplinks', 0)} to aircraft), "
                 f"{c.get('crc_failed', 0)} failed the check",
                 f"{n_ac} aircraft, {n_pos} with a position"]
        st = self._stats
        if self.running and st:
            parts.append(f"bursts heard {st.get('bursts', 0)}, repaired {st.get('corrected', 0)}, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
            for ch in st.get("channels", []):
                f = float(ch.get("freq") or 0.0)
                near = min(self.chan_counts, key=lambda x: abs(x - f))
                if abs(near - f) < 1e3:
                    self.chan_counts[near].setText(f"{ch.get('messages', 0)} msg")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{c.get('messages', 0)} messages · {n_ac} aircraft")

    def _visible(self, m: dict) -> bool:
        if not m.get("crc_ok", True) and not self.show_bad.isChecked():
            return False
        if self.hide_empty.isChecked() and acars_labels.is_empty_message(m):
            return False
        return True

    def _row_values(self, m: dict) -> list[str]:
        lvl = m.get("level_db")
        return [_ts(m.get("time")), f"{(m.get('freq') or 0) / 1e6:.3f}",
                "↓" if m.get("direction") == "air->ground" else "↑",
                m.get("flight", ""), m.get("registration", ""), m.get("label", ""), m.get("label_name", ""),
                _one_line(m.get("text", "")), "" if lvl is None else f"{lvl:.1f}"]

    def _set_row(self, r: int, m: dict):
        vals = self._row_values(m)
        bad = not m.get("crc_ok", True)
        tip_dir = "from the aircraft" if m.get("direction") == "air->ground" else "to the aircraft"
        for c, v in enumerate(vals):
            it = self.msg_table.item(r, c)
            if it is None:
                it = QtWidgets.QTableWidgetItem()
                self.msg_table.setItem(r, c, it)
            it.setText(v)
            if c == 0:
                it.setData(QtCore.Qt.UserRole, m["seq"])
            if c == 2:
                it.setToolTip(tip_dir)
            if bad:
                it.setForeground(QtGui.QColor("#ef9a9a"))
            elif c == 7 and (m.get("parsed") or {}).get("kind") == "position":
                it.setForeground(QtGui.QColor("#a5d6a7"))
                it.setToolTip("Carries a position: double-click to show it on the map")

    def _update_messages(self, msgs: list[dict]):
        """msgs newest first.  New ones go on top; joined (multi-block) ones are updated in place."""
        for m in msgs:
            self._msgs_by_seq[m["seq"]] = m
        changed = {m["seq"] for m in msgs
                   if m["seq"] <= self._last_seq and self._revs.get(m["seq"], 0) != m.get("rev", 0)}
        new = [m for m in msgs if m["seq"] > self._last_seq]
        t = self.msg_table
        t.setUpdatesEnabled(False)
        if changed:
            for r in range(t.rowCount()):
                it = t.item(r, 0)
                s = it.data(QtCore.Qt.UserRole) if it else None
                if s in changed:
                    self._set_row(r, self._msgs_by_seq[s])
        for m in reversed(new):                    # oldest first, each inserted on top
            self._revs[m["seq"]] = m.get("rev", 0)
            self._last_seq = max(self._last_seq, m["seq"])
            if not self._visible(m):
                continue
            t.insertRow(0)
            self._set_row(0, m)
        for s in changed:
            self._revs[s] = self._msgs_by_seq[s].get("rev", 0)
        while t.rowCount() > MAX_MSG_ROWS:
            t.removeRow(t.rowCount() - 1)
        live = {m["seq"] for m in msgs}
        if len(self._msgs_by_seq) > len(live) + 500:
            self._msgs_by_seq = {s: v for s, v in self._msgs_by_seq.items() if s in live}
        t.setUpdatesEnabled(True)
        self._msg_selected()

    def _rebuild_messages(self):
        snap = self.tracker.snapshot()["messages"]
        t = self.msg_table
        t.setUpdatesEnabled(False)
        t.setRowCount(0)
        self._msgs_by_seq = {m["seq"]: m for m in snap}
        rows = [m for m in snap if self._visible(m)][:MAX_MSG_ROWS]
        t.setRowCount(len(rows))
        for r, m in enumerate(rows):
            self._set_row(r, m)
            self._revs[m["seq"]] = m.get("rev", 0)
        self._last_seq = max((m["seq"] for m in snap), default=0)
        t.setUpdatesEnabled(True)
        self._version = self.tracker.version

    def _msg_selected(self):
        row = self.msg_table.currentRow()
        it = self.msg_table.item(row, 0) if row >= 0 else None
        m = self._msgs_by_seq.get(it.data(QtCore.Qt.UserRole)) if it else None
        if m is None:
            if row < 0:
                self.details.clear()
            return
        txt = message_details(m)
        if self.details.toPlainText() != txt:
            self.details.setPlainText(txt)

    def _fill_aircraft(self, aircraft: list[dict], now: float):
        t = self.ac_table
        sel = None
        row = t.currentRow()
        if row >= 0 and t.item(row, 0):
            sel = t.item(row, 0).text()
        t.setSortingEnabled(False)
        t.setRowCount(len(aircraft))
        for r, a in enumerate(aircraft):
            pos = f"{a['lat']:.4f}, {a['lon']:.4f}" if a.get("lat") is not None else ""
            route = ""
            if a.get("origin") or a.get("destination"):
                route = f"{a.get('origin') or '?'} → {a.get('destination') or '?'}"
            cells = [(a["registration"], None, False), (a.get("flight", ""), None, False),
                     (_ago(a.get("last"), now), a.get("last"), True),
                     (str(a.get("messages", 0)), a.get("messages", 0), True),
                     (a.get("last_label", ""), None, False), (pos, None, False),
                     ("" if a.get("alt") is None else str(a["alt"]), a.get("alt"), True),
                     (route, None, False),
                     (f"{a['freq'] / 1e6:.3f}" if a.get("freq") else "", a.get("freq"), True),
                     (_one_line(a.get("last_text", ""), 80), None, False)]
            for c, (text, val, num) in enumerate(cells):
                it = t.item(r, c)
                if it is None or isinstance(it, _NumItem) != num:
                    it = _NumItem() if num else QtWidgets.QTableWidgetItem()
                    t.setItem(r, c, it)
                it.setText(text)
                it.setData(QtCore.Qt.UserRole, val if num else text)
            first = t.item(r, 0)
            first.setData(QtCore.Qt.UserRole + 1, (a["lat"], a["lon"]) if pos else None)
            first.setToolTip("Double-click to show on the map" if pos else "No position heard yet")
        t.setSortingEnabled(True)
        if sel:
            for r in range(t.rowCount()):
                if t.item(r, 0) and t.item(r, 0).text() == sel:
                    t.selectRow(r)
                    break
