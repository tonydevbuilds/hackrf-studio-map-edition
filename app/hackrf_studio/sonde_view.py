"""Weather balloons tab: National Weather Service radiosondes (Vaisala RS41 on 400-406 MHz,
Lockheed Martin LMS6-400 and LMS6-1680) on the map, with altitude, climb, wind drift,
temperature/humidity/pressure, burst and predicted landing.  Receive only.

The app owns the radio: it listens to startRequested(requests), calls
decoders.sonde.plan_tuning(requests) -> (centre, fs, channels), tunes, feeds a
decoders.sonde.SondeReceiver(fs, channels), hands its frames to the shared
SondeTracker and calls refresh(rx.stats()) about twice a second.
"""
from __future__ import annotations

import datetime as _dt
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .decoders import sonde

INTRO = ("<b>Weather balloons</b>: the National Weather Service launches a radiosonde from about 90 US "
         "sites twice a day. Each one radios its GPS position, altitude and weather readings every second "
         "while it climbs to about 30 km (100,000 ft), bursts and falls back under a parachute. "
         "This tab finds them, decodes them and shows them on the map. Receive only.")

SONDE_COLS = ["Serial", "Type", "Freq (MHz)", "Altitude", "Climb (m/s)", "Speed (km/h)", "Heading",
              "Temp (°C)", "RH (%)", "Pressure (hPa)", "Sats", "Battery", "Last heard", "Status",
              "Burst altitude", "Predicted landing", "SNR (dB)", "Frames"]
TYPES = [("auto", "Auto (RS41 or LMS6-400)"), ("RS41", "Vaisala RS41"), ("LMS6", "LMS6-400"),
         ("LMS6-1680", "LMS6-1680 (1680 MHz)")]


def launch_times_local(now: _dt.datetime | None = None) -> str:
    """The two daily launch windows (about 11:00 and 23:00 UTC) in local time."""
    now = now or _dt.datetime.now(_dt.timezone.utc)
    today = now.astimezone(_dt.timezone.utc).date()
    parts = []
    for hour in (11, 23):
        a = _dt.datetime(today.year, today.month, today.day, hour, 0, tzinfo=_dt.timezone.utc).astimezone()
        b = a + _dt.timedelta(hours=1)
        parts.append(f"{a.strftime('%I:%M %p').lstrip('0')}-{b.strftime('%I:%M %p').lstrip('0')}")
    tz = _dt.datetime.now().astimezone().tzname() or "local time"
    return f"{parts[0]} and {parts[1]} ({tz})"


def help_text() -> str:
    return (
        f"<b>When</b>: balloons go up about an hour before 00:00 and 12:00 UTC, i.e. around "
        f"<b>{launch_times_local()}</b> (5-6 AM and 5-6 PM Central in winter). A flight lasts about "
        "2 hours, so start listening at launch time. Sites far away are heard only while their balloon is "
        "high up; the nearest launch site is the one you can follow all the way down.<br>"
        "<b>Antenna</b>: anything for 70 cm (400 MHz) works: a ham 2 m/70 cm antenna, or the telescopic one "
        "pulled out to about 18 cm. Outdoors or by a window helps a lot. LMS6-1680 sites need a 1680 MHz "
        "antenna (the telescopic one at about 4.5 cm).<br>"
        "<b>Search</b> watches the whole 400-406 MHz band at once (tunes 403 MHz at 8 Msps) and starts a "
        "decoder on every sonde-like carrier it finds.<br>"
        "<b>The flight</b>: climbing about 5 m/s, a balloon reaches 30-35 km, bursts, and falls at 30-50 m/s "
        "at first, slowing to about 5 m/s near the ground. It usually lands 50-150 km or more from the "
        "launch site, downwind. The predicted landing uses the current descent rate and the winds the "
        "balloon measured on the way up; it gets better as the balloon gets lower.<br>"
        "<b>Chasing</b>: recovering a landed radiosonde is legal, and NWS sondes come with a postage-paid "
        "return mailer. Respect private property, never climb trees or go near power lines, and don't stop "
        "on highways.")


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


def _alt(m) -> str:
    if m is None:
        return ""
    return f"{m:,.0f} m ({m * 3.28084:,.0f} ft)"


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


class SondeView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(list)       # [{"type": "search", "band": "400"}] or [{"freq": Hz, "type": ...}]
    stopRequested = QtCore.Signal()
    showOnMap = QtCore.Signal(float, float)    # lat, lon

    def __init__(self, tracker: sonde.SondeTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_fill = 0.0
        self._log_seq = 0
        self._stats: dict | None = None
        self._carriers_logged: set[int] = set()

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left -------------------------------------------------------------------
        left = QtWidgets.QWidget()
        left.setMaximumWidth(400)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lv.addWidget(intro)

        g = QtWidgets.QGroupBox("Where to listen")
        gl = QtWidgets.QGridLayout(g)
        self.mode_400 = QtWidgets.QRadioButton("Search 400-406 MHz (RS41, LMS6-400)")
        self.mode_400.setToolTip("Tunes 403 MHz at 8 Msps and decodes every sonde it finds in the band.")
        self.mode_1680 = QtWidgets.QRadioButton("Search 1676-1682 MHz (LMS6-1680)")
        self.mode_1680.setToolTip("Tunes 1679 MHz at 8 Msps. Needs a 1680 MHz antenna.")
        self.mode_freq = QtWidgets.QRadioButton("One frequency")
        self.freq_spin = QtWidgets.QDoubleSpinBox()
        self.freq_spin.setRange(400.0, 1700.0)
        self.freq_spin.setDecimals(3)
        self.freq_spin.setSingleStep(0.01)
        self.freq_spin.setSuffix(" MHz")
        self.freq_spin.setValue(float(settings.value("sonde_freq_mhz", 403.0) or 403.0))
        self.type_combo = QtWidgets.QComboBox()
        for key, label in TYPES:
            self.type_combo.addItem(label, key)
        self.type_combo.setCurrentIndex(max(0, self.type_combo.findData(str(settings.value("sonde_type", "auto")))))
        self.mode_group = QtWidgets.QButtonGroup(self)
        for i, b in enumerate((self.mode_400, self.mode_1680, self.mode_freq)):
            self.mode_group.addButton(b, i)
        mode = str(settings.value("sonde_mode", "400") or "400")
        {"400": self.mode_400, "1680": self.mode_1680}.get(mode, self.mode_freq).setChecked(True)
        gl.addWidget(self.mode_400, 0, 0, 1, 2)
        gl.addWidget(self.mode_1680, 1, 0, 1, 2)
        gl.addWidget(self.mode_freq, 2, 0)
        gl.addWidget(self.freq_spin, 2, 1)
        gl.addWidget(self.type_combo, 3, 0, 1, 2)
        self.plan_lbl = QtWidgets.QLabel("")
        self.plan_lbl.setWordWrap(True)
        self.plan_lbl.setStyleSheet("color: #9e9e9e")
        gl.addWidget(self.plan_lbl, 4, 0, 1, 2)
        for w, sig in ((self.mode_400, "toggled"), (self.mode_1680, "toggled"), (self.mode_freq, "toggled"),
                       (self.freq_spin, "valueChanged"), (self.type_combo, "currentIndexChanged")):
            getattr(w, sig).connect(self._selection_changed)
        lv.addWidget(g)

        self.run_btn = QtWidgets.QPushButton("▶ Start")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        lv.addWidget(self.run_btn)
        self.counts_lbl = QtWidgets.QLabel("Not listening")
        self.counts_lbl.setWordWrap(True)
        lv.addWidget(self.counts_lbl)
        self.help_lbl = QtWidgets.QLabel(help_text())
        self.help_lbl.setWordWrap(True)
        self.help_lbl.setStyleSheet("color: #9e9e9e")
        lv.addWidget(self.help_lbl)
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMaximumWidth(420)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        # ---- right ------------------------------------------------------------------
        right = QtWidgets.QVBoxLayout()
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget(0, len(SONDE_COLS))
        self.table.setHorizontalHeaderLabels(SONDE_COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setWordWrap(False)
        self.table.setSortingEnabled(True)
        self.table.cellDoubleClicked.connect(self._row_activated)
        self.table.setToolTip("Double-click a sonde to show it on the map.")
        split.addWidget(self.table)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        split.addWidget(self.log)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        right.addWidget(split, 1)
        bar = QtWidgets.QHBoxLayout()
        self.map_btn = QtWidgets.QPushButton("🗺 Show sonde on map")
        self.map_btn.clicked.connect(self._map_clicked)
        self.land_btn = QtWidgets.QPushButton("🪂 Show predicted landing")
        self.land_btn.clicked.connect(self._landing_clicked)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        for w in (self.map_btn, self.land_btn, clear):
            bar.addWidget(w)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        self._selection_changed()

    # ---- selection ----------------------------------------------------------------------
    def requests(self) -> list[dict]:
        if self.mode_400.isChecked():
            return [{"type": "search", "band": "400"}]
        if self.mode_1680.isChecked():
            return [{"type": "search", "band": "1680"}]
        mhz = self.freq_spin.value()
        typ = str(self.type_combo.currentData())
        if mhz > 1000 and typ != "LMS6-1680":
            typ = "LMS6-1680"
        return [{"freq": round(mhz * 1e6, 1), "type": typ}]

    def _selection_changed(self, *_):
        mode = "400" if self.mode_400.isChecked() else ("1680" if self.mode_1680.isChecked() else "freq")
        self.settings.setValue("sonde_mode", mode)
        self.settings.setValue("sonde_freq_mhz", self.freq_spin.value())
        self.settings.setValue("sonde_type", str(self.type_combo.currentData()))
        single = mode == "freq"
        self.freq_spin.setEnabled(single and not self.running)
        self.type_combo.setEnabled(single and not self.running)
        try:
            centre, fs, _ = sonde.plan_tuning(self.requests())
            self.plan_lbl.setText(f"Tunes {centre / 1e6:.3f} MHz at {fs / 1e6:g} Msps.")
        except ValueError as e:
            self.plan_lbl.setText(str(e))

    # ---- run ----------------------------------------------------------------------------
    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(self.requests())
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop" if on else "▶ Start")
        self.run_btn.blockSignals(False)
        for w in (self.mode_400, self.mode_1680, self.mode_freq):
            w.setEnabled(not on)
        if on:
            req = self.requests()[0]
            what = ("searching 400-406 MHz" if req.get("band") == "400" else
                    "searching 1676-1682 MHz" if req.get("band") == "1680" else
                    f"listening on {req['freq'] / 1e6:.3f} MHz")
            self._log_line(f"Started, {what}.")
        else:
            self._stats = None
            if self._version >= 0:
                self._log_line("Stopped.")
        self._selection_changed()
        self._update_counts()

    # ---- map ------------------------------------------------------------------------------
    def _row_pos(self, row: int, which: int = 1):
        it = self.table.item(row, 0)
        pos = it.data(QtCore.Qt.UserRole + which) if it else None
        return pos

    def _row_activated(self, row: int, _col: int):
        pos = self._row_pos(row)
        if pos:
            self.showOnMap.emit(float(pos[0]), float(pos[1]))

    def _selected_or_newest(self) -> dict | None:
        snap = self.tracker.snapshot(track=False)
        row = self.table.currentRow()
        if row >= 0 and self.table.item(row, 0):
            sn = self.table.item(row, 0).text()
            for s in snap:
                if s["serial"] == sn:
                    return s
        for s in snap:
            if s.get("lat") is not None:
                return s
        return None

    def _map_clicked(self):
        s = self._selected_or_newest()
        if s and s.get("lat") is not None:
            self.showOnMap.emit(float(s["lat"]), float(s["lon"]))

    def _landing_clicked(self):
        s = self._selected_or_newest()
        if s and s.get("prediction"):
            self.showOnMap.emit(float(s["prediction"]["lat"]), float(s["prediction"]["lon"]))

    def _clear(self):
        self.tracker.clear()
        self.table.setRowCount(0)
        self.log.clear()
        self._version = -1
        self._log_seq = 0
        self._carriers_logged.clear()
        self._update_counts()

    # ---- refresh ----------------------------------------------------------------------------
    def _log_line(self, text: str, t: float | None = None):
        self.log.appendPlainText(f"{_ts(t or time.time())}  {text}")

    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: SondeReceiver.stats())."""
        if stats is not None:
            self._stats = stats
            for c in stats.get("carriers", []):
                key = int(round(c["freq"] / 5e3))
                if key not in self._carriers_logged:
                    self._carriers_logged.add(key)
                    self._log_line(f"Carrier at {c['freq'] / 1e6:.4f} MHz ({c['level_db']:.0f} dB above noise), "
                                   "decoding...")
        for e in self.tracker.log_since(self._log_seq):
            self._log_line(e["text"], e["time"])
            self._log_seq = e["seq"]
        now = time.time()
        if self.tracker.version != self._version or now - self._last_fill > 5.0:
            self._version = self.tracker.version
            self._last_fill = now
            self._fill(self.tracker.snapshot(track=False), now)
        self._update_counts()

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            n = len(self.tracker.sondes)
        parts = [f"{n} sonde{'s' if n != 1 else ''}, {c.get('frames', 0)} frames"]
        st = self._stats
        if self.running and st:
            chans = st.get("channels", [])
            parts.append(f"decoding {len(chans)} channel{'s' if len(chans) != 1 else ''}"
                         + (f", {len(st.get('carriers', []))} carriers in the band" if st.get("searching") else ""))
            parts.append(f"syncs {st.get('syncs', 0)}, bad frames {st.get('crc_errors', 0)}, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{n} sondes · {c.get('frames', 0)} frames")

    def _fill(self, sondes: list[dict], now: float):
        t = self.table
        sel = None
        row = t.currentRow()
        if row >= 0 and t.item(row, 0):
            sel = t.item(row, 0).text()
        t.setSortingEnabled(False)
        t.setRowCount(len(sondes))
        for r, s in enumerate(sondes):
            pred = s.get("prediction")
            pred_txt = ""
            if pred:
                eta = pred.get("time")
                kind = {"descent": "", "assumed burst": " (if it bursts at 30 km)", "landed": " (landed)"}.get(
                    pred.get("kind"), "")
                pred_txt = f"{pred['lat']:.4f}, {pred['lon']:.4f}" + (
                    f" at {_ts(eta)}" if eta and pred.get("kind") != "landed" else "") + kind
            speed = s.get("vel_h_ms")
            status = s.get("status", "")
            freq = s.get("freq") if (s.get("freq") or 0) > 1e6 else s.get("sonde_freq")
            cells = [
                (s["serial"], None, False), (s.get("subtype") or s.get("type") or "", None, False),
                (f"{freq / 1e6:.3f}" if freq else "", freq, True),
                (_alt(s.get("alt_m")), s.get("alt_m"), True),
                (f"{s['vel_v_ms']:+.1f}" if s.get("vel_v_ms") is not None else "", s.get("vel_v_ms"), True),
                (f"{speed * 3.6:.0f}" if speed is not None else "", speed, True),
                (f"{s['heading']:.0f}°" if s.get("heading") is not None else "", s.get("heading"), True),
                (f"{s['temp_C']:.1f}" if s.get("temp_C") is not None else "", s.get("temp_C"), True),
                (f"{s['humidity']:.0f}" if s.get("humidity") is not None else "", s.get("humidity"), True),
                (f"{s['pressure_hPa']:.1f}" if s.get("pressure_hPa") is not None else "", s.get("pressure_hPa"), True),
                (str(s.get("sats", "")), s.get("sats"), True),
                (f"{s['batt_V']:.1f} V" if s.get("batt_V") is not None else "", s.get("batt_V"), True),
                (_ago(s.get("last_seen"), now), s.get("last_seen"), True),
                (status, None, False),
                (_alt(s.get("burst_alt")), s.get("burst_alt"), True),
                (pred_txt, None, False),
                (f"{s['snr_db']:.0f}" if s.get("snr_db") is not None else "", s.get("snr_db"), True),
                (str(s.get("frames", 0)), s.get("frames", 0), True),
            ]
            for c, (text, val, num) in enumerate(cells):
                it = t.item(r, c)
                if it is None or isinstance(it, _NumItem) != num:
                    it = _NumItem() if num else QtWidgets.QTableWidgetItem()
                    t.setItem(r, c, it)
                it.setText(text)
                it.setData(QtCore.Qt.UserRole, val if num else text)
                if c == 13:
                    col = {"ascending": "#90caf9", "descending": "#ffcc80", "landed": "#a5d6a7"}.get(status)
                    it.setForeground(QtGui.QColor(col) if col else QtGui.QBrush())
            first = t.item(r, 0)
            has = s.get("lat") is not None
            first.setData(QtCore.Qt.UserRole + 1, (s["lat"], s["lon"]) if has else None)
            first.setData(QtCore.Qt.UserRole + 2, (pred["lat"], pred["lon"]) if pred else None)
            first.setToolTip("Double-click to show on the map" if has else "No position yet")
        t.setSortingEnabled(True)
        if sel:
            for r in range(t.rowCount()):
                if t.item(r, 0) and t.item(r, 0).text() == sel:
                    t.selectRow(r)
                    break
