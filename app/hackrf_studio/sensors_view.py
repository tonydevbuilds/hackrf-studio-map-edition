"""Sensors tab: 433.92 / 915 / 315 MHz ISM-band devices in the spirit of rtl_433 -
weather stations, temperature/humidity sensors, rain and wind gauges, tyre-pressure
(TPMS) sensors, door/window and leak sensors, utility meters - plus a generic view
of any other short-range burst.  Receive only.

The app owns the radio: it listens to startRequested(freq_hz), tunes
(decoders.ism.plan_tuning gives centre, sample rate and the offset of the wanted
frequency), feeds a decoders.ism.IsmReceiver, hands its take_events() to the shared
SensorTracker and calls refresh(receiver.stats()) about twice a second.
"""
from __future__ import annotations

import csv
import datetime as _dt
import time

from PySide6 import QtCore, QtWidgets

from .decoders import ism

INTRO = ("<b>Sensors</b>: weather stations, indoor/outdoor thermometers, rain and wind gauges, "
         "tyre-pressure sensors, door/window and water-leak sensors and utility meters on the "
         "license-free ISM bands, decoded like rtl_433 does. Receive only.")

HELP = ("<b>Antenna</b>: a quarter wave is about <b>17 cm</b> at 433 MHz, <b>8 cm</b> at 915 MHz and "
        "<b>24 cm</b> at 315 MHz (pull the telescopic antenna out to that length). "
        "<b>Be patient</b>: most sensors send every 15-60 seconds, some only when a reading changes. "
        "<b>Tyre sensors</b> (TPMS, 315 MHz in the US, 433 MHz in Europe) mostly transmit while the car "
        "is moving, or for a minute after it starts. Sensors you don't own show up too - that's normal, "
        "the band is shared by the whole neighbourhood. "
        "<b>Remotes</b> are named by type only: their codes are never shown or kept. "
        "<b>Unknown signals</b> are bursts no decoder recognised (other remotes, doorbells, other brands): "
        "their timing and bits are shown so you can tell them apart.")

CUSTOM = "Custom…"
DEV_COLS = ["Model", "ID", "Ch", "Type", "Temperature", "Humidity", "Readings", "Battery", "Last seen",
            "Count", "RSSI (dB)", "Offset (kHz)"]
LOG_COLS = ["Time", "Model", "ID", "Ch", "Readings", "Battery", "Modulation", "RSSI (dB)", "SNR (dB)",
            "Offset (kHz)", "Raw"]
UNK_COLS = ["Time", "Modulation", "Offset (kHz)", "Duration (ms)", "Pulses", "Pulse widths (µs)",
            "Gap widths (µs)", "Guess", "Bits", "RSSI (dB)"]
REM_COLS = ["Type", "Code", "Length", "Presses", "Last seen", "RSSI (dB)", "Offset (kHz)"]
MAX_LOG_ROWS = 3000
MAX_UNK_ROWS = 1000

KIND_LABEL = {"weather": "Weather", "tpms": "Tyre (TPMS)", "security": "Security / remote",
              "meter": "Meter", "remote": "Remote / key fob", "unknown": "Unknown"}

# fields shown in their own columns or not as readings
_SKIP = {"temperature_C", "humidity", "battery_ok", "mic"}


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


def fmt_temp(c) -> str:
    if c is None:
        return ""
    c = float(c)
    return f"{c * 9 / 5 + 32:.1f} °F / {c:.1f} °C"


def fmt_battery(v) -> str:
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f in (0.0, 1.0):
        return "OK" if f else "LOW"
    return f"{100 * f:.0f}%"


def _num(v, nd=1) -> str:
    if isinstance(v, float):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{v:.0f}"
    return str(v)


def readings(fields: dict, with_temp_hum: bool = False) -> str:
    """Human-readable summary of an event's fields (imperial first, metric second)."""
    f = fields or {}
    out = []
    if with_temp_hum:
        if f.get("temperature_C") is not None:
            out.append(fmt_temp(f["temperature_C"]))
        if f.get("humidity") is not None:
            out.append(f"{_num(f['humidity'], 0)}% RH")
    done = set(_SKIP)
    for k in ("temperature_2_C", "temperature_1_C"):
        if f.get(k) is not None:
            out.append(f"{k[:-2].replace('_', ' ')} {fmt_temp(f[k])}")
            done.add(k)
    if f.get("wind_avg_km_h") is not None:
        w = float(f["wind_avg_km_h"])
        out.append(f"wind {w / 1.609344:.1f} mph ({w:.1f} km/h)")
    if f.get("wind_max_km_h") is not None:
        w = float(f["wind_max_km_h"])
        out.append(f"gust {w / 1.609344:.1f} mph ({w:.1f} km/h)")
    if f.get("wind_dir_deg") is not None:
        out.append(f"from {_num(f['wind_dir_deg'], 0)}°")
    if f.get("rain_mm") is not None:
        r = float(f["rain_mm"])
        out.append(f"rain {r / 25.4:.2f} in ({r:.1f} mm)")
    if f.get("rain_rate_mm_h") is not None:
        r = float(f["rain_rate_mm_h"])
        out.append(f"rain rate {r / 25.4:.2f} in/h")
    if f.get("pressure_kPa") is not None:
        p = float(f["pressure_kPa"])
        out.append(f"tyre {p / 6.894757:.1f} psi ({p:.0f} kPa)")
    if f.get("pressure_hPa") is not None:
        p = float(f["pressure_hPa"])
        out.append(f"baro {p * 0.02953:.2f} inHg ({p:.1f} hPa)")
    if f.get("light_lux") is not None:
        out.append(f"light {_num(f['light_lux'], 0)} lux")
    if f.get("uvi") is not None:
        out.append(f"UV index {_num(f['uvi'])}")
    done |= {"wind_avg_km_h", "wind_max_km_h", "wind_dir_deg", "rain_mm", "rain_rate_mm_h", "pressure_kPa",
             "pressure_hPa", "light_lux", "uvi", "uv"}
    for k, v in f.items():
        if k in done or v is None or v == "":
            continue
        out.append(f"{k.replace('_', ' ')} {_num(v)}")
    return ", ".join(out)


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
    t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.setWordWrap(False)
    t.setSortingEnabled(sortable)
    return t


def _item(text: str, value=None) -> QtWidgets.QTableWidgetItem:
    it = _NumItem(text)
    it.setData(QtCore.Qt.UserRole, value if value is not None else (text or None))
    return it


def _khz(hz) -> tuple[str, float | None]:
    if hz is None:
        return "", None
    return f"{float(hz) / 1e3:+.1f}", float(hz) / 1e3


class SensorsView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(float)      # frequency of interest, Hz
    stopRequested = QtCore.Signal()
    showUnknownChanged = QtCore.Signal(bool)   # the app may pass it to IsmReceiver.show_unknown

    def __init__(self, tracker: ism.SensorTracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        self._version = -1
        self._last_log_seq = 0
        self._last_unk_seq = 0
        self._last_dev_t = 0.0
        self._stats: dict | None = None

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left: band, start/stop, counters, help -----------------------------------
        left = QtWidgets.QWidget()
        left.setMaximumWidth(400)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lv.addWidget(intro)

        g = QtWidgets.QGroupBox("Band")
        form = QtWidgets.QGridLayout(g)
        self.band = QtWidgets.QComboBox()
        for name, f in ism.BANDS.items():
            self.band.addItem(name, f)
        self.band.addItem(CUSTOM, None)
        saved = str(settings.value("sensors_band", "433.92 MHz") or "433.92 MHz")
        i = self.band.findText(saved)
        self.band.setCurrentIndex(i if i >= 0 else 0)
        self.custom_mhz = QtWidgets.QDoubleSpinBox()
        self.custom_mhz.setRange(1.0, 6000.0)
        self.custom_mhz.setDecimals(3)
        self.custom_mhz.setSingleStep(0.1)
        self.custom_mhz.setSuffix(" MHz")
        try:
            self.custom_mhz.setValue(float(settings.value("sensors_custom_mhz", 868.3) or 868.3))
        except (TypeError, ValueError):
            self.custom_mhz.setValue(868.3)
        form.addWidget(self.band, 0, 0)
        form.addWidget(self.custom_mhz, 0, 1)
        self.band_lbl = QtWidgets.QLabel("")
        self.band_lbl.setWordWrap(True)
        self.band_lbl.setStyleSheet("color: #9e9e9e")
        form.addWidget(self.band_lbl, 1, 0, 1, 2)
        self.band.currentIndexChanged.connect(self._selection_changed)
        self.custom_mhz.valueChanged.connect(self._selection_changed)
        lv.addWidget(g)

        self.unknown_cb = QtWidgets.QCheckBox("Show unknown signals")
        self.unknown_cb.setToolTip("List bursts that no decoder recognised, with their timing and bits "
                                   "(like rtl_433 -A).")
        self.unknown_cb.setChecked(str(settings.value("sensors_show_unknown", "true")).lower() == "true")
        self.unknown_cb.toggled.connect(self._unknown_toggled)
        lv.addWidget(self.unknown_cb)

        self.run_btn = QtWidgets.QPushButton("▶ Start sensor receiver")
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
        scroll.setMaximumWidth(420)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        h.addWidget(scroll)

        # ---- right: devices, log, unknown ---------------------------------------------
        right = QtWidgets.QVBoxLayout()
        self.tabs = QtWidgets.QTabWidget()
        self.dev_table = _table(DEV_COLS)
        self.dev_table.horizontalHeader().setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
        self.dev_table.horizontalHeader().setStretchLastSection(False)
        self.tabs.addTab(self.dev_table, "🌡 Devices")
        self.log_table = _table(LOG_COLS, sortable=False)
        self.tabs.addTab(self.log_table, "📜 Log")
        self.unk_table = _table(UNK_COLS, sortable=False)
        self.tabs.addTab(self.unk_table, "❓ Unknown")
        self.rem_table = _table(REM_COLS)
        self.rem_table.setToolTip("Remotes and key fobs, by type. Their codes are never shown or kept.")
        self.tabs.addTab(self.rem_table, "🔑 Remotes")
        right.addWidget(self.tabs, 1)
        bar = QtWidgets.QHBoxLayout()
        exp_dev = QtWidgets.QPushButton("Export devices…")
        exp_dev.setToolTip("Save the device list as CSV.")
        exp_dev.clicked.connect(self._export_devices)
        exp_log = QtWidgets.QPushButton("Export log…")
        exp_log.setToolTip("Save every decoded reading as CSV.")
        exp_log.clicked.connect(self._export_log)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(exp_dev)
        bar.addWidget(exp_log)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)

        self._selection_changed()
        self._unknown_toggled(self.unknown_cb.isChecked())

    # ---- selection -----------------------------------------------------------------------
    def selected_frequency(self) -> float:
        f = self.band.currentData()
        if f is None:
            return round(self.custom_mhz.value() * 1e6, 1)
        return float(f)

    def show_unknown(self) -> bool:
        return self.unknown_cb.isChecked()

    def _selection_changed(self, *_):
        custom = self.band.currentData() is None
        self.custom_mhz.setVisible(custom)
        self.settings.setValue("sensors_band", self.band.currentText())
        self.settings.setValue("sensors_custom_mhz", self.custom_mhz.value())
        f = self.selected_frequency()
        try:
            centre, fs, _off = ism.plan_tuning(f)
            self.band_lbl.setText(f"Listens to {f / 1e6:.3f} MHz ± {0.25 * fs / 1e3:.0f} kHz or more "
                                  f"(tuned to {centre / 1e6:.3f} MHz at {fs / 1e6:g} Msps, "
                                  "off-centre to keep the HackRF's DC spike away).")
        except (ValueError, TypeError):
            self.band_lbl.setText("")
        if custom:
            self.band_lbl.setText(self.band_lbl.text() + " 345 MHz security sensors and 868 MHz "
                                  "European devices decode if their protocol is one of the supported ones.")

    def _unknown_toggled(self, on: bool):
        self.settings.setValue("sensors_show_unknown", bool(on))
        self.tabs.setTabVisible(self.tabs.indexOf(self.unk_table), bool(on))
        self.showUnknownChanged.emit(bool(on))

    # ---- run ----------------------------------------------------------------------------------
    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(float(self.selected_frequency()))
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop sensor receiver" if on else "▶ Start sensor receiver")
        self.run_btn.blockSignals(False)
        self.band.setEnabled(not on)
        self.custom_mhz.setEnabled(not on)
        if not on:
            self._stats = None
        self._update_counts()

    def _clear(self):
        self.tracker.clear()
        self.dev_table.setRowCount(0)
        self.log_table.setRowCount(0)
        self.unk_table.setRowCount(0)
        self.rem_table.setRowCount(0)
        self._version = -1
        self._last_log_seq = 0
        self._last_unk_seq = 0
        self._update_counts()

    # ---- refresh ----------------------------------------------------------------------------
    def refresh(self, stats: dict | None = None):
        """Called by the app about twice a second (stats: IsmReceiver.stats())."""
        if stats is not None:
            self._stats = stats
        now = time.time()
        version = self.tracker.version
        if version != self._version:
            snap = self.tracker.snapshot()
            self._version = version
            self._add_log(snap["log"])
            if self.unknown_cb.isChecked():
                self._add_unknown(snap["unknown"])
            self._fill_devices(snap["devices"], now)
            self._last_dev_t = now
        elif now - self._last_dev_t > 10.0:
            self._fill_devices(self.tracker.snapshot()["devices"], now)     # refresh "x s ago"
            self._last_dev_t = now
        self._update_counts()

    def _update_counts(self):
        with self.tracker.lock:
            c = dict(self.tracker.counts)
            n = len(self.tracker.devices)
        parts = [f"{n} device{'s' if n != 1 else ''}",
                 f"{c.get('decoded', 0)} reading{'s' if c.get('decoded', 0) != 1 else ''}, "
                 f"{c.get('unknown', 0)} unknown burst{'s' if c.get('unknown', 0) != 1 else ''}"]
        st = self._stats
        if self.running and st:
            parts.append(f"bursts heard {st.get('bursts', 0)}, noise floor {st.get('noise_floor_dbfs', '?')} dBFS, "
                         f"CPU {100 * st.get('cpu_s_per_s', 0.0):.0f}%")
            if st.get("dropped_blocks"):
                parts.append(f"<span style='color:#ffab91'>{st['dropped_blocks']} blocks dropped (CPU)</span>")
        elif not self.running:
            parts.insert(0, "Not listening")
        self.counts_lbl.setText("<br>".join(parts))
        self.stat.setText(f"{n} devices · {c.get('decoded', 0)} readings")

    def _fill_devices(self, devs: list[dict], now: float):
        self._fill_remotes([d for d in devs if d.get("kind") == "remote"], now)
        devs = [d for d in devs if d.get("kind") != "remote"]
        t = self.dev_table
        sort_col = t.horizontalHeader().sortIndicatorSection()
        sort_ord = t.horizontalHeader().sortIndicatorOrder()
        t.setSortingEnabled(False)
        t.setRowCount(len(devs))
        for r, d in enumerate(devs):
            f = d.get("fields", {})
            tc = f.get("temperature_C")
            hum = f.get("humidity")
            ko, kv = _khz(d.get("freq_offset_hz"))
            cells = [
                _item(str(d.get("model", ""))),
                _item("" if d.get("id") is None else str(d["id"]), d.get("id")),
                _item("" if d.get("channel") is None else str(d.get("channel")), d.get("channel")),
                _item(KIND_LABEL.get(d.get("kind", ""), str(d.get("kind", "")))),
                _item(fmt_temp(tc), tc),
                _item("" if hum is None else f"{_num(hum, 0)}%", hum),
                _item(readings(f)),
                _item(fmt_battery(f.get("battery_ok")), f.get("battery_ok")),
                _item(_ago(d.get("last_seen"), now), d.get("last_seen")),
                _item(str(d.get("count", 0)), d.get("count", 0)),
                _item("" if d.get("rssi_db") is None else f"{d['rssi_db']:.1f}", d.get("rssi_db")),
                _item(ko, kv),
            ]
            if f.get("battery_ok") == 0:
                cells[7].setForeground(QtCore.Qt.red)
            for c, it in enumerate(cells):
                t.setItem(r, c, it)
        t.setSortingEnabled(True)
        if sort_col >= 0:
            t.sortItems(sort_col, sort_ord)

    def _fill_remotes(self, rems: list[dict], now: float):
        t = self.rem_table
        t.setSortingEnabled(False)
        t.setRowCount(len(rems))
        for r, d in enumerate(rems):
            f = d.get("fields", {})
            ko, kv = _khz(d.get("freq_offset_hz"))
            code = "Rolling (changes every press)" if f.get("code") == "rolling" else "Fixed (same every press)"
            for c, it in enumerate((_item(str(d.get("model", ""))), _item(code),
                                    _item(f"{f.get('bits', '')} bits", f.get("bits")),
                                    _item(str(d.get("count", 0)), d.get("count", 0)),
                                    _item(_ago(d.get("last_seen"), now), d.get("last_seen")),
                                    _item("" if d.get("rssi_db") is None else f"{d['rssi_db']:.1f}", d.get("rssi_db")),
                                    _item(ko, kv))):
                t.setItem(r, c, it)
        t.setSortingEnabled(True)

    def _add_log(self, log: list[dict]):
        new = [e for e in log if e.get("seq", 0) > self._last_log_seq]
        if not new:
            return
        self._last_log_seq = new[-1]["seq"]
        t = self.log_table
        for e in new:               # oldest first, each inserted on top -> newest on top
            f = e.get("fields", {})
            ko, _ = _khz(e.get("freq_offset_hz"))
            t.insertRow(0)
            vals = [_ts(e.get("time")), str(e.get("model", "")), "" if e.get("id") is None else str(e["id"]),
                    "" if e.get("channel") is None else str(e.get("channel")),
                    readings(f, with_temp_hum=True), fmt_battery(f.get("battery_ok")),
                    str(e.get("modulation", "")),
                    "" if e.get("rssi_db") is None else f"{e['rssi_db']:.1f}",
                    "" if e.get("snr_db") is None else f"{e['snr_db']:.1f}", ko, str(e.get("raw", ""))]
            for c, v in enumerate(vals):
                t.setItem(0, c, QtWidgets.QTableWidgetItem(v))
        if t.rowCount() > MAX_LOG_ROWS:
            t.setRowCount(MAX_LOG_ROWS)

    def _add_unknown(self, unk: list[dict]):
        new = [e for e in unk if e.get("seq", 0) > self._last_unk_seq]
        if not new:
            return
        self._last_unk_seq = new[-1]["seq"]
        t = self.unk_table
        for e in new:
            ko, _ = _khz(e.get("freq_offset_hz"))
            t.insertRow(0)
            vals = [_ts(e.get("time")), str(e.get("modulation", "")), ko,
                    "" if e.get("duration_ms") is None else f"{e['duration_ms']:.1f}",
                    str(e.get("pulses", "")), ", ".join(str(v) for v in e.get("pulse_us", []) or []),
                    ", ".join(str(v) for v in e.get("gap_us", []) or []), str(e.get("guess", "")),
                    str(e.get("bits", "")), "" if e.get("rssi_db") is None else f"{e['rssi_db']:.1f}"]
            for c, v in enumerate(vals):
                t.setItem(0, c, QtWidgets.QTableWidgetItem(v))
        if t.rowCount() > MAX_UNK_ROWS:
            t.setRowCount(MAX_UNK_ROWS)

    # ---- export --------------------------------------------------------------------------------
    def _export(self, what: str, saver):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, f"Save sensor {what}", f"sensors-{what}-{stamp}.csv",
                                                        "CSV (*.csv)")
        if not path:
            return
        try:
            n = saver(path)
            self.stat.setText(f"Saved {n} rows to {path}")
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Save failed", str(e))

    def _export_devices(self):
        self._export("devices", self.save_devices_csv)

    def _export_log(self):
        self._export("log", self.save_log_csv)

    @staticmethod
    def _field_keys(rows: list[dict]) -> list[str]:
        keys: list[str] = []
        for r in rows:
            for k in (r.get("fields") or {}):
                if k not in keys:
                    keys.append(k)
        return keys

    def save_devices_csv(self, path: str) -> int:
        devs = self.tracker.snapshot()["devices"]
        keys = self._field_keys(devs)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "id", "channel", "kind", "protocol", "first_seen", "last_seen", "count", "rssi_db",
                        "freq_offset_hz", "raw"] + keys)
            for d in devs:
                f = d.get("fields", {})
                w.writerow([d.get("model"), d.get("id"), d.get("channel"), d.get("kind"), d.get("protocol"),
                            _dt.datetime.fromtimestamp(d["first_seen"]).isoformat(timespec="seconds"),
                            _dt.datetime.fromtimestamp(d["last_seen"]).isoformat(timespec="seconds"),
                            d.get("count"), d.get("rssi_db"), d.get("freq_offset_hz"), d.get("raw")]
                           + [f.get(k, "") for k in keys])
        return len(devs)

    def save_log_csv(self, path: str) -> int:
        snap = self.tracker.snapshot()
        log = snap["log"]
        keys = self._field_keys(log)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "model", "id", "channel", "protocol", "modulation", "rssi_db", "snr_db",
                        "freq_offset_hz", "raw"] + keys)
            for e in log:
                f = e.get("fields", {})
                w.writerow([_dt.datetime.fromtimestamp(e["time"]).isoformat(timespec="seconds"), e.get("model"),
                            e.get("id"), e.get("channel"), e.get("protocol"), e.get("modulation"), e.get("rssi_db"),
                            e.get("snr_db"), e.get("freq_offset_hz"), e.get("raw")] + [f.get(k, "") for k in keys])
        return len(log)
