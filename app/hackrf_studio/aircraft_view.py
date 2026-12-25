"""Map tab: live Leaflet map (Qt WebEngine) of aircraft (ADS-B), ships (AIS), APRS
stations, drones (Remote ID) and Meshtastic nodes (LoRa), with a sortable table for each; the
receiver's location (typed in or live from a GPS, gps.py) and the signal strength heat map
(heatmap.py)."""
from __future__ import annotations

import json
import os
import threading
import time

from PySide6 import QtCore, QtWidgets

from . import gps as G
from . import mappacks, netplanes
from .adsb import AdsbTracker
from .heatmap import HeatLogger, band_power
from .sensormap import SensorMap
from .phones import YOU, Phones

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")

try:
    from PySide6.QtWebEngineCore import (QWebEngineSettings,
                                         QWebEngineUrlRequestInterceptor)
    from PySide6.QtWebEngineWidgets import QWebEngineView
    HAVE_WEBENGINE = True
except Exception:  # pragma: no cover - depends on install
    HAVE_WEBENGINE = False


if HAVE_WEBENGINE:
    class _TileHeaders(QWebEngineUrlRequestInterceptor):
        """Identify the app to tile servers, as their usage policies ask."""

        def interceptRequest(self, info):
            info.setHttpHeader(b"User-Agent", b"HackRFStudio/0.1 (desktop SDR app; Qt WebEngine)")


COLUMNS = ["Callsign", "ICAO", "Altitude (ft)", "Speed (kt)", "Track (°)", "V/S (ft/min)",
           "Distance (NM)", "Latitude", "Longitude", "Msgs", "Seen (s ago)"]
KEYS = ["callsign", "icao", "altitude", "speed", "track", "vrate", "dist", "lat", "lon", "msgs", "age"]
SHIP_COLUMNS = ["Name", "MMSI", "Type", "Flag", "Speed (kn)", "Course (°)", "Status", "Destination",
                "Length (m)", "Latitude", "Longitude", "Msgs", "Seen (s ago)"]
SHIP_KEYS = ["name", "mmsi", "type", "flag", "speed", "course", "status", "destination", "length",
             "lat", "lon", "msgs", "age"]
APRS_COLUMNS = ["Callsign", "Type", "Comment", "Speed (mph)", "Course (°)", "Via", "Latitude", "Longitude",
                "Packets", "Seen (s ago)"]
APRS_KEYS = ["call", "kind", "text", "speed", "course", "via", "lat", "lon", "packets", "age"]
DRONE_COLUMNS = ["Drone ID", "Type", "Status", "Height (m)", "Speed (m/s)", "Heading (°)", "Pilot distance (m)",
                 "Operator ID", "Heard via", "Signal (dBFS)", "Latitude", "Longitude", "Msgs", "Seen (s ago)"]
DRONE_KEYS = ["id", "ua_type", "status", "height", "speed", "track", "pilot_dist", "operator_id", "via", "rssi",
              "lat", "lon", "msgs", "age"]
HEAT_BWS = [("12.5 kHz (walkie-talkie, NFM)", 12.5e3), ("25 kHz", 25e3), ("200 kHz (FM broadcast)", 200e3),
            ("1 MHz", 1e6), ("2 MHz (Wi-Fi/Bluetooth burst)", 2e6), ("6 MHz (TV, video)", 6e6),
            ("20 MHz (Wi-Fi, FPV video)", 20e6)]
MESH_COLUMNS = ["Node", "Name", "Short", "Hardware", "Battery (%)", "SNR (dB)", "Altitude (m)",
                "Latitude", "Longitude", "Heard (s ago)"]
MESH_KEYS = ["id", "name", "short", "hw", "battery", "snr", "alt", "lat", "lon", "age"]
HEAT_FIX_MAX_AGE_S = 5.0      # a sample needs a GPS fix at most this old


class _NumItem(QtWidgets.QTableWidgetItem):
    def __lt__(self, other):
        a, b = self.data(QtCore.Qt.UserRole), other.data(QtCore.Qt.UserRole)
        if a is None:
            return False
        if b is None:
            return True
        return a < b


class AircraftView(QtWidgets.QWidget):
    startRequested = QtCore.Signal()
    stopRequested = QtCore.Signal()
    aisStartRequested = QtCore.Signal()
    aisStopRequested = QtCore.Signal()

    droneStartRequested = QtCore.Signal()
    droneStopRequested = QtCore.Signal()
    _net_done = QtCore.Signal(object, str)      # planes or None, what went wrong
    _pack_done = QtCore.Signal(object, str)     # pack info or None, what went wrong

    def __init__(self, tracker: AdsbTracker, settings: QtCore.QSettings, ships=None, aprs=None, drones=None,
                 parent=None, maps_root: str | None = None):
        super().__init__(parent)
        self.tracker = tracker
        self.ships = ships          # AisTracker
        self.aprs = aprs            # AprsTracker
        self.drones = drones        # remoteid.DroneTracker
        self.mesh = None            # meshtastic.MeshTracker (set by the app)
        self.sondes = None          # sonde.SondeTracker (set by the app)
        self.acars = None           # acars.AcarsTracker (set by the app)
        self.settings = settings
        self._map_ready = False
        self.maps_root = maps_root or mappacks.default_root()
        self._pack_done.connect(self._on_pack_done)
        self.net = netplanes.Feed()
        self._net_busy = False
        self._net_done.connect(self._on_net_planes)
        self._net_timer = QtCore.QTimer(self)
        self._net_timer.timeout.connect(self._net_tick)
        self._net_timer.start(2000)
        self.freq_getter = None     # the app sets it: () -> Hz the radio listens to
        self.gps = G.GpsManager(self)
        self.gps.fixChanged.connect(self._on_fix)
        self.gps.statusChanged.connect(lambda t: self.gps_lbl.setText(t))
        self._home_saved_t = 0.0
        self.heat: HeatLogger | None = None
        self.heat_on = False
        self._heat_t = 0.0
        self._heat_drawn = -1
        self._heat_draw_t = 0.0
        self._last_level = None
        self.sensor_map = SensorMap()
        self._sensors_drawn = 0

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)

        # ---- top bar -------------------------------------------------------
        bar = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("✈ Start ADS-B receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.setToolTip("Tunes the HackRF to 1090 MHz at 4 Msps and decodes aircraft broadcasts.")
        self.run_btn.toggled.connect(lambda on: (self.startRequested if on else self.stopRequested).emit())
        bar.addWidget(self.run_btn)
        self.ais_btn = QtWidgets.QPushButton("⚓ Start AIS receiver")
        self.ais_btn.setCheckable(True)
        self.ais_btn.setToolTip("Tunes the HackRF to the marine AIS channels (161.975 and 162.025 MHz)\n"
                                "and puts ships, base stations and buoys on the map.")
        self.ais_btn.toggled.connect(lambda on: (self.aisStartRequested if on else self.aisStopRequested).emit())
        bar.addWidget(self.ais_btn)
        self.rid_btn = QtWidgets.QPushButton("🛸 Start Remote ID receiver")
        self.rid_btn.setCheckable(True)
        self.rid_btn.setToolTip("Listens for drone Remote ID broadcasts (Bluetooth and Wi-Fi) and puts\n"
                                "drones and their pilots on the map. More options on the Drones tab.")
        self.rid_btn.toggled.connect(lambda on: (self.droneStartRequested if on else self.droneStopRequested).emit())
        bar.addWidget(self.rid_btn)
        bar.addSpacing(16)
        bar.addWidget(QtWidgets.QLabel("Your location  lat"))
        self.lat_edit = QtWidgets.QLineEdit(str(settings.value("home_lat", "")))
        self.lat_edit.setPlaceholderText("e.g. 41.88")
        self.lat_edit.setMaximumWidth(90)
        bar.addWidget(self.lat_edit)
        bar.addWidget(QtWidgets.QLabel("lon"))
        self.lon_edit = QtWidgets.QLineEdit(str(settings.value("home_lon", "")))
        self.lon_edit.setPlaceholderText("e.g. -87.63")
        self.lon_edit.setMaximumWidth(90)
        bar.addWidget(self.lon_edit)
        set_btn = QtWidgets.QPushButton("Set")
        set_btn.setToolTip("Optional. Lets the map show range rings and distances, and\n"
                           "places aircraft faster (single-message position decoding).")
        set_btn.clicked.connect(self.apply_home)
        bar.addWidget(set_btn)
        clear = QtWidgets.QPushButton("Clear lists")
        clear.clicked.connect(self._clear_all)
        bar.addWidget(clear)
        self.packs_btn = QtWidgets.QPushButton("🗺 Map packs")
        self.packs_btn.setToolTip("Extra map layers for one area, such as pipes, power lines, zoning and radio sites.\n"
                                  "They are added from a .zip file, stay on this computer and work offline.")
        menu = QtWidgets.QMenu(self.packs_btn)
        menu.aboutToShow.connect(self._fill_packs_menu)
        self.packs_btn.setMenu(menu)
        self.packs_btn.setEnabled(HAVE_WEBENGINE)
        bar.addWidget(self.packs_btn)
        self.phones_btn = QtWidgets.QPushButton("📱 Phones")
        self.phones_btn.setToolTip("Follow phones on the map: yours, and people who share their GPS with you.\n"
                                   "Each phone runs an app that shares its GPS as NMEA over TCP, on the same Wi-Fi.")
        self.phones = Phones(settings, self)
        self.phones.moved.connect(self._phone_moved)
        phones_menu = QtWidgets.QMenu(self.phones_btn)
        phones_menu.aboutToShow.connect(self._fill_phones_menu)
        self.phones_btn.setMenu(phones_menu)
        self.phones_btn.setEnabled(HAVE_WEBENGINE)
        bar.addWidget(self.phones_btn)
        self._phones_timer = QtCore.QTimer(self)
        self._phones_timer.timeout.connect(self._phones_tick)
        self._phones_timer.start(5000)
        bar.addStretch(1)
        self.stats = QtWidgets.QLabel("")
        bar.addWidget(self.stats)
        v.addLayout(bar)
        v.addLayout(self._build_location_row(settings))
        v.addLayout(self._build_heat_row(settings))
        v.addLayout(self._build_sensor_row(settings))

        # ---- map + table ---------------------------------------------------
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        if HAVE_WEBENGINE:
            self.web = QWebEngineView()
            profile = self.web.page().profile()
            self._interceptor = _TileHeaders(self)
            profile.setUrlRequestInterceptor(self._interceptor)
            s = self.web.settings()
            s.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
            s.setAttribute(QWebEngineSettings.LocalContentCanAccessFileUrls, True)
            self.web.loadFinished.connect(self._on_loaded)
            self.web.titleChanged.connect(self._on_title)
            self.web.load(QtCore.QUrl.fromLocalFile(os.path.join(WEB_DIR, "map.html")))
            split.addWidget(self.web)
        else:
            lbl = QtWidgets.QLabel("The map needs Qt WebEngine (included with the PySide6 pip package).\n"
                                   "The aircraft table below still works.")
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            split.addWidget(lbl)
            self.web = None

        self.table = self._make_table(COLUMNS)
        self.table.cellClicked.connect(self._row_clicked)
        self.table.sortByColumn(6, QtCore.Qt.AscendingOrder)
        self.ship_table = self._make_table(SHIP_COLUMNS)
        self.ship_table.cellClicked.connect(
            lambda r, _c: self._focus(self.ship_table, r, 1, "focusShip"))
        self.aprs_table = self._make_table(APRS_COLUMNS)
        self.aprs_table.cellClicked.connect(
            lambda r, _c: self._focus(self.aprs_table, r, 0, "focusAprs"))
        self.drone_table = self._make_table(DRONE_COLUMNS)
        self.drone_table.cellClicked.connect(
            lambda r, _c: self._focus(self.drone_table, r, 0, "focusDrone"))
        self.lists = QtWidgets.QTabWidget()
        self.lists.addTab(self.table, "Aircraft")
        self.lists.addTab(self.ship_table, "Ships (AIS)")
        self.lists.addTab(self.aprs_table, "APRS stations")
        self.lists.addTab(self.drone_table, "Drones (Remote ID)")
        self.mesh_table = self._make_table(MESH_COLUMNS)
        self.mesh_table.cellClicked.connect(self._mesh_clicked)
        self.lists.addTab(self.mesh_table, "Meshtastic nodes (LoRa)")
        split.addWidget(self.lists)
        split.setSizes([600, 250])
        v.addWidget(split)

        self.apply_home(quiet=True)
        QtCore.QTimer.singleShot(0, self._start_gps)

    # ---- location source ---------------------------------------------------------
    def _build_location_row(self, settings):
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("📍 Location from"))
        self.gps_src = QtWidgets.QComboBox()
        for key, text in G.SOURCES:
            self.gps_src.addItem(text, key)
        i = self.gps_src.findData(str(settings.value("gps_source", "manual")))
        self.gps_src.setCurrentIndex(max(i, 0))
        self.gps_src.setToolTip("Where the app gets your position (the ⌂ on the map, distances, satellite passes,\n"
                                "the heat map). With a GPS it follows you as you move.")
        row.addWidget(self.gps_src)
        self.gps_port = QtWidgets.QComboBox()
        self.gps_port.setEditable(True)
        self.gps_port.setMinimumWidth(170)
        self.gps_port.setToolTip("The COM port of the USB GPS (look in Device Manager > Ports if unsure).")
        row.addWidget(self.gps_port)
        self.gps_baud = QtWidgets.QComboBox()
        for b in G.BAUD_RATES:
            self.gps_baud.addItem(f"{b} baud", b)
        self.gps_baud.setCurrentIndex(max(0, self.gps_baud.findData(int(settings.value("gps_baud", 4800) or 4800))))
        self.gps_baud.setToolTip("Most GPS dongles use 4800 or 9600; u-blox ones often 9600.")
        row.addWidget(self.gps_baud)
        self.gps_host = QtWidgets.QLineEdit(str(settings.value("gps_host", "")))
        self.gps_host.setPlaceholderText("phone-ip:port, e.g. 192.168.1.20:11123")
        self.gps_host.setToolTip("A phone app that shares its GPS as NMEA over TCP (e.g. \"GPS 2 IP\", \"Share GPS\").")
        self.gps_host.setMinimumWidth(200)
        row.addWidget(self.gps_host)
        self.gps_btn = QtWidgets.QPushButton("Connect")
        self.gps_btn.clicked.connect(self._start_gps)
        row.addWidget(self.gps_btn)
        self.gps_follow = QtWidgets.QCheckBox("Keep the map on me")
        self.gps_follow.setChecked(str(settings.value("gps_follow", "false")).lower() == "true")
        self.gps_follow.toggled.connect(lambda on: self.settings.setValue("gps_follow", "true" if on else "false"))
        row.addWidget(self.gps_follow)
        self.gps_lbl = QtWidgets.QLabel("")
        self.gps_lbl.setStyleSheet("color:#9e9e9e")
        row.addWidget(self.gps_lbl, 1)
        self.gps_src.currentIndexChanged.connect(self._gps_source_changed)
        self._fill_ports(str(settings.value("gps_port", "")))
        self._gps_source_changed()
        return row

    def _fill_ports(self, want: str = ""):
        cur = want or self.gps_port.currentText()
        self.gps_port.clear()
        for dev, desc in G.serial_ports():
            self.gps_port.addItem(f"{dev}  {desc}" if desc and desc != dev else dev, dev)
        if cur:
            i = self.gps_port.findData(cur)
            if i < 0:
                self.gps_port.addItem(cur, cur)
                i = self.gps_port.count() - 1
            self.gps_port.setCurrentIndex(i)

    def _gps_source_changed(self, *_):
        kind = self.gps_src.currentData()
        self.gps_port.setVisible(kind == "serial")
        self.gps_baud.setVisible(kind == "serial")
        self.gps_host.setVisible(kind == "network")
        self.gps_btn.setVisible(kind != "manual")
        self.gps_follow.setVisible(kind != "manual")
        self.lat_edit.setReadOnly(kind != "manual")
        self.lon_edit.setReadOnly(kind != "manual")
        if kind == "serial":
            self._fill_ports()
        if kind in ("manual", "windows"):
            self._start_gps()
        else:
            self.gps.stop()
            self.gps_lbl.setText("Press Connect.")

    def _gps_target(self) -> str:
        if self.gps_src.currentData() == "serial":
            # the box is editable: a typed port (COM7) doesn't change the selected item's data
            text = self.gps_port.currentText().strip()
            if not text:
                return ""
            i = self.gps_port.findText(text)
            return (self.gps_port.itemData(i) if i >= 0 else None) or text.split()[0]
        return self.gps_host.text().strip()

    def _start_gps(self):
        kind = self.gps_src.currentData()
        s = self.settings
        s.setValue("gps_source", kind)
        s.setValue("gps_baud", self.gps_baud.currentData())
        if kind == "serial":
            s.setValue("gps_port", self._gps_target())
        if kind == "network":
            s.setValue("gps_host", self.gps_host.text().strip())
        self.gps.start(kind, self._gps_target(), int(self.gps_baud.currentData() or 4800))
        self.gps_lbl.setText(self.gps.status)

    def _on_fix(self, fix):
        """Live position: move the receiver location (and the map, if following)."""
        self.lat_edit.setText(f"{fix.lat:.6f}")
        self.lon_edit.setText(f"{fix.lon:.6f}")
        h = (fix.lat, fix.lon)
        self.tracker.home = h
        now = time.time()
        if now - self._home_saved_t > 60:
            self._home_saved_t = now
            self.settings.setValue("home_lat", self.lat_edit.text())
            self.settings.setValue("home_lon", self.lon_edit.text())
        self._js(f"moveHome({fix.lat}, {fix.lon}, {json.dumps(fix.acc_m)}, {json.dumps(self.gps_follow.isChecked())})")
        self.phones.own_fix(fix)

    def gps_fix(self):
        """The latest live fix if it's fresh, else None."""
        f = self.gps.fix
        if f is None or self.gps.kind == "manual" or time.time() - f.time > HEAT_FIX_MAX_AGE_S:
            return None
        return f

    # ---- heat map ------------------------------------------------------------------
    def _build_heat_row(self, settings):
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("🌡 Heat map of"))
        self.heat_mhz = QtWidgets.QDoubleSpinBox()
        self.heat_mhz.setRange(1.0, 6000.0)
        self.heat_mhz.setDecimals(4)
        self.heat_mhz.setSuffix(" MHz")
        self.heat_mhz.setValue(float(settings.value("heat_mhz", 462.5625) or 462.5625))
        self.heat_mhz.setToolTip("The signal to map. It has to be inside the band the radio shows\n"
                                 "(the spectrum view), whatever mode is running.")
        row.addWidget(self.heat_mhz)
        cur = QtWidgets.QPushButton("Use current")
        cur.setToolTip("Take the frequency the radio is listening to.")
        cur.clicked.connect(self._heat_use_current)
        row.addWidget(cur)
        row.addWidget(QtWidgets.QLabel("width"))
        self.heat_bw = QtWidgets.QComboBox()
        for text, bw in HEAT_BWS:
            self.heat_bw.addItem(text, bw)
        self.heat_bw.setCurrentIndex(max(0, self.heat_bw.findData(float(settings.value("heat_bw", 25e3) or 25e3))))
        row.addWidget(self.heat_bw)
        row.addWidget(QtWidgets.QLabel("squares"))
        self.heat_cell = QtWidgets.QComboBox()
        for m in (5, 10, 15, 25, 50, 100, 250):
            self.heat_cell.addItem(f"{m} m", float(m))
        self.heat_cell.setCurrentIndex(max(0, self.heat_cell.findData(float(settings.value("heat_cell", 15) or 15))))
        self.heat_cell.currentIndexChanged.connect(self._heat_cell_changed)
        row.addWidget(self.heat_cell)
        self.heat_btn = QtWidgets.QPushButton("● Start mapping")
        self.heat_btn.setCheckable(True)
        self.heat_btn.setToolTip("Logs the signal's strength at your GPS position about twice a second\n"
                                 "while you walk or drive, and paints it on the map (red = strongest).")
        self.heat_btn.toggled.connect(self._heat_toggled)
        row.addWidget(self.heat_btn)
        for text, fn, tip in (("Clear", self._heat_clear, "Forget the samples (save them first if you want them)."),
                              ("Save…", self._heat_save, "Save the samples as CSV (Excel) or the squares as GeoJSON."),
                              ("Open…", self._heat_load, "Show a heat map saved earlier (CSV).")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.heat_lbl = QtWidgets.QLabel("Needs a live location (GPS or Windows Location) above.")
        self.heat_lbl.setStyleSheet("color:#9e9e9e")
        row.addWidget(self.heat_lbl, 1)
        return row

    def _heat_use_current(self):
        if self.freq_getter is not None:
            self.heat_mhz.setValue(float(self.freq_getter()) / 1e6)

    def _heat_cell_changed(self, *_):
        self.settings.setValue("heat_cell", self.heat_cell.currentData())
        if self.heat is not None:
            self.heat.set_cell_size(self.heat_cell.currentData())
            self._heat_drawn = -1
            self._draw_heat(force=True)

    def _heat_toggled(self, on: bool):
        self.heat_btn.setText("■ Stop mapping" if on else "● Start mapping")
        freq, bw = self.heat_mhz.value() * 1e6, float(self.heat_bw.currentData())
        self.settings.setValue("heat_mhz", self.heat_mhz.value())
        self.settings.setValue("heat_bw", bw)
        if on:
            if self.heat is None or abs(self.heat.freq - freq) > 1 or self.heat.bw != bw:
                self.heat = HeatLogger(freq, bw, float(self.heat_cell.currentData()))
                self._js("heatClear()")
            self.heat_mhz.setEnabled(False)
            self.heat_bw.setEnabled(False)
            if self.gps.kind == "manual":
                self.heat_lbl.setText("Mapping needs a live location: pick Windows Location or a GPS above.")
        else:
            self.heat_mhz.setEnabled(True)
            self.heat_bw.setEnabled(True)
        self.heat_on = on

    def set_heat_running(self, on: bool):
        if self.heat_btn.isChecked() != on:
            self.heat_btn.setChecked(on)

    def heat_feed(self, psd, center: float, fs: float):
        """The app hands over the newest spectrum row while mapping (it throttles to a few Hz)."""
        if not self.heat_on or self.heat is None:
            return
        r = band_power(psd, center, fs, self.heat.freq, self.heat.bw)
        if r is None:
            self.heat_lbl.setText(f"{self.heat.freq / 1e6:.4f} MHz isn't in the band the radio shows "
                                  f"({(center - fs / 2) / 1e6:.1f}-{(center + fs / 2) / 1e6:.1f} MHz). "
                                  "Tune near it.")
            return
        level, noise = r
        self._last_level = level
        fix = self.gps_fix()
        if fix is None:
            self.heat_lbl.setText(f"Now {level:.0f} dB ({level - noise:+.0f} dB over the noise). "
                                  "Waiting for a GPS fix…")
            return
        self.heat.add(fix.lat, fix.lon, level, level - noise)
        sm = self.heat.summary()
        self.heat_lbl.setText(f"Now {level:.0f} dB ({level - noise:+.0f} over the noise) · {sm['samples']} samples, "
                              f"{sm['cells']} squares, strongest {sm['max']:.0f} dB")
        self._draw_heat()

    def _draw_heat(self, force: bool = False):
        h = self.heat
        if h is None:
            return
        now = time.monotonic()
        if not force and (h.version == self._heat_drawn or now - self._heat_draw_t < 1.5):
            return
        self._heat_drawn, self._heat_draw_t = h.version, now
        self._js(f"heatSet({json.dumps(h.cells())}, {json.dumps(f'{h.freq / 1e6:.4f} MHz')})")

    def _heat_clear(self):
        if self.heat is not None:
            self.heat.clear()
        self._js("heatClear()")
        self.heat_lbl.setText("Cleared.")

    def _heat_save(self):
        if self.heat is None or not self.heat.samples:
            self.heat_lbl.setText("Nothing to save yet.")
            return
        stem = time.strftime("heatmap_%Y%m%d_%H%M%S_") + f"{self.heat.freq / 1e6:.4f}MHz"
        folder = str(self.settings.value("rec_dir", os.path.expanduser("~")))
        path, filt = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save heat map", os.path.join(folder, stem + ".csv"),
            "Samples, CSV (*.csv);;Squares, GeoJSON (*.geojson)")
        if not path:
            return
        try:
            if path.lower().endswith(".geojson") or "GeoJSON" in filt:
                self.heat.save_geojson(path)
            else:
                self.heat.save_csv(path)
            self.heat_lbl.setText(f"Saved {path}")
        except OSError as e:
            self.heat_lbl.setText(f"Couldn't save: {e}")

    def _heat_load(self):
        folder = str(self.settings.value("rec_dir", os.path.expanduser("~")))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open heat map", folder, "Heat map CSV (*.csv)")
        if path:
            self.load_heat(path)

    def load_heat(self, path: str):
        try:
            h = HeatLogger.load_csv(path, float(self.heat_cell.currentData()))
        except (OSError, ValueError, KeyError) as e:
            self.heat_lbl.setText(f"Couldn't open it: {e}")
            return
        self.set_heat_running(False)
        self.heat = h
        if h.freq:
            self.heat_mhz.setValue(h.freq / 1e6)
        self._heat_drawn = -1
        self._draw_heat(force=True)
        sm = h.summary()
        self._js("heatFit()")
        self.heat_lbl.setText(f"Opened {os.path.basename(path)}: {sm['samples']} samples, {sm['cells']} squares.")

    # ---- sensor map ------------------------------------------------------------------
    def _build_sensor_row(self, settings):
        row = QtWidgets.QHBoxLayout()
        self.sensor_chk = QtWidgets.QCheckBox("🌡 Put weather sensors on the map as I drive")
        self.sensor_chk.setToolTip("While the Sensors tab listens, marks where each weather sensor was strongest.\n"
                                   "Tyre sensors, remotes and alarm sensors are never put on the map.")
        self.sensor_chk.setChecked(str(settings.value("sensor_map", "false")).lower() == "true")
        self.sensor_chk.toggled.connect(lambda on: settings.setValue("sensor_map", "true" if on else "false"))
        row.addWidget(self.sensor_chk)
        for text, fn, tip in (("Clear", self._sensors_clear, "Take the sensors off the map."),
                              ("Save…", self._sensors_save, "Save the sensors and their places as CSV.")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.sensor_lbl = QtWidgets.QLabel("")
        self.sensor_lbl.setStyleSheet("color:#9e9e9e")
        row.addWidget(self.sensor_lbl, 1)
        return row

    def sensor_feed(self, ev: dict):
        """The app hands over every decoded sensor message."""
        if not self.sensor_chk.isChecked():
            return
        fix = self.gps_fix()
        if fix is None:
            self.sensor_lbl.setText("Waiting for a live location (GPS or Windows Location above).")
        elif self.sensor_map.add(ev, fix.lat, fix.lon):
            n = len(self.sensor_map.points)
            self.sensor_lbl.setText(f"{n} sensor{'' if n == 1 else 's'} on the map")

    def _sensors_clear(self):
        self.sensor_map.clear()
        self.sensor_lbl.setText("Cleared.")

    def _sensors_save(self):
        if not self.sensor_map.points:
            self.sensor_lbl.setText("Nothing to save yet.")
            return
        folder = str(self.settings.value("rec_dir", os.path.expanduser("~")))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save sensor map", os.path.join(folder, time.strftime("sensormap_%Y%m%d_%H%M%S.csv")), "CSV (*.csv)")
        if path:
            try:
                self.sensor_lbl.setText(f"Saved {self.sensor_map.save_csv(path)} sensors to {path}")
            except OSError as e:
                self.sensor_lbl.setText(f"Couldn't save: {e}")

    def _draw_sensors(self):
        if self.sensor_map.version != self._sensors_drawn and self._map_ready:
            from .sensors_view import readings
            self._sensors_drawn = self.sensor_map.version
            pts = self.sensor_map.snapshot(lambda f: readings(f, with_temp_hum=True))
            self._js(f"updateSensors({json.dumps(pts)})")

    # ---- Meshtastic --------------------------------------------------------------------
    def _mesh_clicked(self, row, _col):
        la, lo = self.mesh_table.item(row, 7), self.mesh_table.item(row, 8)
        try:
            self.focus_point(float(la.text()), float(lo.text()))
        except (AttributeError, ValueError):
            pass

    def focus_point(self, lat: float, lon: float, zoom: int = 14):
        self._js(f"focusPoint({lat}, {lon}, {zoom})")

    # ------------------------------------------------------------------
    @staticmethod
    def _make_table(columns):
        t = QtWidgets.QTableWidget(0, len(columns))
        t.setHorizontalHeaderLabels(columns)
        t.setSortingEnabled(True)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        return t

    def _clear_all(self):
        self.tracker.clear()
        if self.ships:
            self.ships.clear()
        if self.aprs:
            self.aprs.clear()
        if self.drones:
            self.drones.clear()

    def focus_drone(self, drone_id: str):
        self.lists.setCurrentWidget(self.drone_table)
        self._js(f"focusDrone({json.dumps(drone_id)})")

    def _focus(self, table, row, col, fn):
        item = table.item(row, col)
        if item:
            self._js(f"{fn}({json.dumps(item.text())})")

    def home(self):
        try:
            lat, lon = float(self.lat_edit.text()), float(self.lon_edit.text())
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return lat, lon
        except ValueError:
            pass
        return None

    def apply_home(self, quiet: bool = False):
        h = self.home()
        self.tracker.home = h
        self.settings.setValue("home_lat", self.lat_edit.text())
        self.settings.setValue("home_lon", self.lon_edit.text())
        if self._map_ready:
            self._js(f"setHome({h[0]}, {h[1]})" if h else "setHome(null, null)")
        elif not quiet and not h:
            QtWidgets.QMessageBox.information(self, "Location", "Enter latitude and longitude in decimal degrees.")

    def _on_loaded(self, ok: bool):
        self._map_ready = ok
        if ok and self.tracker.home:
            self._js(f"setHome({self.tracker.home[0]}, {self.tracker.home[1]})")
        if ok and self.heat is not None:
            self._draw_heat(force=True)
        if ok:
            for info in mappacks.installed(self.maps_root):
                self._show_pack(info)
            for key, p in [(YOU, self.phones.you)] + [(p.name, p) for p in self.phones.items]:
                if p.trail:
                    self._js(f"phoneTrail({json.dumps(key)}, {json.dumps(p.color)}, "
                             f"{json.dumps([q[:2] for q in p.trail])})")

    # ---- phones that share their GPS (phones.py) -----------------------------------
    def _phone_moved(self, key: str, lat: float, lon: float, new_point: bool):
        p = self.phones.you if key == YOU else next((p for p in self.phones.items if p.name == key), None)
        if p is not None and self._map_ready:
            self._js(f"phoneMove({json.dumps(key)}, {json.dumps(p.color)}, {lat}, {lon}, {json.dumps(new_point)})")

    def _phones_tick(self):
        if self.phones.items and self._map_ready:
            self._js(f"phonesFresh({json.dumps([p.name for p in self.phones.items if self.phones.fresh(p)])})")

    def _fill_phones_menu(self):
        menu = self.phones_btn.menu()
        menu.clear()
        menu.addAction("Add a phone…").triggered.connect(self._ask_phone)
        if self.phones.items:
            menu.addSeparator()
        for p in self.phones.items:
            sub = menu.addMenu(p.name.replace("&", "&&") + ("" if self.phones.fresh(p) else "  (no GPS right now)"))
            sub.addAction("Show on the map").triggered.connect(lambda _=False, n=p.name: self._show_phone(n))
            state = sub.addAction(p.gps.status)
            state.setEnabled(False)
            sub.addAction("Remove").triggered.connect(lambda _=False, n=p.name: self.remove_phone(n))
        menu.addSeparator()
        save, clear = menu.addAction("Save the trails…"), menu.addAction("Clear the trails")
        save.triggered.connect(self._save_trails)
        clear.triggered.connect(self._clear_trails)
        save.setEnabled(self.phones.has_trails())
        clear.setEnabled(self.phones.has_trails())

    def _ask_phone(self):
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Add a phone")
        form = QtWidgets.QFormLayout(d)
        note = QtWidgets.QLabel("On the phone, start an app that shares its GPS as NMEA over TCP, such as GPS Server for OpenCPN on "
                                "Android or GPS2IP on an iPhone. Then type the address it shows. The phone and this computer must be on the same "
                                "Wi-Fi.\n\nOnly add people who know and agree. They can stop at any time by closing the app.")
        note.setWordWrap(True)
        name, address = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        name.setPlaceholderText("Name to show on the map")
        address.setPlaceholderText("192.168.1.20:10110")
        form.addRow(note)
        form.addRow("Name", name)
        form.addRow("Address", address)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        form.addRow(box)
        box.rejected.connect(d.reject)

        def ok():
            try:
                self.phones.add(name.text(), address.text())
            except ValueError as e:
                QtWidgets.QMessageBox.information(d, "Add a phone", str(e))
                return
            d.accept()
        box.accepted.connect(ok)
        d.exec()

    def _show_phone(self, name: str):
        self._js(f"phoneShow({json.dumps(name)})")

    def remove_phone(self, name: str):
        self.phones.remove(name)
        self._js(f"phoneRemove({json.dumps(name)})")

    def _clear_trails(self):
        self.phones.clear_trails()
        self._js("phonesClear()")

    def _save_trails(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the trails", "trails.gpx", "GPX track (*.gpx)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(self.phones.gpx())
            except OSError as e:
                QtWidgets.QMessageBox.warning(self, "Save the trails", str(e))

    # ---- planes from the internet (netplanes.py): only while their layer is on --------
    def _net_tick(self):
        if self.web is not None and self._map_ready and self.isVisible() and not self._net_busy and self.net.due():
            self.web.page().runJavaScript("JSON.stringify(netPlanesArea())", 0, self._net_ask)

    def _net_ask(self, area):
        try:
            lat, lon, nm = json.loads(area)
        except (TypeError, ValueError):                  # null: the layer is off
            return
        if self._net_busy:
            return
        self._net_busy = True

        def work():
            planes = self.net.ask(lat, lon, nm)
            try:
                self._net_done.emit(planes, self.net.error)
            except RuntimeError:                         # the window closed meanwhile
                pass
        threading.Thread(target=work, name="net-planes", daemon=True).start()

    def _on_net_planes(self, planes, err: str):
        self._net_busy = False
        self._js(f"if (netPlanesArea()) updateNetPlanes({json.dumps(planes or [])}, {json.dumps(err)})")

    # ---- map packs (mappacks.py, web/mappack.js) -----------------------------------
    def _fill_packs_menu(self):
        menu = self.packs_btn.menu()
        menu.clear()
        menu.addAction("Add a map pack…").triggered.connect(self._pick_pack)
        packs = mappacks.installed(self.maps_root)
        if packs:
            menu.addSeparator()
        for p in packs:
            menu.addAction(f"Go to {p['name']}").triggered.connect(
                lambda _=False, i=p["id"]: self._js(f"mapPackShow({json.dumps(i)})"))
        for p in packs:
            menu.addAction(f"Remove {p['name']}…").triggered.connect(lambda _=False, p=p: self._ask_remove_pack(p))

    def _pick_pack(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Add a map pack", "", "Map pack (*.zip)")
        if path:
            self.add_pack(path)

    def add_pack(self, path: str):
        """Check and unpack it on another thread: a whole state takes a few seconds."""
        def work():
            try:
                info, err = mappacks.install(path, self.maps_root), ""
            except mappacks.PackError as e:
                info, err = None, str(e)
            try:
                self._pack_done.emit(info, err)
            except RuntimeError:                         # the window closed meanwhile
                pass
        self.packs_btn.setEnabled(False)
        self.packs_btn.setText("🗺 Adding map pack…")
        threading.Thread(target=work, name="map-pack", daemon=True).start()

    def _on_pack_done(self, info, err: str):
        self.packs_btn.setText("🗺 Map packs")
        self.packs_btn.setEnabled(True)
        if info is None:
            QtWidgets.QMessageBox.warning(self, "Map pack", err)
            return
        self._show_pack(info)
        self._js(f"mapPackShow({json.dumps(info['id'])})")

    def _ask_remove_pack(self, p: dict):
        if QtWidgets.QMessageBox.question(self, "Map pack", f"Remove the {p['name']} map from this computer?") \
                == QtWidgets.QMessageBox.Yes:
            self.remove_pack(p["id"])

    def remove_pack(self, pack_id: str):
        self._js(f"mapPackRemove({json.dumps(pack_id)})")
        mappacks.remove(self.maps_root, pack_id)

    def _saved_packs(self) -> dict:
        try:
            d = json.loads(self.settings.value("map_packs", "") or "{}")
        except (TypeError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}

    def _show_pack(self, info: dict):
        url = QtCore.QUrl.fromLocalFile(mappacks.folder(self.maps_root, info["id"])).toString() + "/"
        saved = self._saved_packs().get(info["id"])
        self._js(f"mapPackAdd({json.dumps(url)}, {json.dumps(info)}, {json.dumps(saved)})")

    def _on_title(self, title: str):
        """The page puts the layers that are on in its title whenever they change."""
        if title.startswith("mappacks:"):
            try:
                now = json.loads(title[len("mappacks:"):])
            except ValueError:
                return
            self.settings.setValue("map_packs", json.dumps({**self._saved_packs(), **now}))

    def _js(self, code: str):
        if self.web is not None and self._map_ready:
            self.web.page().runJavaScript(code)

    def _row_clicked(self, row, _col):
        item = self.table.item(row, 1)
        if item:
            self._js(f"focusAircraft({json.dumps(item.text())})")

    def set_running(self, on: bool):
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop ADS-B receiver" if on else "✈ Start ADS-B receiver")
        self.run_btn.blockSignals(False)

    def set_ais_running(self, on: bool):
        self.ais_btn.blockSignals(True)
        self.ais_btn.setChecked(on)
        self.ais_btn.setText("■ Stop AIS receiver" if on else "⚓ Start AIS receiver")
        self.ais_btn.blockSignals(False)

    def set_rid_running(self, on: bool):
        self.rid_btn.blockSignals(True)
        self.rid_btn.setChecked(on)
        self.rid_btn.setText("■ Stop Remote ID receiver" if on else "🛸 Start Remote ID receiver")
        self.rid_btn.blockSignals(False)

    def refresh(self, receiver_stats: str = ""):
        self._draw_sensors()
        snap = self.tracker.snapshot()
        self._js(f"updateAircraft({json.dumps(snap)})")
        parts = []
        if snap:
            with_pos = sum(1 for a in snap if a["lat"] is not None)
            parts.append(f"{len(snap)} aircraft, {with_pos} on map")
        self._fill(self.table, KEYS, snap, numeric_from=2)
        if self.ships is not None:
            ships = self.ships.snapshot()
            self._js(f"updateShips({json.dumps(ships)})")
            self._fill(self.ship_table, SHIP_KEYS, ships, numeric_from=4, text_cols={6, 7})
            if ships:
                parts.append(f"{len(ships)} ships/stations")
        if self.aprs is not None:
            st = self.aprs.snapshot()
            self._js(f"updateAprs({json.dumps(st)})")
            self._fill(self.aprs_table, APRS_KEYS, st, numeric_from=3, text_cols={5})
            if st:
                parts.append(f"{len(st)} APRS stations")
        if self.drones is not None:
            dr = self.drones.snapshot()
            self._js(f"updateDrones({json.dumps(dr)})")
            self._fill(self.drone_table, DRONE_KEYS, dr, numeric_from=3, text_cols={7, 8})
            if dr:
                parts.append(f"{len(dr)} drone{'' if len(dr) == 1 else 's'}")
        if self.mesh is not None:
            nodes = self.mesh.positions()
            self._js(f"updateMesh({json.dumps(nodes)})")
            rows = self._mesh_rows()
            self._fill(self.mesh_table, MESH_KEYS, rows, numeric_from=4)
            if rows:
                parts.append(f"{len(rows)} Meshtastic node{'' if len(rows) == 1 else 's'}")
        if self.sondes is not None:
            sd = self.sondes.positions()
            self._js(f"updateSondes({json.dumps(sd)})")
            if sd:
                parts.append(f"{len(sd)} weather balloon{'' if len(sd) == 1 else 's'}")
        if self.acars is not None:
            ac = self.acars.positions(max_age_s=3600)
            self._js(f"updateAcars({json.dumps(ac)})")
        self.stats.setText(", ".join(parts) + (f"  {receiver_stats}" if receiver_stats else ""))

    def _mesh_rows(self) -> list[dict]:
        try:
            snap = self.mesh.snapshot()
        except Exception:  # noqa: BLE001
            return []
        nodes = snap.get("nodes", []) if isinstance(snap, dict) else snap
        now = time.time()
        out = []
        for n in nodes:
            heard = n.get("last_heard")
            out.append({"id": n.get("id"), "name": n.get("long_name") or "", "short": n.get("short_name") or "",
                        "hw": n.get("hw_model") or "", "battery": n.get("battery"), "snr": n.get("snr"),
                        "alt": n.get("alt"), "lat": n.get("lat"), "lon": n.get("lon"),
                        "age": round(now - heard) if isinstance(heard, (int, float)) else None})
        return out

    @staticmethod
    def _fill(table, keys, rows, numeric_from: int, text_cols=frozenset()):
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, a in enumerate(rows):
            for c, k in enumerate(keys):
                val = a.get(k)
                if val is None or val == "":
                    text = ""
                elif k in ("lat", "lon"):
                    text = f"{val:.4f}"
                elif isinstance(val, float):
                    text = f"{val:.1f}"
                else:
                    text = str(val)
                it = table.item(r, c)
                if it is None:
                    it = _NumItem() if c >= numeric_from and c not in text_cols else QtWidgets.QTableWidgetItem()
                    table.setItem(r, c, it)
                it.setText(text)
                it.setData(QtCore.Qt.UserRole, val if val != "" else None)
        table.setSortingEnabled(True)
