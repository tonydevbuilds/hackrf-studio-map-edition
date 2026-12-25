"""The receivers behind the tabs: aircraft, ships, sensors, trunking, satellites and the rest.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import os
import time
from PySide6 import QtCore, QtGui, QtWidgets
from .adsb import ADSB_FREQ, ADSB_RATE, AdsbReceiver
from .alerts_view import AlertsView
from . import edition
from .decoders.ais import AIS_CENTER, AisReceiver
from .dsp import MODES
from .presets_view import Preset
from .recordings_view import RecordingsView
from .sources import (FileSource, SimulatedSource, SoapySource)
from .app_common import _app_data_dir, AIS_RATE, ICON


class ReceiversMixin:
    # ---- ADS-B ---------------------------------------------------------------
    def start_adsb(self):
        self._stop_extra()
        self.tabs.setCurrentWidget(self.aircraft)
        self._stop_drone_modes()
        src = self.engine.source
        if isinstance(src, FileSource):
            if not AdsbReceiver.supported(src.sample_rate, src.center_freq):
                self._tell_warn("ADS-B", "This recording isn't centred on 1090 MHz at 2, 4 or 8 Msps, "
                    "so it can't be decoded. Close it to use the HackRF.")
                self.aircraft.set_running(False)
                return
        else:
            if not self._radio_check(ADSB_FREQ, ADSB_RATE, "ADS-B"):
                self.aircraft.set_running(False)
                return
            self.rate_combo.blockSignals(True)
            self.rate_combo.setCurrentIndex(self.rate_combo.findData(ADSB_RATE))
            self.rate_combo.blockSignals(False)
            self.engine.listen_freq = ADSB_FREQ
            if src is None:
                self.start_btn.setChecked(True)
                src = self.engine.source
                if src is None:
                    self.aircraft.set_running(False)
                    return
            if src.sample_rate != ADSB_RATE:
                self.engine.set_sample_rate(ADSB_RATE)
                src.sample_rate = ADSB_RATE
            self.engine.set_center_freq(ADSB_FREQ)
            src.center_freq = ADSB_FREQ
            if isinstance(src, SoapySource):
                # ADS-B is weak and bursty: more gain than for broadcast FM
                self._mode_gains(32, 40, True)
            if isinstance(src, SimulatedSource):
                src.adsb_home = self.tracker.home or src.adsb_home
        self.engine.listen_freq = ADSB_FREQ
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(ADSB_FREQ / 1e6)
        self.freq_box.blockSignals(False)
        self.engine.listening = False
        self.audio.clear()
        self.engine.adsb = AdsbReceiver(self.tracker)
        self.aircraft.set_running(True)
        self._sync_view()
        self.status("ADS-B receiver running on 1090 MHz. Aircraft appear within a few seconds of being heard.")

    def stop_adsb(self):
        self.engine.adsb = None
        self._restore_user_gains()
        self.engine.listening = self.speed_combo.currentData() == 1.0
        self.aircraft.set_running(False)

    # ---- AIS (ships) -----------------------------------------------------------
    def start_ais(self):
        self._stop_extra()
        self.tabs.setCurrentWidget(self.aircraft)
        if self.engine.adsb is not None:
            self.stop_adsb()
        if self.engine.scanner is not None:
            self.stop_scan()
        self._stop_drone_modes()
        src = self.engine.source
        if isinstance(src, FileSource):
            if not AisReceiver.supported(src.sample_rate, src.center_freq):
                self._tell_warn("AIS", "This recording doesn't include both AIS channels (161.975 and 162.025 MHz). "
                    "Close it to use the HackRF.")
                self.aircraft.set_ais_running(False)
                return
        else:
            if not self._radio_check(AIS_CENTER, AIS_RATE, "AIS"):
                self.aircraft.set_ais_running(False)
                return
            self.rate_combo.blockSignals(True)
            self.rate_combo.setCurrentIndex(self.rate_combo.findData(AIS_RATE))
            self.rate_combo.blockSignals(False)
            self.engine.listen_freq = 162.0e6
            if src is None:
                self.start_btn.setChecked(True)
                src = self.engine.source
                if src is None:
                    self.aircraft.set_ais_running(False)
                    return
            if src.sample_rate != AIS_RATE and src.can_set_rate:
                self.engine.set_sample_rate(AIS_RATE)
                src.sample_rate = AIS_RATE
            self.engine.set_center_freq(AIS_CENTER)
            src.center_freq = AIS_CENTER
            if isinstance(src, SoapySource):
                self._mode_gains(32, 30, False)
        self.engine.listen_freq = 162.0e6
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(162.0)
        self.freq_box.blockSignals(False)
        self.engine.listening = False
        self.audio.clear()
        self.engine.ais = AisReceiver(self.engine.decoders.ais, self.engine.decoders.emit)
        self.aircraft.set_ais_running(True)
        self._sync_view()
        self.status("AIS receiver running on 161.975 and 162.025 MHz. Ships near the coast or big lakes "
                    "and rivers show up within a few minutes.")

    def stop_ais(self):
        self.engine.ais = None
        self._restore_user_gains()
        self.engine.listening = self.speed_combo.currentData() == 1.0
        self.aircraft.set_ais_running(False)

    # ---- 0.5: weather satellites, LoRa/Meshtastic, alerts, recordings ---------------------------
    def _build_v05_tabs(self):
        from .decoders.meshtastic import MeshTracker
        from .lora_view import LoraView
        from .weather_view import WeatherView
        self.mesh_tracker = MeshTracker()
        self.aircraft.mesh = self.mesh_tracker
        self.aircraft.freq_getter = lambda: self.engine.listen_freq
        self._extra_kind = None            # "weather" | "lora" while engine.extra runs
        self._weather_sat = None
        self._doppler_t = 0.0
        self.weather = WeatherView(self.settings, self.aircraft.home, lambda: self.dir_edit.text(), _app_data_dir())
        self.weather.startRequested.connect(self.start_weather)
        self.weather.stopRequested.connect(self.stop_weather)
        self.weather.homeChanged.connect(self._on_weather_home)
        self.tabs.addTab(self.weather, "🛰 Weather satellites")
        self.lora = LoraView(self.mesh_tracker, self.settings)
        self.lora.startRequested.connect(self.start_lora)
        self.lora.stopRequested.connect(self.stop_lora)
        self.lora.showOnMap.connect(self._show_on_map)
        self.tabs.addTab(self.lora, "📡 LoRa / Meshtastic")
        self.alerts = AlertsView(self.settings)
        self.alerts.showOnMap.connect(self._show_on_map)
        self.alerts.notify.connect(self._on_alert)
        self.alerts.unreadChanged.connect(self._alerts_tab_title)
        self.tabs.addTab(self.alerts, "🔔 Alerts")
        self._build_v06_tabs()
        self.recordings = RecordingsView(self.settings, lambda: self.dir_edit.text())
        self.recordings.openIqRequested.connect(self.open_recording)
        self.recordings.radioHackerRequested.connect(self.open_radio_hacker)
        self.tabs.addTab(self.recordings, "🎞 Recordings")
        self.tray = None
        if QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = QtWidgets.QSystemTrayIcon(QtGui.QIcon(ICON) if os.path.isfile(ICON) else QtGui.QIcon(), self)
            self.tray.setToolTip("HackRF Studio")
            self.tray.messageClicked.connect(lambda: (self.showNormal(), self.activateWindow(),
                                                      self.tabs.setCurrentWidget(self.alerts)))

    def _build_v06_tabs(self):
        from .acars_view import AcarsView
        from .decoders.acars import AcarsTracker
        from .decoders.ism import SensorTracker
        from .decoders.sonde import SondeTracker
        from .remote_view import RemoteView
        from .sensors_view import SensorsView
        from .sonde_view import SondeView
        self.sensor_tracker = SensorTracker()
        self.sensors = SensorsView(self.sensor_tracker, self.settings)
        self.sensors.startRequested.connect(self.start_sensors)
        self.sensors.stopRequested.connect(lambda: self._stop_kind("ism", self.sensors))
        self.sensors.showUnknownChanged.connect(
            lambda on: self._extra_kind == "ism" and setattr(self.engine.extra, "show_unknown", on))
        self.sensors_host = self._host("🌡 Sensors && meters", [(self.sensors, "🌡 Sensors (315 / 433 / 915 MHz)")])
        from .remotefinder import RemoteFinderView
        self.remote_finder = RemoteFinderView(self.settings)
        self.remote_finder.deviceNeeded.connect(self.on_remote_finder_needs_device)
        self.remote_finder.nameRequested.connect(self.name_remote)
        self.sensors_host.addTab(self.remote_finder, "🔎 Remote frequency finder")
        self.sonde_tracker = SondeTracker()
        self.aircraft.sondes = self.sonde_tracker
        self.sonde = SondeView(self.sonde_tracker, self.settings)
        self.sonde.startRequested.connect(self.start_sonde)
        self.sonde.stopRequested.connect(lambda: self._stop_kind("sonde", self.sonde))
        self.sonde.showOnMap.connect(self._show_on_map)
        self.tabs.addTab(self.sonde, "🎈 Weather balloons")
        self.acars_tracker = AcarsTracker()
        self.aircraft.acars = self.acars_tracker
        self.acars = AcarsView(self.acars_tracker, self.settings)
        self.acars.startRequested.connect(self.start_acars)
        self.acars.stopRequested.connect(lambda: self._stop_kind("acars", self.acars))
        self.acars.showOnMap.connect(self._show_on_map)
        self.tabs.addTab(self.acars, "✉ ACARS")
        self.remote = None
        self.remote_view = RemoteView(self.settings)
        self.remote_view.startRequested.connect(self.start_remote)
        self.remote_view.stopRequested.connect(self.stop_remote)
        self.remote_view.pinChanged.connect(lambda p: self.remote is not None and self.remote.set_pin(p))
        self.remote_view.allowControlChanged.connect(
            lambda on: self.remote is not None and self.remote.set_allow_control(on))
        self.tabs.addTab(self.remote_view, "📱 Phone remote")
        self._build_v07_tabs()
        self._build_meters_tab()
        if self.remote_view.autostart_enabled():
            QtCore.QTimer.singleShot(1500, lambda: self.remote_view.toggle.setChecked(True))

    def on_reset_layout(self):
        """Put the panels, tabs and window size back the way they start (settings are kept)."""
        state, size = self._default_layout
        self.showNormal()
        self.restoreState(state)
        for d in self.findChildren(QtWidgets.QDockWidget):
            d.setFloating(False)
            d.setVisible(d is not self.assistant_dock)      # the Ask panel opens on request
        self.resize(size)
        self.apply_style_layout()
        scr = (self.screen() or QtGui.QGuiApplication.primaryScreen()).availableGeometry()
        self.move(scr.center() - self.rect().center())
        self.tabs.setCurrentIndex(0)
        self.settings.remove("geometry")
        self.settings.remove("window_state")
        self.status("Layout reset: panels and window are back where they start.", 6000)

    def _build_v07_tabs(self):
        from . import railroad as RR
        from .camfinder_view import CameraFinderView
        from .decoders import activity as ACT, eot as E
        from .decoders.p25 import MultiTrunkTracker
        from .rail_view import RailView
        from .scrubback import ScrubBackView, ScrubBuffer
        from .trunk_view import TrunkView
        self.trunk_tracker = MultiTrunkTracker()
        self.trunk = TrunkView(self.trunk_tracker, self.settings)
        self.trunk.startRequested.connect(self.start_p25)
        self.trunk.stopRequested.connect(lambda: self._stop_kind("p25", self.trunk))
        from .trunkscan_view import TrunkScannerView
        self.tscan = TrunkScannerView(self.settings)
        self.tscan.audio_sink = self.audio.write
        self.tscan.location_provider = self._scan_location
        self.tscan.startRequested.connect(self.start_trunkscan)
        self.tscan.stopRequested.connect(lambda: self._stop_kind("trunkscan", self.tscan))
        self.tscan.findRequested.connect(self.start_ccfind)
        self.tscan.findStopRequested.connect(lambda: self._stop_kind("ccfind", self.tscan))
        self.tscan.alertRaised.connect(self._on_scan_alert)
        self.tscan.tuneRequested.connect(self._tune_station)
        self.tscan.preload_lists()
        self.trunk_host = self._host("📟 Trunk scanner", [(self.tscan, "📟 Scanner"),
                                                       (self.trunk, "📻 P25 control channel monitor")])
        self.eot_tracker, self.clip_tracker, self.act_tracker = E.EotTracker(), RR.ClipTracker(), ACT.ActivityTracker()
        self.rail = RailView(self.eot_tracker, self.clip_tracker, self.act_tracker, self.settings)
        self.rail.eot.startRequested.connect(self.start_eot)
        self.rail.eot.stopRequested.connect(lambda: self._stop_kind("eot", self.rail.eot))
        self.rail.channels.startRequested.connect(self.start_rail)
        self.rail.channels.stopRequested.connect(lambda: self._stop_kind("rail", self.rail.channels))
        self.rail.channels.squelchChanged.connect(
            lambda d: self._extra_kind == "rail" and setattr(self.engine.extra, "squelch_db", d))
        self.rail.channels.listenRequested.connect(lambda hz: self.freq_box.setValue(hz / 1e6))
        self.rail.activity.startRequested.connect(self.start_activity)
        self.rail.activity.stopRequested.connect(lambda: self._stop_kind("activity", self.rail.activity))
        self.tabs.addTab(self.rail, "🚂 Railroad && vehicles")
        self.camfinder = CameraFinderView(self.settings)
        self.camfinder.startRequested.connect(self.start_camfinder)
        self.camfinder.stopRequested.connect(self.stop_camfinder)
        self.camfinder.watchVideoRequested.connect(self._camfinder_watch)
        from .hotspots_view import HotspotsView
        self.hotspots = HotspotsView(self.settings)
        self.hotspots.startRequested.connect(self.start_hotspots)
        self.hotspots.stopRequested.connect(self.stop_hotspots)
        dv = self.drones_view.tabs                       # the drone signal finder joins the other finders
        dv.removeTab(dv.indexOf(self.finder))
        dv.setTabBarAutoHide(True)
        self.finder_host = self._host("📡 Signal finder", [(self.finder, "📡 Any signal (drones, transmitters)"),
                                                          (self.camfinder, "📷 Hidden cameras"),
                                                          (self.hotspots, "📶 Wi-Fi hotspots")])
        try:
            from .tv_view import TvView
            self.tv = TvView(self.settings, companion=self._companion)
            self.tv.releaseRadio.connect(self._release_for_gnuradio)
            self.tabs.addTab(self.tv, "📺 Digital TV")
        except ImportError:                     # Qt Multimedia missing: no TV tab
            self.tv = None
        self.scrub = ScrubBuffer()
        self.engine.scrub = self.scrub
        self.history = ScrubBackView(self.scrub, self.settings, folder=self.dir_edit.text())
        self.history.identified.connect(self._show_identified)
        self.history.saved.connect(lambda p: self.status(f"Saved {os.path.basename(p)}", 8000))
        self.tabs.addTab(self.history, "⏪ History")
        from .firmware_view import FirmwareView
        self.firmware = FirmwareView()
        self.firmware.releaseRadio.connect(self._release_for_firmware)
        self.firmware.busyChanged.connect(lambda on: self._set_updating(on, "while the radio's firmware is read "
                                                                            "or written"))
        self.tabs.addTab(self.firmware, "🔧 Firmware")
        from .transmit_view import TransmitView
        self.transmit = TransmitView(self.settings)
        self.transmit.deviceNeeded.connect(self.on_transmit_needs_device)
        self.transmit.stateChanged.connect(self._on_transmit_state)
        self.tabs.addTab(self.transmit, "📤 Transmit")
        self.tx_sign = QtWidgets.QPushButton()
        self.tx_sign.setToolTip("Press to stop sending")
        self.tx_sign.setStyleSheet("background:#c62828; color:white; font-weight:bold")
        self.tx_sign.clicked.connect(self.transmit.stop)
        self.tx_sign.hide()
        self.statusBar().addPermanentWidget(self.tx_sign)
        self.transmit.timer.timeout.connect(lambda: self.tx_sign.setText(self.transmit.on_air_text()))
        self.src_combo.currentIndexChanged.connect(self._set_transmit_practice)
        self._set_transmit_practice()
        self._replay_dialogs = []

    def _host(self, label: str, pages) -> QtWidgets.QTabWidget:
        """One tab that holds several related pages (features that did the same job, combined)."""
        h = QtWidgets.QTabWidget()
        h.setObjectName("subtabs")
        h.setDocumentMode(True)
        for w, name in pages:
            h.addTab(w, name)
        self.tabs.addTab(h, label)
        return h

    def _show(self, w: QtWidgets.QWidget):
        """Bring a page to the front, opening the combined tab (and any page tabs) it sits in."""
        for i in range(self.tabs.count()):
            top = self.tabs.widget(i)
            if top is w or top.isAncestorOf(w):
                self.tabs.setCurrentWidget(top)
                break
        par = w.parentWidget()
        while par is not None and par is not self:
            if isinstance(par, QtWidgets.QTabWidget) and not isinstance(par, type(self.tabs)):
                for k in range(par.count()):
                    pg = par.widget(k)
                    if pg is w or pg.isAncestorOf(w):
                        par.setCurrentIndex(k)
                        break
            par = par.parentWidget()

    def _build_meters_tab(self):
        from .decoders.meters import MeterTracker
        from .meters_view import MetersView
        self.meter_tracker = MeterTracker(os.path.join(self.dir_edit.text(), "Meters"))
        self.meters = MetersView(self.meter_tracker, self.settings)
        self.meters.startRequested.connect(self.start_meters)
        self.meters.stopRequested.connect(lambda: self._stop_kind("meters", self.meters))
        self.meters.bcdChanged.connect(
            lambda on: self._extra_kind == "meters" and setattr(self.engine.extra, "r900_bcd", on))
        self.sensors_host.addTab(self.meters, "🔌 Utility meters (900 MHz)")   # one place for sensors and meters

    def start_meters(self):
        from .decoders import meters
        self.meter_tracker.log_dir = os.path.join(self.dir_edit.text(), "Meters")
        center, fs, chans = meters.plan_tuning(self._rates())
        bcd = self.meters.r900_bcd()
        self._start_planned("meters", self.meters, center, fs, chans,
                            lambda fs_, ch: meters.MeterReceiver(fs_, ch, r900_bcd=bcd), gains=(32, 30, False))
        if self._extra_kind == "meters":
            c = chans[0]
            src = self.engine.source
            if isinstance(src, FileSource):
                fs, c = src.sample_rate, dict(c, lo=src.center_freq - 0.45 * src.sample_rate,
                                              hi=src.center_freq + 0.45 * src.sample_rate)
            self.meters.set_coverage(c["lo"], c["hi"], fs)
            self.status(f"Listening for utility meters on {c['lo'] / 1e6:.1f}-{c['hi'] / 1e6:.1f} MHz. "
                        "Most send every 10-60 s.", 10000)

    def _scan_location(self):
        f = self.aircraft.gps_fix()
        return (f.lat, f.lon) if f is not None else self.aircraft.home()

    def _on_scan_alert(self, ev: dict):
        self.status("🔔 " + str(ev.get("text", "")), 10000)
        try:
            QtWidgets.QApplication.beep()
            if getattr(self, "tray", None) is not None:
                if not self.tray.isVisible():          # Windows shows no balloon for a hidden tray icon
                    self.tray.show()
                self.tray.showMessage(edition.APP_NAME, str(ev.get("text", "")))
        except Exception:  # noqa: BLE001
            pass

    def _tune_station(self, hz: float, mode: str, name: str):
        """Tune from the trunk scanner's US list: listen there, whatever the radio was doing."""
        self.on_preset(Preset(hz, mode, name))
        if self.engine.source is None:
            self.start_btn.setChecked(True)

    def start_trunkscan(self):
        from . import trunkscan as TS
        src0 = self.engine.source
        fixed = isinstance(src0, FileSource)
        try:
            eng = self.tscan.build_engine(
                max_rate=max(self._rates()), rates=self._rates(),
                retune=None if fixed else (lambda hz: self.engine.set_center_freq(hz)),
                center_getter=lambda: self.engine.source.center_freq if self.engine.source else None,
                record_dir=os.path.join(self.dir_edit.text(), "Scanner"),
                log_dir=os.path.join(self.dir_edit.text(), "Trunking"),
                fixed_center=src0.center_freq if fixed else None, fixed_fs=src0.sample_rate if fixed else None)
        except ValueError as e:
            self._tell("Trunk scanner", str(e))
            self.tscan.set_running(None)
            return
        if self._start_extra("trunkscan", eng.center, eng.fs, gains=TS.GAINS) is None:
            eng.close()
            self.tscan.set_running(None)
            return
        self.engine.extra = eng
        self.tscan.set_running(eng)

    def start_ccfind(self):
        from . import trunkscan as TS
        fs = max(self._rates())
        f = self.tscan.build_finder(fs, retune=lambda hz: self.engine.set_center_freq(hz),
                                    center_getter=lambda: self.engine.source.center_freq if self.engine.source else None)
        src = self._start_extra("ccfind", f.first_center, fs, gains=TS.GAINS)
        if src is None or isinstance(src, FileSource):
            if isinstance(src, FileSource):
                self._tell("Find control channels",
                                                  "Finding control channels needs the live radio, not a recording.")
            self.tscan.set_finder(None)
            return
        self.engine.extra = f
        self.tscan.set_finder(f)

    def start_p25(self, chans):
        from .decoders import p25
        self.trunk_tracker.log_dir = os.path.join(self.dir_edit.text(), "Trunking")
        try:
            center, fs, planned = p25.plan_tuning(list(chans), self._rates())
        except ValueError as e:
            self._tell(
                "Trunking", "Those control channels are too far apart to hear at the same time "
                f"(the radio covers {max(self._rates()) * 0.8 / 1e6:g} MHz at once). Remove the ones furthest "
                f"from the others, or run them as separate groups.\n\n({e})")
            self.trunk.set_running(False)
            return
        self._start_planned("p25", self.trunk, center, fs, planned, lambda fs_, ch: p25.P25Receiver(fs_, ch),
                            gains=(32, 30, False))

    def start_eot(self, kinds):
        from .decoders import eot as E
        try:
            center, fs, ch = E.plan_tuning(list(kinds), self._rates())
        except ValueError as e:
            self._tell("End-of-Train", str(e))
            self.rail.eot.set_running(False)
            return
        self._start_planned("eot", self.rail.eot, center, fs, ch, lambda fs_, c: E.EotReceiver(fs_, c),
                            gains=(32, 30, False))

    def start_rail(self, req):
        from . import railroad as RR
        try:
            center, fs, ch = RR.plan_tuning(req["channels"], self._rates())
        except ValueError as e:
            self._tell("Railroad", str(e))
            self.rail.channels.set_running(False)
            return
        self._start_planned("rail", self.rail.channels, center, fs, ch, lambda fs_, c: RR.DefectDetectorRecorder(
            fs_, c, req["folder"], req["squelch_db"], monitor=req.get("monitor", False)), gains=(32, 30, False))

    def start_activity(self, req):
        from .decoders import activity as ACT
        center, fs, _ = ACT.plan_tuning(req["kind"], req.get("wide", False))
        src_center = [center]

        def make(fs_, _c):
            s = self.engine.source
            return ACT.ActivityMonitor(fs_, req["kind"], s.center_freq if isinstance(s, FileSource) else src_center[0])
        self._start_planned("activity", self.rail.activity, center, fs, [], make, gains=(24, 20, False))

    def open_receiver_for(self, p: Preset):
        """Frequency list entry whose mode is a receiver tab: show that tab and start it tuned there."""
        f, m = p.freq, p.mode
        self._stop_drone_modes()
        for stop, on in ((self.stop_adsb, self.engine.adsb), (self.stop_ais, self.engine.ais),
                         (self.stop_scan, self.engine.scanner)):
            if on is not None:
                stop()
        if m == "GPS":
            self.tabs.setCurrentWidget(self.view)
            i = min(range(self.rate_combo.count()), key=lambda k: abs(self.rate_combo.itemData(k) - 4e6))
            self.rate_combo.setCurrentIndex(i)
            self.freq_box.setValue(f / 1e6)
            self.status("GPS is weaker than the noise floor, so it only shows as a slight rise; "
                        "a GPS receiver finds it by correlation.", 10000)
            return
        if m == "SENSOR":
            self.tabs.setCurrentWidget(self.sensors)
            i = self.sensors.band.findData(f)
            if i < 0:
                i = min(range(self.sensors.band.count()),
                        key=lambda k: abs((self.sensors.band.itemData(k) or 0) - f))
                if abs((self.sensors.band.itemData(i) or 0) - f) > 1e3:
                    i = self.sensors.band.findData(None)
                    self.sensors.custom_mhz.setValue(f / 1e6)
            if i >= 0:
                self.sensors.band.setCurrentIndex(i)
            self.start_sensors(float(self.sensors.selected_frequency()))
        elif m == "METER":
            self._show(self.meters)
            self.start_meters()
        elif m == "SONDE":
            self.tabs.setCurrentWidget(self.sonde)
            band = "1680" if f > 1000e6 else "400"
            (self.sonde.mode_1680 if band == "1680" else self.sonde.mode_400).setChecked(True)
            self.start_sonde([{"type": "search", "band": band}])
        elif m == "ACARS":
            self.tabs.setCurrentWidget(self.acars)
            self.start_acars([{"freq": f, "label": p.name}])
        elif m == "LORA":
            from .decoders import meshtastic as mesh
            self.tabs.setCurrentWidget(self.lora)
            chans = [c for c in self.lora.selected_channels() if abs(c["freq"] - f) < 1e3]
            if not chans:
                chans = [c for c in mesh.preset_channels(list(mesh.PRESETS)) if abs(c["freq"] - f) < 1e3][:1]
            if not chans:
                chans = mesh.preset_channels([mesh.DEFAULT_PRESET])
            self.start_lora(chans)
        elif m == "WXSAT":
            self.tabs.setCurrentWidget(self.weather)
            self.status("Pictures come only during a satellite pass: pick one in the list, or tick "
                        "Auto to record the next pass.", 10000)
        elif m == "EOT":
            self.tabs.setCurrentWidget(self.rail)
            self.rail.tabs.setCurrentWidget(self.rail.eot)
            self.start_eot(["EOT", "HOT"])
        elif m == "RAIL":
            self.tabs.setCurrentWidget(self.rail)
            self.rail.tabs.setCurrentWidget(self.rail.channels)
            req = self.rail.channels.request()
            req["channels"] = [f]
            self.start_rail(req)
        elif m in ("PTC", "TOLL", "FOB"):
            self.tabs.setCurrentWidget(self.rail)
            self.rail.tabs.setCurrentWidget(self.rail.activity)
            kind = {"PTC": "ptc", "TOLL": "toll"}.get(m) or ("fob315" if f < 400e6 else "fob433")
            self.start_activity({"kind": kind, "wide": False})
        elif m == "TRUNK":
            self._show(self.trunk)
            self.trunk.add_many(f"{f / 1e6:.5f}")
            self.start_p25([{"freq": f, "label": p.name}])
        elif m == "CAM":
            self._show(self.camfinder)
            self.camfinder._start()

    # camera finder (runs on engine.tool at 20 Msps, like the drone modes)
    def start_camfinder(self, o: dict):
        from .camfinder import CameraFinder
        self._stop_other_modes("cam")
        src = self.engine.source
        if isinstance(src, FileSource):
            f = CameraFinder(bands=o.get("bands", ()), wifi_channels=o.get("wifi_channels", []), tunable=False)
        else:
            src = self._ensure_wide(2437e6)
            if src is None:
                self.camfinder.attach(None)
                return
            if isinstance(src, SoapySource):
                self._mode_gains(32, 30, False)
            f = CameraFinder(bands=o.get("bands", ()), wifi_channels=o.get("wifi_channels", []))
        self.engine.tool = f
        self.camfinder.attach(f)
        self.status("Camera finder: sweeping for video transmitters and camera Wi-Fi.", 8000)

    def stop_camfinder(self, leave: bool = True):
        from .camfinder import CameraFinder
        if isinstance(self.engine.tool, CameraFinder):
            self.engine.tool = None
        self.camfinder.attach(None)
        self._restore_user_gains()
        if leave:
            self._leave_wide()

    # Wi-Fi hotspot locator (beacons only, 20 Msps, engine.tool like the camera finder)
    def start_hotspots(self, o: dict):
        from .hotspots import HotspotFinder
        self._stop_other_modes("hotspots")
        src = self.engine.source
        if isinstance(src, FileSource):
            f = HotspotFinder(o.get("channels") or [], tunable=False)
        else:
            src = self._ensure_wide(2412e6)
            if src is None:
                self.hotspots.attach(None)
                return
            if isinstance(src, SoapySource):
                self._mode_gains(32, 30, False)
            f = HotspotFinder(o.get("channels") or [])
        self.engine.tool = f
        self.hotspots.attach(f)
        self.status("Wi-Fi hotspot locator: hopping channels and listing networks from their beacons.", 8000)

    def stop_hotspots(self, leave: bool = True):
        from .hotspots import HotspotFinder
        if isinstance(self.engine.tool, HotspotFinder):
            self.engine.tool = None
        self.hotspots.attach(None)
        self._restore_user_gains()
        if leave:
            self._leave_wide()

    def _camfinder_watch(self, hz: float):
        self.stop_camfinder(leave=False)
        self.tabs.setCurrentWidget(self.fpv_view)
        self.start_video(hz)

    # decode a recording / identify
    def open_replay(self, path: str | None = None):
        from .replay import ReplayDialog
        d = ReplayDialog(self, self.dir_edit.text(), self.settings)
        self._replay_dialogs = [x for x in self._replay_dialogs if x.isVisible()] + [d]
        if path:
            d.open_file(path)
        d.show()

    def identify_here(self):
        res = self.measure_signal()
        if isinstance(res, dict):
            self._show_identified(res)
        else:
            self._tell("Identify", res)

    def _identify(self, f: float) -> dict | None:
        """What sigid makes of the last few seconds at `f`; None without enough of them."""
        from . import sigid
        e = self.engine
        bw = max(25e3, float(self._bandwidth() or 25e3))
        t1 = time.time()
        # 2.5 s back, so short bursts (meters, remotes, sensors) are caught; shorter if that's all there is
        got = None
        rate = float(getattr(e.source, "sample_rate", 2e6) or 2e6)
        longest = max(0.6, min(2.6, 12e6 / rate + 0.1))     # keep the copy under ~100 MB at high rates
        for back in sorted({longest, 1.1 if longest > 1.1 else longest, 0.6}, reverse=True):
            got = self.scrub.extract_iq(t1 - back, t1 - 0.1, f - 2 * bw, f + 2 * bw)
            if got is not None and got[0].size >= 4096:
                break
        if got is None:
            return None
        iq, center, fs, _t = got
        hw = getattr(e.source, "center_freq", None)
        from . import siglib_view
        res = sigid.identify(iq, fs, center, f, notch_hz=hw, overloaded=bool(getattr(e, "overload", False)),
                             library=siglib_view.library())          # My signals: what you've saved before
        self._last_sigid = (float(res.get("freq") or f or 0.0), res)   # lockout tags
        return res

    @staticmethod
    def _identified_lines(res: dict) -> list[str]:
        from . import sigid
        lines = [sigid.summary_line(res), ""]
        for c in (res.get("candidates") or [])[:5]:
            lines.append(f"{c['confidence'] * 100:.0f}%  {c['name']}: {c['reason']}")
        for n in res.get("notes") or []:
            lines.append(f"Note: {n}")
        return lines

    def on_my_signals(self):
        """My signals: the signals you've named, to see, rename, delete or export."""
        from . import siglib_view
        siglib_view.LibraryDialog(self, siglib_view.library()).exec()

    def _save_to_my_signals(self, res: dict):
        from . import siglib_view
        lib = siglib_view.library()
        name = siglib_view.ask_name(self, res, lib)
        if name:
            siglib_view.save_result(self, res, lib, name, notify=lambda m: self.status(m, 8000))

    def on_3d_waterfall(self):
        """Show the 3D waterfall in the first scope (GPU edition)."""
        combo = getattr(getattr(self, "display", None), "scope", None)
        i = combo.findData("3d") if combo is not None else -1
        if i < 0:
            self.status("The 3D waterfall is in the GPU edition (HackRF Studio 2 GPU).", 8000)
            return
        combo.setCurrentIndex(i)
        if hasattr(self, "_point_at"):
            self._point_at(combo)

    def _show_identified(self, res: dict):
        if getattr(self, "night", None) is not None:   # nobody there: log it, no dialog
            self._tell("Signal identifier", "\n".join(self._identified_lines(res)))
            return
        from . import siglib_view
        siglib_view.show_result(self, res, notify=lambda m: self.status(m, 8000))   # + Save to My signals…

    # generic start/stop for the receivers on engine.extra
    def _stop_kind(self, kind: str, view):
        if self._extra_kind == kind:
            self._stop_extra()
        else:
            view.set_running(False)

    def _start_planned(self, kind: str, view, center: float, fs: float, chans: list, make, gains=(32, 30, False)):
        src = self._start_extra(kind, center, fs, gains=gains)
        if src is None:
            view.set_running(False)
            return
        if isinstance(src, FileSource):
            fs = src.sample_rate
            for ch in chans:
                if isinstance(ch, dict) and "freq" in ch:
                    ch["freq_offset"] = ch["freq"] - src.center_freq
                if isinstance(ch, dict) and ch.get("type") == "search":
                    ch["center"] = src.center_freq
        try:
            rx = make(fs, chans)
        except Exception as e:  # noqa: BLE001
            self._extra_kind = None
            self._tell_warn("Receiver", f"Couldn't start it:\n{e}")
            view.set_running(False)
            return
        self.engine.extra = rx
        view.set_running(True)

    def start_sensors(self, freq: float):
        from .decoders import ism
        center, fs, off = ism.plan_tuning(freq)
        show = self.sensors.show_unknown()
        holder = [{"freq": freq, "freq_offset": off}]
        self._start_planned("ism", self.sensors, center, fs, holder,
                            lambda fs_, ch: ism.IsmReceiver(fs_, ch[0]["freq_offset"], show_unknown=show),
                            gains=(24, 20, False))
        if self._extra_kind == "ism":
            self.status(f"Listening for sensors on {freq / 1e6:.2f} MHz. Most send every 15-60 s.", 10000)

    def start_sonde(self, req):
        from .decoders import sonde
        try:
            center, fs, chans = sonde.plan_tuning(list(req))
            p = self._radio_profile()
            if (p is not None and not isinstance(self.engine.source, FileSource) and p.can(center, fs)
                    and any(r.get("type") == "search" for r in req)):
                # a narrower radio searches the busiest part of the band (402-404 MHz) instead
                fs = self._fit_rate(2.4e6)
                half = 0.4 * fs
                center = 403e6
                chans = [{"type": "search", "kind": "400", "center": center, "lo": center - half, "hi": center + half}]
                self.status(f"The {p.name} is narrower than a HackRF, so it searches "
                            f"{(center - half) / 1e6:.1f}-{(center + half) / 1e6:.1f} MHz.", 10000)
        except ValueError as e:
            self._tell("Weather balloons", str(e))
            self.sonde.set_running(False)
            return
        self._start_planned("sonde", self.sonde, center, fs, chans, lambda fs_, ch: sonde.SondeReceiver(fs_, ch))
        if self._extra_kind == "sonde":
            self.status("Listening for weather balloons. NWS launches are around 5-6 AM and 5-6 PM Central.", 10000)

    def start_acars(self, chans):
        from .decoders import acars
        try:
            center, fs, planned = acars.plan_tuning(list(chans), self._rates())
        except ValueError as e:
            self._tell("ACARS", f"Those channels don't fit in one tuning: {e}")
            self.acars.set_running(False)
            return
        self._start_planned("acars", self.acars, center, fs, planned, lambda fs_, ch: acars.AcarsReceiver(fs_, ch),
                            gains=(32, 30, False))

    def _tick_v06(self):
        rx, kind = self.engine.extra, self._extra_kind
        if rx is None:
            return
        try:
            if kind == "ism":
                for ev in rx.take_events():
                    self.sensor_tracker.handle(ev)
                    self.aircraft.sensor_feed(ev)
                self.sensors.refresh(rx.stats())
            elif kind == "sonde":
                for f in rx.take_frames():
                    self.sonde_tracker.handle(f)
                self.sonde.refresh(rx.stats())
            elif kind == "acars":
                for m in rx.take_messages():
                    self.acars_tracker.handle(m)
                self.acars.refresh(rx.stats())
            elif kind == "p25":
                for m in rx.take_messages():
                    self.trunk_tracker.handle(m)
                self.trunk_tracker.flush_log()
                self.trunk.refresh(rx.stats())
            elif kind == "meters":
                for ev in rx.take_events():
                    self.meter_tracker.handle(ev)
                self.meters.refresh(rx.stats())
            elif kind in ("eot", "rail", "activity"):
                tr = {"eot": self.eot_tracker, "rail": self.clip_tracker, "activity": self.act_tracker}[kind]
                for ev in rx.take_events():
                    tr.handle(ev)
                if kind == "rail":
                    a = rx.take_audio()
                    if a is not None:
                        self.audio.write(a)
                self.rail.panel(kind).refresh(rx.stats())
        except Exception as e:  # noqa: BLE001
            self.status(f"Receiver update failed: {type(e).__name__}: {e}", 8000)

    # phone remote
    REMOTE_RECEIVERS = {"adsb": "ADS-B (aircraft)", "ais": "AIS (ships)", "rid": "Remote ID (drones)",
                        "lora": "LoRa / Meshtastic", "sensors": "433 MHz sensors", "sonde": "Weather balloons",
                        "acars": "ACARS"}

    def start_remote(self, d: dict):
        from .webremote import RemoteServer
        try:
            self.remote = RemoteServer(None, **d)
            self.remote.start()
        except (OSError, TypeError, ValueError) as e:
            self.remote = None
            host = d.get("host") or "0.0.0.0"
            hint = ("another program (or another copy of HackRF Studio) may be using it: pick a different port"
                    if host in ("0.0.0.0", "127.0.0.1") else
                    f"this PC may not have the address {host} any more: set Listen on to All networks")
            self.remote_view.set_error(f"Couldn't turn on remote access on port {d.get('port')}: {hint}.\n({e})")
            return
        self._remote_presets()
        self.audio.tap = lambda a, r: self.remote is not None and self.remote.push_audio(a, r)
        self.remote_view.pair_code = self.remote.new_pair_code
        self.remote_view.set_running(True, self.remote.urls())

    def stop_remote(self):
        if self.remote is not None:
            self.audio.tap = None
            try:
                self.remote.stop()
            finally:
                self.remote = None
        self.remote_view.pair_code = None
        self.remote_view.set_running(False, [])

    def _remote_presets(self):
        try:
            self.remote.push_presets([{"name": p.name, "freq": p.freq, "mode": p.mode, "group": g}
                                      for g, items in self.presets.groups() for p in items])
        except Exception:  # noqa: BLE001
            pass

    def _remote_running(self) -> dict:
        e = self.engine
        return {"adsb": e.adsb is not None, "ais": e.ais is not None, "rid": e.drones is not None,
                "lora": self._extra_kind == "lora", "sensors": self._extra_kind == "ism",
                "sonde": self._extra_kind == "sonde", "acars": self._extra_kind == "acars"}

    def _tick_remote(self):
        r = self.remote
        for c in r.take_commands():
            try:
                self._apply_remote(c)
            except Exception as ex:  # noqa: BLE001
                self.status(f"Phone command failed: {ex}", 5000)
        if self._ticks % 6 == 0:
            lna, vga, amp = self._gains()
            r.push_state({"freq": self.engine.listen_freq, "mode": self.mode_combo.currentText(),
                          "bw": self._bandwidth(), "lna": lna, "vga": vga, "amp": amp,
                          "running": self.engine.source is not None, "receivers": self._remote_running(),
                          "receiver_labels": self.REMOTE_RECEIVERS, "modes": list(MODES),
                          "status": self.statusBar().currentMessage(), **self._extras_state()})
        if self._ticks % 30 == 0:
            self.remote_view.set_clients(r.clients())
            if r.clients():
                tr = {"aircraft": self.tracker.snapshot(), "drones": self.drone_tracker.snapshot(),
                      "mesh": self.mesh_tracker.positions()}
                try:
                    tr["ships"] = self.engine.decoders.ais.snapshot()
                    tr["aprs"] = self.engine.decoders.aprs.snapshot()
                except Exception:  # noqa: BLE001
                    pass
                if self.tracker.home:
                    tr["home"] = {"lat": self.tracker.home[0], "lon": self.tracker.home[1]}
                r.push_trackers(tr)

    def _apply_remote(self, c: dict):
        cmd = c.get("cmd")
        if cmd in ("tune", "preset"):
            if cmd == "preset" and c.get("mode") in MODES:
                self.mode_combo.setCurrentText(c["mode"])
            self.freq_box.setValue(float(c["freq"]) / 1e6)
        elif cmd == "mode" and c.get("mode") in MODES:
            self.mode_combo.setCurrentText(c["mode"])
        elif cmd == "gain":
            lna, vga, amp = self._gains()
            self._set_gains(c.get("lna", lna), c.get("vga", vga), c.get("amp", amp))
        elif cmd == "radio":
            self.start_btn.setChecked(bool(c.get("on")))
        elif cmd == "receiver":
            self._set_receiver(c.get("name"), bool(c.get("on")))
        else:
            self._apply_extras(c)

    def _set_receiver(self, name: str, on: bool):
        """Start or stop one of REMOTE_RECEIVERS with the settings chosen in its tab."""
        running = self._remote_running().get(name)
        if running is None or running == on:
            return
        if name == "adsb":
            self.aircraft.set_running(on)
            self.start_adsb() if on else self.stop_adsb()
        elif name == "ais":
            self.start_ais() if on else self.stop_ais()
        elif name == "rid":
            self.start_drones(self.drones_view.plan_key()) if on else self.stop_drones()
        elif name == "lora":
            self.start_lora(self.lora.selected_channels()) if on else self.stop_lora()
        elif name == "sensors":
            self.start_sensors(self.sensors.selected_frequency()) if on else self._stop_kind("ism", self.sensors)
        elif name == "sonde":
            self.start_sonde(self.sonde.requests()) if on else self._stop_kind("sonde", self.sonde)
        elif name == "acars":
            self.start_acars(self.acars.selected_channels()) if on else self._stop_kind("acars", self.acars)

    def _show_on_map(self, lat: float, lon: float):
        self.tabs.setCurrentWidget(self.aircraft)
        self.aircraft.focus_point(lat, lon)

    def _on_weather_home(self, home):
        if home and self.aircraft.gps.kind == "manual":
            self.aircraft.lat_edit.setText(f"{home[0]:.5f}")
            self.aircraft.lon_edit.setText(f"{home[1]:.5f}")
            self.aircraft.apply_home(quiet=True)

    # alerts
    def _alerts_tab_title(self, n: int):
        i = self.tabs.indexOf(self.alerts)
        self.tabs.setTabText(i, f"🔔 Alerts ({n})" if n else "🔔 Alerts")
        self.tabs.tabBar().setTabTextColor(i, QtGui.QColor("#ffb74d") if n else QtGui.QColor())

    def _on_alert(self, alert):
        self._note_alert(alert)
        if self.alerts.sound_enabled():
            self.alerts.play_sound()
        if self.alerts.popup_enabled() and self.tray is not None:
            if not self.tray.isVisible():
                self.tray.show()
            self.tray.showMessage(alert.title, alert.detail or alert.what, self.alerts.tray_icon(alert), 8000)
        self.status(f"🔔 {alert.title}", 10000)

    def _tick_alerts(self):
        fpv = self._fpv_auto.hits if self._fpv_auto is not None else None
        self.alerts.check(adsb_tracker=self.tracker, drone_tracker=self.drone_tracker,
                          ais_tracker=self.engine.decoders.ais, fpv_hits=fpv, home=self.tracker.home)
        if self.tabs.currentWidget() is self.alerts and self.alerts.unread:
            self.alerts.mark_read()

    # narrowband receivers on engine.extra (weather satellites, LoRa)
    def _start_extra(self, kind: str, center: float, fs: float, gains=(32, 30, False)):
        """Stop whatever else runs and tune the HackRF to `center` at `fs`. Returns the source or None."""
        if not self._radio_check(center, fs, {"weather": "Weather satellites", "lora": "LoRa",
                                              "ism": "Sensors", "sonde": "Weather balloons",
                                              "acars": "ACARS", "p25": "P25 trunking",
                                              "trunkscan": "Trunk scanner", "ccfind": "Find control channels", "eot": "End-of-Train",
                                              "rail": "Railroad recorder",
                                              "activity": "Activity monitor",
                                              "meters": "Utility meters"}.get(kind, "This mode")):
            return None
        self._stop_other_modes("")
        self._stop_extra()
        src = self.engine.source
        if isinstance(src, FileSource):
            return src
        self.rate_combo.blockSignals(True)
        i = self.rate_combo.findData(fs)
        if i >= 0:
            self.rate_combo.setCurrentIndex(i)
        self.rate_combo.blockSignals(False)
        if src is None:
            self.engine.listen_freq = center
            self._sim_cap = max(4e6, fs)
            try:
                self.start_btn.setChecked(True)
            finally:
                self._sim_cap = 4e6
            src = self.engine.source
            if src is None:
                return None
        if src.sample_rate != fs and src.can_set_rate:
            self.engine.set_sample_rate(fs)
            src.sample_rate = fs
        if src.can_tune:
            self.engine.set_center_freq(center)
            src.center_freq = center
        self.engine.set_baseband_filter(None)
        if isinstance(src, SoapySource) and gains:
            self._mode_gains(*gains)
        self.engine.listening = False
        self.audio.clear()
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(center / 1e6)
        self.freq_box.blockSignals(False)
        self.engine.listen_freq = center
        self._extra_kind = kind
        self._sync_view()
        return src

    def _stop_extra(self):
        kind, rx = self._extra_kind, self.engine.extra
        if kind is None and rx is None:
            return
        self.engine.extra = None
        self._extra_kind = None
        if kind == "weather":
            try:
                self.weather.finish(rx)
            except Exception as e:  # noqa: BLE001
                self.status(f"Couldn't save the weather pictures: {e}", 10000)
            self._weather_sat = None
            self.weather.set_running(None)
        elif kind == "lora":
            if rx is not None:
                for f in rx.take_frames():
                    self.mesh_tracker.handle(f)
            self.lora.set_running(False)
        elif kind == "trunkscan":
            self.tscan.set_running(None)          # the engine is closed below (writes the last log rows)
        elif kind == "ccfind":
            self.tscan.set_finder(None)
        elif kind in ("ism", "sonde", "acars", "p25", "eot", "rail", "activity", "meters"):
            self._tick_v06()
            if kind == "p25":
                self.trunk_tracker.flush_log(force=True)
            {"ism": self.sensors, "sonde": self.sonde, "acars": self.acars, "p25": self.trunk,
             "eot": self.rail.eot, "rail": self.rail.channels, "activity": self.rail.activity,
             "meters": self.meters}[kind].set_running(False)
        if rx is not None:
            try:
                rx.close()
            except Exception:  # noqa: BLE001
                pass
        self._restore_user_gains()
        self.engine.listening = self.speed_combo.currentData() == 1.0

    # weather satellites (Meteor LRPT)
    WX_RATE = 2e6

    WX_OFFSET = 250e3        # the satellite sits this far above the HackRF's centre (away from the DC spike)

    def start_weather(self, sat):
        from .decoders.lrpt import LrptReceiver
        f = float(sat.get("freq_hz", 137.1e6))
        src = self._start_extra("weather", f - self.WX_OFFSET, self.WX_RATE, gains=(32, 30, False))
        if src is None:
            self.weather.set_running(None)
            return
        offset = f - src.center_freq
        dop = self.weather.doppler_for(sat)
        try:
            rx = LrptReceiver(src.sample_rate, offset + dop, mode=str(sat.get("lrpt_mode", "auto")))
        except Exception as e:  # noqa: BLE001
            self._extra_kind = None
            self._tell_warn("Weather satellites", f"Couldn't start the picture decoder:\n{e}")
            self.weather.set_running(None)
            return
        self._weather_sat = dict(sat, _offset=offset)
        self.engine.extra = rx
        self.weather.set_running(sat)
        self.status(f"Receiving {sat.get('name', 'the satellite')} on {f / 1e6:.3f} MHz. The picture builds up "
                    "while it's above the horizon.", 10000)

    def stop_weather(self):
        if self._extra_kind == "weather":
            self._stop_extra()
        else:
            self.weather.set_running(None)

    def _tick_weather(self):
        rx = self.engine.extra
        if rx is None or self._extra_kind != "weather":
            return
        now = time.monotonic()
        if now - self._doppler_t >= 1.0 and self._weather_sat is not None:
            self._doppler_t = now
            try:
                rx.set_offset(self._weather_sat["_offset"] + self.weather.doppler_for(self._weather_sat))
            except Exception:  # noqa: BLE001
                pass
        self.weather.update_from(rx)

    # LoRa / Meshtastic
    def start_lora(self, chans):
        from .decoders import lora as L
        try:
            center, fs, planned = L.plan_tuning(list(chans), self._rates())
        except ValueError as e:
            self._tell("LoRa", f"Those channels don't fit in one tuning: {e}")
            self.lora.set_running(False)
            return
        src = self._start_extra("lora", center, fs, gains=(32, 30, False))
        if src is None:
            self.lora.set_running(False)
            return
        if isinstance(src, FileSource):
            for ch in planned:
                ch["freq_offset"] = ch.get("freq", center + ch["freq_offset"]) - src.center_freq
            fs = src.sample_rate
        try:
            rx = L.LoraReceiver(fs, planned)
        except Exception as e:  # noqa: BLE001
            self._extra_kind = None
            self._tell_warn("LoRa", f"Couldn't start the LoRa receiver:\n{e}")
            self.lora.set_running(False)
            return
        self.engine.extra = rx
        self.lora.set_running(True)
        names = ", ".join(c.get("label", "") for c in planned)
        self.status(f"LoRa receiver running: {names}. Meshtastic nodes beacon every few minutes to hours, "
                    "so give it time.", 10000)

    def stop_lora(self):
        if self._extra_kind == "lora":
            self._stop_extra()
        else:
            self.lora.set_running(False)

    def _tick_lora(self):
        rx = self.engine.extra
        if rx is None or self._extra_kind != "lora":
            return
        for f in rx.take_frames():
            try:
                self.mesh_tracker.handle(f)
            except Exception as e:  # noqa: BLE001
                self.status(f"LoRa packet not understood: {e}", 5000)
        self.lora.refresh(rx.stats())

    # recordings tab -> playback
    def open_recording(self, path: str):
        self.on_open_file(path)
