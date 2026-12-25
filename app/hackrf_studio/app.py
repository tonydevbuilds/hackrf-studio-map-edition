"""HackRF Studio main window."""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__, radios, updater
from .adsb import ADSB_FREQ, AdsbTracker
from .aircraft_view import AircraftView
from .audio import AudioOutput
from . import edition, styles
from .catalog import TAB_MODES
from .decoders.hub import auto_decoders
from .decoders.remoteid import DroneTracker
from .decoders_view import DecodersView
from .drones import AUTO, plan_for_freq
from .drones_view import DronesView
from .dsp import MODES
from .engine import RadioEngine
from .fpv_view import FpvView
from .presets_view import Preset, PresetsView
from .rfmeter import PowerTrack
from .scanner import Channel, Scanner
from .scanner_view import ScannerView
from .sources import (FileInfo, FileSource, HackRFSource, SimulatedSource, SoapySource, SourceError)
from .survey_view import SurveyView
from .views import SpectrumView
from .app_common import ICON, SAMPLE_RATES, fmt_bw, fmt_hz
from .app_look import LookMixin
from .app_gpu import GpuMixin
from .app_updates import UpdatesMixin
from .app_receivers import ReceiversMixin
from .app_drones import DronesMixin
from .app_sweeps import SweepsMixin
from .app_radio import RadioMixin
from .app_assistant import AssistantMixin
from .app_extras import ExtrasMixin


STEPS = [("1 kHz", 1e3), ("5 kHz", 5e3), ("6.25 kHz", 6.25e3), ("8.33 kHz", 8.333e3),
         ("10 kHz", 10e3), ("12.5 kHz", 12.5e3), ("25 kHz", 25e3), ("100 kHz", 100e3),
         ("200 kHz", 200e3), ("1 MHz", 1e6)]


class FrequencyBox(QtWidgets.QDoubleSpinBox):
    """MHz entry with a big font and a configurable step."""

    def __init__(self):
        super().__init__()
        self.setDecimals(6)
        self.setRange(1.0, 6000.0)
        self.setSuffix(" MHz")
        self.setKeyboardTracking(False)
        self.setAccelerated(True)
        f = self.font()
        f.setPointSize(f.pointSize() + 5)
        f.setBold(True)
        self.setFont(f)
        self.setMinimumHeight(36)


class MainWindow(LookMixin, GpuMixin, UpdatesMixin, ReceiversMixin, DronesMixin, SweepsMixin, RadioMixin,
                 ExtrasMixin, AssistantMixin, QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{edition.APP_NAME} {__version__}")
        self.resize(1400, 860)
        self.settings = edition.settings()
        # Always start in the Professional style (the Style menu still switches while running)
        self._style_was = self.settings.value("style", None)
        self.settings.setValue("style", styles.DEFAULT)

        self.audio = AudioOutput()
        self.engine = RadioEngine(self.audio)
        self.file_info: FileInfo | None = None

        self.view = SpectrumView()
        self.view.tuneRequested.connect(self.on_click_tune)
        self.tracker = AdsbTracker()
        self.drone_tracker = DroneTracker()
        hub = self.engine.decoders
        self.aircraft = AircraftView(self.tracker, self.settings, ships=hub.ais, aprs=hub.aprs,
                                     drones=self.drone_tracker)
        self.aircraft.startRequested.connect(self.start_adsb)
        self.aircraft.stopRequested.connect(self.stop_adsb)
        self.aircraft.aisStartRequested.connect(self.start_ais)
        self.aircraft.aisStopRequested.connect(self.stop_ais)
        self.aircraft.droneStartRequested.connect(lambda: self.start_drones(self.drones_view.plan_key()))
        self.aircraft.droneStopRequested.connect(self.stop_drones)
        self.decoders = DecodersView(self.settings)
        self.decoders.enabledChanged.connect(self.engine.decoders.set_enabled)
        self.decoders.picture.faxNow.connect(self.engine.decoders.start_fax)
        self.fpv_view = FpvView(self.settings, lambda: self.dir_edit.text())
        self._fpv_auto = None          # fpvscan.FpvAutoScan while auto-scan runs
        self.fpv_view.watchRequested.connect(lambda hz: (self._fpv_auto_stop(), self.start_video(hz)))
        self.fpv_view.stopRequested.connect(lambda: (self._fpv_auto_stop(), self.stop_video()))
        self.fpv_view.scanRequested.connect(lambda ch, w: (self._fpv_auto_stop(), self.start_fpv_scan(ch, w)))
        self.fpv_view.scanStopRequested.connect(self.stop_fpv_scan)
        self.fpv_view.autoToggled.connect(self.on_fpv_auto)
        self.fpv_view.nextRequested.connect(self.on_fpv_next)
        self.fpv_view.optionsChanged.connect(self.on_video_options)
        self.drones_view = DronesView(self.drone_tracker, self.settings)
        self.drones_view.startRequested.connect(self.start_drones)
        self.drones_view.stopRequested.connect(self.stop_drones)
        self.drones_view.planChanged.connect(self.on_drone_plan)
        self.drones_view.showOnMapRequested.connect(self.on_show_drone)
        self.finder = self.drones_view.finder
        self.finder.deviceNeeded.connect(self.on_finder_needs_device)
        self.finder.watchRequested.connect(self.start_video)
        self.finder.trackRequested.connect(self.start_track)
        self.finder.trackStopRequested.connect(self.stop_track)
        self.finder.toneChanged.connect(lambda on: isinstance(self.engine.tool, PowerTrack)
                                        and setattr(self.engine.tool, "tone", on))
        self.finder.peakResetRequested.connect(lambda: isinstance(self.engine.tool, PowerTrack)
                                               and self.engine.tool.reset_peak())
        self._sim_cap = 4e6          # the simulator runs at up to 4 Msps, except in the 20 Msps drone modes
        self._video_hz: float | None = None
        self._scan_then_watch = False
        from .grouped_tabs import GroupedTabs
        self.tabs = GroupedTabs()
        self.tabs.addTab(self.view, "Spectrum && waterfall")
        self.tabs.addTab(self.aircraft, "🗺 Map (aircraft, ships, APRS, drones)")
        self.tabs.addTab(self.fpv_view, "📹 FPV video")
        self.tabs.addTab(self.drones_view, "🛸 Drones")
        self.tabs.addTab(self.decoders, "📟 Decoders")
        self.setCentralWidget(self.tabs)
        self._ticks = 0
        self._scan_current = None

        self._build_controls()
        self.scanner_view = ScannerView(self.presets.groups, self.settings,
                                        log_folder=lambda: os.path.join(self.dir_edit.text(), "Scanner logs"),
                                        radio_busy=self._scan_blocker)
        self.scanner_view.scheduleNote.connect(lambda m: self.status(m, 15000))
        self.scanner_view.startRequested.connect(self.start_scan)
        self.scanner_view.stopRequested.connect(self.stop_scan)
        self.scanner_view.tuneRequested.connect(self.on_scan_hit_tune)
        self.tabs.addTab(self.scanner_view, "🔎 Scanner")
        self.survey = SurveyView(self.presets.all_presets, self.settings)
        self.survey.deviceNeeded.connect(self.on_survey_needs_device)
        self.survey.tuneRequested.connect(self.on_survey_tune)
        self.tabs.addTab(self.survey, "📊 Band survey")
        self._build_v05_tabs()
        if os.path.isfile(ICON):
            self.setWindowIcon(QtGui.QIcon(ICON))
        self._build_menu()
        self._build_assistant()
        self._build_status()
        self._build_extras()
        self._default_layout = (self.saveState(), self.size())
        self._load_settings()
        self.src_combo.currentIndexChanged.connect(self.on_radio_changed)

        self._updateFound.connect(self._on_update_found)
        self._updateFailed.connect(self._on_update_failed)
        self._downloadProgress.connect(self._on_download_progress)
        self._downloadDone.connect(self._on_download_done)

        self._updating = False         # an update is downloading: the radio stays off
        self._reinstall = False        # "Try again" after an update that didn't work
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.timer.start(33)

        if not self.audio.available:
            self.status(f"No audio output available ({self.audio.error}). Spectrum still works.", 0)

        # quiet update check at most once a day
        last = self._setting_num("last_update_check", 0.0, float)
        if time.time() - last > 20 * 3600:
            QtCore.QTimer.singleShot(4000, lambda: self.check_updates(quiet=True))

        self._start_gpu()
        if self._style_was not in (None, styles.DEFAULT, "standard"):
            self.apply_style_layout()     # last run ended in another style's layout: put the panels back
        self.apply_look()
        self._shortcutsFound.connect(self._on_shortcuts_found)
        QtCore.QTimer.singleShot(1500, self._startup_questions)
        from . import display_panel                       # something to see: FM radio if a HackRF is there
        QtCore.QTimer.singleShot(600, lambda: display_panel.maybe_start_fm(self))

    # ================================================================ UI build
    def _build_controls(self):
        panel = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(panel)
        v.setSpacing(8)

        # ---- Source --------------------------------------------------------
        g = QtWidgets.QGroupBox("Source")
        f = QtWidgets.QFormLayout(g)
        self.src_combo = QtWidgets.QComboBox()
        self.src_combo.addItem("HackRF One", "hackrf")
        self.src_combo.addItem("Simulator (no hardware)", "sim")
        for r in radios.RADIOS[1:]:
            self.src_combo.addItem(r.name, r.driver)
        self.src_combo.setToolTip("The radio to use. HackRF One does everything; other radios cover less,\n"
                                  "so the tabs they can't use are greyed out.")
        f.addRow("Device", self.src_combo)
        self.rate_combo = QtWidgets.QComboBox()
        for r in SAMPLE_RATES:
            self.rate_combo.addItem(f"{r / 1e6:g} Msps", r)
        self.rate_combo.setToolTip("Bandwidth shown on screen. Higher rates use more CPU.\n"
                                   "8-10 Msps is a good default for HackRF.")
        self.rate_combo.currentIndexChanged.connect(self.on_rate)
        f.addRow("Sample rate", self.rate_combo)
        self.ppm_spin = QtWidgets.QDoubleSpinBox()
        self.ppm_spin.setRange(-100.0, 100.0)
        self.ppm_spin.setDecimals(1)
        self.ppm_spin.setSingleStep(0.1)
        self.ppm_spin.setSuffix(" ppm")
        self.ppm_spin.setToolTip(
            "Frequency correction for the radio's clock (crystal), in parts per million.\n"
            "A HackRF is often 5-20 ppm off: at 450 MHz, 10 ppm is 4.5 kHz, enough for\n"
            "narrow signals and decoders to miss. Tune to a station whose frequency you know:\n"
            "if it shows up too low, raise this; too high, lower it (same sign as SDR#, gqrx, rtl_sdr).\n"
            "Frequencies on screen stay the true ones. Saved; applies to every radio.")
        self.ppm_spin.setValue(self._setting_num("ppm", 0.0, float))
        SoapySource.ppm_default = self.ppm_spin.value()

        def ppm_changed(x):
            SoapySource.ppm_default = float(x)
            self.settings.setValue("ppm", float(x))
            self.engine.set_ppm(float(x))
        self.ppm_spin.valueChanged.connect(ppm_changed)
        f.addRow("Frequency correction", self.ppm_spin)
        row = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("▶ Start")
        self.start_btn.setCheckable(True)
        self.start_btn.toggled.connect(self.on_start_toggled)
        self.open_btn = QtWidgets.QPushButton("Open recording…")
        self.open_btn.clicked.connect(lambda: self.on_open_file())
        self.reset_btn = QtWidgets.QPushButton("⟲ Reset")
        self.reset_btn.setToolTip("Reset radio: closes and reopens the HackRF with the default gains\n"
                                  "(LNA 16, VGA 20, amp off) and picks up where it was\n"
                                  "(ADS-B, AIS, Remote ID, FPV video…). Use it if anything gets stuck.")
        self.reset_btn.clicked.connect(lambda: self.on_reset_radio())
        row.addWidget(self.start_btn)
        row.addWidget(self.reset_btn)
        row.addWidget(self.open_btn)
        f.addRow(row)
        v.addWidget(g)

        # ---- Tuning --------------------------------------------------------
        g = QtWidgets.QGroupBox("Tuning")
        f = QtWidgets.QFormLayout(g)
        self.freq_box = FrequencyBox()
        self.freq_box.valueChanged.connect(lambda mhz: self.tune(mhz * 1e6, recenter=True))
        f.addRow(self.freq_box)
        at = QtWidgets.QHBoxLayout()
        self.snap_btn = QtWidgets.QPushButton("◎ Snap to signal")
        self.snap_btn.setToolTip("Auto tune: move onto the exact centre of the signal nearest the\n"
                                 "tuned frequency (shortcut S). Handy after clicking near a signal.")
        self.snap_btn.setShortcut("S")
        self.strong_btn = QtWidgets.QPushButton("⚡ Jump to strongest")
        self.strong_btn.setToolTip("Auto tune: jump to the strongest signal on screen (shortcut J).\n"
                                   "Press again for the next strongest.")
        self.strong_btn.setShortcut("J")
        self.snap_btn.clicked.connect(self.on_snap)
        self.strong_btn.clicked.connect(self.on_strongest)
        at.addWidget(self.snap_btn)
        at.addWidget(self.strong_btn)
        f.addRow(at)
        self.mystery_btn = QtWidgets.QPushButton("❓ Mystery signal")
        self.mystery_btn.setToolTip("Go to the strongest signal on screen and say what it probably is (shortcut I).\n"
                                    "Press again for the next strongest.")
        self.mystery_btn.setShortcut("I")
        self.mystery_btn.clicked.connect(lambda: self.on_mystery())
        f.addRow(self.mystery_btn)
        # auto-tune lockouts: frequencies Snap / Jump skip (saved in lockouts.json, tagged)
        from . import lockout as _lockout
        from .lockout_view import lockout_file
        self._lockout_path = lockout_file()
        self.lockouts = _lockout.load(self._lockout_path)
        self._strong_seen: list[tuple[float, float]] = []
        self._strong_t = 0.0
        lo = QtWidgets.QHBoxLayout()
        self.lockout_btn = QtWidgets.QPushButton("🔒 Lock out")
        self.lockout_btn.setToolTip("Lock out the tuned frequency (shortcut L): Snap to signal and\n"
                                    "Jump to strongest will skip it. The width is the current bandwidth;\n"
                                    "the tag comes from the frequency list or the signal identifier.")
        self.lockout_btn.setShortcut("L")
        self.lockout_btn.clicked.connect(self.on_lockout)
        self.lockouts_btn = QtWidgets.QPushButton()
        self.lockouts_btn.setToolTip("See, tag, resize, switch off or remove lockouts.")
        self.lockouts_btn.clicked.connect(self.on_lockouts)
        lo.addWidget(self.lockout_btn)
        lo.addWidget(self.lockouts_btn)
        f.addRow(lo)
        self._lockouts_changed()
        self.step_combo = QtWidgets.QComboBox()
        for name, val in STEPS:
            self.step_combo.addItem(name, val)
        self.step_combo.currentIndexChanged.connect(
            lambda _: self.freq_box.setSingleStep(self.step_combo.currentData() / 1e6))
        f.addRow("Step (arrow keys / wheel)", self.step_combo)
        self.center_lbl = QtWidgets.QLabel("-")
        f.addRow("Hardware centre", self.center_lbl)
        v.addWidget(g)

        # ---- Gain ----------------------------------------------------------
        self.gain_group = g = QtWidgets.QGroupBox("RF gain (HackRF)")
        f = QtWidgets.QFormLayout(g)
        self.lna = self._slider(0, 40, 8, 16, lambda x: self.engine.set_gain("LNA", x), "dB")
        f.addRow("LNA (IF)", self.lna[0])
        self.vga = self._slider(0, 62, 2, 20, lambda x: self.engine.set_gain("VGA", x), "dB")
        f.addRow("VGA (baseband)", self.vga[0])
        self.amp = QtWidgets.QCheckBox("RF amp (+14 dB)")
        self.amp.setToolTip("Front-end amplifier. Leave off near strong transmitters:\n"
                            "too much signal can damage the HackRF input (max ~ -5 dBm).")
        self.amp.toggled.connect(lambda on: self.engine.set_gain("AMP", 14 if on else 0))
        f.addRow(self.amp)
        self.auto_gain = QtWidgets.QCheckBox("Lower the gain automatically on overload")
        self.auto_gain.setChecked(True)
        self.auto_gain.setToolTip("When the input is clipping (OVERLOAD), switch the RF amp off,\n"
                                  "then lower LNA, then VGA, one step at a time until it stops.\n"
                                  "It never raises the gain: do that yourself for weak signals.")
        f.addRow(self.auto_gain)
        self._user_gains = None        # the user's gains while a mode (ADS-B, AIS, Remote ID) uses its own
        self._ovl_since = None
        self._gain_hold_until = 0.0
        v.addWidget(g)

        # ---- Demodulator ---------------------------------------------------
        g = QtWidgets.QGroupBox("Listen")
        f = QtWidgets.QFormLayout(g)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(list(MODES))
        self.mode_combo.setItemData(0, "Wideband FM (broadcast radio)", QtCore.Qt.ToolTipRole)
        self.mode_combo.setItemData(1, "Narrowband FM (two-way radio, ham, weather)", QtCore.Qt.ToolTipRole)
        self.mode_combo.setItemData(2, "AM (airband, shortwave broadcast)", QtCore.Qt.ToolTipRole)
        self.mode_combo.currentTextChanged.connect(self.on_mode)
        f.addRow("Mode", self.mode_combo)
        self.bw_combo = QtWidgets.QComboBox()
        self.bw_combo.activated.connect(self.on_bw)
        f.addRow("Bandwidth", self.bw_combo)
        self.vol = self._slider(0, 100, 1, 50, self.on_volume, "%")
        f.addRow("Volume", self.vol[0])
        self.sq = self._slider(-120, 0, 1, -120, lambda x: self.engine.set_squelch(
            -200.0 if x <= -120 else float(x)), "dB")
        self.sq[1].setToolTip("Mutes audio when the channel power is below this level.\n"
                              "Far left = squelch off.")
        f.addRow("Squelch", self.sq[0])
        self.meter = QtWidgets.QProgressBar()
        self.meter.setRange(-120, 0)
        self.meter.setFormat("%v dB")
        self.meter.setTextVisible(True)
        f.addRow("Channel level", self.meter)
        self.mute = QtWidgets.QCheckBox("Mute")
        self.mute.toggled.connect(lambda m: setattr(self.audio, "muted", m))
        f.addRow(self.mute)
        v.addWidget(g)

        # ---- Recording -----------------------------------------------------
        g = QtWidgets.QGroupBox("Record")
        f = QtWidgets.QFormLayout(g)
        self.fmt_combo = QtWidgets.QComboBox()
        self.fmt_combo.addItem("8-bit IQ (ci8, smallest)", "ci8")
        self.fmt_combo.addItem("32-bit float IQ (cf32)", "cf32")
        f.addRow("IQ format", self.fmt_combo)
        dir_row = QtWidgets.QHBoxLayout()
        self.dir_edit = QtWidgets.QLineEdit()
        b = QtWidgets.QPushButton("…")
        b.setFixedWidth(28)
        b.clicked.connect(self.on_pick_dir)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(b)
        f.addRow("Folder", dir_row)
        row = QtWidgets.QHBoxLayout()
        self.rec_iq_btn = QtWidgets.QPushButton("● Record IQ")
        self.rec_iq_btn.setCheckable(True)
        self.rec_iq_btn.toggled.connect(self.on_rec_iq)
        self.rec_wav_btn = QtWidgets.QPushButton("● Record audio")
        self.rec_wav_btn.setCheckable(True)
        self.rec_wav_btn.toggled.connect(self.on_rec_wav)
        row.addWidget(self.rec_iq_btn)
        row.addWidget(self.rec_wav_btn)
        f.addRow(row)
        self.rec_lbl = QtWidgets.QLabel("")
        self.rec_lbl.setWordWrap(True)
        f.addRow(self.rec_lbl)
        v.addWidget(g)

        # ---- Playback ------------------------------------------------------
        self.play_group = g = QtWidgets.QGroupBox("Playback")
        f = QtWidgets.QFormLayout(g)
        self.file_lbl = QtWidgets.QLabel("")
        self.file_lbl.setWordWrap(True)
        f.addRow(self.file_lbl)
        self.pos_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.pos_slider.setRange(0, 1000)
        self.pos_slider.sliderReleased.connect(
            lambda: self._file_src() and self._file_src().seek_fraction(self.pos_slider.value() / 1000))
        f.addRow("Position", self.pos_slider)
        row = QtWidgets.QHBoxLayout()
        self.pause_btn = QtWidgets.QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self.on_pause)
        self.loop_chk = QtWidgets.QCheckBox("Loop")
        self.loop_chk.setChecked(True)
        self.loop_chk.toggled.connect(lambda on: self._file_src() and setattr(self._file_src(), "loop", on))
        self.speed_combo = QtWidgets.QComboBox()
        for s in (0.25, 0.5, 1.0, 2.0):
            self.speed_combo.addItem(f"{s:g}×", s)
        self.speed_combo.setCurrentIndex(2)
        self.speed_combo.currentIndexChanged.connect(self.on_speed)
        self.speed_combo.setToolTip("Waterfall speed. Audio is only correct at 1×.")
        row.addWidget(self.pause_btn)
        row.addWidget(self.loop_chk)
        row.addWidget(self.speed_combo)
        f.addRow(row)
        close_btn = QtWidgets.QPushButton("Close recording")
        close_btn.clicked.connect(self.on_close_file)
        f.addRow(close_btn)
        g.setVisible(False)
        v.addWidget(g)

        # ---- Display -------------------------------------------------------
        g = QtWidgets.QGroupBox("Display")
        f = QtWidgets.QFormLayout(g)
        self.fft_combo = QtWidgets.QComboBox()          # filled by DisplayControls (bigger sizes: GPU edition)
        f.addRow("FFT size", self.fft_combo)
        self.avg_slider = self._slider(1, 100, 1, 40, lambda x: setattr(self.view, "avg_alpha", x / 100), "%")
        self.avg_slider[1].setToolTip("Lower = smoother spectrum line")
        f.addRow("Response", self.avg_slider[0])
        self.lo_slider = self._slider(-140, 0, 1, -100, lambda _: self.on_levels(), "dB")
        self.hi_slider = self._slider(-140, 0, 1, -40, lambda _: self.on_levels(), "dB")
        f.addRow("Floor", self.lo_slider[0])
        f.addRow("Ceiling", self.hi_slider[0])
        from .display_panel import DisplayControls       # contrast, colours, speed, holds, scopes, More…
        self.display = DisplayControls(self, f)
        v.addWidget(g)
        v.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        for cb in panel.findChildren(QtWidgets.QComboBox):   # long entries mustn't widen the panel
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(10)
        from .explain import add_marks                   # ⓘ notes: what each control is for
        add_marks(self, panel)
        panel.adjustSize()
        scroll.setMinimumWidth(max(340, panel.minimumSizeHint().width()
                                   + scroll.verticalScrollBar().sizeHint().width() + 4))
        from .fold import make_foldable
        make_foldable(panel, self.settings)
        dock = QtWidgets.QDockWidget("Controls")
        dock.setObjectName("controls")
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        dock.setWidget(scroll)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

        self.presets = PresetsView()
        self.presets.presetActivated.connect(self.on_preset)
        self.presets.addRequested.connect(self.on_add_preset)
        self.presets.scanGroupRequested.connect(self.on_scan_group)
        self.presets.scanPresetRequested.connect(self.on_scan_preset)
        self.presets.recordRequested.connect(self.on_record_preset)
        self.presets.surveyRequested.connect(self.on_survey_range)
        pdock = QtWidgets.QDockWidget("Frequencies")
        pdock.setObjectName("presets")
        pdock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable
                          | QtWidgets.QDockWidget.DockWidgetClosable)
        pdock.setWidget(self.presets)
        pdock.setMinimumWidth(300)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, pdock)
        self.presets_dock = pdock

        # keyboard shortcuts
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.start_btn.toggle)
        QtGui.QShortcut(QtGui.QKeySequence("M"), self, activated=self.mute.toggle)

    def _slider(self, lo, hi, step, val, cb, unit):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        s.setRange(lo // step, hi // step)
        lbl = QtWidgets.QLabel()
        lbl.setMinimumWidth(52)

        def changed(i):
            x = i * step
            lbl.setText(f"{x} {unit}")
            cb(x)
        s.valueChanged.connect(changed)
        s.setValue(val // step)
        lbl.setText(f"{val} {unit}")
        h.addWidget(s)
        h.addWidget(lbl)
        return w, s, step

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction("Open recording…", lambda: self.on_open_file(), QtGui.QKeySequence("Ctrl+O"))
        m.addAction("Open recordings folder", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(self.dir_edit.text())))
        m.addSeparator()
        m.addAction("Quit", self.close, QtGui.QKeySequence("Ctrl+Q"))
        t = mb.addMenu("&Tools")
        t.addAction("⟲ Reset radio", lambda: self.on_reset_radio(), QtGui.QKeySequence("Ctrl+R"))
        t.addSeparator()
        t.addAction("Import frequencies from Excel or CSV…", self.presets.import_dialog)
        t.addAction("Export My frequencies to Excel or CSV…", self.presets.export_dialog)
        t.addAction("Open the frequency database in Excel", self.open_database)
        t.addSeparator()
        t.addAction("Reset layout", self.on_reset_layout)
        t.addSeparator()
        t.addAction("Decode a recording…", lambda: self.open_replay())
        t.addAction("Identify the signal I'm tuned to", self.identify_here)
        t.addAction("Universal Radio Hacker (take apart a signal)", lambda: self.open_radio_hacker())
        t.addAction("Antenna length calculator…", self.on_antenna_calculator)
        t.addSeparator()
        self.macro_menu = t.addMenu("Macros")
        self.night_action = t.addAction("Overnight log…", self.on_night)
        t.addAction("Plugins…", self.on_plugins)
        t.addSeparator()
        t.addAction("Restore default settings…", self.on_restore_defaults)
        t.addSeparator()
        t.addAction("GPU acceleration…", self.on_gpu_dialog)
        t.addAction("Create desktop icon", self.on_create_desktop_icon)
        self._build_look_menus(mb)
        self.grc_menu = mb.addMenu("&GNU Radio")
        self.grc_menu.aboutToShow.connect(self._fill_grc_menu)
        self._fill_grc_menu()
        h = mb.addMenu("&Help")
        h.addAction("Ask the assistant (F1)", lambda: self.open_assistant())
        h.addSeparator()
        h.addAction("Check for updates…", lambda: self.check_updates(quiet=False))
        h.addAction("Release notes on GitHub", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl(updater.RELEASES_PAGE)))
        h.addSeparator()
        h.addAction(f"About {edition.APP_NAME}", self.on_about)

    # ---- GPU acceleration ------------------------------------------------------
    _gpuChanged = QtCore.Signal()

    _shortcutsFound = QtCore.Signal(object)

    _shortcutsDone = QtCore.Signal(str)

    # ---- updates -------------------------------------------------------------
    _updateFound = QtCore.Signal(object, bool)
    _updateFailed = QtCore.Signal(str, bool)
    _downloadProgress = QtCore.Signal(int, int)
    _downloadDone = QtCore.Signal(str, str)

    def _build_status(self):
        sb = self.statusBar()
        self.drop_lbl = QtWidgets.QLabel("")
        self.drop_lbl.setStyleSheet("color: #ffb74d; font-weight: bold")
        self.drop_lbl.setToolTip("The PC isn't reading the HackRF fast enough, so some samples are lost.\n"
                                 "Lower the sample rate, close other programs, or plug the HackRF\n"
                                 "straight into a USB port on the PC instead of a hub.")
        sb.addPermanentWidget(self.drop_lbl)
        self._drops = (None, 0, 0.0)       # (source, overflow count, time) of the last check
        self._drop_hint_at = 0.0
        self.ovl_lbl = QtWidgets.QLabel("")
        self.ovl_lbl.setStyleSheet("color: #ff5252; font-weight: bold")
        sb.addPermanentWidget(self.ovl_lbl)
        self.gpu_lbl = QtWidgets.QLabel("")
        self.gpu_lbl.setStyleSheet("color: #81c784")
        self.gpu_lbl.mouseReleaseEvent = lambda _e: self.on_gpu_dialog()
        sb.addPermanentWidget(self.gpu_lbl)
        self._start_monitors(sb)

    def status(self, msg: str, ms: int = 6000):
        self.statusBar().showMessage(msg, ms)

    # ================================================================ settings
    def _setting_num(self, key: str, default, kind=int):
        """A number from the settings; the default if it's missing or unreadable (the Windows
        registry hands values back as text, and an old or hand-edited one may not parse)."""
        try:
            return kind(float(self.settings.value(key, default)))
        except (TypeError, ValueError):
            return default

    def _load_settings(self):
        s = self.settings
        if s.value("geometry"):
            self.restoreGeometry(s.value("geometry"))
        if s.value("window_state"):
            self.restoreState(s.value("window_state"))
        self.dir_edit.setText(str(s.value("rec_dir", "") or "")
                              or os.path.join(os.path.expanduser("~"), "HackRF Recordings"))
        radio = s.value("radio", "hackrf")
        if radio not in ("hackrf", "sim"):
            i = self.src_combo.findData(radio)
            if i >= 0:
                self.src_combo.setCurrentIndex(i)
                self.on_radio_changed()
        last = self.rate_combo.count() - 1
        self.rate_combo.blockSignals(True)
        self.rate_combo.setCurrentIndex(max(0, min(last, self._setting_num("rate_idx", 3))))
        self.rate_combo.blockSignals(False)
        last = self.step_combo.count() - 1
        self.step_combo.setCurrentIndex(max(0, min(last, self._setting_num("step_idx", 7))))
        self.freq_box.setSingleStep(self.step_combo.currentData() / 1e6)
        self.mode_combo.setCurrentText(str(s.value("mode", "WFM")))
        self.on_mode(self.mode_combo.currentText())
        self.lna[1].setValue(self._setting_num("lna", 16) // 8)
        self.vga[1].setValue(self._setting_num("vga", 20) // 2)
        if s.value("auto_gain_v2") is None:      # on for everyone once, then theirs
            self.auto_gain.setChecked(True)
            s.setValue("auto_gain_v2", True)
        else:
            self.auto_gain.setChecked(str(s.value("auto_gain", "true")).lower() == "true")
        self.vol[1].setValue(self._setting_num("vol", 50))
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(self._setting_num("freq", 100.1e6, float) / 1e6)
        self.freq_box.blockSignals(False)
        self.engine.listen_freq = self.freq_box.value() * 1e6
        self._sync_view()

    def _save_settings(self):
        if getattr(self, "_restoring_defaults", False):
            return
        s = self.settings
        s.setValue("geometry", self.saveGeometry())
        s.setValue("window_state", self.saveState())
        s.setValue("rec_dir", self.dir_edit.text())
        s.setValue("rate_idx", self.rate_combo.currentIndex())
        s.setValue("radio", self.src_combo.currentData())
        s.setValue("step_idx", self.step_combo.currentIndex())
        s.setValue("mode", self.mode_combo.currentText())
        lna, vga, _amp = self._user_gains or self._gains()
        s.setValue("lna", lna)
        s.setValue("vga", vga)
        s.setValue("auto_gain", self.auto_gain.isChecked())
        self.display.save()
        s.setValue("vol", self.vol[1].value())
        s.setValue("freq", self.engine.listen_freq)

    # ================================================================ actions
    def _file_src(self) -> FileSource | None:
        s = self.engine.source
        return s if isinstance(s, FileSource) else None

    def on_start_toggled(self, on: bool):
        if not on:
            self._stop_recordings()
            if self.engine.adsb is not None:
                self.stop_adsb()
            if self.engine.ais is not None:
                self.stop_ais()
            if self.engine.scanner is not None:
                self.stop_scan()
            self._stop_drone_modes(leave=False)
            self.engine.stop()
            self.engine.listening = self.speed_combo.currentData() == 1.0
            self.start_btn.setText("▶ Start")
            self.status("Stopped")
            return
        self._stop_sweeps()
        rate = self.rate_combo.currentData()
        listen = self.engine.listen_freq
        center = listen - self._tune_offset()
        try:
            if self.file_info is not None:
                src = FileSource(self.file_info, loop=self.loop_chk.isChecked())
            elif self.src_combo.currentIndex() == 0:
                src = HackRFSource(rate, center)
                src.set_gain("LNA", self.lna[1].value() * 8)
                src.set_gain("VGA", self.vga[1].value() * 2)
                src.set_gain("AMP", 14 if self.amp.isChecked() else 0)
            elif self._radio_profile() is not None:
                prof = self._radio_profile()
                rate = self._fit_rate(rate)
                src = SoapySource(rate, center, driver=prof.driver)
                src.set_gain("LNA", self.lna[1].value() * 8)
                src.set_gain("VGA", self.vga[1].value() * 2)
                src.set_gain("AMP", 14 if self.amp.isChecked() else 0)
            else:
                src = SimulatedSource(min(rate, self._sim_cap), center)
                if self.tracker.home:
                    src.adsb_home = self.tracker.home
        except SourceError as e:
            self._tell("Can't start", str(e), warn=True)
            self.start_btn.blockSignals(True)
            self.start_btn.setChecked(False)
            self.start_btn.blockSignals(False)
            return
        except Exception as e:
            self._tell("Can't start", f"{type(e).__name__}: {e}", warn=True)
            self.start_btn.blockSignals(True)
            self.start_btn.setChecked(False)
            self.start_btn.blockSignals(False)
            return
        if isinstance(src, FileSource) and abs(listen - src.center_freq) >= src.sample_rate / 2:
            self.engine.listen_freq = src.center_freq + self._tune_offset()
        self.engine.start(src)
        self.start_btn.setText("■ Stop")
        self.status(f"Receiving from {src.name}")
        self._sync_view()

    def _tune_offset(self) -> float:
        # Keep the HackRF's centre (DC) spike just outside the channel we listen to.
        return self._bandwidth() / 2 + 100e3

    def _bandwidth(self) -> float:
        bw = self.bw_combo.currentData()
        return float(bw) if bw else float(MODES[self.mode_combo.currentText()][1])

    def tune(self, hz: float, recenter: bool):
        """Listen at `hz`. Retunes the hardware when needed (live source only)."""
        if self.engine.adsb is not None and abs(hz - ADSB_FREQ) > 1:
            self.stop_adsb()
        if self.engine.ais is not None:
            self.stop_ais()
        if self.engine.scanner is not None:
            self.stop_scan()
        self._stop_drone_modes()
        src = self.engine.source
        self.engine.set_listen_freq(hz)
        if src is not None and src.can_tune:
            half = src.sample_rate / 2
            off = hz - src.center_freq
            if recenter or abs(off) > 0.9 * half or abs(off) < self._bandwidth() / 2:
                new_center = hz - self._tune_offset()
                self.engine.set_center_freq(new_center)
                src.center_freq = new_center  # for immediate display; radio thread applies it
        self.engine.listen_freq = hz
        self._sync_view()

    def on_click_tune(self, hz: float):
        step = self.step_combo.currentData()
        hz = round(hz / step) * step
        src = self.engine.source
        if src is not None and abs(hz - src.center_freq) >= src.sample_rate / 2:
            return
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(hz / 1e6)
        self.freq_box.blockSignals(False)
        self.tune(hz, recenter=False)

    def on_preset(self, p: Preset):
        self._fpv_auto_stop()
        self._stop_extra()
        if p.mode == "ADSB":
            self.aircraft.set_running(True)
            self.start_adsb()
            return
        if p.mode == "AIS":
            self.start_ais()
            return
        if p.mode == "FPV":
            self.tabs.setCurrentWidget(self.fpv_view)
            self.start_video(p.freq)
            return
        if p.mode == "RID":
            plan = AUTO if "auto" in p.name.lower() else plan_for_freq(p.freq)
            self.drones_view.select_plan(plan)
            self.tabs.setCurrentWidget(self.drones_view)
            self.drones_view.tabs.setCurrentIndex(0)
            self.start_drones(plan)
            return
        if p.mode in TAB_MODES:
            self.open_receiver_for(p)
            return
        self._stop_drone_modes()
        if self.engine.adsb is not None:
            self.stop_adsb()
        if self.engine.ais is not None:
            self.stop_ais()
        if self.engine.scanner is not None:
            self.stop_scan()
        src = self.engine.source
        if isinstance(src, FileSource):
            if abs(p.freq - src.center_freq) >= src.sample_rate / 2:
                self.status("That frequency isn't in this recording. Close the recording to tune the HackRF.")
                return
        if p.rate and (src is None or src.can_set_rate):
            i = min(range(self.rate_combo.count()), key=lambda k: abs(self.rate_combo.itemData(k) - p.rate))
            self.rate_combo.setCurrentIndex(i)
        if p.mode in MODES:
            if self.mode_combo.currentText() != p.mode:
                self.mode_combo.setCurrentText(p.mode)
            if p.bw:
                i = self.bw_combo.findData(p.bw)
                if i < 0:
                    self.bw_combo.addItem(fmt_bw(p.bw), p.bw)
                    i = self.bw_combo.count() - 1
                self.bw_combo.setCurrentIndex(i)
                self.on_bw(i)
            self.decoders.set_mode(p.mode)
            self.decoders.set_selection(auto_decoders(p.mode, p.dec))
        if self.tabs.currentWidget() not in (self.view, self.decoders):
            self.tabs.setCurrentWidget(self.view)
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(p.freq / 1e6)
        self.freq_box.blockSignals(False)
        self.tune(p.freq, recenter=True)
        msg = f"{p.name}: {fmt_hz(p.freq)}"
        if p.mode == "VIEW":
            msg += " (spectrum view)"
        if src is None:
            msg += ". Press Start to receive."
        self.status(msg)

    def on_add_preset(self):
        f = self.engine.listen_freq
        mode = self.mode_combo.currentText()
        name, ok = QtWidgets.QInputDialog.getText(self, "Save frequency", f"Name for {fmt_hz(f)} ({mode}):",
                                                  text=f"{f / 1e6:.4f} MHz {mode}")
        if ok and name.strip():
            self.presets.add_user(Preset(f, mode, name.strip(), bw=self._bandwidth()))

    # ---- scanner ---------------------------------------------------------------
    def _scan_blocker(self) -> str:
        """Why a scheduled scan mustn't start the radio now ("" = it may)."""
        if getattr(self, "_updating", False):
            return "the app is updating, or the radio's firmware is being read or written"
        if getattr(self, "night", None) is not None:
            return "the overnight log is taking turns with the radio"
        return ""

    def start_scan(self, sc: Scanner):
        if getattr(self, "_updating", False):      # never start the radio while an update downloads
            self.status(self.start_btn.toolTip() or "The radio stays off during the update.", 8000)
            self.scanner_view.set_running(None)
            return
        self._stop_extra()
        src = self.engine.source
        if isinstance(src, FileSource):
            self._tell("Scanner", "Close the recording to scan with the HackRF.")
            self.scanner_view.set_running(None)
            return
        if self.engine.adsb is not None:
            self.stop_adsb()
        if self.engine.ais is not None:
            self.stop_ais()
        self._stop_drone_modes()
        if src is None:
            self.start_btn.setChecked(True)
            if self.engine.source is None:
                self.scanner_view.set_running(None)
                return
        self.engine.listening = True
        self._scan_current = None
        self.engine.scanner = sc
        self.scanner_view.set_running(sc)
        self.status(f"Scanning {sc.label}")

    def stop_scan(self):
        self.engine.scanner = None
        self._scan_current = None
        self.scanner_view.set_running(None)

    def on_scan_group(self, group: str):
        self.scanner_view.select(group)
        self.tabs.setCurrentWidget(self.scanner_view)
        self.scanner_view.run_btn.setChecked(True)

    def on_scan_preset(self, p: Preset):
        self.scanner_view.select(None, p.freq, p.to, p.step, p.mode)
        self.tabs.setCurrentWidget(self.scanner_view)
        self.scanner_view.run_btn.setChecked(True)

    def on_scan_hit_tune(self, c: Channel):
        self.stop_scan()
        self.on_preset(Preset(c.freq, c.mode, c.name))

    def _follow_scanner(self):
        """Show the channel the scanner stopped on in the controls."""
        sc = self.engine.scanner
        cur = sc.current if sc else None
        if cur is self._scan_current:
            return
        self._scan_current = cur
        if cur is None:
            return
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(cur.freq / 1e6)
        self.freq_box.blockSignals(False)
        if self.mode_combo.currentText() != cur.mode:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentText(cur.mode)
            self.mode_combo.blockSignals(False)
            self.bw_combo.clear()
            _, _default, options = MODES[cur.mode]
            for bw in options:
                self.bw_combo.addItem(fmt_bw(bw), bw)
            i = self.bw_combo.findData(cur.bw)
            if i < 0:
                self.bw_combo.addItem(fmt_bw(cur.bw), cur.bw)
                i = self.bw_combo.count() - 1
            self.bw_combo.setCurrentIndex(i)
            self.decoders.set_mode(cur.mode)
            self.decoders.set_selection(auto_decoders(cur.mode))
        self._sync_view()

    # ---- recording from the frequency list ------------------------------------------
    def on_record_preset(self, p: Preset, kind: str):
        self.on_preset(p)
        if self.engine.source is None:
            self.start_btn.setChecked(True)
        if self.engine.source is None:
            return
        btn = self.rec_wav_btn if kind == "audio" else self.rec_iq_btn
        if not btn.isChecked():
            btn.setChecked(True)

    def on_tick(self):
        e = self.engine
        if e.error:
            msg, e.error = e.error, None
            if self._auto_recover(msg):
                return
            self._stop_recordings()
            self.start_btn.setChecked(False)
            if "stopped sending samples" in msg:
                msg += ("\n\nThe HackRF stalled several times in a row. Try: plug it straight into a USB port "
                        "on the computer (not a hub or front-panel port), use a shorter cable, close any other "
                        "program using it (GNU Radio, SDR#, the Digital TV tab), then press Start.")
            self._tell("Radio stopped", msg, warn=True)
            return
        self._ticks += 1
        self._tick_drone_modes()
        if self._extra_kind is not None and self._ticks % 10 == 0:
            if self._extra_kind == "weather":
                self._tick_weather()
            elif self._extra_kind == "lora":
                self._tick_lora()
            else:
                self._tick_v06()
        if self.remote is not None:
            self._tick_remote()
        if self.night is not None and self._ticks % 30 == 0:
            self._tick_night()
        if self._ticks % 30 == 0:
            self._tick_alerts()
        if self._ticks % 15 == 0 and (e.adsb is not None or e.ais is not None or e.drones is not None
                                      or self._extra_kind == "lora" or self.tabs.currentWidget() is self.aircraft):
            stats = ""
            if e.adsb is not None and e.adsb.demod is not None:
                d = e.adsb.demod
                stats = f"| {d.messages} ADS-B msgs"
                if not e.adsb.rate_ok:
                    stats = "| not tuned to 1090 MHz"
            if e.ais is not None:
                stats += f" | {e.decoders.ais.total_msgs} AIS msgs"
            if e.drones is not None:
                stats += f" | {self.drone_tracker.total_msgs} Remote ID msgs"
            if self._extra_kind == "lora":
                stats += f" | {len(self.mesh_tracker.nodes)} Meshtastic nodes"
            self.aircraft.refresh(stats)
        events = e.decoders.take_events()
        if events:
            for t, kind, _text, kw in events:
                if kw.get("picture") is not None and kw["done"]:
                    self._save_radio_picture(t, kind, kw)
            self._note_events(events)
            if self.decoders.add_events(events):
                self.status("Weather alert received: see the Decoders tab", 15000)
                i = self.tabs.indexOf(self.decoders)
                self.tabs.tabBar().setTabTextColor(i, QtGui.QColor("#ff8a80"))
        if self._ticks % 10 == 0:
            self.decoders.show_state(dict(e.decoders.state))
        if self.tabs.currentWidget() is self.decoders:
            self.tabs.tabBar().setTabTextColor(self.tabs.indexOf(self.decoders), QtGui.QColor())
        if e.scanner is not None:
            self._follow_scanner()
            if self._ticks % 5 == 0:
                self.scanner_view.refresh()
        if e.source is None:
            return
        spectra = e.take_spectra()
        if spectra:
            if (self.view.center, self.view.rate) != (e.source.center_freq, e.source.sample_rate):
                self._sync_view()
            self.view.push(spectra)
            last4 = [p for p in spectra[-4:] if p.size == spectra[-1].size]   # an FFT size change mid-tick
            self._last_spec = (np.mean(np.asarray(last4), axis=0), e.source.center_freq, e.source.sample_rate)
            try:
                self.scrub.push(np.array(spectra), e.source.center_freq, e.source.sample_rate)
            except Exception:  # noqa: BLE001 - rows of different FFT sizes in one tick
                pass
            if self.remote is not None:
                self.remote.push_spectrum(spectra[-1], e.source.center_freq, e.source.sample_rate)
            if self.aircraft.heat_on and self._ticks % 15 == 0:
                self.aircraft.heat_feed(spectra[-1], e.source.center_freq, e.source.sample_rate)
        self.meter.setValue(int(max(-120, min(0, e.signal_level_db))))
        fp = getattr(self, "front_panel", None)
        if fp is not None and self.front_dock.isVisible():
            fp.show_signal(e.signal_level_db)
            fp.show_audio(self.audio.last_rms if not self.mute.isChecked() else 0.0)
            if e.source is not None:
                fp.dial.set_freq(self.freq_box.value() * 1e6, e.source.sample_rate)
            if self._ticks % 10 == 0:
                self._sync_front_keys()
        self._auto_gain()
        self._check_drops()
        if e.overload:
            if self._auto_gain_active():
                self.ovl_lbl.setText("OVERLOAD: lowering gain…")
            elif e.adsb is not None or e.ais is not None or e.drones is not None:
                self.ovl_lbl.setText("Strong bursts clip (fine for decoding)")
            else:
                self.ovl_lbl.setText("OVERLOAD: lower gain")
        else:
            self.ovl_lbl.setText("")
        parts = []
        if e.iq_rec is not None:
            r = e.iq_rec
            mb = r.samples * (2 if r.fmt == "ci8" else 8) / 1e6
            parts.append(f"IQ: {r.seconds:.1f} s, {mb:,.0f} MB" + (f", {r.dropped} blocks dropped" if r.dropped else ""))
        if e.wav_rec is not None:
            parts.append(f"Audio: {e.wav_rec.seconds:.1f} s")
        self.rec_lbl.setText(" | ".join(parts))
        fs = self._file_src()
        if fs is not None:
            if not self.pos_slider.isSliderDown():
                self.pos_slider.setValue(int(fs.position_fraction * 1000))
            if fs.finished and not self.pause_btn.isChecked():
                self.pause_btn.setChecked(True)

    def closeEvent(self, ev):
        fwv = getattr(self, "firmware", None)
        if fwv is not None and not fwv.shutdown():
            QtWidgets.QMessageBox.warning(self, "Firmware update running",
                                          "A firmware update is being written. Wait until it says it's done, "
                                          "then close the app.")
            ev.ignore()
            return
        self._stop_transmit()
        self.assistant.shutdown()
        self.stop_night(show=False)
        self.stop_flowgraph()
        if getattr(self, "tv", None) is not None:
            self.tv.stop()
        self._stop_extra()
        self.stop_remote()
        self.aircraft.gps.stop()
        self.aircraft.phones.stop()
        if self.tray is not None:
            self.tray.hide()
        self._stop_sweeps()
        self.fpv_view.close_recording()
        if self.engine.video is not None:
            try:
                self.engine.video.close()
            except Exception:
                pass
        self._save_settings()
        self._stop_recordings()
        self.engine.shutdown()
        self.audio.close()
        super().closeEvent(ev)


def main():
    if sys.platform == "win32" and not getattr(sys, "frozen", False):
        try:                       # run from source: our own taskbar icon and grouping, not Python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"HackRFStudio.{edition.SETTINGS_APP}")
        except Exception:  # noqa: BLE001
            pass
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(edition.APP_NAME)
    if os.path.isfile(ICON):
        app.setWindowIcon(QtGui.QIcon(ICON))
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    dark, base, text = QtGui.QColor(37, 37, 38), QtGui.QColor(25, 25, 26), QtGui.QColor(220, 220, 220)
    for role, col in [(QtGui.QPalette.Window, dark), (QtGui.QPalette.Base, base),
                      (QtGui.QPalette.AlternateBase, dark), (QtGui.QPalette.Button, dark),
                      (QtGui.QPalette.WindowText, text), (QtGui.QPalette.Text, text),
                      (QtGui.QPalette.ButtonText, text), (QtGui.QPalette.ToolTipBase, base),
                      (QtGui.QPalette.ToolTipText, text),
                      (QtGui.QPalette.Highlight, QtGui.QColor(42, 130, 218)),
                      (QtGui.QPalette.HighlightedText, QtGui.QColor(0, 0, 0))]:
        pal.setColor(role, col)
    app.setPalette(pal)
    w = MainWindow()
    w.show()
    ready = os.environ.pop("HACKRF_STUDIO_READY", "")
    if ready:                       # a desktop icon shows "Starting" until this file appears (launch.py)
        QtCore.QTimer.singleShot(0, lambda: open(ready, "w").close())
    if "--sim" in sys.argv:
        w.src_combo.setCurrentIndex(1)
        w.start_btn.setChecked(True)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
