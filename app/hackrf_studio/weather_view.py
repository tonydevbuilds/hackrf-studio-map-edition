"""Weather satellites tab: pictures from Meteor-M weather satellites (LRPT on 137 MHz).

Predicts the passes over the user's location, receives a pass on demand or every pass
automatically, and shows the picture as it comes in. Receive only.
"""
from __future__ import annotations

import datetime as _dt
import html
import os
import re
import threading
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import satpass
from .satpass import UTC

LIST_MIN_ELEV = 10.0           # passes lower than this aren't listed at all
PASS_HOURS = 36.0
RECOMPUTE_S = 20 * 60          # pass predictions are redone this often
TLE_CHECK_S = 3600             # how often to see whether the orbit data needs downloading
IMAGE_EVERY_S = 1.0            # the picture is redrawn at most this often while lines arrive
IMAGE_EVERY_MAX_S = 4.0        # ...and less often as it grows (each redraw costs more)
LATE_START_S = 60              # automatic reception doesn't start a pass in its last minute

APID_NAMES = {64: "visible 0.5-0.7 µm", 65: "near infrared 0.7-1.1 µm", 66: "infrared 1.6-1.8 µm",
              67: "infrared 3.5-4.1 µm", 68: "thermal infrared 10.5-11.5 µm",
              69: "thermal infrared 11.5-12.5 µm"}

HELP = ("<b>Antenna</b>: a 137 MHz V-dipole (two 53 cm rods at 120° to each other, lying flat, "
        "the open side of the V towards north or south) or a QFH. Put it outdoors with a clear view "
        "of the sky; indoors rarely works.<br>"
        "<b>Gain</b> (Controls panel): start with LNA 32-40 dB and VGA 20-30 dB. The amp helps with a "
        "plain dipole, but leave it off if strong FM stations (88-108 MHz) overload the radio.<br>"
        "<b>When</b>: passes happen a few times a day, about 10-15 min each; pictures need the "
        "satellite above ~20°. Daytime passes give a colour picture, night passes infrared only.")


def to_qimage(a: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray(a)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    h, w = a.shape[:2]
    if a.ndim == 3 and a.shape[2] >= 3:
        a = np.ascontiguousarray(a[:, :, :3])
        img = QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    else:
        img = QtGui.QImage(a.data, w, h, w, QtGui.QImage.Format_Grayscale8)
    return img.copy()     # own the pixels


def fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s} s"
    m = (s + 30) // 60 if s < 3600 else s // 60
    if m < 60:
        return f"{m} min"
    return f"{m // 60} h {m % 60} min"


def local(t: _dt.datetime) -> _dt.datetime:
    return t.astimezone()


def day_label(t: _dt.datetime, now: _dt.datetime) -> str:
    d, today = local(t).date(), local(now).date()
    if d == today:
        return "Today"
    if d == today + _dt.timedelta(days=1):
        return "Tomorrow"
    return local(t).strftime("%a %d %b")


def when_label(t: _dt.datetime, now: _dt.datetime) -> str:
    """'today', 'tomorrow' or 'Wed 23 Dec', to go inside a sentence."""
    d = day_label(t, now)
    return d.lower() if d in ("Today", "Tomorrow") else d


def _setting_int(settings, key, default: int) -> int:
    try:
        return int(float(settings.value(key, default)))
    except (TypeError, ValueError):
        return default


def onboard_text(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        s = int(v) % 86400
        return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"
    if isinstance(v, (_dt.datetime, _dt.time)):
        return v.strftime("%H:%M:%S")
    return str(v)


class PictureWidget(QtWidgets.QWidget):
    """Paints the picture: scaled to fit (whole picture) or to the width (in a scroll area)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img: QtGui.QImage | None = None
        self.message = ""
        self.fill_width = False
        self._scaled: QtGui.QImage | None = None
        self._scaled_key = None
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)

    def set_image(self, img: QtGui.QImage | None):
        self.img = img
        self._scaled = None
        self.update()

    def set_message(self, msg: str):
        if msg != self.message:
            self.message = msg
            self.update()

    def target(self) -> QtCore.QRect:
        w, h = self.width(), self.height()
        if self.img is None or self.img.width() == 0 or self.img.height() == 0:
            return QtCore.QRect(0, 0, w, h)
        iw, ih = self.img.width(), self.img.height()
        if self.fill_width:
            th = max(1, round(w * ih / iw))
            return QtCore.QRect(0, 0, w, th)
        if w * ih <= h * iw:
            tw, th = w, max(1, round(w * ih / iw))
        else:
            tw, th = max(1, round(h * iw / ih)), h
        return QtCore.QRect((w - tw) // 2, (h - th) // 2, tw, th)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(ev.rect(), QtGui.QColor(0, 0, 0))
        if self.img is not None and not self.img.isNull():
            t = self.target()
            key = (self.img.cacheKey(), t.width(), t.height())
            if self._scaled is None or self._scaled_key != key:
                self._scaled = self.img.scaled(t.width(), t.height(), QtCore.Qt.IgnoreAspectRatio,
                                               QtCore.Qt.SmoothTransformation)
                self._scaled_key = key
            r = ev.rect().intersected(t)
            if not r.isEmpty():
                p.drawImage(r.topLeft(), self._scaled, r.translated(-t.topLeft()))
        elif self.message:
            f = p.font()
            f.setPointSize(13)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QtGui.QColor(200, 200, 200))
            p.drawText(self.rect().adjusted(20, 20, -20, -20), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap,
                       self.message)
        p.end()


class PictureArea(QtWidgets.QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pic = PictureWidget()
        self.setWidget(self.pic)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.viewport().setStyleSheet("background: black")

    def set_fill_width(self, on: bool):
        self.pic.fill_width = on
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOn if on else QtCore.Qt.ScrollBarAlwaysOff)
        self._layout()
        self.pic.update()

    def set_image(self, img: QtGui.QImage | None):
        bar = self.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 8      # keep showing the newest lines
        self.pic.set_image(img)
        self._layout()
        if self.pic.fill_width and follow:
            bar.setValue(bar.maximum())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._layout()

    def _layout(self):
        vp = self.viewport().size()
        w, h = vp.width(), vp.height()
        img = self.pic.img
        if self.pic.fill_width and img is not None and img.width() > 0:
            h = max(h, round(w * img.height() / img.width()))
        if self.pic.size() != QtCore.QSize(w, h):
            self.pic.resize(w, h)


class WeatherView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(object)     # the satellite dict (satpass.SATELLITES entry + extras)
    stopRequested = QtCore.Signal()
    homeChanged = QtCore.Signal(object)        # (lat, lon) typed into this tab (also saved in settings)
    _tleReady = QtCore.Signal(object)          # internal: {norad: Tle} from the download thread

    def __init__(self, settings: QtCore.QSettings, home_getter, folder_getter, cache_dir, parent=None,
                 clock=None, network: bool = True):
        super().__init__(parent)
        self.settings = settings
        self.home_getter = home_getter
        self.folder_getter = folder_getter
        self.cache_dir = cache_dir
        self.clock = clock or (lambda: _dt.datetime.now(UTC))
        self.network = network
        self.tles: dict[int, satpass.Tle] = {}
        self.pass_list: list[satpass.Pass] = []
        self.running_sat: dict | None = None
        self.last_paths: list[str] = []
        self._computed_at = 0.0
        self._computed_for = None
        self._tle_checked = 0.0
        self._age_shown = 0.0
        self._fetching = False
        self._shown_once = False
        self._table_sig = None
        self._auto_pass: satpass.Pass | None = None
        self._auto_t = 0.0                       # when startRequested went out for _auto_pass
        self._handled: list = []                 # (norad, AOS) auto-started or skipped: never started twice
        self._rx = None
        self._started_at: _dt.datetime | None = None
        self._lines = 0
        self._shown_lines = 0
        self._img_t = 0.0
        self._saved_lines = 0
        self._apids: tuple = ()
        self._stats: dict = {}
        self._pass_error = ""
        self._tleReady.connect(self._tles_loaded)

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left: satellite, location, passes, receive -------------------------------
        left = QtWidgets.QWidget()
        left.setMaximumWidth(400)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QtWidgets.QLabel("Satellite"))
        self.sat_combo = QtWidgets.QComboBox()
        for s in satpass.SATELLITES:
            label = f"{s['name']}  ·  {s['freq_hz'] / 1e6:.3f} MHz {s['mode']}"
            if s.get("possibly_off"):
                label += "  (currently off)"
            self.sat_combo.addItem(label, s["norad"])
        i = self.sat_combo.findData(_setting_int(settings, "wx_sat", satpass.SATELLITES[0]["norad"]))
        self.sat_combo.setCurrentIndex(max(0, i))
        self.sat_combo.currentIndexChanged.connect(self._sat_changed)
        lv.addWidget(self.sat_combo)
        self.sat_note = QtWidgets.QLabel("")
        self.sat_note.setWordWrap(True)
        self.sat_note.setStyleSheet("color: #9e9e9e")
        lv.addWidget(self.sat_note)

        g = QtWidgets.QGroupBox("Your location (for pass times)")
        f = QtWidgets.QGridLayout(g)
        self.lat_edit = QtWidgets.QLineEdit()
        self.lat_edit.setPlaceholderText("e.g. 41.88")
        self.lon_edit = QtWidgets.QLineEdit()
        self.lon_edit.setPlaceholderText("e.g. -87.63")
        for e in (self.lat_edit, self.lon_edit):
            e.editingFinished.connect(self._home_edited)
        f.addWidget(QtWidgets.QLabel("Lat"), 0, 0)
        f.addWidget(self.lat_edit, 0, 1)
        f.addWidget(QtWidgets.QLabel("Lon"), 0, 2)
        f.addWidget(self.lon_edit, 0, 3)
        self.home_hint = QtWidgets.QLabel("")
        self.home_hint.setWordWrap(True)
        f.addWidget(self.home_hint, 1, 0, 1, 4)
        lv.addWidget(g)

        lv.addWidget(QtWidgets.QLabel("Next passes"))
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Day", "Time", "Max", "Length", "Path"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(120)
        lv.addWidget(self.table, 1)
        self.countdown = QtWidgets.QLabel("")
        self.countdown.setWordWrap(True)
        self.countdown.setStyleSheet("font-weight: bold")
        lv.addWidget(self.countdown)
        row = QtWidgets.QHBoxLayout()
        self.tle_lbl = QtWidgets.QLabel("")
        self.tle_lbl.setWordWrap(True)
        row.addWidget(self.tle_lbl, 1)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.setToolTip("Download the latest orbit data from CelesTrak and predict the passes again.")
        self.refresh_btn.clicked.connect(lambda: self.refresh(force=True))
        row.addWidget(self.refresh_btn)
        lv.addLayout(row)

        g = QtWidgets.QGroupBox("Receive")
        gv = QtWidgets.QVBoxLayout(g)
        self.run_btn = QtWidgets.QPushButton("▶ Receive now")
        self.run_btn.setToolTip("Tunes the HackRF to the satellite and decodes the picture.\n"
                                "Only useful while the satellite is up (see the passes above).")
        self.run_btn.clicked.connect(self._run_clicked)
        gv.addWidget(self.run_btn)
        self.auto = QtWidgets.QCheckBox("Receive every pass automatically")
        self.auto.setToolTip("Starts receiving when the satellite rises and stops (and saves the pictures)\n"
                             "when it sets, as long as HackRF Studio is running. It takes the radio over.")
        self.auto.setChecked(str(settings.value("wx_auto", "false")).lower() == "true")
        self.auto.toggled.connect(self._auto_toggled)
        gv.addWidget(self.auto)
        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(QtWidgets.QLabel("Only passes higher than"))
        self.min_elev = QtWidgets.QSpinBox()
        self.min_elev.setRange(5, 80)
        self.min_elev.setSuffix("°")
        self.min_elev.setValue(_setting_int(settings, "wx_min_elev", 20))
        self.min_elev.setToolTip("Low passes are short and noisy. Passes below this are greyed in the list\n"
                                 "and skipped by automatic reception.")
        self.min_elev.valueChanged.connect(self._min_elev_changed)
        r2.addWidget(self.min_elev)
        r2.addStretch(1)
        gv.addLayout(r2)
        self.auto_lbl = QtWidgets.QLabel("")
        self.auto_lbl.setWordWrap(True)
        gv.addWidget(self.auto_lbl)
        lv.addWidget(g)

        hint = QtWidgets.QLabel(HELP)
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9e9e9e")
        lv.addWidget(hint)
        h.addWidget(left)

        # ---- right: live status, constellation, picture ----------------------------------
        right = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.RichText)
        self.status.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.status.setText("<span style='color:#9e9e9e'>Not receiving.</span>")
        top.addWidget(self.status, 1)
        self.const = pg.PlotWidget()
        self.const.setFixedSize(150, 150)
        self.const.hideAxis("left")
        self.const.hideAxis("bottom")
        self.const.setMouseEnabled(x=False, y=False)
        self.const.hideButtons()
        self.const.setMenuEnabled(False)
        self.const.setXRange(-2, 2, padding=0)
        self.const.setYRange(-2, 2, padding=0)
        self.const.setToolTip("Constellation: four tight clusters when the signal is good (QPSK).")
        self.const.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen((90, 90, 90))))
        self.const.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen((90, 90, 90))))
        self.scatter = pg.ScatterPlotItem(size=2, pen=None, brush=pg.mkBrush(79, 195, 247, 150))
        self.const.addItem(self.scatter)
        top.addWidget(self.const)
        right.addLayout(top)

        self.area = PictureArea()
        right.addWidget(self.area, 1)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Picture"))
        self.channel = QtWidgets.QComboBox()
        self.channel.addItem("Colour composite", -1)
        self.channel.setToolTip("The colour picture, or one of the satellite's channels on its own.")
        self.channel.currentIndexChanged.connect(self._channel_changed)
        bar.addWidget(self.channel)
        self.fill = QtWidgets.QCheckBox("Fill width")
        self.fill.setToolTip("Show the picture as wide as the window and scroll along it\n"
                             "(otherwise the whole picture is fitted in).")
        self.fill.setChecked(str(settings.value("wx_fill_width", "false")).lower() == "true")
        self.fill.toggled.connect(self._fill_toggled)
        bar.addWidget(self.fill)
        self.save_btn = QtWidgets.QPushButton("💾 Save images")
        self.save_btn.setToolTip("Saves the picture and each channel as PNG files in the recordings folder.\n"
                                 "This also happens on its own when reception stops.")
        self.save_btn.clicked.connect(lambda: self.save_images())
        self.save_btn.setEnabled(False)
        folder = QtWidgets.QPushButton("Open folder")
        folder.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.folder())))
        bar.addWidget(self.save_btn)
        bar.addWidget(folder)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        self.stat.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)
        self.area.set_fill_width(self.fill.isChecked())
        self.area.pic.set_message("Pictures appear here while a satellite passes over.\n"
                                  "Press ▶ Receive now during a pass, or tick 'Receive every pass automatically'.")

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)
        self._soon = QtCore.QTimer(self)        # a tick right after the current event, not inside it
        self._soon.setSingleShot(True)
        self._soon.setInterval(0)
        self._soon.timeout.connect(self._tick)

        # orbit data from the cache or the built-in copy now; downloads happen in the background
        for s in satpass.SATELLITES:
            t = satpass.load_tle(s["norad"], cache_dir, network=False)
            if t is not None:
                self.tles[s["norad"]] = t
        self._fill_home_fields()
        self._sat_changed(self.sat_combo.currentIndex(), save=False)
        self.timer.start()
        if self.auto.isChecked():
            self._start_tle_refresh(False)

    # ---- settings / helpers -------------------------------------------------------------
    def current_sat(self) -> dict:
        return satpass.satellite(self.sat_combo.currentData()) or dict(satpass.SATELLITES[0])

    def folder(self) -> str:
        try:
            d = self.folder_getter() or os.path.expanduser("~")
        except Exception:     # noqa: BLE001
            d = os.path.expanduser("~")
        os.makedirs(d, exist_ok=True)
        return d

    def home(self) -> tuple[float, float] | None:
        """The app's home location, else what was typed here (settings home_lat/home_lon)."""
        h = None
        try:
            h = self.home_getter()
        except Exception:     # noqa: BLE001
            h = None
        if h:
            h = satpass.parse_home(h[0], h[1])
        if not h:
            h = satpass.parse_home(self.settings.value("home_lat", ""), self.settings.value("home_lon", ""))
        return h

    def _fill_home_fields(self):
        h = self.home()
        if h and not (self.lat_edit.hasFocus() or self.lon_edit.hasFocus()):
            self.lat_edit.setText(f"{h[0]:.4f}")
            self.lon_edit.setText(f"{h[1]:.4f}")
        self._home_hint(h)

    def _home_hint(self, h):
        if h:
            self.home_hint.setText("")
            self.home_hint.setVisible(False)
        else:
            self.home_hint.setVisible(True)
            self.home_hint.setStyleSheet("color: #ffb74d")
            self.home_hint.setText("Pass times need your location: type it in decimal degrees "
                                   "(south and west are negative). Your town is close enough.")

    def _home_edited(self):
        lat, lon = self.lat_edit.text().strip(), self.lon_edit.text().strip()
        if not lat or not lon:
            return
        h = satpass.parse_home(lat, lon)
        if h is None:
            self.home_hint.setVisible(True)
            self.home_hint.setStyleSheet("color: #ff8a80")
            self.home_hint.setText("That isn't a location: latitude -90 to 90, longitude -180 to 180.")
            return
        old = satpass.parse_home(self.settings.value("home_lat", ""), self.settings.value("home_lon", ""))
        self.settings.setValue("home_lat", f"{h[0]:.5f}")
        self.settings.setValue("home_lon", f"{h[1]:.5f}")
        self._home_hint(h)
        if old is None or abs(old[0] - h[0]) > 1e-6 or abs(old[1] - h[1]) > 1e-6:
            self.homeChanged.emit(h)
            self.recompute()

    def _sat_changed(self, _i=None, save=True):
        s = self.current_sat()
        if save:
            self.settings.setValue("wx_sat", s["norad"])
        note = f"{s['freq_hz'] / 1e6:.3f} MHz · {s['mode']} digital pictures, NORAD {s['norad']}"
        if s.get("note"):
            note += f" · {s['note']}"
        self.sat_note.setText(note)
        self._show_tle_age()
        self.recompute()

    def _auto_toggled(self, on: bool):
        self.settings.setValue("wx_auto", on)
        if on:
            self._start_tle_refresh(False)
        self._tick()

    def _min_elev_changed(self, v: int):
        self.settings.setValue("wx_min_elev", v)
        if v < LIST_MIN_ELEV:
            self.recompute()
        else:
            self._table_sig = None
            self._tick()

    def _fill_toggled(self, on: bool):
        self.settings.setValue("wx_fill_width", on)
        self.area.set_fill_width(on)

    # ---- orbit data ---------------------------------------------------------------------
    def refresh(self, force: bool = True):
        """Refresh button: download fresh orbit data (if due) and predict the passes again."""
        self._fill_home_fields()
        self._start_tle_refresh(force)
        self.recompute()

    def _start_tle_refresh(self, force: bool):
        self._tle_checked = time.monotonic()
        if self._fetching or not self.network:
            return
        self._fetching = True
        self.refresh_btn.setEnabled(False)
        self.tle_lbl.setText("Checking for new orbit data…")
        threading.Thread(target=self._fetch_worker, args=(force,), daemon=True, name="tle-fetch").start()

    def _fetch_worker(self, force: bool):
        out = {}
        for s in satpass.SATELLITES:
            try:
                t = satpass.load_tle(s["norad"], self.cache_dir, network=True, force=force)
            except Exception:     # noqa: BLE001 - never let the thread die silently with _fetching set
                t = None
            if t is not None:
                out[s["norad"]] = t
        try:
            self._tleReady.emit(out)
        except RuntimeError:      # the widget is gone
            pass

    def _tles_loaded(self, tles: dict):
        self._fetching = False
        self.refresh_btn.setEnabled(True)
        changed = any(self.tles.get(k) is None or self.tles[k].line1 != t.line1 for k, t in tles.items())
        self.tles.update(tles)
        self._show_tle_age()
        if changed:
            self.recompute()

    def _show_tle_age(self):
        if self._fetching:
            return
        self._age_shown = time.monotonic()
        tle = self.tles.get(self.current_sat()["norad"])
        text, old = satpass.describe_age(tle, self.clock())
        if old:
            text += ". Pass times may be off: press Refresh when online."
        self.tle_lbl.setText(text)
        self.tle_lbl.setStyleSheet("color: #ffb74d" if old or (tle and tle.error) else "color: #9e9e9e")

    # ---- passes -------------------------------------------------------------------------
    def recompute(self):
        """Predict the passes of the chosen satellite again."""
        s = self.current_sat()
        home = self.home()
        tle = self.tles.get(s["norad"])
        self._computed_at = time.monotonic()
        self._computed_for = (s["norad"], home, tle.line1 if tle else None)
        self.pass_list = []
        self._pass_error = ""
        if home is None:
            self._pass_error = "Enter your location to see when the satellite passes over."
        elif not satpass.have_sgp4():
            self._pass_error = "Pass prediction needs the sgp4 package (pip install sgp4)."
        elif tle is None:
            self._pass_error = "No orbit data for this satellite: press Refresh when online."
        else:
            try:
                self.pass_list = satpass.passes(tle, home[0], home[1], 0.0, self.clock(), hours=PASS_HOURS,
                                                min_elev=min(LIST_MIN_ELEV, self.min_elev.value()))
            except Exception as e:     # noqa: BLE001
                self._pass_error = f"Couldn't predict passes: {e}"
        self._table_sig = None
        self._tick()

    def _fill_table(self, now: _dt.datetime):
        live = [p for p in self.pass_list if p.los > now]
        sig = (tuple(p.key() for p in live), self.min_elev.value(), local(now).date(),
               tuple(p.aos <= now for p in live))
        if sig == self._table_sig:
            return
        self._table_sig = sig
        lo = self.min_elev.value()
        self.table.setRowCount(len(live))
        grey = QtGui.QColor(120, 120, 120)
        for r, p in enumerate(live):
            a, b = local(p.aos), local(p.los)
            cells = [day_label(p.aos, now), f"{a:%H:%M}", f"{p.max_el:.0f}°",
                     fmt_duration(p.duration_s), p.direction]
            tip = (f"Rises {a:%H:%M:%S} in the {satpass.compass(p.aos_az)} ({p.aos_az:.0f}°), "
                   f"highest {p.max_el:.0f}° at {local(p.tmax):%H:%M} ({p.side}), "
                   f"sets {b:%H:%M:%S} in the {satpass.compass(p.los_az)} ({p.los_az:.0f}°)")
            in_progress = p.aos <= now
            if p.max_el < lo:
                tip += f"\nBelow {lo}°: too low for a good picture."
            for c, v in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(v)
                it.setToolTip(tip)
                if p.max_el < lo:
                    it.setForeground(QtGui.QBrush(grey))
                if in_progress:
                    font = it.font()
                    font.setBold(True)
                    it.setFont(font)
                    it.setBackground(QtGui.QColor(40, 140, 40, 70))
                self.table.setItem(r, c, it)

    def _countdown_text(self, now: _dt.datetime) -> str:
        if getattr(self, "_pass_error", ""):
            return self._pass_error
        lo = self.min_elev.value()
        p = satpass.next_pass(self.pass_list, now, lo)
        if p is None:
            return f"No pass above {lo}° in the next {PASS_HOURS:.0f} h."
        if p.aos <= now:
            return (f"Pass in progress: up to {p.max_el:.0f}°, "
                    f"ends in {fmt_duration((p.los - now).total_seconds())} ({local(p.los):%H:%M}).")
        return (f"Next good pass in {fmt_duration((p.aos - now).total_seconds())} "
                f"({p.max_el:.0f}°, {local(p.aos):%H:%M}).")

    # ---- the 1 s tick: countdown, automatic reception, live position -----------------------
    def _tick(self):
        now = self.clock()
        mono = time.monotonic()
        s = self.current_sat()
        home = self.home()
        tle = self.tles.get(s["norad"])
        if (self._computed_for != (s["norad"], home, tle.line1 if tle else None)
                or mono - self._computed_at > RECOMPUTE_S
                or (self.pass_list and self.pass_list[-1].los < now)):
            self.recompute()
            return
        if mono - self._tle_checked > TLE_CHECK_S and (self.auto.isChecked() or self.isVisible()):
            self._start_tle_refresh(False)
        if mono - self._age_shown > 60:
            self._show_tle_age()
        self._fill_table(now)
        self.countdown.setText(self._countdown_text(now))
        self._auto_step(now)
        if self.running_sat is not None:
            self._show_stats()

    def _auto_step(self, now: _dt.datetime):
        """Start at AOS, stop (and save) at LOS, for passes above the minimum elevation."""
        if self._auto_pass is not None:
            if now >= self._auto_pass.los:
                p = self._auto_pass
                self._auto_pass = None
                if self.running_sat is not None:
                    self.finish()
                    self.stopRequested.emit()
                self.auto_lbl.setText(f"The {local(p.aos):%H:%M} pass is over.")
            elif self.running_sat is None and time.monotonic() - self._auto_t > 15:
                self.auto_lbl.setText(f"The {local(self._auto_pass.aos):%H:%M} pass is on, but the radio "
                                      "didn't start (is the HackRF plugged in?).")
            else:
                self.auto_lbl.setText(f"Receiving the {local(self._auto_pass.aos):%H:%M} pass "
                                      f"until {local(self._auto_pass.los):%H:%M}.")
            return
        if not self.auto.isChecked():
            self.auto_lbl.setText("")
            return
        if getattr(self, "_pass_error", ""):
            self.auto_lbl.setText("Automatic reception is waiting for pass predictions.")
            return
        lo = self.min_elev.value()
        sat = self.current_sat()
        for p in self.pass_list:
            if p.max_el < lo or p.los <= now or self._is_handled(p):
                continue
            if p.aos <= now:
                if (p.los - now).total_seconds() < LATE_START_S:
                    continue
                self._handled.append((p.norad, p.aos))
                self._handled = self._handled[-50:]
                if self.running_sat is not None:      # already receiving (started by hand)
                    if self.running_sat.get("norad") == sat["norad"]:
                        self._auto_pass = p           # ...stop it when the satellite sets
                    continue
                self._auto_pass = p
                self._auto_t = time.monotonic()
                self.auto_lbl.setText(f"Receiving the {local(p.aos):%H:%M} pass until {local(p.los):%H:%M}.")
                self.startRequested.emit(self._start_payload(sat, auto=True))
                return
            self.auto_lbl.setText(f"Waiting for the {local(p.aos):%H:%M} pass {when_label(p.aos, now)} "
                                  f"({p.max_el:.0f}°). Leave HackRF Studio running.")
            return
        self.auto_lbl.setText(f"No pass above {lo}° in the next {PASS_HOURS:.0f} h.")

    def _is_handled(self, p: satpass.Pass) -> bool:
        # predictions are redone now and then and AOS moves by a fraction of a second
        return any(n == p.norad and abs((t - p.aos).total_seconds()) < 120 for n, t in self._handled)

    def _start_payload(self, sat: dict, auto: bool) -> dict:
        d = dict(sat)
        d["auto"] = auto
        d["doppler_hz"] = self.doppler_for(sat)
        return d

    # ---- receive / stop -----------------------------------------------------------------
    def _run_clicked(self):
        if self.running_sat is not None:
            if self._auto_pass is not None:     # stopped by hand: don't start this pass again
                self._auto_pass = None
            self.finish()
            self.stopRequested.emit()
        else:
            self.startRequested.emit(self._start_payload(self.current_sat(), auto=False))

    def finish(self, rx=None) -> list[str]:
        """Reception is about to stop: save the pictures if there's anything new since the last
        save. The view does this itself before it emits stopRequested; the app can call it (before
        rx.close()) when it stops reception for other reasons. Safe to call twice."""
        rx = rx or self._rx
        if rx is None:
            return []
        try:
            self._lines = max(self._lines, int((rx.stats() or {}).get("lines") or 0))
        except Exception:     # noqa: BLE001
            pass
        self._rx = rx
        if self._lines > 0 and self._lines != self._saved_lines:
            return self.save_images(rx)
        return []

    def set_running(self, sat):
        """The app started (sat dict) or stopped (None) weather satellite reception."""
        was = self.running_sat
        self.running_sat = dict(sat) if sat else None
        self.run_btn.setText("■ Stop" if sat else "▶ Receive now")
        if sat:
            if was is None or was.get("norad") != sat.get("norad"):
                self._rx = None
                self._lines = self._shown_lines = self._saved_lines = 0
                self._apids = ()
                self._stats = {}
                self._started_at = self.clock()
                self.channel.blockSignals(True)
                while self.channel.count() > 1:
                    self.channel.removeItem(1)
                self.channel.blockSignals(False)
                self.area.set_image(None)
                self.scatter.setData([], [])
                self.save_btn.setEnabled(False)
                self.area.pic.set_message(f"Listening to {sat.get('name', 'the satellite')} on "
                                          f"{float(sat.get('freq_hz', 0)) / 1e6:.3f} MHz…\n"
                                          "The picture starts once the signal locks.")
            self._show_stats()
        else:
            if self._auto_pass is not None:        # stopped by the app (another mode, error...)
                self._auto_pass = None
            if was is not None:
                if self.area.pic.img is None:
                    self.area.pic.set_message("Stopped.")
                rest = self.status.text().split("<br>", 1)[1:] or [""]
                self.status.setText("<span style='color:#9e9e9e'>Stopped.</span>"
                                    + (f"<br>{rest[0]}" if rest[0] else ""))
        # later, not inside the app's start/stop handler (the tick may start the next pass)
        self._soon.start()

    # ---- live updates ---------------------------------------------------------------------
    def update_from(self, rx):
        """Called a few times a second while receiving. Cheap unless new lines came in."""
        self._rx = rx
        try:
            st = rx.stats() or {}
        except Exception:     # noqa: BLE001
            return
        self._stats = st
        self._lines = int(st.get("lines") or 0)
        if self._lines:
            self.save_btn.setEnabled(True)
        if not self.isVisible():
            return
        self._show_stats()
        try:
            pts = np.asarray(rx.constellation(1000))
        except Exception:     # noqa: BLE001
            pts = None
        if pts is not None and pts.size:
            rms = float(np.sqrt(np.mean(np.abs(pts) ** 2))) or 1.0
            pts = pts / rms
            self.scatter.setData(pts.real.astype(float), pts.imag.astype(float))
        apids = st.get("apids") or ()
        try:
            apids = tuple(sorted(int(a) for a in apids))
        except (TypeError, ValueError):
            apids = ()
        if apids != self._apids:
            self._apids = apids
            self._fill_channels()
        now = time.monotonic()
        every = min(IMAGE_EVERY_MAX_S, max(IMAGE_EVERY_S, self._shown_lines / 1500.0))
        if self._lines > self._shown_lines and (self._shown_lines == 0 or now - self._img_t >= every):
            self._redraw_picture(rx)

    def _fill_channels(self):
        cur = self.channel.currentData()
        self.channel.blockSignals(True)
        while self.channel.count() > 1:
            self.channel.removeItem(1)
        for a in self._apids:
            self.channel.addItem(f"Channel {a}: {APID_NAMES.get(a, 'APID %d' % a)}", a)
        i = self.channel.findData(cur)
        self.channel.setCurrentIndex(max(0, i))
        self.channel.blockSignals(False)

    def _channel_changed(self, _i):
        if self._rx is not None:
            self._redraw_picture(self._rx)

    def _redraw_picture(self, rx):
        want = self.channel.currentData()
        img = None
        try:
            if want == -1:
                img = rx.composite()
            if img is None:
                chans = rx.channels() or {}
                if want in chans:
                    img = chans[want]
                elif chans:
                    img = chans[sorted(chans)[0]]
        except Exception:     # noqa: BLE001
            img = None
        self._img_t = time.monotonic()
        if img is None or not getattr(img, "size", 0):
            return
        self._shown_lines = self._lines
        self.area.set_image(to_qimage(img))

    def _show_stats(self):
        st = self._stats
        sat = self.running_sat
        lines = []
        if sat is None:
            return
        locked = bool(st.get("locked"))
        first = ["<b style='color:#66bb6a'>● Locked</b>" if locked else
                 "<b style='color:#9e9e9e'>○ Looking for the signal</b>"]
        if st.get("mode"):
            first.append(html.escape(str(st["mode"])))
        if st.get("signal_db") is not None:
            first.append(f"signal {float(st['signal_db']):.1f} dB")
        lines.append(" · ".join(first))
        second = []
        if st.get("frames") is not None:
            second.append(f"frames {int(st.get('frames_ok') or 0)} good of {int(st['frames'])}")
        if st.get("rs_corrected"):
            second.append(f"{int(st['rs_corrected'])} bytes corrected")
        second.append(f"{self._lines} lines")
        ob = onboard_text(st.get("onboard_time"))
        if ob:
            second.append(f"on-board time {html.escape(ob)}")
        lines.append(" · ".join(second))
        third = []
        home = self.home()
        tle = self.tles.get(sat.get("norad"))
        if home and tle and satpass.have_sgp4():
            try:
                az, el, rng, rr = satpass.look(tle, home[0], home[1], 0.0, self.clock())
                third.append(f"satellite {el:.0f}° high in the {satpass.compass(az)}, {rng:.0f} km"
                             if el > 0 else "satellite below the horizon")
                third.append(f"Doppler {satpass.doppler_hz(sat.get('freq_hz', 0), rr) / 1e3:+.2f} kHz")
            except Exception:     # noqa: BLE001
                pass
        if st.get("freq_error_hz") is not None:
            third.append(f"tuning error {float(st['freq_error_hz']):+.0f} Hz")
        try:
            cpu = float(st.get("cpu_s_per_s") or 0.0)
        except (TypeError, ValueError):
            cpu = 0.0
        if cpu > 0:
            c = f"decoder CPU {cpu * 100:.0f}%"
            third.append(f"<span style='color:#ff8a80'>{c} (can't keep up)</span>" if cpu > 0.95 else c)
        if third:
            lines.append(" · ".join(third))
        self.status.setText("<br>".join(lines))
        if self.area.pic.img is None and st:
            self.area.pic.set_message("Signal locked, waiting for the first picture lines…" if locked else
                                      "Looking for the signal…\nPictures need the satellite above ~20°.")

    # ---- saving ----------------------------------------------------------------------------
    def default_stem(self) -> str:
        sat = self.running_sat or self.current_sat()
        name = re.sub(r"[^a-z0-9]+", "_", str(sat.get("name", "satellite")).lower()).strip("_")
        t = local(self._started_at or self.clock())
        return f"{name}_{t:%Y%m%d_%H%M}"

    def save_images(self, rx=None) -> list[str]:
        """Save the pictures of `rx` (default: the receiver last given to update_from)."""
        rx = rx or self._rx
        if rx is None:
            self.stat.setText("Nothing to save yet.")
            return []
        try:
            paths = list(rx.save(self.folder(), self.default_stem()) or [])
        except Exception as e:     # noqa: BLE001
            self.stat.setText(f"Couldn't save the pictures: {e}")
            return []
        self._saved_lines = self._lines
        self.saved(paths)
        return paths

    def saved(self, paths):
        """Show where the images went."""
        paths = [str(p) for p in (paths or [])]
        self.last_paths = paths
        if not paths:
            self.stat.setText("No picture to save yet.")
            self.stat.setToolTip("")
            return
        folder = os.path.dirname(paths[0])
        self.stat.setText(f"Saved {len(paths)} image{'s' if len(paths) != 1 else ''} in {folder}")
        self.stat.setToolTip("\n".join(paths))

    # ---- Doppler -----------------------------------------------------------------------------
    def doppler_for(self, sat, when: _dt.datetime | None = None) -> float:
        """Doppler shift in Hz (received minus transmitted) right now, or at `when`: positive
        while the satellite approaches. 0.0 if the location or orbit data is missing."""
        if not sat:
            return 0.0
        norad = int(sat.get("norad", 0)) if isinstance(sat, dict) else int(sat)
        home = self.home()
        tle = self.tles.get(norad)
        if home is None or tle is None or not satpass.have_sgp4():
            return 0.0
        freq = float(sat.get("freq_hz", 0.0)) if isinstance(sat, dict) else 0.0
        if not freq:
            freq = float((satpass.satellite(norad) or {}).get("freq_hz", 0.0))
        try:
            _az, _el, _rng, rr = satpass.look(tle, home[0], home[1], 0.0, when or self.clock())
        except Exception:     # noqa: BLE001
            return 0.0
        d = satpass.doppler_hz(freq, rr)
        return d if np.isfinite(d) else 0.0

    # ---- Qt events ----------------------------------------------------------------------------
    def showEvent(self, ev):
        super().showEvent(ev)
        self._fill_home_fields()
        if not self._shown_once:
            self._shown_once = True
            self._start_tle_refresh(False)
        if self._computed_for is not None and self._computed_for[1] != self.home():
            self.recompute()
        if self._rx is not None and self.running_sat is not None:
            self.update_from(self._rx)
