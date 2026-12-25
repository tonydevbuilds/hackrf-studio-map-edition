"""Camera finder tab: look for hidden wireless cameras.  Detection only, receive only.

The app owns the radio.  It listens to
  startRequested(dict)   {"bands": [...VIDEO_BANDS keys], "wifi_channels": [...], "tone": bool}
                         -> set 20 Msps (camfinder.RATE) and the 20 MHz baseband filter, then
                            engine.tool = camfinder.CameraFinder(**opts minus "tone"); view.attach(finder)
  stopRequested()        -> engine.tool = None; view.attach(None); restore the previous rate
  watchVideoRequested(float Hz)  -> open the FPV video tab and watch that frequency
The view polls the attached finder's snapshot() itself (4 times a second) and calls
finder.track_freq() / track_mac() / resume() / reset_peak() from its buttons; those
only set a flag the radio thread picks up.

Nothing here shows a picture or decodes Wi-Fi payloads: analog video is handed to
the FPV tab (an unencrypted broadcast), Wi-Fi devices are listed from their MAC
addresses and how much they send.
"""
from __future__ import annotations

import csv
import datetime as _dt
import time

from PySide6 import QtCore, QtGui, QtWidgets

from . import camfinder as C

INTRO = ("<b>Camera finder</b> looks for hidden wireless cameras: <b>analog video transmitters</b> on "
         "900 MHz, 1.2–1.3 GHz, 2.4 GHz and 5.8 GHz, and <b>Wi-Fi cameras</b> on 2.4 GHz, recognised by the "
         "maker in their address (Hikvision, Dahua, Wyze, Ring, Arlo, Blink, Reolink, Eufy, Tapo, Xiaomi, Tuya, "
         "ESP32 modules…) and by a steady stream of uploaded data. Detection only: analog video opens in the "
         "FPV tab; Wi-Fi video is encrypted and is never looked at.")

HELP = ("Uses 20 Msps. A full pass over all four bands takes about 20–30 s, plus 3 s on each Wi-Fi channel. "
        "<b>To find one</b>: press <i>🎯 Track</i> on a row and walk around (or turn a directional "
        "antenna): the meter rises as you get closer. A Wi-Fi camera is only heard while it sends, so leave "
        "it a few seconds. Signals listed here are guesses from the spectrum and from addresses: a "
        "Tapo/Xiaomi/Tuya/ESP32 address can just as well be a smart plug, and many cameras use other chips. "
        "Cameras that record to a card without transmitting, or that use 5 GHz Wi-Fi, can't be seen this way.")

VID_COLS = ["MHz", "Channel", "Strength (dB)", "Width (MHz)", "What it looks like", "Seen"]
WIFI_COLS = ["Address", "Maker", "Camera?", "Why", "Upload (frames/s)", "kbit/s", "Level (dBFS)", "Ch",
             "Network", "Last heard"]


def _ago(t, now) -> str:
    if not t:
        return ""
    d = max(0, int(now - t))
    return f"{d} s ago" if d < 60 else f"{d // 60} min ago"


class _Num(QtWidgets.QTableWidgetItem):
    def __init__(self, text: str, val: float):
        super().__init__(text)
        self.val = val

    def __lt__(self, other):
        if isinstance(other, _Num):
            return self.val < other.val
        return super().__lt__(other)


class CameraFinderView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(dict)
    stopRequested = QtCore.Signal()
    watchVideoRequested = QtCore.Signal(float)

    def __init__(self, settings: QtCore.QSettings | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.finder: C.CameraFinder | None = None
        self.video_rows: list[dict] = []
        self.wifi_rows: list[dict] = []
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        opt = QtWidgets.QHBoxLayout()
        self.band_boxes: dict[str, QtWidgets.QCheckBox] = {}
        for k, (label, _lo, _hi) in C.VIDEO_BANDS.items():
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(True)
            self.band_boxes[k] = cb
            opt.addWidget(cb)
        self.wifi_box = QtWidgets.QCheckBox("Wi-Fi 2.4 GHz")
        self.wifi_box.setChecked(True)
        self.wifi_chans = QtWidgets.QComboBox()
        self.wifi_chans.addItem("channels 1, 6, 11", [1, 6, 11])
        self.wifi_chans.addItem("all channels 1–11", list(range(1, 12)))
        self.wifi_chans.addItem("all channels 1–13", list(range(1, 14)))
        self.tone = QtWidgets.QCheckBox("Tone")
        self.tone.setToolTip("While tracking, play a tone whose pitch rises with the signal strength")
        self.btn_start = QtWidgets.QPushButton("▶ Start finder")
        self.btn_stop = QtWidgets.QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        opt.addSpacing(10)
        opt.addWidget(self.wifi_box)
        opt.addWidget(self.wifi_chans)
        opt.addWidget(self.tone)
        opt.addStretch(1)
        opt.addWidget(self.btn_start)
        opt.addWidget(self.btn_stop)
        lay.addLayout(opt)
        self.status = QtWidgets.QLabel("Not running.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        # meter
        mbox = QtWidgets.QGroupBox("Strength meter")
        ml = QtWidgets.QHBoxLayout(mbox)
        self.meter = QtWidgets.QProgressBar()
        self.meter.setRange(0, 600)
        self.meter.setTextVisible(False)
        self.meter.setMinimumHeight(28)
        self.meter_lbl = QtWidgets.QLabel("Press 🎯 Track on a row.")
        self.meter_lbl.setMinimumWidth(260)
        f = self.meter_lbl.font()
        f.setPointSize(f.pointSize() + 3)
        self.meter_lbl.setFont(f)
        self.btn_peak = QtWidgets.QPushButton("Reset peak")
        self.btn_resume = QtWidgets.QPushButton("↺ Back to sweeping")
        for b in (self.btn_peak, self.btn_resume):
            b.setEnabled(False)
        ml.addWidget(self.meter, 1)
        ml.addWidget(self.meter_lbl)
        ml.addWidget(self.btn_peak)
        ml.addWidget(self.btn_resume)
        lay.addWidget(mbox)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        vbox = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(vbox)
        vl.setContentsMargins(0, 0, 0, 0)
        vh = QtWidgets.QHBoxLayout()
        vh.addWidget(QtWidgets.QLabel("<b>Video transmitters</b> (wide steady signals)"))
        vh.addStretch(1)
        self.btn_watch = QtWidgets.QPushButton("📹 Open in FPV tab")
        self.btn_track_v = QtWidgets.QPushButton("🎯 Track")
        for b in (self.btn_watch, self.btn_track_v):
            b.setEnabled(False)
            vh.addWidget(b)
        vl.addLayout(vh)
        self.vtable = self._table(VID_COLS)
        vl.addWidget(self.vtable)
        split.addWidget(vbox)
        wbox = QtWidgets.QWidget()
        wl = QtWidgets.QVBoxLayout(wbox)
        wl.setContentsMargins(0, 0, 0, 0)
        wh = QtWidgets.QHBoxLayout()
        self.wifi_lbl = QtWidgets.QLabel("<b>Wi-Fi devices</b> (most camera-like first)")
        wh.addWidget(self.wifi_lbl)
        wh.addStretch(1)
        self.only_cams = QtWidgets.QCheckBox("Only likely cameras")
        self.btn_track_w = QtWidgets.QPushButton("🎯 Track")
        self.btn_track_w.setEnabled(False)
        self.btn_csv = QtWidgets.QPushButton("Save CSV…")
        wh.addWidget(self.only_cams)
        wh.addWidget(self.btn_track_w)
        wh.addWidget(self.btn_csv)
        wl.addLayout(wh)
        self.wtable = self._table(WIFI_COLS)
        wl.addWidget(self.wtable)
        split.addWidget(wbox)
        lay.addWidget(split, 1)
        help_ = QtWidgets.QLabel(HELP)
        help_.setWordWrap(True)
        help_.setStyleSheet("color: gray;")
        lay.addWidget(help_)

        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self.stopRequested.emit)
        self.btn_watch.clicked.connect(self._watch)
        self.vtable.itemDoubleClicked.connect(lambda _it: self._watch())
        self.btn_track_v.clicked.connect(self._track_video)
        self.btn_track_w.clicked.connect(self._track_wifi)
        self.wtable.itemDoubleClicked.connect(lambda _it: self._track_wifi())
        self.btn_peak.clicked.connect(lambda: self.finder and self.finder.reset_peak())
        self.btn_resume.clicked.connect(lambda: self.finder and self.finder.resume())
        self.btn_csv.clicked.connect(self._save_csv)
        self.only_cams.toggled.connect(lambda _on: self._fill_wifi())
        self.vtable.itemSelectionChanged.connect(self._sel_changed)
        self.wtable.itemSelectionChanged.connect(self._sel_changed)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self._load()

    @staticmethod
    def _table(cols):
        t = QtWidgets.QTableWidget(0, len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.horizontalHeader().setStretchLastSection(True)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        t.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        t.verticalHeader().setVisible(False)
        return t

    # ---- settings ---------------------------------------------------------------------------
    def _load(self):
        s = self.settings
        if s is None:
            return
        for k, cb in self.band_boxes.items():
            cb.setChecked(str(s.value(f"camfinder/band_{k}", "true")).lower() == "true")
        self.wifi_box.setChecked(str(s.value("camfinder/wifi", "true")).lower() == "true")
        self.wifi_chans.setCurrentIndex(int(s.value("camfinder/wifi_set", 0) or 0))

    def _save(self):
        s = self.settings
        if s is None:
            return
        for k, cb in self.band_boxes.items():
            s.setValue(f"camfinder/band_{k}", cb.isChecked())
        s.setValue("camfinder/wifi", self.wifi_box.isChecked())
        s.setValue("camfinder/wifi_set", self.wifi_chans.currentIndex())

    # ---- control ------------------------------------------------------------------------------
    def options(self) -> dict:
        return {"bands": [k for k, cb in self.band_boxes.items() if cb.isChecked()],
                "wifi_channels": list(self.wifi_chans.currentData()) if self.wifi_box.isChecked() else [],
                "tone": self.tone.isChecked()}

    def _start(self):
        o = self.options()
        if not o["bands"] and not o["wifi_channels"]:
            self.status.setText("Tick at least one band or Wi-Fi.")
            return
        self._save()
        self.startRequested.emit(o)

    def attach(self, finder: C.CameraFinder | None) -> None:
        """The app calls this with the running finder (None when stopped)."""
        self.finder = finder
        running = finder is not None
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        if running:
            self.timer.start(250)
            self.status.setText("Starting…")
        else:
            self.timer.stop()
            self.status.setText("Stopped.")
            self._show_meter(None)

    def poll(self) -> None:
        if self.finder is not None:
            self.refresh(self.finder.snapshot())

    # ---- display ---------------------------------------------------------------------------------
    def refresh(self, snap: dict) -> None:
        now = time.time()
        st = snap.get("status", "")
        if snap.get("sweeps"):
            st += f" · pass {snap['sweeps'] + 1}"
        for note in snap.get("notes") or []:
            st += f" · <span style='color:#c80'>{note}</span>"
        self.status.setText(st)
        self.video_rows = list(snap.get("video") or [])
        self._fill_video(now)
        self.wifi_rows = list(snap.get("wifi") or [])
        self._fill_wifi(now)
        self.wifi_lbl.setText(f"<b>Wi-Fi devices</b> (most camera-like first) — {snap.get('wifi_frames', 0)} frames")
        self._show_meter(snap.get("meter"))

    def _fill_video(self, now: float) -> None:
        t = self.vtable
        sel = self._selected(t, getattr(self, "video_rows_shown", []), "freq")
        rows = self.video_rows
        self.video_rows_shown = rows
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [_Num(f"{r['freq'] / 1e6:.1f}", r["freq"]), QtWidgets.QTableWidgetItem(r.get("channel", "")),
                    _Num(f"+{r['above']:.0f}", r["above"]), _Num(f"{r['width'] / 1e6:.1f}", r["width"]),
                    QtWidgets.QTableWidgetItem(("📹 " if r.get("analog") else "") + r.get("guess", "")),
                    QtWidgets.QTableWidgetItem(_ago(r.get("first"), now))]
            for j, it in enumerate(vals):
                if r.get("analog"):
                    it.setBackground(QtGui.QColor(255, 235, 200))
                    it.setForeground(QtGui.QColor(0, 0, 0))
                t.setItem(i, j, it)
            if sel is not None and abs(r["freq"] - sel) < 1e6:
                t.selectRow(i)
        t.resizeColumnsToContents()

    def _fill_wifi(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        t = self.wtable
        sel = self._selected(t, getattr(self, "wifi_rows_shown", []), "mac")
        rows = [r for r in self.wifi_rows if not self.only_cams.isChecked() or r["score"] >= 0.5]
        self.wifi_rows_shown = rows
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            score = r["score"]
            cam = "Likely" if score >= 0.7 else ("Maybe" if score >= 0.4 else "")
            vals = [QtWidgets.QTableWidgetItem(r["mac"] + (" (random)" if r.get("random_mac") else "")),
                    QtWidgets.QTableWidgetItem(r.get("vendor", "")),
                    _Num(f"{cam} {score:.0%}".strip(), score),
                    QtWidgets.QTableWidgetItem(r.get("reasons", "")),
                    _Num(f"{r['uplink_fps']:.0f}", r["uplink_fps"]), _Num(f"{r['kbps']:.0f}", r["kbps"]),
                    _Num("" if r.get("rssi") is None else f"{r['rssi']:.0f}", r.get("rssi") or -200),
                    QtWidgets.QTableWidgetItem(str(r.get("channel") or "")),
                    QtWidgets.QTableWidgetItem(r.get("ssid") or ""),
                    QtWidgets.QTableWidgetItem(_ago(r.get("last"), now))]
            for j, it in enumerate(vals):
                if score >= 0.7:
                    it.setBackground(QtGui.QColor(255, 220, 220))
                    it.setForeground(QtGui.QColor(0, 0, 0))
                t.setItem(i, j, it)
            if sel is not None and r["mac"] == sel:
                t.selectRow(i)
        t.resizeColumnsToContents()

    @staticmethod
    def _selected(t, rows, key):
        r = t.currentRow()
        if 0 <= r < len(rows) and t.selectionModel().hasSelection():
            return rows[r][key]
        return None

    def _sel_changed(self):
        v = self._cur_video()
        w = self._cur_wifi()
        running = self.finder is not None
        self.btn_watch.setEnabled(v is not None)
        self.btn_track_v.setEnabled(v is not None and running)
        self.btn_track_w.setEnabled(w is not None and running)

    def _cur_video(self) -> dict | None:
        r = self.vtable.currentRow()
        rows = getattr(self, "video_rows_shown", [])
        return rows[r] if 0 <= r < len(rows) and self.vtable.selectionModel().hasSelection() else None

    def _cur_wifi(self) -> dict | None:
        r = self.wtable.currentRow()
        rows = getattr(self, "wifi_rows_shown", [])
        return rows[r] if 0 <= r < len(rows) and self.wtable.selectionModel().hasSelection() else None

    def _watch(self):
        v = self._cur_video()
        if v is not None:
            self.watchVideoRequested.emit(float(v["freq"]))

    def _track_video(self):
        v = self._cur_video()
        if v is not None and self.finder is not None:
            self.finder.track_freq(v["freq"], max(4e6, min(12e6, v["width"])), tone=self.tone.isChecked())
            self.meter_lbl.setText(f"Tracking {v['freq'] / 1e6:.1f} MHz…")

    def _track_wifi(self):
        w = self._cur_wifi()
        if w is not None and self.finder is not None:
            self.finder.track_mac(w["mac"], w.get("channel"), tone=self.tone.isChecked())
            self.meter_lbl.setText(f"Tracking {w['mac']}…")

    def _show_meter(self, m: dict | None) -> None:
        on = m is not None
        self.btn_peak.setEnabled(on)
        self.btn_resume.setEnabled(on)
        if not on:
            self.meter.setValue(0)
            if self.finder is None:
                self.meter_lbl.setText("Press 🎯 Track on a row.")
            return
        lvl, peak = m.get("level", -200.0), m.get("peak", -200.0)
        above = max(0.0, min(60.0, lvl - m.get("floor", -90.0)))
        self.meter.setValue(int(above * 10))
        tgt = m.get("target") or {}
        what = f"{tgt['freq'] / 1e6:.1f} MHz" if "freq" in tgt else tgt.get("mac", "")
        if lvl <= -199:
            self.meter_lbl.setText(f"{what}: not heard yet")
            return
        extra = ""
        if m.get("kind") == "mac" and m.get("heard_s_ago") is not None and m["heard_s_ago"] > 2:
            extra = f" (last heard {m['heard_s_ago']:.0f} s ago)"
        self.meter_lbl.setText(f"{what}: {lvl:.1f} dB (peak {peak:.1f}){extra}")

    def _save_csv(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save camera finder results", "camera_finder.csv",
                                                     "CSV (*.csv)")
        if p:
            self.save_csv(p)

    def save_csv(self, path: str) -> int:
        n = 0
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["kind", "id", "freq_mhz", "vendor", "score", "why", "uplink_fps", "kbps", "level_db",
                        "channel", "network", "last_seen"])
            for r in self.video_rows:
                w.writerow(["video", r.get("channel", ""), f"{r['freq'] / 1e6:.3f}", "",
                            "1.0" if r.get("analog") else "", r.get("guess", ""), "", "", f"{r['above']:.1f}", "", "",
                            _dt.datetime.fromtimestamp(r.get("first", time.time())).isoformat(timespec="seconds")])
                n += 1
            for r in self.wifi_rows:
                f_mhz = f"{C.wifi_channel_freq(int(r['channel'])) / 1e6:.0f}" if r.get("channel") else ""
                w.writerow(["wifi", r["mac"], f_mhz, r.get("vendor", ""), r["score"], r.get("reasons", ""),
                            r["uplink_fps"], r["kbps"], r.get("rssi"), r.get("channel"), r.get("ssid", ""),
                            _dt.datetime.fromtimestamp(r["last"]).isoformat(timespec="seconds")])
                n += 1
        self.status.setText(f"Saved {n} rows to {path}")
        return n
