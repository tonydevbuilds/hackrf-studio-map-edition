"""Wi-Fi hotspot locator tab.  Receive only, detection only.

The app owns the radio: startRequested(dict {"channels": [...]}) -> engine.tool =
hotspots.HotspotFinder(channels) at 20 Msps, then view.attach(finder); stopRequested()
-> engine.tool = None, view.attach(None).  The view polls finder.snapshot() 4 times a
second and calls finder.track() / resume() / reset_peak() from its buttons.
"""
from __future__ import annotations

import html
import os
import time

from PySide6 import QtCore, QtGui, QtWidgets

from . import hotspots as H

INTRO = ("<b>Wi-Fi hotspot locator</b> lists the Wi-Fi networks around you from the beacons they broadcast: "
         "name, signal strength, channel and the security each one advertises. <b>Open networks</b> (no "
         "password, no encryption) are marked in green. Pick one and press <i>🎯 Find</i> to follow it with "
         "the strength meter. Detection only: it never connects, sends anything or looks at traffic.")
HELP = ("Uses 20 Msps and hops one channel at a time (about 0.6 s each), so a full pass over 2.4 GHz takes "
        "about 7 s. <b>Security</b>: Open = no encryption; Enhanced Open = no password but encrypted; WEP = "
        "old and weak; WPA/WPA2/WPA3 = password; Enterprise = company login. Hidden networks show no name. "
        "Signal levels are relative to the HackRF (dBFS), not phone bars: higher is closer. The meter only "
        "moves while beacons are heard, about ten times a second.")
COLS = ["Network", "Security", "Signal (dBFS)", "Best", "Ch", "Band", "Maker", "Address (BSSID)", "Last heard"]
BANDS = {"2.4 GHz (ch 1–11)": H.CH_24, "5 GHz (36–48, 149–165)": H.CH_5}
OPEN_BG = QtGui.QColor(30, 140, 60)


class _Num(QtWidgets.QTableWidgetItem):
    def __init__(self, text: str, val: float):
        super().__init__(text)
        self.val = val

    def __lt__(self, other):
        return self.val < other.val if isinstance(other, _Num) else super().__lt__(other)


class HotspotsView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(dict)
    stopRequested = QtCore.Signal()

    def __init__(self, settings: QtCore.QSettings | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.finder: H.HotspotFinder | None = None
        self.rows: list[dict] = []
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        bar = QtWidgets.QHBoxLayout()
        self.band_boxes = {}
        for label in BANDS:
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(label.startswith("2.4") or bool(settings and settings.value("hotspots_5g", False, type=bool)))
            self.band_boxes[label] = cb
            bar.addWidget(cb)
        self.only_open = QtWidgets.QCheckBox("Only open networks")
        bar.addSpacing(12)
        bar.addWidget(self.only_open)
        bar.addStretch(1)
        self.btn_start = QtWidgets.QPushButton("▶ Start")
        self.btn_stop = QtWidgets.QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        bar.addWidget(self.btn_start)
        bar.addWidget(self.btn_stop)
        lay.addLayout(bar)
        self.status = QtWidgets.QLabel("Not running.")
        self.status.setTextFormat(QtCore.Qt.RichText)           # text set here is escaped first
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        mbox = QtWidgets.QGroupBox("Find a hotspot")
        ml = QtWidgets.QHBoxLayout(mbox)
        self.meter = QtWidgets.QProgressBar()
        self.meter.setRange(0, 600)
        self.meter.setTextVisible(False)
        self.meter.setMinimumHeight(28)
        self.meter_lbl = QtWidgets.QLabel("Pick a network and press 🎯 Find.")
        self.meter_lbl.setTextFormat(QtCore.Qt.PlainText)      # network names come off the air
        self.meter_lbl.setMinimumWidth(300)
        f = self.meter_lbl.font()
        f.setPointSize(f.pointSize() + 3)
        self.meter_lbl.setFont(f)
        self.btn_find = QtWidgets.QPushButton("🎯 Find")
        self.btn_find.setEnabled(False)
        self.btn_peak = QtWidgets.QPushButton("Reset peak")
        self.btn_resume = QtWidgets.QPushButton("↺ Back to scanning")
        for b in (self.btn_peak, self.btn_resume):
            b.setEnabled(False)
        ml.addWidget(self.btn_find)
        ml.addWidget(self.meter, 1)
        ml.addWidget(self.meter_lbl)
        ml.addWidget(self.btn_peak)
        ml.addWidget(self.btn_resume)
        lay.addWidget(mbox)

        head = QtWidgets.QHBoxLayout()
        self.count_lbl = QtWidgets.QLabel("<b>Networks</b>")
        head.addWidget(self.count_lbl)
        head.addStretch(1)
        self.btn_clear = QtWidgets.QPushButton("Clear list")
        self.btn_csv = QtWidgets.QPushButton("Save CSV…")
        head.addWidget(self.btn_clear)
        head.addWidget(self.btn_csv)
        lay.addLayout(head)
        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setColumnWidth(0, 220)
        self.table.setColumnWidth(1, 130)
        lay.addWidget(self.table, 1)
        help_ = QtWidgets.QLabel(HELP)
        help_.setWordWrap(True)
        help_.setStyleSheet("color: gray;")
        lay.addWidget(help_)

        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self.stopRequested.emit)
        self.btn_find.clicked.connect(self._find)
        self.table.itemDoubleClicked.connect(lambda _it: self._find())
        self.table.itemSelectionChanged.connect(lambda: self.btn_find.setEnabled(
            self.finder is not None and self._current() is not None))
        self.btn_peak.clicked.connect(lambda: self.finder and self.finder.reset_peak())
        self.btn_resume.clicked.connect(lambda: self.finder and self.finder.resume())
        self.btn_clear.clicked.connect(self._clear)
        self.btn_csv.clicked.connect(self._save_csv)
        self.only_open.toggled.connect(lambda _on: self._fill())
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)

    def options(self) -> dict:
        ch = []
        for label, cb in self.band_boxes.items():
            if cb.isChecked():
                ch += BANDS[label]
        return {"channels": ch}

    def _start(self):
        o = self.options()
        if not o["channels"]:
            self.status.setText("Tick 2.4 GHz, 5 GHz or both.")
            return
        if self.settings is not None:
            self.settings.setValue("hotspots_5g", self.band_boxes[list(BANDS)[1]].isChecked())
        self.startRequested.emit(o)

    def attach(self, finder) -> None:
        self.finder = finder
        on = finder is not None
        self.btn_start.setEnabled(not on)
        self.btn_stop.setEnabled(on)
        if on:
            self.timer.start(250)
            self.status.setText("Starting…")
        else:
            self.timer.stop()
            self.status.setText("Stopped.")
            self._meter(None)
        self.btn_find.setEnabled(on and self._current() is not None)

    def poll(self) -> None:
        if self.finder is not None:
            self.refresh(self.finder.snapshot())

    def refresh(self, snap: dict) -> None:
        st = html.escape(str(snap.get("status", "")))       # may hold a network name heard off the air
        if snap.get("sweeps"):
            st += f" · pass {snap['sweeps'] + 1}"
        for note in snap.get("notes") or []:
            st += f" · <span style='color:#c80'>{html.escape(str(note))}</span>"
        self.status.setText(st)
        self.rows = list(snap.get("hotspots") or [])
        self._fill()
        self._meter(snap.get("meter"))

    def _fill(self) -> None:
        now = time.time() if self.finder is None or self.finder.clock is None else self.finder.clock
        rows = [r for r in self.rows if r.get("open") or not self.only_open.isChecked()]
        n_open = sum(1 for r in self.rows if r.get("open"))
        self.count_lbl.setText(f"<b>Networks</b>: {len(self.rows)} heard, "
                               f"<span style='color:#2a2'><b>{n_open} open</b></span>")
        sel = self._current()
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            name = r.get("ssid") or "(hidden network)"
            sec = ("🔓 OPEN" if r.get("open") else
                   "🔒 " + r.get("security", "")) if r.get("security") != "Enhanced Open" else "🔐 Enhanced Open"
            ago = max(0, int(now - r.get("last", now)))
            vals = [QtWidgets.QTableWidgetItem(name), QtWidgets.QTableWidgetItem(sec),
                    _Num("" if r.get("rssi") is None else f"{r['rssi']:.1f}", r.get("rssi") or -200),
                    _Num(f"{r.get('rssi_max', -200):.1f}", r.get("rssi_max", -200)),
                    _Num(str(r.get("channel") or ""), r.get("channel") or 0),
                    QtWidgets.QTableWidgetItem(r.get("band", "")),
                    QtWidgets.QTableWidgetItem(r.get("vendor", "")),
                    QtWidgets.QTableWidgetItem(r["bssid"]),
                    _Num(f"{ago} s ago" if ago < 60 else f"{ago // 60} min ago", -ago)]
            if r.get("hidden"):
                f = vals[0].font()
                f.setItalic(True)
                vals[0].setFont(f)
            if r.get("open"):
                for c in (0, 1):
                    vals[c].setBackground(OPEN_BG)
                    vals[c].setForeground(QtGui.QColor("white"))
                    f = vals[c].font()
                    f.setBold(True)
                    vals[c].setFont(f)
            vals[0].setData(QtCore.Qt.UserRole, r["bssid"])
            for c, it in enumerate(vals):
                t.setItem(i, c, it)
        t.setSortingEnabled(True)
        if sel is not None:
            for i in range(t.rowCount()):
                if t.item(i, 0).data(QtCore.Qt.UserRole) == sel["bssid"]:
                    t.selectRow(i)
                    break

    def _current(self) -> dict | None:
        r = self.table.currentRow()
        if r < 0 or not self.table.selectionModel().hasSelection() or self.table.item(r, 0) is None:
            return None
        b = self.table.item(r, 0).data(QtCore.Qt.UserRole)
        return next((x for x in self.rows if x["bssid"] == b), None)

    def _find(self):
        r = self._current()
        if r is not None and self.finder is not None:
            self.finder.track(r["bssid"], r.get("channel"))
            self.meter_lbl.setText(f"Finding “{r.get('ssid') or r['bssid']}”…")

    def _meter(self, m: dict | None) -> None:
        on = m is not None
        self.btn_peak.setEnabled(on)
        self.btn_resume.setEnabled(on)
        if not on:
            self.meter.setValue(0)
            if self.finder is None:
                self.meter_lbl.setText("Pick a network and press 🎯 Find.")
            return
        lvl, peak = m.get("level", -200.0), m.get("peak", -200.0)
        self.meter.setValue(int(max(0.0, min(60.0, lvl - m.get("floor", -90.0))) * 10))
        mac = (m.get("target") or {}).get("mac", "")
        a = next((x for x in self.rows if x["bssid"] == mac), {})
        what = a.get("ssid") or mac
        if lvl <= -199:
            self.meter_lbl.setText(f"{what}: not heard yet")
            return
        extra = ""
        if m.get("heard_s_ago") is not None and m["heard_s_ago"] > 2:
            extra = f" (last heard {m['heard_s_ago']:.0f} s ago)"
        self.meter_lbl.setText(f"{what}: {lvl:.1f} dB (peak {peak:.1f}){extra}")

    def _clear(self):
        if self.finder is not None:
            self.finder.hotspots.clear()
        self.rows = []
        self._fill()

    def _save_csv(self):
        docs = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation) or os.path.expanduser("~")
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save hotspot list", os.path.join(docs, "wifi_hotspots.csv"),
                                                     "CSV (*.csv)")
        if p:
            try:
                n = H.save_csv(self.rows, p)
            except OSError as e:
                QtWidgets.QMessageBox.warning(self, "Save CSV", f"Couldn't save (is the file open in Excel?):\n{e}")
                return
            self.status.setText(html.escape(f"Saved {n} networks to {p}"))
