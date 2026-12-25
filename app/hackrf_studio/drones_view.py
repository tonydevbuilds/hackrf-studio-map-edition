"""Drones tab: the Remote ID receiver (drones and pilots on the map) and the
drone signal finder."""
from __future__ import annotations

import datetime as _dt
import html

from PySide6 import QtCore, QtGui, QtWidgets

from .aircraft_view import DRONE_COLUMNS, DRONE_KEYS, AircraftView
from .drones import AUTO, AUTO_LABEL, PLANS
from .finder_view import FinderView

INTRO = ("<b>Remote ID</b>: since March 2024 drones flying in the US must broadcast their serial number, "
         "position, height, speed and the pilot's (or take-off) position over Bluetooth and Wi-Fi. "
         "This receiver picks those broadcasts up (typically a few hundred metres, up to about a mile with a "
         "good antenna) and puts drones and pilots on the map. DJI drones send it as Wi-Fi beacons, most "
         "add-on modules use Bluetooth.")


class DronesView(QtWidgets.QWidget):
    startRequested = QtCore.Signal(str)        # plan key
    stopRequested = QtCore.Signal()
    planChanged = QtCore.Signal(str)
    showOnMapRequested = QtCore.Signal(str)    # drone id ("" = just open the map)

    def __init__(self, tracker, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.tracker = tracker
        self.settings = settings
        self.running = False
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.tabs = QtWidgets.QTabWidget()
        v.addWidget(self.tabs)

        # ---- Remote ID ------------------------------------------------------------
        rid = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(rid)
        rv.setContentsMargins(4, 4, 4, 4)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        rv.addWidget(intro)
        bar = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("🛸 Start Remote ID receiver")
        self.run_btn.setCheckable(True)
        self.run_btn.toggled.connect(self._toggled)
        bar.addWidget(self.run_btn)
        bar.addWidget(QtWidgets.QLabel("Listen on"))
        self.plan = QtWidgets.QComboBox()
        self.plan.addItem(AUTO_LABEL, AUTO)
        for key, (label, _kind, _f) in PLANS.items():
            self.plan.addItem(label, key)
        i = self.plan.findData(str(settings.value("rid_plan", AUTO)))
        self.plan.setCurrentIndex(max(0, i))
        self.plan.currentIndexChanged.connect(self._plan_changed)
        bar.addWidget(self.plan)
        map_btn = QtWidgets.QPushButton("🗺 Show map")
        map_btn.clicked.connect(lambda: self.showOnMapRequested.emit(self._selected_id() or ""))
        bar.addWidget(map_btn)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self._clear)
        bar.addWidget(clear)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        rv.addLayout(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = AircraftView._make_table(DRONE_COLUMNS)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.showOnMapRequested.emit(self._id_at(r) or ""))
        self.table.setToolTip("Double-click a drone to show it on the map.")
        split.addWidget(self.table)
        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(2000)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.log.setPlaceholderText("Remote ID messages appear here as they are heard.")
        split.addWidget(self.log)
        split.setSizes([300, 200])
        rv.addWidget(split, 1)
        self.tabs.addTab(rid, "🛸 Remote ID (drones and pilots)")

        # ---- signal finder ---------------------------------------------------------
        self.finder = FinderView(settings)
        self.tabs.addTab(self.finder, "📡 Signal finder")

    # ------------------------------------------------------------------------------
    def plan_key(self) -> str:
        return self.plan.currentData()

    def select_plan(self, key: str):
        i = self.plan.findData(key)
        if i >= 0:
            self.plan.setCurrentIndex(i)

    def _plan_changed(self, _i):
        self.settings.setValue("rid_plan", self.plan_key())
        if self.running:
            self.planChanged.emit(self.plan_key())

    def _toggled(self, on: bool):
        if on:
            self.startRequested.emit(self.plan_key())
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.running = on
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(on)
        self.run_btn.setText("■ Stop Remote ID receiver" if on else "🛸 Start Remote ID receiver")
        self.run_btn.blockSignals(False)
        if not on:
            self.stat.setText(self.stat.text().split(" | ")[0] if self.stat.text() else "")

    def _clear(self):
        self.tracker.clear()
        self.table.setRowCount(0)
        self.log.clear()

    def _id_at(self, r: int) -> str | None:
        it = self.table.item(r, 0)
        return it.text() if it else None

    def _selected_id(self) -> str | None:
        return self._id_at(self.table.currentRow())

    def refresh(self, status: dict | None, events: list):
        rows = self.tracker.snapshot()
        AircraftView._fill(self.table, DRONE_KEYS, rows, numeric_from=3, text_cols={7, 8})
        for t, _kind, text, _kw in events:
            ts = _dt.datetime.fromtimestamp(t).strftime("%H:%M:%S")
            self.log.append(f"<span style='color:#9e9e9e'>{ts}</span> "
                            f"<span style='color:#ffab91'>{html.escape(text)}</span>")
        parts = [f"{len(rows)} drone{'' if len(rows) == 1 else 's'}" if rows else "No drones yet"]
        if status:
            if status.get("listening"):
                parts.append(f"listening: {status['listening']}")
            parts.append(f"Bluetooth adverts {status['ble_packets']} (Remote ID {status['ble_rid']})")
            parts.append(f"Wi-Fi frames {status['wifi_frames']} (Remote ID {status['wifi_rid']})")
            if status.get("missing"):
                parts.append("missing: " + ", ".join(status["missing"]))
        self.stat.setText(" | ".join(parts))
