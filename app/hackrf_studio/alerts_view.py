"""Alerts tab: what to be told about (drones, watched planes and ships, emergencies, low planes,
FPV video), and a log of what happened. The rules live in alerts.py; the app feeds `check()`
with its trackers about once a second and turns `notify` into a tray pop-up and a sound."""
from __future__ import annotations

import csv
import datetime as _dt

from PySide6 import QtCore, QtGui, QtWidgets

from .alerts import Alert, AlertEngine, AlertRules, WatchEntry, parse_watchlist, summarise

INTRO = ("Get told when something you care about shows up: a drone, a plane or ship on your watchlist, "
         "a plane in trouble, or a live FPV video feed. Alerts come from the receivers that are running: "
         "Remote ID (Drones tab), aircraft and ships (Map tab) and FPV auto-scan (FPV video tab).")
PLANE_HINT = ("Callsigns (as shown on the Map tab, e.g. <b>AAL123</b> or <b>N123AB</b>) or ICAO codes "
              "(the plane's 6-character hex address, e.g. <b>A1B2C3</b>). <b>*</b> matches anything and "
              "<b>?</b> one character: <b>N123*</b> matches N123AB, <b>AAL*</b> every American Airlines flight. "
              "Double-click a cell to edit it.")
SHIP_HINT = ("The ship's 9-digit MMSI, its name or its call sign. <b>*</b> matches anything and <b>?</b> one "
             "character: <b>235*</b> matches British-flagged ships, <b>*EXPRESS*</b> any ship with EXPRESS in "
             "its name. Double-click a cell to edit it.")
SEVERITY_COLORS = {"critical": "#ef5350", "warning": "#ffb74d"}
MAX_LOG = 500


def _setting_bool(v, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _when(t: float) -> str:
    d = _dt.datetime.fromtimestamp(t)
    return d.strftime("%H:%M:%S") if d.date() == _dt.date.today() else d.strftime("%d %b %H:%M:%S")


class WatchlistEditor(QtWidgets.QWidget):
    """A two-column list (pattern, note) with Add / Remove / Import."""
    changed = QtCore.Signal()

    def __init__(self, first_col: str, hint: str, add_tip: str, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        lbl = QtWidgets.QLabel(hint)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: gray")
        v.addWidget(lbl)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([first_col, "Note (optional)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked
                                   | QtWidgets.QAbstractItemView.EditKeyPressed
                                   | QtWidgets.QAbstractItemView.AnyKeyPressed)
        self.table.itemChanged.connect(lambda _it: self.changed.emit())
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add")
        add.setToolTip(add_tip)
        add.clicked.connect(self.add_row)
        rem = QtWidgets.QPushButton("Remove")
        rem.setToolTip("Remove the selected rows from the list")
        rem.clicked.connect(self.remove_selected)
        imp = QtWidgets.QPushButton("Import list…")
        imp.setToolTip("Add entries from a text or CSV file: one per line, optionally followed by a comma "
                       "and a note. A header row and lines starting with # are skipped.")
        imp.clicked.connect(self._import_dialog)
        for b in (add, rem, imp):
            row.addWidget(b)
        row.addStretch(1)
        self.count = QtWidgets.QLabel("")
        self.count.setStyleSheet("color: gray")
        row.addWidget(self.count)
        v.addLayout(row)
        self.changed.connect(self._update_count)

    def entries(self) -> list[WatchEntry]:
        out = []
        for r in range(self.table.rowCount()):
            p, n = self.table.item(r, 0), self.table.item(r, 1)
            pat = p.text().strip() if p else ""
            if pat:
                out.append(WatchEntry(pat, n.text().strip() if n else ""))
        return out

    def set_entries(self, entries: list[WatchEntry]) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for e in entries:
            self._append(e.pattern, e.note)
        self.table.blockSignals(False)
        self._update_count()

    def _append(self, pattern: str, note: str) -> int:
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(pattern))
        self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(note))
        return r

    def add_entries(self, entries: list[WatchEntry]) -> int:
        """Append entries that are not on the list yet; returns how many were added."""
        have = {e.pattern.upper() for e in self.entries()}
        new = [e for e in entries if e.pattern.upper() not in have]
        if new:
            self.table.blockSignals(True)
            for e in new:
                self._append(e.pattern, e.note)
            self.table.blockSignals(False)
            self.changed.emit()
        return len(new)

    def add_row(self) -> None:
        self.table.blockSignals(True)
        r = self._append("", "")
        self.table.blockSignals(False)
        self.table.setCurrentCell(r, 0)
        self.table.editItem(self.table.item(r, 0))

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.currentRow() >= 0:
            rows = [self.table.currentRow()]
        for r in rows:
            self.table.removeRow(r)
        if rows:
            self.changed.emit()

    def import_file(self, path: str) -> int:
        with open(path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:              # saved by Excel / Notepad in the Windows code page
            text = raw.decode("cp1252", errors="replace")
        return self.add_entries(parse_watchlist(text))

    def _import_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import list", "",
                                                        "Text or CSV files (*.txt *.csv *.tsv);;All files (*)")
        if not path:
            return
        try:
            n = self.import_file(path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Import list", f"Could not read the file:\n{e}")
            return
        self.count.setText(f"Imported {n} new entr{'y' if n == 1 else 'ies'}")

    def _update_count(self) -> None:
        n = len(self.entries())
        self.count.setText(f"{n} entr{'y' if n == 1 else 'ies'}" if n else "The list is empty")


class AlertsView(QtWidgets.QWidget):
    showOnMap = QtCore.Signal(float, float)    # an alert with a position was double-clicked
    notify = QtCore.Signal(object)             # Alert: one per batch (several at once are folded into one)
    unreadChanged = QtCore.Signal(int)

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.engine = AlertEngine(AlertRules.from_json(settings.value("alert_rules", "")))
        self.unread = 0
        self.last_error = ""
        self._loading = True

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        v.addWidget(intro)

        bar = QtWidgets.QHBoxLayout()
        self.popup_check = QtWidgets.QCheckBox("Pop-up notification")
        self.popup_check.setToolTip("Show a notification in the corner of the screen for each alert, "
                                    "even when HackRF Studio is in the background")
        self.popup_check.setChecked(_setting_bool(settings.value("alert_popup"), True))
        self.popup_check.toggled.connect(lambda on: self.settings.setValue("alert_popup", on))
        self.sound_check = QtWidgets.QCheckBox("Sound")
        self.sound_check.setToolTip("Play the system alert sound for each alert")
        self.sound_check.setChecked(_setting_bool(settings.value("alert_sound"), True))
        self.sound_check.toggled.connect(lambda on: self.settings.setValue("alert_sound", on))
        test = QtWidgets.QPushButton("🔔 Test alert")
        test.setToolTip("Make a test alert, to check the pop-up and the sound")
        test.clicked.connect(self.test_alert)
        bar.addWidget(self.popup_check)
        bar.addWidget(self.sound_check)
        bar.addWidget(test)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("No alerts yet")
        bar.addWidget(self.stat)
        v.addLayout(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        v.addWidget(split, 1)

        # ---- log --------------------------------------------------------------------
        logw = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(logw)
        lv.setContentsMargins(0, 0, 0, 0)
        lbar = QtWidgets.QHBoxLayout()
        lbar.addWidget(QtWidgets.QLabel("Alert log, newest first (double-click one to show it on the map):"))
        lbar.addStretch(1)
        save = QtWidgets.QPushButton("Save log…")
        save.setToolTip("Save the alert log as a CSV file (opens in Excel)")
        save.clicked.connect(self._save_log_dialog)
        clear = QtWidgets.QPushButton("Clear log")
        clear.setToolTip("Empty the log. Things already alerted on stay quiet until they leave and come back.")
        clear.clicked.connect(self.clear_log)
        lbar.addWidget(save)
        lbar.addWidget(clear)
        lv.addLayout(lbar)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Time", "What", "Details"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.Interactive)
        hh.setStretchLastSection(True)
        self.table.setColumnWidth(1, 300)
        self.table.cellDoubleClicked.connect(self._row_activated)
        lv.addWidget(self.table, 1)
        split.addWidget(logw)

        # ---- rules ------------------------------------------------------------------
        self.rule_tabs = QtWidgets.QTabWidget()
        split.addWidget(self.rule_tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        rw = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(rw)
        g.setColumnStretch(4, 1)
        r = self.engine.rules

        def spin(lo, hi, val, suffix, decimals=0, step=1.0, tip=""):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(decimals)
            s.setSingleStep(step)
            s.setSuffix(suffix)
            s.setValue(val)
            s.setKeyboardTracking(False)
            s.setToolTip(tip)
            s.valueChanged.connect(self._rules_changed)
            return s

        def check(text, on, tip):
            c = QtWidgets.QCheckBox(text)
            c.setChecked(on)
            c.setToolTip(tip)
            c.toggled.connect(self._rules_changed)
            return c

        row = 0
        self.new_drone_check = check("A drone shows up (Remote ID)", r.new_drone,
                                     "Any drone heard broadcasting Remote ID, once per drone each time it appears")
        g.addWidget(self.new_drone_check, row, 0, 1, 5)
        row += 1
        self.drone_near_check = check("A drone comes within", r.drone_near,
                                      "A drone whose broadcast position is this close to home")
        self.drone_near_m = spin(10, 100000, r.drone_near_m, " m", step=50,
                                 tip="Distance from home, in metres")
        g.addWidget(self.drone_near_check, row, 0)
        g.addWidget(self.drone_near_m, row, 1)
        g.addWidget(QtWidgets.QLabel("of home"), row, 2)
        row += 1
        self.plane_watch_check = check("A plane on my watchlist shows up", r.plane_watch,
                                       "Planes listed on the \"Planes to watch\" tab, by callsign or ICAO code")
        g.addWidget(self.plane_watch_check, row, 0, 1, 5)
        row += 1
        self.squawk_check = check("A plane squawks an emergency code", r.squawk,
                                  "7500 = hijack, 7600 = radio failure, 7700 = general emergency. "
                                  "Needs an aircraft decoder that reports squawk codes.")
        g.addWidget(self.squawk_check, row, 0, 1, 5)
        row += 1
        self.low_plane_check = check("A plane is within", r.low_plane,
                                     "Any plane this close to home and this low (handy near an airfield, or "
                                     "for helicopters and low fly-overs)")
        self.low_plane_km = spin(0.1, 500, r.low_plane_km, " km", decimals=1, step=0.5,
                                 tip="Distance from home, in kilometres")
        self.low_plane_ft = spin(100, 60000, r.low_plane_ft, " ft", step=500,
                                 tip="Altitude in feet (as the plane reports it, above sea level)")
        g.addWidget(self.low_plane_check, row, 0)
        g.addWidget(self.low_plane_km, row, 1)
        g.addWidget(QtWidgets.QLabel("of home and below"), row, 2)
        g.addWidget(self.low_plane_ft, row, 3)
        row += 1
        self.ship_watch_check = check("A ship on my watchlist shows up", r.ship_watch,
                                      "Ships listed on the \"Ships to watch\" tab, by MMSI, name or call sign")
        g.addWidget(self.ship_watch_check, row, 0, 1, 5)
        row += 1
        self.fpv_check = check("FPV auto-scan finds a live video feed", r.fpv,
                               "When auto-scan on the FPV video tab locks onto a live analog video picture")
        g.addWidget(self.fpv_check, row, 0, 1, 5)
        row += 1
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)
        g.addWidget(line, row, 0, 1, 5)
        row += 1
        g.addWidget(QtWidgets.QLabel("Alert again for the same thing after it has been gone for"), row, 0, 1, 2)
        self.realert_min = spin(1, 1440, r.realert_min, " min", step=5,
                                tip="A drone, plane or ship alerts once. It alerts again only after it has "
                                    "been out of range (or out of the zone) for this long.")
        g.addWidget(self.realert_min, row, 2)
        row += 1
        hint = QtWidgets.QLabel("Home is the location you set on the Map tab; the distance rules wait until "
                                "it is set. Planes and ships are matched against the lists on the next tabs.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        g.addWidget(hint, row, 0, 1, 5)
        row += 1
        g.setRowStretch(row, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(rw)
        self.rule_tabs.addTab(scroll, "What to alert on")

        self.planes_edit = WatchlistEditor("Callsign or ICAO code", PLANE_HINT,
                                           "Add a plane: type its callsign or ICAO code, then a note if you like")
        self.planes_edit.set_entries(r.planes)
        self.planes_edit.changed.connect(self._rules_changed)
        self.rule_tabs.addTab(self.planes_edit, "✈ Planes to watch")
        self.ships_edit = WatchlistEditor("MMSI, name or call sign", SHIP_HINT,
                                          "Add a ship: type its MMSI or name, then a note if you like")
        self.ships_edit.set_entries(r.ships)
        self.ships_edit.changed.connect(self._rules_changed)
        self.rule_tabs.addTab(self.ships_edit, "🚢 Ships to watch")
        split.setSizes([700, 500])
        self._loading = False

    # ---- rules ----------------------------------------------------------------------
    def rules_from_widgets(self) -> AlertRules:
        return AlertRules(
            new_drone=self.new_drone_check.isChecked(),
            drone_near=self.drone_near_check.isChecked(), drone_near_m=self.drone_near_m.value(),
            plane_watch=self.plane_watch_check.isChecked(), planes=self.planes_edit.entries(),
            squawk=self.squawk_check.isChecked(),
            low_plane=self.low_plane_check.isChecked(), low_plane_km=self.low_plane_km.value(),
            low_plane_ft=self.low_plane_ft.value(),
            ship_watch=self.ship_watch_check.isChecked(), ships=self.ships_edit.entries(),
            fpv=self.fpv_check.isChecked(), realert_min=self.realert_min.value())

    def _rules_changed(self, *_):
        if self._loading:
            return
        self.engine.rules = self.rules_from_widgets()
        self.settings.setValue("alert_rules", self.engine.rules.to_json())

    def set_rules(self, rules: AlertRules) -> None:
        """Put rules into the editor (and the engine), e.g. after restoring defaults."""
        self._loading = True
        try:
            for w, val in ((self.new_drone_check, rules.new_drone), (self.drone_near_check, rules.drone_near),
                           (self.plane_watch_check, rules.plane_watch), (self.squawk_check, rules.squawk),
                           (self.low_plane_check, rules.low_plane), (self.ship_watch_check, rules.ship_watch),
                           (self.fpv_check, rules.fpv)):
                w.setChecked(val)
            for w, val in ((self.drone_near_m, rules.drone_near_m), (self.low_plane_km, rules.low_plane_km),
                           (self.low_plane_ft, rules.low_plane_ft), (self.realert_min, rules.realert_min)):
                w.setValue(val)
            self.planes_edit.set_entries(rules.planes)
            self.ships_edit.set_entries(rules.ships)
        finally:
            self._loading = False
        self._rules_changed()

    # ---- notifications --------------------------------------------------------------
    def popup_enabled(self) -> bool:
        return self.popup_check.isChecked()

    def sound_enabled(self) -> bool:
        return self.sound_check.isChecked()

    @staticmethod
    def tray_icon(alert: Alert):
        """The QSystemTrayIcon message icon that suits the alert's severity."""
        icons = QtWidgets.QSystemTrayIcon.MessageIcon
        return {"critical": icons.Critical, "warning": icons.Warning}.get(alert.severity, icons.Information)

    @staticmethod
    def play_sound() -> None:
        QtWidgets.QApplication.beep()        # the Windows "default beep" sound

    # ---- log ------------------------------------------------------------------------
    def check(self, **kw) -> list[Alert]:
        """engine.check(**kw) + add_alerts(); a failing rule never takes the GUI timer down."""
        try:
            alerts = self.engine.check(**kw)
        except Exception as e:  # noqa: BLE001 - keep the app running, show what went wrong
            if str(e) != self.last_error:
                self.last_error = str(e)
                self.stat.setText(f"Alert check failed: {e}")
            return []
        self.add_alerts(alerts)
        return alerts

    def test_alert(self) -> None:
        self.add_alerts([self.engine.test_alert()])

    def _looking(self) -> bool:
        return self.isVisible() and self.window().isActiveWindow()

    def add_alerts(self, alerts) -> None:
        alerts = [a for a in (alerts or []) if a is not None]
        if not alerts:
            return
        self.table.setUpdatesEnabled(False)
        for a in reversed(alerts):            # the first of a batch ends up on top
            self.table.insertRow(0)
            color = SEVERITY_COLORS.get(a.severity)
            cells = [_when(a.time), f"{a.icon} {a.title}", a.detail]
            tip = a.title + (f"\n{a.detail}" if a.detail else "") + (
                "\nDouble-click to show it on the map." if a.pos else "")
            for c, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                it.setToolTip(tip)
                if c == 0:
                    it.setData(QtCore.Qt.UserRole, a)
                    it.setToolTip(_dt.datetime.fromtimestamp(a.time).strftime("%Y-%m-%d %H:%M:%S"))
                if color and c == 1:
                    it.setForeground(QtGui.QColor(color))
                self.table.setItem(0, c, it)
        while self.table.rowCount() > MAX_LOG:
            self.table.removeRow(self.table.rowCount() - 1)
        self.table.setUpdatesEnabled(True)
        n = self.table.rowCount()
        self.stat.setText(f"{n} alert{'' if n == 1 else 's'} in the log, latest at {_when(alerts[0].time)}")
        if not self._looking():
            self.unread += len(alerts)
            self.unreadChanged.emit(self.unread)
        self.notify.emit(summarise(alerts) if len(alerts) > 1 else alerts[0])

    def alerts(self) -> list[Alert]:
        """The log, newest first."""
        out = []
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            a = it.data(QtCore.Qt.UserRole) if it else None
            if isinstance(a, Alert):
                out.append(a)
        return out

    def mark_read(self) -> None:
        if self.unread:
            self.unread = 0
            self.unreadChanged.emit(0)

    def clear_log(self) -> None:
        self.table.setRowCount(0)
        self.stat.setText("Log cleared")
        self.mark_read()

    def save_log(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Date and time", "What", "Alert", "Details", "Severity", "Latitude", "Longitude"])
            for a in self.alerts():
                w.writerow([_dt.datetime.fromtimestamp(a.time).strftime("%Y-%m-%d %H:%M:%S"), a.what, a.title,
                            a.detail, a.severity, "" if a.pos is None else f"{a.pos[0]:.6f}",
                            "" if a.pos is None else f"{a.pos[1]:.6f}"])

    def _save_log_dialog(self) -> None:
        name = f"alerts_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save alert log", name, "CSV files (*.csv)")
        if not path:
            return
        try:
            self.save_log(path)
            self.stat.setText(f"Saved {path}")
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Save log", f"Could not save the log:\n{e}")

    def _row_activated(self, row: int, _col: int) -> None:
        it = self.table.item(row, 0)
        a = it.data(QtCore.Qt.UserRole) if it else None
        if isinstance(a, Alert) and a.pos is not None:
            self.showOnMap.emit(float(a.pos[0]), float(a.pos[1]))

    # ---- read state follows what the user can see ----------------------------------------
    def showEvent(self, e):
        super().showEvent(e)
        if self.window().isActiveWindow():
            self.mark_read()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QtCore.QEvent.ActivationChange and self._looking():
            self.mark_read()

