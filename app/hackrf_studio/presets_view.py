"""Frequency list: a searchable tree of built-in channels plus the user's own list.

Right-click an entry for actions (listen, scan, record, save, copy, look up).
"""
from __future__ import annotations

import csv
import json
import os
import urllib.parse

from PySide6 import QtCore, QtGui, QtWidgets

from .catalog import DECODER_TEXT, TAB_MODES, Preset, load_builtin
from .dsp import MODES

MY_GROUP = "My frequencies"
SHORT_TOOL = {"RDS": "RDS", "TONES": "Tones", "CW": "Morse", "APRS": "APRS", "SAME": "SAME",
              "ADSB": "Map", "AIS": "Map", "FPV": "Video", "RID": "Map",
              "SENSOR": "Sensors", "METER": "Meters", "SONDE": "Balloons", "ACARS": "ACARS", "LORA": "LoRa", "WXSAT": "Satellite", "EOT": "EOT", "RAIL": "Rail rec", "PTC": "Activity", "TOLL": "Activity", "FOB": "Activity", "TRUNK": "Trunking", "CAM": "Cameras"}

__all__ = ["Preset", "PresetsView", "MY_GROUP", "read_table", "user_database_path", "shipped_database"]


# modes besides the demodulators: spectrum-only, and the ones that start a receiver or a tab
SPECIAL_MODES = ("VIEW",) + TAB_MODES
DATABASE_NAME = "HackRF_Frequency_Database.xlsx"


def shipped_database() -> str | None:
    """The database that comes with the app (next to the .exe, or in the source folder)."""
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(os.path.dirname(sys.executable), DATABASE_NAME),
             os.path.join(os.path.dirname(here), DATABASE_NAME),
             os.path.join(here, DATABASE_NAME)]
    return next((c for c in cands if os.path.isfile(c)), None)


def user_database_path(create: bool = False) -> str | None:
    """Your own copy in Documents\\HackRF Studio (app updates replace the app folder, not this).
    With create=True it is copied from the shipped database when missing."""
    path = os.path.join(_documents(), "HackRF Studio", DATABASE_NAME)
    if os.path.isfile(path):
        return path
    if not create:
        return None
    src = shipped_database()
    if src is None:
        return None
    import shutil
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(src, path)
    return path


def _documents() -> str:
    return QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation) or os.path.expanduser("~")


def user_file() -> str:
    d = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.AppDataLocation)
    from . import edition
    if os.path.basename(d) == edition.APP_NAME:
        d = os.path.join(os.path.dirname(d), "HackRF Studio")     # all editions share the list, 0.x too
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "my_frequencies.json")


def load_user() -> list[Preset]:
    try:
        with open(user_file(), encoding="utf-8") as f:
            return [Preset.from_json(d, user=True) for d in json.load(f)]
    except (OSError, ValueError, TypeError):
        return []


def save_user(items: list[Preset]) -> None:
    """Written to a temporary file first, so a crash or full disk can't leave half a list."""
    path = user_file()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([p.to_json() for p in items], f, indent=1)
    os.replace(tmp, path)


def mhz_text(hz: float) -> str:
    return f"{hz / 1e6:.4f}".rstrip("0").rstrip(".")


def _num(x) -> float | None:
    try:
        return float(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def read_table(path: str) -> list[Preset]:
    """Frequencies from a CSV or Excel sheet with columns like Frequency (MHz), Mode, Name, Notes."""
    rows: list[list] = []
    if path.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:                       # read-only workbooks keep the file open (and locked on Windows) until closed
            ws = wb[wb.sheetnames[0]] if "Frequencies" not in wb.sheetnames else wb["Frequencies"]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
    else:
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
        except UnicodeDecodeError:          # Excel on Windows saves "CSV" in the ANSI code page
            with open(path, newline="", encoding="cp1252", errors="replace") as f:
                rows = list(csv.reader(f))
    head = None
    for i, r in enumerate(rows[:20]):
        low = [str(c or "").lower() for c in r]
        if any("freq" in c for c in low) and any("name" in c for c in low):
            head = i
            break
    if head is None:
        raise ValueError("Couldn't find a header row with 'Frequency' and 'Name' columns.")
    low = [str(c or "").lower() for c in rows[head]]

    def col(*words):
        for w in words:
            for j, c in enumerate(low):
                if w in c:
                    return j
        return None
    cf, cn, cm = col("frequency (mhz)", "freq"), col("name"), col("mode")
    cnote, cbw = col("note"), col("bandwidth", "bw")
    cto, cstep = col("range end"), col("scan step")
    out = []
    for r in rows[head + 1:]:
        if cf is None or cf >= len(r):
            continue
        f = _num(r[cf])
        if f is None or f <= 0:
            continue
        hz = f * 1e6 if f < 7000 else f          # MHz, or already Hz
        mode = str(r[cm]).strip().upper() if cm is not None and cm < len(r) and r[cm] else "NFM"
        if mode not in MODES and mode not in SPECIAL_MODES:
            mode = "NFM"
        name = str(r[cn]).strip() if cn is not None and cn < len(r) and r[cn] else mhz_text(hz)
        note = str(r[cnote]).strip() if cnote is not None and cnote < len(r) and r[cnote] else ""
        bw = _num(r[cbw]) if cbw is not None and cbw < len(r) else None
        if bw is not None and bw < 1000:
            bw *= 1e3                             # given in kHz
        to = _num(r[cto]) if cto is not None and cto < len(r) else None
        step = _num(r[cstep]) if cstep is not None and cstep < len(r) else None
        rng = {}
        if to and step and to * 1e6 > hz:
            rng = {"to": to * 1e6, "step": step * 1e3}      # MHz and kHz, as in the database
        out.append(Preset(hz, mode, name, note, bw=bw or None, user=True, **rng))
    return out


class PresetsView(QtWidgets.QWidget):
    presetActivated = QtCore.Signal(object)       # Preset: listen to it
    addRequested = QtCore.Signal()                # MainWindow fills in current freq/mode
    scanGroupRequested = QtCore.Signal(str)       # scan a whole category
    scanPresetRequested = QtCore.Signal(object)   # scan one range entry
    recordRequested = QtCore.Signal(object, str)  # Preset, "audio" or "iq"
    surveyRequested = QtCore.Signal(float, float)  # Hz range for the band survey

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search (name, MHz, mode, decoder)…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        v.addWidget(self.search)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Name", "MHz", "Mode", "Tools"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.itemActivated.connect(self._activated)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for c in (1, 2, 3):
            hdr.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setStretchLastSection(False)
        v.addWidget(self.tree)

        hint = QtWidgets.QLabel("Double-click to listen. Right-click for more.")
        hint.setStyleSheet("color: gray")
        v.addWidget(hint)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("＋ Save current")
        add.setToolTip("Save the frequency you're listening to under 'My frequencies'")
        add.clicked.connect(self.addRequested.emit)
        more = QtWidgets.QPushButton("My list ▾")
        m = QtWidgets.QMenu(more)
        m.addAction("Import from Excel or CSV…", self._import)
        m.addAction("Export to Excel or CSV…", self._export)
        more.setMenu(m)
        row.addWidget(add)
        row.addWidget(more)
        v.addLayout(row)

        self.builtin = load_builtin()
        self.user = load_user()
        self._populate()

    # ------------------------------------------------------------------ data
    def groups(self) -> list[tuple[str, list[Preset]]]:
        return [(MY_GROUP, self.user)] + [(name, items) for name, _note, items in self.builtin]

    def all_presets(self) -> list[Preset]:
        return list(self.user) + [p for _n, _t, items in self.builtin for p in items]

    # ------------------------------------------------------------------ tree
    def _populate(self):
        self.tree.clear()
        groups = [(MY_GROUP, "Your saved channels", self.user)] + self.builtin
        bold = self.tree.font()
        bold.setBold(True)
        for name, note, items in groups:
            top = QtWidgets.QTreeWidgetItem([f"{name} ({len(items)})", "", "", ""])
            top.setFont(0, bold)
            top.setToolTip(0, note)
            top.setData(0, QtCore.Qt.UserRole + 1, name)
            top.setFlags(top.flags() & ~QtCore.Qt.ItemIsSelectable)
            for p in items:
                mode = {"ADSB": "Map", "AIS": "Map", "VIEW": "View", "FPV": "Video", "RID": "Drones",
                        "GPS": "View"}.get(p.mode, SHORT_TOOL.get(p.mode, p.mode))
                freq = f"{mhz_text(p.freq)}–{mhz_text(p.to)}" if p.is_range else mhz_text(p.freq)
                tools = ", ".join(SHORT_TOOL[d] for d in p.decoders() if d in SHORT_TOOL)
                if p.is_range:
                    tools = "Scan" + (", " + tools if tools else "")
                it = QtWidgets.QTreeWidgetItem([p.name, freq, mode, tools])
                it.setData(0, QtCore.Qt.UserRole, p)
                tip = p.note or ""
                if p.mode == "VIEW":
                    tip = (tip + "\n" if tip else "") + "Spectrum/waterfall only (no audio)."
                if p.is_range:
                    tip = (tip + "\n" if tip else "") + f"Range: double-click to scan it ({len(p.channels())} steps)."
                if p.ext:
                    tip = (tip + "\n" if tip else "") + f"Decode it with: {p.ext}"
                it.setToolTip(0, tip)
                it.setToolTip(3, p.tool_text())
                it.setTextAlignment(1, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                top.addChild(it)
            self.tree.addTopLevelItem(top)
            if name == MY_GROUP and items:
                top.setExpanded(True)
        self._filter(self.search.text())

    def _filter(self, text: str):
        t = text.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            any_vis = False
            for j in range(top.childCount()):
                c = top.child(j)
                hay = " ".join([c.text(0), c.text(1), c.text(2), c.text(3), top.text(0)]).lower()
                vis = not t or t in hay
                c.setHidden(not vis)
                any_vis |= vis
            top.setHidden(not any_vis and bool(t))
            if t:
                top.setExpanded(any_vis)

    def _activated(self, item, _col):
        p = item.data(0, QtCore.Qt.UserRole)
        if isinstance(p, Preset):
            if p.is_range:
                self.scanPresetRequested.emit(p)
            else:
                self.presetActivated.emit(p)

    # ------------------------------------------------------------------ menu
    def _menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None:
            return
        m = QtWidgets.QMenu(self)
        p = item.data(0, QtCore.Qt.UserRole)
        group = item.data(0, QtCore.Qt.UserRole + 1)
        if not isinstance(p, Preset):
            if group:
                n = item.childCount()
                a = m.addAction(f"Scan all of “{group}”", lambda: self.scanGroupRequested.emit(group))
                a.setEnabled(n > 0)
                m.exec(self.tree.viewport().mapToGlobal(pos))
            return
        parent_group = item.parent().data(0, QtCore.Qt.UserRole + 1) if item.parent() else None
        if p.is_range:
            m.addAction(f"Scan this range ({len(p.channels())} steps)", lambda: self.scanPresetRequested.emit(p))
            m.addAction(f"Listen at {mhz_text(p.freq)} MHz", lambda: self.presetActivated.emit(
                Preset(p.freq, p.mode, p.name, p.note, p.bw, p.rate, dec=p.dec, category=p.category)))
        else:
            m.addAction("Listen", lambda: self.presetActivated.emit(p))
        if parent_group:
            m.addAction(f"Scan all of “{parent_group}”", lambda: self.scanGroupRequested.emit(parent_group))
        if p.mode in MODES:
            m.addSeparator()
            m.addAction("Record audio here", lambda: self.recordRequested.emit(p, "audio"))
            m.addAction("Record raw IQ here", lambda: self.recordRequested.emit(p, "iq"))
        m.addSeparator()
        if p.user:
            m.addAction("Rename…", lambda: self._rename(p))
            m.addAction("Remove from My frequencies", lambda: self._remove(p))
        else:
            m.addAction("Add to My frequencies", lambda: self.add_user(Preset(
                p.freq, p.mode, p.name, p.note, p.bw, p.rate, to=p.to, step=p.step, dec=p.dec)))
        m.addAction("Copy frequency", lambda: QtWidgets.QApplication.clipboard().setText(mhz_text(p.freq)))
        m.addAction("Copy details", lambda: QtWidgets.QApplication.clipboard().setText(self._details(p)))
        m.addSeparator()
        lo = p.freq
        hi = p.to if p.is_range else p.freq
        m.addAction("Show the band around it in Band survey", lambda: self.surveyRequested.emit(
            max(1e6, lo - 10e6), min(6000e6, hi + 10e6)))
        m.addAction("Look it up on the Signal Identification Wiki", lambda: self._lookup(p))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def _details(self, p: Preset) -> str:
        f = f"{mhz_text(p.freq)}–{mhz_text(p.to)} MHz" if p.is_range else f"{mhz_text(p.freq)} MHz"
        bits = [p.name, f, p.mode]
        if p.note:
            bits.append(p.note)
        dec = [DECODER_TEXT[d] for d in p.decoders() if d in DECODER_TEXT]
        if dec:
            bits.append("Decoders: " + "; ".join(dec))
        if p.ext:
            bits.append("Other software: " + p.ext)
        return " | ".join(bits)

    def _lookup(self, p: Preset):
        q = f"{p.freq / 1e6:g} MHz" if p.user else p.name
        url = "https://www.sigidwiki.com/index.php?" + urllib.parse.urlencode({"search": q})
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))

    # ------------------------------------------------------------------ user list
    def _save(self):
        try:
            save_user(self.user)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "My frequencies", f"Couldn't save My frequencies:\n{e}")

    def add_user(self, p: Preset):
        p.user = True
        self.user.append(p)
        self._save()
        self._populate()

    def _rename(self, p: Preset):
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename", "Name:", text=p.name)
        if ok and name.strip():
            p.name = name.strip()
            self._save()
            self._populate()

    def _remove(self, p: Preset):
        self.user = [u for u in self.user if u is not p]
        self._save()
        self._populate()

    def import_dialog(self):
        start = user_database_path(create=False) or ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import frequencies", start, "Spreadsheets (*.xlsx *.csv);;All files (*)")
        if not path:
            return
        try:
            added, skipped = self.import_file(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Import", f"Couldn't read that file:\n{e}")
            return
        msg = f"Added {added} frequencies to My frequencies."
        if skipped:
            msg += f" {skipped} rows were already in the list (built in or yours) and were left alone."
        QtWidgets.QMessageBox.information(self, "Import", msg)

    _import = import_dialog

    def import_file(self, path: str) -> tuple[int, int]:
        """Add the rows of a CSV/Excel file that aren't in the list yet to My frequencies.
        Rows identical to a built-in entry (same name, frequency and mode) are skipped, so the
        whole frequency database can be imported to pick up only what was added or edited."""
        items = read_table(path)
        have = {(round(p.freq), p.name.strip().lower(), p.mode) for p in self.all_presets()}
        new, seen = [], set()
        for p in items:
            k = (round(p.freq), p.name.strip().lower(), p.mode)
            if k in have or k in seen:
                continue
            seen.add(k)
            new.append(p)
        self.user.extend(new)
        save_user(self.user)
        self._populate()
        return len(new), len(items) - len(new)

    def export_dialog(self):
        self._export()

    def _export(self):
        path, _filt = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export My frequencies", os.path.join(_documents(), "my_frequencies.xlsx"),
            "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        header = ["Frequency (MHz)", "Mode", "Name", "Notes", "Bandwidth (kHz)"]
        rows = [[round(p.freq / 1e6, 6), p.mode, p.name, p.note, (p.bw or 0) / 1e3 or ""] for p in self.user]
        try:
            if path.lower().endswith(".csv"):
                with open(path, "w", newline="", encoding="utf-8-sig") as f:     # BOM: Excel reads it as UTF-8
                    w = csv.writer(f)
                    w.writerow(header)
                    w.writerows(rows)
            else:
                import openpyxl
                from openpyxl.styles import Font
                wb = openpyxl.Workbook()
                ws = wb.active
                ws.title = "Frequencies"
                ws.append(header)
                for r in rows:
                    ws.append(r)
                for c in ws[1]:
                    c.font = Font(name="Arial", bold=True)
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.font = Font(name="Arial")
                for col, width in zip("ABCDE", (16, 8, 32, 50, 16)):
                    ws.column_dimensions[col].width = width
                ws.freeze_panes = "A2"
                wb.save(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Export", f"Couldn't save (is the file open in Excel?):\n{e}")
            return
        QtWidgets.QMessageBox.information(self, "Export", f"Saved {len(rows)} frequencies to\n{path}")
