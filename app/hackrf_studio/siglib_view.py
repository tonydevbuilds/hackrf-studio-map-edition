"""My signals in the app: "Save to My signals…" in the identify result, and the list of saved
signals (see, rename, delete, export), opened from the identify result or the History tab."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from . import siglib
from .siglib import Library

SHAPE_ONLY = ("Only the shape of each signal is kept: frequency, width, modulation, symbol rate, bursts or "
              "steady, and a few measurements of the waveform. Never codes, IDs or anything decoded.")

_LIB: Library | None = None


def library_file() -> str:
    """my_signals.json next to my_frequencies.json (shared by both editions)."""
    from .presets_view import user_file
    return os.path.join(os.path.dirname(user_file()), siglib.FILE_NAME)


def library() -> Library:
    """The user's saved signals (read once)."""
    global _LIB
    if _LIB is None:
        _LIB = Library(library_file())
    return _LIB


def result_text(res: dict) -> str:
    from . import sigid
    lines = [sigid.summary_line(res), ""]
    for c in (res.get("candidates") or [])[:5]:
        if "closeness" in c:                       # one of My signals: say how close, not a confidence
            lines.append(f"★  {c['name']}: {c['reason']}")
        else:
            lines.append(f"{c['confidence'] * 100:.0f}%  {c['name']}: {c['reason']}")
    for n in res.get("notes") or []:
        lines.append(f"Note: {n}")
    return "\n".join(lines)


def _choose(box: QtWidgets.QMessageBox):
    """Show the box and return the button pressed (tests press one without showing it)."""
    box.exec()
    return box.clickedButton()


def show_result(parent, res: dict, lib: Library | None = None, notify=None):
    """The identify result, with Save to My signals… and My signals…"""
    lib = lib if lib is not None else library()
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, "Signal identifier", result_text(res),
                                QtWidgets.QMessageBox.NoButton, parent)
    save = box.addButton("Save to My signals…", QtWidgets.QMessageBox.ActionRole)
    why = siglib.can_save(res)
    save.setEnabled(not why)
    save.setToolTip(why or "Name this signal. Next time the identifier sees it, it says so.\n"
                           "Saving again under the same name adds an example, so it learns how it varies.")
    mine = box.addButton("My signals…", QtWidgets.QMessageBox.ActionRole)
    mine.setToolTip("See, rename, delete or export the signals you've saved")
    box.addButton(QtWidgets.QMessageBox.Ok)
    clicked = _choose(box)
    if clicked is save and save.isEnabled():
        name = ask_name(parent, res, lib)
        if name:
            save_result(parent, res, lib, name, notify)
    elif clicked is mine:
        LibraryDialog(parent, lib).exec()


def ask_name(parent, res: dict, lib: Library) -> str | None:
    """The name to save under: the saved signal it looked like, another saved one, or a new name."""
    matched = (res.get("my_signal") or {}).get("name", "")
    items = [matched] + [n for n in lib.names() if n != matched]
    name, ok = QtWidgets.QInputDialog.getItem(
        parent, "Save to My signals",
        "Name this signal (for example “Garage door” or “Neighbour's weather station”).\n"
        "Pick a saved name to add another example of it.", items, 0, True)
    name = " ".join(str(name).split())
    return name if ok and name else None


def save_result(parent, res: dict, lib: Library, name: str, notify=None):
    """Save under `name`; says what happened in `notify` (a status bar) or a message box."""
    try:
        s = lib.add(name, res)
    except (OSError, ValueError) as e:
        QtWidgets.QMessageBox.warning(parent, "My signals", f"Couldn't save it:\n{e}")
        return None
    n = len(s.examples)
    msg = (f"Saved to My signals as '{s.name}'." if n == 1 else
           f"Added another example of '{s.name}' to My signals ({n} examples).")
    if notify is not None:
        notify(msg)
    return s


class LibraryDialog(QtWidgets.QDialog):
    """My signals: see, rename, delete and export the saved signals."""
    COLS = ("Name", "Examples", "MHz", "Width (kHz)", "Modulation", "Symbol rate", "On the air", "Last saved")
    EMPTY = "Nothing saved yet: identify a signal, then press “Save to My signals…”."

    def __init__(self, parent, lib: Library):
        super().__init__(parent)
        self.setWindowTitle("My signals")
        self.resize(760, 380)
        self.lib = lib
        v = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel("Signals you've named with “Save to My signals…” in the identify result. "
                               "The identifier puts a close match at the top of its guesses. " + SHAPE_ONLY)
        tip.setWordWrap(True)
        v.addWidget(tip)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        h.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(self._double_clicked)
        v.addWidget(self.table, 1)
        self.note = QtWidgets.QLabel("")
        self.note.setStyleSheet("color: gray")
        v.addWidget(self.note)
        row = QtWidgets.QHBoxLayout()
        self.rename_btn = QtWidgets.QPushButton("Rename…")
        self.rename_btn.setToolTip("Rename the signal. A name you've already saved puts the two together.")
        self.rename_btn.clicked.connect(self._rename)
        self.del_btn = QtWidgets.QPushButton("Delete")
        self.del_btn.clicked.connect(self._delete)
        self.export_btn = QtWidgets.QPushButton("Export…")
        self.export_btn.setToolTip("Save a copy: JSON (the whole library) or CSV (one row per example)")
        self.export_btn.clicked.connect(self._export)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (self.rename_btn, self.del_btn, self.export_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(close)
        v.addLayout(row)
        self.fill()

    def fill(self, select: str | None = None):
        sigs = self.lib.signals
        self.table.setRowCount(len(sigs))
        for r, s in enumerate(sigs):
            f = s.mean("freq") or 0.0
            bw = s.mean("bandwidth_hz") or 0.0
            mod = s.most_common("modulation") or "?"
            sub = s.most_common("subtype")
            baud = s.mean("baud")
            bursty = s.values("bursty")
            on_air = ("bursts" if sum(bursty) * 2 >= len(bursty) else "steady") if bursty else ""
            vals = [s.name, str(len(s.examples)), f"{f / 1e6:.4f}", f"{bw / 1e3:.1f}",
                    mod + (f" ({sub})" if sub else ""), f"{baud:g} Bd" if baud else "", on_air,
                    s.last_saved().replace("T", " ")[:16]]
            for c, val in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(val))
            if select is not None and s.name == select:
                self.table.selectRow(r)
        has = bool(sigs)
        for b in (self.rename_btn, self.del_btn, self.export_btn):
            b.setEnabled(has)
        if not has:
            self.note.setText(self.EMPTY)
        elif self.note.text() == self.EMPTY:
            self.note.setText("")

    def selected_name(self) -> str | None:
        r = self.table.currentRow()
        rows = {i.row() for i in self.table.selectedIndexes()}
        if rows:
            r = min(rows)
        return self.lib.signals[r].name if 0 <= r < len(self.lib.signals) else None

    # the work (the buttons ask first, then call these) --------------------------------------------
    def rename(self, old: str, new: str):
        merged = self.lib.get(new) is not None and self.lib.get(new) is not self.lib.get(old)
        try:
            s = self.lib.rename(old, new)
        except (OSError, ValueError) as e:
            self.note.setText(f"Couldn't rename it: {e}")
            return None
        self.note.setText(f"Put together with '{s.name}' ({len(s.examples)} examples)." if merged
                          else f"Renamed to '{s.name}'.")
        self.fill(select=s.name)
        return s

    def delete(self, name: str):
        try:
            gone = self.lib.delete(name)
        except OSError as e:
            self.note.setText(f"Couldn't save the library: {e}")
            return
        if gone:
            self.note.setText(f"Deleted '{name}'.")
        self.fill()

    def export(self, path: str):
        try:
            self.lib.export(path)
        except OSError as e:
            self.note.setText(f"Couldn't export: {e}")
            return
        self.note.setText(f"Exported {len(self.lib.signals)} signals to {os.path.basename(path)}.")

    # buttons ------------------------------------------------------------------------------------
    def _double_clicked(self, _row: int, _col: int):
        self._rename()

    def _rename(self):
        old = self.selected_name()
        if old is None:
            return
        new, ok = QtWidgets.QInputDialog.getText(self, "Rename", "New name:", text=old)
        if ok and new.strip() and new.strip() != old:
            self.rename(old, new)

    def _delete(self):
        name = self.selected_name()
        if name is None:
            return
        r = QtWidgets.QMessageBox.question(self, "My signals", f"Delete '{name}' and all its examples?")
        if r == QtWidgets.QMessageBox.Yes:
            self.delete(name)

    def _export(self):
        start = os.path.join(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DocumentsLocation)
                             or os.path.expanduser("~"), "my_signals.json")
        path, flt = QtWidgets.QFileDialog.getSaveFileName(self, "Export My signals", start,
                                                          "JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".csv" if "csv" in flt.lower() else ".json"
        self.export(path)
