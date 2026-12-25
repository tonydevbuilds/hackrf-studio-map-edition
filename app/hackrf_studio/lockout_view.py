"""The "Lockouts" dialog: see, tag, resize, switch off and remove auto-tune lockouts."""
from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from . import lockout as L


def lockout_file() -> str:
    """lockouts.json next to my_frequencies.json (shared by both editions)."""
    from .presets_view import user_file
    return os.path.join(os.path.dirname(user_file()), L.FILE_NAME)


class LockoutDialog(QtWidgets.QDialog):
    """Edits `items` in place and saves after every change; emits changed()."""
    changed = QtCore.Signal()
    COLS = ("On", "Frequency (MHz)", "Width (kHz)", "Tag")

    def __init__(self, parent, items: list[L.Lockout], path: str, current=None, tune=None):
        super().__init__(parent)
        self.setWindowTitle("Auto-tune lockouts")
        self.resize(560, 380)
        self.items, self.path = items, path
        self._current, self._tune = current, tune
        self._filling = False

        v = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel("“Snap to signal” and “Jump to strongest” skip these frequencies. "
                               "Untick to keep one without using it. Double-click a cell to edit.")
        tip.setWordWrap(True)
        v.addWidget(tip)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        h = self.table.horizontalHeader()
        for c in range(3):
            h.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        h.setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self.table.itemChanged.connect(self._edited)
        self.table.cellDoubleClicked.connect(self._double)
        v.addWidget(self.table, 1)

        row = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("🔒 Add tuned frequency")
        self.add_btn.setEnabled(current is not None)
        self.add_btn.clicked.connect(self._add_current)
        self.tune_btn = QtWidgets.QPushButton("Tune to it")
        self.tune_btn.setEnabled(tune is not None)
        self.tune_btn.clicked.connect(self._tune_sel)
        self.del_btn = QtWidgets.QPushButton("Remove")
        self.del_btn.clicked.connect(self._remove)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (self.add_btn, self.tune_btn, self.del_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(close)
        v.addLayout(row)
        self._fill()

    # ------------------------------------------------------------------
    def _fill(self, select: L.Lockout | None = None):
        self._filling = True
        self.table.setRowCount(len(self.items))
        for r, x in enumerate(self.items):
            on = QtWidgets.QTableWidgetItem()
            on.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsSelectable)
            on.setCheckState(QtCore.Qt.Checked if x.enabled else QtCore.Qt.Unchecked)
            on.setText("on" if x.enabled else "off")
            self.table.setItem(r, 0, on)
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(f"{x.freq / 1e6:.6f}"))
            self.table.setItem(r, 2, QtWidgets.QTableWidgetItem(f"{x.width / 1e3:g}"))
            self.table.setItem(r, 3, QtWidgets.QTableWidgetItem(x.tag))
            if x is select:
                self.table.selectRow(r)
        self._filling = False

    def _save(self):
        try:
            L.save(self.path, self.items)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Lockouts", f"Couldn't save the list:\n{e}")
        self.changed.emit()

    def _edited(self, it: QtWidgets.QTableWidgetItem):
        if self._filling:
            return
        r, c = it.row(), it.column()
        if not 0 <= r < len(self.items):
            return
        x = self.items[r]
        try:
            if c == 0:
                x.enabled = it.checkState() == QtCore.Qt.Checked
            elif c == 1:
                x.freq = float(it.text().replace(",", ".")) * 1e6
            elif c == 2:
                x.width = max(L.MIN_WIDTH_HZ, float(it.text().replace(",", ".")) * 1e3)
            elif c == 3:
                x.tag = it.text().strip()
        except ValueError:
            pass                                    # put the old value back below
        if c == 1:
            self.items.sort(key=lambda o: o.freq)
        self._save()
        QtCore.QTimer.singleShot(0, lambda: self._fill(select=x))

    def _double(self, r: int, c: int):
        if c == 0 and self._tune is not None and 0 <= r < len(self.items):
            self._tune(self.items[r].freq)

    def _add_current(self):
        if self._current is None:
            return
        hz, width, tag = self._current()
        x = L.add(self.items, hz, width, tag)
        self._save()
        self._fill(select=x)

    def _selected(self) -> list[L.Lockout]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.items[r] for r in rows if 0 <= r < len(self.items)]

    def _tune_sel(self):
        sel = self._selected()
        if sel and self._tune is not None:
            self._tune(sel[0].freq)

    def _remove(self):
        sel = self._selected()
        if not sel:
            return
        for x in sel:
            self.items.remove(x)
        self._save()
        self._fill()
