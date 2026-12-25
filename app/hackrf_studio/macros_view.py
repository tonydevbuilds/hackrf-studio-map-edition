"""The "Macros" dialog: name them, give them keys, run or remove them."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .macros import Macro


def describe(m: Macro, receivers: dict) -> str:
    if m.receiver:
        return receivers.get(m.receiver, m.receiver)
    return f"{m.freq / 1e6:.4f} MHz {m.mode}" + (f", {', '.join(m.decoders)}" if m.decoders else "")


class MacrosDialog(QtWidgets.QDialog):
    """Edits `macros` in place and emits changed() after every change."""
    changed = QtCore.Signal()
    runRequested = QtCore.Signal(object)
    addRequested = QtCore.Signal(str)            # save the current setup under this name
    COLS = ("Name", "Key", "What it sets")

    def __init__(self, parent, macros: list[Macro], receivers: dict, taken):
        super().__init__(parent)
        self.setWindowTitle("Macros")
        self.resize(620, 380)
        self.macros, self.receivers, self._taken = macros, receivers, taken
        v = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel("A macro remembers how the radio is set up now: frequency, mode, gains, squelch, volume, "
                               "decoders, or the receiver that is running. Its key brings all of it back.")
        tip.setWordWrap(True)
        v.addWidget(tip)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.table.itemChanged.connect(self._renamed)
        v.addWidget(self.table, 1)
        self.msg = QtWidgets.QLabel("")
        self.msg.setWordWrap(True)
        v.addWidget(self.msg)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("＋ Save the current setup…", self._add), ("▶ Run", self._run), ("Remove", self._remove)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        v.addLayout(row)
        self.fill()

    def fill(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.macros))
        for r, m in enumerate(self.macros):
            self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(m.name))
            what = QtWidgets.QTableWidgetItem(describe(m, self.receivers))
            what.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.table.setItem(r, 2, what)
            key = QtWidgets.QKeySequenceEdit(QtGui.QKeySequence(m.key))
            key.setMaximumSequenceLength(1)
            key.setClearButtonEnabled(True)
            key.editingFinished.connect(lambda m=m, key=key: self.set_key(m, key.keySequence().toString()))
            self.table.setCellWidget(r, 1, key)
        self.table.blockSignals(False)

    def set_key(self, m: Macro, key: str):
        if key == m.key:
            return
        other = next((x.name for x in self.macros if key and x is not m and x.key == key), None)
        if other or key in self._taken():
            self.msg.setText(f"{key} is already used by " + (f"“{other}”." if other else "the app. Pick another key."))
            QtCore.QTimer.singleShot(0, self.fill)
            return
        self.msg.setText("")
        m.key = key
        self.changed.emit()

    def _renamed(self, item):
        if item.column() == 0:
            name = item.text().strip()[:60]
            if name:
                self.macros[item.row()].name = name
                self.changed.emit()
            else:
                self.fill()

    def _add(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save the current setup", "Name")
        if ok and name.strip():
            self.addRequested.emit(name.strip())
            self.fill()

    def _run(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.macros):
            self.runRequested.emit(self.macros[r])

    def _remove(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.macros):
            del self.macros[r]
            self.changed.emit()
            self.fill()
