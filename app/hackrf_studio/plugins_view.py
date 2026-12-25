"""The "Plugins" dialog: what is in the folder, and a switch for each file."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import plugins as P

WARNING = ("A plugin is a program. Once it's on, it can read your files, use the internet and use the radio, just like "
           "any program you run. Only switch on plugins from people you trust.")


class PluginsDialog(QtWidgets.QDialog):
    """`switch(found, on)` loads or unloads one and returns "" or what went wrong."""

    def __init__(self, parent, settings, running, switch, where: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Plugins")
        self.resize(620, 380)
        self.settings, self._running, self._switch = settings, running, switch
        self.where = where or P.folder()
        v = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel("Decoders made by other people. Put a plugin's .py file in the plugins folder, press "
                               "Look again and tick it. It then shows up in the Decoders tab.\n\n" + WARNING)
        tip.setWordWrap(True)
        v.addWidget(tip)
        self.list = QtWidgets.QListWidget()
        self.list.itemChanged.connect(self._ticked)
        v.addWidget(self.list, 1)
        self.msg = QtWidgets.QLabel("")
        self.msg.setWordWrap(True)
        v.addWidget(self.msg)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Open the folder", self._open), ("Look again", self.fill), ("Add the example", self._example)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        v.addLayout(row)
        self.fill()

    def fill(self):
        self.list.blockSignals(True)
        self.list.clear()
        ok, on = P.allowed(self.settings), self._running()
        for f in P.find(self.where):
            p = on.get("plugin:" + f.file)
            text = f.file
            if p is not None:
                text += f": {p.label} ({', '.join(sorted(p.modes))})"
            elif f.file in ok and ok[f.file] != f.sha:
                text += ": changed since you switched it on, so it's off"
            it = QtWidgets.QListWidgetItem(text)
            it.setData(QtCore.Qt.UserRole, f)
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if p is not None else QtCore.Qt.Unchecked)
            self.list.addItem(it)
        if not self.list.count():
            it = QtWidgets.QListWidgetItem("No plugins in the folder yet.")
            it.setFlags(QtCore.Qt.NoItemFlags)
            self.list.addItem(it)
        self.list.blockSignals(False)

    def _sure(self, f: P.Found) -> bool:
        return QtWidgets.QMessageBox.warning(
            self, "Switch on this plugin?", f"{f.file}\n\n{WARNING}",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel) == QtWidgets.QMessageBox.Yes

    def _ticked(self, item):
        f, on = item.data(QtCore.Qt.UserRole), item.checkState() == QtCore.Qt.Checked
        self.msg.setText("")
        if not on or self._sure(f):
            err = self._switch(f, on)
            if err:
                self.msg.setText(f"{f.file}: {err}")
        QtCore.QTimer.singleShot(0, self.fill)

    def _open(self):
        import os
        os.makedirs(self.where, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.where))

    def _example(self):
        P.write_example(self.where)
        self.fill()
