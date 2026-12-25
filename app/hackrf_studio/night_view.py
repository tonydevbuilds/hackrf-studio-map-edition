"""The overnight log's two windows: what to listen to, and the morning summary."""
from __future__ import annotations

import json

from PySide6 import QtCore, QtGui, QtWidgets


class NightDialog(QtWidgets.QDialog):
    def __init__(self, parent, jobs: dict[str, str], settings):
        super().__init__(parent)
        self.setWindowTitle("Overnight log")
        self.resize(460, 480)
        self.settings = settings
        v = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel("Listens while you're away, writes down everything it hears and shows a summary at the end. "
                               "Tick what to listen to; the radio takes turns. With nothing ticked it stays on what "
                               "you're listening to now.")
        tip.setWordWrap(True)
        v.addWidget(tip)
        try:
            on = set(json.loads(settings.value("night_jobs", "[]") or "[]"))
        except (TypeError, ValueError):
            on = set()
        self.list = QtWidgets.QListWidget()
        for key, name in jobs.items():
            it = QtWidgets.QListWidgetItem(name)
            it.setData(QtCore.Qt.UserRole, key)
            it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if key in on else QtCore.Qt.Unchecked)
            self.list.addItem(it)
        v.addWidget(self.list, 1)
        f = QtWidgets.QFormLayout()
        self.each = QtWidgets.QSpinBox()
        self.each.setRange(1, 240)
        self.each.setSuffix(" minutes")
        self.each.setValue(int(float(settings.value("night_minutes", 15) or 15)))
        f.addRow("Each turn lasts", self.each)
        self.end = QtWidgets.QTimeEdit(QtCore.QTime.fromString(str(settings.value("night_end", "7:00")), "H:mm"))
        f.addRow("Stop at", self.end)
        v.addLayout(f)
        note = QtWidgets.QLabel("Leave the app open. The PC stays awake; the screen may turn off. A laptop still sleeps "
                                "when you close its lid.")
        note.setWordWrap(True)
        v.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        bb.addButton("Start", QtWidgets.QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self._start)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def jobs(self) -> list[str]:
        items = (self.list.item(i) for i in range(self.list.count()))
        return [it.data(QtCore.Qt.UserRole) for it in items if it.checkState() == QtCore.Qt.Checked]

    def minutes(self) -> int:
        return self.each.value()

    def end_time(self) -> tuple[int, int]:
        t = self.end.time()
        return t.hour(), t.minute()

    def _start(self):
        self.settings.setValue("night_jobs", json.dumps(self.jobs()))
        self.settings.setValue("night_minutes", self.minutes())
        self.settings.setValue("night_end", self.end.time().toString("H:mm"))
        self.accept()


class SummaryDialog(QtWidgets.QDialog):
    def __init__(self, parent, folder: str, html: str):
        super().__init__(parent)
        self.setWindowTitle("Overnight summary")
        self.resize(640, 560)
        v = QtWidgets.QVBoxLayout(self)
        self.text = QtWidgets.QTextBrowser()
        self.text.setHtml(html)
        v.addWidget(self.text, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Open the folder (full log)")
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder)))
        row.addWidget(b)
        row.addStretch(1)
        c = QtWidgets.QPushButton("Close")
        c.clicked.connect(self.accept)
        row.addWidget(c)
        v.addLayout(row)
