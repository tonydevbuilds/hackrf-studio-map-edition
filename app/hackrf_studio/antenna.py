"""Antenna length calculator (Tools menu): how long to cut or pull out an antenna for a frequency."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

C = 299_792_458.0
END_EFFECT = 0.95               # a real wire resonates a little shorter than in free space
TELESCOPIC = (0.20, 0.88)       # the ANT500 whip sold with the HackRF, metres

KINDS = [
    ("Quarter-wave whip (each radial the same)", 0.25 * END_EFFECT),
    ("Half-wave dipole, end to end", 0.5 * END_EFFECT),
    ("Half-wave dipole, each side", 0.25 * END_EFFECT),
    ("5/8-wave whip", 0.625 * END_EFFECT),
    ("Full-wave loop, all the way around", 1.021),
    ("One wavelength", 1.0),
]


def lengths(hz: float) -> list[tuple[str, float]]:
    """(kind, metres) for each antenna type."""
    return [(name, C / hz * k) for name, k in KINDS]


def telescopic_tip(hz: float) -> str:
    lo, hi = TELESCOPIC
    quarter = C / hz * 0.25 * END_EFFECT
    if lo <= quarter <= hi:
        return f"Telescopic whip (20 to 88 cm): pull it out to {quarter * 100:.0f} cm."
    if quarter > hi:
        return "Telescopic whip (20 to 88 cm): too short for a quarter wave here. Pull it all the way out."
    if lo <= 3 * quarter <= hi:
        return f"Telescopic whip (20 to 88 cm): pull it out to {300 * quarter:.0f} cm (three quarter waves)."
    return "Telescopic whip (20 to 88 cm): too long for this frequency. Keep it all the way in."


def text(metres: float) -> tuple[str, str]:
    metric = f"{metres:.2f} m" if metres >= 1 else f"{metres * 100:.1f} cm" if metres >= 0.1 else f"{metres * 1000:.1f} mm"
    inches = metres / 0.0254
    if inches < 24:
        return metric, f"{inches:.2f} in"
    feet = int(inches // 12)
    return metric, f"{feet} ft {inches - 12 * feet:.1f} in"


class AntennaDialog(QtWidgets.QDialog):
    def __init__(self, hz: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Antenna length calculator")
        self.resize(560, 330)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Frequency"))
        self.freq = QtWidgets.QDoubleSpinBox()
        self.freq.setRange(0.1, 7250.0)
        self.freq.setDecimals(4)
        self.freq.setSuffix(" MHz")
        self.freq.setValue(hz / 1e6)
        self.freq.valueChanged.connect(self._update)
        row.addWidget(self.freq)
        row.addStretch(1)
        v.addLayout(row)
        self.table = QtWidgets.QTableWidget(len(KINDS), 3)
        self.table.setHorizontalHeaderLabels(["Antenna", "Metric", "Feet and inches"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        v.addWidget(self.table, 1)
        self.tip = QtWidgets.QLabel()
        self.tip.setWordWrap(True)
        v.addWidget(self.tip)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        v.addWidget(close)
        self._update()

    def _update(self) -> None:
        hz = self.freq.value() * 1e6
        for r, (name, metres) in enumerate(lengths(hz)):
            for c, s in enumerate((name, *text(metres))):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(s))
        self.tip.setText(telescopic_tip(hz))
        self.tip.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
