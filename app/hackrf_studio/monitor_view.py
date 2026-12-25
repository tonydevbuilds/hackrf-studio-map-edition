"""Status-bar load monitors: a short readout with a small history graph (see sysmon.py)."""
from __future__ import annotations

import collections

from PySide6 import QtCore, QtGui, QtWidgets


class LoadMeter(QtWidgets.QWidget):
    """"CPU 12%" with a 60-point history graph beside it. Click emits clicked()."""
    clicked = QtCore.Signal()

    def __init__(self, title: str, color: str = "#4fc3f7", parent=None):
        super().__init__(parent)
        self.title = title
        self.color = QtGui.QColor(color)
        self.hist: collections.deque = collections.deque(maxlen=60)
        self.hist2: collections.deque = collections.deque(maxlen=60)   # second line (whole PC)
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 0, 4, 0)
        h.setSpacing(4)
        self.text = QtWidgets.QLabel(f"{title} –")
        self.graph = _Spark(self)
        h.addWidget(self.text)
        h.addWidget(self.graph)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def push(self, pct: float | None, text: str, second: float | None = None) -> None:
        self.hist.append(pct)
        self.hist2.append(second)
        self.text.setText(text)
        self.graph.update()

    def mouseReleaseEvent(self, e):  # noqa: N802 - Qt name
        if e.button() == QtCore.Qt.LeftButton:
            self.clicked.emit()


class _Spark(QtWidgets.QWidget):
    def __init__(self, meter: LoadMeter):
        super().__init__(meter)
        self.m = meter
        self.setFixedSize(48, 14)

    def paintEvent(self, _e):  # noqa: N802 - Qt name
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.setPen(QtGui.QColor(255, 255, 255, 50))
        p.setBrush(QtGui.QColor(0, 0, 0, 60))
        p.drawRect(r)
        w, h = r.width(), r.height()
        n = self.m.hist.maxlen

        def path(values):
            pts = []
            for i, v in enumerate(values):
                if v is None:
                    continue
                x = r.left() + w * (n - len(values) + i) / max(1, n - 1)
                y = r.bottom() - h * max(0.0, min(100.0, v)) / 100.0
                pts.append(QtCore.QPointF(x, y))
            return pts
        second = path(list(self.m.hist2))
        if len(second) > 1:
            p.setPen(QtGui.QPen(QtGui.QColor(200, 200, 200, 110), 1))
            p.drawPolyline(second)
        main = path(list(self.m.hist))
        if len(main) > 1:
            fill = QtGui.QPolygonF([QtCore.QPointF(main[0].x(), r.bottom()), *main,
                                    QtCore.QPointF(main[-1].x(), r.bottom())])
            c = QtGui.QColor(self.m.color)
            c.setAlpha(70)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(c)
            p.drawPolygon(fill)
            p.setPen(QtGui.QPen(self.m.color, 1.2))
            p.drawPolyline(main)
        p.end()
