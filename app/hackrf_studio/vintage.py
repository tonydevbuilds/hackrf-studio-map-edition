"""Vintage front panel for the '70s/'80s styles: a backlit tuning dial and needle swing meters.

Shown across the top of the window by the Vintage styles (styles.py). It only
displays what the radio is doing: the tuned frequency on a dial, the channel
signal strength on an S-meter and the audio on a VU meter, with needles that
swing and settle like real moving-coil meters.
"""
from __future__ import annotations

import math
import time

from PySide6 import QtCore, QtGui, QtWidgets

# finish -> colours. "face" is the meter/dial glass, "glow" the backlight tint, "trim" the bezel
FINISHES = {
    "chrome": {"panel": "#141414", "face": "#f3c66a", "glow": "#ffb347", "ink": "#2a1a05", "needle": "#c62828",
               "trim": "chrome", "label": "#e8e8e8", "dial": "#0b0b0b", "scale": "#f5d58a"},
    "aluminum": {"panel": "#c9ccd0", "face": "#9fd4ff", "glow": "#3aa0ff", "ink": "#04223d", "needle": "#111111",
                 "trim": "aluminum", "label": "#1d1d1d", "dial": "#06121f", "scale": "#8fd0ff"},
    "walnut": {"panel": "#d6cfc2", "face": "#f6ead0", "glow": "#ffd88a", "ink": "#3b2410", "needle": "#b71c1c",
               "trim": "walnut", "label": "#2b1a0c", "dial": "#1a120a", "scale": "#ffe2a8"},
}


def _chrome_grad(r: QtCore.QRectF, vertical=True) -> QtGui.QLinearGradient:
    g = QtGui.QLinearGradient(r.topLeft(), r.bottomLeft() if vertical else r.topRight())
    for t, c in ((0.0, "#f7f7f7"), (0.18, "#9a9a9a"), (0.35, "#ffffff"), (0.55, "#5d5d5d"), (0.8, "#d9d9d9"),
                 (1.0, "#7a7a7a")):
        g.setColorAt(t, QtGui.QColor(c))
    return g


def _brushed(p: QtGui.QPainter, r: QtCore.QRectF, base: str) -> None:
    p.fillRect(r, QtGui.QColor(base))
    c = QtGui.QColor(base)
    pen = QtGui.QPen()
    for i, y in enumerate(range(int(r.top()), int(r.bottom()), 2)):
        v = ((i * 7919) % 23) - 11                 # fixed pseudo-random streaks
        pen.setColor(QtGui.QColor(max(0, min(255, c.red() + v)), max(0, min(255, c.green() + v)),
                                  max(0, min(255, c.blue() + v)), 90))
        p.setPen(pen)
        p.drawLine(QtCore.QPointF(r.left(), y), QtCore.QPointF(r.right(), y))


def _wood(p: QtGui.QPainter, r: QtCore.QRectF) -> None:
    g = QtGui.QLinearGradient(r.topLeft(), r.topRight())
    for i in range(13):
        t = i / 12
        g.setColorAt(t, QtGui.QColor(["#5a3215", "#6b3d1a", "#4b2810", "#734420"][i % 4]))
    p.fillRect(r, g)
    pen = QtGui.QPen(QtGui.QColor(30, 15, 5, 70), 1)
    p.setPen(pen)
    for k in range(int(r.width() // 3)):
        x = r.left() + 3 * k + 1.5 * math.sin(k * 1.7)
        p.drawLine(QtCore.QPointF(x, r.top()), QtCore.QPointF(x + 2 * math.sin(k), r.bottom()))


class NeedleMeter(QtWidgets.QWidget):
    """Backlit moving-coil meter. value 0..1 drives the needle; ballistics make it swing."""

    def __init__(self, title: str, marks: list[tuple[float, str]], red_from: float = 0.8, parent=None):
        super().__init__(parent)
        self.title, self.marks, self.red_from = title, marks, red_from
        self.finish = FINISHES["chrome"]
        self.target = 0.0
        self.pos = 0.0
        self.vel = 0.0
        self._t = time.monotonic()
        self.setMinimumSize(170, 104)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Expanding)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._step)

    # animate only while on screen (the other styles hide the front panel)
    def showEvent(self, ev):
        self._t = time.monotonic()
        self._timer.start()
        super().showEvent(ev)

    def hideEvent(self, ev):
        self._timer.stop()
        super().hideEvent(ev)

    def set_finish(self, finish: dict) -> None:
        self.finish = finish
        self.update()

    def set_value(self, v: float) -> None:
        self.target = max(0.0, min(1.05, float(v)))

    def _step(self) -> None:
        now = time.monotonic()
        dt = min(0.05, now - self._t)
        self._t = now
        # a lightly damped spring, like a real meter movement (slight overshoot, ~300 ms to settle)
        k, c = 140.0, 15.0
        a = k * (self.target - self.pos) - c * self.vel
        self.vel += a * dt
        self.pos += self.vel * dt
        if self.pos < -0.02:
            self.pos, self.vel = -0.02, 0.0
        if abs(self.vel) > 1e-4 or abs(self.target - self.pos) > 1e-4:
            self.update()

    def paintEvent(self, _ev):
        f = self.finish
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        # bezel
        if f["trim"] == "chrome":
            p.setBrush(_chrome_grad(r))
        elif f["trim"] == "aluminum":
            p.setBrush(QtGui.QColor("#8d9196"))
        else:
            p.setBrush(QtGui.QColor("#3b2410"))
        p.setPen(QtGui.QPen(QtGui.QColor("#222"), 1))
        p.drawRoundedRect(r, 8, 8)
        face = r.adjusted(6, 6, -6, -6)
        g = QtGui.QRadialGradient(face.center().x(), face.bottom(), face.width() * 0.75)
        glow = QtGui.QColor(f["face"])
        g.setColorAt(0.0, glow.lighter(120))
        g.setColorAt(1.0, glow.darker(135))
        p.setBrush(g)
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(face, 5, 5)
        # scale
        cx, cy = face.center().x(), face.bottom() + face.height() * 0.35
        rad = face.height() * 0.98
        a0, a1 = math.radians(126), math.radians(54)

        def at(v, rr):
            a = a0 + (a1 - a0) * v
            return QtCore.QPointF(cx + rr * math.cos(a), cy - rr * math.sin(a))
        ink = QtGui.QColor(f["ink"])
        red = QtGui.QColor("#b71c1c")
        arc = QtCore.QRectF(cx - rad, cy - rad, 2 * rad, 2 * rad)
        p.setPen(QtGui.QPen(ink, 1.6))
        p.drawArc(arc, int(math.degrees(a1) * 16), int((math.degrees(a0) - math.degrees(a1)) * 16 * (self.red_from)))
        p.setPen(QtGui.QPen(red, 3.0))
        span = math.degrees(a0) - math.degrees(a1)
        p.drawArc(arc, int(math.degrees(a1) * 16), int(span * 16 * (1 - self.red_from)))
        font = QtGui.QFont(self.font())
        font.setPointSizeF(max(6.0, face.height() / 11))
        p.setFont(font)
        for v, lab in self.marks:
            col = red if v >= self.red_from else ink
            p.setPen(QtGui.QPen(col, 1.4))
            p.drawLine(at(v, rad), at(v, rad - 7))
            if lab:
                pt = at(v, rad - 16)
                p.drawText(QtCore.QRectF(pt.x() - 16, pt.y() - 8, 32, 16), QtCore.Qt.AlignCenter, lab)
        tf = QtGui.QFont(font)
        tf.setBold(True)
        p.setFont(tf)
        p.setPen(ink)
        p.drawText(face.adjusted(0, 0, 0, -6), QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom, self.title)
        # needle
        tip = at(max(-0.02, min(1.05, self.pos)), rad + 2)
        p.setPen(QtGui.QPen(QtGui.QColor(f["needle"]), 2.0))
        p.setClipRect(face)
        p.drawLine(QtCore.QPointF(cx, cy), tip)
        p.setClipping(False)
        # glass glare
        gl = QtGui.QLinearGradient(face.topLeft(), face.bottomLeft())
        gl.setColorAt(0.0, QtGui.QColor(255, 255, 255, 70))
        gl.setColorAt(0.45, QtGui.QColor(255, 255, 255, 0))
        p.setBrush(gl)
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(face, 5, 5)
        p.end()


class DialStrip(QtWidgets.QWidget):
    """Long backlit tuning dial: a scale around the tuned frequency with a pointer that glides."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.finish = FINISHES["chrome"]
        self.freq = 100.1e6
        self.shown = self.freq
        self.span = 2e6
        self.setMinimumHeight(58)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._step)

    def showEvent(self, ev):
        self._timer.start()
        super().showEvent(ev)

    def hideEvent(self, ev):
        self._timer.stop()
        super().hideEvent(ev)

    def set_finish(self, finish: dict) -> None:
        self.finish = finish
        self.update()

    def set_freq(self, hz: float, span: float) -> None:
        if abs(hz - self.freq) > 0.2 * max(self.span, span):
            self.shown = hz              # a big jump: no slow glide across bands
        self.freq, self.span = float(hz), max(1e4, float(span))

    def _step(self):
        d = self.freq - self.shown
        if abs(d) > 1.0:
            self.shown += d * 0.18
            self.update()

    def paintEvent(self, _ev):
        f = self.finish
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        if f["trim"] == "chrome":
            p.setBrush(_chrome_grad(r))
        elif f["trim"] == "aluminum":
            p.setBrush(QtGui.QColor("#8d9196"))
        else:
            p.setBrush(QtGui.QColor("#3b2410"))
        p.setPen(QtGui.QPen(QtGui.QColor("#222"), 1))
        p.drawRoundedRect(r, 6, 6)
        glass = r.adjusted(5, 5, -5, -5)
        p.setBrush(QtGui.QColor(f["dial"]))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(glass, 4, 4)
        glow = QtGui.QColor(f["glow"])
        g = QtGui.QLinearGradient(glass.topLeft(), glass.bottomLeft())
        glow.setAlpha(70)
        g.setColorAt(0.0, QtGui.QColor(0, 0, 0, 0))
        g.setColorAt(1.0, glow)
        p.setBrush(g)
        p.drawRoundedRect(glass, 4, 4)
        # scale: major ticks every "nice" step across the span, centred on the glide position
        span = self.span
        lo = self.shown - span / 2
        step = 10 ** math.floor(math.log10(span / 6))
        for m in (1, 2, 5, 10):
            if span / (step * m) <= 8:
                step *= m
                break
        scale = QtGui.QColor(f["scale"])
        font = QtGui.QFont(self.font())
        font.setPointSizeF(max(7.0, glass.height() / 4.6))
        p.setFont(font)
        first = math.ceil(lo / (step / 5)) * (step / 5)
        k = 0
        x_of = lambda hz: glass.left() + (hz - lo) / span * glass.width()  # noqa: E731
        v = first
        while v <= lo + span and k < 200:
            x = x_of(v)
            major = abs(v / step - round(v / step)) < 1e-6
            p.setPen(QtGui.QPen(scale, 1.4 if major else 0.8))
            h = glass.height() * (0.34 if major else 0.18)
            p.drawLine(QtCore.QPointF(x, glass.top() + 4), QtCore.QPointF(x, glass.top() + 4 + h))
            if major:
                txt = f"{v / 1e6:.3f}".rstrip("0").rstrip(".")
                p.drawText(QtCore.QRectF(x - 40, glass.top() + 6 + h, 80, glass.height() * 0.4),
                           QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop, txt)
            v += step / 5
            k += 1
        p.setPen(QtGui.QPen(scale, 1))
        p.drawText(glass.adjusted(8, 0, -8, -3), QtCore.Qt.AlignRight | QtCore.Qt.AlignBottom, "MHz")
        # pointer at the tuned frequency
        x = x_of(self.freq)
        p.setPen(QtGui.QPen(QtGui.QColor("#ff3b2f"), 2.4))
        p.drawLine(QtCore.QPointF(x, glass.top() + 2), QtCore.QPointF(x, glass.bottom() - 2))
        p.end()


class PushButton(QtWidgets.QPushButton):
    """Latching piano-key button with a lamp, like an old receiver's band/mode keys."""


class FrontPanel(QtWidgets.QFrame):
    """The strip across the top: dial, S-meter, VU meter and a row of push buttons.

    buttons: {key: QPushButton}, added by the app with add_key() (mode keys, mute, power)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("vintageFront")
        self.finish_key = "chrome"
        self.finish = FINISHES["chrome"]
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(12)
        self.s_meter = NeedleMeter("SIGNAL", [(0.0, "1"), (0.15, "3"), (0.3, "5"), (0.45, "7"), (0.6, "9"),
                                              (0.8, "+20"), (1.0, "+40")], red_from=0.6)
        self.vu_meter = NeedleMeter("VU", [(0.0, "-20"), (0.3, "-10"), (0.5, "-5"), (0.7, "-3"), (0.82, "0"),
                                           (1.0, "+3")], red_from=0.82)
        left = QtWidgets.QVBoxLayout()
        self.title = QtWidgets.QLabel("HACKRF STUDIO  ·  COMMUNICATIONS RECEIVER")
        self.title.setObjectName("vintageTitle")
        left.addWidget(self.title)
        self.dial = DialStrip()
        left.addWidget(self.dial, 1)
        self.keys = QtWidgets.QHBoxLayout()
        self.keys.setSpacing(4)
        left.addLayout(self.keys)
        lay.addLayout(left, 1)
        lay.addWidget(self.s_meter)
        lay.addWidget(self.vu_meter)
        self.setMinimumHeight(170)
        self.buttons: dict[str, QtWidgets.QPushButton] = {}

    def add_key(self, key: str, label: str, slot, checkable=True, group: QtWidgets.QButtonGroup | None = None):
        b = PushButton(label)
        b.setObjectName("pianoKey")
        b.setCheckable(checkable)
        b.setMinimumSize(58, 34)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        b.clicked.connect(slot)
        if group is not None:
            group.addButton(b)
        self.keys.addWidget(b)
        self.buttons[key] = b
        return b

    def set_finish(self, key: str) -> None:
        self.finish_key = key
        self.finish = FINISHES.get(key, FINISHES["chrome"])
        for w in (self.s_meter, self.vu_meter, self.dial):
            w.set_finish(self.finish)
        self.title.setStyleSheet(f"color: {self.finish['label']}; font-weight: bold; letter-spacing: 2px;")
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        r = QtCore.QRectF(self.rect())
        k = self.finish_key
        if k == "chrome":
            p.fillRect(r, QtGui.QColor(self.finish["panel"]))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(_chrome_grad(QtCore.QRectF(r.left(), r.top(), r.width(), 6)))
            p.drawRect(QtCore.QRectF(r.left(), r.top(), r.width(), 6))
            p.setBrush(_chrome_grad(QtCore.QRectF(r.left(), r.bottom() - 6, r.width(), 6)))
            p.drawRect(QtCore.QRectF(r.left(), r.bottom() - 6, r.width(), 6))
        elif k == "aluminum":
            _brushed(p, r, self.finish["panel"])
        else:
            _brushed(p, r, self.finish["panel"])
            _wood(p, QtCore.QRectF(r.left(), r.top(), 10, r.height()))
            _wood(p, QtCore.QRectF(r.right() - 10, r.top(), 10, r.height()))
        p.end()
        super().paintEvent(ev)

    # values from the radio
    def show_signal(self, db: float) -> None:
        """Channel level in dBFS -> S-meter (S1 at -121, S9 at -73, +40 at -33 dBFS; 6 dB per S-unit)."""
        if db <= -73:
            v = max(0.0, (db + 121) / 48 * 0.6)
        else:
            v = 0.6 + (db + 73) / 40 * 0.4
        self.s_meter.set_value(v)

    def show_audio(self, rms: float) -> None:
        db = 20 * math.log10(max(rms, 1e-6)) + 9      # 0 VU ~ a loud voice peak
        v = 0.82 + db / 20 * 0.82 if db < 0 else 0.82 + db / 3 * 0.18
        self.vu_meter.set_value(max(0.0, v))
