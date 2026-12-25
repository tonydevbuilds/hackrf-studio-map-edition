"""Flipper Zero .sub viewer (Recordings tab): draws the pulses and says what sent them.  View only."""
from __future__ import annotations

import html
import os

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from . import subfile
from .decoders import ism_proto, remotes

BURST_GAP_US = 20_000.0
MAX_BURSTS = 300


def bursts(p, g) -> list[tuple[list[float], list[float]]]:
    """Cut a long recording at silences, so each message is decoded on its own."""
    out, a = [], 0
    for i, gap in enumerate(g):
        if gap >= BURST_GAP_US or i == len(g) - 1:
            if i + 1 - a >= 8:
                out.append((p[a:i + 1], g[a:i + 1]))
                if len(out) >= MAX_BURSTS:
                    break
            a = i + 1
    return out


def describe(s: subfile.SubFile) -> dict:
    """{"what": one line, "sensors": decoded readings, "remote": remotes.identify() result or None}."""
    if not s.is_raw:
        if s.protocol and s.protocol != "RAW":
            length = f", {s.bits}-bit code" if s.bits else ""
            return {"what": f"{s.protocol} remote{length} (the code is hidden)", "sensors": [], "remote": None}
        return {"what": "No signal in this file", "sensors": [], "remote": None}
    p, g = s.pulses()
    found: dict[tuple, dict] = {}
    for bp, bg in bursts(p, g):
        for ev in ism_proto.decode_pulses(bp, bg, s.fsk):
            found.setdefault((ev["model"], str(ev["id"]), str(ev["fields"])), ev)
    who = None if s.fsk or found else remotes.identify(p, g)
    if found:
        names = sorted({e["model"] for e in found.values()})
        what = "Sensor: " + ", ".join(names)
    elif who:
        what = "Remote: " + remotes.summary(who)
    else:
        what = "Not a remote or sensor this app knows"
    return {"what": what, "sensors": list(found.values()), "remote": who}


def waveform(timings, max_points: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Square wave (ms, level) for drawing."""
    t = np.asarray(timings[:max_points // 2], float)
    if not t.size:
        return np.zeros(0), np.zeros(0)
    edges = np.concatenate(([0.0], np.cumsum(np.abs(t)))) / 1000.0
    x = np.repeat(edges, 2)[1:-1]
    return x, np.repeat((t > 0).astype(float), 2)


def details_html(s: subfile.SubFile, info: dict) -> str:
    rows = [("What it is", info["what"]),
            ("Frequency", f"{s.frequency / 1e6:.3f} MHz" if s.frequency else ""), ("Modulation", s.modulation),
            ("Kind of file", "Raw recording" if s.is_raw else "Key file"),
            ("Length", f"{s.seconds:.2f} s, {len(s.timings)} on/off times" if s.is_raw else "")]
    from .sensors_view import readings
    rows += [(e["model"], readings(e["fields"], with_temp_hum=True)) for e in info["sensors"][:12]]
    if s.truncated:
        rows.append(("Note", "Only the first part of this long recording was read."))
    return "<br>".join(f"<b>{html.escape(k)}:</b> {html.escape(str(v))}" for k, v in rows if v)


class SubDialog(QtWidgets.QDialog):
    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.sub = subfile.load(path)
        self.info = describe(self.sub)
        self.setWindowTitle(f"{os.path.basename(path)} - Flipper .sub file")
        self.resize(900, 480)
        v = QtWidgets.QVBoxLayout(self)
        lbl = QtWidgets.QLabel(details_html(self.sub, self.info))
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(lbl)
        if self.sub.is_raw:
            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "Time (ms)")
            self.plot.setYRange(-0.1, 1.1)
            self.plot.setMouseEnabled(x=True, y=False)
            self.plot.getAxis("left").setTicks([[(0, "off"), (1, "on")]])
            x, y = waveform(self.sub.timings)
            self.plot.plot(x, y, pen=pg.mkPen("#4fc3f7", width=1))
            self.plot.setLimits(xMin=0, xMax=float(x[-1]) if x.size else 1)
            if x.size:
                self.plot.setXRange(0, min(float(x[-1]), 60.0), padding=0)
            v.addWidget(self.plot, 1)
            hint = QtWidgets.QLabel("Scroll the wheel to zoom, drag to move.")
            hint.setStyleSheet("color: gray")
            v.addWidget(hint)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(self.reject)
        v.addWidget(close)
