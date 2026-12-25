"""Decoders tab: choose decoders, see what they decode."""
from __future__ import annotations

import datetime as _dt
import html

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .decoders.hub import ALL, LABELS, MODES_FOR

KIND_COLORS = {
    "RDS": "#81d4fa", "Tones": "#ce93d8", "DTMF": "#ce93d8", "APRS": "#a5d6a7", "SAME": "#ff8a80",
    "CW": "#fff59d", "FT8": "#ffcc80", "RTTY": "#fff59d", "SSTV": "#f48fb1", "FAX": "#90caf9", "VOR": "#c5e1a5",
    "AIS": "#80cbc4", "Error": "#ff5252",
}
FILTERS = ["All", "RDS", "Tones", "DTMF", "APRS", "SAME", "CW", "FT8", "RTTY", "SSTV", "FAX", "VOR", "AIS"]


class PictureBox(QtWidgets.QGroupBox):
    """The slow-scan TV or weather fax picture that is coming in, or the last one."""

    faxNow = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__("Picture", parent)
        self.pixmap = QtGui.QPixmap()
        self.saved = ""
        h = QtWidgets.QHBoxLayout(self)
        self.image = QtWidgets.QLabel("Pictures from slow-scan TV and weather fax show up here.")
        self.image.setAlignment(QtCore.Qt.AlignCenter)
        self.image.setMinimumSize(320, 220)
        self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        h.addWidget(self.image, 1)
        side = QtWidgets.QVBoxLayout()
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setMaximumWidth(220)
        self.open_btn = QtWidgets.QPushButton("Open full size")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(
            lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.saved)))
        self.fax_btn = QtWidgets.QPushButton("Start weather fax now")
        self.fax_btn.setToolTip("A chart takes about 10 minutes and starts with a signal the app waits for.\n"
                                "Press this to draw one that is already on the air; its edges may be shifted.")
        self.fax_btn.clicked.connect(self.faxNow)
        for w in (self.info, self.open_btn, self.fax_btn):
            side.addWidget(w)
        side.addStretch(1)
        h.addLayout(side)

    def show_picture(self, px, text: str) -> None:
        px = np.ascontiguousarray(px)
        h, w = px.shape[:2]
        fmt = QtGui.QImage.Format_Grayscale8 if px.ndim == 2 else QtGui.QImage.Format_RGB888
        self.pixmap = QtGui.QPixmap.fromImage(QtGui.QImage(px.data, w, h, px.strides[0], fmt))
        self.info.setText(text)
        self._fit()

    def _fit(self) -> None:
        if not self.pixmap.isNull():
            self.image.setPixmap(self.pixmap.scaled(self.image.size(), QtCore.Qt.KeepAspectRatio,
                                                    QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class DecodersView(QtWidgets.QWidget):
    enabledChanged = QtCore.Signal(object)       # set of decoder names

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.mode = "WFM"
        self.lines: list[tuple[str, str]] = []   # (kind, html line) for re-filtering

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)

        box = QtWidgets.QGroupBox("Decoders")
        g = QtWidgets.QGridLayout(box)
        self.auto = QtWidgets.QCheckBox("Pick automatically for each mode and frequency")
        self.auto.setChecked(str(settings.value("decoders_auto", "true")).lower() == "true")
        self.auto.setToolTip("Wideband FM: RDS. Narrowband FM: tone codes and DTMF. CW: Morse.\n"
                             "Frequencies in the list can add their own (APRS on 144.390, SAME on NOAA weather).")
        self.auto.toggled.connect(lambda on: self.settings.setValue("decoders_auto", "true" if on else "false"))
        g.addWidget(self.auto, 0, 0, 1, 3)
        self.checks: dict[str, QtWidgets.QCheckBox] = {}
        self._modes = dict(MODES_FOR)
        self._grid = g
        for i, name in enumerate(ALL):
            cb = QtWidgets.QCheckBox(LABELS[name])
            cb.toggled.connect(self._changed)
            self.checks[name] = cb
            g.addWidget(cb, 1 + i // 3, i % 3)
        v.addWidget(box)

        # ---- live status -----------------------------------------------------
        st = QtWidgets.QGroupBox("Now")
        f = QtWidgets.QFormLayout(st)
        big = self.font()
        big.setPointSize(big.pointSize() + 4)
        big.setBold(True)
        self.rds_ps = QtWidgets.QLabel("–")
        self.rds_ps.setFont(big)
        self.rds_rt = QtWidgets.QLabel("")
        self.rds_rt.setWordWrap(True)
        self.tone = QtWidgets.QLabel("–")
        self.alert = QtWidgets.QLabel("")
        self.alert.setWordWrap(True)
        self.alert.setStyleSheet("color: #ff8a80; font-weight: bold")
        f.addRow("FM station (RDS):", self.rds_ps)
        f.addRow("Now playing:", self.rds_rt)
        f.addRow("Tone code:", self.tone)
        f.addRow("Weather alert:", self.alert)
        v.addWidget(st)
        self.picture = PictureBox()
        self.picture.hide()
        v.addWidget(self.picture, 2)

        # ---- log -------------------------------------------------------------
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Show"))
        self.filter = QtWidgets.QComboBox()
        self.filter.addItems(FILTERS)
        self.filter.currentIndexChanged.connect(self._refilter)
        bar.addWidget(self.filter)
        bar.addStretch(1)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self.clear)
        save = QtWidgets.QPushButton("Save log…")
        save.clicked.connect(self._save)
        bar.addWidget(clear)
        bar.addWidget(save)
        v.addLayout(bar)
        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(5000)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.log.setFont(mono)
        v.addWidget(self.log, 1)
        self.set_mode("WFM")

    # ------------------------------------------------------------------
    def add_plugin(self, p) -> None:
        """A decoder from plugins.py: starts unticked."""
        cb = QtWidgets.QCheckBox("🧩 " + p.label)
        cb.toggled.connect(self._changed)
        i = len(self.checks)
        self.checks[p.key], self._modes[p.key] = cb, p.modes
        self._grid.addWidget(cb, 1 + i // 3, i % 3)
        if self.filter.findText(p.name) < 0:
            self.filter.addItem(p.name)
        self.set_mode(self.mode)

    def remove_plugin(self, key: str) -> None:
        cb = self.checks.pop(key, None)
        if cb is None:
            return
        del self._modes[key]
        cb.deleteLater()
        for i, c in enumerate(self.checks.values()):    # close the gap
            self._grid.addWidget(c, 1 + i // 3, i % 3)
        self._changed()

    def enabled(self) -> set[str]:
        return {n for n, cb in self.checks.items() if cb.isChecked()}

    def _changed(self, _on=None):
        self._show_picture_box()
        self.enabledChanged.emit(self.enabled())

    def set_mode(self, mode: str):
        self.mode = mode
        for n, cb in self.checks.items():
            ok = mode in self._modes[n]
            cb.setEnabled(ok)
            cb.setToolTip("" if ok else f"Works when listening in {', '.join(sorted(self._modes[n]))}")

    def _show_picture_box(self):
        on = self.enabled()
        self.picture.setVisible(bool(on & {"SSTV", "FAX"}) or not self.picture.pixmap.isNull())
        self.picture.fax_btn.setVisible("FAX" in on)

    def set_selection(self, names: set[str], force: bool = False):
        """Tick these decoders (when 'automatic' is on, or `force`)."""
        if not (self.auto.isChecked() or force):
            return
        for n, cb in self.checks.items():
            if n.startswith("plugin:") and not force:
                continue                    # only the user (or a macro) switches these
            cb.blockSignals(True)
            cb.setChecked(n in names)
            cb.blockSignals(False)
        self._changed()

    def show_state(self, state: dict):
        self.rds_ps.setText(state.get("rds_ps") or state.get("rds_pi") or "–")
        self.rds_rt.setText(state.get("rds_rt", ""))
        self.tone.setText(state.get("tone") or "–")

    def clear(self):
        self.log.clear()
        self.lines.clear()

    def add_events(self, events: list[tuple]) -> bool:
        """Append decoder output. Returns True if a weather alert arrived."""
        alert = False
        want = self.filter.currentText()
        for t, kind, text, kw in events:
            if kw.get("picture") is not None:
                note = "" if kw["done"] else (f"Receiving… {kw['percent']} %" if "percent" in kw else
                                              f"Receiving… {len(kw['picture'])} lines")
                self.picture.show_picture(kw["picture"], f"{kw['name']}\n{note}")
                self._show_picture_box()
            if not text:
                continue
            ts = _dt.datetime.fromtimestamp(t).strftime("%H:%M:%S")
            col = KIND_COLORS.get(kind, "#dddddd")
            line = (f'<span style="color:#888">{ts}</span> <span style="color:{col}"><b>{html.escape(kind)}</b> '
                    f"{html.escape(text)}</span>")
            self.lines.append((kind, line))
            if want == "All" or want == kind:
                self.log.append(line)
            if kind == "SAME" and text.startswith("ALERT"):
                self.alert.setText(text)
                alert = True
        del self.lines[:-5000]
        return alert

    def _refilter(self):
        want = self.filter.currentText()
        self.log.clear()
        self.log.append("<br>".join(l for k, l in self.lines if want == "All" or k == want))

    def _save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save decoder log", "decoder_log.txt",
                                                        "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.log.toPlainText())
