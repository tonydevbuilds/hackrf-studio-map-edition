"""FPV video tab: watch analog FPV video (FM-modulated NTSC/PAL) from drones and
FPV cameras on 900 MHz, 1.2-1.3 GHz, 2.4 GHz, 3.3 GHz and 5.8 GHz.

Analog FPV video is an unencrypted broadcast. Digital FPV systems (DJI O3/O4,
Walksnail, HDZero) are encrypted or proprietary and are not decoded.
"""
from __future__ import annotations

import datetime as _dt
import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .avi import MjpegAviWriter

STANDARDS = [("Auto", "auto"), ("NTSC (Americas, most FPV cameras)", "NTSC"), ("PAL (Europe)", "PAL")]
POLARITY = [("Auto", "auto"), ("Normal", False), ("Inverted", True)]
AUDIO = [("Off", None), ("6.5 MHz", 6.5e6), ("6.0 MHz", 6.0e6), ("5.5 MHz", 5.5e6)]
FAMILIES = [("900 MHz", 0, 1000e6), ("1.2-1.3 GHz", 1000e6, 1500e6), ("2.4 GHz", 2300e6, 2600e6),
            ("3.3 GHz", 3000e6, 3600e6), ("5.8 GHz", 5000e6, 6000e6)]
REC_FPS = 15.0


def load_bands() -> tuple[dict, str]:
    """fpv.BANDS (name -> [(label, Hz)]) or ({}, error text) if the video module is missing."""
    try:
        from . import fpv
        return dict(fpv.BANDS), ""
    except ImportError as e:
        return {}, f"The video decoder isn't installed ({e})."


def band_groups(bands: dict) -> list[tuple[str, list[tuple[str, float]]]]:
    """Whole families first ('All 5.8 GHz channels'), then each band of the table.
    Channels on the same frequency are listed once, with both names."""
    out = []
    every: dict[float, list[str]] = {}
    for _name, chans in bands.items():
        for label, hz in chans:
            every.setdefault(round(hz / 1e5) * 1e5, []).append(str(label))
    if every:
        allc = [("/".join(dict.fromkeys(labels)), hz) for hz, labels in sorted(every.items())]
        out.append((f"All bands ({len(allc)} channels)", allc))
    for fam, lo, hi in FAMILIES:
        merged: dict[float, list[str]] = {}
        for _name, chans in bands.items():
            for label, hz in chans:
                if lo <= hz < hi:
                    merged.setdefault(round(hz / 1e5) * 1e5, []).append(str(label))
        if merged:
            chans = [("/".join(dict.fromkeys(labels)), hz) for hz, labels in sorted(merged.items())]
            out.append((f"All {fam} channels ({len(chans)})", chans))
    for name, chans in bands.items():
        out.append((name, [(str(label), float(hz)) for label, hz in chans]))
    return out


def to_qimage(frame: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray(frame)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    h, w = a.shape[:2]
    if a.ndim == 3 and a.shape[2] >= 3:
        a = np.ascontiguousarray(a[:, :, :3])
        img = QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    else:
        img = QtGui.QImage(a.data, w, h, w, QtGui.QImage.Format_Grayscale8)
    return img.copy()     # own the pixels (the numpy array goes away)


class VideoWidget(QtWidgets.QWidget):
    """Shows the newest picture scaled to 4:3 on black, with a small status overlay."""

    doubleClicked = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img: QtGui.QImage | None = None
        self.message = "No signal"
        self.overlay = ""
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)

    def set_image(self, img: QtGui.QImage | None):
        self.img = img
        self.update()

    def set_message(self, msg: str):
        if msg != self.message:
            self.message = msg
            self.update()

    def set_overlay(self, text: str):
        if text != self.overlay:
            self.overlay = text
            self.update()

    def mouseDoubleClickEvent(self, ev):
        self.doubleClicked.emit()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(0, 0, 0))
        w, h = self.width(), self.height()
        tw, th = (w, int(w * 3 / 4)) if w * 3 <= h * 4 else (int(h * 4 / 3), h)
        target = QtCore.QRect((w - tw) // 2, (h - th) // 2, tw, th)
        if self.img is not None:
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            p.drawImage(target, self.img)
        if self.message:
            f = p.font()
            f.setPointSize(max(12, min(28, th // 16)))
            f.setBold(True)
            p.setFont(f)
            p.setPen(QtGui.QColor(220, 220, 220))
            if self.img is not None:
                p.fillRect(QtCore.QRect(target.left(), target.center().y() - th // 14, tw, th // 7),
                           QtGui.QColor(0, 0, 0, 150))
            p.drawText(target, QtCore.Qt.AlignCenter, self.message)
        if self.overlay:
            f = p.font()
            f.setPointSize(10)
            f.setBold(False)
            p.setFont(f)
            r = p.fontMetrics().boundingRect(self.overlay).adjusted(-6, -3, 6, 3)
            r.moveTopLeft(target.topLeft() + QtCore.QPoint(8, 8))
            p.fillRect(r, QtGui.QColor(0, 0, 0, 160))
            p.setPen(QtGui.QColor(160, 255, 160))
            p.drawText(r, QtCore.Qt.AlignCenter, self.overlay)
        p.end()


class FpvView(QtWidgets.QWidget):
    watchRequested = QtCore.Signal(float)        # Hz
    stopRequested = QtCore.Signal()
    scanRequested = QtCore.Signal(object, bool)  # [(label, Hz)], watch the strongest when done
    scanStopRequested = QtCore.Signal()
    optionsChanged = QtCore.Signal()
    autoToggled = QtCore.Signal(bool)            # auto-scan on/off
    nextRequested = QtCore.Signal()              # auto-scan: skip this feed

    def __init__(self, settings: QtCore.QSettings, dir_provider, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.dir_provider = dir_provider          # () -> folder for snapshots and recordings
        self.bands, self.error = load_bands()
        self.groups = band_groups(self.bands)
        self.running_hz: float | None = None
        self.scanning = False
        self._levels: dict[float, float] = {}     # Hz -> dB above noise, from the last scan
        self._rec: MjpegAviWriter | None = None
        self._rec_next = 0.0
        self._rec_size: QtCore.QSize | None = None
        self._last_frame_t = 0.0
        self._fps_t: list[float] = []

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(4, 4, 4, 4)

        # ---- left: channels and options ----------------------------------------
        left = QtWidgets.QWidget()
        left.setMaximumWidth(380)
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.band = QtWidgets.QComboBox()
        for name, chans in self.groups:
            self.band.addItem(name, chans)
        self.band.currentIndexChanged.connect(self._fill_channels)
        lv.addWidget(QtWidgets.QLabel("Band"))
        lv.addWidget(self.band)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Channel", "MHz", "Strength"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        self.table.cellDoubleClicked.connect(self._row_activated)
        self.table.setToolTip("Double-click a channel to watch it. 'Scan band' measures every channel.")
        lv.addWidget(self.table, 1)

        row = QtWidgets.QHBoxLayout()
        self.scan_btn = QtWidgets.QPushButton("🔍 Scan band")
        self.scan_btn.setToolTip("Measures the signal on every channel of the band (a few seconds).")
        self.scan_btn.clicked.connect(self._scan_clicked)
        self.best_btn = QtWidgets.QPushButton("▶ Watch strongest")
        self.best_btn.setToolTip("Scans the band, then shows the strongest channel.")
        self.best_btn.clicked.connect(lambda: self._scan(True))
        row.addWidget(self.scan_btn)
        row.addWidget(self.best_btn)
        lv.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.auto_btn = QtWidgets.QPushButton("📡 Auto-scan")
        self.auto_btn.setCheckable(True)
        self.auto_btn.setToolTip("Works like a scanner: keeps sweeping the channels of the band above\n"
                                 "(pick 'All bands' to cover 900 MHz to 5.8 GHz), stops on live analog video,\n"
                                 "stays while it's on the air and carries on when it ends.")
        self.auto_btn.toggled.connect(self._auto_toggled)
        self.next_btn = QtWidgets.QPushButton("⏭ Next")
        self.next_btn.setToolTip("Skip this feed for a minute and keep scanning.")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self.nextRequested.emit)
        row.addWidget(self.auto_btn, 1)
        row.addWidget(self.next_btn)
        lv.addLayout(row)
        self.cycle = QtWidgets.QCheckBox("Take turns between feeds (15 s each)")
        self.cycle.setChecked(str(settings.value("fpv_cycle", "false")).lower() == "true")
        self.cycle.toggled.connect(lambda on: self.settings.setValue("fpv_cycle", on))
        lv.addWidget(self.cycle)
        self.scan_lbl = QtWidgets.QLabel("")
        self.scan_lbl.setWordWrap(True)
        lv.addWidget(self.scan_lbl)
        self.hits = QtWidgets.QListWidget()
        self.hits.setMaximumHeight(96)
        self.hits.setToolTip("Video feeds auto-scan found. Double-click one to watch it.")
        self.hits.itemDoubleClicked.connect(
            lambda it: self.watchRequested.emit(float(it.data(QtCore.Qt.UserRole))))
        self._hits_shown = 0
        lv.addWidget(QtWidgets.QLabel("Feeds found"))
        lv.addWidget(self.hits)

        g = QtWidgets.QGroupBox("Any frequency")
        f = QtWidgets.QHBoxLayout(g)
        self.mhz = QtWidgets.QDoubleSpinBox()
        self.mhz.setRange(50.0, 6000.0)
        self.mhz.setDecimals(1)
        self.mhz.setSuffix(" MHz")
        self.mhz.setValue(float(settings.value("fpv_mhz", 5800.0)))
        go = QtWidgets.QPushButton("Watch")
        go.clicked.connect(lambda: self.watchRequested.emit(self.mhz.value() * 1e6))
        f.addWidget(self.mhz, 1)
        f.addWidget(go)
        lv.addWidget(g)

        g = QtWidgets.QGroupBox("Picture")
        form = QtWidgets.QFormLayout(g)
        self.std = QtWidgets.QComboBox()
        for name, val in STANDARDS:
            self.std.addItem(name, val)
        self.pol = QtWidgets.QComboBox()
        for name, val in POLARITY:
            self.pol.addItem(name, val)
        self.pol.setToolTip("Some transmitters send the video upside down in frequency.\n"
                            "Auto works it out from the sync pulses.")
        self.color = QtWidgets.QCheckBox("Colour (when the decoder can)")
        self.audio = QtWidgets.QComboBox()
        for name, val in AUDIO:
            self.audio.addItem(name, val)
        self.audio.setToolTip("FPV transmitters put the camera's microphone on a subcarrier, usually 6.5 MHz.")
        form.addRow("Standard", self.std)
        form.addRow("Polarity", self.pol)
        form.addRow("Audio subcarrier", self.audio)
        form.addRow(self.color)
        lv.addWidget(g)
        hint = QtWidgets.QLabel("Gain is set in the Controls panel (LNA/VGA, amp). Analog FPV video is "
                                "unencrypted; digital systems (DJI, Walksnail, HDZero) can't be watched here.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9e9e9e")
        lv.addWidget(hint)
        h.addWidget(left)

        # ---- right: the picture -----------------------------------------------------
        right = QtWidgets.QVBoxLayout()
        self.video = VideoWidget()
        self.video.set_message(self.error or "Pick a channel and press Watch, or Watch strongest")
        right.addWidget(self.video, 1)
        bar = QtWidgets.QHBoxLayout()
        self.stop_btn = QtWidgets.QPushButton("■ Stop video")
        self.stop_btn.clicked.connect(self.stopRequested.emit)
        self.stop_btn.setEnabled(False)
        self.snap_btn = QtWidgets.QPushButton("📷 Snapshot")
        self.snap_btn.clicked.connect(self.snapshot)
        self.rec_btn = QtWidgets.QPushButton("● Record video")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip(f"Saves an .avi (Motion-JPEG, {REC_FPS:g} frames/s) that plays in VLC.")
        self.rec_btn.toggled.connect(self._record_toggled)
        folder = QtWidgets.QPushButton("Open folder")
        folder.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self._folder())))
        for b in (self.stop_btn, self.snap_btn, self.rec_btn, folder):
            bar.addWidget(b)
        bar.addStretch(1)
        self.stat = QtWidgets.QLabel("")
        bar.addWidget(self.stat)
        right.addLayout(bar)
        h.addLayout(right, 1)

        # settings
        self.band.setCurrentIndex(max(0, min(self.band.count() - 1, int(settings.value("fpv_band", 0) or 0))))
        for combo, key in ((self.std, "fpv_std"), (self.pol, "fpv_pol"), (self.audio, "fpv_audio")):
            combo.setCurrentIndex(int(settings.value(key, 0) or 0))
            combo.currentIndexChanged.connect(self._options)
        self.color.setChecked(str(settings.value("fpv_color", "false")).lower() == "true")
        self.color.toggled.connect(self._options)
        self._fill_channels()
        if self.error:
            for w in (self.scan_btn, self.best_btn, go, self.snap_btn, self.rec_btn):
                w.setEnabled(False)

    # ---- settings / options -------------------------------------------------------
    def _options(self, *_):
        self.settings.setValue("fpv_std", self.std.currentIndex())
        self.settings.setValue("fpv_pol", self.pol.currentIndex())
        self.settings.setValue("fpv_audio", self.audio.currentIndex())
        self.settings.setValue("fpv_color", self.color.isChecked())
        self.optionsChanged.emit()

    def current_options(self) -> dict:
        return {"standard": self.std.currentData(), "invert": self.pol.currentData(),
                "color": self.color.isChecked(), "audio": self.audio.currentData()}

    def _folder(self) -> str:
        d = self.dir_provider() or os.path.expanduser("~")
        os.makedirs(d, exist_ok=True)
        return d

    # ---- channels -----------------------------------------------------------------
    def channels(self) -> list[tuple[str, float]]:
        return list(self.band.currentData() or [])

    def _fill_channels(self, *_):
        self.settings.setValue("fpv_band", self.band.currentIndex())
        chans = self.channels()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(chans))
        for r, (label, hz) in enumerate(chans):
            vals = [label, f"{hz / 1e6:.0f}", ""]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if c == 1:
                    it.setData(QtCore.Qt.UserRole, hz)
                self.table.setItem(r, c, it)
            self._show_level(r, hz)
        self.table.setSortingEnabled(True)

    def _show_level(self, row: int, hz: float):
        lv = self._levels.get(hz)
        it = self.table.item(row, 2)
        if it is None:
            return
        if lv is None:
            it.setText("")
            it.setData(QtCore.Qt.UserRole, -999.0)
            it.setBackground(QtGui.QBrush())
            return
        it.setText(f"{lv:+.0f} dB" + ("  ◀ video?" if lv >= 12 else ""))
        it.setData(QtCore.Qt.UserRole, lv)
        a = int(max(0, min(1, lv / 30)) * 160)
        it.setBackground(QtGui.QColor(40, 120 + a // 2, 40, 40 + a))

    def _row_activated(self, row, _col):
        it = self.table.item(row, 1)
        if it is not None:
            self.watchRequested.emit(float(it.data(QtCore.Qt.UserRole)))

    # ---- auto-scan ----------------------------------------------------------------
    def _auto_toggled(self, on: bool):
        self.auto_btn.setText("■ Stop auto-scan" if on else "📡 Auto-scan")
        self.next_btn.setEnabled(on)
        self.autoToggled.emit(on)

    def set_auto(self, on: bool):
        """Start or stop auto-scan as if the button was pressed."""
        if self.auto_btn.isChecked() != on:
            self.auto_btn.setChecked(on)

    def set_auto_running(self, on: bool):
        """The main window stopped (or started) auto-scan: update the button quietly."""
        self.auto_btn.blockSignals(True)
        self.auto_btn.setChecked(on)
        self.auto_btn.blockSignals(False)
        self.auto_btn.setText("■ Stop auto-scan" if on else "📡 Auto-scan")
        self.next_btn.setEnabled(on)
        if not on:
            self.scan_lbl.setText("")

    def cycle_seconds(self) -> float | None:
        return 15.0 if self.cycle.isChecked() else None

    def show_auto(self, text: str, hits: list[dict]):
        self.scan_lbl.setText(text)
        self._hits_shown = min(self._hits_shown, len(hits))
        for h in hits[self._hits_shown:]:
            ts = _dt.datetime.fromtimestamp(h["time"]).strftime("%H:%M:%S")
            it = QtWidgets.QListWidgetItem(f"{ts}  {h['label']}  {h['hz'] / 1e6:.0f} MHz  {h['above']:+.0f} dB"
                                           + (f"  {h['standard']}" if h.get("standard") else ""))
            it.setData(QtCore.Qt.UserRole, h["hz"])
            self.hits.insertItem(0, it)
        self._hits_shown = len(hits)

    def reset_hits_counter(self):
        self._hits_shown = 0

    def _scan_clicked(self):
        if self.scanning:
            self.scanStopRequested.emit()
        else:
            self._scan(False)

    def _scan(self, then_watch: bool):
        chans = self.channels()
        if chans:
            self.scanRequested.emit(chans, then_watch)

    # ---- called by the main window --------------------------------------------------
    def set_scanning(self, on: bool):
        self.scanning = on
        self.scan_btn.setText("■ Stop scan" if on else "🔍 Scan band")
        self.best_btn.setEnabled(not on and not self.error)
        if on:
            self.video.set_message("Scanning channels…")

    def show_scan(self, results, progress: tuple[int, int], finished: bool):
        """results: [(label, Hz, dBFS, dB above noise)] strongest first."""
        for _lab, hz, _lv, above in results:
            self._levels[hz] = above
        self.table.setSortingEnabled(False)
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 1)
            if it is not None:
                self._show_level(r, float(it.data(QtCore.Qt.UserRole)))
        self.table.setSortingEnabled(True)
        done, total = progress
        if finished:
            if results and results[0][3] >= 8:
                lab, hz, _lv, above = results[0]
                self.scan_lbl.setText(f"Strongest: {lab} ({hz / 1e6:.0f} MHz), {above:+.0f} dB over the noise.")
            else:
                self.scan_lbl.setText("No strong video carrier found on this band.")
            self.table.sortItems(2, QtCore.Qt.DescendingOrder)
        else:
            self.scan_lbl.setText(f"Scanning… {min(done, total)} of {total} channels")

    def set_running(self, hz: float | None, label: str = ""):
        self.running_hz = hz
        self.stop_btn.setEnabled(hz is not None)
        if hz is None:
            self.video.set_overlay("")
            self.video.set_message(self.error or "Stopped")
            self.stat.setText("")
            if self.rec_btn.isChecked():
                self.rec_btn.setChecked(False)
        else:
            self.mhz.setValue(hz / 1e6)
            self.settings.setValue("fpv_mhz", hz / 1e6)
            self._fps_t.clear()
            self.video.set_message("Looking for video…")
            self._label = label

    def update_video(self, frame, stats: dict | None):
        now = time.monotonic()
        if frame is not None:
            self.video.set_image(to_qimage(frame))
            self._last_frame_t = now
            self._fps_t.append(now)
            self._fps_t = [t for t in self._fps_t if now - t < 2.0]
        if self.running_hz is None:
            return
        st = stats or {}
        locked = bool(st.get("locked")) and now - self._last_frame_t < 1.5
        self.video.set_message("" if locked else ("No signal" if now - self._last_frame_t > 1.5 else ""))
        fps = st.get("fps") or (len(self._fps_t) / 2.0)
        parts = [f"{self.running_hz / 1e6:.0f} MHz" + (f" {self._label}" if getattr(self, "_label", "") else "")]
        if locked:
            parts.append(f"{st.get('standard') or ''} {fps:.0f} fps".strip())
        else:
            parts.append("no lock")
        if st.get("inverted"):
            parts.append("inverted")
        if st.get("quality_db") is not None and locked:
            parts.append(f"quality {st['quality_db']:.0f} dB")
        if st.get("carrier_db") is not None:
            parts.append(f"carrier {st['carrier_db']:.0f} dBFS")
        if self._rec is not None:
            parts.append(f"● REC {self._rec.seconds:.0f} s")
        text = " · ".join(parts)
        self.video.set_overlay(text)
        self.stat.setText(text)
        if self._rec is not None and now >= self._rec_next:
            self._rec_next = max(self._rec_next + 1.0 / REC_FPS, now - 0.5)
            self._write_frame()

    # ---- snapshot / recording -----------------------------------------------------------
    def _stem(self, kind: str) -> str:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        mhz = f"_{self.running_hz / 1e6:.0f}MHz" if self.running_hz else ""
        return os.path.join(self._folder(), f"fpv_{kind}_{ts}{mhz}")

    def snapshot(self) -> str | None:
        img = self.video.img
        if img is None:
            return None
        path = self._stem("snapshot") + ".png"
        out = img.scaled(img.height() * 4 // 3, img.height()) if img.width() * 3 != img.height() * 4 else img
        out.save(path, "PNG")
        self.stat.setText(f"Saved {path}")
        return path

    def _record_toggled(self, on: bool):
        if on:
            if self.video.img is None and self.running_hz is None:
                self.rec_btn.setChecked(False)
                return
            h = self.video.img.height() if self.video.img is not None else 480
            h -= h % 2
            self._rec_size = QtCore.QSize(h * 4 // 3 // 2 * 2, h)
            path = self._stem("video") + ".avi"
            self._rec = MjpegAviWriter(path, self._rec_size.width(), self._rec_size.height(), REC_FPS)
            self._rec_next = time.monotonic()
            self.rec_btn.setText("■ Stop recording")
        else:
            if self._rec is not None:
                path = self._rec.path
                self._rec.close()
                self._rec = None
                self.stat.setText(f"Saved {path}")
            self.rec_btn.setText("● Record video")

    def _write_frame(self):
        img = self.video.img
        size = self._rec_size
        if img is None:
            img = QtGui.QImage(size, QtGui.QImage.Format_Grayscale8)
            img.fill(0)
        elif img.size() != size:
            img = img.scaled(size, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
        buf = QtCore.QBuffer()
        buf.open(QtCore.QIODevice.WriteOnly)
        img.convertToFormat(QtGui.QImage.Format_RGB888).save(buf, "JPG", 85)
        self._rec.add_jpeg(bytes(buf.data()))

    def close_recording(self):
        if self.rec_btn.isChecked():
            self.rec_btn.setChecked(False)
