"""Transmit tab: pick what to send, check it, send it.  All limits live in transmit.py."""
from __future__ import annotations

import math
import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import transmit as tx
from .decoders import sstv

ABOUT = ("Sends ham radio signals with your call sign, or one press of your own fixed-code remote. "
         "It starts switched off every time the app opens. You need a ham license for the ham bands.")
RED = "background:#c62828; color:white; font-weight:bold; padding:6px; border-radius:4px"
LIMITS = [("10 seconds", 10), ("30 seconds", 30), ("1 minute", 60), ("2 minutes", 120), ("5 minutes", 300)]

MORSE, VOICE, PICTURE, FT8, RTTY, APRS, REMOTE = range(7)
# name, usual frequency (MHz), ways to send it, hint for the text box
KINDS = [
    ("Morse code", 7.040, ["CW"], "CQ CQ CQ"),
    ("Voice", 146.520, ["FM", "USB", "LSB"], ""),
    ("Picture (slow-scan TV)", 145.500, ["FM", "USB", "LSB"], ""),
    ("FT8 message", 14.074, ["USB"], "CQ {call} FN42"),
    ("Radioteletype (RTTY)", 14.085, ["LSB"], "CQ CQ CQ"),
    ("APRS status", 144.390, ["FM"], "Hello from HackRF Studio 2"),
    ("My own remote (.sub file)", 433.920, ["On/off (AM)"], ""),
]


class Recorder:
    """Microphone to 48 kHz samples."""

    def __init__(self, seconds: float):
        import sounddevice as sd
        self.blocks: list[np.ndarray] = []
        self.left = int(seconds * tx.AUDIO_FS)
        self.stream = sd.InputStream(samplerate=tx.AUDIO_FS, channels=1, dtype="float32", callback=self._take)
        self.stream.start()

    def _take(self, data, _frames, _time, _status):
        if self.left > 0:
            self.blocks.append(data[:self.left, 0].copy())
            self.left -= len(data)

    def finish(self) -> np.ndarray:
        self.stream.stop()
        self.stream.close()
        return np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)


def fit_picture(path: str, fmt: str) -> np.ndarray:
    """An image file, cropped to fill the picture format."""
    img = QtGui.QImageReader(path)
    img.setAutoTransform(True)
    im = img.read()
    if im.isNull():
        raise tx.TransmitError("That picture can't be opened.")
    m = sstv.BY_NAME[fmt]
    im = im.scaled(m.width, m.height, QtCore.Qt.KeepAspectRatioByExpanding, QtCore.Qt.SmoothTransformation)
    im = im.copy((im.width() - m.width) // 2, (im.height() - m.height) // 2, m.width, m.height)
    im = im.convertToFormat(QtGui.QImage.Format_RGB888)
    return np.frombuffer(im.constBits(), np.uint8).reshape(m.height, im.bytesPerLine())[:, :3 * m.width] \
        .reshape(m.height, m.width, 3).copy()


class TransmitView(QtWidgets.QWidget):
    deviceNeeded = QtCore.Signal()              # stop receiving: the HackRF does one thing at a time
    stateChanged = QtCore.Signal(bool)          # sending started / ended

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.practice = True                    # set by the app: no HackRF picked, so nothing is sent
        self.job: tx.Transmission | None = None
        self.recorder: Recorder | None = None
        self.voice = np.zeros(0, np.float32)
        self.path = ""
        self.remote_file = ""
        self._asked = False                     # the first send of a session is confirmed
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self._build()
        self._kind_changed()
        self._arm(False)

    # ---- layout ------------------------------------------------------------------------
    def _build(self):
        v = QtWidgets.QVBoxLayout(self)
        about = QtWidgets.QLabel(ABOUT)
        about.setWordWrap(True)
        v.addWidget(about)
        self.sign = QtWidgets.QLabel("Not sending")
        self.sign.setAlignment(QtCore.Qt.AlignCenter)
        v.addWidget(self.sign)

        row = QtWidgets.QHBoxLayout()
        self.arm_chk = QtWidgets.QCheckBox("Turn on transmit")
        self.arm_chk.toggled.connect(self._arm)
        row.addWidget(self.arm_chk)
        row.addSpacing(20)
        row.addWidget(QtWidgets.QLabel("Call sign"))
        self.call = QtWidgets.QLineEdit(str(self.settings.value("tx_call", "") or ""))
        self.call.setMaximumWidth(110)
        self.call.setPlaceholderText("K1ABC")
        self.call.editingFinished.connect(
            lambda: self.settings.setValue("tx_call", self.call.text().strip().upper()))
        row.addWidget(self.call)
        row.addStretch(1)
        v.addLayout(row)

        self.panel = QtWidgets.QGroupBox("What to send")
        f = QtWidgets.QFormLayout(self.panel)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems([k[0] for k in KINDS])
        self.kind.currentIndexChanged.connect(self._kind_changed)
        f.addRow("Signal", self.kind)
        self.pages = QtWidgets.QStackedWidget()
        self.text = QtWidgets.QLineEdit()
        self.pages.addWidget(self.text)
        self.pages.addWidget(self._voice_page())
        self.pages.addWidget(self._picture_page())
        self.pages.addWidget(self._remote_page())
        self.pages.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        f.addRow("Content", self.pages)
        self.freq = QtWidgets.QDoubleSpinBox()
        self.freq.setRange(1.0, 6000.0)
        self.freq.setDecimals(4)
        self.freq.setSuffix(" MHz")
        f.addRow("Frequency", self.freq)
        self.mode = QtWidgets.QComboBox()
        f.addRow("Mode", self.mode)
        power = QtWidgets.QHBoxLayout()
        self.gain = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gain.setRange(0, tx.MAX_GAIN)
        self.gain_lbl = QtWidgets.QLabel()
        self.gain_lbl.setMinimumWidth(90)
        self.gain.valueChanged.connect(
            lambda n: self.gain_lbl.setText("0 dB (lowest)" if n == 0 else f"{n} dB"))
        self.gain_lbl.setText("0 dB (lowest)")
        self.amp = QtWidgets.QCheckBox("Amplifier (+14 dB)")
        self.amp.setToolTip("Never turn this on with a strong transmitter nearby or without an antenna or dummy load.")
        for w in (self.gain, self.gain_lbl, self.amp):
            power.addWidget(w)
        f.addRow("Power", power)
        self.limit = QtWidgets.QComboBox()
        for name, s in LIMITS:
            self.limit.addItem(name, s)
        self.limit.setCurrentIndex(1)
        f.addRow("Stop after", self.limit)
        v.addWidget(self.panel)

        row = QtWidgets.QHBoxLayout()
        self.send_btn = QtWidgets.QPushButton("Send")
        self.send_btn.clicked.connect(self.send)
        self.stop_btn = QtWidgets.QPushButton("■ Stop sending")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        row.addWidget(self.send_btn, 1)
        row.addWidget(self.stop_btn, 1)
        v.addLayout(row)
        self.msg = QtWidgets.QLabel("")
        self.msg.setWordWrap(True)
        v.addWidget(self.msg)
        v.addStretch(1)

    def _voice_page(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        self.rec_btn = QtWidgets.QPushButton("● Record")
        self.rec_btn.clicked.connect(self.toggle_record)
        self.voice_lbl = QtWidgets.QLabel("Record first, then press Send. Your call sign is added in Morse.")
        h.addWidget(self.rec_btn)
        h.addWidget(self.voice_lbl, 1)
        return w

    def _picture_page(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        b = QtWidgets.QPushButton("Choose picture…")
        b.clicked.connect(self._pick_picture)
        self.format = QtWidgets.QComboBox()
        for m in sorted(sstv.MODES, key=lambda m: m.groups * m.period):
            self.format.addItem(f"{m.name}, {m.groups * m.period:.0f} s", m.name)
        self.format.setCurrentIndex(self.format.findData("Robot 36"))
        self.picture_lbl = QtWidgets.QLabel("No picture chosen")
        for x in (b, self.format, self.picture_lbl):
            h.addWidget(x, 1 if x is self.picture_lbl else 0)
        return w

    def _remote_page(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        b = QtWidgets.QPushButton("Choose .sub file…")
        b.clicked.connect(self._pick_remote)
        self.remote_lbl = QtWidgets.QLabel("A RAW recording of your own fixed-code remote. "
                                           "Rolling codes (most cars and garage doors) are refused.")
        self.remote_lbl.setWordWrap(True)
        h.addWidget(b)
        h.addWidget(self.remote_lbl, 1)
        return w

    # ---- choices -------------------------------------------------------------------------
    def _kind_changed(self):
        k = self.kind.currentIndex()
        _name, mhz, modes, hint = KINDS[k]
        self.pages.setCurrentIndex({VOICE: 1, PICTURE: 2, REMOTE: 3}.get(k, 0))
        self.text.setPlaceholderText(hint.format(call=self.call.text().strip().upper() or "K1ABC"))
        self.text.clear()
        self.freq.setValue(mhz)
        self.freq.setReadOnly(k == REMOTE)
        self.mode.clear()
        self.mode.addItems(modes)
        self.mode.setEnabled(len(modes) > 1)
        self.gain.setMaximum(tx.REMOTE_MAX_GAIN if k == REMOTE else tx.MAX_GAIN)
        self.gain.setValue(0)
        self.amp.setChecked(False)
        self.amp.setEnabled(k != REMOTE)
        self.msg.setText("")

    def _pick_picture(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Picture to send", str(self.settings.value("rec_dir", "") or ""),
            "Pictures (*.png *.jpg *.jpeg *.bmp *.gif)")
        if path:
            self.path = path
            self.picture_lbl.setText(os.path.basename(path))

    def _pick_remote(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Your own remote", str(self.settings.value("rec_dir", "") or ""), "Flipper Sub-GHz (*.sub)")
        if path:
            self.set_remote(path)

    def set_remote(self, path: str):
        self.remote_file = ""
        try:
            sig, hz = tx.own_remote(path)
        except (OSError, ValueError) as e:
            self.remote_lbl.setText(str(e))
            return
        self.remote_file = path
        self.freq.setValue(hz / 1e6)
        self.remote_lbl.setText(f"{os.path.basename(path)}: {sig.what}")

    def toggle_record(self):
        if self.recorder is not None:
            self._end_record()
            return
        try:
            self.recorder = Recorder(self.limit.currentData())
        except Exception as e:  # noqa: BLE001 - no microphone, no PortAudio
            self.msg.setText(f"Couldn't record: {e}")
            return
        self.rec_btn.setText("■ Stop recording")
        self.timer.start()

    def _end_record(self):
        rec, self.recorder = self.recorder, None
        self.voice = rec.finish()
        self.rec_btn.setText("● Record again")
        self.voice_lbl.setText(f"{self.voice.size / tx.AUDIO_FS:.1f} s recorded")

    # ---- sending ----------------------------------------------------------------------------
    def _arm(self, on: bool):
        if not on:
            self.stop()
        self.panel.setEnabled(on)
        self.send_btn.setEnabled(on and self.job is None)

    def _signal(self) -> tx.Signal:
        k, call, text, mode = self.kind.currentIndex(), self.call.text(), self.text.text(), self.mode.currentText()
        if k == MORSE:
            return tx.morse(text, call)
        if k == VOICE:
            if self.recorder is not None:
                self._end_record()
            return tx.voice(self.voice, call, mode)
        if k == PICTURE:
            if not self.path:
                raise tx.TransmitError("Choose a picture first.")
            fmt = self.format.currentData()
            return tx.picture(fit_picture(self.path, fmt), fmt, call, mode)
        if k == FT8:
            return tx.ft8_message(text, call)
        if k == RTTY:
            return tx.teletype(text, call)
        if k == APRS:
            return tx.aprs_status(text, call)
        if not self.remote_file:
            raise tx.TransmitError("Choose the .sub file of your own remote first.")
        return tx.own_remote(self.remote_file)[0]

    def _confirm(self, sig: tx.Signal, hz: float) -> bool:
        """Ask before the first ham signal of a session, and before every remote."""
        remote = sig.use == "remote"
        if self.practice or self._asked and not remote:
            return True
        text = f"<b>{sig.what}</b> on {hz / 1e6:.4f} MHz for {sig.seconds:.0f} s, at {self.gain.value()} dB"
        text += " with the amplifier" if self.amp.isChecked() else ""
        text += ("<br><br>Only send this if the remote and what it opens are yours."
                 if remote else "<br><br>Is an antenna for this band or a dummy load connected? The HackRF also "
                 "sends weaker copies on multiples of the frequency, so use a filter with an antenna.")
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Send this over the air?", text, parent=self)
        yes = box.addButton("It's mine, send it" if remote else "Send it", QtWidgets.QMessageBox.AcceptRole)
        box.setDefaultButton(box.addButton(QtWidgets.QMessageBox.Cancel))
        box.exec()
        ok = box.clickedButton() is yes
        self._asked = self._asked or (ok and not remote)
        return ok

    def send(self):
        if self.job is not None or not self.arm_chk.isChecked():
            return
        self.msg.setText("")
        hz, gain, amp, limit = self.freq.value() * 1e6, self.gain.value(), self.amp.isChecked(), self.limit.currentData()
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                sig = self._signal()
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            tx.check(sig, hz, gain, amp, limit)
        except (OSError, ValueError) as e:
            self.msg.setText(str(e))
            return
        if not self._confirm(sig, hz):
            return
        self.deviceNeeded.emit()
        at = tx.next_ft8_slot() if self.kind.currentIndex() == FT8 else None
        self.job = tx.Transmission(sig, hz, gain, amp, limit, start_at=at,
                                   sender=tx.PracticeSender if self.practice else tx.HackRFSender).start()
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.timer.start()
        self._tick()
        self.stateChanged.emit(True)

    def is_running(self) -> bool:
        return self.job is not None

    def stop(self):
        if self.job is not None:
            self.job.stop()
            self._ended()

    def _ended(self):
        job, self.job = self.job, None
        self.sign.setText("Not sending")
        self.sign.setStyleSheet("")
        self.stop_btn.setEnabled(False)
        self.send_btn.setEnabled(self.arm_chk.isChecked())
        if job.error:
            self.msg.setText(job.error)
        elif job.stopped_early:
            self.msg.setText("Stopped.")
        else:
            self.msg.setText(f"{job.sig.what}: done, {job.sig.seconds:.0f} s"
                             + (". Practice only, nothing went out." if self.practice else "."))
        self.stateChanged.emit(False)

    def on_air_text(self) -> str:
        """For the sign here and in the status bar; empty when nothing is being sent."""
        j = self.job
        if j is None:
            return ""
        if not j.on_air:
            wait = math.ceil(j.start_at - time.time()) if j.start_at else 0
            return f"Sends in {wait} s" if wait > 0 else "Starting…"
        what = "PRACTICE, nothing is sent" if self.practice else "● ON THE AIR"
        return f"{what}  {j.freq / 1e6:.4f} MHz  {j.sent_s:.0f} of {j.sig.seconds:.0f} s"

    def _tick(self):
        if self.recorder is not None:
            left = self.recorder.left / tx.AUDIO_FS
            self.voice_lbl.setText(f"Recording… {max(left, 0):.0f} s left")
            if left <= 0:
                self._end_record()
        if self.job is not None:
            if self.job.done:
                self._ended()
            else:
                self.sign.setText(self.on_air_text())
                self.sign.setStyleSheet(RED)
        if self.job is None and self.recorder is None:
            self.timer.stop()
