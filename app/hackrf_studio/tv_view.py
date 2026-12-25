"""Digital TV tab: watch free over-the-air ATSC 1.0 TV inside the app.

The GNU Radio library's ATSC receiver (run headless from radioconda) demodulates the
channel and sends the MPEG transport stream to udp://127.0.0.1:1234; this tab plays it
with Qt Multimedia.  It also plays saved .ts files and any stream address.
The app emits releaseRadio() first so GNU Radio can open the HackRF.
"""
from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from . import tv

INTRO = ("<b>Digital TV</b> plays free over-the-air TV stations (ATSC 1.0, the US / Canada / Mexico "
         "standard) right here. Pick the station's <b>RF channel</b> (look it up on rabbitears.info or the "
         "FCC DTV maps: it's often different from the number on screen) and press <i>▶ Watch</i>. "
         "GNU Radio (radioconda) does the demodulating; this tab shows the picture and plays the sound. "
         "It can also play saved .ts recordings. ATSC 3.0 (NextGen TV) channels can't be played.")
HELP = ("Needs a decent antenna and a strong station: the picture only appears when the signal is clean "
        "(no snow like analog TV, it's all or nothing). Decoding 8VSB is heavy work for the CPU; give it "
        "20-30 seconds to lock. The ATSC pilot shows as a thin line 0.31 MHz above the channel's lower "
        "edge on the spectrum: if you can see it, the station is there.")


class _Screen(QtWidgets.QWidget):
    """Draws the newest video frame, letterboxed (a plain widget so every style and screenshot sees it)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img = None
        self.setMinimumHeight(240)
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent)

    def show_frame(self, frame) -> None:
        if frame.isValid():
            self.img = frame.toImage()
            self.update()

    def clear(self) -> None:
        self.img = None
        self.update()

    def paintEvent(self, _ev):
        from PySide6 import QtGui
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtCore.Qt.black)
        if self.img is not None and not self.img.isNull():
            sz = self.img.size().scaled(self.size(), QtCore.Qt.KeepAspectRatio)
            r = QtCore.QRect(QtCore.QPoint(0, 0), sz)
            r.moveCenter(self.rect().center())
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            p.drawImage(r, self.img)
        else:
            p.setPen(QtGui.QColor(110, 110, 110))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "No picture")
        p.end()


def _player_classes():
    from PySide6 import QtMultimedia, QtMultimediaWidgets
    return QtMultimedia, QtMultimediaWidgets


class TvView(QtWidgets.QWidget):
    releaseRadio = QtCore.Signal()

    def __init__(self, settings: QtCore.QSettings | None = None, companion=None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.companion = companion or (lambda: None)       # callable -> path or None (may ask the user)
        self.procs: list[QtCore.QProcess] = []
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        intro.setOpenExternalLinks(True)
        lay.addWidget(intro)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("RF channel"))
        self.chan = QtWidgets.QComboBox()
        for c in tv.CHANNELS:
            band = "VHF" if c <= 13 else "UHF"
            self.chan.addItem(f"{c}  ({band}, {tv.channel_low_edge(c) / 1e6:.0f}–{tv.channel_low_edge(c) / 1e6 + 6:.0f} MHz)", c)
        try:
            last = int(settings.value("tv_channel", 14)) if settings is not None else 14
        except (TypeError, ValueError):
            last = 14
        self.chan.setCurrentIndex(max(0, self.chan.findData(last)))
        bar.addWidget(self.chan)
        self.btn_watch = QtWidgets.QPushButton("▶ Watch")
        self.btn_stop = QtWidgets.QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_snap = QtWidgets.QPushButton("📷 Snapshot")
        self.btn_file = QtWidgets.QPushButton("Play a .ts file…")
        self.btn_url = QtWidgets.QPushButton("Play a stream address…")
        bar.addWidget(self.btn_watch)
        bar.addWidget(self.btn_stop)
        bar.addStretch(1)
        bar.addWidget(QtWidgets.QLabel("Volume"))
        self.vol = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(70)
        self.vol.setMaximumWidth(140)
        bar.addWidget(self.vol)
        bar.addWidget(self.btn_snap)
        bar.addWidget(self.btn_file)
        bar.addWidget(self.btn_url)
        lay.addLayout(bar)
        gbar = QtWidgets.QHBoxLayout()

        def _num(key, default, lo, hi, step, tip):
            b = QtWidgets.QSpinBox()
            b.setRange(lo, hi)
            b.setSingleStep(step)
            b.setSuffix(" dB")
            try:
                v = int(settings.value(key, default)) if settings is not None else default
            except (TypeError, ValueError):
                v = default
            b.setValue(max(lo, min(hi, v)))
            b.setToolTip(tip)
            return b
        self.amp = QtWidgets.QCheckBox("Amp (+14 dB)")
        self.amp.setChecked(bool(settings is not None and str(settings.value("tv_amp", "false")).lower() == "true"))
        self.amp.setToolTip("The HackRF's front-end amplifier. Turn it on only for weak, far-away stations; "
                            "near a transmitter it overloads and the decoder can't lock.")
        self.if_gain = _num("tv_if_gain", 32, 0, 40, 8, "LNA (IF) gain, 0-40 dB in 8 dB steps")
        self.bb_gain = _num("tv_bb_gain", 24, 0, 62, 2, "VGA (baseband) gain, 0-62 dB in 2 dB steps")
        gbar.addWidget(QtWidgets.QLabel("Gain:"))
        gbar.addWidget(self.amp)
        gbar.addWidget(QtWidgets.QLabel("LNA"))
        gbar.addWidget(self.if_gain)
        gbar.addWidget(QtWidgets.QLabel("VGA"))
        gbar.addWidget(self.bb_gain)
        gbar.addWidget(QtWidgets.QLabel("(changes apply when you press Watch)"))
        gbar.addStretch(1)
        lay.addLayout(gbar)
        self.status = QtWidgets.QLabel("Not playing.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        QtMultimedia, _w = _player_classes()
        self.video = _Screen()
        self.sink = QtMultimedia.QVideoSink(self)
        self.sink.videoFrameChanged.connect(self.video.show_frame)
        self.player = QtMultimedia.QMediaPlayer(self)
        self.audio = QtMultimedia.QAudioOutput(self)
        self.audio.setVolume(0.7)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.sink)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.video)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setPlaceholderText("Messages from the GNU Radio receiver show here.")
        split.addWidget(self.log)
        split.setSizes([600, 120])
        lay.addWidget(split, 1)
        help_ = QtWidgets.QLabel(HELP)
        help_.setWordWrap(True)
        help_.setStyleSheet("color: gray;")
        lay.addWidget(help_)

        self.btn_watch.clicked.connect(self.watch)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_file.clicked.connect(self._play_file)
        self.btn_snap.clicked.connect(self._snapshot)
        self.btn_url.clicked.connect(self._play_url)
        self.vol.valueChanged.connect(lambda v: self.audio.setVolume(v / 100))
        self.player.errorOccurred.connect(lambda _e, s: self.status.setText(f"Player: {s}"))
        self.player.mediaStatusChanged.connect(self._media_status)
        self.retry = QtCore.QTimer(self)
        self.retry.setInterval(3000)
        self.retry.timeout.connect(self._kick_player)

    # ---- playing ----------------------------------------------------------------------------
    def play(self, url: QtCore.QUrl, what: str) -> None:
        self.player.stop()
        self.player.setSource(url)
        self.player.play()
        self.btn_stop.setEnabled(True)
        self.status.setText(f"Playing {what}…")

    def _play_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Play a TV recording", os.path.expanduser("~"),
                                                     "MPEG transport stream (*.ts *.mts *.m2ts);;All files (*)")
        if p:
            self.play(QtCore.QUrl.fromLocalFile(p), os.path.basename(p))

    def _snapshot(self):
        if self.video.img is None:
            return
        import datetime as _dt
        pics = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.PicturesLocation) or os.path.expanduser("~")
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the picture", os.path.join(pics, f"tv_{_dt.datetime.now():%Y%m%d_%H%M%S}.png"), "PNG (*.png)")
        if p:
            if self.video.img.save(p):
                self.status.setText(f"Saved the picture to {p}")
            else:
                QtWidgets.QMessageBox.warning(self, "Snapshot", f"Couldn't save the picture to\n{p}")

    def _play_url(self):
        u, ok = QtWidgets.QInputDialog.getText(self, "Play a stream", "Stream address:", text=tv.STREAM_URL)
        if ok and u.strip():
            self.play(QtCore.QUrl(u.strip()), u.strip())

    def _media_status(self, st):
        QtMultimedia, _ = _player_classes()
        S = QtMultimedia.QMediaPlayer.MediaStatus
        if st in (S.BufferedMedia, S.LoadedMedia) and self.procs:
            self.status.setText(f"Watching RF channel {self.chan.currentData()}.")
            self.retry.stop()

    def _kick_player(self):
        """While the receiver is still locking, keep asking the player to open the stream."""
        QtMultimedia, _ = _player_classes()
        if self.player.mediaStatus() not in (QtMultimedia.QMediaPlayer.MediaStatus.BufferedMedia,
                                             QtMultimedia.QMediaPlayer.MediaStatus.BufferingMedia):
            self.player.stop()
            self.player.setSource(QtCore.QUrl(tv.STREAM_URL))
            self.player.play()

    # ---- receiver ---------------------------------------------------------------------------
    def watch(self):
        rf = int(self.chan.currentData())
        if self.settings is not None:
            self.settings.setValue("tv_channel", rf)
        comp = self.companion()
        if comp is None:
            self.status.setText("Digital TV needs GNU Radio (radioconda): see the GNU Radio menu.")
            return
        try:
            gains = (14 if self.amp.isChecked() else 0, self.if_gain.value(), self.bb_gain.value())
            if self.settings is not None:
                self.settings.setValue("tv_amp", self.amp.isChecked())
                self.settings.setValue("tv_if_gain", self.if_gain.value())
                self.settings.setValue("tv_bb_gain", self.bb_gain.value())
            cmds, work = tv.receiver_command(comp, tv.channel_center(rf), gains)
        except FileNotFoundError as e:
            self.status.setText(str(e))
            return
        self.stop()
        self.releaseRadio.emit()
        self.log.clear()
        self.lock = tv.LockMonitor(rf)
        self._partial = ""
        self._run_chain(cmds, work, comp)
        self.btn_watch.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.status.setText(f"Starting the GNU Radio ATSC receiver on RF channel {rf} "
                            f"({tv.channel_center(rf) / 1e6:.0f} MHz)… give it 20-30 s to lock.")
        self.player.setSource(QtCore.QUrl(tv.STREAM_URL))
        self.player.play()
        self.retry.start()

    def _run_chain(self, cmds: list[list[str]], work: str, comp: str):
        if not cmds:
            return
        from . import grc
        p = QtCore.QProcess(self)
        p.setWorkingDirectory(work)
        env = QtCore.QProcessEnvironment()
        for k, v in grc.clean_env(comp).items():
            env.insert(k, v)
        p.setProcessEnvironment(env)
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(
            lambda p=p: self._receiver_output(bytes(p.readAllStandardOutput()).decode("utf-8", "replace")))
        rest = cmds[1:]

        def done(code, _st, p=p):
            if p in self.procs:
                self.procs.remove(p)
            if rest and code == 0:
                self._run_chain(rest, work, comp)
                return
            self.retry.stop()
            self.player.stop()
            if code != 0:
                self.status.setText(f"The GNU Radio receiver stopped (exit code {code}): see the messages below.")
            else:
                self.status.setText("The GNU Radio receiver finished.")
            self._stopped_ui()

        def failed(err, p=p):
            if err != QtCore.QProcess.FailedToStart:
                return                                  # crashes and exits arrive through finished
            if p in self.procs:
                self.procs.remove(p)
            self.retry.stop()
            self.player.stop()
            self.log.appendPlainText(f"Couldn't start {cmds[0][0]}: {p.errorString()}")
            self.status.setText("The GNU Radio receiver couldn't start: see the messages below.")
            self._stopped_ui()
        p.finished.connect(done)
        p.errorOccurred.connect(failed)
        self.procs.append(p)
        p.start(cmds[0][0], cmds[0][1:])

    def _receiver_output(self, text: str) -> None:
        """Receiver messages: status lines drive the status, start-up noise is dropped, the rest is logged."""
        text = getattr(self, "_partial", "") + text.replace("\r\n", "\n")
        lines = text.split("\n")
        self._partial = lines.pop()               # an unfinished line waits for the rest
        keep = []
        for ln in lines:
            st = tv.parse_status(ln)
            if st is not None:
                if getattr(self, "lock", None) is not None and self.procs:
                    msg = self.lock.feed(st)
                    QtMultimedia, _ = _player_classes()
                    playing = self.player.mediaStatus() in (QtMultimedia.QMediaPlayer.MediaStatus.BufferedMedia,
                                                            QtMultimedia.QMediaPlayer.MediaStatus.LoadedMedia)
                    if playing and self.lock.state in ("locked", "weak"):
                        msg = f"Watching RF channel {self.chan.currentData()}: " \
                              f"{self.lock.good_pct:.0f}% good packets."
                    self.status.setText(msg)
                continue
            if not tv.is_noise(ln):
                keep.append(ln.rstrip())
        if keep:
            self.log.appendPlainText("\n".join(keep))

    def stop(self):
        self.retry.stop()
        for p in list(self.procs):
            for sig in (p.finished, p.errorOccurred):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
            p.kill()
            p.waitForFinished(2000)
        self.procs.clear()
        self.player.stop()
        self.video.clear()
        self._stopped_ui()
        self.status.setText("Stopped.")

    def _stopped_ui(self):
        self.retry.stop()
        self.btn_watch.setEnabled(True)
        self.btn_stop.setEnabled(bool(self.procs) or self.player.playbackState() != self.player.PlaybackState.StoppedState)
