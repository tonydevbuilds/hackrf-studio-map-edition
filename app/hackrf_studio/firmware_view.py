"""Firmware tab: see each radio's firmware and update it with the vendor's own tool."""
from __future__ import annotations

import html
import os
import threading

from PySide6 import QtCore, QtGui, QtWidgets

from . import firmware as fw

INTRO = ("Firmware is the small program inside the radio itself. Updating it can fix bugs and add features. "
         "<b>Don't unplug the radio while it updates.</b> The app's own radio stays off while this runs.")


class FirmwareView(QtWidgets.QWidget):
    releaseRadio = QtCore.Signal()                  # stop the app's stream before touching the radio
    busyChanged = QtCore.Signal(bool)               # keep the radio off while a write runs
    _done = QtCore.Signal(str, str)                 # (what, text): results from worker threads
    _progress = QtCore.Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.busy = False
        self._hackrf_rel: fw.HackrfRelease | None = None
        self._hackrf_info: fw.HackrfInfo | None = None
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Radio"))
        self.radio = QtWidgets.QComboBox()
        for drv, plan in fw.PLANS.items():
            self.radio.addItem(plan.name, drv)
        top.addWidget(self.radio, 1)
        self.btn_read = QtWidgets.QPushButton("Read firmware version")
        self.btn_check = QtWidgets.QPushButton("Check for update")
        self.btn_update = QtWidgets.QPushButton("Update firmware…")
        self.btn_page = QtWidgets.QPushButton("Vendor's firmware page")
        for b in (self.btn_read, self.btn_check, self.btn_update, self.btn_page):
            top.addWidget(b)
        lay.addLayout(top)
        self.steps = QtWidgets.QLabel()
        self.steps.setWordWrap(True)
        self.steps.setTextFormat(QtCore.Qt.RichText)
        self.steps.setOpenExternalLinks(True)
        lay.addWidget(self.steps)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-weight: bold")
        lay.addWidget(self.status)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setPlaceholderText("Messages from the vendor's tool show here.")
        lay.addWidget(self.log, 1)

        self.proc: QtCore.QProcess | None = None
        self.radio.currentIndexChanged.connect(self._radio_changed)
        self.btn_read.clicked.connect(self.read_version)
        self.btn_check.clicked.connect(self.check_update)
        self.btn_update.clicked.connect(self.update_firmware)
        self.btn_page.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.plan().page)))
        self._done.connect(self._on_done)
        self._progress.connect(self._on_progress)
        self._radio_changed(0)

    # ---- helpers ------------------------------------------------------------------------------
    def plan(self) -> fw.Plan:
        return fw.PLANS[self.radio.currentData()]

    def _radio_changed(self, *_):
        p = self.plan()
        items = "".join(f"<li>{html.escape(s)}</li>" for s in p.steps)
        link = f" <a href='{p.page}'>{html.escape(p.page)}</a>" if p.page else ""
        self.steps.setText(f"<ol>{items}</ol>{('Firmware from:' + link) if link else ''}")
        self.btn_read.setEnabled(fw.version_command(p.driver) is not None and not self.busy)
        self.btn_check.setEnabled(p.driver == "hackrf" and not self.busy)
        self.btn_update.setEnabled(p.how in ("auto", "file") and not self.busy)
        self.btn_page.setEnabled(bool(p.page))
        if not _:                                   # called by _set_busy: keep the result text
            return
        if p.how == "none":
            self.status.setText("Nothing to update on this radio.")
        elif p.how == "steps":
            self.status.setText("This radio is updated with the vendor's own updater: follow the steps above.")
        else:
            self.status.setText("")

    def _set_busy(self, on: bool):
        self.busy = on
        self.radio.setEnabled(not on)
        self.busyChanged.emit(on)
        self._radio_changed()

    def _run(self, cmd: list[str], what: str):
        """Run a vendor tool, streaming its output into the log; result arrives in _finished."""
        self.log.appendPlainText("> " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        p = QtCore.QProcess(self)
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(
            lambda: self.log.appendPlainText(bytes(p.readAllStandardOutput()).decode("utf-8", "replace").rstrip()))
        p.finished.connect(lambda code, _st: self._finished(what, code))
        p.errorOccurred.connect(lambda e: e == QtCore.QProcess.FailedToStart and self._finished(what, -1))
        self.proc = p
        p.start(cmd[0], cmd[1:])

    # ---- read ---------------------------------------------------------------------------------
    def read_version(self):
        cmd = fw.version_command(self.plan().driver)
        if not cmd:
            return
        self.releaseRadio.emit()
        self._set_busy(True)
        self.status.setText("Reading the firmware version…")
        self._run(cmd, "read")

    # ---- check (HackRF) -----------------------------------------------------------------------
    def check_update(self):
        self.releaseRadio.emit()
        self._set_busy(True)
        self.status.setText("Reading the HackRF and checking Great Scott Gadgets' latest release…")

        def work():
            info = fw.read_hackrf()
            self._hackrf_info = info
            if not info.found:
                self._done.emit("check", info.error or "No HackRF found.")
                return
            try:
                rel = fw.latest_hackrf()
            except Exception as e:  # noqa: BLE001
                self._done.emit("check", f"{info.board}, firmware {info.firmware}. Couldn't reach GitHub: {e}")
                return
            self._hackrf_rel = rel
            if fw.is_newer(rel.version, info.firmware):
                self._done.emit("check", f"{info.board}: firmware {info.firmware}. Newer firmware {rel.version} "
                                         "is available: press Update firmware…")
            else:
                self._done.emit("check", f"{info.board}: firmware {info.firmware} is up to date "
                                         f"(latest release {rel.version}).")
        threading.Thread(target=work, daemon=True).start()

    # ---- update -------------------------------------------------------------------------------
    def update_firmware(self):
        p = self.plan()
        fw_file = None
        if p.how == "file":
            filt = "Firmware image (*.img)" if p.driver == "bladerf" else "Firmware (*.bin)"
            fw_file, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, f"Pick the {p.name} firmware file", os.path.expanduser("~/Downloads"), filt + ";;All files (*)")
            if not fw_file:
                return
        if p.driver == "hackrf":
            self._update_hackrf()
            return
        try:
            cmd = fw.write_command(p.driver, fw_file)
        except RuntimeError as e:
            QtWidgets.QMessageBox.warning(self, "Firmware", str(e))
            return
        what = os.path.basename(fw_file) if fw_file else "the newest matching firmware"
        if not self._confirm(f"Write {what} to the {p.name}?"):
            return
        self.releaseRadio.emit()
        self._set_busy(True)
        self.status.setText(f"Updating the {p.name}… don't unplug it.")
        self._run(cmd, "write")

    def _confirm(self, question: str) -> bool:
        r = QtWidgets.QMessageBox.question(
            self, "Update firmware",
            f"{question}\n\nThis replaces the program inside the radio and can't be undone from the app. "
            "Keep the radio plugged in until it says it's done.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        return r == QtWidgets.QMessageBox.Yes

    def _update_hackrf(self):
        info, rel = self._hackrf_info, self._hackrf_rel
        if info is None or rel is None or not info.found:
            QtWidgets.QMessageBox.information(self, "Firmware", "Press Check for update first.")
            return
        if info.board not in fw.HACKRF_BOARD_FILES:
            QtWidgets.QMessageBox.warning(self, "Firmware", f"No firmware file is known for '{info.board}'. "
                                          f"See {fw.HACKRF_DFU_HELP}")
            return
        older = not fw.is_newer(rel.version, info.firmware)
        q = (f"Write HackRF firmware {rel.version} to your {info.board} (it has {info.firmware} now)?"
             + ("\n\nIt is not newer than what you have." if older else ""))
        if not self._confirm(q):
            return
        self.releaseRadio.emit()
        self._set_busy(True)
        self.bar.setVisible(True)
        self.status.setText(f"Downloading HackRF firmware {rel.version}…")
        board = info.board

        def work():
            try:
                path = fw.prepare_hackrf_update(rel, board, progress=lambda d, t: self._progress.emit(d, t))
                self._done.emit("hackrf_ready", path)
            except Exception as e:  # noqa: BLE001
                self._done.emit("error", f"Couldn't get the firmware: {e}")
        threading.Thread(target=work, daemon=True).start()

    # ---- results ------------------------------------------------------------------------------
    def _on_progress(self, done: int, total: int):
        if total:
            self.bar.setValue(int(done * 100 / total))

    def _on_done(self, what: str, text: str):
        self.bar.setVisible(False)
        if what == "hackrf_ready":
            try:
                cmd = fw.write_command("hackrf", text)
            except RuntimeError as e:
                self._on_done("error", str(e))
                return
            self.status.setText("Writing the firmware to the HackRF… don't unplug it (about 30 seconds).")
            self._run(cmd, "write")
            return
        self.status.setText(text)
        self.log.appendPlainText(text)
        self._set_busy(False)

    def _finished(self, what: str, code: int):
        self.proc = None
        p = self.plan()
        if what == "read":
            self.status.setText("Done." if code == 0 else f"The tool stopped with code {code}: see the messages.")
        elif code == 0:
            again = ("Press the HackRF's RESET button, or unplug it and plug it back in, then press "
                     "Read firmware version.") if p.driver == "hackrf" else "Unplug the radio and plug it back in."
            self.status.setText(f"Firmware written. {again}")
        else:
            extra = (f" If the HackRF no longer starts, recover it in DFU mode: {fw.HACKRF_DFU_HELP}"
                     if p.driver == "hackrf" else "")
            self.status.setText(f"The update failed (code {code}): see the messages below.{extra}")
        self._set_busy(False)

    def shutdown(self):
        if self.proc is not None and self.busy:
            # never kill a firmware write half way; reading can stop
            return False
        if self.proc is not None:
            self.proc.kill()
        return True
