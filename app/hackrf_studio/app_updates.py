"""Check for, download and install updates; the radio stays off meanwhile.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import os
import threading
import time
from PySide6 import QtCore, QtGui, QtWidgets
from . import __version__, edition, updater


class UpdatesMixin:
    def check_updates(self, quiet: bool):
        if getattr(self, "_checking", False) or (quiet and self.night is not None):
            return
        self._checking = True
        if not quiet:
            self.status("Checking for updates…")

        def work():
            try:
                rel = updater.latest_release()
                self._updateFound.emit(rel, quiet)
            except Exception as e:
                self._updateFailed.emit(f"{type(e).__name__}: {e}", quiet)
        threading.Thread(target=work, daemon=True).start()

    def _report_last_update(self) -> bool:
        """Says so if the last update didn't work. True if it is being installed again right now."""
        if not (updater.is_frozen() and os.name == "nt"):
            return False
        r = updater.check_last_update()
        if r is None:
            return False
        if r.status == "ok":
            updater.clear_pending_update()
            self.status(f"Updated to {__version__}.", 10000)
            return False
        choice = self._ask_update_problem(updater.describe_problem(r))
        if choice == "page":
            updater.clear_pending_update()       # the user takes it from here
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(updater.RELEASES_PAGE))
            return False
        if choice != "retry":
            # a half-copied or still running update must come up again on the next start; after
            # the others this copy is simply the old version, and the daily check offers the update
            if r.status not in ("incomplete", "unfinished"):
                updater.clear_pending_update()
            return False
        if r.can_retry_from_disk():
            self._install_and_quit(r.new_dir, r.expected)
            return True
        self._reinstall = True
        self.check_updates(quiet=False)
        return True

    def _ask_update_problem(self, text: str) -> str:
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Update didn't finish", text, parent=self)
        retry = box.addButton("Try again", QtWidgets.QMessageBox.AcceptRole)
        page = box.addButton("Open the releases page", QtWidgets.QMessageBox.ActionRole)
        later = box.addButton("Not now", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(retry)
        box.setEscapeButton(later)
        box.exec()
        return {retry: "retry", page: "page"}.get(box.clickedButton(), "later")

    def _on_update_failed(self, msg: str, quiet: bool):
        self._checking = False
        reinstall, self._reinstall = self._reinstall, False
        if not quiet or reinstall:
            QtWidgets.QMessageBox.warning(self, "Check for updates", f"Couldn't reach GitHub.\n\n{msg}")

    def _on_update_found(self, rel, quiet: bool):
        self._checking = False
        self.settings.setValue("last_update_check", time.time())
        # "Try again" after a failed update: also when this version is only partly installed
        reinstall, self._reinstall = self._reinstall, False
        if reinstall and rel.asset_url and not updater.is_newer(__version__, rel.version):
            self._start_download(rel)
            return
        if not updater.is_newer(rel.version) and not reinstall:
            if not quiet:
                QtWidgets.QMessageBox.information(
                    self, "Check for updates", f"You have the latest version ({__version__}).")
            return
        notes = rel.notes[:1500] or "(no notes)"
        if not (updater.is_frozen() and os.name == "nt" and rel.asset_url):
            r = QtWidgets.QMessageBox.question(
                self, "Update available",
                f"{edition.APP_NAME} {rel.version} is available (you have {__version__}).\n\n{notes}\n\n"
                "Open the download page?")
            if r == QtWidgets.QMessageBox.Yes:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl(rel.page_url))
            return
        size = f" ({rel.asset_size / 1e6:.0f} MB)" if rel.asset_size else ""
        r = QtWidgets.QMessageBox.question(
            self, "Update available",
            f"{edition.APP_NAME} {rel.version} is available (you have {__version__}).\n\n{notes}\n\n"
            f"Download{size} and install it now? The app restarts when it's done.")
        if r == QtWidgets.QMessageBox.Yes:
            self._start_download(rel)

    def _start_download(self, rel):
        self._dl_cancel = False
        self._dl_version = rel.version
        dlg = QtWidgets.QProgressDialog("Downloading update…", "Cancel", 0, 100, self)
        dlg.setWindowTitle(f"{edition.APP_NAME} update")
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.canceled.connect(lambda: setattr(self, "_dl_cancel", True))
        self._dl_dialog = dlg
        dest = os.path.join(updater.tempfile.gettempdir(), updater.ASSET_NAME)
        # The radio must never start during the download. Stop it, and keep it stopped
        # (no start-up FM, no auto-recovery, Start greyed out) until the update is done or cancelled.
        self._set_updating(True)
        self._dl_t0, self._dl_last = time.monotonic(), (time.monotonic(), 0)

        def work():
            try:
                updater.download(rel.asset_url, dest,
                                 progress=lambda d, t: self._downloadProgress.emit(d, t),
                                 cancelled=lambda: self._dl_cancel)
                new_dir = updater.prepare_update(dest)
                self._downloadDone.emit(new_dir, "")
            except Exception as e:
                self._downloadDone.emit("", f"{type(e).__name__}: {e}")
        threading.Thread(target=work, daemon=True).start()

    def _set_updating(self, on: bool, why: str = "while the update downloads") -> None:
        self._updating = on
        if on and self.start_btn.isChecked():
            self.start_btn.setChecked(False)
        if on:
            self._stop_transmit()
            self.transmit.arm_chk.setChecked(False)
        self.transmit.arm_chk.setEnabled(not on)
        self.start_btn.setEnabled(not on)
        self.start_btn.setToolTip(f"The radio stays off {why}." if on else "")
        self.status(f"Radio stopped {why}." if on else "Ready.", 0 if on else 4000)

    def _release_for_firmware(self):
        self._stop_transmit()
        if self.start_btn.isChecked():
            self.start_btn.setChecked(False)
            self.status("Stopped the radio so its firmware can be read or updated.", 8000)

    def _on_download_progress(self, done: int, total: int):
        if total:
            self._dl_dialog.setValue(int(done * 100 / total))
            el = max(1e-3, time.monotonic() - getattr(self, "_dl_t0", time.monotonic()))
            rate = done / el
            left = (total - done) / rate if rate > 0 else 0
            eta = f"about {left / 60:.0f} min left" if left >= 90 else f"about {left:.0f} s left"
            self._dl_dialog.setLabelText(
                f"Downloading update… {done / 1e6:.0f} of {total / 1e6:.0f} MB\n"
                f"{rate / 1e6:.1f} MB/s, {eta}. The radio stays off until it's done.")

    def _on_download_done(self, new_dir: str, err: str):
        self._dl_dialog.close()
        if err:
            self._set_updating(False)
            if not self._dl_cancel:
                QtWidgets.QMessageBox.warning(self, "Update failed", err)
            return
        self._install_and_quit(new_dir, self._dl_version)

    def _install_and_quit(self, new_dir: str, version: str):
        try:
            updater.launch_installer_and_quit(new_dir, version)
        except Exception as e:
            self._set_updating(False)
            QtWidgets.QMessageBox.warning(self, "Update failed", f"{type(e).__name__}: {e}")
            return
        self.close()
