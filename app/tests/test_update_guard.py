"""The radio never starts (or restarts) while an update downloads."""
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")


def test_radio_stays_off_during_update_download():
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No)
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok)
    from hackrf_studio import app as A, display_panel, updater
    w = A.MainWindow()
    gate = threading.Event()

    def fake_download(url, dest, progress=None, cancelled=lambda: False):
        for i in range(1, 4):
            progress(i * 10_000_000, 40_000_000)
        gate.wait(5)
        raise RuntimeError("cancelled")
    real = updater.download
    updater.download = fake_download
    try:
        rel = updater.Release(version="99.0", notes="", page_url="", asset_url="x", asset_size=40_000_000) \
            if hasattr(updater, "Release") else type("R", (), {"asset_url": "x"})()
        w._start_download(rel)
        app.processEvents()
        assert w._updating and not w.start_btn.isEnabled() and not w.start_btn.isChecked()
        assert display_panel.maybe_start_fm(w, present=lambda: True) == "busy"
        assert w._auto_recover("HackRF stopped sending samples") is False
        for _ in range(20):
            app.processEvents()
        assert "MB/s" in w._dl_dialog.labelText()
        gate.set()
        for _ in range(200):
            app.processEvents()
            if not w._updating:
                break
            QtCore.QThread.msleep(10)
        assert not w._updating and w.start_btn.isEnabled()      # failed/cancelled: radio usable again
    finally:
        updater.download = real
        gate.set()
        w.close()


if __name__ == "__main__":
    test_radio_stays_off_during_update_download()
    print("ok")
