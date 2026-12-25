"""The ⓘ marks in the Controls panel open one note at a time."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

from PySide6 import QtWidgets

from hackrf_studio import explain


def _win():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No)
    from hackrf_studio.app import MainWindow
    return app, MainWindow()


def test_every_help_entry_gets_a_mark():
    app, w = _win()
    pairs = w.findChildren(QtWidgets.QToolButton, "explain")
    assert len(pairs) == len(explain.HELP)
    w.close()


def test_one_note_open_at_a_time_and_text():
    app, w = _win()
    btns = w.findChildren(QtWidgets.QToolButton, "explain")
    notes = w.findChildren(QtWidgets.QLabel, "explainNote")
    assert all(not n.isVisibleTo(n.parentWidget()) for n in notes)
    btns[0].setChecked(True)
    btns[1].setChecked(True)
    shown = [n for n in notes if n.isVisibleTo(n.parentWidget())]
    assert len(shown) == 1 and not btns[0].isChecked()
    btns[1].setChecked(False)
    assert not any(n.isVisibleTo(n.parentWidget()) for n in notes)
    amp = [n.text() for n in notes if "+14 dB amplifier" in n.text()]
    assert amp and "Watch out" in amp[0]
    w.close()


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
    print("all passed")
