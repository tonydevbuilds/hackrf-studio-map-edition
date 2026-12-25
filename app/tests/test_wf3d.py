"""The 3D waterfall on the graphics card (wf3d.py) and its fall-back (Tony, 2.1: "some 3D stuff")."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

import numpy as np  # noqa: E402


def _app():
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_ring_keeps_rows_in_order_and_only_sends_new_ones():
    _app()
    from hackrf_studio import wf3d
    if not wf3d.HAVE_GL:
        return
    it = wf3d.GpuWaterfallItem(cols=64, rows=40)
    it._all_dirty = False                          # as after the first upload
    for k in range(4):
        it.push(np.full(200, k / 10))              # any width: resampled to the grid
    h = it.history()
    assert len(h) == 40 and h[-1].size == 64
    assert abs(h[-1][0] - 0.3) < 0.01 and abs(h[-4][0] - 0.0) < 0.01
    assert len(it._pending) == 4                   # only four rows go to the card
    for _ in range(10):
        it.push(np.ones(64))
    assert it._all_dirty and not it._pending       # lots of rows: one full upload instead


def test_resize_keeps_what_is_on_screen():
    _app()
    from hackrf_studio import wf3d
    if not wf3d.HAVE_GL:
        return
    it = wf3d.GpuWaterfallItem(cols=32, rows=8)
    for k in range(8):
        it.push(np.linspace(0, 1, 32) * (k + 1) / 8)
    it.resize_grid(128, 20)
    h = it.history()
    assert len(h) == 20 and h[-1].size == 128
    assert abs(h[-1][-1] - 1.0) < 0.02             # the newest row survived the resize
    it.set_lut(np.zeros((64, 4), np.uint8))
    assert it._lut.shape == (256, 3)


def test_view_settings_are_saved():
    _app()
    from PySide6 import QtCore
    from hackrf_studio import wf3d
    if not wf3d.HAVE_GL:
        return
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        s = QtCore.QSettings(os.path.join(d, "t.ini"), QtCore.QSettings.IniFormat)
        v = wf3d.Waterfall3DView(s)
        v.detail.setCurrentIndex(v.detail.findData(2048))
        v.depth.setValue(500)
        v.style.setCurrentIndex(v.style.findData("wire"))
        assert (v.item.cols, v.item.rows, v.item.style) == (2048, 500, "wire")
        v.push(np.random.rand(4096), (98e6, 108e6))
        v2 = wf3d.Waterfall3DView(s)
        assert (v2.item.cols, v2.item.rows, v2.item.style) == (2048, 500, "wire")
        v.close()
        v2.close()


def test_scope_falls_back_when_the_card_cant_draw():
    _app()
    from hackrf_studio import scopes

    class Area:
        opts = type("O", (), {"trace_color": None})()
        gpu = None
    sc = scopes.Waterfall3DScope(Area())
    sc.set_levels(-100, -40)
    if sc.view3d is not None:
        sc._gpu_failed("RuntimeError: no shaders")       # what an old driver reports
    assert sc.ridge is not None and "simple drawing" in (sc.note.text() or "simple drawing")
    sc.ridge.setVisible(True)
    sc.show()
    for _ in range(5):
        sc.refresh(None, [np.full(1000, -70.0, np.float32)])
    assert sc.ridge.rows is not None and sc.ridge.rows.shape[0] == 5
    sc.close()


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
    print("all passed")
