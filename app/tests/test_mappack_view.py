"""Map packs in the Map tab: adding one, remembering its layers, removing it."""
import json
import os
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from PySide6 import QtCore, QtWidgets  # noqa: E402

pytest.importorskip("PySide6.QtWebEngineWidgets", exc_type=ImportError)

from hackrf_studio import mappacks as M  # noqa: E402
from hackrf_studio.adsb import AdsbTracker  # noqa: E402
from hackrf_studio.aircraft_view import AircraftView  # noqa: E402
from test_mappack_page import DATA, INFO  # noqa: E402
from test_mappacks import make_zip  # noqa: E402


class Tab:
    def __init__(self, tmp_path):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat)
        self.zip = make_zip(tmp_path / "testland.zip", INFO, {f"data/{k}.json": json.dumps(v) for k, v in DATA.items()})
        self.root = str(tmp_path / "Maps")
        self.view = None

    def start(self):
        self.stop()
        self.view = AircraftView(AdsbTracker(), self.settings, maps_root=self.root)
        self.view.resize(1000, 700)
        self.view.show()
        self.until(lambda: self.view._map_ready)
        return self.view

    def stop(self):
        if self.view is not None:
            self.view.close()
            self.view.deleteLater()
            self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
            self.view = None

    def until(self, f, t=20.0):
        end = time.time() + t
        while time.time() < end:
            self.app.processEvents(QtCore.QEventLoop.AllEvents, 20)
            v = f()
            if v:
                return v
            time.sleep(0.01)
        raise AssertionError("nothing happened in time")

    def state(self):
        out = []
        self.view.web.page().runJavaScript("JSON.stringify(mapPackState())", 0, out.append)
        self.until(lambda: out)
        return json.loads(out[0])

    def menu(self):
        self.view.packs_btn.menu().aboutToShow.emit()
        return [a.text() for a in self.view.packs_btn.menu().actions() if a.text()]


@pytest.fixture
def tab(tmp_path):
    t = Tab(tmp_path)
    yield t
    t.stop()


def test_a_pack_that_is_added_appears_on_the_map(tab):
    v = tab.start()
    assert tab.state() == {}
    v.add_pack(tab.zip)
    tab.until(lambda: "testland" in tab.state())
    assert [p["id"] for p in M.installed(tab.root)] == ["testland"]


def test_the_pack_and_its_layers_come_back_next_time(tab):
    v = tab.start()
    v.add_pack(tab.zip)
    tab.until(lambda: "testland" in tab.state())
    v.web.page().runJavaScript("[...document.querySelectorAll('.mp label')].find(l => l.textContent.includes('Areas'))"
                               ".querySelector('input').click()")
    tab.until(lambda: "area" in str(tab.settings.value("map_packs", "")))
    tab.start()
    assert sorted(tab.until(lambda: tab.state().get("testland"))["on"]) == ["area", "dots"]


def test_the_menu_lists_packs_and_can_remove_one(tab):
    v = tab.start()
    assert tab.menu() == ["Add a map pack…"]
    v.add_pack(tab.zip)
    tab.until(lambda: "testland" in tab.state())
    assert tab.menu() == ["Add a map pack…", "Go to Testland", "Remove Testland…"]
    v.remove_pack("testland")
    tab.until(lambda: tab.state() == {})
    assert M.installed(tab.root) == []
    assert tab.menu() == ["Add a map pack…"]


def test_a_bad_file_is_explained_and_nothing_is_added(tab, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    bad = tmp_path / "bad.zip"
    bad.write_text("no")
    v = tab.start()
    v.add_pack(str(bad))
    tab.until(lambda: said)
    assert "isn't a map pack" in said[0]
    assert tab.state() == {}
    assert v.packs_btn.isEnabled()


def test_saved_choices_that_make_no_sense_are_ignored(tab):
    tab.settings.setValue("map_packs", "{not json")
    M.install(tab.zip, tab.root)
    tab.start()
    assert tab.until(lambda: tab.state().get("testland"))["on"] == ["dots"]


def test_internet_planes_are_only_asked_for_while_their_layer_is_on(tab):
    v, asked = tab.start(), []
    v.net.get = lambda url: asked.append(url) or {"ac": [{"hex": "abc123", "lat": 43.5, "lon": -89.5}]}
    v._net_timer.setInterval(50)
    end = time.time() + 0.6
    while time.time() < end:
        tab.app.processEvents()
    assert asked == []
    v.web.page().runJavaScript("map.setView([43.5, -89.5], 8); map.addLayer(netLayer)")
    tab.until(lambda: asked)
    out = []

    def count():
        v.web.page().runJavaScript("document.querySelectorAll('.plane.net').length", 0, out.append)
        return out and out[-1] == 1
    tab.until(count)
    assert len(asked) == 1
