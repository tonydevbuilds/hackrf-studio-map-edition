"""Map packs on the real map page (web/map.html in Qt WebEngine): drawing, switches, popups."""
import json
import os
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PySide6 import QtCore, QtWidgets  # noqa: E402

pytest.importorskip("PySide6.QtWebEngineWidgets", exc_type=ImportError)
from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: E402

from hackrf_studio.aircraft_view import WEB_DIR  # noqa: E402

SQUARE = [[-9000000, 4300000, 100000, 0, 0, 100000, -100000, 0]]           # 1 degree wide, from 43.0, -90.0
INFO = {
    "format": 1, "id": "testland", "name": "Testland", "version": "1", "bounds": [[43.0, -90.0], [44.0, -89.0]],
    "groups": [["Utilities", [
        {"id": "area", "n": "Areas", "c": "#d6221b", "cls": [{"l": "Area", "f": 0.5}, {"l": "Other kind", "f": 0.5}]},
        {"id": "dots", "n": "Radio sites", "c": "#0f8f8a", "cls": [{"l": "Police", "p": "ci", "r": 6}]},
        {"id": "ham", "n": "Repeaters", "c": "#128a3e", "cls": [{"l": "Repeater", "p": "ring", "r": 4, "t": 10}]},
        {"id": "depth", "n": "Depths", "c": "#5aa9c9", "cls": [{"l": "Depth line", "w": 1, "t": 10}]},
        {"id": "pipes", "n": "Pipes", "c": "#0a6fd0", "pk": "pw", "cls": [{"l": "Main", "w": 4, "z": 10}]},
        {"id": "net", "n": "Companies", "c": "#7a3fd0", "co": "Alpha", "by": "Companies here", "cls": [{"l": "Cable", "f": 0.5}]},
        {"id": "water", "n": "Lakes and rivers", "c": "#2f9ac4", "pk": "lw", "lo": 11,
         "cls": [{"l": "Lake", "f": 1, "fill": "--lake"}, {"l": "River", "w": 2}]},
        {"id": "labels", "n": "Place names", "c": "#888888", "cls": []},
        {"id": "gone", "n": "Missing", "c": "#7a3fd0", "cls": [{"l": "Area", "f": 0.5}]}]]],
    "order": ["area", "net", "gone", "pipes", "dots", "ham", "depth", "water"], "on": ["dots"], "packs": [["pw", 10, "pipes"], ["lw", 11, "water"]], "credit": "Test credit"}
DATA = {
    "area": [[0, "Big square", "a square", SQUARE]],
    "dots": [[0, "<img src=x onerror=window.hacked=1>", "155.130 MHz", [-8950000, 4350000]]],
    "ham": [[0, "Ham repeater W9XYZ", "147.360 MHz", [-8950000, 4350000], "W9XYZ 147.360"]],
    "depth": [[0, "98 ft deep", "Lake Test", [[-8960000, 4350000, 10000, 0, 10000, 0]]]],
    "pipes": [], "pw0": [[0, "", "8 inch", [[-8950500, 4350000, 1000, 0]]]],
    "net": [[0, "Alpha", "5", SQUARE], [0, "Beta", "9", SQUARE]],
    "places": [["city", "Testville", 50000, [-8950000, 4350000]]],
    "base": [[0, "", "", SQUARE], [1, "Testland", "", SQUARE]],
    "water": [[0, "Overview lake", "", SQUARE], [1, "Test River", "", [[-8960000, 4350000, 20000, 0]]]],
    "lw0": [[0, "Little Lake", "12 acres", [[-8950200, 4349900, 400, 0, 0, 200, -400, 0]]]],
    "packs": {"lw": [["lw0", -89.6, 43.4, -89.4, 43.6]], "pw": [["pw0", -89.6, 43.4, -89.4, 43.6]]}}


class Page:
    def __init__(self, tmp_path):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        d = tmp_path / "testland" / "data"
        d.mkdir(parents=True)
        for k, v in DATA.items():
            (d / f"{k}.json").write_text(json.dumps(v), encoding="utf-8")
        self.url = QtCore.QUrl.fromLocalFile(str(tmp_path / "testland")).toString() + "/"
        self.titles = []
        self.web = QWebEngineView()
        self.web.resize(900, 600)
        self.web.titleChanged.connect(self.titles.append)
        ok = []
        self.web.loadFinished.connect(ok.append)
        self.web.load(QtCore.QUrl.fromLocalFile(os.path.join(WEB_DIR, "map.html")))
        self.web.show()
        self.until(lambda: ok)

    def until(self, f, t=20.0):
        end = time.time() + t
        while time.time() < end:
            self.app.processEvents(QtCore.QEventLoop.AllEvents, 20)
            v = f()
            if v:
                return v
            time.sleep(0.01)
        raise AssertionError("nothing happened in time")

    def js(self, code):
        out = []
        self.web.page().runJavaScript(f"JSON.stringify((() => {{ {code} }})() ?? null)", 0, lambda r: out.append(r))
        self.until(lambda: out)
        assert out[0] is not None and out[0] != "", "the page raised an error in: " + code
        return json.loads(out[0])

    def add(self, saved=None):
        self.js(f"mapPackAdd({json.dumps(self.url)}, {json.dumps(INFO)}, {json.dumps(saved)}); return 1")
        self.js("map.setView([43.5, -89.5], 9, {animate: false}); return 1")

    def painted(self):
        """How many pixels the pack has drawn."""
        return self.js("const c = document.querySelector('.leaflet-mappack-pane canvas'); if (!c) return 0;"
                       "const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0;"
                       "for (let i = 3; i < d.length; i += 4) n += d[i] > 0; return n")

    def switch(self, name):
        self.js(f"[...document.querySelectorAll('.mp label')].find(l => l.textContent.includes({json.dumps(name)}))"
                ".querySelector('input').click(); return 1")

    def press(self, name):
        self.js(f"[...document.querySelectorAll('.mp button')].find(b => b.textContent.trim() === {json.dumps(name)}).click();"
                "return 1")

    def tap(self):
        self.js("map.closePopup(); map.fire('click', {latlng: L.latLng(43.5, -89.5)}); return 1")
        return self.until(lambda: self.js("const p = document.querySelector('.leaflet-popup-content'); return p && p.innerText"))

    def on(self):
        return sorted(self.js("return mapPackState().testland.on"))


@pytest.fixture
def page(tmp_path):
    p = Page(tmp_path)
    yield p
    p.web.close()
    p.web.deleteLater()
    p.app.processEvents()


def test_a_pack_starts_with_its_own_layers_and_draws_them(page):
    page.add()
    assert page.on() == ["dots"]
    n = page.until(page.painted)
    assert 50 < n < 2000                                          # one dot, not an area


def test_switching_a_layer_on_and_off(page):
    page.add()
    page.switch("Areas")
    page.until(lambda: page.painted() > 20000)
    page.switch("Areas")
    page.until(lambda: page.painted() < 2000)


def test_the_choice_is_reported_to_the_app_and_restored(page):
    page.add()
    page.switch("Areas")
    msg = page.until(lambda: [t for t in page.titles if t.startswith("mappacks:")])[-1]
    assert sorted(json.loads(msg[len("mappacks:"):])["testland"]["on"]) == ["area", "dots"]
    page.js("mapPackRemove('testland'); return 1")
    page.add({"on": ["area"]})
    assert page.on() == ["area"]


def test_all_on_all_off_and_reset(page):
    page.add()
    page.press("All on")
    page.until(lambda: "gone" not in page.on())                   # its file is missing, so it switches itself off
    assert page.on() == ["area", "depth", "dots", "ham", "labels", "net", "pipes", "water"]
    page.press("All off")
    assert page.on() == []
    page.until(lambda: page.painted() == 0)
    page.press("Reset")
    assert page.on() == ["dots"]


def test_tapping_names_what_is_there_without_running_it(page):
    page.add()
    page.until(page.painted)
    text = page.tap()
    assert "<img src=x" in text and "155.130 MHz" in text
    assert page.js("return !!window.hacked") is False


def test_a_layer_whose_file_is_missing_says_so(page):
    page.add()
    page.switch("Missing")
    page.until(lambda: "Missing" in page.js("return document.querySelector('.mp .say').textContent"))


def test_area_files_wait_until_zoomed_in(page):
    page.add({"on": ["pipes"]})
    page.until(lambda: page.js("return mapPackBusy()") == 0)
    assert page.painted() == 0
    page.js("map.setView([43.5, -89.5], 13, {animate: false}); return 1")
    page.until(page.painted)


def test_a_repeater_shows_its_frequency_once_zoomed_in(page):
    page.add({"on": ["ham"]})
    far = page.until(page.painted)
    page.js("map.setView([43.5, -89.5], 10, {animate: false}); return 1")
    page.until(lambda: page.painted() > far + 400)                # the text; the dot alone barely grows


def test_a_depth_line_is_labelled_once_zoomed_in(page):
    page.add({"on": ["depth"]})
    page.js("map.setView([43.5, -89.5], 9, {animate: false}); window.words = [];"
            "const f = CanvasRenderingContext2D.prototype.fillText;"
            "CanvasRenderingContext2D.prototype.fillText = function (t, ...a) { words.push(t); return f.call(this, t, ...a); }; return 1")
    page.until(page.painted)
    assert page.js("return words") == []
    page.js("map.setView([43.5, -89.5], 10, {animate: false}); return 1")
    page.until(lambda: "98 ft deep" in page.js("return words"))


def test_zoomed_in_lakes_replace_the_overview_but_rivers_stay(page):
    page.add({"on": ["water"]})
    page.until(page.painted)
    assert "Overview lake" in page.tap()
    page.js("map.setView([43.5, -89.5], 14, {animate: false}); return 1")
    page.until(lambda: "Little Lake" in page.tap())               # once its file is in
    text = page.tap()
    assert "12 acres" in text and "Test River" in text
    assert "Overview lake" not in text


def test_one_part_of_a_layer_can_be_switched_off(page):
    page.add({"on": ["area"]})
    page.until(lambda: page.painted() > 20000)
    page.switch("Area")                                           # the first match is the layer's own switch
    page.switch("Areas")
    part = "[...document.querySelectorAll('.mp .key label')].find(l => l.textContent === 'Area').querySelector('input')"
    page.js(part + ".click(); return 1")
    page.until(lambda: page.painted() == 0)
    assert page.on() == ["area"]
    saved = page.js("return mapPackState().testland")
    page.add(saved)
    page.until(lambda: page.js("return mapPackBusy()") == 0)
    assert page.painted() == 0 and page.js("return " + part + ".checked") is False
    page.press("Reset")
    page.switch("Areas")
    page.until(lambda: page.painted() > 20000)


def test_place_names_are_written_on_the_map(page):
    page.add({"on": ["labels"]})
    page.until(lambda: page.painted() > 300)


def test_the_company_picker_shows_one_and_tapping_lists_all(page):
    page.add({"on": ["net"]})
    page.until(page.painted)
    opts = page.until(lambda: page.js("return [...document.querySelectorAll('.mp select option')].map(o => o.value)"))
    assert opts == ["Beta", "Alpha"]                              # largest first
    text = page.tap()
    assert "Alpha: cable" in text and "Beta: cable" in text


def test_the_plain_background_works_without_map_tiles(page):
    page.add({"on": []})
    page.until(lambda: page.js("return mapPackBusy()") == 0)
    assert page.painted() == 0
    page.switch("Plain background")
    page.until(lambda: page.painted() > 100000)


def test_live_planes_stay_above_the_pack(page):
    page.add()
    z = page.js("return [map.getPane('mappack').style.zIndex, getComputedStyle(map.getPane('overlayPane')).zIndex,"
                " getComputedStyle(map.getPane('markerPane')).zIndex].map(Number)")
    assert z[0] < z[1] < z[2]


def test_live_planes_are_a_layer_in_the_same_list(page):
    page.js("updateAircraft([{icao: 'A1', callsign: 'SKW1', lat: 43.5, lon: -89.5, altitude: 9000, speed: 200, track: 90,"
            " age: 1, trail: []}]); return 1")
    page.add()
    planes = "return document.querySelectorAll('.plane').length"
    assert page.js(planes) == 1
    page.switch("Aircraft")
    assert page.js(planes) == 0
    page.switch("Aircraft")
    assert page.js(planes) == 1


def test_a_live_layer_switched_off_elsewhere_shows_as_off_here(page):
    page.add()
    page.js("map.removeLayer(aircraftLayer); return 1")
    assert page.js("return [...document.querySelectorAll('.mp label')].find(l => l.textContent.includes('Aircraft'))"
                   ".querySelector('input').checked") is False


def test_removing_a_pack_clears_the_map_and_its_panel(page):
    page.add()
    page.until(page.painted)
    page.js("mapPackRemove('testland'); return 1")
    assert page.js("return [document.querySelectorAll('.mp').length, Object.keys(mapPackState()).length]") == [0, 0]
    assert page.painted() == 0


DRAG = ("map.fire('movestart'); let i = 0; window.worst = 0; const step = () => { map._rawPanBy(L.point(30, 0)); map.fire('move');"
        " const c = document.querySelector('.leaflet-mappack-pane canvas').getBoundingClientRect(), m = map.getContainer()"
        ".getBoundingClientRect(); worst = Math.max(worst, m.right - c.right); if (++i < 40) requestAnimationFrame(step);"
        " else window.dragged = true; }; step(); return 1")


def test_dragging_a_long_way_never_uncovers_the_edge(page):
    page.add()
    page.until(page.painted)
    page.js(DRAG)                                                 # 1200 pixels without letting go
    page.until(lambda: page.js("return !!window.dragged"))
    assert page.js("return worst") <= 0


def test_the_plain_background_leaves_no_black_edges(page):
    page.add({"on": [], "plain": True})
    page.until(page.painted)
    bg = "return getComputedStyle(map.getContainer()).backgroundColor"
    page.until(lambda: page.js(bg) == "rgb(19, 23, 26)")
    page.switch("Plain background")
    page.until(lambda: page.js(bg) != "rgb(19, 23, 26)")
