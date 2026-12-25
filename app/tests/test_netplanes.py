"""Planes shared on the internet: reading the answer, asking politely, and the map layer."""
import json
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from hackrf_studio import netplanes as N  # noqa: E402
from test_mappack_page import page  # noqa: E402,F401

ANSWER = {"ac": [
    {"hex": "a1b2c3", "flight": "SKW123  ", "r": "N123SK", "t": "CRJ2", "alt_baro": 12000, "gs": 301.4, "track": 80.2,
     "lat": 43.5, "lon": -89.5, "seen_pos": 1.2},
    {"hex": "~2f0001", "alt_baro": "ground", "lat": 43.6, "lon": -89.4},
    {"hex": "nopos1", "flight": "X"},
    {"hex": "badpos", "lat": "x", "lon": None}, "junk"]}


def test_planes_are_read_and_the_ones_without_a_position_left_out():
    a, b = N.parse(ANSWER)
    assert a == {"icao": "A1B2C3", "callsign": "SKW123", "reg": "N123SK", "type": "CRJ2", "altitude": 12000, "speed": 301,
                 "track": 80, "lat": 43.5, "lon": -89.5, "age": 1}
    assert b["altitude"] == 0 and b["callsign"] == ""


@pytest.mark.parametrize("bad", [None, [], {}, {"ac": None}, {"ac": "x"}])
def test_an_answer_that_makes_no_sense_is_no_planes(bad):
    assert N.parse(bad) == []


def test_the_address_hides_the_exact_spot_and_keeps_to_the_limit():
    assert N.address(43.07312, -89.40123, 900) == "https://api.adsb.lol/v2/lat/43.1/lon/-89.4/dist/250"
    assert N.address(43.0, -89.0, 0.2).endswith("/dist/5")


def test_it_waits_between_questions_and_longer_after_trouble():
    now, asked, answers = [0.0], [], [ANSWER, OSError("no internet"), OSError("still none"), ANSWER]

    def get(url):
        asked.append(now[0])
        r = answers.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    f = N.Feed(get, clock=lambda: now[0])
    out = []
    for t in range(0, 200, 5):
        now[0] = float(t)
        if f.due() and answers:
            out.append(f.ask(43, -89, 50))
    assert asked == [0, 15, 45, 105]
    assert len(out[0]) == 2 and out[1] is None and f.error == ""


def test_the_layer_is_off_until_switched_on(page):  # noqa: F811
    assert page.js("return netPlanesArea()") is None
    page.js("map.setView([43.5, -89.5], 8, {animate: false}); map.addLayer(netLayer); return 1")
    lat, lon, nm = page.js("return netPlanesArea()")
    assert abs(lat - 43.5) < .1 and abs(lon + 89.5) < .1 and 50 < nm < 400


def test_internet_planes_show_apart_from_the_ones_your_radio_hears(page):  # noqa: F811
    planes = N.parse(ANSWER)
    planes[0]["callsign"] = "<img src=x onerror=window.hacked=1>"
    page.js("map.addLayer(netLayer); map.setView([43.5, -89.5], 9, {animate: false});"
            f"updateNetPlanes({json.dumps(planes)}, ''); return 1")
    assert page.js("return document.querySelectorAll('.plane.net').length") == 2
    assert page.js("return !!window.hacked") is False
    page.js("updateAircraft([{icao: 'A1B2C3', callsign: 'SKW123', lat: 43.5, lon: -89.5, altitude: 9000, speed: 200,"
            f" track: 90, age: 1, trail: []}}]); updateNetPlanes({json.dumps(planes)}, ''); return 1")
    assert page.js("return document.querySelectorAll('.plane.net').length") == 1        # heard by the radio: shown once
    page.js("updateNetPlanes([], 'No internet'); return 1")
    assert page.js("return document.querySelectorAll('.plane.net').length") == 0
    assert "No internet" in page.js("return document.getElementById('info').textContent")


def test_a_plane_moves_instead_of_being_drawn_again(page):  # noqa: F811
    planes = N.parse(ANSWER)
    page.js(f"map.addLayer(netLayer); updateNetPlanes({json.dumps(planes)}, '');"
            "document.querySelectorAll('.plane.net').forEach(e => { e.parentElement.kept = 1; }); return 1")
    before = page.js("return map.project(netPlanes.A1B2C3.getLatLng(), 10).x")
    planes[0]["lon"] += 0.2
    page.js(f"updateNetPlanes({json.dumps(planes[:1])}, ''); return 1")
    assert page.js("return [...document.querySelectorAll('.plane.net')].map(e => e.parentElement.kept || 0)") == [1]
    assert page.js("return map.project(netPlanes.A1B2C3.getLatLng(), 10).x") > before
