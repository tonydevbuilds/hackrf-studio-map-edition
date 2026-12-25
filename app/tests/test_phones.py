"""Phones that share their GPS: names, addresses, trails, and their dots on the real map page."""
import json
import os
import socket
import sys
import threading
import time
import xml.etree.ElementTree as ET

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from hackrf_studio import phones as P  # noqa: E402
from hackrf_studio.gps import GpsFix  # noqa: E402

pytest.importorskip("PySide6.QtWebEngineWidgets", exc_type=ImportError)
from test_mappack_view import tab  # noqa: E402,F401


class PretendPhone:
    """Serves NMEA like a phone app, moving north a little each time."""

    def __init__(self, lat):
        self.lat, self.on = lat, True
        self.s = socket.create_server(("127.0.0.1", 0))
        self.address = f"127.0.0.1:{self.s.getsockname()[1]}"
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            c, _ = self.s.accept()
            while self.on:
                b = f"GPGGA,120000,42{(self.lat - 42) * 60:07.4f},N,08752.5000,W,1,08,0.9,200,M,,M,,"
                n = 0
                for ch in b:
                    n ^= ord(ch)
                c.sendall(f"${b}*{n:02X}\r\n".encode())
                self.lat += 0.0005
                time.sleep(0.1)
            c.close()
        except OSError:
            pass

    def close(self):
        self.on = False
        self.s.close()


def ask(tab, code):  # noqa: F811
    out = []
    tab.view.web.page().runJavaScript(f"JSON.stringify((() => {{ {code} }})() ?? null)", 0, out.append)
    tab.until(lambda: out)
    return json.loads(out[0])


def test_addresses():
    assert P.clean_address(" 192.168.1.20 : 11123 ") == "192.168.1.20:11123"
    assert P.clean_address("tcp://10.0.0.5:2000/") == "10.0.0.5:2000"
    assert P.clean_address("192.168.1.20") == "192.168.1.20:10110"
    for bad in ("", ":10110", "host:0", "host:99999", "a/b:80", "host:x"):
        with pytest.raises(ValueError):
            P.clean_address(bad)


def test_two_phones_get_their_own_dot_and_trail(tab):  # noqa: F811
    v = tab.start()
    a, b = PretendPhone(42.97), PretendPhone(42.80)
    try:
        v.phones.add("<b>Sam</b>", a.address)
        v.phones.add("Alex", b.address)
        tab.until(lambda: all(len(p.trail) > 5 for p in v.phones.items))
        got = tab.until(lambda: (lambda r: r if len(r) == 2 and all(x[1] > 5 for x in r) else None)(ask(
            tab, "return Object.values(phones).map(p => [p.color, p.trail.getLatLngs().length, p.marker.getLatLng().lat])")))
        assert got[0][0] != got[1][0] and got[0][2] > 42.96 > got[1][2]
        assert ask(tab, "return document.querySelectorAll('.lbl b b').length") == 0         # a name is never HTML
        v._show_phone("Alex")
        tab.until(lambda: abs(ask(tab, "return map.getCenter().lat") - 42.80) < 0.05)
        v.remove_phone("Alex")
        tab.until(lambda: ask(tab, "return Object.keys(phones)") == ["<b>Sam</b>"])
    finally:
        a.close(), b.close()


def test_phones_come_back_and_their_trails_are_not_kept(tab):  # noqa: F811
    v = tab.start()
    a = PretendPhone(42.97)
    v.phones.add("Sam", a.address)
    tab.until(lambda: len(v.phones.items[0].trail) > 3)
    a.close()
    kept = str(tab.settings.value("map_phones"))
    assert json.loads(kept) == [{"name": "Sam", "address": a.address}]
    v = tab.start()
    assert [p.name for p in v.phones.items] == ["Sam"] and not v.phones.items[0].trail


def test_a_lost_phone_is_dimmed(tab):  # noqa: F811
    v = tab.start()
    a = PretendPhone(42.97)
    v.phones.add("Sam", a.address)
    tab.until(lambda: ask(tab, "return phones.Sam && phones.Sam.marker.options.opacity") == 1)
    a.close()
    v.phones.items[0].gps.fix.time -= 60
    v._phones_tick()
    tab.until(lambda: ask(tab, "return phones.Sam.marker.options.opacity") < 1)


def test_your_own_gps_leaves_a_trail(tab):  # noqa: F811
    v = tab.start()
    for i in range(4):
        v._on_fix(GpsFix(43.0 + i / 1000, -88.0, time=time.time(), source="network"))
    v._on_fix(GpsFix(43.003, -88.0, time=time.time(), source="network"))             # standing still adds nothing
    tab.until(lambda: ask(tab, "return phones.you && phones.you.trail.getLatLngs().length") == 4)
    x = ET.fromstring(v.phones.gpx())
    assert len(x.findall(".//{*}trkpt")) == 4 and x.find(".//{*}name").text == "You"
    v._clear_trails()
    assert not v.phones.has_trails()
    tab.until(lambda: ask(tab, "return Object.values(phones).every(p => !p.trail.getLatLngs().length)"))


def test_names_must_differ(tab):  # noqa: F811
    v = tab.start()
    v.phones.add("Sam", "127.0.0.1:9")
    for name in ("sam", "You", " "):
        with pytest.raises(ValueError):
            v.phones.add(name, "127.0.0.1:9")
    v.phones_btn.menu().aboutToShow.emit()
    texts = [a.text() for a in v.phones_btn.menu().actions() if a.text()]
    assert texts[0] == "Add a phone…" and any("Sam" in t for t in texts)
