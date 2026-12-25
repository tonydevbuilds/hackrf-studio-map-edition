"""Phones on the map: people who share their GPS with this computer, each with a name, a color and a trail.

Every phone runs an app that serves its own GPS as NMEA over TCP (GPS2IP and the like), so its owner starts the
sharing and can stop it. Nothing passes through a server and nothing is written to disk except the names and
addresses, until the user saves the trails as a GPX file.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from PySide6 import QtCore

from .gps import STALE_S, GpsManager, distance_m

COLORS = ("#ff5c8a", "#ffd54f", "#7ee081", "#b39dff", "#ff9e4f", "#4fd8d8", "#f48fff", "#c5e35b")
MAX_PHONES = 8
DEFAULT_PORT = "10110"          # the usual port for NMEA over TCP
MAX_POINTS = 20000
STEP_M = 8.0                    # a new trail point after moving this far
YOU = "you"                     # the trail of the app's own GPS


def clean_address(text: str) -> str:
    """'192.168.1.20 : 11123' -> '192.168.1.20:11123'; the port may be left out. ValueError has words for the user."""
    t = "".join(str(text).split())
    for scheme in ("tcp://", "http://"):
        if t.lower().startswith(scheme):
            t = t[len(scheme):]
    t = t.rstrip("/")
    host, _, port = t.rpartition(":") if ":" in t else (t, "", DEFAULT_PORT)
    if not host or not port.isdigit() or not 0 < int(port) < 65536 or any(c in host for c in "/@?#"):
        raise ValueError("Type the address the phone app shows, like 192.168.1.20:11123.")
    return f"{host}:{port}"


class Phone:
    def __init__(self, name: str, address: str, color: str):
        self.name, self.address, self.color = name, address, color
        self.gps: GpsManager | None = None
        self.trail: list[tuple[float, float, float]] = []       # lat, lon, time

    def add_point(self, lat: float, lon: float, t: float) -> bool:
        if self.trail and distance_m(*self.trail[-1][:2], lat, lon) < STEP_M:
            return False
        self.trail.append((lat, lon, t))
        if len(self.trail) > MAX_POINTS:
            del self.trail[:len(self.trail) - MAX_POINTS]
        return True


class Phones(QtCore.QObject):
    moved = QtCore.Signal(str, float, float, bool)      # key, lat, lon, a new trail point

    def __init__(self, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.you = Phone("You", "", "#29b6f6")
        self.items: list[Phone] = []
        try:
            saved = json.loads(str(settings.value("map_phones", "[]")))
            for d in saved[:MAX_PHONES]:
                self.items.append(Phone(str(d["name"])[:40], clean_address(d["address"]), self._color()))
        except (ValueError, TypeError, KeyError):
            pass
        for p in self.items:
            self._connect(p)

    def _color(self) -> str:
        used = {p.color for p in self.items}
        return next((c for c in COLORS if c not in used), COLORS[0])

    def _save(self):
        self.settings.setValue("map_phones", json.dumps([{"name": p.name, "address": p.address} for p in self.items]))

    def _connect(self, p: Phone):
        p.gps = GpsManager(self)
        p.gps.fixChanged.connect(lambda f, p=p: self.moved.emit(p.name, f.lat, f.lon, p.add_point(f.lat, f.lon, f.time)))
        p.gps.start("network", p.address)

    def add(self, name: str, address: str) -> Phone:
        name, address = " ".join(str(name).split())[:40], clean_address(address)
        if not name:
            raise ValueError("Give the phone a name.")
        if name.lower() == YOU or any(p.name.lower() == name.lower() for p in self.items):
            raise ValueError(f"There is already a phone called {name}.")
        if len(self.items) >= MAX_PHONES:
            raise ValueError(f"The map follows up to {MAX_PHONES} phones.")
        p = Phone(name, address, self._color())
        self.items.append(p)
        self._save()
        self._connect(p)
        return p

    def remove(self, name: str):
        for p in [p for p in self.items if p.name == name]:
            self.items.remove(p)
            p.gps.stop()
            p.gps.deleteLater()
        self._save()

    def own_fix(self, fix):
        self.moved.emit(YOU, fix.lat, fix.lon, self.you.add_point(fix.lat, fix.lon, fix.time))

    def fresh(self, p: Phone) -> bool:
        return p.gps is not None and p.gps.fix is not None and time.time() - p.gps.fix.time <= STALE_S

    def clear_trails(self):
        for p in [self.you, *self.items]:
            p.trail.clear()

    def has_trails(self) -> bool:
        return any(len(p.trail) > 1 for p in [self.you, *self.items])

    def gpx(self) -> str:
        out = ['<?xml version="1.0" encoding="UTF-8"?>',
               '<gpx version="1.1" creator="HackRF Studio" xmlns="http://www.topografix.com/GPX/1/1">']
        for p in [self.you, *self.items]:
            if len(p.trail) > 1:
                out.append(f"<trk><name>{escape(p.name)}</name><trkseg>")
                for lat, lon, t in p.trail:
                    when = datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    out.append(f'<trkpt lat="{lat:.6f}" lon="{lon:.6f}"><time>{when}</time></trkpt>')
                out.append("</trkseg></trk>")
        return "\n".join([*out, "</gpx>", ""])

    def stop(self):
        for p in self.items:
            p.gps.stop()
