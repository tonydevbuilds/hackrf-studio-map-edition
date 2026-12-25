"""Sensor map: where weather sensors were heard while driving.

One point per device, at the place where it was strongest.  Tyre sensors, remotes, key
fobs and alarm sensors are left out on purpose: a position would track a car or say whose door is
open.  Pure logic, no Qt.
"""
from __future__ import annotations

import csv
import math
import time

KINDS = ("weather",)
MAX_DEVICES = 5000


def allowed(ev: dict) -> bool:
    return ev.get("kind") in KINDS and ev.get("model") not in (None, "", "Unknown")


class SensorMap:
    def __init__(self):
        self.points: dict[tuple, dict] = {}
        self.version = 0

    def add(self, ev: dict, lat: float, lon: float) -> bool:
        """Note where a reading was heard. False when it isn't logged (see KINDS)."""
        if not allowed(ev) or not (math.isfinite(lat) and math.isfinite(lon)):
            return False
        key = (ev["model"], str(ev.get("id")), str(ev.get("channel")))
        rssi = ev.get("rssi_db")
        rssi = float(rssi) if rssi is not None else -200.0
        t = float(ev.get("time") or time.time())
        d = self.points.get(key)
        if d is None:
            if len(self.points) >= MAX_DEVICES:
                return False
            d = self.points[key] = {"key": "/".join(key), "model": ev["model"], "count": 0, "rssi": -1e9,
                                    "first": t, "fields": {}}
        d["count"] += 1
        d["last"] = t
        d["fields"].update(ev.get("fields") or {})
        if rssi > d["rssi"]:
            d.update(rssi=rssi, lat=float(lat), lon=float(lon))
        self.version += 1
        return True

    def clear(self) -> None:
        self.points.clear()
        self.version += 1

    def snapshot(self, describe=None) -> list[dict]:
        return [{"id": d["key"], "name": d["model"], "lat": d["lat"], "lon": d["lon"], "rssi": round(d["rssi"], 1),
                 "count": d["count"], "last": d["last"], "text": describe(d["fields"]) if describe else ""}
                for d in self.points.values()]

    def save_csv(self, path: str) -> int:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "latitude", "longitude", "strongest_db", "readings", "first_utc", "last_utc",
                        "temperature_C", "humidity"])
            for d in self.points.values():
                stamp = [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(d[k])) for k in ("first", "last")]
                w.writerow([d["model"], f"{d['lat']:.6f}", f"{d['lon']:.6f}", f"{d['rssi']:.1f}", d["count"], *stamp,
                            d["fields"].get("temperature_C", ""), d["fields"].get("humidity", "")])
        return len(self.points)
