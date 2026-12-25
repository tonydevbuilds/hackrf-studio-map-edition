"""Planes shared on the internet by adsb.lol, a volunteer network of ADS-B receivers (data under the ODbL licence).

Its own map layer, apart from the planes this radio hears, and off until the user switches it on.  Only the middle of
the map, rounded to about 5 miles, and the size of the area are sent.
"""
from __future__ import annotations

import json
import time
import urllib.request

URL = "https://api.adsb.lol/v2/lat/{:.1f}/lon/{:.1f}/dist/{:d}"
EVERY_S = 15.0
MAX_WAIT_S = 300.0
MAX_NM = 250                    # the most the network answers for


def address(lat: float, lon: float, nm: float) -> str:
    return URL.format(lat, lon, int(min(MAX_NM, max(5, nm))))


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "HackRF-Studio", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=12) as r:
        return json.loads(r.read(20_000_000))


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def parse(answer) -> list[dict]:
    rows = answer.get("ac") if isinstance(answer, dict) else None
    out = []
    for a in rows if isinstance(rows, list) else []:
        if not isinstance(a, dict) or _num(a.get("lat")) is None or _num(a.get("lon")) is None:
            continue
        def text(k): return str(a.get(k) or "").strip()[:20]
        def whole(k): return None if _num(a.get(k)) is None else round(a[k])
        out.append({"icao": text("hex").upper(), "callsign": text("flight"), "reg": text("r"), "type": text("t"),
                    "altitude": 0 if a.get("alt_baro") == "ground" else whole("alt_baro"), "speed": whole("gs"),
                    "track": whole("track"), "lat": a["lat"], "lon": a["lon"], "age": whole("seen_pos")})
    return out


class Feed:
    """When to ask, and waiting longer each time the network can't be reached."""

    def __init__(self, get=get_json, clock=time.monotonic):
        self.get, self.clock = get, clock
        self.wait, self.last, self.error = EVERY_S, None, ""

    def due(self) -> bool:
        return self.last is None or self.clock() - self.last >= self.wait

    def ask(self, lat: float, lon: float, nm: float) -> list[dict] | None:
        self.last = self.clock()
        try:
            planes = parse(self.get(address(lat, lon, nm)))
        except Exception as e:  # noqa: BLE001 - no internet, a busy network or a broken answer
            self.wait = min(MAX_WAIT_S, self.wait * 2)
            self.error = f"Internet planes: can't reach adsb.lol ({getattr(e, 'reason', None) or e})"
            return None
        self.wait, self.error = EVERY_S, ""
        return planes
