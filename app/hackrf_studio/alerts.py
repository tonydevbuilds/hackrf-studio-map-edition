"""Alerts: say when something the user cares about shows up. Pure logic, no Qt.

The app calls `AlertEngine.check()` about once a second with the live trackers:

  new_drone    any drone heard over Remote ID
  drone_near   a drone within N metres of home
  plane_watch  a plane whose callsign or ICAO code is on the watchlist (wildcards * and ?)
  squawk       a plane squawking 7500 (hijack), 7600 (radio failure) or 7700 (emergency)
  low_plane    a plane within N km of home and below N ft
  ship_watch   a ship whose MMSI, name or callsign is on the watchlist
  fpv          FPV auto-scan found a live video feed

Each (rule, thing) alerts once per appearance: it alerts again only after it has not matched
that rule for `AlertRules.realert_min` minutes (gone from the air, or out of the zone).

Things that are already on the trackers when the engine first looks DO alert: every rule here
is something the user asked to be told about, and the trackers start empty when the app starts,
so "already present" only means "found in the first second after a receiver started". To keep
that from turning into a burst of pop-ups, the Alerts tab folds one batch into one notification.
Only fresh things count: an aircraft/drone/ship whose last message is older than its tracker's
`expire_s` (the trackers only prune on snapshot()) and FPV hits older than `fpv_fresh_s` are
ignored, never remembered as "already alerted".

A drone is first keyed by its radio address until its serial number arrives; to avoid two
alerts for one drone, a drone without a serial waits `id_grace_s` before alerting, and when the
tracker renames an address to the serial the "already alerted" state moves with it.
"""
from __future__ import annotations

import contextlib
import csv
import functools
import json
import math
import re
import time
from dataclasses import dataclass, field

KINDS = {
    "new_drone": "New drone",
    "drone_near": "Drone near home",
    "plane_watch": "Watched plane",
    "squawk": "Emergency squawk",
    "low_plane": "Low plane near home",
    "ship_watch": "Watched ship",
    "fpv": "FPV video feed",
    "test": "Test",
    "several": "Several alerts",
}
ICONS = {"new_drone": "🛸", "drone_near": "🛸", "plane_watch": "✈", "squawk": "🚨", "low_plane": "✈",
         "ship_watch": "🚢", "fpv": "📹", "test": "🔔", "several": "🔔"}
SQUAWKS = {"7500": "hijack", "7600": "radio failure", "7700": "emergency"}
SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}
DEFAULT_FRESH_S = 120.0
_HEADER_WORDS = {"callsign", "call sign", "call", "icao", "icao24", "hex", "pattern", "mmsi", "name", "ship",
                 "plane", "aircraft", "registration", "reg", "id", "flight", "vessel"}


# --------------------------------------------------------------------------
# Watchlists
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=2048)
def _compile(pattern: str) -> re.Pattern | None:
    p = pattern.strip().upper()
    if not p:
        return None
    return re.compile("".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in p), re.S)


def wildcard_match(pattern: str, value) -> bool:
    """Case-insensitive whole-text match; `*` = anything, `?` = one character."""
    rx = _compile(pattern or "")
    if rx is None or value is None:
        return False
    v = str(value).strip().upper()
    return bool(v) and rx.fullmatch(v) is not None


@dataclass
class WatchEntry:
    pattern: str
    note: str = ""

    def matches(self, *values) -> bool:
        return any(wildcard_match(self.pattern, v) for v in values)

    def describe(self) -> str:
        return self.pattern + (f" ({self.note})" if self.note else "")


def first_match(entries: list[WatchEntry], *values) -> WatchEntry | None:
    for e in entries:
        if e.matches(*values):
            return e
    return None


def parse_watchlist(text: str) -> list[WatchEntry]:
    """A pasted or imported list: one entry per line, "pattern[, note]" (comma, semicolon or tab),
    '#' comments and a header row are skipped, duplicates dropped."""
    out: list[WatchEntry] = []
    seen: set[str] = set()
    first = True
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff").strip()
        if not line or line.startswith("#"):
            continue
        delim = "\t" if "\t" in line else ";" if ";" in line and "," not in line else ","
        try:
            cells = next(csv.reader([line], delimiter=delim))
        except (csv.Error, StopIteration):
            cells = [line]
        cells = [c.strip() for c in cells]
        pattern = cells[0] if cells else ""
        note = " ".join(c for c in cells[1:] if c)
        was_first, first = first, False
        if not pattern or (was_first and pattern.lower() in _HEADER_WORDS):
            continue
        k = pattern.upper()
        if k in seen:
            continue
        seen.add(k)
        out.append(WatchEntry(pattern, note))
    return out


def _entries(v) -> list[WatchEntry]:
    out = []
    for e in v if isinstance(v, list) else []:
        if isinstance(e, str) and e.strip():
            out.append(WatchEntry(e.strip()))
        elif isinstance(e, dict) and str(e.get("pattern", "")).strip():
            out.append(WatchEntry(str(e["pattern"]).strip(), str(e.get("note", "") or "")))
    return out


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------
@dataclass
class AlertRules:
    new_drone: bool = True
    drone_near: bool = False
    drone_near_m: float = 500.0
    plane_watch: bool = True
    planes: list[WatchEntry] = field(default_factory=list)
    squawk: bool = True
    low_plane: bool = False
    low_plane_km: float = 5.0
    low_plane_ft: float = 3000.0
    ship_watch: bool = True
    ships: list[WatchEntry] = field(default_factory=list)
    fpv: bool = True
    realert_min: float = 10.0          # alert again after the thing has been gone this long

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["planes"] = [{"pattern": e.pattern, "note": e.note} for e in self.planes]
        d["ships"] = [{"pattern": e.pattern, "note": e.note} for e in self.ships]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d) -> AlertRules:
        r = cls()
        if not isinstance(d, dict):
            return r
        for k, f in cls.__dataclass_fields__.items():
            if k not in d:
                continue
            v = d[k]
            if k in ("planes", "ships"):
                setattr(r, k, _entries(v))
            elif f.type in ("bool", bool):
                if isinstance(v, str):
                    v = v.strip().lower() in ("1", "true", "yes", "on")
                setattr(r, k, bool(v))
            else:
                try:
                    x = float(v)
                    if math.isfinite(x) and x >= 0:
                        setattr(r, k, x)
                except (TypeError, ValueError):
                    pass
        return r

    @classmethod
    def from_json(cls, s) -> AlertRules:
        if isinstance(s, (bytes, bytearray)):
            s = s.decode("utf-8", "replace")
        if isinstance(s, list):          # QSettings ini files can split a string with commas
            s = ",".join(str(x) for x in s)
        if not s or not isinstance(s, str):
            return cls()
        try:
            return cls.from_dict(json.loads(s))
        except (ValueError, TypeError):
            return cls()


# --------------------------------------------------------------------------
# Alerts
# --------------------------------------------------------------------------
@dataclass
class Alert:
    time: float
    kind: str                           # a KINDS key
    title: str                          # short, e.g. "Drone 1581F5FJD… appeared"
    detail: str = ""
    key: str = ""                       # the thing: ICAO, drone ID, MMSI, FPV Hz
    pos: tuple[float, float] | None = None   # (lat, lon) for "show on the map"
    severity: str = "info"              # info | warning | critical

    @property
    def what(self) -> str:
        return KINDS.get(self.kind, self.kind)

    @property
    def icon(self) -> str:
        return ICONS.get(self.kind, "🔔")

    def to_dict(self) -> dict:
        return {"time": self.time, "kind": self.kind, "title": self.title, "detail": self.detail,
                "key": self.key, "lat": None if self.pos is None else self.pos[0],
                "lon": None if self.pos is None else self.pos[1], "severity": self.severity}


def summarise(alerts: list[Alert], now: float | None = None) -> Alert | None:
    """One notification for a batch: the alert itself, or "3 alerts" led by the most severe."""
    alerts = [a for a in alerts if a is not None]
    if not alerts:
        return None
    if len(alerts) == 1:
        return alerts[0]
    top = max(alerts, key=lambda a: SEVERITY_RANK.get(a.severity, 0))
    rest = [a.title for a in alerts if a is not top]
    more = len(rest) - 4
    detail = "; ".join([top.title] + rest[:4]) + (f"; and {more} more" if more > 0 else "")
    return Alert(time.time() if now is None else now, "several", f"{len(alerts)} alerts: {top.title}",
                 detail, "", top.pos, top.severity)


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def _short(s: str, n: int = 12) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def _fmt_dist(m: float) -> str:
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def _squawk_code(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, int):
        return f"{v:04d}"
    return str(v).strip()


def _lock(obj):
    lk = getattr(obj, "lock", None)
    return lk if lk is not None else contextlib.nullcontext()


def _home(home) -> tuple[float, float] | None:
    try:
        if home is None:
            return None
        lat, lon = float(home[0]), float(home[1])
        return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None
    except (TypeError, ValueError, IndexError):
        return None


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class AlertEngine:
    def __init__(self, rules: AlertRules | None = None, realert_s: float | None = None,
                 id_grace_s: float = 10.0, fpv_fresh_s: float = DEFAULT_FRESH_S):
        self.rules = rules or AlertRules()
        if realert_s is not None:
            self.rules.realert_min = realert_s / 60.0
        self.id_grace_s = id_grace_s
        self.fpv_fresh_s = fpv_fresh_s
        self._last: dict[tuple[str, str], float] = {}      # (rule, thing) -> last time it matched
        self._first_seen: dict[str, float] = {}             # drone key -> when we first saw it

    @property
    def realert_s(self) -> float:
        return max(10.0, float(self.rules.realert_min) * 60.0)     # 0 would alert on every message

    def reset(self) -> None:
        """Forget what has been alerted (everything present alerts again)."""
        self._last.clear()
        self._first_seen.clear()

    def test_alert(self, now: float | None = None) -> Alert:
        return Alert(time.time() if now is None else now, "test", "Test alert",
                     "This is what an alert looks like. Pop-ups and sound follow the boxes on the Alerts tab.",
                     "test", None, "info")

    # ---- the core rule: once per appearance --------------------------------------------
    def _observe(self, kind: str, key: str, t_obs: float, now: float, fresh_s: float) -> bool:
        """`key` matched rule `kind`, as of its message at `t_obs`. True = alert now."""
        if now - t_obs > fresh_s:
            return False                         # old news: not "here now"; don't remember it either
        k = (kind, key)
        prev = self._last.get(k)
        if prev is not None and t_obs <= prev:
            return False                         # nothing heard since we last looked
        self._last[k] = t_obs
        return prev is None or t_obs - prev > self.realert_s

    def _move_state(self, old: str, new: str, kinds: tuple[str, ...]) -> None:
        for kind in kinds:
            t = self._last.pop((kind, old), None)
            if t is not None:
                self._last[(kind, new)] = max(t, self._last.get((kind, new), t))

    def _prune(self, now: float) -> None:
        keep = self.realert_s + 1800.0
        for k in [k for k, t in self._last.items() if now - t > keep]:
            del self._last[k]
        for k in [k for k, t in self._first_seen.items() if now - t > keep]:
            del self._first_seen[k]

    # ---- check ---------------------------------------------------------------------------
    def check(self, adsb_tracker=None, drone_tracker=None, ais_tracker=None, fpv_hits=None, home=None,
              now: float | None = None) -> list[Alert]:
        now = time.time() if now is None else now
        home = _home(home)
        r = self.rules
        out: list[Alert] = []
        if drone_tracker is not None and (r.new_drone or (r.drone_near and home)):
            out += self._drones(drone_tracker, home, now)
        if adsb_tracker is not None and ((r.plane_watch and r.planes) or r.squawk or (r.low_plane and home)):
            out += self._planes(adsb_tracker, home, now)
        if ais_tracker is not None and r.ship_watch and r.ships:
            out += self._ships(ais_tracker, home, now)
        if fpv_hits and r.fpv:
            out += self._fpv(fpv_hits, now)
        self._prune(now)
        return out

    # ---- drones (Remote ID) --------------------------------------------------------------
    def _drones(self, t, home, now) -> list[Alert]:
        fresh = float(getattr(t, "expire_s", DEFAULT_FRESH_S))
        rows, aliases = [], {}
        with _lock(t):
            drones = getattr(t, "drones", {})
            by_addr = getattr(t, "by_addr", {})
            for addr, key in by_addr.items():
                if addr != key:
                    aliases.setdefault(key, []).append(addr)
            for k, d in drones.items():
                if now - d.last_seen > fresh:
                    continue
                real = by_addr.get(k)
                if real is not None and real != k and real in drones:
                    continue                     # an old radio-address entry of a drone now known by serial
                rows.append((k, d.uas_id, d.ua_type, d.status, d.lat, d.lon, d.height, d.speed, d.op_lat,
                             d.op_lon, d.operator_id, d.self_id, d.via, d.last_seen))
        r = self.rules
        out = []
        for (k, uas_id, ua_type, status, lat, lon, height, speed, op_lat, op_lon, op_id, self_id, via,
             seen) in rows:
            for addr in aliases.get(k, ()):
                self._move_state(addr, k, ("new_drone", "drone_near"))
            first = self._first_seen.setdefault(k, now)
            if not uas_id and now - first < self.id_grace_s:
                continue                         # its serial may be a moment away: wait, don't alert twice
            pos = (lat, lon) if lat is not None and lon is not None else None
            dist = distance_m(lat, lon, *home) if pos and home else None
            name = uas_id or k
            bits = [f"ID {name}" + ("" if uas_id else " (radio address; no serial number yet)")]
            if ua_type:
                bits.append(ua_type)
            if status and status not in ("Airborne",):
                bits.append(status.lower())
            if height is not None:
                bits.append(f"{height:.0f} m up")
            if speed is not None:
                bits.append(f"{speed:.1f} m/s")
            if dist is not None:
                bits.append(f"{_fmt_dist(dist)} from home")
            if op_lat is not None and op_lon is not None:
                p = f"pilot at {op_lat:.5f}, {op_lon:.5f}"
                if home:
                    p += f" ({_fmt_dist(distance_m(op_lat, op_lon, *home))} from home)"
                bits.append(p)
            if op_id:
                bits.append(f"operator {op_id}")
            if self_id:
                bits.append(f"\u201c{self_id}\u201d")
            if via:
                bits.append(f"heard via {via}")
            detail = ", ".join(bits)
            if r.new_drone and self._observe("new_drone", k, seen, now, fresh):
                out.append(Alert(now, "new_drone", f"Drone {_short(name)} appeared", detail, k, pos, "warning"))
            if r.drone_near and dist is not None and dist <= r.drone_near_m and \
                    self._observe("drone_near", k, seen, now, fresh):
                out.append(Alert(now, "drone_near", f"Drone {_short(name)} within {_fmt_dist(dist)} of home",
                                 detail, k, pos, "critical"))
        return out

    # ---- aircraft (ADS-B) ------------------------------------------------------------------
    def _planes(self, t, home, now) -> list[Alert]:
        fresh = float(getattr(t, "expire_s", DEFAULT_FRESH_S))
        with _lock(t):
            rows = [(a.icao, a.callsign, getattr(a, "squawk", None), a.altitude, a.lat, a.lon, a.speed,
                     a.last_seen)
                    for a in getattr(t, "aircraft", {}).values() if now - a.last_seen <= fresh]
        r = self.rules
        out = []
        for icao, callsign, squawk, alt, lat, lon, speed, seen in rows:
            name = callsign or icao
            label = f"{callsign} ({icao})" if callsign else icao
            pos = (lat, lon) if lat is not None and lon is not None else None
            dist = distance_m(lat, lon, *home) if pos and home else None
            code = _squawk_code(squawk)
            bits = [label]
            if alt is not None:
                bits.append(f"{alt:,} ft")
            if speed is not None:
                bits.append(f"{speed:.0f} kt")
            if dist is not None:
                bits.append(f"{_fmt_dist(dist)} from home")
            elif pos is None:
                bits.append("no position yet")
            if code:
                bits.append(f"squawk {code}")
            info = ", ".join(bits)

            if r.plane_watch and r.planes:
                e = first_match(r.planes, callsign, icao)
                if e is not None and self._observe("plane_watch", icao, seen, now, fresh):
                    out.append(Alert(now, "plane_watch", f"Watched plane {name} spotted",
                                     f"{info}. On your watchlist as {e.describe()}.", icao, pos, "info"))
            if r.squawk and code in SQUAWKS and self._observe("squawk", f"{icao}:{code}", seen, now, fresh):
                out.append(Alert(now, "squawk", f"{name} squawking {code} ({SQUAWKS[code]})",
                                 f"{info}. {code} means {SQUAWKS[code]}.", f"{icao}:{code}", pos,
                                 "warning" if code == "7600" else "critical"))
            if r.low_plane and dist is not None and alt is not None and dist <= r.low_plane_km * 1000 \
                    and alt <= r.low_plane_ft and self._observe("low_plane", icao, seen, now, fresh):
                out.append(Alert(now, "low_plane", f"Low plane {name}: {alt:,} ft, {_fmt_dist(dist)} away",
                                 info, icao, pos, "warning"))
        return out

    # ---- ships (AIS) -------------------------------------------------------------------------
    def _ships(self, t, home, now) -> list[Alert]:
        fresh = float(getattr(t, "expire_s", DEFAULT_FRESH_S))
        with _lock(t):
            rows = [(s.mmsi, s.name, s.callsign, s.lat, s.lon, s.speed, s.destination, s.last_seen)
                    for s in getattr(t, "ships", {}).values() if now - s.last_seen <= fresh]
        out = []
        for mmsi, name, callsign, lat, lon, speed, dest, seen in rows:
            m = f"{int(mmsi):09d}" if isinstance(mmsi, int) or str(mmsi).isdigit() else str(mmsi)
            e = first_match(self.rules.ships, m, name, callsign)
            if e is None or not self._observe("ship_watch", m, seen, now, fresh):
                continue
            pos = (lat, lon) if lat is not None and lon is not None else None
            bits = [f"{name} (MMSI {m})" if name else f"MMSI {m}"]
            if callsign:
                bits.append(f"call sign {callsign}")
            if speed is not None:
                bits.append(f"{speed:.1f} kn")
            if dest:
                bits.append(f"bound for {dest}")
            if pos and home:
                bits.append(f"{_fmt_dist(distance_m(lat, lon, *home))} from home")
            out.append(Alert(now, "ship_watch", f"Watched ship {name or m} spotted",
                             f"{', '.join(bits)}. On your watchlist as {e.describe()}.", m, pos, "info"))
        return out

    # ---- FPV auto-scan -------------------------------------------------------------------------
    def _fpv(self, hits, now) -> list[Alert]:
        latest: dict[str, tuple[float, float, dict]] = {}     # Hz key -> (time, Hz, hit)
        for h in list(hits):
            try:
                t, hz = float(h["time"]), float(h["hz"])
            except (KeyError, TypeError, ValueError):
                continue
            k = str(int(round(hz)))
            if k not in latest or t > latest[k][0]:
                latest[k] = (t, hz, h)
        out = []
        for k, (t, hz, h) in latest.items():
            if not self._observe("fpv", k, t, now, self.fpv_fresh_s):
                continue
            mhz = hz / 1e6
            label = str(h.get("label") or "")
            std = str(h.get("standard") or "")
            where = f"{label} ({mhz:.0f} MHz)" if label else f"{mhz:.0f} MHz"
            detail = "Auto-scan found a live analog video picture" + (f" ({std})" if std else "")
            try:
                detail += f", {float(h['above']):.0f} dB above the noise"
            except (KeyError, TypeError, ValueError):
                pass
            out.append(Alert(now, "fpv", f"Live FPV video on {where}", detail + ".", k, None, "warning"))
        return out
