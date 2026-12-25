"""Weather satellite passes: which satellites still send pictures on 137 MHz, their orbit data
(TLEs from CelesTrak, cached, with a built-in fallback) and pass prediction with SGP4.

No Qt in here. All times are timezone-aware UTC datetimes (naive ones are taken as UTC);
the user interface converts them to local time.
"""
from __future__ import annotations

import datetime as _dt
import math
import os
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np

try:
    from sgp4.api import Satrec, jday
except ImportError:                       # the tab says so instead of predicting passes
    Satrec = None
    jday = None

UTC = _dt.timezone.utc
C_KM_S = 299792.458
EARTH_ROT = 7.292115146706979e-5          # rad/s
WGS84_A = 6378.137                        # km
WGS84_F = 1 / 298.257223563

CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR={norad}&FORMAT=TLE"
USER_AGENT = "HackRF-Studio"
MAX_AGE_H = 24.0          # download fresh orbit data when the cached copy is older than this
FORCE_MIN_AGE_H = 2.0     # even Refresh doesn't download again sooner (CelesTrak blocks heavy users)
RETRY_AFTER_S = 3600.0    # after a failed download, wait this long before trying again on its own
OLD_TLE_DAYS = 7.0        # the UI warns when the orbit data is older than this

# Satellites sending pictures on 137 MHz. NOAA 15/18/19 (APT) were switched off in 2025.
SATELLITES = [
    {"name": "Meteor-M2-4", "norad": 59051, "freq_hz": 137.1e6, "mode": "LRPT",
     "lrpt_mode": "auto", "note": "", "possibly_off": False},
    {"name": "Meteor-M2-3", "norad": 57166, "freq_hz": 137.9e6, "mode": "LRPT",
     "lrpt_mode": "auto", "note": "currently off (its transmitter may come back)", "possibly_off": True},
]

# Fallback orbit data (from SatNOGS DB, Dec 2026), used when there's no internet and no cached copy.
BUILTIN_TLES = {
    59051: ("METEOR-M2 4",
            "1 59051U 24039A   26354.58855470 -.00000021  00000-0  10277-4 0  9995",
            "2 59051  98.7297 311.7878 0007085 359.8387   0.2788 14.22446628145769"),
    57166: ("METEOR-M2 3",
            "1 57166U 23091A   26353.94141988 -.00000025  00000-0  77199-5 0  9999",
            "2 57166  98.5848  44.8731 0003847   6.9641 353.1591 14.24058716180952"),
}

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def satellite(norad: int) -> dict | None:
    for s in SATELLITES:
        if s["norad"] == int(norad):
            return dict(s)
    return None


def have_sgp4() -> bool:
    return Satrec is not None


def parse_home(lat, lon) -> tuple[float, float] | None:
    """(lat, lon) from settings text or numbers ('41.88', '-87,63'), or None if missing/out of range."""
    try:
        la = float(str(lat).strip().replace(",", "."))
        lo = float(str(lon).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(la) and math.isfinite(lo) and -90 <= la <= 90 and -180 <= lo <= 180):
        return None
    return la, lo


# ---- TLEs ---------------------------------------------------------------------------------
def tle_checksum(line: str) -> int:
    s = 0
    for ch in line[:68]:
        if ch.isdigit():
            s += int(ch)
        elif ch == "-":
            s += 1
    return s % 10


def tle_epoch(line1: str) -> _dt.datetime:
    yy = int(line1[18:20])
    day = float(line1[20:32])
    year = 2000 + yy if yy < 57 else 1900 + yy
    return _dt.datetime(year, 1, 1, tzinfo=UTC) + _dt.timedelta(days=day - 1)


@dataclass
class Tle:
    name: str
    line1: str
    line2: str
    source: str = "built-in"              # "downloaded", "cache" or "built-in"
    fetched: _dt.datetime | None = None   # when it was downloaded (None for the built-in copy)
    error: str = ""                       # why the last download failed, if it did
    _satrec: object = field(default=None, repr=False, compare=False)

    @property
    def norad(self) -> int:
        return int(self.line1[2:7])

    @property
    def epoch(self) -> _dt.datetime:
        return tle_epoch(self.line1)

    @property
    def satrec(self):
        if self._satrec is None:
            if Satrec is None:
                raise RuntimeError("The sgp4 package isn't installed (pip install sgp4).")
            self._satrec = Satrec.twoline2rv(self.line1, self.line2)
        return self._satrec

    def age_days(self, now: _dt.datetime | None = None) -> float:
        """How old the orbit data is (since its epoch). Predictions drift as this grows."""
        return (_utc(now) - self.epoch).total_seconds() / 86400.0

    def fetched_hours(self, now: _dt.datetime | None = None) -> float | None:
        if self.fetched is None:
            return None
        return (_utc(now) - self.fetched).total_seconds() / 3600.0

    def text(self) -> str:
        return f"{self.name}\n{self.line1}\n{self.line2}\n"


def parse_tle(text: str, norad: int | None = None) -> Tle:
    """The first valid TLE in `text` (2 or 3 line format). Raises ValueError."""
    lines = [l.rstrip() for l in text.replace("\r", "").split("\n") if l.strip()]
    for i in range(len(lines) - 1):
        l1, l2 = lines[i], lines[i + 1]
        if not (l1.startswith("1 ") and l2.startswith("2 ") and len(l1) >= 69 and len(l2) >= 69):
            continue
        l1, l2 = l1[:69], l2[:69]
        if l1[2:7] != l2[2:7]:
            raise ValueError("TLE lines are for different satellites")
        if norad is not None and int(l1[2:7]) != int(norad):
            raise ValueError(f"TLE is for satellite {l1[2:7].strip()}, not {norad}")
        if tle_checksum(l1) != int(l1[68]) or tle_checksum(l2) != int(l2[68]):
            raise ValueError("TLE checksum error")
        name = lines[i - 1].strip() if i > 0 and not lines[i - 1].startswith(("1 ", "2 ")) else ""
        if name.startswith("0 "):
            name = name[2:].strip()
        return Tle(name or f"NORAD {l1[2:7].strip()}", l1, l2)
    raise ValueError("no TLE found" + (f": {text.strip()[:80]!r}" if text.strip() else ""))


def builtin_tle(norad: int) -> Tle | None:
    t = BUILTIN_TLES.get(int(norad))
    return Tle(t[0], t[1], t[2], source="built-in") if t else None


def cache_path(cache_dir: str, norad: int) -> str:
    return os.path.join(cache_dir, f"tle_{int(norad)}.txt")


def read_cache(cache_dir: str | None, norad: int) -> Tle | None:
    """The cached TLE (fetched = the file's modification time) or None."""
    if not cache_dir:
        return None
    p = cache_path(cache_dir, norad)
    try:
        with open(p, encoding="ascii", errors="replace") as f:
            tle = parse_tle(f.read(), norad)
        tle.source = "cache"
        tle.fetched = _dt.datetime.fromtimestamp(os.path.getmtime(p), UTC)
        return tle
    except (OSError, ValueError):
        return None


def write_cache(cache_dir: str, tle: Tle) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    p = cache_path(cache_dir, tle.norad)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="ascii") as f:
        f.write(tle.text())
    os.replace(tmp, p)


def fetch_tle(norad: int, timeout: float = 10.0) -> Tle:
    """Download the current TLE from CelesTrak. Raises OSError/ValueError on failure."""
    req = urllib.request.Request(CELESTRAK_URL.format(norad=int(norad)), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read(65536).decode("ascii", errors="replace")
    tle = parse_tle(text, norad)
    tle.source = "downloaded"
    tle.fetched = _dt.datetime.now(UTC)
    return tle


_last_failure: dict[tuple[str, int], float] = {}     # (cache dir, norad) -> time.monotonic()


def load_tle(norad: int, cache_dir: str | None, network: bool = True, force: bool = False,
             max_age_h: float = MAX_AGE_H, now: _dt.datetime | None = None, timeout: float = 10.0) -> Tle | None:
    """The best orbit data available for a satellite.

    Uses the cached copy while it's younger than `max_age_h`; otherwise (or with `force`, if the
    cache is older than FORCE_MIN_AGE_H) downloads from CelesTrak and caches it. When the download
    fails: the cached copy, else the built-in one, whichever is newer; `.error` says what went wrong.
    With network=False nothing is downloaded. Blocks for up to `timeout` s: call it off the GUI thread.
    """
    now = _utc(now)
    cached = read_cache(cache_dir, norad)
    age_h = cached.fetched_hours(now) if cached else None
    # (a file written a moment ago can look a few ms 'in the future' on Windows: only a clock
    # that went back by more than a few minutes counts as a bad age)
    want = cached is None or age_h is None or age_h >= max_age_h or age_h < -0.1 \
        or (force and age_h >= FORCE_MIN_AGE_H)
    error = ""
    if network and want:
        key = (os.path.abspath(cache_dir) if cache_dir else "", int(norad))
        failed = _last_failure.get(key)
        if force or failed is None or time.monotonic() - failed >= RETRY_AFTER_S:
            try:
                tle = fetch_tle(norad, timeout)
                _last_failure.pop(key, None)
                if cache_dir:
                    try:
                        write_cache(cache_dir, tle)
                    except OSError:
                        pass
                return tle
            except Exception as e:    # noqa: BLE001 - offline, blocked, bad answer: fall back
                _last_failure[key] = time.monotonic()
                error = _short_error(e)
        else:
            error = "download failed earlier, will retry later"
    best = None
    for cand in (cached, builtin_tle(norad)):
        if cand is not None and (best is None or cand.epoch > best.epoch):
            best = cand
    if best is not None:
        best.error = error
    return best


def _short_error(e: Exception) -> str:
    reason = getattr(e, "reason", None)
    if getattr(e, "code", None):
        return f"HTTP {e.code}"
    if reason is not None:
        return str(reason)[:120]
    return (str(e) or type(e).__name__)[:120]


def describe_age(tle: Tle | None, now: _dt.datetime | None = None) -> tuple[str, bool]:
    """('Orbit data 1.2 days old, downloaded 3 h ago', too_old?) for the UI."""
    if tle is None:
        return "No orbit data", True
    days = tle.age_days(now)
    parts = [f"Orbit data {days:.1f} days old" if days >= 1 else
             f"Orbit data {max(0.0, days) * 24:.0f} h old"]
    h = tle.fetched_hours(now)
    if tle.source == "built-in":
        parts.append("built-in copy")
    elif h is not None:
        parts.append("downloaded " + ("just now" if h < 1 / 60 else f"{h * 60:.0f} min ago" if h < 1
                                       else f"{h:.0f} h ago" if h < 48 else f"{h / 24:.0f} days ago"))
    if tle.error:
        parts.append(f"couldn't update: {tle.error}")
    return ", ".join(parts), days > OLD_TLE_DAYS


# ---- geometry -----------------------------------------------------------------------------
def _utc(t: _dt.datetime | None) -> _dt.datetime:
    if t is None:
        return _dt.datetime.now(UTC)
    if t.tzinfo is None:
        return t.replace(tzinfo=UTC)
    return t.astimezone(UTC)


def _satrec(sat):
    """Accepts a Tle, an sgp4 Satrec, a (line1, line2) pair or a dict with a 'tle' entry."""
    if isinstance(sat, dict):
        sat = sat.get("tle")
    if isinstance(sat, Tle):
        return sat.satrec
    if isinstance(sat, (tuple, list)) and len(sat) >= 2:
        if Satrec is None:
            raise RuntimeError("The sgp4 package isn't installed (pip install sgp4).")
        return Satrec.twoline2rv(sat[-2], sat[-1])
    if sat is not None and hasattr(sat, "sgp4_array"):
        return sat
    raise ValueError("no orbit data for this satellite")


def _gmst(jd_ut1: np.ndarray) -> np.ndarray:
    """Greenwich mean sidereal time (IAU-82, as used with SGP4's TEME frame), radians."""
    t = (jd_ut1 - 2451545.0) / 36525.0
    sec = -6.2e-6 * t ** 3 + 0.093104 * t ** 2 + (876600.0 * 3600 + 8640184.812866) * t + 67310.54841
    return np.mod(np.radians(sec / 240.0), 2 * np.pi)


def observer_ecef(lat: float, lon: float, alt_m: float = 0.0) -> np.ndarray:
    la, lo = math.radians(lat), math.radians(lon)
    e2 = WGS84_F * (2 - WGS84_F)
    n = WGS84_A / math.sqrt(1 - e2 * math.sin(la) ** 2)
    h = alt_m / 1000.0
    return np.array([(n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
                     (n * (1 - e2) + h) * math.sin(la)])


def _look(satrec, lat, lon, alt_m, jd, fr):
    """Vectorised: azimuth, elevation (deg), range (km), range rate (km/s, + = moving away)."""
    jd = np.atleast_1d(np.asarray(jd, float))
    fr = np.atleast_1d(np.asarray(fr, float))
    jd, fr = np.broadcast_arrays(jd, fr)
    err, r, v = satrec.sgp4_array(np.ascontiguousarray(jd), np.ascontiguousarray(fr))
    th = _gmst(jd + fr)
    c, s = np.cos(th), np.sin(th)
    x = c * r[:, 0] + s * r[:, 1]                 # TEME -> Earth-fixed (polar motion ignored)
    y = -s * r[:, 0] + c * r[:, 1]
    z = r[:, 2]
    vx = c * v[:, 0] + s * v[:, 1] + EARTH_ROT * y
    vy = -s * v[:, 0] + c * v[:, 1] - EARTH_ROT * x
    vz = v[:, 2]
    o = observer_ecef(lat, lon, alt_m)
    dx, dy, dz = x - o[0], y - o[1], z - o[2]
    la, lo = math.radians(lat), math.radians(lon)
    sla, cla, slo, clo = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
    east = -slo * dx + clo * dy
    north = -sla * clo * dx - sla * slo * dy + cla * dz
    up = cla * clo * dx + cla * slo * dy + sla * dz
    rng = np.sqrt(dx * dx + dy * dy + dz * dz)
    el = np.degrees(np.arctan2(up, np.hypot(east, north)))
    az = np.mod(np.degrees(np.arctan2(east, north)), 360.0)
    rr = (dx * vx + dy * vy + dz * vz) / rng
    bad = err != 0
    if bad.any():
        for a in (az, el, rng, rr):
            a[bad] = np.nan
    return az, el, rng, rr


def _jd(t: _dt.datetime) -> tuple[float, float]:
    t = _utc(t)
    return jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)


def look(sat, lat: float, lon: float, alt_m: float, t: _dt.datetime | None = None):
    """(azimuth deg, elevation deg, range km, range rate km/s) of the satellite seen from home at `t`.
    Range rate is positive while the satellite moves away."""
    jd, fr = _jd(_utc(t))
    az, el, rng, rr = _look(_satrec(sat), lat, lon, alt_m, jd, fr)
    return float(az[0]), float(el[0]), float(rng[0]), float(rr[0])


def doppler_hz(freq_hz: float, range_rate_km_s: float) -> float:
    """Received minus transmitted frequency: positive while the satellite comes closer."""
    return -float(freq_hz) * float(range_rate_km_s) / C_KM_S


def compass(az: float) -> str:
    return COMPASS[int((az % 360) / 45.0 + 0.5) % 8]


@dataclass
class Pass:
    aos: _dt.datetime                # rises above the horizon
    los: _dt.datetime                # sets
    tmax: _dt.datetime               # highest point
    max_el: float                    # degrees
    aos_az: float
    los_az: float
    max_az: float
    norad: int = 0

    @property
    def duration_s(self) -> float:
        return (self.los - self.aos).total_seconds()

    @property
    def direction(self) -> str:
        """'N to S', 'SE to NW'..."""
        return f"{compass(self.aos_az)} to {compass(self.los_az)}"

    @property
    def side(self) -> str:
        """Where to look at the highest point: 'overhead' or a compass direction."""
        return "overhead" if self.max_el >= 80 else compass(self.max_az)

    def key(self) -> tuple[int, str]:
        return (self.norad, self.aos.strftime("%Y%m%d%H%M"))


def passes(sat, lat: float, lon: float, alt_m: float = 0.0, start: _dt.datetime | None = None,
           hours: float = 36.0, min_elev: float = 10.0, horizon: float = 0.0, step_s: float = 30.0) -> list[Pass]:
    """Passes whose highest point is at least `min_elev` degrees, sorted by time: every pass that
    hasn't ended by `start` (a pass in progress is included, with its real AOS) and rises before
    start + hours. AOS/LOS are when the satellite crosses `horizon` degrees of elevation."""
    rec = _satrec(sat)
    norad = int(getattr(rec, "satnum", 0) or 0)
    start = _utc(start)
    t0 = start - _dt.timedelta(minutes=30)
    end_s = (hours * 60 + 60) * 60.0
    offs = np.arange(0.0, end_s + step_s, step_s)
    jd0, fr0 = _jd(t0)

    def elev(o):
        return _look(rec, lat, lon, alt_m, jd0, fr0 + np.asarray(o, float) / 86400.0)

    _az, el, _r, _rr = elev(offs)
    above = np.nan_to_num(el, nan=-90.0) > horizon
    d = np.diff(above.astype(np.int8))
    rises = np.flatnonzero(d == 1)
    sets = np.flatnonzero(d == -1)
    out = []
    for i in rises:
        later = sets[sets >= i]
        if not len(later):
            break
        j = later[0]
        aos_s = _crossing(elev, offs[i], offs[i + 1], horizon, rising=True)
        los_s = _crossing(elev, offs[j], offs[j + 1], horizon, rising=False)
        fine = np.arange(aos_s, los_s + 1.0, 1.0)
        faz, fel, _, _ = elev(fine)
        if not np.isfinite(fel).any():
            continue
        k = int(np.nanargmax(fel))
        tk, emax = fine[k], fel[k]
        if 0 < k < len(fine) - 1:           # parabola through the top three samples
            a, b, c = fel[k - 1], fel[k], fel[k + 1]
            den = a - 2 * b + c
            if den < 0:
                dt = 0.5 * (a - c) / den
                tk = fine[k] + dt
                emax = b - 0.25 * (a - c) * dt
        if emax < min_elev:
            continue
        aaz, _, _, _ = elev([aos_s, los_s])
        p = Pass(aos=t0 + _dt.timedelta(seconds=float(aos_s)), los=t0 + _dt.timedelta(seconds=float(los_s)),
                 tmax=t0 + _dt.timedelta(seconds=float(tk)), max_el=float(emax), aos_az=float(aaz[0]),
                 los_az=float(aaz[1]), max_az=float(faz[k]), norad=norad)
        if p.los > start and p.aos < start + _dt.timedelta(hours=hours):
            out.append(p)
    return out


def _crossing(elev, a: float, b: float, level: float, rising: bool) -> float:
    """Time (s) between a and b where the elevation crosses `level`, to well under a second."""
    t = np.linspace(a, b, int(max(2, (b - a) / 0.5)) + 1)
    _, e, _, _ = elev(t)
    e = np.nan_to_num(e, nan=-90.0) - level
    idx = np.flatnonzero((e[:-1] <= 0) & (e[1:] > 0)) if rising else np.flatnonzero((e[:-1] > 0) & (e[1:] <= 0))
    if not len(idx):
        return float(b if rising else a)
    k = idx[0]
    e0, e1 = e[k], e[k + 1]
    return float(t[k] + (t[k + 1] - t[k]) * (-e0 / (e1 - e0) if e1 != e0 else 0.5))


def next_pass(pass_list: list[Pass], now: _dt.datetime | None = None, min_elev: float = 0.0) -> Pass | None:
    """The pass in progress or the next one at least `min_elev` degrees high."""
    now = _utc(now)
    for p in pass_list:
        if p.los > now and p.max_el >= min_elev:
            return p
    return None
