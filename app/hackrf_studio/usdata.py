"""The built-in US list: trunked radio sites, railroad base stations, airports and ham repeaters.

Read from us_stations.json.gz, which tools/make_us_stations.py builds from public FCC and FAA files
and the open HearHam repeater list (see there for what is left out).  Also makes the ready-to-scan
nationwide lists (weather, marine, ...) from the app's own frequency list.  No Qt.
"""
from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass

import numpy as np

from . import scanlib as L

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "us_stations.json.gz")
KINDS = {"safety": "Public safety trunked", "business": "Business trunked", "rail": "Railroads",
         "air": "Airports", "ham": "Ham repeaters"}
SOURCE_NOTE = ("From FCC and FAA public records and HearHam.com. A license doesn't prove a station is on the air, "
               "and federal systems aren't listed.")


@dataclass(frozen=True)
class Station:
    kind: str
    name: str
    place: str
    state: str
    lat: float
    lon: float
    freqs: tuple              # MHz
    note: str = ""            # likely system type, or a repeater's mode and tone
    labels: tuple = ()        # airports: what each frequency is for
    miles: float | None = None

    @property
    def trunked(self) -> bool:
        return self.kind in ("safety", "business")

    @property
    def mode(self) -> str:
        return "AM" if self.kind == "air" else "NFM"

    def label(self, i: int) -> str:
        return self.labels[i] if i < len(self.labels) else self.note if self.kind == "ham" else ""


class Stations:
    def __init__(self, path: str = PATH):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            d = json.load(fh)
        self.sources: dict = d.get("sources", {})
        self.rows: list[tuple[str, list]] = []
        for table in ("trunk", "rail", "air", "ham"):
            for r in d.get(table, []):
                kind = {"S": "safety", "B": "business"}[r[6][0]] if table == "trunk" else table
                self.rows.append((kind, r))
        self._lat = np.array([r[3] for _k, r in self.rows], float)
        self._lon = np.array([r[4] for _k, r in self.rows], float)
        self._kind = np.array([k for k, _r in self.rows])
        self._state = np.array([r[2] for _k, r in self.rows])
        self._text = [f"{r[0]} {r[1]} {r[2]}".lower() for _k, r in self.rows]
        self.states = sorted(set(self._state.tolist()) - {""})

    def _station(self, i: int, miles) -> Station:
        kind, r = self.rows[i]
        air = kind == "air"
        note = r[6][1] if kind in ("safety", "business") else "" if air else r[6]
        return Station(kind, r[0], r[1], r[2], r[3], r[4], tuple(r[5]), note, tuple(r[6]) if air else (), miles)

    def search(self, text: str = "", kinds=None, state: str = "", near: tuple[float, float] | None = None,
               miles: float = 0.0, limit: int = 500) -> tuple[list[Station], int]:
        """-> (stations, how many match in all).  Nearest first when `near` is given, else by name.
        A word that is a number looks for that frequency in MHz."""
        ok = np.ones(len(self.rows), bool)
        if kinds is not None:
            ok &= np.isin(self._kind, list(kinds))
        if state:
            ok &= self._state == state
        dist = None
        if near is not None:
            la, lo = np.radians(near[0]), np.radians(near[1])
            a, b = np.radians(self._lat), np.radians(self._lon)
            h = np.sin((a - la) / 2) ** 2 + np.cos(la) * np.cos(a) * np.sin((b - lo) / 2) ** 2
            dist = 2 * 3958.76 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
            if miles > 0:
                ok &= dist <= miles
        idx = np.flatnonzero(ok)
        for w in text.lower().split():
            try:
                f = float(w)
            except ValueError:
                f = 0.0
            idx = [i for i in idx if w in self._text[i] or (f >= 28 and any(abs(x - f) < 0.003 for x in self.rows[i][1][5]))]
        if dist is not None:
            idx = sorted(idx, key=lambda i: dist[i])
        else:
            idx = sorted(idx, key=lambda i: self._text[i])
        return [self._station(i, None if dist is None else float(dist[i])) for i in idx[:limit]], len(idx)


def to_system(st: Station) -> L.System:
    """A scanner system for one station.  A trunked one gets all its licensed frequencies as possible
    control channels, because licences don't say which one it is."""
    where = ", ".join(x for x in (st.place, st.state) if x)
    if st.trunked:
        site = L.Site(name=where or "Site 1", control_channels=[f * 1e6 for f in st.freqs])
        return L.System(name=st.name, type="Auto", sites=[site])
    tag = {"rail": "Railroad", "air": "Aircraft", "ham": "Ham"}[st.kind]
    dep = L.Department(name=where or st.name, channels=[
        L.Channel(name=f"{st.name} {st.label(i)}".strip(), freq=f * 1e6, mode="AM" if st.kind == "air" else "AUTO", tag=tag)
        for i, f in enumerate(st.freqs)])
    return L.System(name=st.name, type="Conventional", departments=[dep])


def control_bands(freqs_hz, fs: float, name: str = "") -> list[tuple[str, float, float]]:
    """Bands for the control channel finder that cover just these frequencies, one tuning each."""
    span = 0.4 * fs - 60e3 - 20e3
    out: list[list] = []
    for f in sorted(freqs_hz):
        if out and f - out[-1][1] <= span:
            out[-1][2] = f
        else:
            out.append([name or "Listed frequencies", f, f])
    return [(n, lo - 10e3, hi + 10e3) for n, lo, hi in out]


# ---- ready-to-scan nationwide lists -------------------------------------------------------------
LISTS_VERSION = 1
# list name -> (category in the frequency list, service type, highest frequency in MHz)
READY = {"NOAA Weather Radio": ("Weather", "Other"), "Marine VHF": ("Marine", "Other"),
         "Railroad channels": ("Railroad", "Railroad"), "Airband, common channels": ("Aircraft and aviation", "Aircraft"),
         "FRS / GMRS": ("FRS / GMRS walkie-talkies", "Other"), "MURS and business": ("MURS and business", "Business"),
         "Public safety interop": ("Public safety interop", "Interop"),
         "Ham calling and simplex": ("Amateur radio: VHF/UHF", "Ham")}


def ready_lists() -> list[L.FavoritesList]:
    """The nationwide lists, switched off: tick one in the scanner to scan it."""
    from .catalog import load_builtin
    cats = {name: items for name, _note, items in load_builtin()}
    out = []
    for title, (cat, tag) in READY.items():
        chans, seen = [], set()
        for p in cats.get(cat, []):
            if p.is_range or p.mode not in ("NFM", "AM", "FM", "RAIL") or not 28 <= p.freq / 1e6 < 960:
                continue
            if title == "NOAA Weather Radio" and not p.name.startswith("NOAA") or round(p.freq) in seen:
                continue
            seen.add(round(p.freq))
            digital = cat == "Public safety interop" and 763e6 < p.freq < 776e6
            chans.append(L.Channel(name=p.name, freq=float(p.freq), tag=tag,
                                   mode="P25" if digital else "AM" if p.mode == "AM" else "NFM"))
        if chans:
            out.append(L.FavoritesList(name=title, enabled=False, source=f"ready:{title}", systems=[
                L.System(name=title, type="Conventional", departments=[L.Department(name=title, channels=chans)])]))
    return out


def preload(db: L.ScanDatabase) -> int:
    """Add the nationwide lists once.  Ones the user deletes stay deleted."""
    if db.ready_lists >= LISTS_VERSION:
        return 0
    have = {f.source for f in db.favorites}
    new = [f for f in ready_lists() if f.source not in have]
    db.favorites += new
    db.ready_lists = LISTS_VERSION
    return len(new)
