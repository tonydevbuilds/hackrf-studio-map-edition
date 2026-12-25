"""Scanner database: what the trunk scanner listens to.  Pure Python, no Qt needed
(except `default_path()`, which asks Qt for the app data folder when it is available).

Layout, the way a modern digital scanner organises it:

    ScanDatabase
      favorites: [FavoritesList]          named collections, each switched on or off
        systems: [System]                 a trunked system (P25, DMR, ...) or a set of conventional groups
          sites: [Site]                   control channels, location (lat/lon + range), band plan / LCN table
          departments: [Department]       groups of channels (agencies), optional location of their own
            channels: [Channel]           a talkgroup (trunked) or a frequency (conventional)

Each channel has a name, a service type (Fire Dispatch, Law Dispatch, ...), priority, lockout,
record and alert flags.  Location control keeps only the sites (and conventional departments)
whose range covers where you are.  Everything is saved as JSON (`ScanDatabase.save/load`).

Receive only: nothing here talks to a radio.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field, fields, replace

SYSTEM_TYPES = ["P25", "DMR", "NXDN", "SmartNet", "EDACS", "LTR", "MPT1327", "TETRA", "Auto", "Conventional"]
# "Auto": a trunked system whose protocol is found by listening to its control channel
TRUNKED_TYPES = [t for t in SYSTEM_TYPES if t != "Conventional"]
PROTOCOLS = [t for t in TRUNKED_TYPES if t != "Auto"]
CHANNEL_MODES = ["AUTO", "NFM", "FM", "AM", "P25", "DMR", "NXDN"]

# Service types (the numbering RadioReference and most scanner databases share).  Names are ours.
SERVICE_TYPES = {
    1: "Multi-Dispatch", 2: "Law Dispatch", 3: "Fire Dispatch", 4: "EMS Dispatch", 6: "Multi-Tac",
    7: "Law Tac", 8: "Fire-Tac", 9: "EMS-Tac", 11: "Interop", 12: "Hospital", 13: "Ham",
    14: "Public Works", 15: "Aircraft", 16: "Federal", 17: "Business", 20: "Railroad", 21: "Other",
    22: "Multi-Talk", 23: "Law Talk", 24: "Fire-Talk", 25: "EMS-Talk", 26: "Transportation",
    29: "Emergency Ops", 30: "Military", 31: "Media", 32: "Schools", 33: "Security", 34: "Utilities",
    35: "Data", 36: "Deprecated", 37: "Corrections",
}
SERVICE_NAMES = sorted(set(SERVICE_TYPES.values()))
# broad groups for quick filters on the Scanner tab
SERVICE_GROUPS = {
    "Police": ["Law Dispatch", "Law Tac", "Law Talk", "Corrections", "Security"],
    "Fire": ["Fire Dispatch", "Fire-Tac", "Fire-Talk"],
    "EMS": ["EMS Dispatch", "EMS-Tac", "EMS-Talk", "Hospital"],
    "Multi / interop": ["Multi-Dispatch", "Multi-Tac", "Multi-Talk", "Interop", "Emergency Ops"],
    "Public works & utilities": ["Public Works", "Utilities", "Transportation", "Schools"],
    "Other": ["Ham", "Aircraft", "Federal", "Business", "Railroad", "Other", "Military", "Media", "Data",
              "Deprecated"],
}

MILE_M = 1609.344


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def norm_tgid(v) -> str:
    """Talkgroup ids compare as text: '01001', 1001 and '1001.0' are the same; '1-05-123' stays."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    s = str(v).strip()
    if s.isdigit():
        return str(int(s))
    try:
        f = float(s)
        if f.is_integer() and "e" not in s.lower():
            return str(int(f))
    except ValueError:
        pass
    return s


def service_name(v) -> str:
    """A service type id (int or digits) or name -> its name ('' for none)."""
    if v is None or v == "":
        return ""
    try:
        i = int(str(v).strip())
        return SERVICE_TYPES.get(i, f"Custom {i}" if i > 0 else "")
    except ValueError:
        return str(v).strip()


def distance_mi(lat1, lon1, lat2, lon2) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a))) / MILE_M


def parse_latlon(text: str) -> tuple[float, float] | None:
    """'41.88, -87.63' / '41.88 -87.63' -> (lat, lon); None if it isn't one."""
    s = (text or "").replace(";", ",").replace(",", " ").split()
    if len(s) != 2:
        return None
    try:
        lat, lon = float(s[0]), float(s[1])
    except ValueError:
        return None
    if -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return None


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------
class _Rec:
    """dataclass <-> dict with nested lists of records, unknown keys ignored."""
    _children: dict = {}

    def to_dict(self) -> dict:
        d = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in self._children:
                v = [c.to_dict() for c in v]
            elif isinstance(v, set):
                v = sorted(v)
            elif isinstance(v, dict):
                v = {str(k): val for k, val in v.items()}
            d[f.name] = v
        return d

    @classmethod
    def from_dict(cls, d: dict):
        if not isinstance(d, dict):
            raise ValueError(f"{cls.__name__}: expected an object")
        kw = {}
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d[f.name]
            if f.name in cls._children:
                sub = cls._children[f.name]
                v = [sub.from_dict(x) for x in (v or []) if isinstance(x, dict)]
            kw[f.name] = v
        obj = cls(**kw)
        obj._fix()
        return obj

    def _fix(self) -> None:
        pass


@dataclass
class Channel(_Rec):
    name: str = ""
    tgid: str = ""                 # talkgroup (trunked systems); '' for conventional
    freq: float = 0.0              # Hz (conventional channels)
    mode: str = "AUTO"             # AUTO / NFM / FM / AM / P25 / DMR / NXDN
    tone: str = ""                 # CTCSS/DCS/NAC/colour code as text, informational (e.g. 'C100.0', 'NAC=293')
    tag: str = ""                  # service type name
    priority: bool = False
    lockout: bool = False          # never stop on it ("avoid")
    record: bool = False
    alert: bool = False
    delay_s: float = 2.0           # conventional: how long to stay after the signal stops
    id: str = field(default_factory=new_id)

    def _fix(self):
        self.tgid = norm_tgid(self.tgid)
        try:
            self.freq = float(self.freq or 0.0)
        except (TypeError, ValueError):
            self.freq = 0.0
        self.mode = str(self.mode or "AUTO").upper()
        for k in ("priority", "lockout", "record", "alert"):
            setattr(self, k, bool(getattr(self, k)))


@dataclass
class Department(_Rec):
    name: str = ""
    lockout: bool = False
    lat: float | None = None       # optional location (conventional groups, or talkgroup groups)
    lon: float | None = None
    range_mi: float = 0.0
    areas: list = field(default_factory=list)       # [[lat1, lon1, lat2, lon2], ...] rectangles
    channels: list = field(default_factory=list)
    id: str = field(default_factory=new_id)
    _children = {"channels": Channel}

    def has_location(self) -> bool:
        return (self.lat is not None and self.lon is not None and self.range_mi > 0) or bool(self.areas)


@dataclass
class Site(_Rec):
    name: str = ""
    control_channels: list = field(default_factory=list)   # Hz (all of the site's frequencies when the
    #                                                          system has no dedicated control channel)
    lcns: dict = field(default_factory=dict)               # LCN (str) -> Hz, for EDACS / LTR / MPT
    band_plan: list = field(default_factory=list)          # P25 / Motorola: [{"ident", "base", "spacing", "offset"}]
    lat: float | None = None
    lon: float | None = None
    range_mi: float = 0.0
    areas: list = field(default_factory=list)
    modulation: str = "AUTO"
    band_type: str = ""            # Motorola: Standard / Splinter / Custom; EDACS: Wide / Narrow
    nac: str = ""
    lockout: bool = False
    id: str = field(default_factory=new_id)

    def _fix(self):
        self.control_channels = [float(f) for f in (self.control_channels or []) if _num(f)]
        self.lcns = {str(k): float(v) for k, v in (self.lcns or {}).items() if _num(v)}

    def has_location(self) -> bool:
        return (self.lat is not None and self.lon is not None and self.range_mi > 0) or bool(self.areas)

    def channel_freq(self, ch) -> float | None:
        """A P25-style 16-bit channel id (band plan) or an LCN -> Hz."""
        if ch is None:
            return None
        if str(ch) in self.lcns:
            return self.lcns[str(ch)]
        try:
            c = int(ch)
        except (TypeError, ValueError):
            return None
        ident, num = (c >> 12) & 0xF, c & 0xFFF
        for bp in self.band_plan:
            if "ident" in bp and int(bp["ident"]) == ident and bp.get("spacing"):
                return float(bp["base"]) + num * float(bp["spacing"])
        for bp in self.band_plan:            # Motorola custom plans: lower + (channel - offset) * spacing
            if "lower" in bp and bp.get("spacing") and c >= int(bp.get("offset", 0)):
                f = float(bp["lower"]) + (c - int(bp.get("offset", 0))) * float(bp["spacing"])
                if not bp.get("upper") or f <= float(bp["upper"]) + 1:
                    return f
        return None


@dataclass
class System(_Rec):
    name: str = ""
    type: str = "P25"              # one of SYSTEM_TYPES
    sys_id: str = ""               # WACN/system id, NAC, colour code... informational
    id_search: bool = True         # also follow talkgroups that aren't listed (shown by their number)
    lockout: bool = False
    avoid_encrypted: bool = False
    avoid_tgids: list = field(default_factory=list)        # talkgroups locked out that aren't listed
    unit_names: dict = field(default_factory=dict)         # unit/radio id (str) -> name
    sites: list = field(default_factory=list)
    departments: list = field(default_factory=list)
    id: str = field(default_factory=new_id)
    _children = {"sites": Site, "departments": Department}

    def _fix(self):
        if self.type not in SYSTEM_TYPES:
            self.type = _match_type(self.type)
        self.avoid_tgids = [norm_tgid(t) for t in (self.avoid_tgids or [])]
        self.unit_names = {norm_tgid(k): str(v) for k, v in (self.unit_names or {}).items()}

    @property
    def trunked(self) -> bool:
        return self.type != "Conventional"

    def all_channels(self):
        for d in self.departments:
            for c in d.channels:
                yield d, c

    def find_talkgroup(self, tgid) -> tuple:
        """(department, channel) for a talkgroup, or (None, None)."""
        key = norm_tgid(tgid)
        for d, c in self.all_channels():
            if c.tgid and c.tgid == key:
                return d, c
        return None, None

    def department(self, name: str, create: bool = True) -> Department | None:
        for d in self.departments:
            if d.name == name:
                return d
        if not create:
            return None
        d = Department(name=name)
        self.departments.append(d)
        return d


@dataclass
class FavoritesList(_Rec):
    name: str = "My favorites"
    enabled: bool = True
    systems: list = field(default_factory=list)
    source: str = ""               # where it came from ("sentinel:<folder>|<file>", "rr:<file>", "")
    id: str = field(default_factory=new_id)
    _children = {"systems": System}


def _num(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _match_type(t) -> str:
    s = str(t or "").replace(" ", "").replace("-", "").lower()
    table = [("p25", "P25"), ("apco", "P25"), ("project25", "P25"), ("motorola", "SmartNet"),
             ("smartnet", "SmartNet"), ("smartzone", "SmartNet"), ("edacs", "EDACS"), ("provoice", "EDACS"),
             ("ltr", "LTR"), ("passport", "LTR"), ("mpt", "MPT1327"), ("tetra", "TETRA"), ("dmr", "DMR"),
             ("mototrbo", "DMR"), ("trbo", "DMR"), ("capacityplus", "DMR"), ("connectplus", "DMR"),
             ("nxdn", "NXDN"), ("idas", "NXDN"), ("nexedge", "NXDN"), ("conv", "Conventional"), ("auto", "Auto")]
    for k, v in table:
        if k in s:
            return v
    return "Auto"


# --------------------------------------------------------------------------
# Location
# --------------------------------------------------------------------------
def covers(obj, lat: float, lon: float) -> bool:
    """True if a Site or Department with a location covers (lat, lon); objects without one cover
    everywhere.  A circle (lat/lon/range) or any rectangle in `areas` counts."""
    if not obj.has_location():
        return True
    if obj.lat is not None and obj.lon is not None and obj.range_mi > 0:
        if distance_mi(lat, lon, obj.lat, obj.lon) <= obj.range_mi:
            return True
    for a in obj.areas or []:
        try:
            la1, lo1, la2, lo2 = (float(x) for x in a[:4])
        except (TypeError, ValueError):
            continue
        if min(la1, la2) <= lat <= max(la1, la2) and min(lo1, lo2) <= lon <= max(lo1, lo2):
            return True
    return False


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
@dataclass
class Selected:
    """One system the scanner should watch, with the sites and departments that pass the filters."""
    favorites: FavoritesList
    system: System
    sites: list
    departments: list


class ScanDatabase:
    VERSION = 1

    def __init__(self):
        self.favorites: list[FavoritesList] = []
        self.disabled_services: set[str] = set()     # service type names switched off
        self.use_location = True                     # location control on
        self.location: tuple[float, float] | None = None   # typed location (the app may pass a GPS fix instead)
        self.imports: list[dict] = []                # [{"kind": "sentinel", "path": ..., "stamps": {...}}]
        self.control_channels: list[dict] = []       # found by the finder: {"freq", "protocol", "name", "first", "last", "snr_db"}
        self.cc_lock: float | None = None            # Hz: the scanner stays on this control channel only
        self.ready_lists = 0                         # version of the nationwide lists already added (usdata.py)
        self.path: str | None = None

    # ---- json
    def to_dict(self) -> dict:
        return {"format": "hackrf-studio-scanner", "version": self.VERSION,
                "favorites": [f.to_dict() for f in self.favorites],
                "disabled_services": sorted(self.disabled_services),
                "use_location": self.use_location,
                "location": list(self.location) if self.location else None,
                "imports": self.imports,
                "control_channels": self.control_channels, "cc_lock": self.cc_lock,
                "ready_lists": self.ready_lists}

    @classmethod
    def from_dict(cls, d: dict) -> ScanDatabase:
        db = cls()
        if not isinstance(d, dict):
            return db
        db.favorites = [FavoritesList.from_dict(x) for x in d.get("favorites") or [] if isinstance(x, dict)]
        db.disabled_services = set(str(x) for x in d.get("disabled_services") or [])
        db.use_location = bool(d.get("use_location", True))
        loc = d.get("location")
        if isinstance(loc, (list, tuple)) and len(loc) == 2 and all(_num(v) for v in loc):
            db.location = (float(loc[0]), float(loc[1]))
        db.imports = [x for x in d.get("imports") or [] if isinstance(x, dict)]
        for c in d.get("control_channels") or []:
            if isinstance(c, dict) and _num(c.get("freq")) and float(c["freq"]) > 0:
                db.control_channels.append({
                    "freq": float(c["freq"]), "protocol": str(c.get("protocol") or ""), "name": str(c.get("name") or ""),
                    "first": float(c["first"]) if _num(c.get("first")) else 0.0,
                    "last": float(c["last"]) if _num(c.get("last")) else 0.0,
                    "snr_db": float(c["snr_db"]) if _num(c.get("snr_db")) else None})
        lock = d.get("cc_lock")
        db.cc_lock = float(lock) if _num(lock) and float(lock) > 0 else None
        db.ready_lists = int(d["ready_lists"]) if _num(d.get("ready_lists")) else 0
        return db

    def save(self, path: str | None = None) -> str:
        path = path or self.path or default_path()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                # Windows: antivirus, the search indexer or OneDrive can hold the file for a moment
                if attempt == 4:
                    raise
                time.sleep(0.2)
        self.path = path
        return path

    @classmethod
    def load(cls, path: str | None = None) -> ScanDatabase:
        """Reads the file; a missing or unreadable file gives an empty database (bound to that path)."""
        path = path or default_path()
        try:
            with open(path if os.path.exists(path) else older_path(path), encoding="utf-8") as fh:
                db = cls.from_dict(json.load(fh))
        except (OSError, ValueError, TypeError):
            db = cls()
            if os.path.isfile(path):
                # keep the unreadable file: the next save would otherwise replace it with an empty one
                try:
                    import shutil
                    shutil.copy2(path, path + ".unreadable")
                except OSError:
                    pass
        db.path = path
        return db

    # ---- control channels the finder found
    CC_MATCH_HZ = 3e3

    def saved_control_channel(self, freq: float) -> dict | None:
        near = [c for c in self.control_channels if abs(c["freq"] - freq) <= self.CC_MATCH_HZ]
        return min(near, key=lambda c: abs(c["freq"] - freq)) if near else None

    def remember_control_channel(self, freq: float, protocol: str = "", snr_db: float | None = None,
                                 now: float | None = None) -> dict:
        """Add a found control channel, or refresh the one already saved there (its name is kept)."""
        now = time.time() if now is None else now
        c = self.saved_control_channel(freq)
        if c is None:
            c = {"freq": float(freq), "protocol": "", "name": "", "first": now, "last": now, "snr_db": None}
            self.control_channels.append(c)
            self.control_channels.sort(key=lambda d: d["freq"])
        c["last"] = now
        if protocol:
            c["protocol"] = protocol
        if snr_db is not None:
            c["snr_db"] = round(float(snr_db), 1)
        return c

    def forget_control_channel(self, freq: float) -> bool:
        c = self.saved_control_channel(freq)
        if c is None:
            return False
        self.control_channels.remove(c)
        if self.cc_lock is not None and abs(self.cc_lock - c["freq"]) <= self.CC_MATCH_HZ:
            self.cc_lock = None
        return True

    def locked_view(self) -> ScanDatabase:
        """A database holding only the locked control channel, for the scan engine.  When a system in
        the favorites has that control channel, its departments and lockouts are the same objects, so
        talkgroup names show and edits made while scanning are kept; its lockout flags and location
        don't apply, because the user picked this channel."""
        f = self.cc_lock
        view = ScanDatabase()
        if f is None:
            return view
        view.disabled_services = self.disabled_services
        view.use_location = False
        for fl, s in self.all_systems():
            if not s.trunked:
                continue
            for st in s.sites:
                near = [c for c in st.control_channels if abs(c - f) <= self.CC_MATCH_HZ]
                if near:
                    site = replace(st, control_channels=near[:1], lockout=False)
                    view.favorites = [FavoritesList(name=fl.name, id=fl.id,
                                                    systems=[replace(s, sites=[site], lockout=False)])]
                    return view
        c = self.saved_control_channel(f) or {}
        typ = c.get("protocol") if c.get("protocol") in SYSTEM_TYPES else "Auto"
        name = c.get("name") or f"{typ if typ != 'Auto' else 'Control channel'} {f / 1e6:.4f} MHz"
        view.favorites = [FavoritesList(name="Locked control channel", systems=[
            System(name=name, type=typ, sites=[Site(name="Site 1", control_channels=[f])])])]
        return view

    # ---- lookup / editing
    def all_systems(self):
        for fl in self.favorites:
            for s in fl.systems:
                yield fl, s

    def find(self, obj_id: str):
        """Any record by id -> (record, parent) or (None, None)."""
        for fl in self.favorites:
            if fl.id == obj_id:
                return fl, None
            for s in fl.systems:
                if s.id == obj_id:
                    return s, fl
                for st in s.sites:
                    if st.id == obj_id:
                        return st, s
                for d in s.departments:
                    if d.id == obj_id:
                        return d, s
                    for c in d.channels:
                        if c.id == obj_id:
                            return c, d
        return None, None

    def remove(self, obj_id: str) -> bool:
        obj, parent = self.find(obj_id)
        if obj is None:
            return False
        if parent is None:
            self.favorites.remove(obj)
        elif isinstance(parent, FavoritesList):
            parent.systems.remove(obj)
        elif isinstance(parent, System):
            (parent.sites if isinstance(obj, Site) else parent.departments).remove(obj)
        elif isinstance(parent, Department):
            parent.channels.remove(obj)
        return True

    def services_in_use(self) -> list[str]:
        tags = set()
        for _fl, s in self.all_systems():
            for _d, c in s.all_channels():
                if c.tag:
                    tags.add(c.tag)
        return sorted(tags)

    # ---- selection
    def service_enabled(self, tag: str) -> bool:
        return not tag or tag not in self.disabled_services

    def selection(self, location: tuple[float, float] | None = None, use_location: bool | None = None
                  ) -> list[Selected]:
        """Systems to scan: enabled favorites lists, systems and sites not locked out, and (with
        location control on and a location known) only sites/departments whose range covers it.
        A trunked system with no site left is dropped; a conventional system keeps the
        departments in range."""
        loc = location if location is not None else self.location
        use = self.use_location if use_location is None else use_location
        out = []
        for fl in self.favorites:
            if not fl.enabled:
                continue
            for s in fl.systems:
                if s.lockout:
                    continue
                sites = [st for st in s.sites if not st.lockout and
                         (not use or loc is None or covers(st, *loc))]
                deps = [d for d in s.departments if not d.lockout and
                        (not use or loc is None or covers(d, *loc))]
                if s.trunked and not sites:
                    continue
                if not s.trunked and not any(c.freq > 0 for d in deps for c in d.channels):
                    continue
                out.append(Selected(fl, s, sites, deps))
        return out

    def counts(self) -> dict:
        n = {"lists": len(self.favorites), "systems": 0, "sites": 0, "departments": 0, "channels": 0}
        for _fl, s in self.all_systems():
            n["systems"] += 1
            n["sites"] += len(s.sites)
            n["departments"] += len(s.departments)
            n["channels"] += sum(len(d.channels) for d in s.departments)
        return n


def default_path() -> str:
    """scanner_db.json in the app data folder (Qt's AppDataLocation), else ~/.hackrf-studio."""
    d = ""
    try:
        from PySide6 import QtCore
        d = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.AppDataLocation)
    except Exception:  # noqa: BLE001 - Qt missing or no application object
        d = ""
    if not d:
        d = os.path.join(os.path.expanduser("~"), ".hackrf-studio")
    return os.path.join(d, "scanner_db.json")


def older_path(path: str) -> str:
    """The file a first run starts from: the other editions' and the original HackRF Studio's
    favorites, in the folders beside this one. It is only read; saving goes to `path`."""
    folder, name = os.path.split(path)
    if os.path.basename(folder).startswith("HackRF Studio"):
        for app in ("HackRF Studio 2", "HackRF Studio 2 GPU", "HackRF Studio GPU", "HackRF Studio"):
            p = os.path.join(os.path.dirname(folder), app, name)
            if os.path.exists(p):
                return p
    return path


# --------------------------------------------------------------------------
# RadioReference CSV import
# --------------------------------------------------------------------------
def _read_csv(path: str) -> list[list[str]]:
    """Rows of a CSV file as Excel and others save it: UTF-8 (with or without BOM) or the
    Windows ANSI code page, separated by commas, or by semicolons (Excel in countries that
    write 0,5) or tabs."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    delim = "\t" if "\t" in first else ";" if first.count(";") > first.count(",") else ","
    rows = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    return [r for r in rows if any(c.strip() for c in r)]


def _col(head, *names):
    for nm in names:
        if nm in head:
            return head.index(nm)
    return None


def _cell(r, i) -> str:
    return r[i].strip() if i is not None and i < len(r) else ""


def _freq_hz(s: str) -> float:
    """'851.0125' (MHz), '851012500' (Hz) or '851.0125 MHz' -> Hz (0 if not a frequency)."""
    s = (s or "").lower().replace("mhz", "").strip()
    if s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")                    # decimal comma: 851,0125
    s = s.replace(",", "")                         # thousands: 851,012,500
    try:
        v = float(s)
    except ValueError:
        return 0.0
    if v <= 0:
        return 0.0
    return v * 1e6 if v < 10000 else v


def _rr_mode(s: str) -> str:
    s = (s or "").strip().upper()
    if s in ("FMN", "NFM"):
        return "NFM"
    if s in ("FM",):
        return "FM"
    if s == "AM":
        return "AM"
    if s in ("P25", "P25E", "D", "DE", "TDMA", "TE"):
        return "P25"
    if "DMR" in s or "TRBO" in s:
        return "DMR"
    if "NXDN" in s:
        return "NXDN"
    return "AUTO"


def import_rr_csv(path: str, system: System | None = None, name: str = "") -> System:
    """RadioReference CSV export -> System.  Talkgroup exports (Decimal, Hex, Alpha Tag, Mode,
    Description, Tag, Category) fill a trunked system's departments (by Category); frequency
    exports (Frequency, Input, Tone, Alpha Tag, Description, Mode, Tag, Category/Group) make a
    conventional system.  A plain 'talkgroup,name' or 'frequency,name' file works too.
    Merges into `system` when one is given (existing talkgroups are renamed, not duplicated)."""
    rows = _read_csv(path)
    if not rows:
        raise ValueError("the file is empty")
    head = [c.strip().lower() for c in rows[0]]
    i_dec = _col(head, "decimal", "dec", "tgid", "talkgroup", "tg", "talkgroup id", "id")
    i_hex = _col(head, "hex")
    i_freq = _col(head, "frequency", "freq", "output", "frequency (mhz)", "rx")
    has_head = any(x is not None for x in (i_dec, i_hex, i_freq, _col(head, "alpha tag", "description", "name")))
    body = rows[1:] if has_head else rows
    if not has_head:
        first = body[0][0].strip() if body and body[0] else ""
        if "." in first:
            i_freq = 0
        else:
            i_dec = 0
    i_alpha = _col(head, "alpha tag", "alpha", "name", "alias")
    i_desc = _col(head, "description", "desc")
    i_tag = _col(head, "tag", "service type", "service")
    i_cat = _col(head, "category", "group", "department", "agency")
    i_mode = _col(head, "mode")
    i_tone = _col(head, "tone", "pl", "ctcss", "nac")
    if not has_head:
        i_alpha = 1
    talkgroups = i_freq is None or (i_dec is not None and (system is None or system.trunked))
    base = os.path.splitext(os.path.basename(path))[0]
    if system is None:
        system = System(name=name or base, type="P25" if talkgroups else "Conventional")
    n = 0
    for r in body:
        alpha, desc = _cell(r, i_alpha), _cell(r, i_desc)
        label = alpha or desc
        dep = system.department(_cell(r, i_cat) or ("Talkgroups" if talkgroups else "Channels"))
        tag = _cell(r, i_tag)
        if talkgroups:
            raw = _cell(r, i_dec)
            if not raw and i_hex is not None:
                try:
                    raw = str(int(_cell(r, i_hex), 16))
                except ValueError:
                    raw = ""
            tg = norm_tgid(raw)
            if not tg:
                continue
            _d, old = system.find_talkgroup(tg)
            if old is not None:
                old.name = label or old.name
                old.tag = tag or old.tag
            else:
                dep.channels.append(Channel(name=label or f"TG {tg}", tgid=tg, tag=tag,
                                            mode=_rr_mode(_cell(r, i_mode))))
            n += 1
        else:
            f = _freq_hz(_cell(r, i_freq))
            if f <= 0:
                continue
            dep.channels.append(Channel(name=label or f"{f / 1e6:.4f}", freq=f, tag=tag,
                                        mode=_rr_mode(_cell(r, i_mode)) if i_mode is not None else "NFM",
                                        tone=_cell(r, i_tone)))
            n += 1
    system.departments = [d for d in system.departments if d.channels]
    if n == 0:
        raise ValueError("no talkgroups or frequencies found in that file")
    return system


def summary(db: ScanDatabase) -> str:
    c = db.counts()
    return (f"{c['lists']} favorites lists, {c['systems']} systems, {c['sites']} sites, "
            f"{c['channels']} channels")


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
