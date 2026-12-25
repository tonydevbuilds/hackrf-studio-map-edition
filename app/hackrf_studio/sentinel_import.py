"""Read-only import of a Uniden-style scanner's favorites lists (the files its PC programming
software keeps, or the scanner's SD card) into the scanner database (scanlib).

Files read (never written):
    <folder>/f_list.cfg          the favorites lists: name, file name, location control, on/off
    <folder>/f_000001.hpd ...    one list each: tab-separated records

Records understood (first field = record type; then "Key=Value" id fields; then values):
    Conventional / Trunk         a system (Trunk carries its type: Motorola, P25Standard, Edacs, Ltr, ...)
    Site                         name, avoid, lat, lon, range (miles), modulation, ...
    T-Freq                       a site frequency (+ LCN)
    BandPlan_P25 / BandPlan_Mot  a site's band plan
    T-Group / C-Group            a department (name, avoid, lat, lon, range)
    TGID                         a talkgroup: name, avoid, id, audio type, service type, ..., priority
    C-Freq                       a conventional channel: name, avoid, Hz, modulation, tone/NAC, service type, ..., priority
    Rectangle                    an area (lat1 lon1 lat2 lon2) for the site/department it names
    UnitIds / AvoidTgids         unit names; talkgroups avoided without being listed
Anything else (TargetModel, FormatVersion, DQKs_Status, AreaState, FleetMap, LM, ...) is skipped.

The record layout is reconstructed from memory of the format, not from a specification, so the
parser is deliberately forgiving: ids are matched by name where present and by file order
otherwise, numbers are recognised by value (Hz vs MHz, kHz vs Hz), and unknown records or
short lines are ignored rather than rejected.
"""
from __future__ import annotations

import glob
import os
import string

from . import scanlib as L

RECORD_TYPES = ("Conventional", "Trunk", "Site", "T-Freq", "BandPlan_P25", "BandPlan_Mot", "T-Group",
                "C-Group", "TGID", "C-Freq", "Rectangle", "Circle", "UnitIds", "AvoidTgids")

# Uniden system type words -> ours
TRUNK_TYPES = {
    "motorola": "SmartNet", "motorolatype1": "SmartNet", "motorolatype2": "SmartNet",
    "p25standard": "P25", "p25onefrequency": "P25", "p25x2_tdma": "P25", "p25x2tdma": "P25", "p25": "P25",
    "edacs": "EDACS", "edacsscat": "EDACS", "edacs_scat": "EDACS", "edacsnarrow": "EDACS", "edacswide": "EDACS",
    "provoice": "EDACS", "ltr": "LTR", "mototrbo": "DMR", "dmr": "DMR", "dmronefrequency": "DMR",
    "nxdn": "NXDN", "nxdnonefrequency": "NXDN", "nxdn4800": "NXDN", "nxdn9600": "NXDN",
    "mpt1327": "MPT1327", "tetra": "TETRA",
}


def _decode(b: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("latin-1")


def read_records(path: str) -> list[tuple[str, dict, list[str]]]:
    """[(record type, {"Key": "Value" id fields}, [other fields])] in file order."""
    with open(path, "rb") as fh:
        text = _decode(fh.read())
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.rstrip("\r\n").split("\t")
        rtype = parts[0].strip()
        ids, vals = {}, []
        for p in parts[1:]:
            k, eq, v = p.partition("=")
            if eq and not vals and k and k.replace("_", "").isalnum() and k[0].isalpha() and \
                    k.upper() not in ("TONE", "NAC", "COLORCODE", "RAN", "AREA"):
                ids[k.strip()] = v.strip()
            else:
                vals.append(p)
        out.append((rtype, ids, vals))
    return out


def _on(v) -> bool:
    return str(v or "").strip().lower() in ("on", "avoid", "t-on", "p-on", "true", "1", "yes")


def _f(vals, i):
    try:
        x = float(str(vals[i]).strip())
        return x
    except (IndexError, ValueError):
        return None


def _get(vals, i, default=""):
    return vals[i].strip() if i < len(vals) else default


def _hz(v) -> float:
    try:
        x = float(str(v).strip())
    except ValueError:
        return 0.0
    if x <= 0:
        return 0.0
    return x * 1e6 if x < 10000 else x


def _spacing_hz(v) -> float:
    try:
        x = float(str(v).strip())
    except ValueError:
        return 0.0
    return x * 1e3 if 0 < x < 100 else x


def _location(obj, vals, i_lat: int) -> None:
    lat, lon, rng = _f(vals, i_lat), _f(vals, i_lat + 1), _f(vals, i_lat + 2)
    if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180 and (lat or lon):
        obj.lat, obj.lon = lat, lon
        obj.range_mi = max(0.0, rng or 0.0)


def _trunk_type(vals) -> str:
    for v in vals:
        k = v.strip().replace(" ", "").lower()
        if k in TRUNK_TYPES:
            return TRUNK_TYPES[k]
    return "P25"


def _service(v) -> str:
    return L.service_name(v)


def parse_hpd(path: str, list_name: str = "") -> L.FavoritesList:
    """One favorites list file -> FavoritesList (systems, sites, departments, channels)."""
    fl = L.FavoritesList(name=list_name or os.path.splitext(os.path.basename(path))[0])
    index: dict[str, object] = {}          # "SiteId=3" -> object
    cur_sys = cur_site = cur_dep = None
    last_loc = None                        # the last object a Rectangle could belong to

    def own(ids: dict, obj) -> None:
        for k, v in list(ids.items())[:1]:
            index[f"{k}={v}"] = obj

    def parent(ids: dict, kinds, skip_first: bool):
        items = list(ids.items())[1 if skip_first else 0:]
        for k, v in items:
            o = index.get(f"{k}={v}")
            if o is not None and isinstance(o, kinds):
                return o
        return None

    for rtype, ids, vals in read_records(path):
        if rtype in ("Conventional", "Trunk"):
            name = _get(vals, 0) or rtype
            s = L.System(name=name, type="Conventional" if rtype == "Conventional" else _trunk_type(vals[2:]),
                         lockout=_on(_get(vals, 1)))
            if rtype == "Trunk":
                i_t = next((i for i, v in enumerate(vals) if v.strip().replace(" ", "").lower() in TRUNK_TYPES), None)
                if i_t is not None and i_t + 1 < len(vals):
                    s.id_search = _on(vals[i_t + 1])
                for v in vals:
                    if v.strip().upper().startswith("NAC="):
                        s.sys_id = v.strip()
                        break
            fl.systems.append(s)
            own(ids, s)
            cur_sys, cur_site, cur_dep = s, None, None
        elif rtype == "Site":
            sysobj = parent(ids, L.System, True) or cur_sys
            if sysobj is None:
                continue
            st = L.Site(name=_get(vals, 0) or "Site", lockout=_on(_get(vals, 1)))
            _location(st, vals, 2)
            mod = _get(vals, 5).upper()
            if mod in ("AUTO", "NFM", "FM", "WFM", "AM"):
                st.modulation = mod
            for v in vals[6:9]:
                if v.strip().lower() in ("standard", "splinter", "custom", "wide", "narrow"):
                    st.band_type = (st.band_type + " " + v.strip()).strip()
            sysobj.sites.append(st)
            own(ids, st)
            cur_site = last_loc = st
        elif rtype == "T-Freq":
            st = parent(ids, L.Site, True) or cur_site
            if st is None:
                continue
            f = 0.0
            i_f = None
            for i, v in enumerate(vals[1:], 1):
                x = _hz(v)
                if x >= 25e6:
                    f, i_f = x, i
                    break
            if f <= 0:
                continue
            if f not in st.control_channels:
                st.control_channels.append(f)
            lcn = _get(vals, i_f + 1) if i_f is not None else ""
            if lcn.isdigit() and int(lcn) > 0:
                st.lcns[str(int(lcn))] = f
        elif rtype in ("BandPlan_P25", "BandPlan_Mot"):
            st = parent(ids, L.Site, False) or cur_site
            if st is None:
                continue
            plan = []
            if rtype == "BandPlan_P25":
                for k in range(0, len(vals) - 1, 2):
                    base, sp = _hz(vals[k]), _spacing_hz(vals[k + 1])
                    if base > 0 and sp > 0:
                        plan.append({"ident": k // 2, "base": base, "spacing": sp})
            else:
                for k in range(0, len(vals) - 3, 4):
                    lo, hi, sp = _hz(vals[k]), _hz(vals[k + 1]), _spacing_hz(vals[k + 2])
                    off = _f(vals, k + 3)
                    if lo > 0 and sp > 0:
                        plan.append({"lower": lo, "upper": hi, "spacing": sp, "offset": int(off or 0)})
            if plan:
                st.band_plan = plan
        elif rtype in ("T-Group", "C-Group"):
            sysobj = parent(ids, L.System, True) or cur_sys
            if sysobj is None:
                continue
            d = L.Department(name=_get(vals, 0) or "Group", lockout=_on(_get(vals, 1)))
            _location(d, vals, 2)
            sysobj.departments.append(d)
            own(ids, d)
            cur_dep = last_loc = d
        elif rtype == "TGID":
            d = parent(ids, L.Department, True) or cur_dep
            if d is None:
                continue
            tg = L.norm_tgid(_get(vals, 2))
            if not tg:
                continue
            audio = _get(vals, 3).upper()
            c = L.Channel(name=_get(vals, 0) or f"TG {tg}", tgid=tg, lockout=_on(_get(vals, 1)),
                          tag=_service(_get(vals, 4)),
                          mode={"ANALOG": "NFM", "DIGITAL": "P25"}.get(audio, "AUTO"),
                          priority=_on(_get(vals, 12)), alert=_get(vals, 7).lower() not in ("", "off", "0"))
            d.channels.append(c)
        elif rtype == "C-Freq":
            d = parent(ids, L.Department, True) or cur_dep
            if d is None:
                continue
            f = _hz(_get(vals, 2))
            if f <= 0:
                continue
            mod = _get(vals, 3).upper()
            tone = _get(vals, 4)
            c = L.Channel(name=_get(vals, 0) or f"{f / 1e6:.4f}", freq=f, lockout=_on(_get(vals, 1)),
                          mode={"NFM": "NFM", "FM": "FM", "WFM": "FM", "AM": "AM"}.get(mod, "AUTO"),
                          tone="" if tone.lower() in ("", "off", "none") else tone,
                          tag=_service(_get(vals, 5)),
                          alert=_get(vals, 9).lower() not in ("", "off", "0"),
                          priority=_on(_get(vals, 14)))
            if c.tone.upper().startswith("NAC="):
                c.mode = "P25" if c.mode == "AUTO" else c.mode
            elif c.tone.upper().startswith("COLORCODE="):
                c.mode = "DMR"
            elif c.tone.upper().startswith("RAN="):
                c.mode = "NXDN"
            delay = _f(vals, 7)
            if delay is not None and 0 <= delay <= 30:
                c.delay_s = delay
            d.channels.append(c)
        elif rtype == "Rectangle":
            target = None
            for k, v in ids.items():
                target = index.get(f"{k}={v}")
                if target is not None:
                    break
            target = target or last_loc
            nums = [_f(vals, i) for i in range(4)]
            if target is not None and all(n is not None for n in nums):
                target.areas.append(nums)
        elif rtype == "UnitIds":
            sysobj = parent(ids, L.System, False) or cur_sys
            if sysobj is not None:
                name, uid = _get(vals, 0), L.norm_tgid(_get(vals, 1))
                if uid and name:
                    sysobj.unit_names[uid] = name
        elif rtype == "AvoidTgids":
            sysobj = parent(ids, L.System, False) or cur_sys
            if sysobj is not None:
                for v in vals:
                    t = L.norm_tgid(v)
                    if t and t not in sysobj.avoid_tgids:
                        sysobj.avoid_tgids.append(t)
        # other records: skipped
    # conventional "systems" with sites make no sense; trunked ones without sites can't be scanned
    for s in fl.systems:
        if not s.trunked:
            s.sites = []
    return fl


def parse_flist(path: str) -> list[dict]:
    """f_list.cfg -> [{"name", "file", "location_control", "enabled"}] in order."""
    out = []
    for rtype, _ids, vals in read_records(path):
        if rtype.replace("_", "-").lower() not in ("f-list", "flist"):
            continue
        i_file = next((i for i, v in enumerate(vals) if v.strip().lower().endswith(".hpd")), None)
        if i_file is None:
            continue
        name = next((v.strip() for i, v in enumerate(vals) if i != i_file and v.strip()), "")
        after = vals[i_file + 1:]
        loc = _on(after[0]) if after else True
        mon = _on(after[1]) if len(after) > 1 else True
        out.append({"name": name or os.path.splitext(vals[i_file].strip())[0], "file": vals[i_file].strip(),
                    "location_control": loc, "enabled": mon})
    return out


# --------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------
def favorites_folder(path: str) -> str | None:
    """The favorites_lists folder for a path the user picked: the folder itself, its parent
    (e.g. the SD card's BCDx36HP folder or the card's root) or a file inside it."""
    if not path:
        return None
    if os.path.isfile(path):
        path = os.path.dirname(path)
    cands = [path, os.path.join(path, "favorites_lists")]
    cands += glob.glob(os.path.join(glob.escape(path), "*", "favorites_lists"))
    for c in cands:
        if os.path.isdir(c) and (os.path.isfile(os.path.join(c, "f_list.cfg")) or _hpd_files(c)):
            return os.path.normpath(c)
    return None


def _hpd_files(folder: str) -> list[str]:
    """The .hpd files in a folder (escaped: a user or folder name may contain [ or ])."""
    return glob.glob(os.path.join(glob.escape(folder), "*.hpd"))


def _scan_drives() -> list[str]:
    """Drive roots worth looking at on Windows: local and removable ones only. A mapped network
    drive that is offline can take many seconds to answer, and a CD drive may spin up."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        mask = k32.GetLogicalDrives()
    except Exception:  # noqa: BLE001
        return [f"{c}:\\" for c in string.ascii_uppercase[3:] if os.path.isdir(f"{c}:\\")]
    out = []
    for i, c in enumerate(string.ascii_uppercase):
        if i < 3 or not mask & (1 << i):
            continue
        root = f"{c}:\\"
        if k32.GetDriveTypeW(root) in (2, 3):       # DRIVE_REMOVABLE, DRIVE_FIXED
            out.append(root)
    return out


def find_folders() -> list[str]:
    """Likely favorites folders on this PC: Documents\\Uniden\\<model>\\favorites_lists (any depth up
    to 3) and <drive>:\\<model>\\favorites_lists on removable drives / SD cards."""
    found = []
    home = os.path.expanduser("~")
    roots = [os.path.join(home, "Documents", "Uniden"), os.path.join(home, "OneDrive", "Documents", "Uniden")]
    for r in roots:
        for depth in ("*", os.path.join("*", "*"), os.path.join("*", "*", "*")):
            for p in glob.glob(os.path.join(glob.escape(r), depth, "favorites_lists")):
                if os.path.isdir(p):
                    found.append(os.path.normpath(p))
    if os.name == "nt":
        for root in _scan_drives():
            for p in glob.glob(os.path.join(root, "*", "favorites_lists")):
                if os.path.isdir(p):
                    found.append(os.path.normpath(p))
    else:
        for base in ("/media", "/mnt", "/Volumes"):
            for p in glob.glob(os.path.join(base, "*", "*", "favorites_lists")) + \
                    glob.glob(os.path.join(base, "*", "*", "*", "favorites_lists")):
                if os.path.isdir(p):
                    found.append(os.path.normpath(p))
    seen, out = set(), []
    for p in found:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def stamps(folder: str) -> dict:
    """{file name: [mtime, size]} for f_list.cfg and the .hpd files: what re-sync compares."""
    out = {}
    for p in [os.path.join(folder, "f_list.cfg")] + sorted(_hpd_files(folder)):
        try:
            st = os.stat(p)
            out[os.path.basename(p)] = [round(st.st_mtime, 3), st.st_size]
        except OSError:
            continue
    return out


def read_folder(folder: str) -> list[L.FavoritesList]:
    """Every favorites list in the folder, as FavoritesLists tagged with their source.  Lists named in
    f_list.cfg come first, in its order, with its names and on/off; stray .hpd files after."""
    folder = favorites_folder(folder) or folder
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{folder} is not a folder")
    cfg = os.path.join(folder, "f_list.cfg")
    entries = parse_flist(cfg) if os.path.isfile(cfg) else []
    files = {os.path.basename(p).lower(): p for p in _hpd_files(folder)}
    out, used = [], set()
    for e in entries:
        p = files.get(e["file"].lower())
        if p is None:
            continue
        fl = parse_hpd(p, e["name"])
        fl.enabled = e["enabled"]
        fl.source = f"sentinel:{folder}|{os.path.basename(p)}"
        out.append(fl)
        used.add(e["file"].lower())
    for k in sorted(files):
        if k in used or not k.startswith("f_"):
            continue
        fl = parse_hpd(files[k])
        fl.source = f"sentinel:{folder}|{os.path.basename(files[k])}"
        out.append(fl)
    if not out:
        raise ValueError("no favorites lists (f_list.cfg / f_*.hpd) in that folder")
    return out


def import_folder(db: L.ScanDatabase, folder: str) -> list[L.FavoritesList]:
    """Import (or re-sync) every list from `folder` into `db`.  Lists imported earlier from the
    same folder are replaced in place; their on/off switch is kept.  Records the folder and
    file times in db.imports so `needs_resync` can tell when the files change.  Read only."""
    folder = favorites_folder(folder) or os.path.normpath(folder)
    lists = read_folder(folder)
    prefix = f"sentinel:{folder}|"
    old = {fl.source: fl for fl in db.favorites if fl.source.startswith(prefix)}
    for fl in lists:
        if fl.source in old:
            fl.enabled = old[fl.source].enabled
    # put new lists where the old ones were, keep everyone else's
    pos = next((i for i, fl in enumerate(db.favorites) if fl.source.startswith(prefix)), len(db.favorites))
    rest = [fl for fl in db.favorites if not fl.source.startswith(prefix)]
    pos = min(pos, len(rest))
    db.favorites = rest[:pos] + lists + rest[pos:]
    db.imports = [i for i in db.imports if not (i.get("kind") == "sentinel" and i.get("path") == folder)]
    db.imports.append({"kind": "sentinel", "path": folder, "stamps": stamps(folder), "time": L.stamp()})
    return lists


def needs_resync(db: L.ScanDatabase) -> list[str]:
    """Imported folders whose files changed (or vanished) since the last import."""
    out = []
    for imp in db.imports:
        if imp.get("kind") != "sentinel":
            continue
        p = imp.get("path", "")
        now = stamps(p) if os.path.isdir(p) else {}
        if now and now != imp.get("stamps"):
            out.append(p)
    return out
