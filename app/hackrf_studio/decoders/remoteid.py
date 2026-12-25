"""Drone Remote ID (FAA Part 89 / ASTM F3411 "Open Drone ID") messages.

Remote ID is a public broadcast: every drone flying in the US must send its
ID, position, altitude, speed and the pilot's (or take-off) position. It is
carried over Bluetooth advertising and Wi-Fi beacons; the PHY receivers in
ble.py and wifi_dsss.py hand the payloads to this module, which decodes the
25-byte messages and keeps a table of drones for the map.
"""
from __future__ import annotations

import datetime as _dt
import math
import struct
import threading
import time
from dataclasses import dataclass, field

MSG_SIZE = 25
BLE_UUID = 0xFFFA            # ASTM Remote ID service data UUID
BLE_APP_CODE = 0x0D
WIFI_OUI = bytes([0xFA, 0x0B, 0xBC])
WIFI_OUI_TYPE = 0x0D

UA_TYPES = {
    0: "", 1: "Aeroplane", 2: "Multirotor / helicopter", 3: "Gyroplane", 4: "Hybrid VTOL",
    5: "Ornithopter", 6: "Glider", 7: "Kite", 8: "Free balloon", 9: "Captive balloon", 10: "Airship",
    11: "Parachute", 12: "Rocket", 13: "Tethered aircraft", 14: "Ground obstacle", 15: "Other",
}
ID_TYPES = {0: "", 1: "Serial number", 2: "FAA/CAA registration", 3: "UTM UUID", 4: "Session ID"}
STATUS = {0: "", 1: "On the ground", 2: "Airborne", 3: "Emergency", 4: "Remote ID failure"}
OPERATOR_LOC = {0: "Take-off point", 1: "Pilot (live)", 2: "Pilot (fixed)"}
EPOCH_2019 = _dt.datetime(2019, 1, 1, tzinfo=_dt.timezone.utc)


def _alt(raw: int) -> float | None:
    return None if raw == 0 else raw * 0.5 - 1000.0


def _latlon(lat_raw: int, lon_raw: int) -> tuple[float | None, float | None]:
    lat, lon = lat_raw * 1e-7, lon_raw * 1e-7
    if (lat_raw == 0 and lon_raw == 0) or abs(lat) > 90 or abs(lon) > 180:
        return None, None
    return lat, lon


def _text(b: bytes) -> str:
    return b.split(b"\0")[0].decode("ascii", "replace").strip()


def parse_message(m: bytes) -> dict | None:
    """One 25-byte message -> dict with 'kind' and its fields (None if malformed)."""
    if len(m) < MSG_SIZE:
        return None
    kind, ver = m[0] >> 4, m[0] & 0x0F
    out: dict = {"kind": kind, "version": ver}
    if kind == 0:                                     # Basic ID
        out.update(id_type=ID_TYPES.get(m[1] >> 4, ""), ua_type=UA_TYPES.get(m[1] & 0x0F, ""),
                   uas_id=_text(m[2:22]))
    elif kind == 1:                                   # Location / vector
        st, flags = m[1] >> 4, m[1]
        direction = m[2] + (180 if flags & 0x02 else 0)
        sp = m[3]
        speed = None if sp == 255 else (sp * 0.25 if not flags & 0x01 else sp * 0.75 + 255 * 0.25)
        vs = struct.unpack("<b", m[4:5])[0]
        lat, lon = _latlon(*struct.unpack("<ii", m[5:13]))
        p_alt, g_alt, height = struct.unpack("<HHH", m[13:19])
        ts = struct.unpack("<H", m[21:23])[0]
        out.update(status=STATUS.get(st, ""), track=None if direction > 360 else direction % 360,
                   speed=speed, vspeed=None if vs == 126 else vs * 0.5, lat=lat, lon=lon,
                   alt_baro=_alt(p_alt), alt_geo=_alt(g_alt), height=_alt(height),
                   height_ref="above ground" if flags & 0x04 else "above take-off",
                   tenths_after_hour=None if ts == 0xFFFF else ts)
    elif kind == 2:                                   # Authentication: not decoded further
        pass
    elif kind == 3:                                   # Self ID (free text)
        out.update(desc_type=m[1], text=_text(m[2:25]))
    elif kind == 4:                                   # System: operator position
        lat, lon = _latlon(*struct.unpack("<ii", m[2:10]))
        op_alt = _alt(struct.unpack("<H", m[18:20])[0])
        ts = struct.unpack("<I", m[20:24])[0]
        out.update(op_loc_type=OPERATOR_LOC.get(m[1] & 0x03, ""), op_lat=lat, op_lon=lon, op_alt=op_alt,
                   area_count=struct.unpack("<H", m[10:12])[0], area_radius=m[12] * 10,
                   time=(EPOCH_2019 + _dt.timedelta(seconds=ts)).isoformat() if ts else None)
    elif kind == 5:                                   # Operator ID
        out.update(operator_id=_text(m[2:22]))
    elif kind == 0xF:                                 # Message pack
        size, count = m[1], m[2]
        if size != MSG_SIZE or count > 9 or len(m) < 3 + count * size:
            return None
        out["messages"] = [x for x in (parse_message(m[3 + i * size:3 + (i + 1) * size])
                                       for i in range(count)) if x is not None]
    else:
        return None
    return out


def flatten(msg: dict) -> list[dict]:
    if msg.get("kind") == 0xF:
        return list(msg.get("messages", []))
    return [msg]


# ---- transports -----------------------------------------------------------------------
def from_ble_adv_data(adv: bytes) -> list[dict]:
    """Remote ID messages inside BLE advertising data (AD structures)."""
    out, i = [], 0
    while i + 1 < len(adv):
        ln = adv[i]
        if ln == 0 or i + 1 + ln > len(adv):
            break
        ad_type, body = adv[i + 1], adv[i + 2:i + 1 + ln]
        if ad_type == 0x16 and len(body) >= 4 + MSG_SIZE and body[0] | (body[1] << 8) == BLE_UUID \
                and body[2] == BLE_APP_CODE:
            msg = parse_message(body[4:])          # body[3] is the message counter
            if msg:
                out += flatten(msg)
        i += 1 + ln
    return out


def from_wifi_ies(ies: bytes) -> list[dict]:
    """Remote ID messages inside a Wi-Fi beacon's information elements."""
    out, i = [], 0
    while i + 2 <= len(ies):
        eid, ln = ies[i], ies[i + 1]
        body = ies[i + 2:i + 2 + ln]
        if eid == 0xDD and len(body) >= 5 and body[:3] == WIFI_OUI and body[3] == WIFI_OUI_TYPE:
            msg = parse_message(body[5:])            # body[4] is the message counter
            if msg:
                out += flatten(msg)
        i += 2 + ln
    return out


# ---- tracker -----------------------------------------------------------------------------
@dataclass
class Drone:
    key: str                       # Remote ID serial (or the radio address until it is known)
    uas_id: str = ""
    id_type: str = ""
    ua_type: str = ""
    status: str = ""
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None       # m, geodetic (or barometric)
    height: float | None = None    # m above take-off / ground
    speed: float | None = None     # m/s
    vspeed: float | None = None
    track: float | None = None
    op_lat: float | None = None
    op_lon: float | None = None
    op_type: str = ""
    operator_id: str = ""
    self_id: str = ""
    via: str = ""                  # Bluetooth / Wi-Fi
    rssi: float | None = None
    msgs: int = 0
    last_seen: float = 0.0
    trail: list = field(default_factory=list)


def _dist_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


class DroneTracker:
    """Thread-safe table of drones heard via Remote ID."""

    def __init__(self):
        self.drones: dict[str, Drone] = {}
        self.by_addr: dict[str, str] = {}      # radio address -> drone key
        self.lock = threading.Lock()
        self.total_msgs = 0
        self.expire_s = 300.0

    def handle(self, messages: list[dict], addr: str, via: str, rssi: float | None = None,
               now: float | None = None) -> Drone | None:
        """Messages from one packet (one radio address)."""
        if not messages:
            return None
        now = time.time() if now is None else now
        with self.lock:
            key = self.by_addr.get(addr, addr)
            for m in messages:
                if m["kind"] == 0 and m.get("uas_id") and m.get("id_type") == "Serial number":
                    key = m["uas_id"]
                elif m["kind"] == 0 and m.get("uas_id") and key == addr:
                    key = m["uas_id"]
            if key != addr and addr in self.drones and key not in self.drones:
                # first time we learn the serial for this radio address: rename the entry
                d = self.drones.pop(addr)
                d.key = key
                self.drones[key] = d
            self.by_addr[addr] = key
            d = self.drones.get(key)
            if d is None:
                d = self.drones[key] = Drone(key)
            d.msgs += len(messages)
            d.last_seen = now
            d.via = via
            if rssi is not None:
                d.rssi = rssi
            self.total_msgs += len(messages)
            for m in messages:
                k = m["kind"]
                if k == 0:
                    if m.get("uas_id"):
                        d.uas_id = m["uas_id"]
                        d.id_type = m.get("id_type", "")
                    if m.get("ua_type"):
                        d.ua_type = m["ua_type"]
                elif k == 1:
                    d.status = m.get("status", "") or d.status
                    for a in ("speed", "vspeed", "track", "height"):
                        if m.get(a) is not None:
                            setattr(d, a, m[a])
                    alt = m.get("alt_geo") if m.get("alt_geo") is not None else m.get("alt_baro")
                    if alt is not None:
                        d.alt = alt
                    if m.get("lat") is not None:
                        d.lat, d.lon = m["lat"], m["lon"]
                        p = (round(d.lat, 6), round(d.lon, 6))
                        if not d.trail or d.trail[-1] != p:
                            d.trail.append(p)
                            del d.trail[:-300]
                elif k == 3 and m.get("text"):
                    d.self_id = m["text"]
                elif k == 4 and m.get("op_lat") is not None:
                    d.op_lat, d.op_lon, d.op_type = m["op_lat"], m["op_lon"], m.get("op_loc_type", "")
                elif k == 5 and m.get("operator_id"):
                    d.operator_id = m["operator_id"]
            return d

    def snapshot(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        out = []
        with self.lock:
            for k in [k for k, d in self.drones.items() if now - d.last_seen > self.expire_s]:
                del self.drones[k]
            for d in self.drones.values():
                dist = None
                if d.lat is not None and d.op_lat is not None:
                    dist = round(_dist_m(d.lat, d.lon, d.op_lat, d.op_lon))
                out.append({
                    "id": d.key, "uas_id": d.uas_id, "id_type": d.id_type, "ua_type": d.ua_type,
                    "status": d.status, "lat": d.lat, "lon": d.lon,
                    "alt": None if d.alt is None else round(d.alt, 1),
                    "height": None if d.height is None else round(d.height, 1),
                    "speed": None if d.speed is None else round(d.speed, 1),
                    "track": None if d.track is None else round(d.track),
                    "op_lat": d.op_lat, "op_lon": d.op_lon, "op_type": d.op_type,
                    "operator_id": d.operator_id, "self_id": d.self_id, "pilot_dist": dist,
                    "via": d.via, "rssi": None if d.rssi is None else round(d.rssi),
                    "msgs": d.msgs, "age": round(now - d.last_seen), "trail": list(d.trail),
                })
        out.sort(key=lambda x: x["age"])
        return out

    def clear(self):
        with self.lock:
            self.drones.clear()
            self.by_addr.clear()


def describe(d: Drone) -> str:
    bits = [d.uas_id or d.key]
    if d.ua_type:
        bits.append(d.ua_type)
    if d.lat is not None:
        bits.append(f"{d.lat:.5f}, {d.lon:.5f}")
    if d.height is not None:
        bits.append(f"{d.height:.0f} m up")
    if d.speed is not None:
        bits.append(f"{d.speed:.1f} m/s")
    if d.op_lat is not None:
        bits.append(f"pilot {d.op_lat:.5f}, {d.op_lon:.5f}")
    return ", ".join(bits)


# ---- encoders (simulator and self-tests) ---------------------------------------------------
def _alt_raw(m: float | None) -> int:
    return 0 if m is None else max(1, min(0xFFFF, int(round((m + 1000.0) / 0.5))))


def encode_basic_id(uas_id: str, ua_type: int = 2, id_type: int = 1) -> bytes:
    return bytes([0x02, (id_type << 4) | ua_type]) + uas_id.encode()[:20].ljust(20, b"\0") + bytes(3)


def encode_location(lat: float, lon: float, alt_geo: float, height: float, speed: float, track: float,
                    vspeed: float = 0.0, status: int = 2, tenths: int = 0) -> bytes:
    t = int(round(track)) % 360
    ew = 1 if t >= 180 else 0
    if speed <= 255 * 0.25:
        mult, sp = 0, int(round(speed / 0.25))
    else:
        mult, sp = 1, min(254, int(round((speed - 255 * 0.25) / 0.75)))
    flags = (status << 4) | (ew << 1) | mult
    return (bytes([0x12, flags, t - 180 * ew, sp]) + struct.pack("<b", int(round(vspeed / 0.5)))
            + struct.pack("<ii", int(round(lat * 1e7)), int(round(lon * 1e7)))
            + struct.pack("<HHH", _alt_raw(alt_geo), _alt_raw(alt_geo), _alt_raw(height))
            + bytes([0x00, 0x00]) + struct.pack("<H", tenths) + bytes(2))


def encode_system(op_lat: float, op_lon: float, op_alt: float = 0.0, loc_type: int = 1) -> bytes:
    ts = int(time.time() - EPOCH_2019.timestamp())
    return (bytes([0x42, loc_type]) + struct.pack("<ii", int(round(op_lat * 1e7)), int(round(op_lon * 1e7)))
            + struct.pack("<HBHH", 1, 0, 0, 0) + bytes([0]) + struct.pack("<H", _alt_raw(op_alt))
            + struct.pack("<I", ts) + bytes(1))


def encode_operator_id(op_id: str) -> bytes:
    return bytes([0x52, 0]) + op_id.encode()[:20].ljust(20, b"\0") + bytes(3)


def encode_self_id(text: str) -> bytes:
    return bytes([0x32, 0]) + text.encode()[:23].ljust(23, b"\0")


def encode_pack(messages: list[bytes]) -> bytes:
    return bytes([0xF2, MSG_SIZE, len(messages)]) + b"".join(messages)


def ble_adv_data(message: bytes, counter: int = 0) -> bytes:
    """Legacy BLE advertising data carrying one Remote ID message."""
    body = bytes([0xFA, 0xFF, BLE_APP_CODE, counter & 0xFF]) + message
    return bytes([len(body) + 1, 0x16]) + body


def wifi_vendor_ie(pack: bytes, counter: int = 0) -> bytes:
    """Wi-Fi beacon vendor-specific element carrying a Remote ID message pack."""
    body = WIFI_OUI + bytes([WIFI_OUI_TYPE, counter & 0xFF]) + pack
    return bytes([0xDD, len(body)]) + body
