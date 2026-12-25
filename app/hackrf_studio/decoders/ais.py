"""AIS ship tracking: GMSK 9600 bd on 161.975 MHz (channel A) and 162.025 MHz (B).

Works on IQ, like the ADS-B receiver: tune near 162.000 MHz and both channels
are decoded together. Decoded positions and names go into an AisTracker that
the map reads.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..dsp import DecimationChain, Mixer
from .common import ClockRecovery, Fir, Hdlc, hdlc_encode, lowpass

CHANNELS = {"A": 161.975e6, "B": 162.025e6}
AIS_CENTER = 161.9e6        # where the app tunes: both channels away from the DC spike
BAUD = 9600.0

NAV_STATUS = {
    0: "Under way (engine)", 1: "At anchor", 2: "Not under command", 3: "Restricted manoeuvrability",
    4: "Constrained by draught", 5: "Moored", 6: "Aground", 7: "Fishing", 8: "Under way (sailing)",
    11: "Towing astern", 12: "Pushing ahead", 14: "AIS-SART / MOB / EPIRB", 15: "",
}

AID_TYPES = {
    1: "Reference point", 2: "RACON", 3: "Fixed structure", 5: "Light", 6: "Light with sectors",
    7: "Leading light front", 8: "Leading light rear", 9: "Beacon, cardinal N", 13: "Beacon, port hand",
    14: "Beacon, starboard hand", 19: "Beacon, special mark", 20: "Cardinal mark N", 21: "Cardinal mark E",
    22: "Cardinal mark S", 23: "Cardinal mark W", 24: "Port hand mark", 25: "Starboard hand mark",
    28: "Isolated danger", 29: "Safe water", 30: "Special mark", 31: "Light vessel / LANBY / rig",
}

# Maritime identification digits (first 3 digits of a ship's MMSI) for nearby and common flags
MID = {
    201: "Albania", 205: "Belgium", 209: "Cyprus", 210: "Cyprus", 211: "Germany", 212: "Cyprus",
    215: "Malta", 218: "Germany", 219: "Denmark", 220: "Denmark", 224: "Spain", 225: "Spain",
    226: "France", 227: "France", 228: "France", 229: "Malta", 230: "Finland", 232: "UK", 233: "UK",
    234: "UK", 235: "UK", 236: "Gibraltar", 237: "Greece", 238: "Croatia", 239: "Greece", 240: "Greece",
    241: "Greece", 244: "Netherlands", 245: "Netherlands", 246: "Netherlands", 247: "Italy",
    248: "Malta", 249: "Malta", 250: "Ireland", 255: "Madeira", 256: "Malta", 257: "Norway",
    258: "Norway", 259: "Norway", 261: "Poland", 263: "Portugal", 265: "Sweden", 266: "Sweden",
    271: "Turkey", 273: "Russia", 303: "USA (Alaska)", 304: "Antigua & Barbuda", 305: "Antigua & Barbuda",
    308: "Bahamas", 309: "Bahamas", 311: "Bahamas", 314: "Barbados", 316: "Canada", 319: "Cayman Is.",
    338: "USA", 339: "Jamaica", 341: "St Kitts & Nevis", 345: "Mexico", 351: "Panama", 352: "Panama",
    353: "Panama", 354: "Panama", 355: "Panama", 356: "Panama", 357: "Panama", 366: "USA", 367: "USA",
    368: "USA", 369: "USA", 370: "Panama", 371: "Panama", 372: "Panama", 373: "Panama", 374: "Panama",
    375: "St Vincent", 376: "St Vincent", 377: "St Vincent", 378: "British Virgin Is.",
    412: "China", 413: "China", 414: "China", 416: "Taiwan", 431: "Japan", 432: "Japan", 440: "Korea",
    441: "Korea", 477: "Hong Kong", 503: "Australia", 512: "New Zealand", 525: "Indonesia",
    533: "Malaysia", 538: "Marshall Is.", 548: "Philippines", 563: "Singapore", 564: "Singapore",
    565: "Singapore", 566: "Singapore", 574: "Vietnam", 636: "Liberia", 637: "Liberia",
    710: "Brazil", 725: "Chile", 730: "Colombia", 775: "Venezuela",
}


def ship_type_text(t: int | None) -> str:
    if not t:
        return ""
    special = {30: "Fishing", 31: "Towing", 32: "Towing (large)", 33: "Dredging", 34: "Diving ops",
               35: "Military", 36: "Sailing", 37: "Pleasure craft", 50: "Pilot", 51: "Search and rescue",
               52: "Tug", 53: "Port tender", 54: "Anti-pollution", 55: "Law enforcement",
               58: "Medical transport", 59: "Noncombatant"}
    if t in special:
        return special[t]
    tens = {2: "Wing in ground", 4: "High-speed craft", 6: "Passenger", 7: "Cargo", 8: "Tanker", 9: "Other"}
    return tens.get(t // 10, f"Type {t}")


def flag_of(mmsi: int) -> str:
    s = f"{mmsi:09d}"
    if s.startswith("00"):
        return MID.get(int(s[2:5]), "")      # coast station
    if s.startswith("99") or s.startswith("98"):
        return MID.get(int(s[2:5]), "")      # aid to navigation / craft with a mother ship
    if s.startswith("111"):
        return MID.get(int(s[3:6]), "")      # SAR aircraft
    return MID.get(int(s[:3]), "")


# --------------------------------------------------------------------------
# Payload
# --------------------------------------------------------------------------
class _Bits:
    def __init__(self, data: bytes):
        # HDLC sends each byte LSB first, while AIS fields run MSB first through
        # the bit stream: reverse each byte to get the stream back.
        self.v = int.from_bytes(bytes(int(f"{b:08b}"[::-1], 2) for b in data), "big")
        self.n = len(data) * 8

    def u(self, start: int, length: int) -> int:
        if start + length > self.n:
            return 0
        return (self.v >> (self.n - start - length)) & ((1 << length) - 1)

    def s(self, start: int, length: int) -> int:
        x = self.u(start, length)
        return x - (1 << length) if x >> (length - 1) else x

    def text(self, start: int, nchars: int) -> str:
        out = []
        for i in range(nchars):
            if start + 6 * (i + 1) > self.n:
                break
            c = self.u(start + 6 * i, 6)
            out.append(chr(c + 64) if c < 32 else chr(c))
        return "".join(out).split("@")[0].strip()


def _lonlat(b: _Bits, start: int) -> tuple[float | None, float | None]:
    lon = b.s(start, 28) / 600000.0
    lat = b.s(start + 28, 27) / 600000.0
    if abs(lon) > 180 or abs(lat) > 90:
        return None, None
    return lat, lon


def _sog(v: int) -> float | None:
    return None if v == 1023 else v / 10.0


def _cog(v: int) -> float | None:
    return None if v >= 3600 else v / 10.0


def _hdg(v: int) -> int | None:
    return None if v >= 360 else v


def _dims(b: _Bits, start: int) -> tuple[int, int]:
    bow, stern, port, stbd = b.u(start, 9), b.u(start + 9, 9), b.u(start + 18, 6), b.u(start + 24, 6)
    return bow + stern, port + stbd


def parse_ais(data: bytes) -> dict | None:
    """Fields of one AIS message (HDLC payload without the FCS), or None."""
    if len(data) < 5:
        return None
    b = _Bits(data)
    t = b.u(0, 6)
    m: dict = {"type": t, "mmsi": b.u(8, 30)}
    if t in (1, 2, 3):
        if b.n < 149:
            return None
        m["status"] = NAV_STATUS.get(b.u(38, 4), "")
        rot = b.s(42, 8)
        if rot not in (-128,):
            m["turn"] = 0.0 if rot == 0 else math.copysign((rot / 4.733) ** 2, rot)
        m["speed"] = _sog(b.u(50, 10))
        m["lat"], m["lon"] = _lonlat(b, 61)
        m["course"] = _cog(b.u(116, 12))
        m["heading"] = _hdg(b.u(128, 9))
    elif t == 4:
        if b.n < 134:
            return None
        m["station"] = "base"
        y, mo, d, h, mi, s = b.u(38, 14), b.u(52, 4), b.u(56, 5), b.u(61, 5), b.u(66, 6), b.u(72, 6)
        if y and mo and d and h < 24 and mi < 60 and s < 60:
            m["utc"] = f"{y:04d}-{mo:02d}-{d:02d} {h:02d}:{mi:02d}:{s:02d} UTC"
        m["lat"], m["lon"] = _lonlat(b, 79)
    elif t == 5:
        if b.n < 420:
            return None
        imo = b.u(40, 30)
        if imo:
            m["imo"] = imo
        m["callsign"] = b.text(70, 7)
        m["name"] = b.text(112, 20)
        m["shiptype"] = b.u(232, 8)
        m["length"], m["beam"] = _dims(b, 240)
        dr = b.u(294, 8)
        if dr:
            m["draught"] = dr / 10.0
        m["destination"] = b.text(302, 20)
        mo, d, h, mi = b.u(274, 4), b.u(278, 5), b.u(283, 5), b.u(288, 6)
        if mo and d and h < 24 and mi < 60:
            m["eta"] = f"{mo:02d}-{d:02d} {h:02d}:{mi:02d} UTC"
    elif t in (18, 19):
        if b.n < 149:
            return None
        m["speed"] = _sog(b.u(46, 10))
        m["lat"], m["lon"] = _lonlat(b, 57)
        m["course"] = _cog(b.u(112, 12))
        m["heading"] = _hdg(b.u(124, 9))
        m["class"] = "B"
        if t == 19 and b.n >= 306:
            m["name"] = b.text(143, 20)
            m["shiptype"] = b.u(263, 8)
            m["length"], m["beam"] = _dims(b, 271)
    elif t == 21:
        if b.n < 272:
            return None
        m["aid"] = AID_TYPES.get(b.u(38, 5), "Aid to navigation")
        name = b.text(43, 20)
        if b.n > 272:
            name += b.text(272, (b.n - 272) // 6)
        m["name"] = name
        m["lat"], m["lon"] = _lonlat(b, 164)
        m["virtual"] = bool(b.u(269, 1))
    elif t == 24:
        part = b.u(38, 2)
        m["class"] = "B"
        if part == 0:
            m["name"] = b.text(40, 20)
        elif part == 1:
            m["shiptype"] = b.u(40, 8)
            m["callsign"] = b.text(90, 7)
            m["length"], m["beam"] = _dims(b, 132)
        else:
            return None
    elif t in (9,):
        m["lat"], m["lon"] = _lonlat(b, 61)
        m["speed"] = None if b.u(50, 10) == 1023 else float(b.u(50, 10))
        m["altitude_m"] = b.u(38, 12)
        m["station"] = "SAR aircraft"
    elif 1 <= t <= 27:
        pass                      # other messages: counted, nothing to show
    else:
        return None
    if "lat" in m and m["lat"] is None:
        del m["lat"], m["lon"]
    return m


def describe(m: dict) -> str:
    """One log line for a decoded message."""
    who = f"{m['mmsi']:09d}"
    bits = []
    if m.get("name"):
        bits.append(m["name"])
    if m.get("aid"):
        bits.append(m["aid"])
    if m.get("station"):
        bits.append(m["station"])
    if "lat" in m:
        bits.append(f"{m['lat']:.4f}, {m['lon']:.4f}")
    if m.get("speed") is not None and "lat" in m:
        bits.append(f"{m['speed']:.1f} kn")
    if m.get("course") is not None:
        bits.append(f"course {m['course']:.0f}°")
    if m.get("status"):
        bits.append(m["status"])
    if m.get("callsign"):
        bits.append(f"call {m['callsign']}")
    if m.get("shiptype"):
        bits.append(ship_type_text(m["shiptype"]))
    if m.get("destination"):
        bits.append(f"to {m['destination']}")
    if m.get("utc"):
        bits.append(m["utc"])
    return f"{who} (type {m['type']}): " + ", ".join(bits)


# --------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------
@dataclass
class Ship:
    mmsi: int
    name: str = ""
    callsign: str = ""
    shiptype: int = 0
    kind: str = "ship"            # ship, base, aid, sar
    lat: float | None = None
    lon: float | None = None
    speed: float | None = None
    course: float | None = None
    heading: int | None = None
    status: str = ""
    destination: str = ""
    length: int = 0
    msgs: int = 0
    last_seen: float = 0.0
    trail: list = field(default_factory=list)


class AisTracker:
    """Thread-safe table of ships, base stations and navigation aids."""

    def __init__(self):
        self.ships: dict[int, Ship] = {}
        self.lock = threading.Lock()
        self.total_msgs = 0
        self.expire_s = 20 * 60.0          # class B ships at anchor report every 3 minutes

    def handle(self, m: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            self.total_msgs += 1
            s = self.ships.get(m["mmsi"])
            if s is None:
                s = self.ships[m["mmsi"]] = Ship(m["mmsi"])
            s.msgs += 1
            s.last_seen = now
            if m["type"] == 4:
                s.kind = "base"
            elif m["type"] == 21:
                s.kind = "aid"
            elif m["type"] == 9:
                s.kind = "sar"
            for k in ("name", "callsign", "destination", "status"):
                if m.get(k):
                    setattr(s, k, m[k])
            if m.get("shiptype"):
                s.shiptype = m["shiptype"]
            if m.get("length"):
                s.length = m["length"]
            for k in ("speed", "course", "heading"):
                if k in m:
                    setattr(s, k, m[k])
            if "lat" in m:
                s.lat, s.lon = m["lat"], m["lon"]
                p = (round(s.lat, 5), round(s.lon, 5))
                if not s.trail or s.trail[-1] != p:
                    s.trail.append(p)
                    del s.trail[:-200]

    def snapshot(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        out = []
        with self.lock:
            for k in [k for k, s in self.ships.items() if now - s.last_seen > self.expire_s]:
                del self.ships[k]
            for s in self.ships.values():
                out.append({
                    "mmsi": f"{s.mmsi:09d}", "name": s.name, "callsign": s.callsign,
                    "type": ship_type_text(s.shiptype) if s.kind == "ship" else
                    {"base": "Base station", "aid": "Aid to navigation", "sar": "SAR aircraft"}[s.kind],
                    "kind": s.kind, "flag": flag_of(s.mmsi), "lat": s.lat, "lon": s.lon,
                    "speed": s.speed, "course": s.course, "heading": s.heading, "status": s.status,
                    "destination": s.destination, "length": s.length, "msgs": s.msgs,
                    "age": round(now - s.last_seen), "trail": list(s.trail),
                })
        out.sort(key=lambda d: (d["name"] == "", d["name"], d["mmsi"]))
        return out

    def clear(self):
        with self.lock:
            self.ships.clear()


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class _Channel:
    def __init__(self, fs: float, offset: float):
        self.mixer = Mixer(fs, offset)
        self.chain = DecimationChain(fs, 48_000.0, 24_000.0)
        self.rate = self.chain.out_rate
        self.prev = np.complex64(1)
        self.post = lowpass(self.rate, 0.6 * BAUD, 31)     # FM-detector noise is mostly above the data
        self.post_pw = Fir(self.post.f.b)                   # same delay for the signal power
        # the radio's frequency error (a few kHz is normal at 162 MHz) shifts the
        # FM output; the zero line is the middle of the local highs and lows of
        # the strong (burst) samples, so noise around a burst does not pull it
        self.w = int(round(12 * self.rate / BAUD))
        self.tail_f = np.zeros(4 * self.w)
        self.tail_p = np.zeros(4 * self.w)
        self.clock = ClockRecovery(self.rate / BAUD, gain=0.15)
        self.hdlc = Hdlc(8, 128)

    def process(self, iq: np.ndarray) -> list[bytes]:
        x = self.chain.process(self.mixer.process(iq))
        if x.size == 0:
            return []
        prev = np.concatenate(([self.prev], x[:-1]))
        self.prev = x[-1]
        f = self.post.process(np.clip(np.angle(x * np.conj(prev)).astype(np.float64), -1.2, 1.2))
        pw = self.post_pw.process(x.real.astype(np.float64) ** 2 + x.imag.astype(np.float64) ** 2)
        w = self.w
        g = np.concatenate((self.tail_f, f))
        p = np.concatenate((self.tail_p, pw))
        self.tail_f, self.tail_p = g[-4 * w:], p[-4 * w:]
        strong = p > 0.25 * ndimage.maximum_filter1d(p, 2 * w)
        hi = ndimage.maximum_filter1d(np.where(strong, g, -9.0), w)
        lo = ndimage.minimum_filter1d(np.where(strong, g, 9.0), w)
        mid = np.where((hi > -9.0) & (lo < 9.0), 0.5 * (hi + lo), 0.0)
        mid = ndimage.uniform_filter1d(mid, w)
        y = (g - mid)[2 * w:g.size - 2 * w]
        return self.hdlc.process(self.clock.process(y))


class AisReceiver:
    """Engine processor: feed it IQ blocks; it fills an AisTracker (and logs lines)."""

    def __init__(self, tracker: AisTracker, emit=None):
        self.tracker = tracker
        self.emit = emit or (lambda *a, **k: None)
        self.key: tuple | None = None
        self.chans: dict[str, _Channel] = {}
        self.rate_ok = True
        self.recent: dict[bytes, float] = {}

    @staticmethod
    def supported(fs: float, center: float) -> bool:
        return all(abs(f - center) < 0.42 * fs for f in CHANNELS.values())

    def process(self, iq: np.ndarray, fs: float, center: float) -> None:
        self.rate_ok = self.supported(fs, center)
        if not self.rate_ok:
            return
        if self.key != (fs, center):
            self.key = (fs, center)
            self.chans = {k: _Channel(fs, f - center) for k, f in CHANNELS.items()}
        now = time.time()
        for name, ch in self.chans.items():
            for data in ch.process(iq):
                if now - self.recent.get(data, 0) < 2.0:
                    continue                    # the same burst heard twice
                self.recent[data] = now
                m = parse_ais(data)
                if m is None:
                    continue
                m["channel"] = name
                self.tracker.handle(m, now)
                self.emit("AIS", describe(m), message=m)
        if len(self.recent) > 500:
            self.recent = {k: v for k, v in self.recent.items() if now - v < 2.0}


# --------------------------------------------------------------------------
# Encoder (simulator and self-tests)
# --------------------------------------------------------------------------
class _Writer:
    def __init__(self):
        self.v, self.n = 0, 0

    def put(self, value: int, length: int):
        self.v = (self.v << length) | (int(value) & ((1 << length) - 1))
        self.n += length

    def text(self, s: str, nchars: int):
        s = (s.upper() + "@" * nchars)[:nchars]
        for ch in s:
            c = ord(ch)
            self.put(c - 64 if c >= 64 else c, 6)

    def data(self) -> bytes:
        pad = (-self.n) % 8
        v = self.v << pad
        raw = v.to_bytes((self.n + pad) // 8, "big")
        return bytes(int(f"{b:08b}"[::-1], 2) for b in raw)


def encode_position(mmsi: int, lat: float, lon: float, speed: float, course: float,
                    heading: int = 511, status: int = 0, msg_type: int = 1) -> bytes:
    w = _Writer()
    w.put(msg_type, 6)
    w.put(0, 2)
    w.put(mmsi, 30)
    if msg_type == 18:
        w.put(0, 8)
    else:
        w.put(status, 4)
        w.put(0, 8)
    w.put(int(round(speed * 10)), 10)
    w.put(1, 1)
    w.put(int(round(lon * 600000)), 28)
    w.put(int(round(lat * 600000)), 27)
    w.put(int(round(course * 10)), 12)
    w.put(heading, 9)
    w.put(int(time.time()) % 60, 6)
    w.put(0, 168 - w.n)
    return w.data()


def encode_static(mmsi: int, name: str, callsign: str, shiptype: int, destination: str,
                  length: int = 100, beam: int = 20) -> bytes:
    w = _Writer()
    w.put(5, 6)
    w.put(0, 2)
    w.put(mmsi, 30)
    w.put(0, 2)
    w.put(0, 30)
    w.text(callsign, 7)
    w.text(name, 20)
    w.put(shiptype, 8)
    w.put(length // 2, 9)
    w.put(length - length // 2, 9)
    w.put(beam // 2, 6)
    w.put(beam - beam // 2, 6)
    w.put(1, 4)
    w.put(12, 4)
    w.put(24, 5)
    w.put(18, 5)
    w.put(30, 6)
    w.put(52, 8)
    w.text(destination, 20)
    w.put(0, 2)
    w.put(0, 424 - w.n)
    return w.data()


def gmsk_modulate(payload: bytes, fs: float, offset: float = 0.0, phase: float = 0.0) -> np.ndarray:
    """One AIS burst (training sequence, flags, payload, FCS) as complex baseband."""
    levels = hdlc_encode(payload, preamble_flags=1, postamble_flags=1, lead_bits=[0, 1] * 12)
    spb = fs / BAUD
    n = int(len(levels) * spb)
    idx = np.minimum((np.arange(n) / spb).astype(int), len(levels) - 1)
    nrz = np.asarray(levels, float)[idx] * 2 - 1
    # Gaussian pulse shaping, BT = 0.4
    bt = 0.4
    sigma = math.sqrt(math.log(2)) / (2 * math.pi * bt) * spb
    k = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    g /= g.sum()
    shaped = np.convolve(nrz, g, mode="same")
    inst = offset + 2400.0 * shaped              # modulation index 0.5 -> +-2400 Hz
    ph = phase + 2 * math.pi * np.cumsum(inst) / fs
    return np.exp(1j * ph).astype(np.complex64)
