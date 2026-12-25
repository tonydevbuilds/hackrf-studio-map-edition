"""ADS-B (Mode S extended squitter, 1090 MHz) receiver: demodulate, decode, track.

Works on IQ sampled at 2 Msps centred on 1090 MHz (2 samples per 1 us bit),
using the classic dump1090 preamble test, vectorised with numpy.

Decodes DF17/DF18 messages: identification (callsign), airborne position
(CPR, global + local), barometric/GNSS altitude and airborne velocity.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

ADSB_FREQ = 1090e6
ADSB_RATE = 4e6          # 4 Msps decodes much better than 2 Msps on HackRF

# --------------------------------------------------------------------------
# CRC-24 (Mode S parity), byte-table, vectorised over many messages
# --------------------------------------------------------------------------
_POLY = 0xFFF409
_CRC_TABLE = np.zeros(256, np.uint32)
for _i in range(256):
    _c = _i << 16
    for _ in range(8):
        _c = ((_c << 1) ^ _POLY) if (_c & 0x800000) else (_c << 1)
    _CRC_TABLE[_i] = _c & 0xFFFFFF


def crc24(data: np.ndarray) -> np.ndarray:
    """data: (K, n) uint8. Returns the CRC of each row as uint32."""
    crc = np.zeros(data.shape[0], np.uint32)
    for k in range(data.shape[1]):
        idx = ((crc >> 16) ^ data[:, k]) & 0xFF
        crc = ((crc << 8) & 0xFFFFFF) ^ _CRC_TABLE[idx]
    return crc


def parity_ok(msgs: np.ndarray) -> np.ndarray:
    """msgs (K,14) uint8: True where the 24-bit PI field matches."""
    pi = (msgs[:, 11].astype(np.uint32) << 16) | (msgs[:, 12].astype(np.uint32) << 8) | msgs[:, 13]
    return crc24(msgs[:, :11]) == pi


# --------------------------------------------------------------------------
# Demodulator
# --------------------------------------------------------------------------
# Syndromes of every single-bit error, for 1-bit error correction
def _build_syndromes() -> dict[int, int]:
    table = {}
    for bit in range(5, 112):  # never "repair" the DF field
        msg = np.zeros((1, 14), np.uint8)
        msg[0, bit // 8] = 0x80 >> (bit % 8)
        pi = (int(msg[0, 11]) << 16) | (int(msg[0, 12]) << 8) | int(msg[0, 13])
        table[int(crc24(msg[:, :11])[0]) ^ pi] = bit
    return table


_SYNDROMES = _build_syndromes()


class ModeSDemod:
    """Finds 112-bit DF17/18 messages in a stream of IQ at `fs` (2, 4 or 8 Msps).

    Higher rates (4 Msps is the default) give far better decoding because the
    pulse edges don't have to line up with the sample clock.
    """

    def __init__(self, fs: float = ADSB_RATE, fix_errors: bool = True):
        self.spu = int(round(fs / 1e6))           # samples per microsecond
        if self.spu not in (2, 4, 8):
            raise ValueError("ADS-B needs 2, 4 or 8 Msps")
        self.half = self.spu // 2
        self.msg_len = (8 + 112) * self.spu + self.half
        self.fix_errors = fix_errors
        self.tail = np.zeros(0, np.float32)
        self.messages = 0
        self.corrected = 0
        self.candidates = 0

    def process(self, iq: np.ndarray) -> list[bytes]:
        iq = iq - iq.mean()            # remove the HackRF centre (DC) spike
        mag = np.abs(iq).astype(np.float32)
        m = np.concatenate((self.tail, mag))
        n = m.size - self.msg_len
        if n <= 0:
            self.tail = m
            return []
        self.tail = m[n:].copy()

        spu, half = self.spu, self.half
        # energy in each half-bit window starting at every sample
        if half > 1:
            c = np.concatenate(([0.0], np.cumsum(m, dtype=np.float64)))
            hs = (c[half:] - c[:-half]).astype(np.float32)
        else:
            hs = m

        def at(us: float) -> np.ndarray:
            k = int(round(us * spu))
            return hs[k:k + n]

        p0, p1, p2, p3 = at(0), at(1.0), at(3.5), at(4.5)
        g0, g1, g2, g3, g4, g5 = at(0.5), at(1.5), at(2.0), at(2.5), at(3.0), at(5.0)
        high = (p0 + p1 + p2 + p3) * 0.25
        noise = float(np.median(hs)) + 1e-9
        cond = (p0 > g0) & (p1 > g0) & (p1 > g1) & (p2 > g4) & (p3 > g5) & (p2 > g3)
        cond &= high > 2.5 * noise
        cond &= (g2 < 0.5 * high) & (g3 < 0.5 * high) & (g1 < 0.5 * high)
        for q in (5.5, 6.0, 6.5, 7.0):
            cond &= at(q) < 0.5 * high
        # keep only local maxima of preamble strength (one candidate per burst-ish)
        cand = np.nonzero(cond)[0]
        self.candidates += cand.size
        if cand.size == 0:
            return []

        bit_idx = 8 * spu + spu * np.arange(112)
        a = hs[cand[:, None] + bit_idx[None, :]]
        b = hs[cand[:, None] + bit_idx[None, :] + half]
        bits = (a > b).astype(np.uint8)
        msgs = np.packbits(bits, axis=1)              # (K, 14)
        df = msgs[:, 0] >> 3
        keep = (df == 17) | (df == 18)
        if not np.any(keep):
            return []
        msgs, cand, strength = msgs[keep], cand[keep], high[cand[keep]]
        pi = ((msgs[:, 11].astype(np.uint32) << 16) | (msgs[:, 12].astype(np.uint32) << 8)
              | msgs[:, 13])
        syn = crc24(msgs[:, :11]) ^ pi

        found: list[tuple[int, float, bytes, bool]] = []
        for c_, s_, row, sy in zip(cand, strength, msgs, syn):
            fixed = False
            if sy != 0:
                if not self.fix_errors:
                    continue
                bit = _SYNDROMES.get(int(sy))
                if bit is None:
                    continue
                row = row.copy()
                row[bit // 8] ^= 0x80 >> (bit % 8)
                fixed = True
            found.append((int(c_), float(s_), bytes(row), fixed))

        # the same burst is usually found at several neighbouring offsets:
        # keep one per burst, preferring an error-free decode
        out = []
        i = 0
        while i < len(found):
            j = i
            group = [found[i]]
            while j + 1 < len(found) and found[j + 1][0] - found[i][0] < 8 * spu:
                j += 1
                group.append(found[j])
            best = min(group, key=lambda g: (g[3], -g[1]))
            out.append(best[2])
            if best[3]:
                self.corrected += 1
            i = j + 1
        self.messages += len(out)
        return out


# --------------------------------------------------------------------------
# Field decoding
# --------------------------------------------------------------------------
CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"
NZ = 15


def _bits(msg: bytes, start: int, length: int) -> int:
    """Bits are numbered from 1 at the MSB of the message (as in the standard)."""
    v = int.from_bytes(msg, "big")
    total = len(msg) * 8
    return (v >> (total - (start - 1) - length)) & ((1 << length) - 1)


def cpr_nl(lat: float) -> int:
    if lat == 0:
        return 59
    if abs(lat) == 87:
        return 2
    if abs(lat) > 87:
        return 1
    a = 1 - math.cos(math.pi / (2 * NZ))
    b = math.cos(math.pi / 180.0 * abs(lat)) ** 2
    return int(math.floor(2 * math.pi / math.acos(1 - a / b)))


def cpr_global(even: tuple[int, int], odd: tuple[int, int], newest_odd: bool):
    lat_e, lon_e = even[0] / 131072.0, even[1] / 131072.0
    lat_o, lon_o = odd[0] / 131072.0, odd[1] / 131072.0
    j = math.floor(59 * lat_e - 60 * lat_o + 0.5)
    rlat_e = 360.0 / 60 * ((j % 60) + lat_e)
    rlat_o = 360.0 / 59 * ((j % 59) + lat_o)
    if rlat_e >= 270:
        rlat_e -= 360
    if rlat_o >= 270:
        rlat_o -= 360
    if cpr_nl(rlat_e) != cpr_nl(rlat_o):
        return None  # pair straddles a latitude zone; wait for the next pair
    if newest_odd:
        lat = rlat_o
        nl = cpr_nl(lat)
        ni = max(nl - 1, 1)
        m = math.floor(lon_e * (nl - 1) - lon_o * nl + 0.5)
        lon = 360.0 / ni * ((m % ni) + lon_o)
    else:
        lat = rlat_e
        nl = cpr_nl(lat)
        ni = max(nl, 1)
        m = math.floor(lon_e * (nl - 1) - lon_o * nl + 0.5)
        lon = 360.0 / ni * ((m % ni) + lon_e)
    if lon >= 180:
        lon -= 360
    return lat, lon


def cpr_local(cpr: tuple[int, int], odd: bool, ref_lat: float, ref_lon: float):
    i = 1 if odd else 0
    lat_c, lon_c = cpr[0] / 131072.0, cpr[1] / 131072.0
    dlat = 360.0 / (60 - i)
    j = math.floor(ref_lat / dlat) + math.floor(0.5 + (ref_lat % dlat) / dlat - lat_c)
    lat = dlat * (j + lat_c)
    dlon = 360.0 / max(cpr_nl(lat) - i, 1)
    m = math.floor(ref_lon / dlon) + math.floor(0.5 + (ref_lon % dlon) / dlon - lon_c)
    lon = dlon * (m + lon_c)
    return lat, lon


def decode_altitude(alt12: int) -> int | None:
    if alt12 == 0:
        return None
    if alt12 & 0x10:  # Q bit: 25 ft resolution
        n = ((alt12 & 0xFE0) >> 1) | (alt12 & 0x0F)
        return n * 25 - 1000
    return None  # Gillham-coded (100 ft) altitude: rare, not decoded


def haversine_nm(lat1, lon1, lat2, lon2) -> float:
    r = 3440.065
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------
# Aircraft tracking
# --------------------------------------------------------------------------
@dataclass
class Aircraft:
    icao: str
    callsign: str = ""
    altitude: int | None = None
    speed: float | None = None       # knots, ground speed
    track: float | None = None       # degrees true
    vrate: int | None = None         # ft/min
    lat: float | None = None
    lon: float | None = None
    msgs: int = 0
    last_seen: float = 0.0
    last_pos_time: float = 0.0
    even: tuple | None = None        # (lat_cpr, lon_cpr, time)
    odd: tuple | None = None
    trail: list = field(default_factory=list)


class AdsbTracker:
    """Thread-safe aircraft table fed by decoded messages."""

    def __init__(self):
        self.aircraft: dict[str, Aircraft] = {}
        self.lock = threading.Lock()
        self.home: tuple[float, float] | None = None
        self.total_msgs = 0
        self.expire_s = 90.0

    def handle(self, msg: bytes, now: float | None = None) -> None:
        now = time.time() if now is None else now
        icao = msg[1:4].hex().upper()
        tc = _bits(msg, 33, 5)
        with self.lock:
            ac = self.aircraft.get(icao)
            if ac is None:
                ac = self.aircraft[icao] = Aircraft(icao)
            ac.msgs += 1
            ac.last_seen = now
            self.total_msgs += 1
            if 1 <= tc <= 4:
                cs = "".join(CHARSET[_bits(msg, 41 + 6 * i, 6)] for i in range(8))
                ac.callsign = cs.replace("#", "").strip()
            elif 9 <= tc <= 18 or 20 <= tc <= 22:
                self._position(ac, msg, tc, now)
            elif tc == 19:
                self._velocity(ac, msg)

    def _position(self, ac: Aircraft, msg: bytes, tc: int, now: float):
        alt12 = _bits(msg, 41, 12)
        if tc <= 18:
            alt = decode_altitude(alt12)
        else:  # GNSS height in metres
            alt = int(alt12 * 3.28084) if alt12 else None
        if alt is not None:
            ac.altitude = alt
        odd = bool(_bits(msg, 54, 1))
        cpr = (_bits(msg, 55, 17), _bits(msg, 72, 17))
        if odd:
            ac.odd = (*cpr, now)
        else:
            ac.even = (*cpr, now)

        pos = None
        if ac.lat is not None and now - ac.last_pos_time < 30:
            pos = cpr_local(cpr, odd, ac.lat, ac.lon)
            # sanity: a local decode should not jump far
            if haversine_nm(pos[0], pos[1], ac.lat, ac.lon) > 10:
                pos = None
        if pos is None and ac.even and ac.odd and abs(ac.even[2] - ac.odd[2]) < 10:
            pos = cpr_global(ac.even[:2], ac.odd[:2], newest_odd=odd)
            if pos and self.home and haversine_nm(*pos, *self.home) > 400:
                pos = None  # implausible for a ground receiver
        if pos is None and ac.lat is None and self.home is not None:
            # single message, local decode against the receiver (valid < ~180 NM)
            p = cpr_local(cpr, odd, *self.home)
            if haversine_nm(*p, *self.home) < 180:
                pos = p
                # don't trust single-message fixes too much: require a pair next
                ac.last_pos_time = 0.0
                ac.lat, ac.lon = pos
                return
        if pos is not None:
            ac.lat, ac.lon = pos
            ac.last_pos_time = now
            if not ac.trail or ac.trail[-1] != (round(pos[0], 5), round(pos[1], 5)):
                ac.trail.append((round(pos[0], 5), round(pos[1], 5)))
                del ac.trail[:-200]

    def _velocity(self, ac: Aircraft, msg: bytes):
        st = _bits(msg, 38, 3)
        if st in (1, 2):
            s_ew, v_ew = _bits(msg, 46, 1), _bits(msg, 47, 10)
            s_ns, v_ns = _bits(msg, 57, 1), _bits(msg, 58, 10)
            if v_ew == 0 or v_ns == 0:
                return
            k = 4 if st == 2 else 1  # supersonic
            vx = (v_ew - 1) * k * (-1 if s_ew else 1)
            vy = (v_ns - 1) * k * (-1 if s_ns else 1)
            ac.speed = math.hypot(vx, vy)
            ac.track = math.degrees(math.atan2(vx, vy)) % 360
        elif st in (3, 4):  # airspeed + heading
            if _bits(msg, 46, 1):
                ac.track = _bits(msg, 47, 10) * 360.0 / 1024
            v = _bits(msg, 58, 10)
            if v:
                ac.speed = (v - 1) * (4 if st == 4 else 1)
        s_vr, vr = _bits(msg, 69, 1), _bits(msg, 70, 9)
        if vr:
            ac.vrate = (vr - 1) * 64 * (-1 if s_vr else 1)

    def snapshot(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        out = []
        with self.lock:
            for k in [k for k, a in self.aircraft.items() if now - a.last_seen > self.expire_s]:
                del self.aircraft[k]
            for a in self.aircraft.values():
                d = {
                    "icao": a.icao, "callsign": a.callsign, "altitude": a.altitude,
                    "speed": None if a.speed is None else round(a.speed),
                    "track": None if a.track is None else round(a.track),
                    "vrate": a.vrate, "lat": a.lat, "lon": a.lon, "msgs": a.msgs,
                    "age": round(now - a.last_seen, 1), "trail": list(a.trail),
                    "dist": None,
                }
                if self.home and a.lat is not None:
                    d["dist"] = round(haversine_nm(a.lat, a.lon, *self.home), 1)
                out.append(d)
        out.sort(key=lambda d: (d["dist"] is None, d["dist"] or 0, d["icao"]))
        return out

    def clear(self):
        with self.lock:
            self.aircraft.clear()


class AdsbReceiver:
    """Engine processor: feed it IQ blocks; it fills an AdsbTracker."""

    def __init__(self, tracker: AdsbTracker):
        self.tracker = tracker
        self.demod: ModeSDemod | None = None
        self.rate_ok = True

    @staticmethod
    def supported(fs: float, center: float) -> bool:
        return round(fs / 1e6) in (2, 4, 8) and abs(fs / 1e6 - round(fs / 1e6)) < 1e-6 \
            and abs(center - ADSB_FREQ) < 50e3

    def process(self, iq: np.ndarray, fs: float, center: float) -> None:
        self.rate_ok = self.supported(fs, center)
        if not self.rate_ok:
            return
        if self.demod is None or self.demod.spu != round(fs / 1e6):
            self.demod = ModeSDemod(fs)
        now = time.time()
        for msg in self.demod.process(iq):
            self.tracker.handle(msg, now)


# --------------------------------------------------------------------------
# Encoder (used by the simulator and the self-tests)
# --------------------------------------------------------------------------
def _with_parity(first11: bytes) -> bytes:
    crc = int(crc24(np.frombuffer(first11, np.uint8)[None, :])[0])
    return first11 + crc.to_bytes(3, "big")


def _frame(icao: int, me: int, df: int = 17, ca: int = 5) -> bytes:
    v = (df << 83) | (ca << 80) | (icao << 56) | me
    return _with_parity(v.to_bytes(11, "big"))


def encode_ident(icao: int, callsign: str) -> bytes:
    cs = (callsign.upper() + "        ")[:8]
    me = 4 << 51
    for i, ch in enumerate(cs):
        code = CHARSET.index(ch) if ch in CHARSET and ch != "#" else 32
        me |= code << (42 - 6 * i)
    return _frame(icao, me)


def encode_position(icao: int, lat: float, lon: float, alt_ft: int, odd: bool) -> bytes:
    i = 1 if odd else 0
    dlat = 360.0 / (60 - i)
    yz = math.floor(131072 * (lat % dlat) / dlat + 0.5)
    rlat = dlat * (yz / 131072 + math.floor(lat / dlat))
    dlon = 360.0 / max(cpr_nl(rlat) - i, 1)
    xz = math.floor(131072 * (lon % dlon) / dlon + 0.5)
    yz &= 0x1FFFF
    xz &= 0x1FFFF
    n = int(round((alt_ft + 1000) / 25))
    alt12 = ((n & 0x7F0) << 1) | 0x10 | (n & 0x0F)
    me = (11 << 51) | (alt12 << 36) | (i << 34) | (yz << 17) | xz
    return _frame(icao, me)


def encode_velocity(icao: int, speed_kt: float, track_deg: float, vrate_fpm: int) -> bytes:
    vx = speed_kt * math.sin(math.radians(track_deg))
    vy = speed_kt * math.cos(math.radians(track_deg))
    s_ew, v_ew = int(vx < 0), int(round(abs(vx))) + 1
    s_ns, v_ns = int(vy < 0), int(round(abs(vy))) + 1
    s_vr, vr = int(vrate_fpm < 0), int(round(abs(vrate_fpm) / 64)) + 1
    me = ((19 << 51) | (1 << 48) | (s_ew << 42) | (v_ew << 32) | (s_ns << 31) |
          (v_ns << 21) | (1 << 20) | (s_vr << 19) | (vr << 10))
    return _frame(icao, me)


def modulate(msg: bytes, fs: float = ADSB_RATE) -> np.ndarray:
    """Baseband magnitude envelope for one 112-bit message (fs a multiple of 2 MHz)."""
    spu = int(fs / 1e6)  # samples per microsecond
    pulses = np.zeros(8 * spu, np.float32)
    for t in (0.0, 1.0, 3.5, 4.5):
        k = int(t * spu)
        pulses[k: k + spu // 2] = 1.0
    bits = np.unpackbits(np.frombuffer(msg, np.uint8))
    half = spu // 2
    data = np.zeros(112 * spu, np.float32)
    for i, b in enumerate(bits):
        k = i * spu + (0 if b else half)
        data[k:k + half] = 1.0
    return np.concatenate((pulses, data))
