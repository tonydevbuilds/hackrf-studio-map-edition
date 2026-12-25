"""Vaisala RS41 frame layer: descrambling, Reed-Solomon, block parsing, PTU, and a
frame builder for tests and the simulator.

Frame (after the 64-bit header, bits sent LSB first, every byte XORed with a
64-byte whitening mask): 8 header bytes, 2x24 RS parity bytes, frame type
(0x0F: 320-byte frame, 0xF0: 518 bytes with extra data), then blocks
[id, len, data[len], CRC16(data) little endian] - 0x79 status/serial/subframe,
0x7A PTU, 0x7C GPS week/time, 0x7D GPS raw, 0x7B ECEF position/velocity,
0x76 padding, 0x7E xdata, 0x80 encrypted (RS41-SGM), 0x82/0x83 newer GNSS blocks.
The 51 x 16-byte calibration "subframe" arrives 16 bytes per frame; temperature,
humidity and pressure need the calibration bytes, so they appear after the
relevant subframe pieces have been heard (up to ~51 s after first contact).
Formulas follow rs1729's rs41mod.c (reimplemented).
"""
from __future__ import annotations

import math
import struct
import time

import numpy as np

from .sonde_fec import crc16, rs41_code

BAUD = 4800.0
HEADER_RAW = bytes.fromhex("10B6CA11229612F8")      # as sent (scrambled)
HEADER = bytes.fromhex("8635F44093DF1A60")          # after descrambling
MASK = bytes.fromhex(
    "96833E51B1490898" "3205590EF944C626" "2160C2EA795D6DA1" "5469470CDCE85CF1"
    "F776827F0799A22C" "937C3063F5102E61" "D0BCB4B606AAF423" "786E3BAEBF7B4CC1")
NDATA_LEN = 320
FRAME_LEN = 518
_MASK_ARR = np.frombuffer(MASK * (FRAME_LEN // 64 + 1), dtype=np.uint8)[:FRAME_LEN]

POS_FRAME = 0x039
POS_PTU = 0x065
POS_GPS1 = 0x093
POS_GPS2 = 0x0B5
POS_GPS3 = 0x112
POS_ZERO = 0x12B

GPS_EPOCH = 315964800          # 1980-01-06 00:00:00 UTC
GPS_LEAP = 18                  # GPS - UTC (s), valid since 2017


def mask_lfsr(n: int = 128) -> bytes:
    """The whitening mask continued with its LFSR rule m[16+i] = m[i]^m[i+2]^m[i+4]^m[i+6] (from i=8)."""
    m = list(MASK[:24])
    i = 8
    while len(m) < n:
        m.append(m[i] ^ m[i + 2] ^ m[i + 4] ^ m[i + 6])
        i += 1
    return bytes(m[:n])


def scramble(frame: bytes) -> bytes:
    a = np.frombuffer(bytes(frame), dtype=np.uint8)
    return (a ^ _MASK_ARR[:a.size]).tobytes()


descramble = scramble


# ----------------------------------------------------------------------------
# Reed-Solomon: two interleaved RS(255,231) codewords
# ----------------------------------------------------------------------------
def _codewords(fr: bytearray):
    c1 = list(fr[8:32]) + list(fr[56:FRAME_LEN:2])
    c2 = list(fr[32:56]) + list(fr[57:FRAME_LEN:2])
    return c1, c2


def frame_length(frame) -> int:
    """320 or 518 from the frame-type byte 0x38 (majority of its nibbles)."""
    b = frame[POS_FRAME - 1]
    ft = sum(((b >> i) & 1) - ((b >> (i + 4)) & 1) for i in range(4))
    return NDATA_LEN if ft >= 0 else FRAME_LEN


def rs_correct(frame) -> tuple[bytes, int]:
    """frame: descrambled bytes (320 or 518).  Returns (corrected 518-byte frame padded with
    zeros, total corrected symbols or -1 when a codeword was beyond repair)."""
    fr = bytearray(bytes(frame)[:FRAME_LEN])
    n = frame_length(fr)
    fr[n:] = b""
    fr += bytes(FRAME_LEN - len(fr))
    rs = rs41_code()
    c1, c2 = _codewords(fr)
    o1, e1 = rs.decode(c1)
    o2, e2 = rs.decode(c2)
    if e1 < 0 or e2 < 0:
        return bytes(fr), -1
    fr[8:32] = bytes(o1[:24])
    fr[32:56] = bytes(o2[:24])
    fr[56:FRAME_LEN:2] = bytes(o1[24:])
    fr[57:FRAME_LEN:2] = bytes(o2[24:])
    return bytes(fr), e1 + e2


def rs_encode(fr: bytearray) -> None:
    """Fill the 48 parity bytes of a descrambled frame (len 518, zero padded) in place."""
    rs = rs41_code()
    c1, c2 = _codewords(fr)
    fr[8:32] = bytes(rs.encode(c1[24:])[:24])
    fr[32:56] = bytes(rs.encode(c2[24:])[:24])


def block_ok(fr, pos: int) -> bool:
    if pos + 2 > len(fr):
        return False
    ln = fr[pos + 1]
    if pos + 4 + ln > len(fr):
        return False
    return crc16(fr[pos + 2:pos + 2 + ln]) == (fr[pos + 2 + ln] | (fr[pos + 3 + ln] << 8))


def iter_blocks(fr, n: int):
    """Yields (pos, id, len, crc_ok) walking the block chain."""
    pos = POS_FRAME
    while pos + 4 <= n:
        bid = fr[pos]
        ln = fr[pos + 1]
        if pos + 4 + ln > n:
            break
        yield pos, bid, ln, block_ok(fr, pos)
        pos += 4 + ln


# ----------------------------------------------------------------------------
# coordinates
# ----------------------------------------------------------------------------
_A = 6378137.0
_B = 6356752.31424518
_E2 = (_A * _A - _B * _B) / (_A * _A)
_EE2 = (_A * _A - _B * _B) / (_B * _B)


def ecef_to_lla(x: float, y: float, z: float) -> tuple[float, float, float]:
    """WGS84 ECEF (m) -> latitude, longitude (deg), ellipsoidal height (m) (Bowring)."""
    lam = math.atan2(y, x)
    p = math.hypot(x, y)
    t = math.atan2(z * _A, p * _B)
    st, ct = math.sin(t), math.cos(t)
    phi = math.atan2(z + _EE2 * _B * st ** 3, p - _E2 * _A * ct ** 3)
    R = _A / math.sqrt(1 - _E2 * math.sin(phi) ** 2)
    alt = p / math.cos(phi) - R
    return math.degrees(phi), math.degrees(lam), alt


def lla_to_ecef(lat: float, lon: float, alt: float) -> tuple[float, float, float]:
    phi, lam = math.radians(lat), math.radians(lon)
    N = _A / math.sqrt(1 - _E2 * math.sin(phi) ** 2)
    x = (N + alt) * math.cos(phi) * math.cos(lam)
    y = (N + alt) * math.cos(phi) * math.sin(lam)
    z = (N * (1 - _E2) + alt) * math.sin(phi)
    return x, y, z


def ecef_vel_to_enu(lat, lon, vx, vy, vz) -> tuple[float, float, float]:
    phi, lam = math.radians(lat), math.radians(lon)
    vn = -vx * math.sin(phi) * math.cos(lam) - vy * math.sin(phi) * math.sin(lam) + vz * math.cos(phi)
    ve = -vx * math.sin(lam) + vy * math.cos(lam)
    vu = vx * math.cos(phi) * math.cos(lam) + vy * math.cos(phi) * math.sin(lam) + vz * math.sin(phi)
    return ve, vn, vu


def enu_vel_to_ecef(lat, lon, ve, vn, vu) -> tuple[float, float, float]:
    phi, lam = math.radians(lat), math.radians(lon)
    vx = -ve * math.sin(lam) - vn * math.sin(phi) * math.cos(lam) + vu * math.cos(phi) * math.cos(lam)
    vy = ve * math.cos(lam) - vn * math.sin(phi) * math.sin(lam) + vu * math.cos(phi) * math.sin(lam)
    vz = vn * math.cos(phi) + vu * math.sin(phi)
    return vx, vy, vz


def _ecef_block(fr, pos: int) -> dict | None:
    x, y, z = struct.unpack_from("<iii", fr, pos)
    vx, vy, vz = struct.unpack_from("<hhh", fr, pos + 12)
    if x == 0 and y == 0 and z == 0:
        return None
    lat, lon, alt = ecef_to_lla(x / 100.0, y / 100.0, z / 100.0)
    if alt < -1000 or alt > 80000:
        return None
    ve, vn, vu = ecef_vel_to_enu(lat, lon, vx / 100.0, vy / 100.0, vz / 100.0)
    hd = math.degrees(math.atan2(ve, vn)) % 360.0
    return {"lat": lat, "lon": lon, "alt_m": alt, "vel_h_ms": math.hypot(ve, vn), "heading": hd, "vel_v_ms": vu}


# ----------------------------------------------------------------------------
# calibration subframe and PTU
# ----------------------------------------------------------------------------
class Calibration:
    """The 51 x 16-byte calibration subframe of one sonde, collected over time."""

    def __init__(self):
        self.bytes = bytearray(51 * 16)
        self.have = [False] * 51
        self.updated = time.time()

    def add(self, idx: int, data: bytes) -> None:
        if 0 <= idx < 51 and len(data) == 16:
            self.bytes[idx * 16:idx * 16 + 16] = data
            self.have[idx] = True
            self.updated = time.time()

    def count(self) -> int:
        return sum(self.have)

    def f32(self, off: int) -> float:
        return struct.unpack_from("<f", self.bytes, off)[0]

    def all(self, *idx) -> bool:
        return all(self.have[i] for i in idx)

    # --- configuration values ---
    def frequency(self) -> float | None:
        if not self.have[0]:
            return None
        k0 = self.bytes[2] & 0xC0
        k1 = self.bytes[3]
        return (400000 + 40 * k1 + (k0 * 10) // 64) * 1e3

    def sonde_type(self) -> str | None:
        if not self.have[0x21]:
            return None
        raw = bytes(self.bytes[0x218:0x220])
        s = raw.split(b"\0")[0].decode("ascii", "replace").strip()
        return s if s.startswith("RS41") else None

    def has_pressure(self) -> bool:
        return self.have[0x21] and self.bytes[0x21F] == ord("P")

    def kill_countdown(self) -> int | None:
        """Seconds until the burst/kill timer fires (subframe 0x32), None when inactive or unknown."""
        if not self.have[0x32]:
            return None
        cd = self.bytes[0x320] | (self.bytes[0x321] << 8)
        return None if cd == 0xFFFF else cd

    # --- sensors ---
    def _temp(self, f, f1, f2, co_off, cal_off) -> float | None:
        rf1, rf2 = self.f32(61), self.f32(65)
        co = [self.f32(co_off + 4 * i) for i in range(3)]
        c = [self.f32(cal_off + 4 * i) for i in range(3)]
        if f2 == f1 or rf2 == rf1:
            return None
        g = (f2 - f1) / (rf2 - rf1)
        rb = (f1 * rf2 - f2 * rf1) / (f2 - f1)
        rc = f / g - rb
        r = rc * c[0]
        t = (co[0] + co[1] * r + co[2] * r * r + c[1]) * (1.0 + c[2])
        return t if -120.0 < t < 80.0 else None

    def temperature(self, meas) -> float | None:
        if not (self.all(3, 4, 5, 6)):
            return None
        return self._temp(meas[0], meas[1], meas[2], 77, 89)

    def humidity_sensor_temp(self, meas) -> float | None:
        if not (self.all(3, 4, 0x12, 0x13)):
            return None
        return self._temp(meas[6], meas[7], meas[8], 293, 305)

    def humidity(self, meas, t: float | None, th: float | None, p: float | None) -> float | None:
        if t is None or not self.have[7]:
            return None
        f, f1, f2 = meas[3], meas[4], meas[5]
        if f2 == f1:
            return None
        adv = (th is not None and self.all(*range(7, 0x13), 0x2A, 0x2B, 0x2C, 0x2D, 0x2E)
               and any(self.bytes[125:125 + 168]))
        if adv:
            rh = self._rh_adv(f, f1, f2, t, th, p)
            if rh is not None:
                return rh
        cal_h0 = self.f32(117)
        if cal_h0 == 0:
            return None
        a0, a1 = 7.5, 350.0 / cal_h0
        rh = 100.0 * (a1 * (f - f1) / (f2 - f1) - a0)
        rh += -t / 5.5
        if t < -20.0:
            rh *= 1.0 + (-20.0 - t) / 100.0
        if t < -40.0:
            rh *= 1.0 + (-40.0 - t) / 120.0
        return min(100.0, max(0.0, rh))

    def _rh_adv(self, f, f1, f2, t, th, p) -> float | None:
        cf1, cf2 = self.f32(69), self.f32(73)
        cal_h = (self.f32(117), self.f32(121))
        mtx = [self.f32(125 + 4 * j) for j in range(42)]
        cor_hp = [self.f32(678 + 4 * j) for j in range(3)]
        cor_ht = [self.f32(698 + 4 * j) for j in range(12)]
        if cal_h[0] == 0:
            return None
        cfh = (f - f1) / (f2 - f1)
        cap = cf1 + (cf2 - cf1) * cfh
        cp = (cap / cal_h[0] - 1.0) * cal_h[1]
        tr = (th - 20.0) / 180.0
        bk = [tr ** k for k in range(6)]
        if p is not None and p > 0:
            pb = p / 1000.0
            cpj = 1.0
            bp = []
            for j in range(3):
                bp.append(cor_hp[j] * (pb / (1.0 + cor_hp[j] * pb) - cpj / (1.0 + cor_hp[j])))
                cpj *= cp
            corr = 0.0
            for j in range(3):
                bt = sum(cor_ht[4 * j + k] * bk[k] for k in range(4))
                corr += bp[j] * bt
            cp -= corr
        rh = 0.0
        aj = 1.0
        for j in range(7):
            for k in range(6):
                rh += aj * bk[k] * mtx[6 * j + k]
            aj *= cp
        if p is None or p <= 0:
            if t < -40:
                rh += (t + 40) / 12.0
        try:
            rh *= _vapor_sat(th) / _vapor_sat(t)
        except (OverflowError, ZeroDivisionError, ValueError):
            return None
        if not math.isfinite(rh):
            return None
        return min(100.0, max(0.0, rh))

    def pressure(self, meas, fx: int) -> float | None:
        if not (self.has_pressure() and self.all(0x25, 0x26, 0x27, 0x28, 0x29, 0x2A)):
            return None
        f, f1, f2 = meas[9], meas[10], meas[11]
        if f1 == f2 or f1 == f:
            return None
        calp = [0.0] * 25
        order = [0, 4, 8, 12, 16, 20, 24, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11]
        for n, idx in enumerate(order):
            calp[idx] = self.f32(606 + 4 * n)
        a0 = calp[24] / ((f - f1) / (f2 - f1))
        a1 = fx * 0.01
        p = 0.0
        a0j = 1.0
        for j in range(6):
            a1k = 1.0
            for k in range(4):
                p += a0j * a1k * calp[j * 4 + k]
                a1k *= a1
            a0j *= a0
        return p if 0.0 < p < 1200.0 else None


def _vapor_sat(tc: float) -> float:
    T = tc + 273.15
    return math.exp(-5800.2206 / T + 1.3914993 + 6.5459673 * math.log(T) - 4.8640239e-2 * T
                    + 4.1764768e-5 * T * T - 1.4452093e-8 * T ** 3)


# ----------------------------------------------------------------------------
# frame parser
# ----------------------------------------------------------------------------
def parse_frame(fr, cal_store: dict | None = None) -> dict:
    """fr: descrambled, RS-corrected frame (>= 320 bytes).  cal_store: {serial: Calibration}
    kept by the caller across frames.  Returns a dict (see SondeReceiver.take_frames)."""
    fr = bytes(fr)
    n = min(len(fr), frame_length(fr))
    out: dict = {"type": "RS41", "crc_ok": False, "blocks_ok": 0, "blocks_bad": 0}
    seen = {}
    for pos, bid, ln, ok in iter_blocks(fr, n):
        seen[bid] = (pos, ln, ok)
        if ok:
            out["blocks_ok"] += 1
        else:
            out["blocks_bad"] += 1
    # fixed positions as a fallback when the chain is broken
    for bid, pos in ((0x79, POS_FRAME), (0x7A, POS_PTU), (0x7C, POS_GPS1), (0x7B, POS_GPS3)):
        if bid not in seen and pos + 2 <= n and fr[pos] == bid and block_ok(fr, pos):
            seen[bid] = (pos, fr[pos + 1], True)
            out["blocks_ok"] += 1
    st = seen.get(0x79)
    cal = None
    if st and st[2] and st[1] >= 0x28:
        p = st[0] + 2
        out["frame_no"] = fr[p] | (fr[p + 1] << 8)
        sn = fr[p + 2:p + 10]
        out["serial"] = "".join(chr(c) if 32 <= c < 127 else "?" for c in sn)
        out["batt_V"] = fr[p + 10] / 10.0
        flags = fr[p + 13] | (fr[p + 14] << 8)
        out["flight_mode"] = bool(flags & 1)
        out["descending_flag"] = bool(flags & 2)
        out["subframe_no"] = fr[p + 23]
        out["crc_ok"] = True
        if cal_store is not None:
            cal = cal_store.get(out["serial"])
            if cal is None:
                cal = cal_store[out["serial"]] = Calibration()
            cal.add(fr[p + 23], fr[p + 24:p + 40])
    if 0x80 in seen and seen[0x80][2]:
        out["encrypted"] = True
    # PTU
    ptu = seen.get(0x7A) or seen.get(0x7F)
    meas = None
    if ptu and ptu[2]:
        p = ptu[0] + 2
        meas = [fr[p + 3 * i] | (fr[p + 3 * i + 1] << 8) | (fr[p + 3 * i + 2] << 16) for i in range(12)]
        if fr[ptu[0]] == 0x7F:
            meas[9:12] = [0, 0, 0]
        out["ptu_raw"] = meas
    # GPS week / time
    g1 = seen.get(0x7C)
    if g1 and g1[2]:
        p = g1[0] + 2
        week = fr[p] | (fr[p + 1] << 8)
        tow = struct.unpack_from("<I", fr, p + 2)[0]
        if 0 < week < 5000 and tow < 604800000:
            out["gps_week"] = week
            out["gps_tow"] = tow / 1000.0
            out["gps_time"] = GPS_EPOCH + week * 604800 + tow / 1000.0 - GPS_LEAP
    g3 = seen.get(0x7B)
    if g3 and g3[2] and g3[1] >= 0x15:
        pos = _ecef_block(fr, g3[0] + 2)
        if pos:
            out.update(pos)
        out["sats"] = fr[g3[0] + 2 + 18]
    g13 = seen.get(0x82)
    if g13 and g13[2] and "lat" not in out and g13[1] >= 0x1C:
        p = g13[0] + 2
        pos = _ecef_block(fr, p)
        if pos:
            out.update(pos)
        try:
            import calendar
            yr = fr[p + 18] | (fr[p + 19] << 8)
            mo, dy, hh, mi, ss = fr[p + 20], fr[p + 21], fr[p + 22], fr[p + 23], fr[p + 24]
            if 2000 < yr < 2100 and 1 <= mo <= 12 and 1 <= dy <= 31:
                out["gps_time"] = calendar.timegm((yr, mo, dy, hh, mi, ss, 0, 0, 0))
        except (IndexError, ValueError, OverflowError):
            pass
    g23 = seen.get(0x83)
    if g23 and g23[2] and "sats" not in out and g23[1] >= 41:
        p = g23[0] + 2
        out["sats"] = sum((fr[p + 25 + j] & 0xF != 0) + (fr[p + 25 + j] >> 4 != 0) for j in range(16))
    # calibration-dependent values
    if cal is not None:
        out["cal_frames"] = cal.count()
        f = cal.frequency()
        if f:
            out["sonde_freq"] = f
        typ = cal.sonde_type()
        if typ:
            out["subtype"] = typ
        out["burst_timer"] = cal.kill_countdown()
        if meas is not None:
            t = cal.temperature(meas)
            th = cal.humidity_sensor_temp(meas)
            pr = None
            if ptu and fr[ptu[0]] == 0x7A:
                fx = struct.unpack_from("<h", fr, ptu[0] + 2 + 38)[0]
                pr = cal.pressure(meas, fx)
            p_for_rh = pr if pr is not None else (_pressure_at(out["alt_m"]) if "alt_m" in out else None)
            rh = cal.humidity(meas, t, th, p_for_rh)
            out["temp_C"] = None if t is None else round(t, 2)
            out["humidity"] = None if rh is None else round(rh, 1)
            out["pressure_hPa"] = None if pr is None else round(pr, 2)
    return out


def _pressure_at(h: float) -> float:
    """Standard atmosphere pressure (hPa) at geometric height h (m)."""
    gmr = 9.80665 * 0.0289644 / 8.31446
    if h > 32000:
        pb, tb, lb, hb = 8.6802, 228.65, 0.0028, 32000.0
    elif h > 20000:
        pb, tb, lb, hb = 54.7489, 216.65, 0.001, 20000.0
    elif h > 11000:
        pb, tb, lb, hb = 226.321, 216.65, 0.0, 11000.0
    else:
        pb, tb, lb, hb = 1013.25, 288.15, -0.0065, 0.0
    if lb == 0:
        return pb * math.exp(-gmr * (h - hb) / tb)
    return pb * (1.0 + lb * (h - hb) / tb) ** (-gmr / lb)


def decode_frame(raw: bytes, cal_store: dict | None = None) -> dict | None:
    """raw: scrambled frame bytes as received (>= 320).  Returns the parsed dict or None."""
    fr = descramble(raw[:FRAME_LEN])
    if fr[:8] != HEADER:
        # header is fixed; tolerate a few bit errors there (it's not covered by RS)
        if sum(bin(a ^ b).count("1") for a, b in zip(fr[:8], HEADER)) > 12:
            return None
    corr, nerr = rs_correct(fr)
    if nerr < 0:
        corr = bytes(fr[:FRAME_LEN]) + bytes(max(0, FRAME_LEN - len(fr)))
    d = parse_frame(corr, cal_store)
    d["rs_errors"] = nerr
    # crc_ok: the status block (serial, frame number) checked out; other values are only taken
    # from blocks whose own CRC is good, so a frame RS couldn't fully repair is still usable
    d["crc_ok"] = bool(d.get("crc_ok"))
    if "serial" not in d:
        return None
    return d


# ----------------------------------------------------------------------------
# frame builder (tests / simulator)
# ----------------------------------------------------------------------------
SIM_CAL_T = (750.0, 1100.0, (-243.911, 0.187654, 8.2e-06), (1.0, 0.0, 0.0))
SIM_CAL_H0 = 45.0


def sim_calibration(freq_hz: float = 403.0e6, burst_countdown: int | None = None) -> bytearray:
    """A plausible calibration subframe (RS41-SG, no pressure sensor) for the simulator."""
    c = bytearray(51 * 16)
    k = round((freq_hz / 1e3 - 400000) / 10)        # 10 kHz steps
    k1, rem = divmod(k, 4)
    c[2] = {0: 0x00, 1: 0x40, 2: 0x80, 3: 0xC0}[rem]
    c[3] = k1 & 0xFF
    c[0x15:0x17] = (0x4EF6).to_bytes(2, "little")
    rf1, rf2, co, cal = SIM_CAL_T
    struct.pack_into("<ff", c, 61, rf1, rf2)
    struct.pack_into("<fff", c, 77, *co)
    struct.pack_into("<fff", c, 89, *cal)
    struct.pack_into("<f", c, 117, SIM_CAL_H0)
    struct.pack_into("<fff", c, 293, *co)
    struct.pack_into("<fff", c, 305, *cal)
    c[0x218:0x220] = b"RS41-SG\0"
    struct.pack_into("<H", c, 0x316, 30600)
    cd = 0xFFFF if burst_countdown is None else int(burst_countdown) & 0xFFFF
    struct.pack_into("<H", c, 0x320, cd)
    c[0:2] = crc16(c[2:50 * 16]).to_bytes(2, "little")
    return c


def _meas_for_temp(t: float) -> tuple[int, int, int]:
    rf1, rf2, co, _cal = SIM_CAL_T
    # solve co0 + co1 R + co2 R^2 = t  (cal = identity)
    a, b, cc = co[2], co[1], co[0] - t
    r = (-b + math.sqrt(b * b - 4 * a * cc)) / (2 * a)
    f1, f2 = 131000, 190000
    g = (f2 - f1) / (rf2 - rf1)
    rb = (f1 * rf2 - f2 * rf1) / (f2 - f1)
    f = (r + rb) * g
    return int(round(f)), f1, f2


def _meas_for_rh(rh: float, t: float) -> tuple[int, int, int]:
    f1, f2 = 490000, 560000
    k = 1.0
    if t < -20.0:
        k *= 1.0 + (-20.0 - t) / 100.0
    if t < -40.0:
        k *= 1.0 + (-40.0 - t) / 120.0
    target = rh / k + t / 5.5        # undo the empirical temperature terms
    a1 = 350.0 / SIM_CAL_H0
    fh = (target / 100.0 + 7.5) / a1
    return int(round(f1 + fh * (f2 - f1))), f1, f2


def build_frame(serial: str = "S1234567", frame_no: int = 1, lat: float = 41.88, lon: float = -87.63,
                alt: float = 1000.0, ve: float = 5.0, vn: float = 2.0, vu: float = 5.0,
                temp: float | None = 10.0, rh: float | None = 50.0, sats: int = 9, batt: float = 2.9,
                gps_time: float | None = None, cal: bytes | None = None, descending: bool = False,
                scrambled: bool = True) -> bytes:
    """A 320-byte RS41-SG frame with valid CRCs and RS parity."""
    fr = bytearray(FRAME_LEN)
    fr[0:8] = HEADER
    fr[0x38] = 0x0F
    cal = cal if cal is not None else sim_calibration()
    sub = frame_no % 51
    # 0x79 status
    st = bytearray(0x28)
    st[0:2] = (frame_no & 0xFFFF).to_bytes(2, "little")
    st[2:10] = serial.encode("ascii")[:8].ljust(8, b"0")
    st[10] = int(round(batt * 10)) & 0xFF
    st[13] = 0x01 | (0x02 if descending else 0)
    st[0x15] = 7
    st[0x16] = 0x32
    st[0x17] = sub
    st[0x18:0x28] = cal[sub * 16:sub * 16 + 16]
    pos = POS_FRAME
    for bid, data in ((0x79, st),):
        pos = _put_block(fr, pos, bid, data)
    # 0x7A PTU
    meas = [0] * 12
    if temp is not None:
        meas[0:3] = _meas_for_temp(temp)
        meas[6:9] = _meas_for_temp(temp)
        if rh is not None:
            meas[3:6] = _meas_for_rh(rh, temp)
    ptu = bytearray(0x2A)
    for i, m in enumerate(meas):
        ptu[3 * i:3 * i + 3] = (m & 0xFFFFFF).to_bytes(3, "little")
    pos = _put_block(fr, pos, 0x7A, ptu)
    # 0x7C GPS week/tow
    gt = time.time() if gps_time is None else gps_time
    g = gt - GPS_EPOCH + GPS_LEAP
    week = int(g // 604800)
    tow = int(round((g - week * 604800) * 1000))
    g1 = bytearray(0x1E)
    struct.pack_into("<HI", g1, 0, week, tow)
    pos = _put_block(fr, pos, 0x7C, g1)
    pos = _put_block(fr, pos, 0x7D, bytearray(0x59))
    x, y, z = lla_to_ecef(lat, lon, alt)
    vx, vy, vz = enu_vel_to_ecef(lat, lon, ve, vn, vu)
    g3 = bytearray(0x15)
    struct.pack_into("<iiihhh", g3, 0, int(round(x * 100)), int(round(y * 100)), int(round(z * 100)),
                     int(round(vx * 100)), int(round(vy * 100)), int(round(vz * 100)))
    g3[18] = sats
    pos = _put_block(fr, pos, 0x7B, g3)
    pos = _put_block(fr, pos, 0x76, bytearray(NDATA_LEN - pos - 4))
    assert pos == NDATA_LEN, pos
    rs_encode(fr)
    out = bytes(fr[:NDATA_LEN])
    return scramble(out) if scrambled else out


def _put_block(fr: bytearray, pos: int, bid: int, data) -> int:
    ln = len(data)
    fr[pos] = bid
    fr[pos + 1] = ln
    fr[pos + 2:pos + 2 + ln] = bytes(data)
    c = crc16(bytes(data))
    fr[pos + 2 + ln] = c & 0xFF
    fr[pos + 3 + ln] = c >> 8
    return pos + 4 + ln


def frame_bits(raw: bytes) -> np.ndarray:
    """Bytes as transmitted -> bits (LSB first)."""
    a = np.frombuffer(bytes(raw), dtype=np.uint8)
    return np.unpackbits(a, bitorder="little")
