"""ISM-band sensor protocols (433.92 / 915 / 315 MHz), rtl_433 style.  Receive only.

Pulse lists (pulse and gap widths in microseconds) come from the PHY in ism.py.
The slicers here turn them into rows of bits the way rtl_433's pulse slicers do
(PCM/NRZ, PWM, PPM and Manchester "zero bit"), and each device decoder checks
its protocol (CRC, checksum, parity, fixed bits, repeats) before it reports
anything: nothing is guessed.

Re-implemented from reading merbanan/rtl_433 (src/pulse_slicer.c,
src/bitbuffer.c, src/bit_util.c and the src/devices/*.c files named on each
decoder below): the timings, bit layouts, checks and scalings are theirs, the
code is not.  Readings are normalised to metric (temperature_C, wind km/h,
rain mm, tyre pressure kPa); the raw message is kept in hex.

Rows are Python strings of '0'/'1'.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

# ---------------------------------------------------------------------------
# bit helpers
# ---------------------------------------------------------------------------
_INV = str.maketrans("01", "10")


def bits_of(data: bytes, nbits: int | None = None) -> str:
    s = "".join(f"{b:08b}" for b in data)
    return s if nbits is None else s[:nbits]


def hex_bits(hexstr: str, nbits: int | None = None) -> str:
    return bits_of(bytes.fromhex(hexstr), nbits)


def to_bytes(row: str, start: int = 0, nbits: int | None = None) -> bytes:
    """bitbuffer_extract_bytes: bits from `start`, zero padded to whole bytes."""
    seg = row[start:] if nbits is None else row[start:start + nbits]
    if nbits is not None and len(seg) < nbits:
        seg = seg + "0" * (nbits - len(seg))
    if not seg:
        return b""
    seg = seg + "0" * (-len(seg) % 8)
    return int(seg, 2).to_bytes(len(seg) // 8, "big")


def invert(row: str) -> str:
    return row.translate(_INV)


def search(row: str, pattern: str, start: int = 0) -> int:
    """bitbuffer_search: index of `pattern` at or after `start`, len(row) if absent."""
    i = row.find(pattern, start)
    return len(row) if i < 0 else i


def manchester(row: str, start: int, max_bits: int = 0) -> tuple[str, int]:
    """bitbuffer_manchester_decode: '01' -> 1, '10' -> 0, stops at the first '00'/'11'."""
    end = len(row)
    if max_bits and end > start + 2 * max_bits:
        end = start + 2 * max_bits
    out = []
    i = start
    while i < end:
        a = row[i]
        b = row[i + 1] if i + 1 < len(row) else "0"
        i += 2
        if a == b:
            break
        out.append(b)
    return "".join(out), i


def diff_manchester(row: str, start: int, max_bits: int = 0) -> tuple[str, int]:
    """bitbuffer_differential_manchester_decode."""
    n = len(row)
    end = n
    if max_bits and end > start + 2 * max_bits:
        end = start + 2 * max_bits

    def at(k):
        return row[k] if 0 <= k < n else "0"

    out = []
    i = start
    b2 = "0"
    while i < end:
        b1 = at(i)
        b2 = at(i + 1)
        b3 = at(i + 2)
        i += 2
        if b1 != b2:
            if b2 != b3:
                out.append("0")
            else:
                b2 = b1
                i -= 1
                break
        else:
            b2 = "1" if b1 == "0" else "0"
            i -= 2
            break
    while i < end:
        b1 = at(i)
        i += 1
        if b1 == b2:
            break
        b2 = at(i)
        i += 1
        out.append("1" if b1 == b2 else "0")
    return "".join(out), i


def find_repeated_row(rows: list[str], min_repeats: int, min_bits: int) -> int:
    for i, r in enumerate(rows):
        if len(r) >= min_bits and sum(1 for q in rows if q == r) >= min_repeats:
            return i
    return -1


def reflect4(x: int) -> int:
    x = ((x & 0xCC) >> 2) | ((x & 0x33) << 2)
    return ((x & 0xAA) >> 1) | ((x & 0x55) << 1)


def reflect_nibbles(data: bytes) -> bytes:
    return bytes(reflect4(b) for b in data)


def parity8(b: int) -> int:
    return bin(b).count("1") & 1


def parity_bytes(data) -> int:
    r = 0
    for b in data:
        r ^= parity8(b)
    return r


def xor_bytes(data) -> int:
    r = 0
    for b in data:
        r ^= b
    return r


def crc4(data, poly: int, init: int) -> int:
    rem = init << 4
    p = poly << 4
    for byte in data:
        rem ^= byte
        for _ in range(8):
            rem = ((rem << 1) ^ p) if rem & 0x80 else (rem << 1)
            rem &= 0xFF
    return (rem >> 4) & 0x0F


def crc8(data, poly: int, init: int) -> int:
    rem = init
    for byte in data:
        rem ^= byte
        for _ in range(8):
            rem = ((rem << 1) ^ poly) & 0xFF if rem & 0x80 else (rem << 1) & 0xFF
    return rem


def crc16(data, poly: int, init: int) -> int:
    rem = init
    for byte in data:
        rem ^= byte << 8
        for _ in range(8):
            rem = ((rem << 1) ^ poly) & 0xFFFF if rem & 0x8000 else (rem << 1) & 0xFFFF
    return rem


def lfsr_digest8(data, gen: int, key: int) -> int:
    s = 0
    for byte in data:
        for i in range(7, -1, -1):
            if (byte >> i) & 1:
                s ^= key
            key = (key >> 1) ^ gen if key & 1 else key >> 1
    return s


def lfsr_digest8_reflect(data, gen: int, key: int) -> int:
    s = 0
    for byte in reversed(bytes(data)):
        for i in range(8):
            if (byte >> i) & 1:
                s ^= key
            key = ((key << 1) ^ gen) & 0xFF if key & 0x80 else (key << 1) & 0xFF
    return s


# ---------------------------------------------------------------------------
# bit buffer (rtl_433 bitbuffer semantics: rows, add_row, add_sync)
# ---------------------------------------------------------------------------
class _BB:
    __slots__ = ("rows",)
    MAX_ROWS = 60

    def __init__(self):
        self.rows: list[list[str]] = []

    def bit(self, b: str, n: int = 1):
        if n <= 0:
            return
        if not self.rows:
            self.rows.append([])
        self.rows[-1].append(b * n)

    def row(self):
        if not self.rows:
            self.rows.append([])
        if len(self.rows) < self.MAX_ROWS:
            self.rows.append([])
        else:
            self.rows[-1] = []

    def sync(self):
        if not self.rows:
            self.rows.append([])
        if self.rows[-1]:
            self.row()

    def has_data(self) -> bool:
        return bool(self.rows) and (bool(self.rows[0]) or len(self.rows) > 1)

    def take(self) -> list[str]:
        out = ["".join(r) for r in self.rows]
        self.rows = []
        return out


# ---------------------------------------------------------------------------
# slicers: (pulse widths, gap widths in us) -> packages, each a list of rows
# ---------------------------------------------------------------------------
def slice_pcm(p, g, short, long, reset, gap_limit=0.0, tolerance=0.0) -> list[list[str]]:
    n = len(p)
    out: list[list[str]] = []
    if n == 0:
        return out
    gap_lim = gap_limit or reset
    max_zeros = int(gap_lim // long)
    tol = tolerance if tolerance > 0 else long / 4.0
    f_short = 1.0 / short
    f_long = 1.0 / long
    rz = short != long
    min_count = 4 if rz else 12
    preamble_len = 0
    if rz:
        i = 0
        while i < n:
            sw = lw = cnt = 0.0
            while i < n and short - tol <= p[i] <= short + tol and long - tol <= p[i] + g[i] <= long + tol:
                sw += p[i]
                lw += p[i] + g[i]
                cnt += 1
                i += 1
            if cnt >= min_count:
                f_long = cnt / lw
                f_short = cnt / sw
                min_count = cnt
                preamble_len = cnt
            i += 1
        if preamble_len == 0:
            sw = lw = cnt = 0.0
            for i in range(n):
                if short - tol <= p[i] <= short + tol and long - tol <= p[i] + g[i] <= long + tol:
                    sw += p[i]
                    lw += p[i] + g[i]
                    cnt += 1
            if cnt > 8:
                f_long = cnt / lw
                f_short = cnt / sw
    else:
        i = 0
        while i < n:
            width = 0.0
            cnt = 0
            while i < n and int(p[i] * f_short + 0.5) == 1 and int(g[i] * f_long + 0.5) == 1:
                width += p[i] + g[i]
                cnt += 2
                i += 1
            if cnt >= min_count:
                ew, ec = width, cnt
                if cnt >= 16:
                    j = i - cnt // 2
                    ew -= p[j] + g[j]
                    ew -= p[i - 1] + g[i - 1]
                    ec -= 4
                f_short = f_long = ec / ew
                min_count = cnt
                preamble_len = cnt
            i += 1
        if preamble_len == 0:
            w = 0.0
            cnt = 0
            for i in range(n):
                if short - tol <= p[i] <= short + tol:
                    w += p[i]
                    cnt += 1
                if 2 * short - tol <= p[i] <= 2 * short + tol:
                    w += p[i]
                    cnt += 2
                if long - tol <= g[i] <= long + tol:
                    w += g[i]
                    cnt += 1
                if 2 * long - tol <= g[i] <= 2 * long + tol:
                    w += g[i]
                    cnt += 2
            if cnt > 20:
                f_short = f_long = cnt / w
    bb = _BB()
    for i in range(n):
        highs = int(p[i] * f_short + 0.5)
        lows = int((g[i] + short - long) * f_long + 0.5)
        lows = min(lows, max_zeros)
        bb.bit("1", highs)
        bb.bit("0", lows)
        if rz and abs(p[i] - short) > tol:
            bb.rows = []
        elif gap_lim < g[i] <= reset:
            bb.row()
        if (i == n - 1 or g[i] > reset) and bb.has_data():
            out.append(bb.take())
    return out


def slice_pwm(p, g, short, long, reset, gap_limit=0.0, sync=0.0, tolerance=0.0) -> list[list[str]]:
    out: list[list[str]] = []
    n = len(p)
    big = float("inf")
    sync_l = sync_u = 0.0
    if tolerance > 0:
        one_l, one_u = short - tolerance, short + tolerance
        zero_l, zero_u = long - tolerance, long + tolerance
        if sync > 0:
            sync_l, sync_u = sync - tolerance, sync + tolerance
    elif sync <= 0:
        one_l, one_u = 0.0, (short + long) / 2
        zero_l, zero_u = one_u, big
    elif sync < short:
        sync_l, sync_u = 0.0, (sync + short) / 2
        one_l, one_u = sync_u, (short + long) / 2
        zero_l, zero_u = one_u, big
    elif sync < long:
        one_l, one_u = 0.0, (short + sync) / 2
        sync_l, sync_u = one_u, (sync + long) / 2
        zero_l, zero_u = sync_u, big
    else:
        one_l, one_u = 0.0, (short + long) / 2
        zero_l, zero_u = one_u, (long + sync) / 2
        sync_l, sync_u = zero_u, big
    bb = _BB()
    for i in range(n):
        w = p[i]
        if one_l < w < one_u:
            bb.bit("1")
        elif zero_l < w < zero_u:
            bb.bit("0")
        elif sync_l < w < sync_u:
            bb.sync()
        elif w <= one_l:
            pass
        else:
            bb.row()
        if (i == n - 1 or g[i] > reset) and bb.rows:
            out.append(bb.take())
        elif gap_limit > 0 and g[i] > gap_limit and bb.rows and bb.rows[-1]:
            bb.row()
    return out


def slice_ppm(p, g, short, long, reset, gap_limit=0.0, sync=0.0, tolerance=0.0) -> list[list[str]]:
    out: list[list[str]] = []
    n = len(p)
    sync_l = sync_u = 0.0
    if tolerance > 0:
        zero_l, zero_u = short - tolerance, short + tolerance
        one_l, one_u = long - tolerance, long + tolerance
        if sync > 0:
            sync_l, sync_u = sync - tolerance, sync + tolerance
    else:
        zero_l, zero_u = 0.0, (short + long) / 2
        one_l, one_u = zero_u, (gap_limit or reset)
    bb = _BB()
    for i in range(n):
        w = g[i]
        if zero_l < w < zero_u:
            bb.bit("0")
        elif one_l < w < one_u:
            bb.bit("1")
        elif sync_l < w < sync_u:
            bb.sync()
        elif w < reset:
            bb.row()
        if (i == n - 1 or w >= reset) and bb.has_data():
            out.append(bb.take())
    return out


def slice_mc_zerobit(p, g, short, reset, tolerance=0.0) -> list[list[str]]:
    out: list[list[str]] = []
    n = len(p)
    bb = _BB()
    bb.bit("0")
    tsl = 0.0
    lim = short * 1.5
    for i in range(n):
        if tolerance > 0 and (p[i] < short - tolerance or p[i] > 2 * short + tolerance
                              or g[i] < short - tolerance or g[i] > 2 * short + tolerance):
            if lim < p[i] <= 2 * short + tolerance:
                bb.bit("1")
            bb.row()
            bb.bit("0")
            tsl = 0.0
        elif p[i] + tsl > lim:
            bb.bit("1")
            tsl = 0.0
        else:
            tsl += p[i]
        if (i == n - 1 or g[i] > reset) and bb.rows:
            out.append(bb.take())
            bb.bit("0")
            tsl = 0.0
        elif g[i] + tsl > lim:
            bb.bit("0")
            tsl = 0.0
        else:
            tsl += g[i]
    return out


def slice_dmc(p, g, short, long, reset, tolerance) -> list[list[str]]:
    """Differential Manchester: two short half-symbols are a 1, one long symbol is a 0."""
    out: list[list[str]] = []
    bb = _BB()
    w = [x for pair in zip(p, g) for x in pair]
    n = 0
    while n < len(w):
        if abs(w[n] - short) < tolerance:
            bb.bit("1")
            n += 1
            nxt = w[n] if n < len(w) else 0.0
            if abs(nxt - short) > tolerance:
                if nxt >= reset - tolerance:
                    n -= 1
                elif bb.rows and bb.rows[-1]:
                    bb.row()
        elif abs(w[n] - long) < tolerance:
            bb.bit("0")
        elif w[n] >= reset - tolerance and bb.rows:
            out.append(bb.take())
        n += 1
    return out


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------
@dataclass
class Device:
    name: str               # rtl_433 device name (what it decodes)
    modulation: str         # OOK_ or FSK_ + PCM, PWM, PPM, MC_ZEROBIT, DMC
    short: float
    long: float
    reset: float
    decode: Callable[[list[str]], list[dict]]
    gap: float = 0.0
    sync: float = 0.0
    tolerance: float = 0.0
    source: str = ""        # rtl_433 file it is based on
    kind: str = "weather"
    weak: bool = False      # few check bits: ignored when another decoder recognised the burst

    def slice(self, p, g) -> list[list[str]]:
        m = self.modulation.split("_", 1)[1]
        if m == "PCM":
            return slice_pcm(p, g, self.short, self.long, self.reset, self.gap, self.tolerance)
        if m == "PWM":
            return slice_pwm(p, g, self.short, self.long, self.reset, self.gap, self.sync, self.tolerance)
        if m == "PPM":
            return slice_ppm(p, g, self.short, self.long, self.reset, self.gap, self.sync, self.tolerance)
        if m == "MC_ZEROBIT":
            return slice_mc_zerobit(p, g, self.short, self.reset, self.tolerance)
        if m == "DMC":
            return slice_dmc(p, g, self.short, self.long, self.reset, self.tolerance)
        raise ValueError(self.modulation)

    @property
    def fsk(self) -> bool:
        return self.modulation.startswith("FSK")


def _f2c(f: float) -> float:
    return round((f - 32.0) / 1.8, 2)


def _ev(model, id_, channel, fields, raw: bytes, mic, kind="weather", **extra) -> dict:
    d = {"model": model, "id": id_, "channel": channel, "fields": {k: v for k, v in fields.items() if v is not None},
         "raw": raw.hex(), "mic": mic, "kind": kind}
    d.update(extra)
    return d


MPH = 1.609344
PSI = 6.894757


# ---- Acurite (acurite.c) ------------------------------------------------------
_ACU_CH = {0: "C", 1: "E", 2: "B", 3: "A"}
_ACU_5N1_DIR = [14, 11, 13, 12, 15, 10, 0, 9, 3, 6, 4, 5, 2, 7, 1, 8]
_ACU_TYPES = {0x01: 7, 0x04: 7, 0x05: 8, 0x06: 8, 0x07: 8, 0x25: 10, 0x26: 10, 0x27: 10,
              0x20: 8, 0x30: 8, 0x31: 8, 0x38: 8}


def _acurite_check(bb: bytes, nbytes: int, explen: int, check_chan: bool) -> bool:
    if nbytes < 6 or nbytes < explen:
        return False
    if sum(bb[:explen - 1]) & 0xFF != bb[explen - 1]:
        return False
    if parity_bytes(bb[2:explen - 1]):
        return False
    if check_chan and _ACU_CH[bb[0] >> 6] == "E":
        return False
    return True


def decode_acurite_txr(rows: list[str]) -> list[dict]:
    out = []
    for r in rows:
        r = invert(r)
        nbytes = len(r) // 8
        if nbytes < 6 or nbytes > 10:
            continue
        bb = to_bytes(r, 0, nbytes * 8)
        if bb[0] == 0 and bb[1] == 0 and bb[2] == 0 and bb[-1] == 0:
            continue
        mt = bb[2] & 0x3F
        if mt not in _ACU_TYPES:
            continue
        explen = _ACU_TYPES[mt]
        ch = _ACU_CH[bb[0] >> 6]
        batt = 1 if bb[2] & 0x40 else 0
        if mt == 0x20:          # 3n1: checksum only
            if nbytes < 8 or sum(bb[:7]) & 0xFF != bb[7] or ch == "E":
                continue
        elif not _acurite_check(bb, nbytes, explen, mt != 0x30):
            continue
        raw = bb[:explen]
        if mt == 0x04:          # 592TXR tower
            sid = ((bb[0] & 0x3F) << 8) | bb[1]
            hum = bb[3] & 0x7F
            if hum > 100 and hum != 127:
                continue
            t = (((bb[4] & 0x7F) << 7) | (bb[5] & 0x7F)) - 1000
            tc = t * 0.1
            if tc < -40 or tc > 70:
                continue
            out.append(_ev("Acurite-Tower", sid, ch, {"temperature_C": round(tc, 1),
                           "humidity": hum if hum != 127 else None, "battery_ok": batt}, raw, "CHECKSUM"))
        elif mt == 0x01:        # 1190/1192 leak
            sid = ((bb[0] & 0x3F) << 8) | bb[1]
            out.append(_ev("Acurite-Leak", sid, ch, {"leak_detected": (bb[3] >> 4) & 1, "battery_ok": batt},
                           raw, "CHECKSUM", kind="security"))
        elif mt in (0x31, 0x38):  # 5n1
            sid = ((bb[0] & 0x0F) << 8) | bb[1]
            ws = ((bb[3] & 0x1F) << 3) | ((bb[4] & 0x70) >> 4)
            kph = ws * 0.8278 + 1.0 if ws > 0 else 0.0
            f = {"wind_avg_km_h": round(kph, 1), "battery_ok": batt}
            if mt == 0x31:
                f["wind_dir_deg"] = _ACU_5N1_DIR[bb[4] & 0x0F] * 22.5
                f["rain_mm"] = round((((bb[5] & 0x7F) << 7) | (bb[6] & 0x7F)) * 0.254, 2)
            else:
                tf = ((((bb[4] & 0x0F) << 7) | (bb[5] & 0x7F)) - 400) * 0.1
                hum = bb[6] & 0x7F
                if tf < -40 or tf > 158 or hum > 100:
                    continue
                f["temperature_C"] = _f2c(tf)
                f["humidity"] = hum
            out.append(_ev("Acurite-5n1", sid, ch, f, raw, "CHECKSUM", message_type=mt))
        elif mt == 0x20:        # 3n1
            sid = ((bb[0] & 0x3F) << 8) | bb[1]
            hum = bb[3] & 0x7F
            tf = ((((bb[4] & 0x1F) << 7) | (bb[5] & 0x7F)) - 1480) * 0.1
            if hum > 100 or tf < -40 or tf > 158:
                continue
            out.append(_ev("Acurite-3n1", sid, ch, {"temperature_C": _f2c(tf), "humidity": hum,
                           "wind_avg_km_h": round((bb[6] & 0x7F) * MPH, 1), "battery_ok": batt}, raw, "CHECKSUM"))
        elif mt == 0x30:        # 899 rain
            sid = ((bb[0] & 0x3F) << 8) | bb[1]
            rc = ((bb[5] & 0x7F) << 7) | (bb[6] & 0x7F)
            out.append(_ev("Acurite-Rain899", sid, bb[0] >> 6, {"rain_mm": round(rc * 0.254, 2), "battery_ok": batt},
                           raw, "CHECKSUM"))
        else:                   # Atlas
            sid = ((bb[0] & 0x03) << 8) | bb[1]
            mph = ((bb[3] & 0x7F) << 1) | ((bb[4] & 0x40) >> 6)
            if mph > 200:
                continue
            f = {"wind_avg_km_h": round(mph * MPH, 1), "battery_ok": batt}
            if mt in (0x05, 0x25):
                tf = ((((bb[4] & 0x0F) << 7) | (bb[5] & 0x7F)) - 400) * 0.1
                hum = bb[6] & 0x7F
                if tf < -40 or tf > 158 or hum > 100:
                    continue
                f["temperature_C"] = _f2c(tf)
                f["humidity"] = hum
            if mt in (0x06, 0x26):
                wd = ((bb[4] & 0x1F) << 5) | ((bb[5] & 0x7C) >> 2)
                if wd > 360:
                    continue
                f["wind_dir_deg"] = wd
                f["rain_mm"] = round((((bb[5] & 0x03) << 7) | (bb[6] & 0x7F)) * 0.254, 2)
            if mt in (0x07, 0x27):
                lux = ((bb[5] & 0x7F) << 7) | (bb[6] & 0x7F)
                if lux > 12000:
                    continue
                f["uvi"] = bb[4] & 0x0F
                f["light_lux"] = lux * 10
            if mt >= 0x25:
                f["strike_count"] = ((bb[7] & 0x7F) << 2) | ((bb[8] & 0x60) >> 5)
                f["strike_distance"] = bb[8] & 0x1F
            out.append(_ev("Acurite-Atlas", sid, ch, f, raw, "CHECKSUM", message_type=mt))
    return out


def decode_acurite_606(rows: list[str]) -> list[dict]:
    r = find_repeated_row(rows, 3, 32)
    if r < 0 or len(rows[r]) > 33:
        return []
    b = to_bytes(rows[r], 0, 32)
    if b[0] == 0 and b[1] == 0 and b[2] == 0 and b[3] == 0:
        return []
    if lfsr_digest8(b[:3], 0x98, 0xF1) != b[3]:
        return []
    raw = ((b[1] << 12) | (b[2] << 4)) & 0xFFFF
    if raw & 0x8000:
        raw -= 0x10000
    tc = (raw >> 4) * 0.1
    return [_ev("Acurite-606TX", b[0], ((b[1] & 0x30) >> 4) + 1,
                {"temperature_C": round(tc, 1), "battery_ok": b[1] >> 7, "button": (b[1] & 0x40) >> 6}, b, "CHECKSUM")]


# ---- Ambient Weather F007TH (ambient_weather.c) ----------------------------------
def decode_f007th(rows: list[str]) -> list[dict]:
    pats = (hex_bits("0145", 12), hex_bits("fd45", 12))
    for row in rows:
        for pat in pats:
            pos = 0
            while True:
                pos = search(row, pat, pos)
                if pos + 8 + 48 > len(row):
                    break
                b = to_bytes(row, pos + 8, 48)
                if lfsr_digest8(b[:5], 0x98, 0x3E) ^ 0x64 == b[5]:
                    hum = b[4]
                    tf = ((((b[2] & 0x0F) << 8) | b[3]) - 400) * 0.1
                    if hum <= 100 and -40 <= tf < 344:
                        return [_ev("Ambientweather-F007TH", b[1], ((b[2] & 0x70) >> 4) + 1,
                                    {"temperature_C": _f2c(tf), "humidity": hum,
                                     "battery_ok": 0 if b[2] & 0x80 else 1}, b, "CRC")]
                pos += 16 if pat == pats[0] else 15
    return []


# ---- LaCrosse TX141 family (lacrosse_tx141x.c) -----------------------------------
def decode_tx141(rows: list[str]) -> list[dict]:
    rows = [invert(r) for r in rows]
    r = find_repeated_row(rows, 5 if len(rows) > 5 else 3, 32)
    if r < 0:
        r = find_repeated_row(rows, 2, 64)
    if r < 0 and len(rows) <= 4:
        for i, row in enumerate(rows):
            if len(row) in (40, 41):
                b = to_bytes(row, 0, 40)
                if lfsr_digest8_reflect(b[:4], 0x31, 0xF4) == b[4]:
                    r = i
                    break
    if r < 0:
        return []
    row = rows[r]
    nb = len(row)
    if nb >= 64:
        b = to_bytes(row, 0, 64)
        if b[0] >> 3 != 0x01 or crc8(b, 0x31, 0x00):
            return []
        sid = ((b[0] & 0x07) << 16) | (b[1] << 8) | b[2]
        typ = b[3] & 0x0F
        t12 = (b[4] << 4) | (b[5] >> 4)
        h12 = ((b[5] & 0x0F) << 8) | b[6]
        f = {"battery_ok": 0 if b[3] >> 7 else 1}
        if typ == 1:
            f.update(temperature_C=round((t12 - 500) * 0.1, 2), humidity=h12)
        elif typ == 2:
            f.update(wind_avg_km_h=round(t12 * 0.1, 1), wind_dir_deg=h12)
        else:
            return []
        return [_ev("LaCrosse-TX141W", sid, (b[3] & 0x30) >> 4, f, b, "CRC")]
    if nb > 41 or nb < 32:
        return []
    if nb >= 41 and len(rows) > 12:
        return []
    b = to_bytes(row, 0, 40)
    if nb >= 40:
        dev = "TH"
    elif nb >= 37:
        dev = "Bv2"
    elif nb == 32:
        dev = "B"
    else:
        dev = "Bv3"
    sid = b[0]
    batt_low = (b[1] >> 7) if dev == "TH" else (0 if b[1] >> 7 else 1)
    ch = (b[1] & 0x30) >> 4
    tc = ((((b[1] & 0x0F) << 8) | b[2]) - 500) * 0.1
    hum = b[3] if dev == "TH" else 0
    if sid == 0 or (dev == "TH" and (hum == 0 or hum > 100)) or tc < -40 or tc > 140:
        return []
    f = {"temperature_C": round(tc, 2), "battery_ok": 0 if batt_low else 1}
    if dev == "TH":
        if lfsr_digest8_reflect(b[:4], 0x31, 0xF4) != b[4]:
            return []
        f["humidity"] = hum
        return [_ev("LaCrosse-TX141THBv2", sid, ch, f, b, "CRC")]
    # temperature-only variants have no checksum: rtl_433 relies on repeats (found above)
    model = {"B": "LaCrosse-TX141B", "Bv2": "LaCrosse-TX141Bv2", "Bv3": "LaCrosse-TX141Bv3"}[dev]
    return [_ev(model, sid, None if dev == "B" else ch, f, to_bytes(row, 0, nb), "REPEATS")]


# ---- LaCrosse BreezePro LTV-WSDTH01 (lacrosse_breezepro.c), 915 MHz FSK ----------
def decode_breezepro(rows: list[str]) -> list[dict]:
    if not rows or len(rows[0]) < 264:
        return []
    row = rows[0]
    off = search(row, hex_bits("d2aa2dd4"))
    if off >= len(row):
        return []
    b = to_bytes(row, off + 32, 88)
    if crc8(b, 0x31, 0x00):
        return []
    tc = ((b[4] << 4 | (b[5] & 0xF0) >> 4) - 400) * 0.1
    hum = ((b[5] & 0x0F) << 8) | b[6]
    kmh = (b[7] << 4 | (b[8] & 0xF0) >> 4) * 0.1
    wd = ((b[8] & 0x0F) << 8) | b[9]
    if hum > 100 or tc < -40 or tc > 70 or wd > 360 or kmh > 200:
        return []
    sid = (b[0] << 16) | (b[1] << 8) | b[2]
    return [_ev("LaCrosse-BreezePro", sid, None,
                {"temperature_C": round(tc, 1), "humidity": hum, "wind_avg_km_h": round(kmh, 1), "wind_dir_deg": wd,
                 "sequence_num": (b[3] & 0x0E) >> 1}, b, "CRC")]


# ---- inFactory / Nexus / Prologue (infactory.c, nexus.c, prologue.c) ----------------
def decode_infactory(rows: list[str]) -> list[dict]:
    if not rows or len(rows[0]) not in (40, 41, 42):
        return []
    b = to_bytes(rows[0], 0, 40)
    ch = b[4] & 0x03
    if not ch:
        return []
    m = bytearray(b)
    m[1] = (m[1] & 0x0F) | (m[4] & 0x0F) << 4
    c = crc4(m[:4], 0x13, 0) ^ (m[4] >> 4)
    if c != b[1] >> 4:
        return []
    hum_hi, hum_lo = b[3] & 0x0F, b[4] >> 4
    hum = hum_hi * 10 + hum_lo
    tf = (((b[2] << 4) | (b[3] >> 4)) - 900) * 0.1
    if hum_lo > 9 or hum < 10 or hum > 100 or tf < -40 or tf > 158:
        return []
    return [_ev("inFactory-TH", b[0], ch, {"temperature_C": _f2c(tf), "humidity": hum,
                "battery_ok": 0 if (b[1] >> 2) & 1 else 1, "button": (b[1] >> 3) & 1}, b, "CRC")]


def decode_nexus(rows: list[str]) -> list[dict]:
    r = find_repeated_row(rows, 3, 36)
    if r < 0 or len(rows[r]) > 37:
        return []
    b = to_bytes(rows[r], 0, 40)
    if (b[3] & 0xF0) != 0xF0:
        return []
    if (b[0] == 0 and b[2] == 0 and b[3] == 0) or (b[0] == 0xFF and b[2] == 0xFF and b[3] == 0xFF):
        return []
    if (b[1] & 0x30) == 0x30:
        return []
    ci = bytes([b[0], b[1], b[2], b[3] & 0xF0, ((b[3] & 0x0F) << 4 | (b[4] & 0xF0) >> 4) & 0xFF])
    if crc8(ci, 0x31, 0x6C) == 0:
        return []                      # a Rubicson/Solight packet, not Nexus
    raw = ((b[1] << 12) | (b[2] << 4)) & 0xFFFF
    if raw & 0x8000:
        raw -= 0x10000
    tc = (raw >> 4) * 0.1
    hum = ((b[3] & 0x0F) << 4) | (b[4] >> 4)
    if hum != 0 and hum > 100:
        return []
    f = {"temperature_C": round(tc, 2), "battery_ok": 1 if b[1] & 0x80 else 0}
    if hum:
        f["humidity"] = hum
    return [_ev("Nexus-TH" if hum else "Nexus-T", b[0], ((b[1] & 0x30) >> 4) + 1, f, to_bytes(rows[r], 0, 36),
                "REPEATS")]


def decode_prologue(rows: list[str]) -> list[dict]:
    if rows and 0 < len(rows[0]) <= 8:
        return []
    r = find_repeated_row(rows, 4, 36)
    if r < 0 or len(rows[r]) > 37:
        return []
    b = to_bytes(rows[r], 0, 40)
    if (b[0] & 0xF0) not in (0x90, 0x50):
        return []
    raw = ((b[2] << 8) | (b[3] & 0xF0))
    if raw & 0x8000:
        raw -= 0x10000
    tc = (raw >> 4) * 0.1
    hum = ((b[3] & 0x0F) << 4) | (b[4] >> 4)
    f = {"temperature_C": round(tc, 2), "battery_ok": 1 if b[1] & 0x08 else 0, "button": (b[1] & 0x04) >> 2}
    if hum != 0xCC:
        f["humidity"] = hum
    return [_ev("Prologue-TH", ((b[0] & 0x0F) << 4) | (b[1] >> 4), (b[1] & 0x03) + 1, f, to_bytes(rows[r], 0, 36),
                "REPEATS", subtype=b[0] >> 4)]


# ---- Oregon Scientific v2.1 / v3 (oregon_scientific.c) -----------------------------
def _os_checksum_ok(msg: bytes, idx: int) -> bool:
    s = 0
    for i in range(0, idx - 1, 2):
        v = msg[i >> 1]
        s += (v >> 4) + (v & 0x0F)
    if idx & 1:
        s += msg[idx >> 1] >> 4
        chk = (msg[idx >> 1] & 0x0F) | (msg[(idx + 1) >> 1] & 0xF0)
    else:
        chk = (msg[idx >> 1] >> 4) | ((msg[idx >> 1] & 0x0F) << 4)
    return (s & 0xFF) == chk


def _os_temp(m: bytes) -> float:
    t = ((m[5] >> 4) * 100 + (m[4] & 0x0F) * 10 + ((m[4] >> 4) & 0x0F)) / 10.0
    t += (m[5] & 0x07) * 100.0
    return -t if m[5] & 0x08 else t


def _os_hum(m: bytes) -> int:
    return (m[6] & 0x0F) * 10 + (m[6] >> 4)


def _bcd_ok(*nibbles) -> bool:
    return all(n <= 9 for n in nibbles)


def _os_v21(row: str) -> list[dict]:
    if len(row) < 56:
        return []
    b = to_bytes(row, 0, 56)
    if not ((b[1] == 0x55 and b[2] == 0x55) or (b[1] == 0xAA and b[2] == 0xAA)):
        return []
    test = (b[3] << 24) | (b[4] << 16) | (b[5] << 8) | b[6]
    data = None
    for k in range(8):
        mask = (0xFFFF0000 >> k) & 0xFFFFFFFF
        if (test & mask) not in ((0x55990000 >> k), (0xAA990000 >> k)):
            continue
        bits, _ = manchester(row, k + 40, 173)
        data = bits
        break
    if data is None:
        return []
    nbits = len(data)
    msg = reflect_nibbles(to_bytes(data, 0, max(8 * ((nbits + 7) // 8), 8 * 22)))
    sid = (msg[0] << 8) | msg[1]
    ch = (msg[2] >> 4) & 0x0F
    dev = (msg[2] & 0x0F) | (msg[3] & 0xF0)
    batt = 0 if (msg[3] >> 2) & 1 else 1
    raw = msg[:(nbits + 7) // 8]

    def ok(bits_expected, idx):
        return nbits == bits_expected and _os_checksum_ok(msg, idx)

    def ev(model, f):
        f["battery_ok"] = batt
        return [_ev(model, dev, ch, f, raw, "CHECKSUM")]

    if sid in (0x1D20, 0x1D30):
        if not (ok(68, 15) or ok(76, 15)):
            return []
        model = "Oregon-THGR968" if sid == 0x1D30 else ("Oregon-THGR122N" if nbits == 76 else "Oregon-THGR228N")
        return ev(model, {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg)})
    if sid == 0x3D00 and ok(94, 17):
        quad = (msg[4] & 0x0F) * 10 + ((msg[4] >> 4) & 0x0F) + ((msg[5] >> 4) & 0x0F) * 100
        avg = ((msg[7] >> 4) & 0x0F) / 10 + (msg[7] & 0x0F) + ((msg[8] >> 4) & 0x0F) / 10
        gust = (msg[5] & 0x0F) / 10 + ((msg[6] >> 4) & 0x0F) + (msg[6] & 0x0F) / 10
        return ev("Oregon-WGR968", {"wind_avg_km_h": round(avg * 3.6, 1), "wind_max_km_h": round(gust * 3.6, 1),
                                    "wind_dir_deg": quad})
    if sid == 0x5D60 and ok(92, 19):
        return ev("Oregon-BHTR968", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg),
                                     "pressure_hPa": ((msg[7] & 0x0F) | (msg[8] & 0xF0)) + 856})
    if sid == 0x5D50 and ok(84, 19):
        return ev("Oregon-BTHR918", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg),
                                     "pressure_hPa": ((msg[7] & 0x0F) | (msg[8] & 0xF0)) + 795})
    if sid == 0x2D10 and ok(80, 16):
        rate = ((msg[4] & 0x0F) * 100 + (msg[4] >> 4) * 10 + ((msg[5] >> 4) & 0x0F)) / 10
        total = ((msg[7] & 0xF) * 10000 + (msg[7] >> 4) * 1000 + (msg[6] & 0xF) * 100 + (msg[6] >> 4) * 10
                 + (msg[5] & 0xF)) / 10
        return ev("Oregon-RGR968", {"rain_rate_mm_h": rate, "rain_mm": total})
    if sid in (0xEC40, 0xEC41) and nbits == 76 and ok(76, 12):
        return ev("Oregon-THR228N" if sid == 0xEC40 else "Oregon-AWR129", {"temperature_C": _os_temp(msg)})
    if sid == 0xEC40 and nbits == 64 and ok(64, 12):
        if not _bcd_ok(msg[5] >> 4, msg[4] & 0x0F, msg[4] >> 4):
            return []
        t = _os_temp(msg)
        if t > 70 or t < -50:
            return []
        return ev("Oregon-THN132N", {"temperature_C": t})
    if (sid & 0x0FFF) == 0x0CC3 and nbits == 80 and ok(80, 15):
        return ev("Oregon-RTGN129", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg)})
    if sid in (0xDCC3, 0xCCC3, 0xBCC3, 0xACC3, 0x9CC3) and ok(173, 15):
        return ev("Oregon-RTGR328N", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg)})
    if (sid & 0x0FFF) == 0x0CC3 and nbits == 76 and ok(76, 15):
        return ev("Oregon-RTGN318", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg)})
    if (sid == 0xCC43 or (sid & 0x0FFF) == 0x0CD3) and ok(68, 12):
        return ev("Oregon-THN129" if sid == 0xCC43 else "Oregon-RTHN129", {"temperature_C": _os_temp(msg)})
    if sid == 0x5D53 and ok(92, 19):
        p = ((msg[7] & 0x0F) | (msg[8] & 0xF0)) * 2 + (msg[8] & 0x01) + 600
        return ev("Oregon-BTHGN129", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg), "pressure_hPa": p})
    if sid == 0xCC23 and ok(173, 15):
        return ev("Oregon-THGR328N", {"temperature_C": _os_temp(msg), "humidity": _os_hum(msg)})
    return []


def _os_v3(row: str) -> list[dict]:
    if len(row) < 24:
        return []
    b = to_bytes(row, 0, 24)
    if not ((b[0] & 0xF) == 0x0F and b[1] == 0xFF and (b[2] & 0xC0) == 0xC0) and \
            not ((b[0] & 0xF) == 0 and b[1] == 0 and (b[2] & 0xC0) == 0):
        return []
    pos = search(row, hex_bits("0005")) + 16
    alt = search(row, hex_bits("fff5")) + 16
    if len(row) - pos >= 56:
        start = pos
    elif len(row) - alt >= 56:
        start = alt
    else:
        return []
    mlen = len(row) - start
    if mlen > 44 * 8:
        return []
    msg = reflect_nibbles(to_bytes(row, start, max(mlen, 22 * 8)))
    sid = (msg[0] << 8) | msg[1]
    ch = (msg[2] >> 4) & 0x0F
    dev = (msg[2] & 0x0F) | (msg[3] & 0xF0)
    batt = 0 if (msg[3] >> 2) & 1 else 1
    raw = msg[:(mlen + 7) // 8]

    def ev(model, f, **kw):
        f["battery_ok"] = batt
        return [_ev(model, dev, ch, f, raw, "CHECKSUM", **kw)]

    if (sid & 0xF0FF) == 0xF024 or sid == 0xF8B4:
        if not _os_checksum_ok(msg, 15):
            return []
        if not _bcd_ok(msg[5] >> 4, msg[4] & 0xF, msg[4] >> 4, msg[6] & 0xF, msg[6] >> 4):
            return []
        t = _os_temp(msg)
        if t > 70 or t < -50:
            return []
        return ev("Oregon-THGR810", {"temperature_C": t, "humidity": _os_hum(msg)})
    if sid == 0xC844 and _os_checksum_ok(msg, 12):
        return ev("Oregon-THN802", {"temperature_C": _os_temp(msg)})
    if sid == 0xD874 and _os_checksum_ok(msg, 13):
        return ev("Oregon-UV800", {"uvi": (msg[4] & 0x0F) * 10 + (msg[4] >> 4)})
    if sid in (0x2914, 0x2D14) and _os_checksum_ok(msg, 18):
        nib = [msg[k] >> 4 for k in range(4, 9)] + [msg[k] & 0xF for k in range(4, 9)]
        if sid == 0x2914 and not _bcd_ok(*nib):
            return []
        rate = ((msg[5] & 0x0F) * 1000 + (msg[5] >> 4) * 100 + (msg[4] & 0x0F) * 10 + (msg[4] >> 4)) / 100.0
        total = ((msg[8] & 0x0F) * 100.0 + ((msg[8] >> 4) & 0x0F) * 10.0 + (msg[7] & 0x0F)
                 + ((msg[7] >> 4) & 0x0F) / 10.0 + (msg[6] & 0x0F) / 100.0 + ((msg[6] >> 4) & 0x0F) / 1000.0)
        return ev("Oregon-PCR800" if sid == 0x2914 else "Oregon-PCR800a",
                  {"rain_rate_mm_h": round(rate * 25.4, 2), "rain_mm": round(total * 25.4, 2)})
    if sid in (0x1984, 0x1994) and _os_checksum_ok(msg, 17):
        if not _bcd_ok(msg[5] & 0xF, msg[6] >> 4, msg[6] & 0xF, msg[7] >> 4, msg[7] & 0xF, msg[8] >> 4):
            return []
        gust = (msg[5] & 0x0F) / 10 + ((msg[6] >> 4) & 0x0F) + (msg[6] & 0x0F) * 10
        avg = ((msg[7] >> 4) & 0x0F) / 10 + (msg[7] & 0x0F) + ((msg[8] >> 4) & 0x0F) * 10
        if gust > 56 or avg > 56:
            return []
        return ev("Oregon-WGR800", {"wind_avg_km_h": round(avg * 3.6, 1), "wind_max_km_h": round(gust * 3.6, 1),
                                    "wind_dir_deg": ((msg[4] >> 4) & 0x0F) * 22.5})
    return []


def decode_oregon(rows: list[str]) -> list[dict]:
    for row in rows:
        out = _os_v21(row) or _os_v3(row)
        if out:
            return out
    return []


# ---- Fine Offset / Ecowitt / Ambient Weather FSK (fineoffset.c, ambientweather_wh31e.c) --
_FO_SYNC = hex_bits("aa2dd4")


def decode_fineoffset_wh25(rows: list[str]) -> list[dict]:
    """WH25/WH32/WH32B (T/H/P) and WH24/WH65/WS69 weather stations (fineoffset_WH25_callback)."""
    if not rows:
        return []
    row = rows[0]
    n = len(row)
    if n < 160:
        return []
    off = search(row, _FO_SYNC) + 24
    if off + 8 <= n and row[off:off + 8] == "00100100":     # family 0x24: WH24/WH65/WS69
        # cut a trailing low-tone run (and what follows it) off, then classify as rtl_433 does
        z = row.find("0" * 24, off + 17 * 8)
        return _fo_wh24(row if z < 0 else row[:z])
    if 190 <= n < 440:
        return []
    typ = 32 if (n < 190 or n > 510) else 25
    off = search(row, _FO_SYNC) + 24
    if off + 64 > n:
        return []
    b = to_bytes(row, off, 64)
    mt = b[0] & 0xF0
    if typ == 32 and mt == 0xD0:
        typ = 31
    elif mt != 0xE0:
        return []
    if (sum(b[:6]) & 0xFF) != b[6]:
        return []
    bs = xor_bytes(b[:6])
    bs = ((bs & 0x0F) << 4) | (bs >> 4)
    if typ == 25 and bs != b[7]:
        return []
    pr = (b[4] << 8) | b[5]
    f = {"temperature_C": round(((((b[1] & 0x03) << 8) | b[2]) - 400) * 0.1, 1), "humidity": b[3],
         "battery_ok": 0 if (b[1] & 0x08) else 1, "pressure_hPa": round(pr * 0.1, 1) if pr != 0xFFFF else None}
    model = {31: "Fineoffset-WH32", 32: "Fineoffset-WH32B", 25: "Fineoffset-WH25"}[typ]
    return [_ev(model, ((b[0] & 0x0F) << 4) | (b[1] >> 4), None, f, b, "CHECKSUM")]


def _fo_wh24(row: str) -> list[dict]:
    n = len(row)
    off = search(row, _FO_SYNC) + 24
    if off + 17 * 8 > n:
        return []
    # rtl_433 tells the models apart by preamble and postamble length; a long run of
    # the low tone after the packet is not postamble, so it is left out here
    post = len(row[off + 17 * 8:].rstrip("0"))
    typ = 24 if post < 8 and off < 61 else 65
    if off + 17 * 8 + post > 215:
        typ = 69
    b = to_bytes(row, off, 25 * 8)
    if b[0] != 0x24 or crc8(b[:16], 0x31, 0x00) != 0 or (sum(b[:16]) & 0xFF) != b[16]:
        return []
    wdir = b[2] | (b[3] & 0x80) << 1
    traw = (b[3] & 0x07) << 8 | b[4]
    hum = b[5]
    wraw = b[6] | (b[3] & 0x10) << 4
    wf, rf = (1.12, 0.3) if typ == 24 else (0.51, 0.254)
    graw = b[7]
    rain = (b[8] << 8 | b[9]) * rf
    uv = b[10] << 8 | b[11]
    light = b[12] << 16 | b[13] << 8 | b[14]
    uvi = 0
    for lim in (432, 851, 1210, 1570, 2017, 2450, 2761, 3100, 3512, 3918, 4277, 4650, 5029):
        if uv > lim:
            uvi += 1
    f = {"battery_ok": 0 if (b[3] & 0x08) else 1,
         "temperature_C": round((traw - 400) * 0.1, 1) if traw != 0x7FF else None,
         "humidity": hum if hum != 0xFF else None,
         "wind_dir_deg": wdir if wdir != 0x1FF else None,
         "wind_avg_km_h": round(wraw * 0.125 * wf * 3.6, 1) if wraw != 0x1FF else None,
         "wind_max_km_h": round(graw * wf * 3.6, 1) if graw != 0xFF else None,
         "rain_mm": round(rain, 1),
         "uv": uv if uv != 0xFFFF else None, "uvi": uvi if uv != 0xFFFF else None,
         "light_lux": round(light * 0.1, 1) if light != 0xFFFFFF else None}
    if typ == 69:
        pr = b[17] << 16 | b[18] << 8 | b[19]
        if crc8(b[:24], 0x31, 0) == 0 and (sum(b[:24]) & 0xFF) == b[24] and pr < 0x01FFFF:
            f["pressure_hPa"] = round(pr * 0.01, 2)
    model = {24: "Fineoffset-WH24", 65: "Fineoffset-WH65B", 69: "Fineoffset-WS69"}[typ]
    return [_ev(model, b[1], None, f, b[:17 if typ != 69 else 25], "CRC")]


def decode_wh31e(rows: list[str]) -> list[dict]:
    out = []
    for row in rows:
        pos = search(row, _FO_SYNC)
        if pos >= len(row):
            continue
        b = to_bytes(row, pos + 24, 18 * 8)
        t = b[0]
        if t in (0x30, 0x37):
            if crc8(b[:6], 0x31, 0) or ((sum(b[:6]) - b[6]) & 0xFF):
                continue
            tc = ((((b[2] & 0x03) << 8) | b[3]) - 400) * 0.1
            out.append(_ev("AmbientWeather-WH31E" if t == 0x30 else "AmbientWeather-WH31B", b[1],
                           ((b[2] & 0x70) >> 4) + 1, {"temperature_C": round(tc, 1), "humidity": b[4],
                                                      "battery_ok": 0 if (b[2] & 0x04) else 1}, b[:7], "CRC"))
        elif t == 0x40:
            if crc8(b[:8], 0x31, 0) or ((sum(b[:8]) - b[8]) & 0xFF):
                continue
            bv = b[4] & 0x1F
            out.append(_ev("EcoWitt-WH40", ((b[1] & 0x0F) << 16) | (b[2] << 8) | b[3], None,
                           {"rain_mm": round(((b[5] << 8) | b[6]) * 0.1, 1),
                            "battery_V": round(bv * 0.1, 1) if bv else None}, b[:9], "CRC"))
        elif t == 0x20:
            if crc8(b[:9], 0x31, 0) or ((sum(b[:9]) - b[9]) & 0xFF):
                continue
            out.append(_ev("EcoWitt-WN20", (b[2] << 8) | b[3], None,
                           {"rain_mm": round(((b[5] << 8) | b[6]) * 0.1, 1), "battery_V": round(b[4] * 0.02, 2)},
                           b[:10], "CRC"))
    return out


# ---- TPMS ------------------------------------------------------------------------
def decode_schrader(rows: list[str]) -> list[dict]:
    if not rows or len(rows[0]) != 68:
        return []
    b = to_bytes(rows[0], 4, 64)
    if b[7] != crc8(b[:7], 0x07, 0xF0):
        return []
    sid = (b[1] & 0x0F) << 24 | b[2] << 16 | b[3] << 8 | b[4]
    return [_ev("Schrader", f"{sid:07X}", None, {"pressure_kPa": round(b[5] * 2.5, 1), "temperature_C": b[6] - 50,
                "flags": f"{(b[0] & 0x0F) << 4 | b[1] >> 4:02x}"}, b, "CRC", kind="tpms")]


def decode_schrader_eg53ma4(rows: list[str]) -> list[dict]:
    if not rows or len(rows[0]) != 120:
        return []
    b = to_bytes(rows[0], 40, 80)
    if not b[1] and not b[2] and not b[4] and not b[5] and not b[7] and not b[8]:
        return []
    if sum(b[:9]) & 0xFF != b[9]:
        return []
    sid = (b[4] << 16) | (b[5] << 8) | b[6]
    return [_ev("Schrader-EG53MA4", f"{sid:06X}", None, {"pressure_kPa": round(b[7] * 2.5, 1),
                "temperature_C": _f2c(b[8]), "flags": b[:4].hex()}, b, "CHECKSUM", kind="tpms")]


def decode_schrader_smd3ma4(rows: list[str]) -> list[dict]:
    if not rows:
        return []
    row = rows[0]
    if not (18 + 76 <= len(row) < 36 + 76 + 8):
        return []
    pos = search(row, hex_bits("555e")) + 14
    if pos + 76 > len(row):
        return []
    bits, end = manchester(row, pos, 38)
    if end != pos + 76:
        return []
    bits = invert(bits)
    b = to_bytes(bits, 0, 40)
    if not b[0] and not b[1] and not b[2] and not b[3]:
        return []
    s = sum(((x >> k) & 3) for x in b for k in (0, 2, 4, 6))
    if (s & 3) != 1:
        return []
    flags = (b[0] & 0x70) >> 4
    sid = ((b[0] & 0x0F) << 20) | (b[1] << 12) | (b[2] << 4) | (b[3] >> 4)
    pr = ((b[3] & 0x0F) << 4) | (b[4] >> 4)
    # rtl_433 reports this wire format twice (SMD3MA4 at PSI*5, NIS315G3 at PSI*4); we use SMD3MA4's scale
    return [_ev("Schrader-SMD3MA4", f"{sid:06X}", None, {"pressure_kPa": round(pr * 0.2 * PSI, 1), "flags": flags},
                b, "PARITY", kind="tpms")]


def decode_gm_aftermarket(rows: list[str]) -> list[dict]:
    if len(rows) != 1 or len(rows[0]) != 130:
        return []
    b = to_bytes(rows[0], 0, 136)
    if any(b[:6]):
        return []
    s = sum(b[6:15]) & 0xFF
    if s != b[15] or (not any(b[6:15]) and b[15] == 0):
        return []
    sid = (b[8] << 32) | (b[9] << 24) | (b[10] << 16) | (b[11] << 8) | b[12]
    flags = (b[6] << 8) | b[7]
    return [_ev("GM-Aftermarket", f"{sid:010x}", None, {"pressure_kPa": round(b[13] * 2.75, 1),
                "temperature_C": b[14] - 60, "battery_ok": 0 if (flags >> 5) & 1 else 1,
                "learn_mode": int(((flags >> 8) & 1) == 0 and (flags & 3) == 0)}, b[6:16], "CHECKSUM", kind="tpms")]


def decode_toyota(rows: list[str]) -> list[dict]:
    if not rows:
        return []
    row = rows[0]
    pat = hex_bits("a9e0", 12)
    pos = 0
    while True:
        pos = search(row, pat, pos)
        if pos + 156 > len(row):
            break
        bits, end = diff_manchester(row, pos + 11, 80)
        if end - (pos + 11) >= 144:
            b = to_bytes(bits, 0, 72)
            if crc8(b[:8], 0x07, 0x80) == b[8]:
                p1 = (b[4] & 0x7F) << 1 | b[5] >> 7
                temp = (b[5] & 0x7F) << 1 | b[6] >> 7
                if p1 == b[7] ^ 0xFF:
                    sid = b[0] << 24 | b[1] << 16 | b[2] << 8 | b[3]
                    return [_ev("Toyota", f"{sid:08x}", None, {"pressure_kPa": round((p1 * 0.25 - 7.0) * PSI, 1),
                                "temperature_C": temp - 40, "status": (b[4] & 0x80) | (b[6] & 0x7F)}, b, "CRC",
                                kind="tpms")]
        pos += 2
    return []


def decode_pmv107j(rows: list[str]) -> list[dict]:
    if not rows:
        return []
    row = rows[0]
    pat = "111110"
    pos = 0
    while True:
        pos = search(row, pat, pos)
        if pos + 134 > len(row):
            break
        bits, end = diff_manchester(row, pos + 6, 70)
        if end - (pos + 6) >= 134:
            b = bytes([int(bits[:2].ljust(2, "0"), 2)]) + to_bytes(bits, 2, 64)
            if crc8(b[:8], 0x13, 0x00) == b[8] and b[5] == b[6] ^ 0xFF:
                sid = (b[0] << 26 | b[1] << 18 | b[2] << 10 | b[3] << 2 | b[4] >> 6) & 0xFFFFFFFF
                return [_ev("PMV-107J", f"{sid:08x}", None, {"pressure_kPa": round((b[5] - 40.0) * 2.48, 1),
                            "temperature_C": b[7] - 40, "battery_ok": 0 if (b[4] & 0x20) else 1,
                            "status": b[4] & 0x3F}, b, "CRC", kind="tpms")]
        pos += 2
    return []


def decode_ford(rows: list[str]) -> list[dict]:
    pat = hex_bits("aaa9")
    for row in rows:
        row = invert(row)
        pos = 0
        while True:
            pos = search(row, pat, pos)
            if pos + 144 > len(row):
                break
            bits, _ = manchester(row, pos + 16, 160)
            if len(bits) >= 64:
                b = to_bytes(bits, 0, 64)
                if sum(b[:7]) & 0xFF == b[7]:
                    unknown = {0x8: 0, 0x4: 0, 0x44: 0}.get(b[6] & 0x4C, b[6] & 0x4C) | (b[6] & 0x90)
                    if unknown == 0:
                        sid = b[0] << 24 | b[1] << 16 | b[2] << 8 | b[3]
                        psi = ((b[6] & 0x20) << 3 | b[4]) * 0.25
                        f = {"pressure_kPa": round(psi * PSI, 1),
                             "temperature_C": (b[5] & 0x7F) - 56 if not b[5] & 0x80 else None,
                             "moving": int(b[6] & 0x4C == 0x44), "learn": int(b[6] & 0x4C == 0x8)}
                        return [_ev("Ford", f"{sid:08x}", None, f, b, "CHECKSUM", kind="tpms")]
            pos += 15
    return []


def decode_hyundai_vdo(rows: list[str]) -> list[dict]:
    if not rows:
        return []
    row = invert(rows[0])
    pat = hex_bits("aaaaaaa9")
    pos = 0
    while True:
        pos = search(row, pat, pos)
        if pos + 80 > len(row):
            break
        bits, _ = manchester(row, pos + 32, 80)
        if len(bits) >= 80:
            b = to_bytes(bits, 0, 80)
            if crc8(b[:9], 0x07, 0xAA) == b[9]:
                sid = b[1] << 24 | b[2] << 16 | b[3] << 8 | b[4]
                return [_ev("Hyundai-VDO", f"{sid:08x}", None, {"pressure_kPa": round(b[6] * 1.375, 1),
                            "temperature_C": b[7] - 50, "state": b[0], "repeat": b[5] & 0x0F}, b, "CRC",
                            kind="tpms")]
        pos += 2
    return []


def decode_elantra2012(rows: list[str]) -> list[dict]:
    pat = hex_bits("7155")
    for row in rows:
        pos = 0
        while True:
            pos = search(row, pat, pos)
            if pos + 128 > len(row):
                break
            bits, _ = manchester(row, pos + 16, 64)
            if len(bits) >= 64:
                b = to_bytes(bits, 0, 64)
                if crc8(b, 0x07, 0x00) == 0:
                    sid = b[2] << 24 | b[3] << 16 | b[4] << 8 | b[5]
                    return [_ev("Elantra2012", f"{sid:08x}", None, {"pressure_kPa": b[0] + 60,
                                "temperature_C": b[1] - 50, "battery_ok": 0 if (b[6] & 2) else 1,
                                "triggered": b[6] & 1}, b, "CRC", kind="tpms")]
            pos += 15
    return []


# ---- security / remotes / meters ---------------------------------------------------
def decode_honeywell(rows: list[str]) -> list[dict]:
    if len(rows) != 1 or len(rows[0]) < 120:
        return []
    row = rows[0]
    pat = hex_bits("555556")
    pos = 0
    while True:
        pos = search(row, pat, pos)
        if pos + 24 >= len(row):
            return []
        bits, _ = manchester(row, pos + 24, 96)
        pos += 1
        if len(bits) < 48:
            continue
        b = to_bytes(bits, 0, 80)
        ch = b[0] >> 4
        dev = ((b[0] & 0xF) << 16) | (b[1] << 8) | b[2]
        crc = (b[4] << 8) | b[5]
        if dev == 0 and crc == 0:
            continue
        poly = 0x8050 if ch in (0x2, 0x4, 0x9, 0xA, 0xC) else 0x8005
        if crc16(b[:4], poly, 0) != crc:
            continue
        e = b[3]
        return [_ev("Honeywell-Security", dev, ch, {"contact_open": (e >> 7) & 1, "tamper": (e >> 6) & 1,
                    "reed_open": (e >> 5) & 1, "alarm": (e >> 4) & 1, "battery_ok": 0 if (e >> 3) & 1 else 1,
                    "heartbeat": (e >> 2) & 1, "event": f"{e:02x}"}, b[:6], "CRC", kind="security")]


def decode_ert_scm(rows: list[str]) -> list[dict]:
    if not rows or len(rows[0]) != 96:
        return []
    b = to_bytes(rows[0], 0, 96)
    if not b[0] and not b[1] and not b[2] and not b[3]:
        return []
    if crc16(b[2:12], 0x6F63, 0):
        return []
    eid = ((b[2] & 0x06) << 23) | (b[7] << 16) | (b[8] << 8) | b[9]
    return [_ev("ERT-SCM", eid, None, {"consumption_data": (b[4] << 16) | (b[5] << 8) | b[6], "ert_type": (b[3] >> 2) & 0x0F,
                "physical_tamper": (b[3] & 0xC0) >> 6, "encoder_tamper": b[3] & 0x03}, b, "CRC", kind="meter")]


# ---------------------------------------------------------------------------
# device table (order matters a little: checksummed protocols first)
# ---------------------------------------------------------------------------
DEVICES: list[Device] = [
    Device("Acurite 592TXR/5n1/3n1/Atlas/899/1190", "OOK_PWM", 220, 408, 4000, decode_acurite_txr,
           gap=500, sync=620, source="acurite.c"),
    Device("Acurite 606TX", "OOK_PPM", 2000, 4000, 10000, decode_acurite_606, gap=7000, source="acurite.c"),
    Device("Ambient Weather F007TH", "OOK_MC_ZEROBIT", 500, 0, 2400, decode_f007th, source="ambient_weather.c"),
    Device("LaCrosse TX141 family", "OOK_PWM", 208, 417, 1700, decode_tx141, gap=625, sync=833,
           source="lacrosse_tx141x.c"),
    Device("Oregon Scientific v2.1/v3", "OOK_MC_ZEROBIT", 440, 0, 2400, decode_oregon, source="oregon_scientific.c"),
    Device("inFactory/nor-tec/FreeTec NC-3982", "OOK_PPM", 2000, 4000, 5000, decode_infactory, sync=500,
           tolerance=750, source="infactory.c"),
    Device("Nexus/FreeTec NC-7345/TFA 30.3209", "OOK_PPM", 1000, 2000, 5000, decode_nexus, gap=3000,
           source="nexus.c"),
    Device("Prologue/FreeTec NC-7104", "OOK_PPM", 2000, 4000, 10000, decode_prologue, gap=7000, source="prologue.c"),
    Device("Honeywell/2GIG door/window", "OOK_PCM", 136, 136, 408, decode_honeywell, source="honeywell.c",
           kind="security"),
    Device("Schrader TPMS", "OOK_MC_ZEROBIT", 120, 0, 480, decode_schrader, source="schraeder.c", kind="tpms"),
    Device("Schrader TPMS EG53MA4", "OOK_MC_ZEROBIT", 123, 0, 300, decode_schrader_eg53ma4, source="schraeder.c",
           kind="tpms"),
    Device("Schrader TPMS SMD3MA4", "OOK_PCM", 120, 120, 480, decode_schrader_smd3ma4, source="schraeder.c",
           kind="tpms"),
    Device("GM aftermarket TPMS", "OOK_MC_ZEROBIT", 120, 0, 15600, decode_gm_aftermarket, source="tpms_gm.c",
           kind="tpms"),
    Device("ERT SCM utility meter", "OOK_MC_ZEROBIT", 30, 0, 64, decode_ert_scm, source="ert_scm.c", kind="meter"),
    Device("Fine Offset WH24/WH65/WH25/WH32", "FSK_PCM", 58, 58, 20000, decode_fineoffset_wh25,
           source="fineoffset.c"),
    Device("Ambient WH31E/Ecowitt WH40/WN20", "FSK_PCM", 56, 56, 1500, decode_wh31e, gap=1800,
           source="ambientweather_wh31e.c"),
    Device("LaCrosse BreezePro LTV-WSDTH01", "FSK_PCM", 107, 107, 5900, decode_breezepro,
           source="lacrosse_breezepro.c"),
    Device("Toyota TPMS", "FSK_PCM", 52, 52, 150, decode_toyota, source="tpms_toyota.c", kind="tpms"),
    Device("Ford TPMS", "FSK_PCM", 52, 52, 150, decode_ford, source="tpms_ford.c", kind="tpms"),
    Device("Hyundai/Kia VDO TPMS", "FSK_PCM", 52, 52, 150, decode_hyundai_vdo, source="tpms_hyundai_vdo.c",
           kind="tpms"),
    Device("Elantra2012/TRW TPMS", "FSK_PCM", 49, 49, 200, decode_elantra2012, source="tpms_elantra2012.c",
           kind="tpms"),
    Device("PMV-107J (Toyota) TPMS", "FSK_PCM", 100, 100, 250, decode_pmv107j, source="tpms_pmv107j.c",
           kind="tpms"),
]


def all_devices() -> list[Device]:
    """DEVICES plus the ones in ism_more (which imports this module, hence the late import)."""
    global _ALL
    if _ALL is None:
        from .ism_more import DEVICES as MORE
        _ALL = DEVICES + MORE
    return _ALL


_ALL: list[Device] | None = None


def decode_pulses(p, g, fsk: bool, devices: list[Device] | None = None) -> list[dict]:
    """Run every device of the right modulation over one pulse list."""
    out: list[dict] = []
    weak: list[dict] = []
    for dev in (devices or all_devices()):
        if dev.fsk != fsk:
            continue
        for rows in dev.slice(p, g):
            try:
                evs = dev.decode(rows)
            except (IndexError, ValueError):
                evs = []
            for e in evs:
                e["protocol"] = dev.name
                e.setdefault("kind", dev.kind)
                (weak if dev.weak else out).append(e)
    return out or weak
