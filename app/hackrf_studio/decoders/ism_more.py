"""More ISM-band sensors for the Sensors tab: weather sensors and tyre-pressure (TPMS)
sensors that the Flipper Zero's weather and TPMS apps read too.  Receive only.

Same rules as ism_proto.py: every decoder checks its protocol (CRC, checksum, parity,
fixed bits, repeats) before it reports anything.  The timings, bit layouts, checks and
scalings come from reading merbanan/rtl_433 (the src/devices file named on each entry of
DEVICES); the code is not theirs.  Formats without any check are left out on purpose
(Jansite TY02S, Bresser 3CH V0, ThermoPro TX2/TX2C).  Entries marked weak have only a few
check bits: they count only when no other decoder recognised the burst.

Readings are metric (temperature_C, km/h, mm, kPa), like the rest of the Sensors tab.
"""
from __future__ import annotations

from .ism_proto import (MPH, PSI, Device, _ev, _f2c, crc4, crc8, crc16, diff_manchester, find_repeated_row,
                        hex_bits, invert, lfsr_digest8_reflect, manchester, parity8, search, to_bytes, xor_bytes)


# ---- helpers ---------------------------------------------------------------------
def _s12(hi: int, lo: int) -> int:
    """12-bit signed value: low nibble of `hi`, then `lo`."""
    v = ((hi & 0x0F) << 8) | lo
    return v - 0x1000 if v & 0x800 else v


def _rev8(b: int) -> int:
    return int(f"{b & 0xFF:08b}"[::-1], 2)


def _nibbles(data) -> int:
    return sum((b >> 4) + (b & 15) for b in data)


def _repeated_prefix(rows, min_repeats: int, bits: int) -> int:
    for i, r in enumerate(rows):
        if len(r) >= bits and sum(1 for q in rows if len(q) >= bits and q[:bits] == r[:bits]) >= min_repeats:
            return i
    return -1


def _crc7(data, poly: int, init: int) -> int:
    rem = (init << 1) & 0xFF
    p = poly << 1
    for byte in data:
        rem ^= byte
        for _ in range(8):
            rem = ((rem << 1) ^ p) & 0xFF if rem & 0x80 else (rem << 1) & 0xFF
    return (rem >> 1) & 0x7F


def _crc8le(data, poly: int) -> int:
    rem = 0
    p = _rev8(poly)
    for byte in data:
        rem ^= byte
        for _ in range(8):
            rem = (rem >> 1) ^ p if rem & 1 else rem >> 1
    return rem


def _tpms(model, sid, b, mic, kpa=None, temp=None, **fields) -> list[dict]:
    f = {"pressure_kPa": None if kpa is None else round(float(kpa), 1),
         "temperature_C": None if temp is None else round(float(temp), 1)}
    f.update(fields)
    return [_ev(model, sid, None, f, bytes(b), mic, kind="tpms")]


def _th(model, sid, ch, b, mic, temp=None, hum=None, batt=None, **fields) -> list[dict]:
    f = {"temperature_C": None if temp is None else round(float(temp), 1), "humidity": hum, "battery_ok": batt}
    f.update(fields)
    return [_ev(model, sid, ch, f, bytes(b), mic)]


def _framed(row: str, pattern: str, skip: int, nbits: int, need: int, parse, room: int = 0, step: int = 2,
            diff: bool = False) -> list[dict]:
    """Look for `pattern`, (differential) Manchester decode `nbits` from `skip` bits after its
    start, and hand at least `need` bits to parse(bits) until it accepts a frame."""
    pos = 0
    dec = diff_manchester if diff else manchester
    while True:
        pos = search(row, pattern, pos)
        if pos + max(room, skip) >= len(row) + 1 or pos >= len(row):
            return []
        bits, _ = dec(row, pos + skip, nbits)
        if len(bits) >= need:
            got = parse(bits)
            if got:
                return got
        pos += step


_A9 = {n: hex_bits("aa" * (n // 8 - 1) + "a9") for n in (16, 24)}      # the common FSK preambles


# ---- weather -----------------------------------------------------------------------
def decode_acurite_609(rows):
    for r in rows:
        if len(r) != 40:
            continue
        b = to_bytes(r)
        s = sum(b[:4])
        if s == 0 or s & 0xFF != b[4] or b[3] > 100:
            continue
        return _th("Acurite-609TXC", b[0], None, b, "CHECKSUM", _s12(b[1], b[2]) * 0.1, b[3], 0 if b[1] & 0x80 else 1)
    return []


def decode_acurite_986(rows):
    for r in rows:
        if not 39 <= len(r) <= 43:
            continue
        raw = to_bytes(r, 0, 40)
        if raw[:3] in (b"\xff\xff\xff", b"\0\0\0"):
            continue
        b = bytes(_rev8(x) for x in raw)
        c = _crc8le(b[:4], 0x07)
        if c != b[4] and c != b[4] | 0x80:
            continue
        f = -(b[0] & 0x7F) if b[0] & 0x80 else b[0]
        return _th("Acurite-986", b[1] << 8 | b[2], "2F" if b[3] & 1 else "1R", b, "CRC", _f2c(f), None,
                   0 if (b[3] >> 1) & 1 else 1)
    return []


def decode_ppm42(rows):
    """Auriol AHFL and Vauno EN8822C: 42 bits, the 9 nibbles before the checksum are summed."""
    i = _repeated_prefix(rows, 2, 42)
    if i < 0 or len(rows[i]) > 43:
        return []
    b = to_bytes(rows[i], 0, 48)
    s = _nibbles(b[:4]) + (b[4] >> 4)
    if s == 0 or s & 0x3F != ((b[4] & 0x0F) << 2) | (b[5] >> 6):
        return []
    t, hum = _s12(b[1], b[2]) * 0.1, b[3] >> 1
    if not -40 <= t <= 70 or hum > 100:
        return []
    ch = ((b[1] & 0x30) >> 4) + 1
    if b[4] & 0xF0 == 0x40 and not b[3] & 1:
        return _th("Auriol-AHFL", b[0], ch, b, "CHECKSUM", t, hum, b[1] >> 7)
    if sum(1 for q in rows if q[:42] == rows[i][:42]) < 4:
        return []
    return _th("Vauno-EN8822C", b[0], ch, b, "CHECKSUM", t, hum, 0 if b[4] & 0x10 else 1)


def decode_auriol_aft77b2(rows):
    for r in rows:
        if len(r) != 68 or r[:8] != "10100101":
            continue
        f = to_bytes(r, 4, 64)
        p = to_bytes(r)
        key, chk = 0xEC, 0
        for x in f[:6]:
            for k in range(7, -1, -1):
                if (x >> k) & 1:
                    chk ^= key
                key = (key >> 1) ^ 0x83 if key & 1 else key >> 1
        if sum(f[:6]) & 0xFF != f[6] or chk != f[7]:
            return []
        t = (p[4] >> 4) * 100 + (p[4] & 15) * 10 + (p[5] >> 4)
        return _th("Auriol-AFT77B2", f[1], None, f, "CRC", (-t if p[3] & 8 else t) * 0.1)
    return []


def decode_auriol_hg02832(rows):
    if len(rows) != 2 or len(rows[0]) != 1 or len(rows[1]) != 40:
        return []
    b = to_bytes(invert(rows[1]))
    if crc8([xor_bytes(b[:4])], 0x31, 0x53) != b[4] or b[1] > 100:
        return []
    return _th("Auriol-HG02832", b[0], ((b[2] & 0x30) >> 4) + 1, b, "CRC", _s12(b[2], b[3]) * 0.1, b[1],
               0 if b[2] >> 7 else 1)


def decode_bresser_3ch(rows):
    i = find_repeated_row(rows, 3, 40)
    if i < 0 or len(rows[i]) > 42:
        return []
    b = to_bytes(invert(rows[i]), 0, 40)
    if sum(b[:4]) & 0xFF != b[4]:
        return []
    ch = (b[1] & 0x30) >> 4
    f = (((b[1] & 15) << 8) + b[2] - 900) * 0.1
    if ch == 0 or b[3] > 110 or not -20 <= f <= 160:
        return []
    return _th("Bresser-3CH", b[0], ch, b, "CHECKSUM", _f2c(f), b[3], 0 if b[1] & 0x80 else 1)


def decode_emos_e6016(rows):
    i = _repeated_prefix(rows, 3, 112)
    if i < 0 or len(rows[i]) != 120 or not rows[i].startswith(hex_bits("555a7c")):
        return []
    b = to_bytes(invert(rows[i]))
    if sum(b[:13]) & 0xFF != b[13]:
        return []
    e6018 = (b[4] >> 6) != 2
    ch, t = ((b[8] >> 4) & 3) + 1, _s12(b[8], b[9]) * 0.1
    wind = {} if e6018 else {"wind_avg_km_h": round(b[11] * 0.295 * 3.6, 1), "wind_dir_deg": (b[12] >> 4) * 22.5}
    return _th("EMOS-E6018" if e6018 else "EMOS-E6016", b[3], ch, b, "CHECKSUM", t, b[10], (b[12] >> 2) & 1, **wind)


def _gt_hum(h: int):
    if h in (10, 110):
        return 0 if h == 10 else 100
    return h if 20 <= h <= 95 else None


def decode_gt_wt_02(rows):
    if len(rows) < 2:
        return []
    for r in rows:
        if len(r) == 39:
            r = r[2:]
        if len(r) != 37:
            continue
        b = to_bytes(r)
        s = _nibbles(b[:3]) + (b[3] >> 4) + (b[3] & 0x0E)
        t, hum, ch = _s12(b[1], b[2]) * 0.1, _gt_hum(b[3] >> 1), (b[1] >> 4) & 3
        if not any(b) or s & 0x3F != ((b[3] & 1) << 5) + (b[4] >> 3) or ch > 2 or hum is None or not -20 <= t <= 60:
            continue
        return _th("GT-WT02", b[0], ch + 1, b, "CHECKSUM", t, hum, 0 if b[1] >> 7 else 1)
    return []


def decode_gt_wt_03(rows):
    i = 0 if len(rows) == 1 else find_repeated_row(rows, len(rows) // 2 + 1, 41)
    if not rows or i < 0 or len(rows[i]) != 41:
        return []
    b = to_bytes(invert(rows[i]), 0, 40)
    s = 0
    for x in b[:4]:
        key = 0x3100
        for k in range(7, -1, -1):
            if (x >> k) & 1:
                s ^= key & 0xFF
            key >>= 1
    t, hum = _s12(b[2], b[3]) * 0.1, _gt_hum(b[1])
    if not any(b) or s ^ b[4] ^ 0x2D or not -50.2 < t < 70.2 or hum is None:
        return []
    return _th("GT-WT03", b[0], ((b[2] >> 4) & 3) + 1, b, "CRC", t, hum, 0 if b[2] >> 7 else 1)


def decode_kedsum(rows):
    """Kedsum, Pearl NC-7415, Conrad S3318P, FreeTec NC-5849, Esperanza EWS: one frame, many brands."""
    i = find_repeated_row(rows, 4, 42)
    if i < 0 or len(rows[i]) != 42:
        return []
    b = to_bytes(rows[i], 2, 40)
    if not any(b[:4]) or crc4(b[:4], 0x3, 0) ^ (b[4] >> 4) != b[4] & 15:
        return []
    raw = ((b[2] & 15) << 8) | (b[2] & 0xF0) | (b[1] & 15)
    hum = ((b[3] & 15) << 4) | (b[3] >> 4)
    if hum > 100:
        return []
    # the battery bit sits in different places in these brands, so it isn't reported
    return _th("Kedsum/Conrad-S3318P", b[0], ((b[1] & 0x30) >> 4) + 1, b, "CRC", _f2c((raw - 900) * 0.1), hum or None)


def decode_lacrosse_tx(rows):
    out = []
    for r in rows:
        if len(r) != 44 or not r.startswith("00001010"):
            continue
        n = [int(r[k:k + 4], 2) for k in range(0, 44, 4)]
        if sum(n[:10]) & 15 != n[10] or (r[20:32].count("1") + (n[4] & 1)) & 1 or n[5] != n[8] or n[6] != n[9]:
            continue
        sid, raw = (n[3] << 3) + (n[4] >> 1), to_bytes(r)
        v = n[5] * 10 + n[6] + n[7] * 0.1
        if n[2] == 0x0:
            out += _th("LaCrosse-TX", sid, None, raw, "PARITY", v - 50)
        elif n[2] == 0xE and v <= 100:
            out += _th("LaCrosse-TX", sid, None, raw, "PARITY", None, round(v, 1))
        elif n[2] == 0xA:
            out += _th("LaCrosse-TX5U", sid, None, raw, "PARITY",
                       rain_mm=round((n[5] << 8 | n[6] << 4 | n[7]) * 0.0105 * 25.4, 1))
        if out and out[-1]["raw"] in [e["raw"] for e in out[:-1]]:
            out.pop()
    return out


def decode_rubicson(rows):
    """Rubicson / TFA 30.3197 (36 bits) and Solight TE44 / EMOS E0107T (37 bits)."""
    i = find_repeated_row(rows, 3, 36)
    if i < 0 or len(rows[i]) > 38:
        return []
    b = to_bytes(rows[i], 0, 40)
    if b[3] & 0xF0 != 0xF0 or crc8([b[0], b[1], b[2], b[3] & 0xF0, (b[3] & 15) << 4 | b[4] >> 4], 0x31, 0x6C):
        return []
    ch, t = ((b[1] & 0x30) >> 4) + 1, _s12(b[1], b[2]) * 0.1
    if len(rows[i]) == 37:
        return _th("Solight-TE44", b[0], ch, b, "CRC", t)
    return _th("Rubicson-Temperature", b[0], ch, b, "CRC", t, None, 1 if b[1] & 0x80 else 0)


def decode_springfield(rows):
    i = find_repeated_row(rows, 3, 36)
    if i < 0 or len(rows[i]) not in (36, 37):
        return []
    b = to_bytes(rows[i], 0, 40)
    c = xor_bytes(b[:4])
    t, wet = _s12(b[1], b[2]) * 0.1, (b[3] >> 4) * 10
    if b[:4] in (b"\0\0\0\0", b"\xff\xff\xff\xff") or (c >> 4) ^ (c & 15) or not -30 <= t <= 70 or wet > 100:
        return []
    return _th("Springfield-Soil", b[0], ((b[1] >> 4) & 3) + 1, b, "CHECKSUM", t, None, 0 if b[1] >> 7 else 1,
               soil_moisture_pct=wet)


def decode_hideki(rows):
    kinds = {14: "Wind", 10: "TS04", 9: "Rain", 8: "Temperature"}
    dirs = [0, 15, 13, 14, 9, 10, 12, 11, 1, 2, 4, 3, 8, 7, 5, 6]
    for r in rows:
        n = (len(r) + 4) // 9
        if n not in kinds:
            continue
        sync, start = int(r[:9], 2), -1
        for k in range(4):
            if sync == 0x0D:
                start = 9 - k
                break
            sync >>= 1
        if start < 0:
            continue
        inv = invert(r)
        inv += "0" * 16
        p = []
        for k in range(n - 1):
            o = start + 9 * k
            x = int(inv[o:o + 8], 2)
            if int(inv[o + 8]) != parity8(x):
                break
            p.append(x)
        if len(p) != n - 1 or xor_bytes(p[:-1]) or crc8(p, 0x07, 0):
            continue
        p = [_rev8(x) for x in p]
        if ((p[1] >> 1) & 0x1F) + 2 != n - 1:
            continue
        ch = (p[0] >> 5) & 15
        ch -= ch >= 5
        kind, sid = kinds[n], p[0] & 15
        if kind == "Rain":
            return _th("Hideki-Rain", sid, ch, p, "CRC", batt=(p[1] >> 6) & 1, rain_mm=round((p[4] << 8 | p[3]) * 0.7, 1))
        t = ((p[4] & 15) * 100 + (p[3] >> 4) * 10 + (p[3] & 15)) * (0.1 if p[4] & 0x80 else -0.1)
        batt = (p[4] >> 6) & 1
        if kind == "TS04":
            return _th("Hideki-TS04", sid, ch, p, "CRC", t, (p[5] >> 4) * 10 + (p[5] & 15), batt)
        if kind == "Wind":
            avg = (p[8] & 15) * 10 + (p[7] >> 4) + (p[7] & 15) * 0.1
            gust = (p[9] >> 4) * 10 + (p[9] & 15) + (p[8] >> 4) * 0.1
            return _th("Hideki-Wind", sid, ch, p, "CRC", t, None, batt, wind_avg_km_h=round(avg * MPH, 1),
                       wind_max_km_h=round(gust * MPH, 1), wind_dir_deg=dirs[p[10] >> 4] * 22.5)
        return _th("Hideki-Temperature", sid, ch, p, "CRC", t, None, batt)
    return []


def decode_thermopro_tp11(rows):
    i = find_repeated_row(rows, 2, 32)
    if i < 0 or len(rows[i]) > 33:
        return []
    b = to_bytes(rows[i], 0, 32)
    if b in (b"\0\0\0\0", b"\xff\xff\xff\xff") or lfsr_digest8_reflect(b[:3], 0x51, 0x04) != b[3]:
        return []
    return _th("Thermopro-TP11", b[0] << 4 | b[1] >> 4, None, b, "CRC", (((b[1] & 15) << 8 | b[2]) - 200) * 0.1)


def decode_thermopro_tp12(rows):
    i = _repeated_prefix(rows, 5 if len(rows) > 5 else 2, 40)
    if i < 0 or len(rows[i]) != 41:
        return []
    b = to_bytes(rows[i], 0, 40)
    if not any(b[:4]) or lfsr_digest8_reflect(b[:4], 0x51, 0x04) != b[4]:
        return []
    return _th("Thermopro-TP12", b[0], None, b, "CRC",
               temperature_1_C=round((((b[2] & 0xF0) << 4 | b[1]) - 200) * 0.1, 1),
               temperature_2_C=round((((b[2] & 15) << 8 | b[3]) - 200) * 0.1, 1))


def decode_ts_ft002(rows):
    r = rows[0] if rows else ""
    if len(r) == 71:
        b = bytes([int(r[:8], 2) >> 1]) + to_bytes(r, 7, 64)
    elif len(r) == 70:
        b = bytes([int(r[:8], 2) >> 2 | 0x80]) + to_bytes(r, 6, 64)
    elif len(r) == 72:
        b = to_bytes(r)
    else:
        return []
    if xor_bytes(b):
        return []
    b = bytes(_rev8(x) for x in b[:8]) + b[8:]
    if b[2] != 0x11:
        return []
    return _th("TS-FT002", b[1], None, b, "CHECKSUM", ((b[6] << 4 | (b[5] & 15)) - 400) * 0.1,
               depth_cm=b[3] << 4 | (b[4] & 15))


# ---- tyre pressure ---------------------------------------------------------------------
def decode_abarth_q85(rows):
    if not rows:
        return []
    row, n = invert(rows[0]), len(rows[0])
    q85 = 210 < n < 400
    if not (q85 or 150 < n < 210):
        return []

    def parse(bits):
        b = to_bytes(bits)
        if xor_bytes(b[:9]) or not any(b[:4]):
            return []
        sid = b[:4].hex()
        if q85:
            t = b[6] - 55
            if not -20 <= t <= 80 or crc16(b[:10], 0x1021, 0xFFFF) != b[11] << 8 | b[10]:
                return []
            return _tpms("Shenzhen-EGQQ85", sid, b, "CRC", b[5] * 3.0, t, status=b[7])
        if not -50 <= b[6] - 50 <= 125:
            return []
        return _tpms("Abarth-124Spider", sid, b, "CHECKSUM", b[5] * 1.38, b[6] - 50, status=b[7])

    nb = 96 if q85 else 72
    return _framed(row, _A9[24], 24, nb, nb, parse, room=80)


def decode_airpuxem(rows):
    def parse(bits):
        if bits[:4] != "0101":
            return []
        b = to_bytes(bits, 4, 72)
        if crc8(b[:8], 0x2F, 0xAA) != b[8]:
            return []
        p = (b[5] | (b[4] >> 7) << 8 | ((b[4] >> 3) & 1) << 9) - 100
        t = b[6] - 256 if b[6] & 0x80 else b[6]
        return _tpms("Airpuxem-TYH11EU6ZQ", b[:4].hex(), b, "CRC", p, t, wheel=b[4] & 7,
                     battery_V=round(b[7] * 0.02, 2))
    for r in rows:
        got = _framed(invert(r), _A9[24], 24, 354, 84, parse, room=80)
        if got:
            return got
    return []


def decode_ave(rows):
    def parse(bits):
        b = to_bytes(bits, 0, 64)
        if crc8(b, 0x31, 0xFF) or not any(b[:4]):
            return []
        ratio, off = [(2.352, 47.0), (2.352, 0.0), (5.491, 18.2), (5.491, 0.0)][b[6] >> 6]
        return _tpms("AVE", b[:4].hex(), b, "CRC", (b[4] - off) * ratio, b[5] - 50,
                     battery_ok=0 if (b[6] >> 3) & 7 == 7 else 1)
    return _framed(rows[0], hex_bits("cccccccd"), 32, 160, 64, parse, room=132, step=31, diff=True) if rows else []


def decode_bmw(rows):
    if len(rows) != 1:
        return []
    pos = search(rows[0], hex_bits("aa59"))
    bits, _ = manchester(rows[0], pos + 16, 88)
    n = 11 if len(bits) >= 88 else 8
    if len(bits) < 64:
        return []
    b = to_bytes(invert(bits), 0, 8 * n)
    if crc8(b, 0x2F, 0xAA):
        return []
    return _tpms("BMW-GEN4/5" if n == 11 else "Audi-PressureAlert", b[1:5].hex(), b, "CRC", b[5] * 2.45, b[6] - 52,
                 brand=b[0])


def decode_bmw_g3(rows):
    if len(rows) != 1:
        return []
    pos = search(rows[0], hex_bits("cccd"))
    bits, _ = diff_manchester(rows[0], pos + 16, 88)
    if len(bits) < 80:
        return []
    n = 11 if len(bits) >= 88 else 10
    b = to_bytes(bits, 0, 8 * n)
    if crc16(b, 0x1021, 0) or not any(b):
        return []
    return _tpms("BMW-GEN3" if n == 11 else "BMW-GEN2", b[:4].hex(), b, "CRC", (b[4] - 43) * 2.5, b[5] - 40)


def decode_citroen(rows):
    def parse(bits):
        b = to_bytes(bits, 0, 80)
        if b[6] == 0 or b[7] == 0 or xor_bytes(b[1:10]):
            return []
        # Jeep sends the same frame with twice the pressure step.  Nothing in it says which car it
        # is, so take the reading that is plausible for a tyre on the road.
        jeep = b[6] < 120
        return _tpms("Jeep" if jeep else "Citroen", b[1:5].hex(), b, "CHECKSUM", b[6] * (2.728 if jeep else 1.364),
                     b[7] - 50, state=b[0])
    return _framed(invert(rows[0]), _A9[16], 16, 88, 80, parse, room=178) if rows else []


def decode_eezrv(rows):
    if len(rows) != 1 or len(rows[0]) < 160:
        return []
    bits, _ = manchester(rows[0], 0)
    if len(bits) != 80:
        return []
    c, b = int(bits[16:24], 2), to_bytes(bits, 24, 56)
    s = sum(b)
    if s > 0xFF:
        s |= 0x80
    if s & 0xFF != c or b[5] & 0x0F or b[6] & 0xDE or not any(b[:3]):
        return []
    m0, m1, m7 = c ^ 0xFF, b[0] ^ 0xFF, b[6] ^ 0xFF
    if m7 == m0 and m0 & 15 == m1 & 15:                   # iMars / Jansite frames look alike
        return []
    return _tpms("EezTire-E618", b[:3].hex(), b, "CHECKSUM", ((b[6] & 1) << 8 | b[3]) * 2.5, b[4] - 50,
                 battery_ok=0 if b[5] >> 7 else 1, fast_leak=int(b[5] & 0x30 == 0x10))


def decode_gear_hive(rows):
    pat = hex_bits("2594")
    for r in rows:
        pos = search(r, pat)
        while pos + 88 <= len(r):
            raw = to_bytes(r, pos + 16, 72)
            p = [raw[0] ^ 0x94] + [raw[k] ^ raw[k - 1] for k in range(1, 9)]
            if p[6] & 0x3C == 0x20 and p[7] & 0x3F == 0x35:
                kpa = ((p[5] - (80 + (p[1] & 15) * 64)) & 0xFF) * 6.25
                return _tpms("Gear-Hive", bytes(p[2:5]).hex(), raw, "CHECKSUM", kpa,
                             ((p[7] >> 6) | (p[6] & 3) << 2) + 21)
            pos = search(r, pat, pos + 16)
    return []


def decode_honda(rows):
    if len(rows) != 1 or not rows[0].startswith(hex_bits("dae354")[:23]):
        return []
    bits, _ = manchester(rows[0], 23, 64)
    if len(bits) < 64:
        return []
    b = to_bytes(bits)
    if crc8(b[:7], 0x07, 0) != b[7] or 0 < b[0] < 50:
        return []
    return _tpms("Honda-TRW", b[2:6].hex(), b, "CRC", b[0] * 0.2 * PSI, b[1] - 50)


def decode_ty468_imars(rows):
    if len(rows) != 1:
        return []
    pos = search(rows[0], hex_bits("aaaaaa"))
    if len(rows[0]) - pos < 160:
        return []
    bits, _ = manchester(rows[0], pos + 32, 64)
    if len(bits) < 64:
        return []
    b = to_bytes(invert(bits))
    c = (b[3] + b[4]) & 0xFF
    if b[7] != b[0] or (b[0] ^ b[1]) & 15:
        return []
    if c in (0x41, 0x3C):                                 # the readings of the iMars aren't known
        return _tpms("iMars-T240", None, b, "CHECKSUM")
    if c not in (0xFB, 0x64):
        return []
    t0, p0 = (224, 273) if c == 0xFB else (153, 201)
    return _tpms("Jansite-TY468", None, b, "CHECKSUM", (p0 - ((b[5] + b[6]) & 0xFF)) * 2.5, t0 - ((b[2] + b[5]) & 0xFF))


def decode_jansite_solar(rows):
    def parse(bits):
        b = to_bytes(invert(bits))
        if b[0] != 0xDD or b[1] != 0x33 or crc16(b[2:9], 0x8005, 0) != b[9] << 8 | b[10]:
            return []
        return _tpms("Jansite-Solar", b[2:5].hex(), b, "CRC", b[7] * 1.6, b[6] - 55)
    return _framed(rows[0], hex_bits("a6a65a"), 0, 88, 88, parse, room=80) if rows else []


def decode_jansite_ty588(rows):
    def parse(bits):
        b = to_bytes(bits)
        t, p = ((b[2] + b[5]) & 0xFF) - 139, ((b[5] + b[6]) & 0xFF) - 90
        if b[7] != b[0] or (b[3] + b[4]) & 0xFF != 0x30 or (b[0] ^ b[1]) & 15 or p < 0 or not -40 <= t <= 120:
            return []
        return _tpms("Jansite-TY588", None, b, "CHECKSUM", p * 2.5, t)
    return _framed(rows[0], hex_bits("99aa5a"), 44, 64, 64, parse, room=172) if rows else []


def decode_kia(rows):
    def parse(bits):
        b = to_bytes(bits[:72])
        if crc8(b[:8], 0x07, 0x76) != b[8] & 0xF8:
            return []
        sid = int(bits[20:52], 2)
        return _tpms("Kia", f"{sid:08x}", b, "CRC", int(bits[4:12], 2) / 5 * PSI, int(bits[12:20], 2) - 50)
    return _framed(rows[0], hex_bits("ed71"), 16, 138, 69, parse, room=154) if rows else []


def decode_mercedes(rows):
    if len(rows) != 1 or len(rows[0]) < 92:
        return []
    pos = search(rows[0], hex_bits("0020")[:12])
    if pos + 92 > len(rows[0]):
        return []
    b = to_bytes(rows[0], pos + 12, 80)
    if crc8(b, 0x2F, 0xAA) or b[0] not in (0x83, 0xA3):
        return []
    return _tpms("MercedesBenz-Sprinter", b[1:5].hex(), b, "CRC", b[5] / 2.75 * PSI, b[6] - 51)


def decode_nissan(rows):
    def parse(bits):
        r = invert(bits)[:37]
        b = to_bytes(r)
        chk = 0                                           # two check bits over the 37-bit message
        for x in b[:4]:
            chk += (x >> 7) + (x >> 5) + (x >> 3) + (x >> 1) + (x << 1)
        chk += (b[4] >> 7) + (b[4] >> 5) + (b[4] >> 3)
        if ~chk & 3 or not any(b):
            return []
        psi = ((b[3] & 0x1F) << 3 | b[4] >> 5) / 4 - 3
        return _tpms("Nissan", f"{(b[0] & 0x1F) << 19 | b[1] << 11 | b[2] << 3 | b[3] >> 5:06x}", b, "CHECKSUM",
                     max(0.0, psi) * PSI)
    return _framed(rows[0], hex_bits("f5555555e0")[:36], 36, 113, 37, parse, room=77, step=1) if rows else []


def decode_porsche(rows):
    def parse(bits):
        b = to_bytes(bits)
        if crc16(b, 0x1021, 0xFFFF):
            return []
        return _tpms("Porsche", b[:4].hex(), b, "CRC", b[4] * 2.5 - 100, b[5] - 40)
    return _framed(rows[0], hex_bits("333320")[:20], 20, 80, 80, parse, room=100, diff=True) if rows else []


def decode_renault(rows):
    """Renault (CRC-8) and Renault 0435R (XOR of nine bytes plus a plausible tick byte)."""
    def parse(bits):
        b = to_bytes(bits, 0, 72)
        if not any(b):
            return []
        if crc8(b[:8], 0x07, 0) == b[8]:
            return _tpms("Renault", f"{b[5] << 16 | b[4] << 8 | b[3]:06x}", b, "CRC",
                         ((b[0] & 3) << 8 | b[1]) * 0.75, b[2] - 30)
        if len(bits) < 80 and not xor_bytes(b) and not (b[8] and (b[8] < 0x80 or b[8] & 0x7F > 30)):
            return _tpms("Renault-0435R", b[:3].hex(), b, "CHECKSUM", b[4] / 0.75, b[5] - 50)
        return []
    for r in rows:
        got = _framed(invert(r), _A9[16], 16, 160, 72, parse, room=160, step=15)
        if got:
            return got
    return []


def decode_schrader_motorcycle(rows):
    if len(rows) != 1:
        return []
    pos = search(rows[0], hex_bits("7ff8")[:13]) + 13
    if len(rows[0]) - pos < 56:
        return []
    b = to_bytes(rows[0], pos, 56)
    if crc8(b, 0x07, 0xE0):
        return []
    return _tpms("Schrader-Motorcycle", (b[0] & 3) << 22 | b[1] << 14 | b[2] << 6 | b[3] >> 2, b, "CRC",
                 ((b[3] & 3) << 8 | b[4]) * 0.5, b[5] - 50)


def decode_schrader_mrxbc5a4(rows):
    if len(rows) != 1 or len(rows[0]) != 61 or not rows[0].startswith("0" + "1" * 15):
        return []
    r = rows[0][16:]
    sid = int(r[3:27], 2)
    ones = r[3:38].count("1")
    c = (r[3:38:2].count("1") + 2 * ones - 1) & 3
    b = to_bytes(r)
    p, t = int(r[27:36], 2), int(r[38:45], 2) - 50
    if sid in (0, 0xFFFFFF) or c != (b[4] >> 2) & 3 or p > 450 or not -40 <= t <= 85:
        return []
    return _tpms("Schrader-MRXBC5A4", f"{sid:06X}", b, "PARITY", p, t)


def decode_sefis(rows):
    if len(rows) != 1:
        return []
    pos = search(rows[0], hex_bits("669996a6"))
    bits, _ = manchester(rows[0], pos + 32, 72)
    if len(bits) < 72:
        return []
    b = to_bytes(invert(bits))
    if crc16(b[:7], 0x1021, 0) != b[7] << 8 | b[8]:
        return []
    page = {7: 0, 4: 1, 5: 2, 2: 3}.get(b[4] >> 5)
    kpa = None if page is None else max(0.0, ((page << 13 | (b[4] & 0x1F) << 8 | b[5]) - 0x0E00) / 102.4)
    return _tpms("Sefis-M3", None, b, "CRC", kpa, 14 + ((b[2] + b[5]) & 15))


def decode_smartire(rows):
    if len(rows) != 1:
        return []
    pos = search(rows[0], hex_bits("32b4"))
    bits, _ = diff_manchester(rows[0], pos + 16, 48)
    if len(bits) < 47:
        return []
    b = to_bytes(bits, 0, 48)
    kind, v = b[1] >> 6, b[0] - 40
    if _crc7(b, 0x45, 0x6F) or kind > 1:
        return []
    return _tpms("SmarTire-AM", (b[1] & 0x3F) << 16 | b[2] << 8 | b[3], b, "CRC", v * 2.5 if kind == 0 else None,
                 v if kind == 1 else None)


def decode_truck(rows):
    def parse(bits):
        b = to_bytes(bits, 4, 72)
        if not any(b[:4]) or xor_bytes(b) or b[7] > 110:
            return []
        return _tpms("Truck", b[:4].hex(), b, "CHECKSUM", (b[5] & 15) << 8 | b[6], b[7], wheel=b[4],
                     battery_ok=int((b[5] >> 4) & 3 == 3))
    return _framed(invert(rows[0]), _A9[24], 24, 76, 76, parse, room=160) if rows else []


def _trw(rows, pat):
    if len(rows) != 1 or len(rows[0]) > 98:
        return []
    pos = search(rows[0], hex_bits(pat))
    if pos + 88 > len(rows[0]) or len(rows[0]) - pos - 16 < 81:
        return []
    b = to_bytes(rows[0], pos + 16, 88)
    if crc8(b[:10], 0x07, 0) or not any(b[:10]):
        return []
    return _tpms("TRW", b[1:5].hex(), b, "CRC", b[6] * 0.4 * PSI, b[7] - 50, moving=int(b[8] != 0x0E))


def decode_trw_ook(rows):
    return _trw(rows, "0001")


def decode_trw_fsk(rows):
    return _trw(rows, "7fff")


def decode_tyreguard(rows):
    pat = hex_bits("fd5fd5f0")[:28]
    for r in rows:
        pos = search(r, pat)
        while pos + 88 <= len(r):
            b = to_bytes(r, pos, 88)
            if crc8(b, 0x31, 0xDD) == 0:
                sid = (b[3] & 15) << 24 | b[4] << 16 | b[5] << 8 | b[6]
                return _tpms("TyreGuard400", f"{sid:07x}", b, "CRC", b[7] | (b[9] & 0x70) << 4, b[8] - 40,
                             leaking=b[9] & 3)
            pos = search(r, pat, pos + 88)
    return []


def decode_steelmate(rows):
    for r in rows:
        if len(r) not in (72, 73, 208, 209):
            continue
        pos = search(r, hex_bits("00007f"))
        if pos > len(r) - 72:
            continue
        b = bytes(_rev8(x) for x in to_bytes(invert(r), pos, 72))
        if sum(b[2:8]) & 0xFF != b[8]:
            continue
        leak = {0xFF: "fast leak", 0xFE: "slow leak"}.get(b[7])
        return _tpms("Steelmate", f"0x{b[3] << 8 | b[4]:04x}", b, "CHECKSUM", b[5] * 3.125, b[6] - 50, alarm=leak,
                     battery_V=None if leak else round(3.9 - b[7] * 0.01, 2))
    return []


# ---------------------------------------------------------------------------
def _d(name, mod, short, long, reset, fn, source, kind="weather", **kw) -> Device:
    return Device(name, mod, short, long, reset, fn, source=source + ".c", kind=kind, **kw)


WEATHER: list[Device] = [
    _d("Acurite 609TXC", "OOK_PPM", 1000, 2000, 10000, decode_acurite_609, "acurite", gap=3000),
    _d("Acurite 986 fridge/freezer", "OOK_PPM", 520, 880, 4000, decode_acurite_986, "acurite", gap=1280),
    _d("Auriol AHFL / Vauno EN8822C", "OOK_PPM", 2000, 4000, 9500, decode_ppm42, "auriol_ahfl", gap=5000),
    _d("Auriol AFT 77 B2", "OOK_PPM", 500, 920, 2275, decode_auriol_aft77b2, "auriol_aft77b2", gap=1104),
    _d("Auriol HG02832 / Rubicson 48957", "OOK_PWM", 252, 612, 62990, decode_auriol_hg02832, "auriol_hg02832",
       gap=750, sync=860),
    _d("Bresser 3CH", "OOK_PWM", 250, 500, 1250, decode_bresser_3ch, "bresser_3ch", gap=625, sync=750),
    _d("EMOS E6016/E6018", "OOK_PWM", 280, 796, 850, decode_emos_e6016, "emos_e6016", gap=3000, sync=1836),
    _d("Globaltronics GT-WT-02", "OOK_PPM", 2500, 5000, 12000, decode_gt_wt_02, "gt_wt_02", gap=8000),
    _d("Globaltronics GT-WT-03", "OOK_PWM", 256, 625, 61000, decode_gt_wt_03, "gt_wt_03", gap=1000, sync=855),
    _d("Kedsum/Conrad S3318P/Esperanza EWS", "OOK_PPM", 2000, 4000, 9400, decode_kedsum, "kedsum", gap=4400),
    _d("LaCrosse TX/TX5U", "OOK_PWM", 550, 1400, 8000, decode_lacrosse_tx, "lacrosse", gap=3000),
    _d("Rubicson/TFA 30.3197/Solight TE44", "OOK_PPM", 1000, 2000, 6000, decode_rubicson, "rubicson", gap=3000),
    _d("Springfield soil", "OOK_PPM", 2000, 4000, 9200, decode_springfield, "springfield", gap=5000, weak=True),
    _d("Hideki TS04/wind/rain", "OOK_DMC", 520, 1040, 4000, decode_hideki, "hideki", tolerance=240),
    _d("ThermoPro TP11", "OOK_PPM", 500, 1500, 4000, decode_thermopro_tp11, "thermopro_tp11", gap=2000),
    _d("ThermoPro TP08/TP12/TP20", "OOK_PPM", 500, 1500, 4000, decode_thermopro_tp12, "thermopro_tp12", gap=2000),
    _d("TS-FT002 tank level", "OOK_PPM", 464, 948, 2000, decode_ts_ft002, "ts_ft002", gap=1200),
]

TPMS: list[Device] = [_d(n + " TPMS", *a, kind="tpms", **k) for n, a, k in [
    ("Abarth 124 / Shenzhen EGQ Q85", ("FSK_PCM", 52, 52, 150, decode_abarth_q85, "tpms_abarth124"), {}),
    ("Airpuxem", ("FSK_PCM", 52, 52, 150, decode_airpuxem, "tpms_airpuxem"), {}),
    ("AVE", ("FSK_PCM", 100, 100, 400, decode_ave, "tpms_ave"), {"tolerance": 15}),
    ("BMW Gen4/5, Audi alert", ("FSK_PCM", 25, 25, 100, decode_bmw, "tpms_bmw"), {}),
    ("BMW Gen2/3", ("FSK_PCM", 52, 52, 160, decode_bmw_g3, "tpms_bmw_g3"), {}),
    ("Citroen/Peugeot/Jeep", ("FSK_PCM", 52, 52, 150, decode_citroen, "tpms_citroen"), {"weak": True}),
    ("EezTire/Carchet/TST-507", ("OOK_PCM", 50, 50, 120, decode_eezrv, "tpms_eezrv"), {}),
    ("Gear Hive", ("OOK_MC_ZEROBIT", 120, 0, 800, decode_gear_hive, "tpms_gear_hive"), {"weak": True}),
    ("Honda TRW", ("FSK_PCM", 50, 50, 200, decode_honda, "tpms_honda"), {}),
    ("Jansite TY468 / iMars T240", ("OOK_PCM", 50, 50, 200, decode_ty468_imars, "tpms_jansite_ty468"), {"weak": True}),
    ("Jansite Solar", ("FSK_PCM", 51, 51, 5000, decode_jansite_solar, "tpms_jansite_solar"), {}),
    ("Jansite TY588", ("FSK_PCM", 51, 51, 5000, decode_jansite_ty588, "tpms_jansite_ty588"), {"weak": True}),
    ("Kia", ("FSK_PCM", 50, 50, 200, decode_kia, "tpms_kia"), {}),
    ("Mercedes Sprinter", ("FSK_MC_ZEROBIT", 25, 0, 2000, decode_mercedes, "tpms_mercedes_benz"), {}),
    ("Nissan", ("FSK_PCM", 120, 120, 250, decode_nissan, "tpms_nissan"), {"weak": True}),
    ("Porsche", ("FSK_PCM", 52, 52, 150, decode_porsche, "tpms_porsche"), {}),
    ("Renault", ("FSK_PCM", 52, 52, 150, decode_renault, "tpms_renault"), {}),
    ("Schrader motorcycle", ("OOK_MC_ZEROBIT", 122, 0, 375, decode_schrader_motorcycle, "tpms_schrader_motorcycle"),
     {}),
    ("Schrader MRXBC5A4 (BMW)", ("OOK_MC_ZEROBIT", 123, 0, 800, decode_schrader_mrxbc5a4, "schraeder"), {}),
    ("Sefis M3/Careud", ("FSK_PCM", 52, 52, 5000, decode_sefis, "tpms_sefis_m3"), {}),
    ("SmarTire", ("OOK_PCM", 167, 167, 1000, decode_smartire, "tpms_smartire"), {}),
    ("Truck solar", ("FSK_PCM", 52, 52, 150, decode_truck, "tpms_truck"), {"weak": True}),
    ("TRW OOK", ("OOK_MC_ZEROBIT", 52, 0, 150, decode_trw_ook, "tpms_trw"), {}),
    ("TRW FSK", ("FSK_MC_ZEROBIT", 52, 0, 150, decode_trw_fsk, "tpms_trw"), {}),
    ("TyreGuard 400", ("OOK_MC_ZEROBIT", 100, 0, 500, decode_tyreguard, "tpms_tyreguard400"), {}),
    ("Steelmate", ("FSK_MC_ZEROBIT", 50, 0, 120, decode_steelmate, "steelmate"), {}),
]]

DEVICES: list[Device] = WEATHER + TPMS
