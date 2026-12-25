"""Test transmissions for the ISM sensor receiver: valid messages of the protocols in
ism_proto, built bit for bit (checksums included) with the timings rtl_433
documents for each device, as pulse lists for ism.ism_modulate.  Used by the
self-tests and the simulator.  Nothing here drives a radio.

Each builder returns (pulses, modulation, deviation_hz) where pulses is a list of
(pulse_us, gap_us) pairs.
"""
from __future__ import annotations

import numpy as np

from . import ism_proto as P

END_GAP = 30000.0     # silence after a transmission (us)


# ---- generic encoders --------------------------------------------------------------
def chips_to_pulses(chips: str, unit_us: float, end_gap: float = END_GAP) -> list[tuple[float, float]]:
    """NRZ chips ('1' = carrier on / high tone) of `unit_us` each -> (pulse, gap) pairs."""
    out: list[list[float]] = []
    i = 0
    n = len(chips)
    if n and chips[0] == "0":
        j = i
        while j < n and chips[j] == "0":
            j += 1
        out.append([0.0, (j - i) * unit_us])
        i = j
    while i < n:
        j = i
        while j < n and chips[j] == "1":
            j += 1
        k = j
        while k < n and chips[k] == "0":
            k += 1
        out.append([(j - i) * unit_us, (k - j) * unit_us])
        i = k
    if out:
        out[-1][1] += end_gap
    return [tuple(x) for x in out]


def manchester(bits: str, one: str = "10") -> str:
    zero = "01" if one == "10" else "10"
    return "".join(one if b == "1" else zero for b in bits)


def diff_manchester(bits: str, prev: str) -> str:
    """Clock transition at every bit start; no mid-bit transition = 1 (rtl_433 convention)."""
    out = []
    for b in bits:
        c1 = "1" if prev == "0" else "0"
        c2 = c1 if b == "1" else ("1" if c1 == "0" else "0")
        out.append(c1 + c2)
        prev = c2
    return "".join(out)


def _even(b: int) -> int:
    """Byte with bit 7 set so the byte has even parity (Acurite)."""
    b &= 0x7F
    return b | (P.parity8(b) << 7)


# ---- OOK weather sensors -------------------------------------------------------------
def acurite_tower(sid=0x2F15, channel="C", temp_c=21.0, humidity=73, battery_ok=1, repeats=3):
    ch = {"A": 3, "B": 2, "C": 0}[channel]
    t = int(round(temp_c * 10)) + 1000
    b = [(ch << 6) | ((sid >> 8) & 0x3F), sid & 0xFF, _even(0x04 | (battery_ok << 6)), _even(humidity),
         _even((t >> 7) & 0x7F), _even(t & 0x7F)]
    b.append(sum(b) & 0xFF)
    pulses = []
    for r in range(repeats):
        pulses += [(620, 596)] * 4
        bits = P.bits_of(bytes(b))
        for i, bit in enumerate(bits):
            pw, gw = (408, 204) if bit == "1" else (220, 392)
            if i == len(bits) - 1:
                gw = 2192 if r < repeats - 1 else END_GAP
            pulses.append((pw, gw))
    return pulses, "OOK", None


def acurite_606(sid=0x5A, channel=1, temp_c=-3.4, battery_ok=1, button=0, rows=6):
    t = int(round(temp_c * 10)) & 0x0FFF
    b = [sid & 0xFF, (battery_ok << 7) | (button << 6) | ((channel - 1) << 4) | (t >> 8), t & 0xFF]
    b.append(P.lfsr_digest8(bytes(b), 0x98, 0xF1))
    bits = P.bits_of(bytes(b)) + "0"
    pulses = [(500, 8900)]
    for r in range(rows):
        pulses += [(500, 4000 if c == "1" else 2000) for c in bits]
        pulses.append((500, 8900 if r < rows - 1 else END_GAP))
    return pulses, "OOK", None


def tx141th(sid=0x6B, channel=0, temp_c=22.4, humidity=48, battery_low=0, test=0, repeats=12):
    t = int(round(temp_c * 10)) + 500
    b = [sid & 0xFF, (battery_low << 7) | (test << 6) | (channel << 4) | (t >> 8), t & 0xFF, humidity]
    b.append(P.lfsr_digest8_reflect(bytes(b), 0x31, 0xF4))
    pulses = []
    for _ in range(repeats):
        pulses += [(833, 833)] * 4
        pulses += [(417, 208) if c == "1" else (208, 417) for c in P.bits_of(bytes(b))]
    pulses += [(833, 833), (833, END_GAP)]
    return pulses, "OOK", None


def f007th(sid=0xA9, channel=3, temp_f=71.6, humidity=45, battery_low=0, half_us=488):
    t = int(round(temp_f * 10)) + 400
    b = [0x45, sid & 0xFF, (battery_low << 7) | ((channel - 1) << 4) | (t >> 8), t & 0xFF, humidity]
    b.append(P.lfsr_digest8(bytes(b), 0x98, 0x3E) ^ 0x64)
    pkt = "0" * 15 + "1" + P.bits_of(bytes(b))
    return chips_to_pulses(manchester(pkt * 3 + "0"), half_us), "OOK", None


def nexus(sid=0xC7, channel=2, temp_c=18.3, humidity=55, battery_ok=1, rows=12):
    t = int(round(temp_c * 10)) & 0x0FFF
    b = [sid, (battery_ok << 7) | ((channel - 1) << 4) | (t >> 8), t & 0xFF, 0xF0 | (humidity >> 4),
         (humidity & 0x0F) << 4]
    bits = P.bits_of(bytes(b), 36)
    pulses = []
    for r in range(rows):
        pulses += [(500, 2000 if c == "1" else 1000) for c in bits]
        pulses.append((500, 4000 if r < rows - 1 else END_GAP))
    return pulses, "OOK", None


def prologue(sid=0x4E, channel=1, temp_c=5.6, humidity=0xCC, battery_ok=1, button=0, subtype=9, rows=7):
    t = int(round(temp_c * 10)) & 0x0FFF
    b = [(subtype << 4) | (sid >> 4), ((sid & 0x0F) << 4) | (battery_ok << 3) | (button << 2) | (channel - 1),
         t >> 4, ((t & 0x0F) << 4) | (humidity >> 4), (humidity & 0x0F) << 4]
    bits = P.bits_of(bytes(b), 36)
    pulses = [(500, 9000)]
    for r in range(rows):
        pulses += [(500, 4000 if c == "1" else 2000) for c in bits]
        pulses.append((500, 9000 if r < rows - 1 else END_GAP))
    return pulses, "OOK", None


def infactory(sid=0xBE, channel=1, temp_f=68.0, humidity=45, battery_low=0, button=0, packets=6):
    t = int(round(temp_f * 10)) + 900
    b = bytearray([sid, (button << 3) | (battery_low << 2), t >> 4, ((t & 0x0F) << 4) | (humidity // 10),
                   ((humidity % 10) << 4) | channel])
    m = bytearray(b)
    m[1] = (m[1] & 0x0F) | (m[4] & 0x0F) << 4
    crc = P.crc4(m[:4], 0x13, 0) ^ (m[4] >> 4)
    b[1] |= crc << 4
    pulses = []
    for k in range(packets):
        pulses += [(1000, 1000)] * 4 + [(500, 8000)]
        pulses += [(500, 4000 if c == "1" else 2000) for c in P.bits_of(bytes(b))]
        pulses.append((500, 16000 if k < packets - 1 else END_GAP))
    return pulses, "OOK", None


def oregon_thgr810(channel=1, dev_id=0x9C, temp_c=-4.3, humidity=62, battery_low=0, half_us=488):
    """Oregon Scientific v3 THGR810 (id 0xF824)."""
    t10 = int(round(abs(temp_c) * 10))
    m = [0xF8, 0x24, (channel << 4) | (dev_id & 0x0F), (dev_id & 0xF0) | (battery_low << 2),
         ((t10 % 10) << 4) | ((t10 // 10) % 10), ((t10 // 100) << 4) | (0x08 if temp_c < 0 else 0),
         ((humidity % 10) << 4) | (humidity // 10), 0x00, 0x00]
    s = sum((v >> 4) + (v & 0x0F) for v in m[:7]) + (m[7] >> 4)
    m[7] = (m[7] & 0xF0) | (s & 0x0F)
    m[8] = (s & 0xF0) | 0x05
    body = P.bits_of(P.reflect_nibbles(bytes(m)))
    bits = "0" * 24 + "0101" + body + "0000"
    return chips_to_pulses(manchester(bits), half_us), "OOK", None


# ---- FSK weather sensors (915 MHz in the US) ------------------------------------------
def fineoffset_wh24(sid=0xBF, temp_c=11.8, humidity=78, wind_dir=266, wind_m_s=1.12, gust_m_s=2.24,
                    rain_mm=22.2, uv=1, light_lux=0.0, battery_low=0):
    t = int(round(temp_c * 10)) + 400
    w = int(round(wind_m_s / 1.12 * 8))
    g = int(round(gust_m_s / 1.12))
    r = int(round(rain_mm / 0.3))
    lx = int(round(light_lux * 10))
    b = [0x24, sid, wind_dir & 0xFF, ((wind_dir >> 8) & 1) << 7 | ((w >> 8) & 1) << 4 | battery_low << 3 | (t >> 8),
         t & 0xFF, humidity, w & 0xFF, g, r >> 8, r & 0xFF, uv >> 8, uv & 0xFF, lx >> 16, (lx >> 8) & 0xFF, lx & 0xFF]
    b.append(P.crc8(bytes(b), 0x31, 0))
    b.append(sum(b) & 0xFF)
    bits = P.hex_bits("aaaaaaaaaa2dd4") + P.bits_of(bytes(b)) + "100"
    return chips_to_pulses(bits, 58.0, 0.0), "FSK", 35e3


def wh31e(sid=0x35, channel=5, temp_c=15.9, humidity=60, battery_low=0):
    t = int(round(temp_c * 10)) + 400
    b = [0x30, sid, 0x80 | ((channel - 1) << 4) | (battery_low << 2) | (t >> 8), t & 0xFF, humidity]
    b.append(P.crc8(bytes(b), 0x31, 0))
    b.append(sum(b) & 0xFF)
    b += [0x07, 0x52, 0x29, 0x9F]
    chips = "1" * 24 + "0" * 36 + P.hex_bits("aaaaaaaaaaaa2dd4") + P.bits_of(bytes(b)) + "0" * 32
    return chips_to_pulses(chips, 56.0, 0.0), "FSK", 35e3


def breezepro(sid=0x2C1F0A, temp_c=8.5, humidity=71, wind_kmh=12.3, wind_dir=225, seq=3):
    t = int(round(temp_c * 10)) + 400
    s = int(round(wind_kmh * 10))
    b = [sid >> 16, (sid >> 8) & 0xFF, sid & 0xFF, (seq & 7) << 1, t >> 4, ((t & 0x0F) << 4) | (humidity >> 8),
         humidity & 0xFF, s >> 4, ((s & 0x0F) << 4) | (wind_dir >> 8), wind_dir & 0xFF]
    b.append(P.crc8(bytes(b), 0x31, 0))
    bits = P.hex_bits("55" * 7 + "d2aa2dd4") + P.bits_of(bytes(b)) + P.hex_bits("d2" * 11 + "00")
    return chips_to_pulses(bits, 107.0, 0.0), "FSK", 40e3


# ---- TPMS ------------------------------------------------------------------------------
def schrader(sid=0x03A38B2, flags=0x67, pressure_kpa=240.0, temp_c=22):
    b = [0xF0 | (flags >> 4), ((flags & 0x0F) << 4) | ((sid >> 24) & 0x0F), (sid >> 16) & 0xFF, (sid >> 8) & 0xFF,
         sid & 0xFF, int(round(pressure_kpa / 2.5)), temp_c + 50]
    b.append(P.crc8(bytes(b), 0x07, 0xF0))
    bits = "0111" + P.bits_of(bytes(b))
    return chips_to_pulses(manchester(bits), 120.0), "OOK", None


def toyota(sid=0xF0B9F6D5, pressure_psi=32.0, temp_c=17, status=0xA0):
    p1 = int(round((pressure_psi + 7.0) * 4)) & 0xFF
    t = (temp_c + 40) & 0xFF
    b = [sid >> 24, (sid >> 16) & 0xFF, (sid >> 8) & 0xFF, sid & 0xFF, (status & 0x80) | (p1 >> 1),
         ((p1 & 1) << 7) | (t >> 1), ((t & 1) << 7) | (status & 0x7F), p1 ^ 0xFF]
    b.append(P.crc8(bytes(b), 0x07, 0x80))
    data = diff_manchester(P.bits_of(bytes(b)), "1")
    chips = "0101" + "10101001111" + data + ("10" if data[-1] == "0" else "01") * 4
    return chips_to_pulses(chips, 52.0, 0.0), "FSK", 30e3


def pmv107j(sid=0x079E15A0 & 0x0FFFFFFF, status=0x08, pressure_kpa=223.2, temp_c=24):
    p1 = int(round(pressure_kpa / 2.48 + 40)) & 0xFF
    b0 = (sid >> 26) & 0x03
    b = [b0, (sid >> 18) & 0xFF, (sid >> 10) & 0xFF, (sid >> 2) & 0xFF, ((sid & 3) << 6) | (status & 0x3F), p1,
         p1 ^ 0xFF, (temp_c + 40) & 0xFF]
    b.append(P.crc8(bytes(b), 0x13, 0))
    bits = f"{b0:02b}" + P.bits_of(bytes(b[1:])) + "0"
    data = diff_manchester(bits, "0")
    chips = "1111110" + data + data[-1] * 3
    return chips_to_pulses(chips, 100.0, 0.0), "FSK", 30e3


def ford(sid=0x45BB320F, pressure_psi=26.5, temp_c=15, flags=0x46):
    p = int(round(pressure_psi * 4))
    b = [sid >> 24, (sid >> 16) & 0xFF, (sid >> 8) & 0xFF, sid & 0xFF, p & 0xFF, (temp_c + 56) & 0x7F,
         (flags & ~0x20) | ((p >> 8) & 1) << 5]
    b.append(sum(b) & 0xFF)
    inv = P.hex_bits("aaaaaaa9") + manchester(P.bits_of(bytes(b)), one="01")
    chips = P.invert(inv) + "1010"
    return chips_to_pulses(chips, 52.0, 0.0), "FSK", 30e3


def hyundai_vdo(sid=0x1D2E3F40, state=0x21, repeat=3, pressure_kpa=233.75, temp_c=24, battery=0x55):
    b = [state, sid >> 24, (sid >> 16) & 0xFF, (sid >> 8) & 0xFF, sid & 0xFF, repeat & 0x0F,
         int(round(pressure_kpa / 1.375)), temp_c + 50, battery]
    b.append(P.crc8(bytes(b), 0x07, 0xAA))
    inv = P.hex_bits("aaaaaaa9") + manchester(P.bits_of(bytes(b)), one="01")
    chips = P.invert(inv) + "1010"
    return chips_to_pulses(chips, 52.0, 0.0), "FSK", 30e3


def elantra2012(sid=0x12345678, pressure_kpa=230, temp_c=21, flags=0xC0):
    b = [pressure_kpa - 60, temp_c + 50, sid >> 24, (sid >> 16) & 0xFF, (sid >> 8) & 0xFF, sid & 0xFF, flags]
    b.append(P.crc8(bytes(b), 0x07, 0))
    chips = "0101" + P.hex_bits("7155") + manchester(P.bits_of(bytes(b)), one="01") + "0101"
    return chips_to_pulses(chips, 49.0, 0.0), "FSK", 30e3


# ---- security, remotes ---------------------------------------------------------------
def ev1527(code=0x5A3C1, cmd=0x4, unit_us=464.0, repeats=4):
    """EV1527-style 20-bit id + 4 command bits (door/window, PIR, leak sensors, remotes)."""
    data = ((code & 0xFFFFF) << 4) | (cmd & 0x0F)
    bits = f"{data:024b}"
    pulses = [(unit_us, 31 * unit_us)]
    for r in range(repeats):
        pulses += [(3 * unit_us, unit_us) if c == "1" else (unit_us, 3 * unit_us) for c in bits]
        pulses.append((unit_us, 31 * unit_us if r < repeats - 1 else END_GAP))
    return pulses, "OOK", None


def honeywell(channel=8, sid=0xAA99B, event=0x80):
    b = [(channel << 4) | (sid >> 16), (sid >> 8) & 0xFF, sid & 0xFF, event]
    poly = 0x8050 if channel in (0x2, 0x4, 0x9, 0xA, 0xC) else 0x8005
    c = P.crc16(bytes(b), poly, 0)
    b += [c >> 8, c & 0xFF]
    chips = "01" * 15 + "10" + manchester(P.bits_of(bytes(b)), one="01") + "0"
    return chips_to_pulses(chips, 136.0), "OOK", None


def gm_aftermarket(sid=0x0078491766, flags=0x4C90, pressure_kpa=225.5, temp_c=23):
    b = [0] * 6 + [flags >> 8, flags & 0xFF, (sid >> 32) & 0xFF, (sid >> 24) & 0xFF, (sid >> 16) & 0xFF,
                   (sid >> 8) & 0xFF, sid & 0xFF, int(round(pressure_kpa / 2.75)), temp_c + 60]
    b.append(sum(b[6:15]) & 0xFF)
    bits = P.bits_of(bytes(b)) + "01"
    return chips_to_pulses(manchester(bits), 120.0), "OOK", None


# ---- simulator -------------------------------------------------------------------------
DEMO = [
    ("Acurite-Tower", acurite_tower, {}),
    ("LaCrosse-TX141THBv2", tx141th, {}),
    ("Ambientweather-F007TH", f007th, {}),
    ("Nexus-TH", nexus, {"rows": 6}),
    ("Oregon-THGR810", oregon_thgr810, {}),
    ("Schrader", schrader, {}),
    ("Toyota", toyota, {}),
    ("Fineoffset-WH24", fineoffset_wh24, {}),
    ("AmbientWeather-WH31E", wh31e, {}),
    ("Princeton/EV1527/PT2262", ev1527, {}),
    ("Ford", ford, {}),
    ("Prologue-TH", prologue, {}),
]


def demo_burst(fs: float, k: int = 0) -> np.ndarray:
    """One decodable transmission at ~0 Hz (with the few-kHz drift cheap sensors have)."""
    from .ism import ism_modulate
    name, fn, kw = DEMO[k % len(DEMO)]
    kw = dict(kw)
    if "temp_c" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
        t = 18.0 + 4 * np.sin(k / 3.0)
        # TPMS messages carry whole degrees
        kw["temp_c"] = int(round(t)) if name in ("Schrader", "Toyota", "Ford") else round(float(t), 1)
    pulses, mod, dev = fn(**kw)
    drift = ((k * 7919) % 61 - 30) * 1e3
    return ism_modulate(pulses, fs, drift, mod, dev or 30e3, amplitude=1.0, lead_s=0.003, tail_s=0.025)
