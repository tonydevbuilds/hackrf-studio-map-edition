"""Utility meter receiver (900 MHz ISM band), in the spirit of rtlamr.  Receive only.

Decodes the *unencrypted* consumption broadcasts that many electric, gas and water
meters send for drive-by reading:

* Itron ERT **SCM** (Standard Consumption Message): 96 bits including a 21-bit
  preamble 0x1F2A60; 26-bit meter ID, 4-bit ERT type, 2+2 tamper bits, 24-bit
  consumption; 16-bit BCH-style check (polynomial 0x6F63, init 0) over bytes 2..11.
* Itron ERT **SCM+**: 16 bytes, frame sync 0x16A3, protocol ID 0x1E, endpoint type,
  32-bit endpoint ID, 32-bit consumption, 16-bit tamper; CRC-16/CCITT (poly 0x1021,
  init 0xFFFF, sent inverted, so the residue over bytes 2..15 is 0x1D0F).
* Itron ERT **IDM** (Interval Data Message): 92 bytes, preamble 0x555516A3; ERT type,
  32-bit serial, last consumption count, 47 nine-bit differential intervals; a CRC
  over the serial number and a CRC-16/CCITT over bytes 4..91 (same residue).
* Neptune **R900** (water): 32-bit Manchester preamble 0x0000E564 followed by 21
  symbols, each two base-6 digits sent as four on/off chips (0011, 0101, 0110,
  1100, 1010, 1001); 16 data symbols of 5 bits (32-bit ID, 24-bit consumption,
  leak / backflow / no-use day counters) and 5 Reed-Solomon parity symbols over
  GF(32) (polynomial x^5+x^2+1, roots a^29..a^33).  "R900 BCD" meters send the
  consumption as decimal digits; that is a display option (r900_bcd).

All four are on/off keyed at 32 768 chips/s (Manchester for the ERT messages and the
R900 preamble), so one envelope demodulator serves all of them.  This module was
written from the published packet formats (rtlamr's documentation and protocol
descriptions, github.com/bemasher/rtlamr); no rtlamr code is used.

Encrypted meters (most newer AMI / mesh networks: Itron OpenWay, Landis+Gyr
Gridstream, Sensus FlexNet, encrypted ERT variants...) are never decoded or attacked:
a burst that is not one of the formats above with a valid check is only counted as
"other 900 MHz traffic" (time, frequency, length and level - no bits are kept).

PHY, per block of IQ (any rate; wide mode: 12.5 Msps at 915 MHz covers 910-920 MHz,
where ERT meters hop):

1. Detection: frames of N samples (~50 kHz bins) are FFT'd and averaged over ~200 us
   ticks; each bin keeps its own noise floor.  Bins 6 dB over their floor are grouped
   into signals; a signal that stays within 150 kHz is one burst, which ends after
   1 ms of silence (meters transmit each packet on one channel, then hop).
2. Each burst of 4 ms or more (with 1 ms before and after) is brought to ~300 ksps
   in the frequency domain (one FFT, the bins within 100 kHz of its carrier, a short
   inverse FFT); its envelope is integrated over one chip.  Shorter bursts can't be
   a meter message and are only counted.
3. Manchester metric m[n] = chip(n) - chip(n + 1 chip); every preamble is searched
   by correlating its +-1 pattern with m at the bit spacing; at each good match the
   packet bits (or R900 chips) are read off and the check decides.
"""
from __future__ import annotations

import csv
import math
import os
import threading
import time
from collections import deque

import numpy as np
from scipy import fft as sfft
from scipy import stats as ssig_stats

from .rxqueue import QueuedReceiver

__all__ = ["MeterReceiver", "MeterTracker", "plan_tuning", "meter_modulate", "sim_burst",
           "encode_scm", "encode_scmplus", "encode_idm", "encode_r900",
           "parse_scm", "parse_scmplus", "parse_idm", "parse_r900_digits", "commodity"]

CHIP_RATE = 32768.0
WIDE_LO, WIDE_HI = 910.0e6, 920.0e6
NARROW_CENTRE = 912.6e6            # where rtlamr listens (SCM/IDM); R900 is near 912.38 MHz
R900_FREQ = 912.38e6

DETECT_DB = 6.0
TICK_S = 200e-6
END_S = 1.0e-3
MIN_BURST_S = 0.8e-3
MIN_PACKET_S = 4.0e-3            # the shortest message (SCM) lasts 5.9 ms; shorter bursts aren't demodulated
MAX_BURST_S = 0.12               # IDM is ~45 ms; longer than this is a carrier, not a meter
PAD_S = 1.0e-3
MATCH_HZ = 150e3
FS_WORK = 300e3
LPF_HZ = 100e3
DEDUPE_S = 2.0


# ---------------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------------
def plan_tuning(rates=None) -> tuple[float, float, list[dict]]:
    """(centre, sample rate, channels) for the meter receiver.

    rates: the sample rates the radio offers.  With 11.3 Msps or more (a HackRF's 12.5)
    the whole 910-920 MHz band where ERT meters hop is covered at 915 MHz; with 10
    Msps 910.5-919.5 MHz.  Narrower radios listen around 912.6 MHz (where rtlamr
    listens) with the centre 0.2 fs above it, so 912.38 (R900) and 912.6 MHz are both
    inside and clear of the DC spike."""
    rates = sorted(float(r) for r in (rates or [2e6]))
    wide = [r for r in rates if 0.9 * r >= (WIDE_HI - WIDE_LO) * 1.01]
    mid = [r for r in rates if r >= 10e6 * 0.999]
    if wide or mid:
        fs = min(wide) if wide else min(mid)
        centre = 0.5 * (WIDE_LO + WIDE_HI)
        mode = "wide"
    else:
        fits = [r for r in rates if r <= 8e6 * 1.001]
        fs = max(fits) if fits else min(rates)
        centre = NARROW_CENTRE + 0.2 * fs
        mode = "narrow"
    half = 0.45 * fs
    ch = {"type": "search", "center": float(centre), "lo": float(centre - half), "hi": float(centre + half),
          "mode": mode}
    return float(centre), float(fs), [ch]


# ---------------------------------------------------------------------------
# bits, checks
# ---------------------------------------------------------------------------
def crc16(data, poly: int, init: int = 0) -> int:
    """MSB-first CRC-16 without reflection or final XOR."""
    reg = init & 0xFFFF
    for byte in bytes(data):
        reg ^= byte << 8
        for _ in range(8):
            reg = ((reg << 1) ^ poly) & 0xFFFF if reg & 0x8000 else (reg << 1) & 0xFFFF
    return reg


CCITT_RESIDUE = 0x1D0F


def ccitt_sent(data) -> int:
    """The CRC field the ERT SCM+ / IDM messages carry: CRC-16/CCITT, init 0xFFFF, inverted."""
    return crc16(data, 0x1021, 0xFFFF) ^ 0xFFFF


def ccitt_ok(data_with_crc) -> bool:
    return crc16(data_with_crc, 0x1021, 0xFFFF) == CCITT_RESIDUE


def bits_to_bytes(bits) -> bytes:
    b = np.asarray(bits, np.uint8)
    pad = (-b.size) % 8
    if pad:
        b = np.concatenate([b, np.zeros(pad, np.uint8)])
    return np.packbits(b).tobytes()


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8))


def _field(bits: np.ndarray, a: int, b: int) -> int:
    v = 0
    for x in bits[a:b]:
        v = (v << 1) | int(x)
    return v


def _hexbits(h: int, n: int) -> np.ndarray:
    return np.array([(h >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)


SCM_PRE = _hexbits(0x1F2A60, 21)
SCMP_PRE = _hexbits(0x16A3, 16)
IDM_PRE = _hexbits(0x555516A3, 32)
R900_PRE = _hexbits(0x0000E564, 32)
SCM_BITS, SCMP_BITS, IDM_BITS = 96, 128, 92 * 8
R900_DIGITS = 42
R900_CHIPS = [(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0), (1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1)]

ERT_TYPES = {}
for _t in (4, 5, 7, 8):
    ERT_TYPES[_t] = "electric"
for _t in (0, 1, 2, 9):
    ERT_TYPES[_t] = "gas"
for _t in (3, 11, 13):
    ERT_TYPES[_t] = "water"
ERT_TYPES[12] = "gas or electric"


def commodity(protocol: str, ert_type) -> str:
    """Electric / gas / water from the ERT type (rtlamr's meter table); R900 is water."""
    if protocol.startswith("R900"):
        return "water"
    if ert_type is None:
        return "unknown"
    return ERT_TYPES.get(int(ert_type) & 0x0F, f"type {int(ert_type)}")


# ---- GF(32) Reed-Solomon for R900 ---------------------------------------------------
_GF_EXP = [0] * 62
_GF_LOG = [0] * 32
_v = 1
for _i in range(31):
    _GF_EXP[_i] = _v
    _GF_LOG[_v] = _i
    _v <<= 1
    if _v & 0x20:
        _v ^= 0x25                    # x^5 + x^2 + 1
for _i in range(31, 62):
    _GF_EXP[_i] = _GF_EXP[_i - 31]


def _gmul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


R900_ROOTS = [_GF_EXP[r % 31] for r in range(29, 34)]


def _rs_generator() -> list[int]:
    g = [1]
    for r in R900_ROOTS:              # multiply by (x + r), highest degree first
        nxt = g + [0]
        for i, c in enumerate(g):
            nxt[i + 1] ^= _gmul(c, r)
        g = nxt
    return g


_RS_GEN = _rs_generator()


def r900_parity(data16) -> list[int]:
    """5 parity symbols for 16 data symbols (shortened (31, 26) code, 10 zero symbols)."""
    word = list(int(s) for s in data16) + [0] * 10 + [0] * 5
    for i in range(26):
        c = word[i]
        if c:
            for j, gj in enumerate(_RS_GEN):
                word[i + j] ^= _gmul(gj, c)
    return word[26:]


def r900_syndromes_ok(symbols21) -> bool:
    word = list(int(s) for s in symbols21[:16]) + [0] * 10 + list(int(s) for s in symbols21[16:21])
    for r in R900_ROOTS:
        acc = 0
        for c in word:                # Horner, word[0] is the highest power
            acc = _gmul(acc, r) ^ c
        if acc:
            return False
    return True


# ---------------------------------------------------------------------------
# encoders (tests, simulator)
# ---------------------------------------------------------------------------
def encode_scm(meter_id: int, ert_type: int, consumption: int, tamper_phy: int = 0, tamper_enc: int = 0) -> np.ndarray:
    """96 bits (preamble included) of an SCM packet."""
    b = np.zeros(96, np.uint8)
    b[:21] = SCM_PRE
    b[21:23] = _hexbits((meter_id >> 24) & 0x3, 2)
    b[24:26] = _hexbits(tamper_phy & 3, 2)
    b[26:30] = _hexbits(ert_type & 0xF, 4)
    b[30:32] = _hexbits(tamper_enc & 3, 2)
    b[32:56] = _hexbits(consumption & 0xFFFFFF, 24)
    b[56:80] = _hexbits(meter_id & 0xFFFFFF, 24)
    by = bits_to_bytes(b[:80])
    b[80:96] = _hexbits(crc16(by[2:10], 0x6F63, 0), 16)
    return b


def encode_scmplus(meter_id: int, endpoint_type: int, consumption: int, tamper: int = 0) -> np.ndarray:
    body = bytes([0x16, 0xA3, 0x1E, endpoint_type & 0xFF]) + int(meter_id).to_bytes(4, "big") \
        + int(consumption).to_bytes(4, "big") + int(tamper).to_bytes(2, "big")
    return bytes_to_bits(body + ccitt_sent(body[2:]).to_bytes(2, "big"))


def encode_idm(meter_id: int, ert_type: int, consumption: int, intervals=None, interval_count: int = 0,
               tamper: bytes = bytes(6), outage: bytes = bytes(6), tx_offset: int = 0) -> np.ndarray:
    """736 bits of an IDM packet (47 differential intervals of 9 bits)."""
    by = bytearray(92)
    by[0:4] = bytes([0x55, 0x55, 0x16, 0xA3])
    by[4], by[5], by[6], by[7] = 0x1C, 0x5C, 0xC6, 0x04
    by[8] = ert_type & 0x0F
    by[9:13] = int(meter_id).to_bytes(4, "big")
    by[13] = interval_count & 0xFF
    by[14] = 0x44
    by[15:21] = bytes(tamper)[:6].ljust(6, b"\0")
    by[23:29] = bytes(outage)[:6].ljust(6, b"\0")
    by[29:33] = int(consumption).to_bytes(4, "big")
    bits = bytes_to_bits(bytes(by))
    iv = list(intervals or [])[:47] + [0] * max(0, 47 - len(intervals or []))
    for k, v in enumerate(iv):
        bits[264 + 9 * k:264 + 9 * (k + 1)] = _hexbits(int(v) & 0x1FF, 9)
    by = bytearray(bits_to_bytes(bits))
    by[86:88] = int(tx_offset).to_bytes(2, "big")
    by[88:90] = ccitt_sent(bytes(by[9:13])).to_bytes(2, "big")
    by[90:92] = ccitt_sent(bytes(by[4:90])).to_bytes(2, "big")
    return bytes_to_bits(bytes(by))


def encode_r900(meter_id: int, consumption: int, leak: int = 0, leak_now: int = 0, backflow: int = 0,
                no_use: int = 0, unkn1: int = 0, unkn3: int = 0) -> list[int]:
    """The 42 base-6 digits of an R900 payload (16 data + 5 parity symbols, two digits each)."""
    v = ((int(meter_id) & 0xFFFFFFFF) << 48) | ((unkn1 & 0xFF) << 40) | ((no_use & 0x3F) << 34) \
        | ((backflow & 3) << 32) | ((int(consumption) & 0xFFFFFF) << 8) | ((unkn3 & 3) << 6) \
        | ((leak & 0xF) << 2) | (leak_now & 3)
    data = [(v >> (75 - 5 * i)) & 31 for i in range(16)]
    syms = data + r900_parity(data)
    digits = []
    for s in syms:
        digits += [s // 6, s % 6]
    return digits


def manchester_chips(bits) -> np.ndarray:
    """Bit 1 -> chips 1,0 (carrier on, then off); bit 0 -> 0,1."""
    b = np.asarray(bits, np.uint8)
    out = np.empty(2 * b.size, np.uint8)
    out[0::2] = b
    out[1::2] = 1 - b
    return out


def packet_chips(protocol: str, payload) -> np.ndarray:
    """On/off chips of a whole packet: bits for SCM/SCM+/IDM, digits for R900."""
    if protocol == "R900":
        dig = np.array([R900_CHIPS[int(d)] for d in payload], np.uint8).ravel()
        return np.concatenate([manchester_chips(R900_PRE), dig])
    return manchester_chips(payload)


def meter_modulate(chips, fs: float, offset_hz: float = 0.0, amplitude: float = 1.0, lead_s: float = 0.002,
                   tail_s: float = 0.002, chip_rate: float = CHIP_RATE, noise_rms: float = 0.0, rng=None,
                   phase: float = 0.0, rise_s: float = 2e-6) -> np.ndarray:
    """OOK burst: carrier on for each 1 chip.  Edges are softened over `rise_s`."""
    fs = float(fs)
    c = np.asarray(chips, np.float32)
    lead = int(round(lead_s * fs))
    tail = int(round(tail_s * fs))
    nb = int(math.ceil(c.size * fs / chip_rate))
    k = np.minimum((np.arange(nb) * chip_rate / fs).astype(np.int64), c.size - 1)
    env = c[k]
    L = max(1, int(round(rise_s * fs)))
    if L > 1:
        env = np.convolve(env, np.ones(L, np.float32) / L, mode="same")
    n = lead + nb + tail
    out = np.zeros(n, np.complex64)
    t = np.arange(nb) / fs
    out[lead:lead + nb] = (amplitude * env * np.exp(1j * (phase + 2 * np.pi * offset_hz * t))).astype(np.complex64)
    if noise_rms > 0:
        rng = rng or np.random.default_rng()
        out += ((noise_rms / math.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    return out


SIM_METERS = [
    # protocol, id, type, start reading, MHz
    ("SCM", 48_211_533, 7, 1_402_211, 911.80e6),
    ("SCM+", 1_550_912_004, 0x9C, 88_120, 917.20e6),
    ("IDM", 31_640_872, 8, 2_211_340, 913.40e6),
    ("R900", 1_524_662_813, None, 3_211_905, R900_FREQ),
]


def sim_burst(fs: float, k: int = 0, which: int = 0) -> np.ndarray:
    """A decodable meter packet at 0 Hz for the simulator (`which` picks SIM_METERS[i]);
    the reading grows with k."""
    proto, mid, typ, start, _f = SIM_METERS[which % len(SIM_METERS)]
    reading = start + 3 * k + (k * k) % 5
    if proto == "SCM":
        chips = packet_chips(proto, encode_scm(mid, typ, reading))
    elif proto == "SCM+":
        chips = packet_chips(proto, encode_scmplus(mid, typ, reading))
    elif proto == "IDM":
        chips = packet_chips(proto, encode_idm(mid, typ, reading, intervals=[(k + i) % 7 for i in range(47)],
                                               interval_count=k & 0xFF))
    else:
        chips = packet_chips(proto, encode_r900(mid, reading, leak=0, leak_now=0))
    return meter_modulate(chips, fs, 0.0, lead_s=0.0005, tail_s=0.0005)


# ---------------------------------------------------------------------------
# parsers (bits -> message dict, or None when the check fails)
# ---------------------------------------------------------------------------
def parse_scm(bits) -> dict | None:
    b = np.asarray(bits, np.uint8)
    if b.size < SCM_BITS:
        return None
    by = bits_to_bytes(b[:SCM_BITS])
    if crc16(by[2:12], 0x6F63, 0) != 0 or not any(by[2:10]):
        return None
    mid = (_field(b, 21, 23) << 24) | _field(b, 56, 80)
    if mid == 0:
        return None
    typ = _field(b, 26, 30)
    return {"protocol": "SCM", "id": mid, "ert_type": typ, "consumption": _field(b, 32, 56),
            "fields": {"tamper_phy": _field(b, 24, 26), "tamper_enc": _field(b, 30, 32)}}


def parse_scmplus(bits) -> dict | None:
    b = np.asarray(bits, np.uint8)
    if b.size < SCMP_BITS:
        return None
    by = bits_to_bytes(b[:SCMP_BITS])
    if by[2] != 0x1E or not ccitt_ok(by[2:16]):
        return None
    mid = int.from_bytes(by[4:8], "big")
    if mid == 0:
        return None
    return {"protocol": "SCM+", "id": mid, "ert_type": by[3], "consumption": int.from_bytes(by[8:12], "big"),
            "fields": {"tamper": f"{int.from_bytes(by[12:14], 'big'):04X}"}}


def parse_idm(bits) -> dict | None:
    b = np.asarray(bits, np.uint8)
    if b.size < IDM_BITS:
        return None
    by = bits_to_bytes(b[:IDM_BITS])
    if not ccitt_ok(by[4:92]) or not ccitt_ok(by[9:13] + by[88:90]):
        return None
    mid = int.from_bytes(by[9:13], "big")
    if mid == 0:
        return None
    iv = [_field(b, 264 + 9 * k, 264 + 9 * (k + 1)) for k in range(47)]
    return {"protocol": "IDM", "id": mid, "ert_type": by[8] & 0x0F, "consumption": int.from_bytes(by[29:33], "big"),
            "fields": {"interval_count": by[13], "intervals": iv, "packet_type": f"{by[4]:02X}",
                       "power_outage": by[23:29].hex(), "tamper_counters": by[15:21].hex()}}


def parse_r900_digits(digits, bcd: bool = False) -> dict | None:
    d = [int(x) for x in digits]
    if len(d) < R900_DIGITS:
        return None
    syms = []
    for i in range(0, R900_DIGITS, 2):
        s = d[i] * 6 + d[i + 1]
        if s > 31:
            return None
        syms.append(s)
    if not r900_syndromes_ok(syms):
        return None
    v = 0
    for s in syms[:16]:
        v = (v << 5) | s
    mid = (v >> 48) & 0xFFFFFFFF
    if mid == 0:
        return None
    cons = (v >> 8) & 0xFFFFFF
    proto = "R900"
    if bcd:
        h = f"{cons:x}"
        if h.isdigit():
            cons = int(h)
            proto = "R900BCD"
    return {"protocol": proto, "id": mid, "ert_type": None, "consumption": cons,
            "fields": {"unkn1": (v >> 40) & 0xFF, "no_use": (v >> 34) & 0x3F, "backflow": (v >> 32) & 3,
                       "unkn3": (v >> 6) & 3, "leak": (v >> 2) & 0xF, "leak_now": v & 3}}


# ---------------------------------------------------------------------------
# envelope demodulator (one burst at baseband)
# ---------------------------------------------------------------------------
def _local_peaks(score: np.ndarray, thr: float, sep: int, top: int) -> list[int]:
    idx = np.flatnonzero(score >= thr)
    if idx.size == 0:
        return []
    idx = idx[np.argsort(score[idx])[::-1]]
    out: list[int] = []
    for i in idx:
        if all(abs(int(i) - j) > sep for j in out):
            out.append(int(i))
            if len(out) >= top:
                break
    return out


def demod_envelope(a: np.ndarray, fs: float, bcd: bool = False, chip_rate: float = CHIP_RATE) -> list[dict]:
    """Every valid meter message in an envelope (|baseband|) sampled at fs.
    Returns message dicts with 'start' (sample index of the packet's first chip)."""
    a = np.asarray(a, np.float64)
    Lf = fs / chip_rate                          # samples per chip (fractional)
    Lc = max(1, int(round(Lf)))
    if a.size < 70 * Lc:
        return []
    cs = np.concatenate([[0.0], np.cumsum(a)])
    S = cs[Lc:] - cs[:-Lc]                       # S[n] = sum a[n:n+Lc]   (one chip of energy)
    m = S[:-Lc] - S[Lc:]                         # Manchester metric: >0 means chips 1,0 (bit 1)
    out: list[dict] = []
    seen: set = set()

    def bits_at(n0: int, nbits: int, ppm: float = 0.0):
        idx = n0 + np.round(np.arange(nbits) * 2 * Lf * (1 + 1e-6 * ppm)).astype(np.int64)
        if idx[-1] >= m.size or idx[0] < 0:
            return None
        return (m[idx] > 0).astype(np.uint8)

    def search(pre: np.ndarray, thr: float):
        p = pre.astype(np.float64) * 2 - 1
        offs = np.round(np.arange(pre.size) * 2 * Lf).astype(np.int64)
        span = int(offs[-1]) + 1
        if m.size <= span:
            return []
        n = m.size - span
        c = np.zeros(n)
        nrm = np.zeros(n)
        for pk, o in zip(p, offs):
            seg = m[o:o + n]
            c += pk * seg
            nrm += np.abs(seg)
        score = c / np.maximum(nrm, 1e-30)
        # only where there is energy (the bursts's own level, not noise)
        lvl = nrm / pre.size
        gate = 0.25 * float(np.percentile(lvl, 95)) if lvl.size else 0.0
        score = np.where(lvl >= gate, score, 0.0)
        return _local_peaks(score, thr, int(Lf), 6)

    def emit(msg, n0, nchips):
        if msg is None:
            return
        key = (msg["protocol"], msg["id"], msg["consumption"])
        if key in seen:
            return
        seen.add(key)
        msg["start"] = int(n0)
        on = a[n0:n0 + int(nchips * Lf)]
        msg["level"] = float(np.percentile(on, 75)) if on.size else 0.0
        out.append(msg)

    def try_near(n0, nbits, parser, ppms=(0.0,)):
        # a meter's clock may be off by ~100 ppm: over an IDM's 1472 chips that's a third of a chip
        for ppm in ppms:
            for d in (0, -1, 1, -2, 2):
                b = bits_at(n0 + d, nbits, ppm)
                if b is None:
                    continue
                msg = parser(b)
                if msg is not None:
                    return msg, n0 + d
        return None, n0

    for n0 in search(SCM_PRE, 0.8):
        msg, n1 = try_near(n0, SCM_BITS, parse_scm)
        emit(msg, n1, 2 * SCM_BITS)
    for n0 in search(SCMP_PRE, 0.85):
        msg, n1 = try_near(n0, SCMP_BITS, parse_scmplus)
        emit(msg, n1, 2 * SCMP_BITS)
    for n0 in search(IDM_PRE, 0.8):
        msg, n1 = try_near(n0, IDM_BITS, parse_idm, (0.0, 150.0, -150.0, 300.0, -300.0))
        emit(msg, n1, 2 * IDM_BITS)
    for n0 in search(R900_PRE, 0.8):
        for d in (0, -1, 1, -2, 2):
            base = n0 + d + 64 * Lf                      # first payload chip
            idx = np.round(base + np.arange(4 * R900_DIGITS) * Lf).astype(np.int64)
            if idx[0] < 0 or idx[-1] >= S.size:
                break
            ch = S[idx].reshape(R900_DIGITS, 4)
            ch = ch - ch.mean(axis=1, keepdims=True)
            # correlations with 1100, 1010, 1001; a negative one is the inverted pattern
            cor = np.stack([ch[:, 0] + ch[:, 1] - ch[:, 2] - ch[:, 3],
                            ch[:, 0] - ch[:, 1] + ch[:, 2] - ch[:, 3],
                            ch[:, 0] - ch[:, 1] - ch[:, 2] + ch[:, 3]], axis=1)
            k = np.argmax(np.abs(cor), axis=1)
            pos = cor[np.arange(R900_DIGITS), k] > 0
            digits = np.where(pos, k + 3, k)           # 1100->3 0011->0, 1010->4 0101->1, 1001->5 0110->2
            msg = parse_r900_digits(digits, bcd)
            if msg is not None:
                emit(msg, n0 + d, 64 + 4 * R900_DIGITS)
                break
    return out


# ---------------------------------------------------------------------------
# receiver
# ---------------------------------------------------------------------------
class _Burst:
    __slots__ = ("t0", "t1", "fw", "w", "n", "pmax")

    def __init__(self, t: int, f: float, w: float):
        self.t0 = self.t1 = t
        self.fw = f * w
        self.w = w
        self.n = 1
        self.pmax = w

    @property
    def f(self) -> float:
        return self.fw / max(self.w, 1e-30)


class MeterReceiver(QueuedReceiver):
    """Utility meter receiver over an IQ stream.

    fs: sample rate.  chans: plan_tuning()'s channel list (its first entry's "center"
    is the radio's centre frequency, so messages carry absolute frequencies), or the
    centre frequency itself.  take_events() returns decoded messages
    ({"kind": "meter", "protocol", "id", "ert_type", "commodity", "consumption", ...})
    and, for bursts that aren't a valid unencrypted meter message, {"kind": "other",
    "time", "freq_hz", "duration_ms", "level_db"} with no content at all."""

    THREAD_NAME = "meters"

    def __init__(self, fs: float, chans=None, threaded: bool = True, r900_bcd: bool = False):
        super().__init__(fs, threaded=False)
        if isinstance(chans, (int, float)):
            self.center = float(chans)
        elif chans:
            self.center = float(chans[0].get("center", 0.0))
        else:
            self.center = 0.0
        self.r900_bcd = bool(r900_bcd)
        fs = self.fs
        self.N = max(16, 2 ** int(round(math.log2(max(16.0, fs / 50e3)))))
        self.K = max(1, int(round(TICK_S * fs / self.N)))
        self.T = self.N * self.K                         # samples per tick
        self.tick_s = self.T / fs
        self.freqs = np.fft.fftshift(np.fft.fftfreq(self.N, 1 / fs))
        self.usable = np.abs(self.freqs) < 0.45 * fs
        self.win = np.hanning(self.N + 2)[1:-1].astype(np.float32)
        self.thr = 10 ** (DETECT_DB / 10)
        self.end_ticks = max(2, int(math.ceil(END_S / self.tick_s)))
        self.min_ticks = max(2, int(round(MIN_BURST_S / self.tick_s)))
        self.max_ticks = int(MAX_BURST_S / self.tick_s)
        self._pad = int(PAD_S * fs)
        self._floor: np.ndarray | None = None
        self._tail = np.zeros(0, np.complex64)
        self._tick_next = 0                              # absolute tick index of the next tick
        self._ring: deque = deque()
        self._ring_end = 0
        self._open: list[_Burst] = []
        self._recent: deque = deque()
        self._wall = time.time()
        self.counts = {"bursts": 0, "decoded": 0, "other": 0, "repeats": 0, "scm": 0, "scm+": 0, "idm": 0,
                       "r900": 0}
        self._threaded = threaded
        self._start_thread()

    # ---- stream ----------------------------------------------------------------------
    def _reset(self) -> None:
        for b in self._open:
            self._finish(b)
        self._open = []
        self._tail = np.zeros(0, np.complex64)
        self._ring.clear()
        self._ring_end += 10 * self.T
        self._tick_next = (self._ring_end + self.T - 1) // self.T

    def _work(self, x: np.ndarray, wall: float) -> None:
        self._wall = wall
        if not self._ring and self._ring_end < self._tick_next * self.T:
            self._ring_end = self._tick_next * self.T
        start = self._ring_end
        self._ring.append((start, x))
        self._ring_end = start + x.size
        buf = np.concatenate([self._tail, x]) if self._tail.size else x
        nt = buf.size // self.T
        if nt == 0:
            self._tail = buf.copy()
            return
        fr = buf[:nt * self.T].reshape(nt * self.K, self.N)
        self._tail = buf[nt * self.T:].copy()
        t_first = self._tick_next
        self._tick_next += nt
        F = np.fft.fft(fr * self.win, axis=1)
        P = (F.real * F.real + F.imag * F.imag).astype(np.float32)
        P = np.fft.fftshift(P.reshape(nt, self.K, self.N).mean(axis=1), axes=1)
        P[:, ~self.usable] = 0.0
        if self._floor is None:
            # a low percentile, so a burst in the very first block doesn't raise the floor
            q = float(ssig_stats.gamma.ppf(0.2, self.K) / self.K)
            fl = np.percentile(P, 20, axis=0) / q
            # and no bin starts far above the band's typical floor (a meter already sending)
            typ = float(np.median(fl[self.usable])) if self.usable.any() else float(np.median(fl))
            self._floor = np.maximum(np.minimum(fl, 4 * typ), 1e-20)
        act = P > self._floor * self.thr
        act[:, ~self.usable] = False
        # floor: follow the quiet ticks of every bin; slowly follow busy bins too (steady carriers)
        quiet = ~act
        nq = quiet.sum(axis=0)
        mq = np.where(nq > 0, (P * quiet).sum(axis=0) / np.maximum(nq, 1), self._floor)
        a = min(0.2, 0.02 * nt / 50)
        self._floor = np.where(nq > 0, (1 - a) * self._floor + a * mq, self._floor * (1 + a / 50))
        self._floor = np.maximum(self._floor, 1e-20)
        busy_t = np.flatnonzero(act.any(axis=1))
        for ti in busy_t:
            self._tick(t_first + int(ti), act[ti], P[ti])
            self._close_idle(t_first + int(ti))
        self._close_idle(t_first + nt - 1)
        self._trim()

    def _tick(self, t: int, row: np.ndarray, p: np.ndarray) -> None:
        bins = np.flatnonzero(row)
        if bins.size == 0:
            return
        brk = np.flatnonzero(np.diff(bins) > 2) + 1
        for grp in np.split(bins, brk):
            w = p[grp] / self._floor[grp]
            f = float((w * self.freqs[grp]).sum() / w.sum())
            wt = float(w.sum())
            best = None
            for b in self._open:
                if abs(b.f - f) < MATCH_HZ and (best is None or abs(b.f - f) < abs(best.f - f)):
                    best = b
            if best is None:
                self._open.append(_Burst(t, f, wt))
            else:
                if best.t1 != t:
                    best.n += 1
                best.t1 = t
                best.fw += f * wt
                best.w += wt
                best.pmax = max(best.pmax, wt)
            if best is not None and best.t1 - best.t0 > self.max_ticks:
                self._open.remove(best)
                hot = grp
                self._floor[hot] = np.maximum(self._floor[hot], p[hot])      # a carrier, not a meter

    def _close_idle(self, t_now: int) -> None:
        if not self._open:
            return
        keep = []
        for b in self._open:
            if t_now - b.t1 > self.end_ticks:
                self._finish(b)
            else:
                keep.append(b)
        self._open = keep

    def _trim(self) -> None:
        keep_from = self._ring_end - int((MAX_BURST_S + 0.02) * self.fs)
        if self._open:
            keep_from = min(keep_from, min(b.t0 for b in self._open) * self.T - self._pad)
        else:
            keep_from = max(keep_from, self._tick_next * self.T - self._pad - 4 * self.T)
        while self._ring and self._ring[0][0] + self._ring[0][1].size < keep_from:
            self._ring.popleft()

    def _samples(self, a: int, b: int) -> np.ndarray:
        parts = []
        for s, arr in self._ring:
            e = s + arr.size
            if e <= a or s >= b:
                continue
            parts.append(arr[max(a, s) - s:min(b, e) - s])
        if not parts:
            return np.zeros(0, np.complex64)
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    # ---- one burst -------------------------------------------------------------------
    def _finish(self, b: _Burst) -> None:
        if b.n < self.min_ticks:
            return
        self.counts["bursts"] += 1
        a0 = b.t0 * self.T - self._pad
        a1 = (b.t1 + 1) * self.T + self._pad
        x = self._samples(a0, a1)
        when = self._wall - max(0, self._ring_end - a1) / self.fs
        fc = b.f
        msgs: list[dict] = []
        lvl_db = None
        dur_s = (b.t1 - b.t0 + 1) * self.tick_s
        try:
            if dur_s >= MIN_PACKET_S:
                env, noise, fs_b = self._envelope(x, fc)
                msgs = demod_envelope(env, fs_b, self.r900_bcd)
                pk = float(np.percentile(env, 90)) if env.size else 0.0
                lvl_db = 20 * math.log10(pk + 1e-12)
        except Exception:                               # noqa: BLE001  never lose the stream for one burst
            import traceback
            traceback.print_exc()
            msgs = []
        f_abs = self.center + fc
        if not msgs:
            self.counts["other"] += 1
            self._emit([{"kind": "other", "time": when, "freq_hz": round(f_abs, -3),
                         "duration_ms": round(dur_s * 1e3, 1),
                         "level_db": None if lvl_db is None else round(lvl_db, 1)}])
            return
        evs = []
        for m in msgs:
            lv = m.pop("level", 0.0)
            m.pop("start", None)
            m["kind"] = "meter"
            m["time"] = when
            m["freq_hz"] = round(f_abs, -3)
            m["level_db"] = round(20 * math.log10(lv + 1e-12), 1)
            m["snr_db"] = round(20 * math.log10((lv + 1e-12) / (noise + 1e-12)), 1)
            m["commodity"] = commodity(m["protocol"], m.get("ert_type"))
            evs.append(m)
        self._emit(self._dedupe(evs))

    def _envelope(self, x: np.ndarray, fc: float) -> tuple[np.ndarray, float, float]:
        """|baseband| of the burst around fc, low-passed to LPF_HZ, at about FS_WORK.
        Done in the frequency domain: one FFT of the burst, keep the bins within
        LPF_HZ of fc (with a raised-cosine edge), and a short inverse FFT.
        Returns (envelope, noise level before the burst, its sample rate)."""
        n = x.size
        nf = sfft.next_fast_len(n)
        X = sfft.fft(x, nf)
        df = self.fs / nf
        M = sfft.next_fast_len(max(64, int(nf * FS_WORK / self.fs)))
        fs_b = M * df
        B = min(int(LPF_HZ / df), M // 2 - 1)
        k = np.arange(-B, B + 1)
        edge = np.clip((B - np.abs(k)) / max(1.0, 0.25 * B), 0.0, 1.0)
        taper = 0.5 - 0.5 * np.cos(np.pi * edge)
        kc = int(round(fc / df))
        Y = np.zeros(M, np.complex64)
        Y[k % M] = X[(kc + k) % nf] * taper
        z = sfft.ifft(Y) * (M / nf)
        z = z[:int(n * M / nf)]
        env = np.abs(z).astype(np.float32)
        lead = max(8, int(0.6 * PAD_S * fs_b))
        noise = float(np.median(env[:lead])) if env.size > lead else float(np.percentile(env, 10))
        return env, noise, fs_b

    def _dedupe(self, evs: list[dict]) -> list[dict]:
        now = time.monotonic()
        while self._recent and now - self._recent[0][0] > DEDUPE_S:
            self._recent.popleft()
        out = []
        for e in evs:
            key = (e["protocol"], e["id"], e["consumption"])
            if any(r[1] == key for r in self._recent):
                self.counts["repeats"] += 1
                continue
            self._recent.append((now, key))
            self.counts["decoded"] += 1
            p = e["protocol"].lower().replace("bcd", "")
            self.counts[p] = self.counts.get(p, 0) + 1
            out.append(e)
        return out

    def finish(self) -> None:
        self.flush()
        for b in self._open:
            self._finish(b)
        self._open = []

    def stats(self) -> dict:
        st = self.base_stats()
        floor_db = None
        if self._floor is not None and self.usable.any():
            f = float(np.median(self._floor[self.usable])) / (self.N * float((self.win ** 2).sum()))
            floor_db = round(10 * math.log10(f * self.N + 1e-30), 1)
        st.update(self.counts)
        st.update({"noise_floor_dbfs": floor_db, "center": self.center,
                   "lo": self.center - 0.45 * self.fs, "hi": self.center + 0.45 * self.fs})
        return st


# ---------------------------------------------------------------------------
# tracker (GUI side)
# ---------------------------------------------------------------------------
LOG_HEADER = ["date", "time", "protocol", "meter_id", "commodity", "ert_type", "reading", "change_since_first",
              "frequency_mhz", "level_db", "snr_db", "flags"]


def flags_text(protocol: str, f: dict) -> str:
    f = f or {}
    out = []
    if protocol == "SCM" and (f.get("tamper_phy") or f.get("tamper_enc")):
        out.append(f"tamper {f.get('tamper_phy', 0)}/{f.get('tamper_enc', 0)}")
    if protocol == "SCM+" and f.get("tamper") not in (None, "0000"):
        out.append(f"tamper {f['tamper']}")
    if protocol.startswith("R900"):
        if f.get("leak_now"):
            out.append("leak now")
        elif f.get("leak"):
            out.append(f"leak ({f['leak']})")
        if f.get("backflow"):
            out.append("backflow")
        if f.get("no_use"):
            out.append(f"no use ({f['no_use']})")
    return ", ".join(out)


class MeterTracker:
    """Meters heard this run (keyed by family + ID), a message log, the "other traffic"
    counters and, with log_dir set, a daily CSV of every reading
    (<log_dir>/meters_YYYY-MM-DD.csv)."""

    MAX_LOG = 5000

    def __init__(self, log_dir: str | None = None):
        self.lock = threading.RLock()
        self.meters: dict[tuple, dict] = {}
        self.log: deque = deque(maxlen=self.MAX_LOG)
        self.log_dir = log_dir
        self.logged = 0
        self.version = 0
        self.seq = 0
        self.counts = {"messages": 0, "other": 0}
        self.other_last: float | None = None
        self.other_by_mhz: dict[int, int] = {}

    @staticmethod
    def key_of(ev: dict) -> tuple:
        fam = "R900" if str(ev.get("protocol", "")).startswith("R900") else "ERT"
        return (fam, int(ev.get("id") or 0))

    def handle(self, ev: dict) -> None:
        with self.lock:
            self.version += 1
            t = float(ev.get("time") or time.time())
            if ev.get("kind") == "other":
                self.counts["other"] += 1
                self.other_last = t
                if ev.get("freq_hz"):
                    mhz = int(float(ev["freq_hz"]) // 1e6)
                    self.other_by_mhz[mhz] = self.other_by_mhz.get(mhz, 0) + 1
                return
            self.seq += 1
            e = dict(ev)
            e["seq"] = self.seq
            e["time"] = t
            e.setdefault("fields", {})
            self.counts["messages"] += 1
            k = self.key_of(e)
            d = self.meters.get(k)
            if d is None:
                d = {"key": k, "id": e.get("id"), "first_seen": t, "first_reading": e.get("consumption"),
                     "count": 0, "protocols": []}
                self.meters[k] = d
            d["count"] += 1
            d["last_seen"] = t
            d["reading"] = e.get("consumption")
            d["change"] = (e.get("consumption") or 0) - (d.get("first_reading") or 0)
            if e["protocol"] not in d["protocols"]:
                d["protocols"].append(e["protocol"])
            if e.get("ert_type") is not None or "ert_type" not in d:
                d["ert_type"] = e.get("ert_type")
            d["commodity"] = e.get("commodity") or commodity(e["protocol"], e.get("ert_type"))
            d["flags"] = flags_text(e["protocol"], e["fields"])
            for f in ("level_db", "snr_db", "freq_hz"):
                if e.get(f) is not None:
                    d[f] = e[f]
            e["change"] = d["change"]
            self.log.append(e)
        if self.log_dir:
            self._write(e, d)

    def _write(self, e: dict, d: dict) -> None:
        lt = time.localtime(e["time"])
        path = os.path.join(self.log_dir, f"meters_{time.strftime('%Y-%m-%d', lt)}.csv")
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            new_file = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new_file:
                    w.writerow(LOG_HEADER)
                w.writerow([time.strftime("%Y-%m-%d", lt), time.strftime("%H:%M:%S", lt), e["protocol"], e["id"],
                            d.get("commodity", ""), "" if e.get("ert_type") is None else e["ert_type"],
                            e.get("consumption"), e.get("change", 0),
                            f"{e['freq_hz'] / 1e6:.3f}" if e.get("freq_hz") else "",
                            "" if e.get("level_db") is None else e["level_db"],
                            "" if e.get("snr_db") is None else e["snr_db"], flags_text(e["protocol"], e["fields"])])
            self.logged += 1
        except OSError:
            pass

    def snapshot(self) -> dict:
        with self.lock:
            ms = []
            for d in self.meters.values():
                c = dict(d)
                c["protocols"] = list(d["protocols"])
                ms.append(c)
            ms.sort(key=lambda d: -d.get("last_seen", 0))
            return {"meters": ms, "log": list(self.log), "counts": dict(self.counts), "version": self.version,
                    "other_last": self.other_last, "other_by_mhz": dict(self.other_by_mhz)}

    def clear(self) -> None:
        with self.lock:
            self.meters.clear()
            self.log.clear()
            self.counts = dict.fromkeys(self.counts, 0)
            self.other_last = None
            self.other_by_mhz.clear()
            self.version += 1
