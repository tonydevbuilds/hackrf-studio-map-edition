"""P25 Phase 1 trunking control channel (C4FM, 4800 baud) receiver: HackRF IQ in,
decoded TSBKs (trunking signalling blocks) out.  Receive only.

What it does and does not do
----------------------------
* Decodes the *control channel* only: who talks on which talkgroup, on which
  voice frequency, and system identity (WACN, system id, NAC, RFSS, site,
  neighbour sites, band plan).
* Voice (IMBE) is not decoded.  Calls marked encrypted in the grant's service
  options are reported as encrypted and nothing else; nothing here ever tries
  to decrypt anything.  A TSBK with its "protected" bit set is reported as
  such and its contents are not interpreted.
* C4FM only.  Simulcast (LSM / CQPSK) control channels may decode poorly or
  not at all with this FM-discriminator front end.  Multi-block trunking
  (MBT, sent as PDUs) and manufacturer-specific TSBKs are counted, not parsed.

Signal chain
------------
1. Channelizer (shared, worker thread): the overlap-save filter bank from
   acars.py (one FFT per hop, 128 bins kept per channel), cut-off 9 kHz, so
   each control channel comes out at fs/D = 20-40 kHz (31.25 kHz at 2 Msps).
   The channel phase stays continuous across blocks, so FM demod is clean.
2. FM discriminator (Hz), then a one-symbol integrate-and-dump (boxcar of
   1/4800 s, fractional edge taps): the receive filter C4FM is specified for
   (the transmitter's inverse-sinc shaping makes the cascade a raised cosine).
3. Frame sync: sparse, normalised, DC-free correlation with the 24 sync
   symbols (0x5575F5FF77FF: all +-3) at every sample; peaks above 0.75 (or
   below -0.75: inverted spectrum) are refined to 1/8 sample.  The symbol
   levels and the frequency offset come from a least-squares fit of the 24
   sync samples (level = a*symbol + b), so tuning errors of a few kHz and
   polarity are absorbed per frame.
4. Symbols are read at t0 + k*T; every 36th dibit (35 mod 36, counted from
   the start of the sync) is a status symbol and is skipped.
5. NID: 64 bits = BCH(63,16,23) codeword of NAC(12)+DUID(4), plus a parity
   bit.  Decoded by maximum likelihood against all 65536 codewords (popcount),
   so up to 11 bit errors are corrected; the parity bit is ignored.
6. TSBK (DUID 7): 98 dibits per block, deinterleaved in 4-bit groups (49-entry
   block interleaver), 1/2-rate trellis (4-state, 16-point constellation)
   decoded by a soft-decision Viterbi, 12 bytes out, CRC-CCITT (poly 0x1021,
   init 0, inverted: CRC-16/GSM) over the first 10.  Up to three TSBKs per
   frame (LB bit marks the last).

Conventions re-implemented from TIA-102.BAAA/AABB/AABC descriptions as used
by the open-source OP25 and SDRTrunk projects (nothing pasted): dibit->symbol
map 01:+3 00:+1 10:-1 11:-3; trellis next_words table and the constellation
map; 49-group data interleave; TSBK field bit positions.  They are
self-consistent and round-trip with p25_modulate; they have NOT been checked
against an over-the-air recording in this project.
"""
from __future__ import annotations

import csv
import math
import threading
import time
from collections import deque

import numpy as np
from scipy import signal

from .acars import Channelizer as _AcarsChannelizer
from .acars import plan_tuning as _acars_plan_tuning
from .common import ChannelAfc

BAUD = 4800.0
DEV_UNIT = 600.0                       # Hz per symbol unit: +-1 -> +-600 Hz, +-3 -> +-1800 Hz
DEFAULT_RATES = (2e6, 2.4e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)

FRAME_SYNC = 0x5575F5FF77FF
DIBIT_TO_SYM = np.array([1.0, 3.0, -1.0, -3.0])          # index = dibit value (b1 b0)
SYNC_DIBITS = np.array([(FRAME_SYNC >> (46 - 2 * i)) & 3 for i in range(24)], np.int64)
SYNC_SYMS = DIBIT_TO_SYM[SYNC_DIBITS]

DUID_NAMES = {0x0: "HDU", 0x3: "TDU", 0x5: "LDU1", 0x7: "TSBK", 0xA: "LDU2", 0xC: "PDU", 0xF: "TDULC"}
STATUS_DIBIT = 3                        # outbound status symbol written by the modulator
TSBK_DIBITS = 98
MAX_TSBKS = 3


# --------------------------------------------------------------------------
# Dibit / status-symbol layout
# --------------------------------------------------------------------------
def data_positions(n_data: int, start: int = 0) -> np.ndarray:
    """Frame dibit positions of the data dibits number start..start+n_data-1 (status skipped)."""
    # data dibit j sits at position j + j // 35
    j = np.arange(start, start + n_data)
    return j + j // 35


def bits_to_dibits(bits) -> np.ndarray:
    b = np.asarray(bits, np.int64).reshape(-1, 2)
    return b[:, 0] * 2 + b[:, 1]


def dibits_to_bits(d) -> np.ndarray:
    d = np.asarray(d, np.int64)
    return np.stack([(d >> 1) & 1, d & 1], axis=1).ravel()


def slice_symbols(s) -> np.ndarray:
    """Normalised symbols (nominal +-1, +-3) -> dibits."""
    s = np.asarray(s)
    return np.where(s >= 0, np.where(s > 2, 1, 0), np.where(s < -2, 3, 2)).astype(np.int64)


# --------------------------------------------------------------------------
# NID: BCH(63,16,23)
# --------------------------------------------------------------------------
BCH_GEN = int("6331141367235453", 8)    # degree 47


def _bch_parity(info16: int) -> int:
    r = info16 << 47
    for i in range(62, 46, -1):
        if r >> i & 1:
            r ^= BCH_GEN << (i - 47)
    return r


def nid_encode(nac: int, duid: int) -> int:
    """64-bit NID: systematic BCH(63,16) codeword of NAC(12) DUID(4), then an even-parity bit."""
    info = ((nac & 0xFFF) << 4) | (duid & 0xF)
    cw = (info << 47) | _bch_parity(info)
    return (cw << 1) | (bin(cw).count("1") & 1)


def _all_codewords() -> np.ndarray:
    rows = np.array([(1 << (47 + b)) | _bch_parity(1 << b) for b in range(16)], np.uint64)
    m = np.arange(1 << 16, dtype=np.uint64)
    cw = np.zeros(1 << 16, np.uint64)
    for b in range(16):
        cw ^= np.where((m >> np.uint64(b)) & np.uint64(1), rows[b], np.uint64(0))
    return cw


_NID_CODEWORDS = _all_codewords()


def nid_decode(nid64: int) -> tuple[int, int, int]:
    """Returns (nac, duid, bit errors corrected in the 63-bit codeword)."""
    r = np.uint64((nid64 >> 1) & ((1 << 63) - 1))
    d = np.bitwise_count(_NID_CODEWORDS ^ r)
    i = int(np.argmin(d))
    return i >> 4, i & 0xF, int(d[i])


# --------------------------------------------------------------------------
# TSBK coding: CRC, trellis, interleave
# --------------------------------------------------------------------------
def crc_ccitt(data: bytes) -> int:
    """P25 TSBK/header CRC: poly 0x1021, init 0, output inverted (CRC-16/GSM)."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc ^ 0xFFFF


# next_words[state][input dibit] -> 4-bit output (two dibits), 1/2-rate trellis
TRELLIS = np.array([[0x2, 0xC, 0x1, 0xF],
                    [0xE, 0x0, 0xD, 0x3],
                    [0x9, 0x7, 0xA, 0x4],
                    [0x5, 0xB, 0x6, 0x8]], np.int64)
# expected bits of each branch, (state, input, 4): b1 b0 of the first dibit, then of the second
_OUT_BITS = np.stack([(TRELLIS >> k) & 1 for k in (3, 2, 1, 0)], axis=-1).astype(np.float64)

# transmitted 4-bit group j carries trellis output number INTERLEAVE[j]
INTERLEAVE = np.array([r + c for r in range(12) for c in (0, 13, 25, 37)] + [12], np.int64)


def trellis_encode(data12: bytes) -> np.ndarray:
    """12 bytes -> 98 dibits (interleaved), as sent on air."""
    bits = np.unpackbits(np.frombuffer(bytes(data12), np.uint8))
    ins = list(bits_to_dibits(bits)) + [0]
    state = 0
    words = np.zeros(49, np.int64)
    for i, d in enumerate(ins):
        words[i] = TRELLIS[state, d]
        state = d
    tx = words[INTERLEAVE]
    return np.stack([tx >> 2, tx & 3], axis=1).ravel()


def trellis_decode(syms) -> tuple[bytes, int]:
    """98 normalised received symbols (interleaved order) -> (12 bytes, symbol errors corrected)."""
    r = np.asarray(syms, np.float64)
    # soft bits per symbol (Gray map +3:01 +1:00 -1:10 -3:11): b1 is the sign, b0 "outer level";
    # positive soft value = bit 1.  Branch cost = sum of |soft| over the bits that disagree.
    soft = np.stack([-r, np.abs(r) - 2.0], axis=1).reshape(49, 4)
    sb = np.empty_like(soft)
    sb[INTERLEAVE] = soft
    hard = (sb > 0).astype(np.float64)
    mis = np.abs(hard[:, None, None, :] - _OUT_BITS[None])                 # (49, state, input, 4)
    bm = (mis * np.abs(sb)[:, None, None, :]).sum(-1)                      # (49, state, input)
    pm = np.array([0.0, 1e9, 1e9, 1e9])
    back = np.zeros((49, 4), np.int64)
    for i in range(49):
        cand = pm[:, None] + bm[i]
        back[i] = np.argmin(cand, axis=0)
        pm = cand[back[i], np.arange(4)]
    st = 0                                       # the flush dibit leaves the encoder in state 0
    ins = np.zeros(49, np.int64)
    for i in range(48, -1, -1):
        ins[i] = st
        st = back[i, st]
    data = bytes(np.packbits(dibits_to_bits(ins[:48])))
    hard = slice_symbols(np.asarray(syms))
    errs = int(np.count_nonzero(hard != trellis_encode(data)))
    return data, errs


# --------------------------------------------------------------------------
# TSBK fields
# --------------------------------------------------------------------------
OPCODES = {
    0x00: "Group voice channel grant", 0x02: "Group voice grant update",
    0x03: "Group voice grant update (explicit)", 0x04: "Unit-to-unit voice grant",
    0x05: "Unit-to-unit answer request", 0x06: "Unit-to-unit voice grant update",
    0x08: "Telephone interconnect grant", 0x09: "Telephone interconnect grant update",
    0x14: "Data channel grant", 0x15: "Data page request", 0x16: "Data channel announcement",
    0x18: "Status update", 0x1A: "Status query", 0x1C: "Message update", 0x1D: "Radio unit monitor",
    0x1F: "Call alert", 0x20: "Acknowledge", 0x21: "Queued", 0x24: "Extended function",
    0x27: "Deny", 0x28: "Group affiliation response", 0x29: "Secondary control channel (explicit)",
    0x2A: "Group affiliation query", 0x2B: "Location registration response",
    0x2C: "Unit registration response", 0x2D: "Unit registration command",
    0x2E: "Authentication command", 0x2F: "De-registration acknowledge",
    0x30: "TDMA sync broadcast", 0x31: "Authentication demand", 0x32: "Authentication response",
    0x33: "Identifier update (TDMA)", 0x34: "Identifier update (VHF/UHF)", 0x35: "Time and date",
    0x36: "Roaming address command", 0x37: "Roaming address update", 0x38: "System service broadcast",
    0x39: "Secondary control channel", 0x3A: "RFSS status broadcast", 0x3B: "Network status broadcast",
    0x3C: "Adjacent site status", 0x3D: "Identifier update", 0x3E: "Protection parameter broadcast",
}
REG_RESULT = {0: "accepted", 1: "failed", 2: "denied", 3: "refused"}


def channel_id(ident: int, number: int) -> int:
    """16-bit P25 channel: band-plan identifier (4 bits) + channel number (12 bits)."""
    return ((int(ident) & 0xF) << 12) | (int(number) & 0xFFF)


def channel_str(ch: int | None) -> str:
    return "" if ch is None else f"{(ch >> 12) & 0xF}-{ch & 0xFFF}"


def _service_options(v: int) -> dict:
    return {"emergency": bool(v & 0x80), "encrypted": bool(v & 0x40), "duplex": bool(v & 0x20),
            "packet": bool(v & 0x10), "priority": v & 0x7, "service_options": v}


def parse_tsbk(block: bytes) -> dict:
    """12-byte TSBK (CRC already checked) -> dict of fields.  Always has last, protected,
    opcode, mfid, name, kind."""
    b = bytes(block)
    v = int.from_bytes(b[:10], "big")

    def f(start: int, n: int) -> int:
        return (v >> (80 - start - n)) & ((1 << n) - 1)

    op = b[0] & 0x3F
    d: dict = {"last": bool(b[0] & 0x80), "protected": bool(b[0] & 0x40), "opcode": op, "mfid": b[1],
               "name": OPCODES.get(op, f"Opcode 0x{op:02X}"), "kind": "other"}
    if d["protected"]:
        d.update(kind="protected", name="Protected TSBK (contents not readable)")
        return d
    if d["mfid"] not in (0x00, 0x01):
        d.update(kind="vendor", name=f"Manufacturer-specific (MFID 0x{d['mfid']:02X}) opcode 0x{op:02X}")
        return d
    if op == 0x00:
        d.update(_service_options(f(16, 8)))
        d.update(kind="grant", channel=f(24, 16), talkgroup=f(40, 16), source=f(56, 24))
    elif op == 0x02:
        d.update(kind="grant_update", channel=f(16, 16), talkgroup=f(32, 16),
                 channel_b=f(48, 16), talkgroup_b=f(64, 16))
    elif op == 0x03:
        d.update(_service_options(f(16, 8)))
        d.update(kind="grant_update", channel=f(32, 16), channel_up=f(48, 16), talkgroup=f(64, 16))
    elif op == 0x28:
        d.update(kind="affiliation", local=not bool(f(16, 1)), result=REG_RESULT[f(22, 2)],
                 announce_group=f(24, 16), talkgroup=f(40, 16), unit=f(56, 24))
    elif op == 0x2C:
        d.update(kind="registration", result=REG_RESULT[f(18, 2)], system_id=f(20, 12),
                 unit_id=f(32, 24), unit=f(56, 24))
    elif op == 0x3A:
        d.update(kind="rfss_status", lra=f(16, 8), active=bool(f(27, 1)), system_id=f(28, 12),
                 rfss=f(40, 8), site=f(48, 8), channel=f(56, 16), service_class=f(72, 8))
    elif op == 0x3B:
        d.update(kind="net_status", lra=f(16, 8), wacn=f(24, 20), system_id=f(44, 12),
                 channel=f(56, 16), service_class=f(72, 8))
    elif op == 0x3C:
        d.update(kind="adjacent", lra=f(16, 8), flags=f(24, 4), system_id=f(28, 12), rfss=f(40, 8),
                 site=f(48, 8), channel=f(56, 16), service_class=f(72, 8))
    elif op == 0x3D:
        sign = 1 if f(29, 1) else -1
        d.update(kind="iden", ident=f(16, 4), vhf_uhf=False, bandwidth=f(20, 9) * 125.0,
                 tx_offset=sign * f(30, 8) * 250e3, spacing=f(38, 10) * 125.0, base=f(48, 32) * 5.0)
    elif op == 0x34:
        sign = 1 if f(24, 1) else -1
        spacing = f(38, 10) * 125.0
        bw = {4: 6.25e3, 5: 12.5e3}.get(f(20, 4), 0.0)
        d.update(kind="iden", ident=f(16, 4), vhf_uhf=True, bandwidth=bw,
                 tx_offset=sign * f(25, 13) * spacing, spacing=spacing, base=f(48, 32) * 5.0)
    return d


def encode_tsbk(opcode: int, payload, mfid: int = 0, last: bool = True, protected: bool = False) -> bytes:
    """12-byte TSBK: LB/P/opcode, MFID, 8 argument bytes (bytes or a 64-bit int), CRC."""
    if isinstance(payload, int):
        payload = payload.to_bytes(8, "big")
    payload = bytes(payload).ljust(8, b"\0")[:8]
    head = bytes([(0x80 if last else 0) | (0x40 if protected else 0) | (opcode & 0x3F), mfid & 0xFF])
    body = head + payload
    crc = crc_ccitt(body)
    return body + bytes([crc >> 8, crc & 0xFF])


def _pack(*fields) -> int:
    """fields: (value, nbits) from octet 2 on, 64 bits in all."""
    v, n = 0, 0
    for val, bits in fields:
        v = (v << bits) | (int(val) & ((1 << bits) - 1))
        n += bits
    assert n == 64, n
    return v


def _opts(encrypted=False, emergency=False, priority=4) -> int:
    return (0x80 if emergency else 0) | (0x40 if encrypted else 0) | (priority & 7)


def tsbk_group_grant(talkgroup, source, channel, encrypted=False, emergency=False, priority=4, last=True):
    return encode_tsbk(0x00, _pack((_opts(encrypted, emergency, priority), 8), (channel, 16), (talkgroup, 16),
                                   (source, 24)), last=last)


def tsbk_grant_update(channel, talkgroup, channel_b=None, talkgroup_b=None, last=True):
    if channel_b is None:
        channel_b, talkgroup_b = channel, talkgroup
    return encode_tsbk(0x02, _pack((channel, 16), (talkgroup, 16), (channel_b, 16), (talkgroup_b, 16)), last=last)


def tsbk_grant_update_exp(channel, channel_up, talkgroup, encrypted=False, emergency=False, priority=4,
                          last=True):
    return encode_tsbk(0x03, _pack((_opts(encrypted, emergency, priority), 8), (0, 8), (channel, 16),
                                   (channel_up, 16), (talkgroup, 16)), last=last)


def tsbk_unit_reg_rsp(unit, system_id, unit_id=None, result=0, last=True):
    return encode_tsbk(0x2C, _pack((0, 2), (result, 2), (system_id, 12), (unit if unit_id is None else unit_id, 24),
                                   (unit, 24)), last=last)


def tsbk_group_aff_rsp(unit, talkgroup, announce_group=None, result=0, local=True, last=True):
    return encode_tsbk(0x28, _pack((0 if local else 1, 1), (0, 5), (result, 2),
                                   (talkgroup if announce_group is None else announce_group, 16),
                                   (talkgroup, 16), (unit, 24)), last=last)


def tsbk_rfss_status(system_id, rfss, site, channel, lra=0, service_class=0x70, active=True, last=True):
    return encode_tsbk(0x3A, _pack((lra, 8), (0, 3), (1 if active else 0, 1), (system_id, 12), (rfss, 8),
                                   (site, 8), (channel, 16), (service_class, 8)), last=last)


def tsbk_net_status(wacn, system_id, channel, lra=0, service_class=0x70, last=True):
    return encode_tsbk(0x3B, _pack((lra, 8), (wacn, 20), (system_id, 12), (channel, 16), (service_class, 8)),
                       last=last)


def tsbk_adjacent(system_id, rfss, site, channel, lra=0, service_class=0x70, flags=0x1, last=True):
    return encode_tsbk(0x3C, _pack((lra, 8), (flags, 4), (system_id, 12), (rfss, 8), (site, 8), (channel, 16),
                                   (service_class, 8)), last=last)


def tsbk_iden_up(ident, base_hz, spacing_hz, tx_offset_hz, bw_hz=12.5e3, last=True):
    """Identifier update (700/800/900 MHz style): offsets in 250 kHz steps."""
    off = int(round(abs(tx_offset_hz) / 250e3))
    return encode_tsbk(0x3D, _pack((ident, 4), (round(bw_hz / 125.0), 9), (1 if tx_offset_hz >= 0 else 0, 1),
                                   (off, 8), (round(spacing_hz / 125.0), 10), (round(base_hz / 5.0), 32)),
                       last=last)


def tsbk_iden_up_vu(ident, base_hz, spacing_hz, tx_offset_hz, bw_hz=12.5e3, last=True):
    """Identifier update for VHF/UHF: the offset is in channel spacings."""
    off = int(round(abs(tx_offset_hz) / spacing_hz))
    return encode_tsbk(0x34, _pack((ident, 4), (5 if bw_hz > 9e3 else 4, 4), (1 if tx_offset_hz >= 0 else 0, 1),
                                   (off, 13), (round(spacing_hz / 125.0), 10), (round(base_hz / 5.0), 32)),
                       last=last)


class BandPlan:
    """Channel identifier table from identifier updates: channel id -> downlink Hz."""

    def __init__(self):
        self.idens: dict[int, dict] = {}

    def update(self, msg: dict) -> bool:
        if msg.get("kind") != "iden":
            return False
        new = {k: msg[k] for k in ("ident", "base", "spacing", "tx_offset", "bandwidth", "vhf_uhf")}
        changed = self.idens.get(msg["ident"]) != new
        self.idens[msg["ident"]] = new
        return changed

    def freq(self, ch: int | None) -> float | None:
        if ch is None:
            return None
        e = self.idens.get((ch >> 12) & 0xF)
        if e is None or not e["spacing"]:
            return None
        return e["base"] + (ch & 0xFFF) * e["spacing"]


# --------------------------------------------------------------------------
# Frame building and C4FM modulation (test signals)
# --------------------------------------------------------------------------
def build_frame(tsbks, nac: int = 0x293, pad: bool = True) -> np.ndarray:
    """Dibits of one TSBK frame (sync, NID, 1-3 TSBKs, status symbols, null padding
    to a whole number of 36-dibit microslots).  tsbks: 12-byte blocks; the LB bit
    of every block but the last is cleared, the last one's set (CRC redone)."""
    blocks = [bytes(t) for t in tsbks][:MAX_TSBKS]
    if not blocks:
        raise ValueError("no TSBKs")
    fixed = []
    for i, t in enumerate(blocks):
        first = (t[0] & 0x7F) | (0x80 if i == len(blocks) - 1 else 0)
        body = bytes([first]) + t[1:10]
        crc = crc_ccitt(body)
        fixed.append(body + bytes([crc >> 8, crc & 0xFF]))
    nid = nid_encode(nac, 0x7)
    nid_d = np.array([(nid >> (62 - 2 * i)) & 3 for i in range(32)], np.int64)
    data = np.concatenate([SYNC_DIBITS, nid_d] + [trellis_encode(t) for t in fixed])
    n_data = data.size
    total = n_data + (n_data - 1) // 35
    if pad:
        total = -(-total // 36) * 36
    out = np.zeros(total, np.int64)
    pos = np.arange(total)
    st = (pos % 36) == 35
    out[st] = STATUS_DIBIT
    dp = data_positions(n_data)
    out[dp] = data
    return out


def _tx_pulse(sps: int, span: int = 8) -> np.ndarray:
    """C4FM frequency pulse at sps samples/symbol: raised cosine (alpha 0.2) times the
    inverse-sinc shaping filter; p(0)=1-ish after the receiver's integrate-and-dump."""
    nfft = 4096
    fsr = sps * BAUD
    f = np.abs(np.fft.fftfreq(nfft, 1.0 / fsr))
    T = 1.0 / BAUD
    a = 0.2
    f1, f2 = (1 - a) / (2 * T), (1 + a) / (2 * T)
    rc = np.where(f <= f1, 1.0, np.where(f >= f2, 0.0, 0.5 * (1 + np.cos(np.pi * T / a * (f - f1)))))
    x = np.pi * f * T
    hs = np.where(x > 1e-9, x / np.sin(np.where(x > 1e-9, x, 1.0)), 1.0)
    hs = np.where(f < f2, hs, 0.0)
    h = np.real(np.fft.ifft(rc * hs * T)) * fsr
    h = np.fft.fftshift(h)
    c = nfft // 2
    half = span * sps // 2
    h = h[c - half:c + half + 1] * np.kaiser(2 * half + 1, 4.0)
    return h


def c4fm_frequency(dibits, sps: int = 10, baud_error: float = 0.0) -> np.ndarray:
    """Instantaneous frequency (Hz) at sps*BAUD samples/s for a dibit stream."""
    syms = DIBIT_TO_SYM[np.asarray(dibits, np.int64)] * DEV_UNIT
    imp = np.zeros(syms.size * sps)
    imp[::sps] = syms
    fr = np.convolve(imp, _tx_pulse(sps), mode="same")
    if baud_error:
        n = fr.size
        t_new = np.arange(int(n / (1 + baud_error))) * (1 + baud_error)
        fr = np.interp(t_new, np.arange(n), fr)
    return fr


def p25_modulate(frames, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, nac: int = 0x293,
                 lead_s: float = 0.02, tail_s: float = 0.02, baud_error: float = 0.0,
                 snr_db: float | None = None, rng=None) -> np.ndarray:
    """C4FM control-channel test signal, complex64 IQ at fs with the carrier at offset_hz.

    frames: list; each item is one TSBK (12 bytes, or a dict {"opcode":..,"payload":..}
    for encode_tsbk) or a list/tuple of up to 3 of them sent in one frame.  Frames
    are sent back to back, with lead_s / tail_s of random (idle-looking) symbols
    around them, so the carrier is continuous like a real control channel.
    snr_db: add complex white noise for that SNR measured in a 12.5 kHz channel."""
    rng = rng if rng is not None else np.random.default_rng()
    parts = [rng.integers(0, 4, int(lead_s * BAUD))]
    for fr in frames:
        items = fr if isinstance(fr, (list, tuple)) else [fr]
        blocks = [encode_tsbk(**it) if isinstance(it, dict) else bytes(it) for it in items]
        parts.append(build_frame(blocks, nac))
    parts.append(rng.integers(0, 4, int(tail_s * BAUD) + 8))
    dib = np.concatenate(parts)
    sps = 10
    fsi = sps * BAUD
    fr = c4fm_frequency(dib, sps, baud_error)
    ph = 2 * np.pi * np.cumsum(fr) / fsi
    n_out = int(fr.size * fs / fsi)
    t = np.arange(n_out) / fs
    phase = np.interp(t * fsi, np.arange(fr.size), ph) + 2 * np.pi * offset_hz * t + rng.uniform(0, 2 * np.pi)
    x = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    if snr_db is not None:
        p_noise_chan = amplitude ** 2 / 10 ** (snr_db / 10)
        sigma = math.sqrt(p_noise_chan * fs / 12.5e3 / 2)
        x += (rng.normal(0, sigma, n_out) + 1j * rng.normal(0, sigma, n_out)).astype(np.complex64)
    return x


# example system for tests and the simulator (made up)
SIM_SYSTEM = {"nac": 0x293, "wacn": 0xBEE00, "system_id": 0x3A1, "rfss": 1, "site": 5}
SIM_IDEN = dict(ident=1, base_hz=851.00625e6, spacing_hz=6.25e3, tx_offset_hz=-45e6)


def example_frames(k: int = 0) -> list:
    """A few seconds' worth of typical control-channel traffic (frames for p25_modulate):
    system broadcasts, a band plan and a rotating set of group calls (one of them
    encrypted).  Talkgroups and unit ids are made up."""
    s = SIM_SYSTEM
    cc = channel_id(1, 1)                                     # 851.0125 MHz
    calls = [(1001, 1234501, 160, False), (1002, 1234502, 200, False), (2001, 1234503, 240, True),
             (1003, 1234504, 280, False)]
    tg, src, num, enc = calls[k % len(calls)]
    tg2, src2, num2, enc2 = calls[(k + 1) % len(calls)]
    ch, ch2 = channel_id(1, num), channel_id(1, num2)
    return [
        [tsbk_iden_up(**SIM_IDEN), tsbk_net_status(s["wacn"], s["system_id"], cc)],
        tsbk_rfss_status(s["system_id"], s["rfss"], s["site"], cc),
        tsbk_group_grant(tg, src, ch, encrypted=enc),
        [tsbk_grant_update(ch, tg), tsbk_adjacent(s["system_id"], 1, 6, channel_id(1, 41))],
        tsbk_group_grant(tg2, src2, ch2, encrypted=enc2),
        tsbk_unit_reg_rsp(1234599, s["system_id"]),
        tsbk_grant_update(ch, tg, ch2, tg2),
    ]


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.3 s of control channel at 0 Hz offset for the simulator (SimulatedSource._add_bursts)."""
    return p25_modulate(example_frames(k), fs, 0.0, amplitude=1.0, nac=SIM_SYSTEM["nac"],
                        rng=np.random.default_rng(abs(int(k))))


# --------------------------------------------------------------------------
# Tuning plan
# --------------------------------------------------------------------------
def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4
                ) -> tuple[float, float, list[dict]]:
    """Centre frequency and the lowest sample rate that holds every control channel
    (Hz, or dicts with "freq") at least dc_guard from the DC spike.  Returns
    (centre_hz, fs, channels with "freq_offset").  Raises ValueError if they don't fit."""
    chans = []
    for c in control_freqs:
        d = dict(c) if isinstance(c, dict) else {"freq": float(c)}
        d.setdefault("label", f"P25 {d['freq'] / 1e6:.5f} MHz")
        chans.append(d)
    return _acars_plan_tuning(chans, rates, dc_guard=dc_guard, edge=edge)


# --------------------------------------------------------------------------
# Per-channel demodulator
# --------------------------------------------------------------------------
class _Channelizer(_AcarsChannelizer):
    CUTOFF = 9e3


def _boxcar(sps: float) -> np.ndarray:
    """Integrate-and-dump over one symbol at a fractional samples/symbol."""
    half = sps / 2.0
    m = int(math.ceil(half))
    j = np.arange(-m, m + 1, dtype=np.float64)
    w = np.clip(np.minimum(j + 0.5, half) - np.maximum(j - 0.5, -half), 0.0, None)
    return w / w.sum()


class _Channel:
    SYNC_THRESHOLD = 0.75
    MAX_NID_ERRORS = 11
    CHUNK_S = 0.05                      # search for syncs once this much new signal is in

    def __init__(self, fs: float, cfg: dict, index: int):
        self.fs = fs
        self.cfg = cfg
        self.index = index
        self.freq = float(cfg.get("freq", 0.0))
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.label = str(cfg.get("label", f"P25 {self.freq / 1e6:.5f} MHz"))
        self.sps = fs / BAUD
        self.h = _boxcar(self.sps).astype(np.float32)
        self.dk = np.round(np.arange(24) * self.sps).astype(np.int64)
        s = SYNC_SYMS - SYNC_SYMS.mean()
        self.tmpl = s
        self.tnorm = float(np.sqrt((s ** 2).sum()))
        self.n_min = int(math.ceil((24 + 32 + TSBK_DIBITS + 6) * self.sps)) + 4
        self.n_full = int(math.ceil((24 + 32 + MAX_TSBKS * TSBK_DIBITS + 12) * self.sps)) + 4
        self.plan = BandPlan()
        self.messages: list[dict] = []
        self.counts = {"frames": 0, "tsbks": 0, "crc_errors": 0, "corrected": 0, "nid_failed": 0}
        self.duids: dict[str, int] = {}
        self.nac = None
        self.level_db = None
        self.snr_db = None
        self.last_t = 0.0
        self.cpu = 0.0
        self._reset()

    def _reset(self):
        self.z_last = None
        self.zi = np.zeros(self.h.size - 1, np.float32)
        self.f = np.zeros(0, np.float32)
        self.pw = np.zeros(0, np.float32)
        self.search_from = 0                 # index into self.f
        self.pending = 0

    def gap(self) -> None:
        self._search(time.time(), final=True)
        self._reset()

    def feed(self, z: np.ndarray, now: float) -> None:
        t0 = time.thread_time()
        if z.size == 0:
            return
        prev = z[:1] if self.z_last is None else np.array([self.z_last], np.complex64)
        zz = np.concatenate([prev, z])
        d = np.angle(zz[1:] * np.conj(zz[:-1])).astype(np.float32) * np.float32(self.fs / (2 * np.pi))
        self.z_last = z[-1]
        y, self.zi = signal.lfilter(self.h, [1.0], d, zi=self.zi)
        p = (z.real * z.real + z.imag * z.imag).astype(np.float32)
        self.f = np.concatenate([self.f, y.astype(np.float32)])
        self.pw = np.concatenate([self.pw, p])
        self.pending += z.size
        if self.pending >= self.CHUNK_S * self.fs:
            self._search(now, final=False)
            self.pending = 0
        self.cpu += time.thread_time() - t0

    # ---- sync search ------------------------------------------------------------------
    def _search(self, now: float, final: bool) -> None:
        f = self.f
        end = f.size - (self.n_min if final else self.n_full)
        start = self.search_from
        if end > start:
            L = end - start
            A = np.zeros(L, np.float64)
            S1 = np.zeros(L, np.float64)
            S2 = np.zeros(L, np.float64)
            f2 = f.astype(np.float64)
            for k in range(24):
                seg = f2[start + self.dk[k]:start + self.dk[k] + L]
                A += self.tmpl[k] * seg
                S1 += seg
                S2 += seg * seg
            var = np.maximum(S2 - S1 * S1 / 24.0, 1e-9)
            c = A / (self.tnorm * np.sqrt(var))
            ac = np.abs(c)
            cand = np.flatnonzero(ac >= self.SYNC_THRESHOLD)
            pos = start
            w = int(math.ceil(self.sps))
            for i in cand:
                i = int(i) + start
                if i < pos:
                    continue
                lo = i - start
                pk = lo + int(np.argmax(ac[lo:lo + w + 1]))
                n = pk + start
                pos = self._frame(n, now, final)
            self.search_from = max(pos, end)
        # drop what can't be needed again
        cut = min(self.search_from, f.size)
        if cut > 0:
            self.f = self.f[cut:]
            self.pw = self.pw[cut:]
            self.search_from -= cut

    def _sample(self, t0: float, positions) -> np.ndarray:
        x = t0 + np.asarray(positions, np.float64) * self.sps
        return np.interp(x, np.arange(self.f.size), self.f)

    def _frame(self, n: int, now: float, final: bool) -> int:
        """Try a frame whose sync starts near sample n; returns where to search next."""
        f = self.f
        # fine timing: best normalised correlation over +-1 sample in 1/8 steps
        best, t0 = -1.0, float(n)
        for dt in np.arange(-1.0, 1.0001, 0.125):
            v = self._sample(n + dt, np.arange(24))
            v = v - v.mean()
            c = abs(float(np.dot(v, self.tmpl))) / (self.tnorm * (float(np.sqrt((v * v).sum())) + 1e-9))
            if c > best:
                best, t0 = c, n + dt
        sv = self._sample(t0, np.arange(24))
        a, b = np.polyfit(SYNC_SYMS, sv, 1)
        if not (150.0 < abs(a) < 1500.0):
            return n + 1
        resid = sv - (a * SYNC_SYMS + b)
        snr = 10 * math.log10(max(a * a * 5.0, 1e-9) / max(float(np.mean(resid ** 2)), 1e-9))

        def syms(first_data: int, count: int) -> np.ndarray | None:
            p = data_positions(count, first_data)
            if t0 + (p[-1] + 1) * self.sps + self.h.size >= f.size:
                return None
            return (self._sample(t0, p) - b) / a

        nid_s = syms(24, 32)
        if nid_s is None:
            return n
        nid_d = slice_symbols(nid_s)
        nid = 0
        for d in nid_d:
            nid = (nid << 2) | int(d)
        nac, duid, nerr = nid_decode(nid)
        if nerr > self.MAX_NID_ERRORS or duid not in DUID_NAMES:
            self.counts["nid_failed"] += 1
            return n + 1
        self.counts["frames"] += 1
        name = DUID_NAMES[duid]
        self.duids[name] = self.duids.get(name, 0) + 1
        i_end = int(t0 + 120 * self.sps)
        seg = self.pw[max(0, int(t0)):max(int(t0) + 1, i_end)]
        level = 10 * math.log10(float(seg.mean()) + 1e-20) if seg.size else None
        if duid != 0x7:
            self.nac = nac
            return int(t0 + 56 * self.sps)
        used = 56
        for blk in range(MAX_TSBKS):
            s = syms(used, TSBK_DIBITS)
            if s is None:
                break
            used += TSBK_DIBITS
            data, nfix = trellis_decode(s)
            if crc_ccitt(data[:10]) != int.from_bytes(data[10:12], "big"):
                self.counts["crc_errors"] += 1
                break
            self.counts["tsbks"] += 1
            if nfix:
                self.counts["corrected"] += 1
            self.nac = nac
            self.level_db, self.snr_db, self.last_t = level, snr, now
            m = parse_tsbk(data)
            m.update(time=now, freq=self.freq, label=self.label, nac=nac, duid=duid, block=blk,
                     corrected=nfix, nid_errors=nerr, level_db=None if level is None else round(level, 1),
                     snr_db=round(snr, 1), raw=data.hex())
            self.plan.update(m)
            for key, out in (("channel", "voice_freq"), ("channel_b", "voice_freq_b")):
                if m.get(key) is not None and m.get("kind") in ("grant", "grant_update"):
                    m[out] = self.plan.freq(m[key])
            self.messages.append(m)
            if m["last"]:
                break
        last_pos = used + (used - 1) // 35
        return int(t0 + last_pos * self.sps)


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class P25Receiver:
    """P25 Phase 1 control-channel receiver for one or more channels inside the IQ stream.

    channels: [{"freq": Hz (reported), "freq_offset": Hz from the IQ centre, "label": str}]
    process(iq) (radio thread) only queues a copy; a worker thread demodulates.
    threaded=False decodes inside process()."""

    MAX_QUEUE_BYTES = 128 << 20

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True):
        if not channels:
            raise ValueError("no channels")
        self.fs = float(fs)
        for c in channels:
            if abs(float(c.get("freq_offset", 0.0))) > 0.48 * self.fs:
                raise ValueError(f"channel {c.get('freq')} is outside the tuned band")
        self.chz = _Channelizer(fs, [float(c.get("freq_offset", 0.0)) for c in channels])
        self.channels = [_Channel(self.chz.fs_out, c, i) for i, c in enumerate(channels)]
        self.afc = ChannelAfc(self.chz, [c.get("freq", 0.0) for c in channels])
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._msgs: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu = 0.0
        self._cpu_q = 0.0
        self._sig_s = 0.0
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="p25", daemon=True)
            self._thread.start()

    # ---- radio thread --------------------------------------------------------------
    def process(self, iq) -> None:
        if iq is None or len(iq) == 0 or self._stop:
            return
        if self._thread is None:
            self._work(np.asarray(iq, np.complex64))
            return
        t0 = time.thread_time()
        x = np.array(iq, dtype=np.complex64, copy=True)
        with self._lock:
            self._q.append(x)
            self._q_bytes += x.nbytes
            if self._q_bytes > self.MAX_QUEUE_BYTES:
                while self._q and self._q_bytes > self.MAX_QUEUE_BYTES // 2:
                    it = self._q.popleft()
                    if isinstance(it, np.ndarray):
                        self._q_bytes -= it.nbytes
                        self.dropped += 1
                self._q.appendleft("gap")
            self._cpu_q += time.thread_time() - t0
            self._cv.notify()

    def gap(self) -> None:
        """Samples were lost (or the radio retuned) before the next block."""
        if self._stop:
            return
        if self._thread is None:
            self._do_gap()
            return
        with self._lock:
            self._q.append("gap")
            self._cv.notify()

    def _do_gap(self) -> None:
        self.chz.reset()
        for ch in self.channels:
            ch.gap()
        self._collect()

    # ---- worker ----------------------------------------------------------------------
    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    self._cv.wait(0.5)
                if self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    return
                item = self._q.popleft()
                if isinstance(item, np.ndarray):
                    self._q_bytes -= item.nbytes
                self._busy = True
            try:
                if isinstance(item, str):
                    self._do_gap()
                else:
                    self._work(item)
            except Exception:                    # never let one bad block kill the receiver
                import traceback
                traceback.print_exc()
                self._do_gap()

    def _work(self, x: np.ndarray) -> None:
        t0 = time.thread_time()
        now = time.time()
        y = self.chz.process(x)
        self._cpu += time.thread_time() - t0
        if y.shape[1]:
            for i, ch in enumerate(self.channels):
                ch.feed(y[i], now)
            self.afc.feed(y, [i for i, ch in enumerate(self.channels) if ch.messages])
        self._sig_s += x.size / self.fs
        self._collect()

    def _collect(self) -> None:
        out = []
        for ch in self.channels:
            if ch.messages:
                out += ch.messages
                ch.messages = []
        if out:
            with self._lock:
                self._msgs += out

    # ---- GUI side ----------------------------------------------------------------------
    def take_messages(self) -> list[dict]:
        """Decoded TSBKs (CRC checked) since the last call, oldest first."""
        with self._lock:
            out, self._msgs = self._msgs, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued is decoded, then decode what's left in the buffers."""
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)
        self.gap()
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)

    def stats(self) -> dict:
        now = time.time()
        chans = []
        for ch in self.channels:
            d = dict(ch.counts)
            d.update(freq=ch.freq, freq_offset=ch.offset, label=ch.label,
                     nac=ch.nac, duids=dict(ch.duids), level_db=None if ch.level_db is None else round(ch.level_db, 1),
                     snr_db=ch.snr_db, last_message=ch.last_t or None,
                     locked=bool(ch.last_t and now - ch.last_t < 3.0))
            chans.append(d)
        cpu = self._cpu + self._cpu_q + sum(c.cpu for c in self.channels)
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        return {"channels": chans,
                "frames": sum(c["frames"] for c in chans),
                "tsbks": sum(c["tsbks"] for c in chans),
                "crc_errors": sum(c["crc_errors"] for c in chans),
                "corrected": sum(c["corrected"] for c in chans),
                "locked": any(c["locked"] for c in chans),
                "cpu_s_per_s": round(cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                "signal_s": round(self._sig_s, 2),
                "backlog_s": round(backlog, 3),
                "dropped_blocks": self.dropped,
                "fs": self.fs, "channel_rate": self.chz.fs_out, "afc_hz": round(self.chz.shift_hz)}

    def close(self) -> None:
        """Stops the worker; process() and gap() do nothing afterwards."""
        self._stop = True
        if self._thread is not None:
            with self._cv:
                self._q.clear()
                self._q_bytes = 0
                self._cv.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None


# --------------------------------------------------------------------------
# Tracker (GUI side)
# --------------------------------------------------------------------------
def _hex(v, n) -> str:
    return "" if v is None else f"{int(v):0{n}X}"


class TrunkTracker:
    """System identity, talkgroup activity, call log and talkgroup names.  Thread safe.

    A call is a group voice grant (or a grant update for a talkgroup/channel not
    heard in the last CALL_GAP_S seconds); later grants and updates for the same
    talkgroup on the same channel extend it.  Encryption comes only from the
    grant's service options (updates without options inherit it)."""

    CALL_GAP_S = 4.0
    MAX_CALLS = 5000

    def __init__(self):
        self.lock = threading.Lock()
        self.version = 0
        self.names: dict[int, str] = {}
        self._init()

    def _init(self):
        self.system: dict = {}
        self.neighbors: dict[tuple, dict] = {}
        self.plan = BandPlan()
        self.talkgroups: dict[int, dict] = {}
        self.calls: deque = deque(maxlen=self.MAX_CALLS)
        self._active: dict[tuple, dict] = {}
        self.seq = 0
        self.counts = {"tsbks": 0, "grants": 0, "calls": 0, "encrypted_calls": 0, "registrations": 0,
                       "affiliations": 0, "other": 0}

    def clear(self) -> None:
        """Forgets activity and system info; keeps the talkgroup names."""
        with self.lock:
            self._init()
            self.version += 1

    # ---- names ------------------------------------------------------------------------
    def name(self, tg: int) -> str:
        with self.lock:
            return self.names.get(int(tg), "")

    def set_name(self, tg: int, name: str) -> None:
        with self.lock:
            name = (name or "").strip()
            if name:
                self.names[int(tg)] = name
            else:
                self.names.pop(int(tg), None)
            self.version += 1

    def set_names(self, names: dict) -> None:
        with self.lock:
            self.names = {int(k): str(v) for k, v in names.items() if str(v).strip()}
            self.version += 1

    def load_names_csv(self, path: str) -> int:
        """Reads talkgroup names: a plain 'talkgroup,name' file (header optional) or a
        RadioReference export (Decimal / Hex, Alpha Tag, Description ...).  Merges into
        the current names; returns how many were read."""
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
        if not rows:
            return 0
        head = [c.strip().lower() for c in rows[0]]

        def col(*names):
            for nm in names:
                if nm in head:
                    return head.index(nm)
            return None

        i_dec = col("decimal", "dec", "talkgroup", "tgid", "tg", "id", "talkgroup id")
        i_hex = col("hex")
        i_name = col("name", "description", "alpha tag", "alpha", "tag", "alias")
        i_alpha = col("alpha tag", "alpha")
        has_head = i_dec is not None or i_hex is not None or i_name is not None
        body = rows[1:] if has_head else rows
        if not has_head:
            i_dec, i_name = 0, 1
        if i_name is None:
            i_name = 1 if i_dec == 0 else 0
        got = {}
        for r in body:
            try:
                if i_dec is not None and i_dec < len(r) and r[i_dec].strip():
                    tg = int(float(r[i_dec].strip()))
                elif i_hex is not None and i_hex < len(r):
                    tg = int(r[i_hex].strip(), 16)
                else:
                    continue
            except ValueError:
                continue
            nm = r[i_name].strip() if i_name < len(r) else ""
            if not nm and i_alpha is not None and i_alpha < len(r):
                nm = r[i_alpha].strip()
            if nm and 0 <= tg <= 0xFFFF:
                got[tg] = nm
        with self.lock:
            self.names.update(got)
            self.version += 1
        return len(got)

    def save_names_csv(self, path: str) -> int:
        with self.lock:
            items = sorted(self.names.items())
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["talkgroup", "name"])
            for tg, nm in items:
                w.writerow([tg, nm])
        return len(items)

    # ---- messages ---------------------------------------------------------------------
    def handle(self, msg: dict) -> None:
        """One decoded TSBK (P25Receiver.take_messages()).  `version` only moves when
        something shown changes (control channels repeat the same broadcasts all the time)."""
        m = msg
        t = float(m.get("time") or time.time())
        kind = m.get("kind")
        with self.lock:
            self.counts["tsbks"] += 1
            sysd = self.system
            before = dict(sysd)
            if m.get("nac") is not None:
                sysd["nac"] = m["nac"]
            if m.get("freq"):
                sysd["control_freq"] = m["freq"]
            changed = False
            if kind == "iden":
                changed = self.plan.update(m)
            elif kind == "net_status":
                sysd.update(wacn=m["wacn"], system_id=m["system_id"], lra=m["lra"],
                            service_class=m["service_class"])
            elif kind == "rfss_status":
                sysd.update(system_id=m["system_id"], rfss=m["rfss"], site=m["site"], lra=m["lra"],
                            service_class=m["service_class"], control_channel=m["channel"])
            elif kind == "adjacent":
                key = (m["system_id"], m["rfss"], m["site"])
                old = self.neighbors.get(key)
                changed = old is None or old["channel"] != m["channel"]
                self.neighbors[key] = {"system_id": m["system_id"], "rfss": m["rfss"], "site": m["site"],
                                       "channel": m["channel"], "last": t}
            elif kind == "grant":
                self.counts["grants"] += 1
                self._call(t, m["talkgroup"], m["channel"], m.get("source"), m.get("encrypted"),
                           m.get("emergency"))
                changed = True
            elif kind == "grant_update":
                self._call(t, m["talkgroup"], m["channel"], None, m.get("encrypted"), m.get("emergency"))
                if m.get("channel_b") is not None and (m["channel_b"], m["talkgroup_b"]) != (m["channel"],
                                                                                           m["talkgroup"]):
                    self._call(t, m["talkgroup_b"], m["channel_b"], None, None, None)
                changed = True
            elif kind == "registration":
                self.counts["registrations"] += 1
            elif kind == "affiliation":
                self.counts["affiliations"] += 1
            else:
                self.counts["other"] += 1
            sysd["last"] = t
            if changed or {k: v for k, v in sysd.items() if k != "last"} != \
                    {k: v for k, v in before.items() if k != "last"}:
                self.version += 1

    def _call(self, t, tg, ch, source, encrypted, emergency) -> None:
        key = (tg, ch)
        c = self._active.get(key)
        if c is not None and t - c["last"] > self.CALL_GAP_S:
            c = None
        if c is None:
            self.seq += 1
            prev = self.talkgroups.get(tg)
            c = {"seq": self.seq, "time": t, "last": t, "talkgroup": tg, "channel": ch, "source": source,
                 "encrypted": bool(encrypted) if encrypted is not None else bool(prev and prev["encrypted"]),
                 "emergency": bool(emergency)}
            self._active[key] = c
            self.calls.appendleft(c)
            self.counts["calls"] += 1
            if c["encrypted"]:
                self.counts["encrypted_calls"] += 1
            g = self.talkgroups.setdefault(tg, {"talkgroup": tg, "source": None, "channel": ch, "count": 0,
                                                "first": t, "last": t, "encrypted": False, "emergency": False})
            g["count"] += 1
        c["last"] = t
        if source:
            c["source"] = source
        if encrypted is not None and bool(encrypted) != c["encrypted"]:
            c["encrypted"] = bool(encrypted)
            if c["encrypted"]:
                self.counts["encrypted_calls"] += 1
        if emergency:
            c["emergency"] = True
        g = self.talkgroups[tg]
        g.update(last=t, channel=ch, encrypted=c["encrypted"], emergency=c["emergency"])
        if c["source"]:
            g["source"] = c["source"]
        if len(self._active) > 200:
            self._active = {k: v for k, v in self._active.items() if t - v["last"] <= self.CALL_GAP_S}

    def snapshot(self) -> dict:
        """{"system": {...}, "talkgroups": most recent first, "calls": newest first,
        "neighbors": [...], "idens": [...]}, all copies, with names and frequencies filled in."""
        now = time.time()
        with self.lock:
            sysd = dict(self.system)
            cc = sysd.get("control_channel")
            if cc is not None:
                sysd["control_channel_freq"] = self.plan.freq(cc)
            tgs = []
            for g in self.talkgroups.values():
                d = dict(g)
                d["name"] = self.names.get(g["talkgroup"], "")
                d["freq"] = self.plan.freq(g["channel"])
                d["active"] = now - g["last"] <= self.CALL_GAP_S
                tgs.append(d)
            tgs.sort(key=lambda d: -d["last"])
            calls = []
            for c in self.calls:
                d = dict(c)
                d["name"] = self.names.get(c["talkgroup"], "")
                d["freq"] = self.plan.freq(c["channel"])
                d["duration"] = round(c["last"] - c["time"], 1)
                calls.append(d)
            nb = []
            for v in sorted(self.neighbors.values(), key=lambda v: (v["rfss"], v["site"])):
                d = dict(v)
                d["freq"] = self.plan.freq(v["channel"])
                nb.append(d)
            idens = [dict(v) for _k, v in sorted(self.plan.idens.items())]
        return {"system": sysd, "talkgroups": tgs, "calls": calls, "neighbors": nb, "idens": idens}

    def system_line(self) -> str:
        """One-line summary: WACN, system, NAC, RFSS/site, control channel."""
        with self.lock:
            s = dict(self.system)
        if not s:
            return "No system heard yet"
        parts = []
        if s.get("wacn") is not None:
            parts.append(f"WACN {_hex(s['wacn'], 5)}")
        if s.get("system_id") is not None:
            parts.append(f"System {_hex(s['system_id'], 3)}")
        if s.get("nac") is not None:
            parts.append(f"NAC {_hex(s['nac'], 3)}")
        if s.get("rfss") is not None:
            parts.append(f"RFSS {s['rfss']} · Site {s['site']}")
        if s.get("control_freq"):
            parts.append(f"control {s['control_freq'] / 1e6:.5f} MHz")
        return " · ".join(parts)


class MultiTrunkTracker:
    """Several control channels at once (sites or systems), one TrunkTracker each so that each keeps
    its own band plan.  Same interface as TrunkTracker; talkgroups are merged across sites and calls
    and talkgroups carry "site" (the control channel they were heard on)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.names: dict[int, str] = {}
        self.subs: dict[float, TrunkTracker] = {}
        self._versions = 0
        self._extra_version = 0
        self.log_dir: str | None = None     # set to keep a daily CSV of every call (talkgroup hit)
        self.logged = 0
        self._pending: list = []            # calls waiting to be logged once they've ended
        self._now = 0.0

    # ---- routing
    def _sub(self, freq) -> TrunkTracker:
        key = round(float(freq or 0.0), -2)
        t = self.subs.get(key)
        if t is None:
            t = TrunkTracker()
            t.names = self.names
            self.subs[key] = t
            self._extra_version += 1
        return t

    def handle(self, msg: dict) -> None:
        with self.lock:
            t = self._sub(msg.get("freq"))
            key = round(float(msg.get("freq") or 0.0), -2)
        before = t.counts["calls"]
        t.handle(msg)
        new = t.counts["calls"] - before
        self._now = max(self._now, float(msg.get("time") or time.time()))
        if new > 0 and self.log_dir:
            with t.lock:
                calls = list(t.calls)[:new]
            with self.lock:
                self._pending += [(c, t, key) for c in reversed(calls)]
        self.flush_log()

    def flush_log(self, force: bool = False) -> None:
        """Write the calls that have ended (no update for CALL_GAP_S), so the row has the final
        source unit, frequency, encryption and length.  force=True writes everything (on stop)."""
        if not self._pending:
            return
        now = max(self._now, time.time()) if not force else float("inf")
        with self.lock:
            done = [p for p in self._pending if now - p[0]["last"] > TrunkTracker.CALL_GAP_S]
            self._pending = [p for p in self._pending if p not in done]
        for c, t, key in done:
            if self.log_dir:
                self._log_call(dict(c), t, self._site(key, dict(t.system)))

    LOG_HEADER = ["date", "time", "talkgroup", "name", "source_unit", "frequency_mhz", "length_s",
                  "encrypted", "emergency", "heard_on"]

    def _log_call(self, c: dict, t: TrunkTracker, site: str) -> None:
        """One row per call in <log_dir>/p25_calls_YYYY-MM-DD.csv (local time)."""
        import csv
        import os
        lt = time.localtime(c["time"])
        path = os.path.join(self.log_dir, f"p25_calls_{time.strftime('%Y-%m-%d', lt)}.csv")
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            new_file = not os.path.exists(path)
            f_hz = t.plan.freq(c["channel"])
            with open(path, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new_file:
                    w.writerow(self.LOG_HEADER)
                w.writerow([time.strftime("%Y-%m-%d", lt), time.strftime("%H:%M:%S", lt), c["talkgroup"],
                            self.names.get(c["talkgroup"], ""), c.get("source") or "",
                            f"{f_hz / 1e6:.5f}" if f_hz else channel_str(c["channel"]),
                            f"{c['last'] - c['time']:.0f}", "yes" if c.get("encrypted") else "", "yes" if c.get("emergency") else "", site])
            self.logged += 1
        except OSError:
            pass

    @property
    def version(self) -> int:
        return self._extra_version + sum(t.version for t in list(self.subs.values()))

    @property
    def counts(self) -> dict:
        out: dict = {}
        for t in list(self.subs.values()):
            with t.lock:
                for k, v in t.counts.items():
                    out[k] = out.get(k, 0) + v
        return out

    @property
    def talkgroups(self) -> dict:
        out: dict = {}
        for t in list(self.subs.values()):
            with t.lock:
                for k, v in t.talkgroups.items():
                    if k not in out or v["last"] > out[k]["last"]:
                        out[k] = v
        return out

    # ---- names (shared by every site)
    def _share_names(self):
        for t in self.subs.values():
            t.names = self.names
        self._extra_version += 1

    def name(self, tg: int) -> str:
        return self.names.get(int(tg), "")

    def set_name(self, tg: int, name: str) -> None:
        with self.lock:
            names = dict(self.names)
            if str(name).strip():
                names[int(tg)] = str(name).strip()
            else:
                names.pop(int(tg), None)
            self.names = names
            self._share_names()

    def set_names(self, names: dict) -> None:
        with self.lock:
            self.names = {int(k): str(v) for k, v in names.items() if str(v).strip()}
            self._share_names()

    def load_names_csv(self, path: str) -> int:
        t = TrunkTracker()
        t.names = dict(self.names)
        n = t.load_names_csv(path)
        self.set_names(t.names)
        return n

    def save_names_csv(self, path: str) -> int:
        t = TrunkTracker()
        t.names = dict(self.names)
        return t.save_names_csv(path)

    def clear(self) -> None:
        with self.lock:
            self.subs = {}
            self._extra_version += 1

    # ---- views
    @staticmethod
    def _site(key: float, sysd: dict) -> str:
        s = f"{key / 1e6:.5f}"
        if sysd.get("site") is not None:
            s += f" (site {sysd['site']})"
        return s

    def snapshot(self) -> dict:
        with self.lock:
            subs = sorted(self.subs.items())
        systems, tgs, calls, nb, idens = [], {}, [], [], []
        for key, t in subs:
            snap = t.snapshot()
            site = self._site(key, snap["system"])
            sysd = dict(snap["system"], site_label=site, control_freq=snap["system"].get("control_freq", key))
            systems.append(sysd)
            for g in snap["talkgroups"]:
                g["site"] = site
                old = tgs.get(g["talkgroup"])
                if old is None:
                    tgs[g["talkgroup"]] = g
                else:
                    total = old["count"] + g["count"]
                    if g["last"] > old["last"]:
                        g["first"] = min(g["first"], old["first"])
                        g["active"] = g["active"] or old["active"]
                        tgs[g["talkgroup"]] = g
                    tgs[g["talkgroup"]]["count"] = total
            for c in snap["calls"]:
                c["site"] = site
                calls.append(c)
            nb += snap["neighbors"]
            idens += snap["idens"]
        calls.sort(key=lambda c: -c["time"])
        return {"system": systems[0] if systems else {}, "systems": systems,
                "talkgroups": sorted(tgs.values(), key=lambda d: -d["last"]), "calls": calls,
                "neighbors": nb, "idens": idens}

    def system_line(self) -> str:
        with self.lock:
            subs = sorted(self.subs.items())
        if not subs:
            return "No system heard yet"
        lines = [t.system_line() for _k, t in subs]
        return lines[0] if len(lines) == 1 else "\n".join(lines)
