"""TETRA (ETSI EN 300 392-2) downlink control-channel receiver: HackRF IQ in, decoded
BSCH / BNCH / MCCH signalling out.  Receive only; nothing here ever decrypts anything.

What it does and does not do
----------------------------
* Decodes the continuous downlink of a cell's main carrier: synchronisation bursts (BSCH:
  MCC, MNC, colour code, timeslot/frame/multiframe numbers), the AACH of every burst
  (Reed-Muller (30,14)), BNCH system information (main carrier, frequency band, location
  area, BS service details) and, on control timeslots, MAC-RESOURCE PDUs with group call
  signalling (D-SETUP, D-CONNECT, D-TX-GRANTED, D-RELEASE): talkgroup (GSSI), calling or
  transmitting party (ISSI), the assigned carrier/timeslot and the end-to-end encryption
  flag of the basic service.
* Air-interface encrypted cells: a MAC PDU whose encryption mode is not 0 is reported only as
  "the cell uses air-interface encryption" (at most every 30 s per channel); its address and
  contents are not looked at.  Nothing is ever decrypted.
* Voice (ACELP), fragmented MAC PDUs (MAC-FRAG/MAC-END), SDS, D-NWRK-BROADCAST (neighbour
  cells) and the uplink are not decoded.

Signal chain
------------
1. Channelizer (acars.py filter bank, 16 kHz cut-off, ~125 kHz out at 2 Msps).
2. Root-raised-cosine matched filter (alpha 0.35, 18 ksym/s).
3. Burst sync: differential correlation (z[n] z*[n-T]) with the training sequences - the
   synchronisation training "y" (19 symbols) and the normal trainings "n" (full slot) and
   "p" (two half slots) - at every sample; the magnitude is independent of the frequency
   error and its angle measures it (+-9 kHz unambiguous).
4. Differential detection of the 255 symbols of the timeslot (pi/4-DQPSK), soft bits.
5. Blocks: descramble (colour-code scrambler; BSCH uses the fixed init), de-interleave
   (K, a), de-puncture (rate 2/3 from the rate 1/4 K=5 mother code), soft Viterbi, CRC-16.
6. Once a BSCH has been heard, bursts are numbered (TN/FN/MN) and only control timeslots
   (AACH says control, or TN 1 plus the common secondary control channels) are decoded.

Formats re-implemented from memory of ETSI EN 300 392-2 and the descriptions in osmo-tetra
and SDRTrunk (nothing pasted); they round-trip with tetra_modulate and are NOT checked against
an over-the-air recording: see UNVERIFIED.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import signal

from .acars import Channelizer as _AcarsChannelizer
from .dmr import (ConvCode, TrunkReceiverBase, add_noise, bits_to_dibits, bits_to_int, compat, crc_bits,
                  depuncture, int_to_bits, make_plan_tuning, periodic_score, puncture, resample_to, rrc_taps)

UNVERIFIED = [
    "Training sequences n, p, q, y and the 80-bit frequency correction field (as recalled from osmo-tetra)",
    "Burst layouts (SDB: 12 q, 2 HC, 80 f, 120 sb, 38 y, 30 bb, 216 bkn2, 2 HD, 10 q; NDB: 12 q, 2 HA, "
    "216 bkn1, 14 bb, 22 n|p, 16 bb, 216 bkn2, 2 HB, 10 q) and that n means one full slot, p two half slots",
    "Scrambler taps (32,26,23,22,16,12,11,10,8,7,5,4,2,1), init (MCC<<20|MNC<<6|CC)<<2|3 and init 3 for BSCH",
    "RCPC mother code G1=1+D+D^4, G2=1+D^2+D^3+D^4, G3=1+D+D^2+D^4, G4=1+D+D^3+D^4; rate 2/3 keeps mother "
    "bits 1,2,5 of every 8; interleave a = 11 (K=120), 101 (K=216), 103 (K=432)",
    "CRC-16: poly 0x1021, init 0xFFFF, complemented",
    "RM(30,14) AACH generator: built here as a shortened second-order Reed-Muller RM(2,5) in systematic form; "
    "the standard's column order is likely different, so the AACH is only trusted at <=2 bit errors",
    "MAC SYNC / SYSINFO / MAC-RESOURCE / channel allocation field order and widths",
    "LLC (BL-ADATA/DATA/UDATA/ACK +-FCS), MLE protocol discriminator 2 = CMCE, CMCE PDU numbers "
    "(D-SETUP 7, D-CONNECT 2, D-TX-GRANTED 11, D-RELEASE 6) and their type-1/type-2 element layouts",
    "pi/4-DQPSK dibit map 00:+pi/4 01:+3pi/4 10:-pi/4 11:-3pi/4",
]

SYM_RATE = 18000.0
SLOT_SYMS = 255
DEFAULT_RATES = (2e6, 2.4e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)

N_TRAIN = np.array([1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0], np.uint8)
P_TRAIN = np.array([0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0], np.uint8)
Q_TRAIN = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1], np.uint8)
Y_TRAIN = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0,
                    0, 1, 1, 0, 0, 1, 1, 1], np.uint8)
FREQ_CORR = np.array([1] * 8 + [0] * 64 + [1] * 8, np.uint8)
DPHI = np.array([np.pi / 4, 3 * np.pi / 4, -np.pi / 4, -3 * np.pi / 4])     # by dibit b1b2
TRAIN_AT = {"y": 107, "n": 122, "p": 122}                                    # first training symbol
TRAIN_BITS = {"y": Y_TRAIN, "n": N_TRAIN, "p": P_TRAIN}


# --------------------------------------------------------------------------
# Scrambling
# --------------------------------------------------------------------------
_SCR_TAPS = sum(1 << (32 - t) for t in (32, 26, 23, 22, 16, 12, 11, 10, 8, 7, 5, 4, 2, 1))
_SCR_CACHE: dict = {}
BSCH_INIT = 3


def scramble_init(mcc: int, mnc: int, cc: int) -> int:
    return ((((mcc & 0x3FF) << 20) | ((mnc & 0x3FFF) << 6) | (cc & 0x3F)) << 2 | 3) & 0xFFFFFFFF


def scramble_seq(init: int, n: int) -> np.ndarray:
    key = (init, n)
    s = _SCR_CACHE.get(key)
    if s is None:
        lf = init & 0xFFFFFFFF
        s = np.zeros(n, np.uint8)
        for i in range(n):
            bit = bin(lf & _SCR_TAPS).count("1") & 1
            s[i] = bit
            lf = (lf >> 1) | (bit << 31)
        if len(_SCR_CACHE) > 64:
            _SCR_CACHE.clear()
        _SCR_CACHE[key] = s
    return s


# --------------------------------------------------------------------------
# Block coding
# --------------------------------------------------------------------------
CONV = ConvCode([0x13, 0x1D, 0x17, 0x1B])
KEEP_23 = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
BLOCKS = {"bsch": (60, 120, 11), "sch_hd": (124, 216, 101), "sch_f": (268, 432, 103)}


def _perm(K: int, a: int) -> np.ndarray:
    i = np.arange(1, K + 1)
    return (a * i) % K                    # bit i-1 goes to position (a*i mod K) (0-based: 1 + ... - 1)


def interleave(bits, K: int, a: int) -> np.ndarray:
    out = np.zeros(K, np.asarray(bits).dtype)
    out[_perm(K, a)] = np.asarray(bits)[:K]
    return out


def deinterleave(vals, K: int, a: int) -> np.ndarray:
    return np.asarray(vals)[_perm(K, a)]


def tetra_crc(bits) -> int:
    return crc_bits(bits, 0x1021, 16, 0xFFFF, 0xFFFF)


def encode_block(type1, kind: str, scr_init: int) -> np.ndarray:
    k1, K, a = BLOCKS[kind]
    t1 = np.asarray(type1, np.uint8)[:k1]
    if t1.size < k1:
        t1 = np.concatenate([t1, np.zeros(k1 - t1.size, np.uint8)])
    t2 = np.concatenate([t1, int_to_bits(tetra_crc(t1), 16), np.zeros(4, np.uint8)])
    t3 = puncture(CONV.encode(t2), KEEP_23)
    return interleave(t3, K, a) ^ scramble_seq(scr_init, K)


def decode_block(soft, kind: str, scr_init: int) -> tuple[np.ndarray, bool, int]:
    """Soft type-5 bits (positive = 1) -> (type-1 bits, CRC ok, coded bits corrected)."""
    k1, K, a = BLOCKS[kind]
    s = np.asarray(soft, np.float64)[:K]
    s = np.where(scramble_seq(scr_init, K) == 1, -s, s)
    t3 = deinterleave(s, K, a)
    mother = depuncture(t3, KEEP_23, (k1 + 20) * 4)
    u = CONV.decode(mother)
    ok = tetra_crc(u[:k1]) == bits_to_int(u[k1:k1 + 16])
    return u[:k1], ok, CONV.errors(mother, u) if ok else 0


# ---- Reed-Muller (30,14) for the AACH ---------------------------------------------------
def _rm3014() -> np.ndarray:
    pts = np.arange(32)
    x = [(pts >> i) & 1 for i in range(5)]
    rows = [np.ones(32, np.int64)] + x + [x[i] & x[j] for i in range(5) for j in range(i + 1, 5)]
    G = np.array(rows, np.uint8)
    pivots = []
    r = 0
    for c in range(32):
        nz = [i for i in range(r, 16) if G[i, c]]
        if not nz:
            continue
        G[[r, nz[0]]] = G[[nz[0], r]]
        for i in range(16):
            if i != r and G[i, c]:
                G[i] ^= G[r]
        pivots.append(c)
        r += 1
        if r == 16:
            break
    keep = [c for c in range(32) if c not in pivots[14:]]
    G14 = G[:14][:, keep]
    info_cols = [keep.index(c) for c in pivots[:14]]
    par_cols = [i for i in range(30) if i not in info_cols]
    return G14[:, info_cols + par_cols]


RM_G = _rm3014()                                           # (14, 30), systematic
_m = ((np.arange(1 << 14)[:, None] >> np.arange(13, -1, -1)[None, :]) & 1).astype(np.int64)
_cw = (_m @ RM_G.astype(np.int64)) % 2
RM_TABLE = (_cw.astype(np.uint64) << np.arange(29, -1, -1, dtype=np.uint64)[None, :]).sum(axis=1).astype(np.uint64)
del _m, _cw


def rm3014_encode(v14: int) -> np.ndarray:
    return int_to_bits(int(RM_TABLE[v14 & 0x3FFF]), 30)


def rm3014_decode(bits30) -> tuple[int, int]:
    r = np.uint64(bits_to_int(bits30))
    d = np.bitwise_count(RM_TABLE ^ r)
    i = int(np.argmin(d))
    return i, int(d[i])


def aach_value(header: int, f1: int, f2: int) -> int:
    return ((header & 3) << 12) | ((f1 & 0x3F) << 6) | (f2 & 0x3F)


# --------------------------------------------------------------------------
# Bit reader / writer
# --------------------------------------------------------------------------
class BitReader:
    def __init__(self, bits, pos: int = 0, end: int | None = None):
        self.b = np.asarray(bits, np.uint8)
        self.p = pos
        self.end = self.b.size if end is None else end

    def left(self) -> int:
        return self.end - self.p

    def get(self, n: int) -> int:
        if self.p + n > self.end:
            raise EOFError
        v = bits_to_int(self.b[self.p:self.p + n])
        self.p += n
        return v


def _bits(*fields) -> np.ndarray:
    return np.concatenate([int_to_bits(v, n) for v, n in fields]) if fields else np.zeros(0, np.uint8)


# --------------------------------------------------------------------------
# MAC / MLE PDUs
# --------------------------------------------------------------------------
OFFSETS_HZ = {0: 0.0, 1: 6.25e3, 2: -6.25e3, 3: 12.5e3}


def carrier_freq(band: int, carrier: int, offset: int) -> float:
    return band * 100e6 + carrier * 25e3 + OFFSETS_HZ.get(offset, 0.0)


def sync_pdu(cell: dict, tn: int, fn: int, mn: int) -> np.ndarray:
    return _bits((cell.get("system_code", 0), 4), (cell["cc"], 6), (tn - 1, 2), (fn, 5), (mn, 6), (0, 2), (0, 3),
                 (0, 1), (0, 1), (0, 1), (cell["mcc"], 10), (cell["mnc"], 14), (1, 2), (3, 2), (1, 1))


def parse_sync(b) -> dict:
    r = BitReader(b)
    d = {"system_code": r.get(4), "color_code": r.get(6), "timeslot": r.get(2) + 1, "frame": r.get(5),
         "multiframe": r.get(6), "sharing_mode": r.get(2), "ts_reserved_frames": r.get(3), "u_plane_dtx": r.get(1),
         "frame18_extension": r.get(1)}
    r.get(1)
    d.update(mcc=r.get(10), mnc=r.get(14), neighbour_broadcast=r.get(2), cell_service_level=r.get(2),
             late_entry=bool(r.get(1)))
    return d


BS_SERVICES = ["registration", "deregistration", "priority cell", "no minimum mode", "migration",
               "system wide services", "voice", "circuit mode data", "reserved", "packet data (SNDCP)",
               "air interface encryption", "advanced link"]


def sysinfo_pdu(cell: dict) -> np.ndarray:
    svc = cell.get("services", 0b110001110100)
    return _bits((2, 2), (0, 2), (cell["carrier"], 12), (cell["band"], 4), (cell.get("offset", 0), 2),
                 (cell.get("duplex", 0), 3), (0, 1), (cell.get("n_scch", 0), 2), (5, 3), (3, 4), (7, 4), (6, 4),
                 (0, 1), (cell.get("hyperframe", 0), 16), (0, 2), (0, 20), (cell["la"], 14), (0xFFFF, 16), (svc, 12))


def parse_sysinfo(b) -> dict:
    r = BitReader(b)
    r.get(4)
    d = {"main_carrier": r.get(12), "band": r.get(4), "offset": r.get(2), "duplex_spacing": r.get(3),
         "reverse": r.get(1), "n_scch": r.get(2), "ms_txpwr_max": r.get(3), "rxlev_access_min": r.get(4),
         "access_parameter": r.get(4), "radio_dl_timeout": r.get(4)}
    cck = r.get(1)
    v = r.get(16)
    d["cck_id" if cck else "hyperframe"] = v
    r.get(2)
    r.get(20)
    d.update(area=r.get(14), subscriber_class=r.get(16))
    svc = r.get(12)
    d["services"] = [nm for i, nm in enumerate(BS_SERVICES) if svc & (1 << (11 - i)) and nm != "reserved"]
    d["aie_service"] = bool(svc & (1 << 1))
    d["main_carrier_freq"] = carrier_freq(d["band"], d["main_carrier"], d["offset"])
    return d


def chan_alloc_bits(carrier: int, ts_mask: int = 0b0100, ud: int = 3) -> np.ndarray:
    return _bits((0, 2), (ts_mask, 4), (ud, 2), (0, 1), (0, 1), (carrier, 12), (0, 1), (1, 2))


def mac_resource(address: int, sdu, addr_type: int = 1, enc_mode: int = 0, chan_alloc=None,
                 block_bits: int = 268) -> np.ndarray:
    """MAC-RESOURCE PDU (with fill bits) followed by a Null PDU, padded to block_bits."""
    sdu = np.asarray(sdu, np.uint8)
    tail = [np.array([0], np.uint8), np.array([0], np.uint8),
            np.array([1], np.uint8) if chan_alloc is not None else np.array([0], np.uint8)]
    if chan_alloc is not None:
        tail.append(np.asarray(chan_alloc, np.uint8))
    addr = int_to_bits(address, 24) if addr_type != 2 else int_to_bits(address, 10)
    body = np.concatenate([int_to_bits(addr_type, 3), addr] + tail + [sdu])
    head_len = 2 + 1 + 1 + 2 + 1 + 6
    total = head_len + body.size
    li = -(-total // 8)
    fill = li * 8 - total
    pdu = np.concatenate([_bits((0, 2), (1 if fill else 0, 1), (0, 1), (enc_mode, 2), (0, 1), (li, 6)), body,
                          (np.concatenate([[1], np.zeros(fill - 1, np.uint8)]) if fill else np.zeros(0)).astype(np.uint8)])
    if pdu.size > block_bits:
        raise ValueError("PDU too long for the block")
    out = np.zeros(block_bits, np.uint8)
    out[:pdu.size] = pdu
    if block_bits - pdu.size >= 16:
        out[pdu.size:pdu.size + 16] = _bits((0, 2), (0, 1), (0, 1), (0, 2), (0, 1), (2, 6), (0, 3))
    return out


def null_block(block_bits: int = 124) -> np.ndarray:
    out = np.zeros(block_bits, np.uint8)
    out[:16] = _bits((0, 2), (0, 1), (0, 1), (0, 2), (0, 1), (2, 6), (0, 3))
    return out


CMCE_NAMES = {0: "D-ALERT", 1: "D-CALL-PROCEEDING", 2: "D-CONNECT", 3: "D-CONNECT-ACK", 4: "D-DISCONNECT",
              5: "D-INFO", 6: "D-RELEASE", 7: "D-SETUP", 8: "D-STATUS", 9: "D-TX-CEASED", 10: "D-TX-CONTINUE",
              11: "D-TX-GRANTED", 12: "D-TX-WAIT", 13: "D-TX-INTERRUPT", 14: "D-CALL-RESTORE", 15: "D-SDS-DATA",
              16: "D-FACILITY"}
COMM_TYPES = {0: "point-to-point", 1: "point-to-multipoint", 2: "point-to-multipoint acknowledged", 3: "broadcast"}


def _cmce_head(pdu_type: int) -> list:
    return [(2, 4), (2, 3), (pdu_type, 5)]              # LLC BL-UDATA, MLE PD = CMCE, CMCE PDU type


def d_setup(call_id: int, calling_ssi: int | None, encrypted: bool = False, comm_type: int = 1,
            priority: int = 0) -> np.ndarray:
    f = _cmce_head(7) + [(call_id, 14), (1, 4), (0, 1), (0, 1), (0, 3), (1 if encrypted else 0, 1), (comm_type, 2),
                         (0, 2), (1, 2), (1, 1), (priority, 4), (1, 1), (0, 1), (0, 1)]
    if calling_ssi is not None:
        f += [(1, 1), (1, 2), (calling_ssi, 24)]
    else:
        f += [(0, 1)]
    f += [(0, 1), (0, 1)]
    return _bits(*f)


def d_connect(call_id: int) -> np.ndarray:
    return _bits(*(_cmce_head(2) + [(call_id, 14), (1, 4), (0, 1), (0, 1), (0, 2), (1, 1), (0, 1), (0, 1)]))


def d_tx_granted(call_id: int, tx_ssi: int) -> np.ndarray:
    return _bits(*(_cmce_head(11) + [(call_id, 14), (3, 2), (1, 1), (0, 1), (0, 1), (1, 1), (0, 1), (1, 1), (1, 2),
                                     (tx_ssi, 24), (0, 1), (0, 1)]))


def d_release(call_id: int, cause: int = 1) -> np.ndarray:
    return _bits(*(_cmce_head(6) + [(call_id, 14), (cause, 5), (0, 1)]))


def parse_cmce(r: BitReader) -> dict:
    """CMCE PDU (after the MLE protocol discriminator)."""
    t = r.get(5)
    d: dict = {"pdu": CMCE_NAMES.get(t, f"CMCE {t}"), "pdu_type": t}
    try:
        if t == 7:                               # D-SETUP
            d.update(call_id=r.get(14), call_timeout=r.get(4), hook=r.get(1), duplex=r.get(1))
            r.get(3)
            d["e2e_encrypted"] = bool(r.get(1))
            d["comm_type"] = COMM_TYPES[r.get(2)]
            r.get(2)
            d.update(tx_grant=r.get(2), tx_request_permission=r.get(1), priority=r.get(4))
            if r.get(1):                         # O-bit
                if r.get(1):
                    d["notification"] = r.get(6)
                if r.get(1):
                    d["temporary_address"] = r.get(24)
                if r.get(1):
                    cpt = r.get(2)
                    if cpt in (1, 2):
                        d["calling_ssi"] = r.get(24)
                    if cpt == 2:
                        d["calling_ext"] = r.get(24)
        elif t == 2:                             # D-CONNECT
            d.update(call_id=r.get(14), call_timeout=r.get(4), hook=r.get(1), duplex=r.get(1), tx_grant=r.get(2),
                     tx_request_permission=r.get(1), call_ownership=r.get(1))
        elif t == 11:                            # D-TX-GRANTED
            d.update(call_id=r.get(14), tx_grant=r.get(2), tx_request_permission=r.get(1),
                     encryption_control=r.get(1))
            r.get(1)
            if r.get(1):
                if r.get(1):
                    d["notification"] = r.get(6)
                if r.get(1):
                    tpt = r.get(2)
                    if tpt in (1, 2):
                        d["tx_ssi"] = r.get(24)
        elif t == 6:                             # D-RELEASE
            d.update(call_id=r.get(14), disconnect_cause=r.get(5))
        elif t in (9, 10, 4, 1, 0):
            d.update(call_id=r.get(14))
    except EOFError:
        d["truncated"] = True
    return d


def parse_mac_block(bits, kind: str) -> list[dict]:
    """MAC PDUs in one decoded SCH/HD, SCH/F or BNCH block -> list of dicts ("pdu": name).
    Encrypted MAC-RESOURCE PDUs come back as {"pdu": "encrypted"} with nothing else."""
    b = np.asarray(bits, np.uint8)
    n = b.size
    out = []
    pos = 0
    while pos + 16 <= n:
        r = BitReader(b, pos)
        try:
            typ = r.get(2)
            if typ == 2:                         # broadcast
                bt = r.get(2)
                if bt == 0 and n - pos >= 124:
                    d = parse_sysinfo(b[pos:pos + 124])
                    d["pdu"] = "SYSINFO"
                    out.append(d)
                elif bt == 1:
                    out.append({"pdu": "ACCESS-DEFINE"})
                break
            if typ != 0:
                out.append({"pdu": "MAC-FRAG/END" if typ == 1 else "MAC-U-SIGNAL"})
                break
            fill = r.get(1)
            r.get(1)                             # position of grant
            enc = r.get(2)
            r.get(1)                             # random access flag
            li = r.get(6)
            at = r.get(3)
            if at == 0:                          # Null PDU
                break
            if li == 0x3F:
                out.append({"pdu": "MAC-RESOURCE (fragment start)"})
                break
            if li < 2 or li >= 0x3E or pos + li * 8 > n:
                break
            end = pos + li * 8
            if enc != 0:
                out.append({"pdu": "encrypted", "encryption_mode": enc})
                pos = end
                continue
            d: dict = {"pdu": "MAC-RESOURCE", "mac": "MAC-RESOURCE", "address_type": at}
            if at == 2:
                d["event_label"] = r.get(10)
            else:
                d["ssi"] = r.get(24)
                if at in (5, 7):
                    d["event_label"] = r.get(10)
                elif at == 6:
                    d["usage_marker"] = r.get(6)
            if r.get(1):
                d["power_control"] = r.get(4)
            if r.get(1):
                d["slot_granting"] = r.get(8)
            ok = True
            if r.get(1):                         # channel allocation
                ca = {"alloc_type": r.get(2), "timeslots": r.get(4), "ud": r.get(2)}
                r.get(1)
                ca["cell_change"] = r.get(1)
                ca["carrier"] = r.get(12)
                if r.get(1):
                    ca.update(band=r.get(4), offset=r.get(2), duplex=r.get(3), reverse=r.get(1))
                mp = r.get(2)
                if mp == 0:
                    r.get(2)
                d["chan_alloc"] = ca
                if ca["ud"] == 0:                # augmented allocation: not parsed
                    ok = False
            sdu_end = end
            if fill:
                seg = b[r.p:end]
                ones = np.flatnonzero(seg)
                sdu_end = r.p + (int(ones[-1]) if ones.size else 0)
            if ok and sdu_end - r.p >= 7:
                s = BitReader(b, r.p, sdu_end)
                llc = s.get(4)
                if llc in (0, 4):
                    s.get(2)
                elif llc in (1, 3, 5, 7):
                    s.get(1)
                if llc >= 4 and llc <= 7:
                    s.end -= 32
                if llc <= 7:
                    d["llc"] = llc
                    pd = s.get(3)
                    d["mle_pd"] = pd
                    if pd == 2:
                        d.update(parse_cmce(s))
            out.append(d)
            pos = end
        except EOFError:
            break
    return out


# --------------------------------------------------------------------------
# Bursts and modulation (test signals)
# --------------------------------------------------------------------------
def sdb_bits(sb120, bb30, bkn2) -> np.ndarray:
    return np.concatenate([Q_TRAIN[10:22], [0, 0], FREQ_CORR, sb120, Y_TRAIN, bb30, bkn2, [0, 0],
                           Q_TRAIN[:10]]).astype(np.uint8)


def ndb_bits(bkn1, bb30, bkn2, split: bool) -> np.ndarray:
    return np.concatenate([Q_TRAIN[10:22], [0, 0], bkn1, bb30[:14], P_TRAIN if split else N_TRAIN, bb30[14:],
                           bkn2, [0, 0], Q_TRAIN[:10]]).astype(np.uint8)


def build_downlink(cell: dict, mcch: list, n_frames: int = 6, fn0: int = 18, mn0: int = 1, rng=None,
                   bsch_every: int = 18) -> np.ndarray:
    """Bits of a main-carrier downlink: TN1 is the MCCH (SDB with BSCH + BNCH in frame 18, the
    MAC PDUs of `mcch` (268-bit SCH/F blocks) one per frame, else null + SYSINFO), TN2-4 traffic."""
    rng = rng if rng is not None else np.random.default_rng()
    init = scramble_init(cell["mcc"], cell["mnc"], cell["cc"])
    queue = list(mcch)
    out = []
    fn, mn = fn0, mn0
    for _ in range(n_frames):
        for tn in (1, 2, 3, 4):
            if tn == 1:
                bb = rm3014_encode(aach_value(0, 0, 0)) ^ scramble_seq(init, 30)
                if fn == 18 or (bsch_every and fn % bsch_every == 0):
                    sb = encode_block(sync_pdu(cell, tn, fn, mn), "bsch", BSCH_INIT)
                    bkn2 = encode_block(sysinfo_pdu(cell), "sch_hd", init)
                    out.append(sdb_bits(sb, bb, bkn2))
                elif queue:
                    blk = encode_block(queue.pop(0), "sch_f", init)
                    out.append(ndb_bits(blk[:216], bb, blk[216:], split=False))
                else:
                    out.append(ndb_bits(encode_block(null_block(), "sch_hd", init), bb,
                                        encode_block(sysinfo_pdu(cell), "sch_hd", init), split=True))
            else:
                bb = rm3014_encode(aach_value(3, 5, 5)) ^ scramble_seq(init, 30)
                out.append(ndb_bits(rng.integers(0, 2, 216), bb, rng.integers(0, 2, 216), split=False))
        fn += 1
        if fn > 18:
            fn = 1
            mn = mn % 60 + 1
    return np.concatenate(out)


def dqpsk_modulate(bits, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, snr_db: float | None = None,
                   baud_error: float = 0.0, rng=None) -> np.ndarray:
    """pi/4-DQPSK at 18 ksym/s, RRC alpha 0.35, complex64 at fs with the carrier at offset_hz.
    snr_db: complex white noise for that SNR in a 25 kHz channel."""
    rng = rng if rng is not None else np.random.default_rng()
    d = bits_to_dibits(np.asarray(bits, np.uint8))
    ph = np.cumsum(DPHI[d]) + rng.uniform(0, 2 * np.pi)
    sym = np.exp(1j * ph)
    sps = 8
    up = np.zeros(sym.size * sps, np.complex128)
    up[::sps] = sym
    g = rrc_taps(sps, 0.35, 12)
    x = np.convolve(up, g / np.sqrt((g ** 2).sum() / sps), mode="same")
    fsi = SYM_RATE * sps * (1 + baud_error)
    x = resample_to(x, fsi, fs)
    t = np.arange(x.size) / fs
    x = x / (np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-12) * amplitude * np.exp(2j * np.pi * offset_hz * t)
    return add_noise(x.astype(np.complex64), amplitude, snr_db, fs, 25e3, rng)


def tetra_modulate(cell: dict, mcch: list, fs: float, offset_hz: float = 0.0, n_frames: int = 6, fn0: int = 18,
                   mn0: int = 1, amplitude: float = 0.5, snr_db: float | None = None, baud_error: float = 0.0,
                   rng=None) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    lead = np.concatenate([ndb_bits(rng.integers(0, 2, 216), rng.integers(0, 2, 30), rng.integers(0, 2, 216), False)])
    bits = np.concatenate([lead, build_downlink(cell, mcch, n_frames, fn0, mn0, rng), lead])
    return dqpsk_modulate(bits, fs, offset_hz, amplitude, snr_db, baud_error, rng)


SIM_CELL = {"mcc": 234, "mnc": 14, "cc": 7, "la": 1201, "carrier": 1234, "band": 4, "offset": 0}


def example_mcch(k: int = 0, cell: dict = SIM_CELL) -> list:
    """SCH/F blocks for the MCCH: a group call set-up, connect, transmission grant and release."""
    calls = [(9001, 2001001, False), (9002, 2001002, True), (9003, 2001003, False)]
    gssi, issi, enc = calls[k % len(calls)]
    cid = 100 + k % 50
    ch = cell["carrier"] + 3
    return [mac_resource(gssi, d_setup(cid, issi, encrypted=enc), chan_alloc=chan_alloc_bits(ch, 0b0100)),
            mac_resource(issi, d_connect(cid), chan_alloc=chan_alloc_bits(ch, 0b0100)),
            mac_resource(gssi, d_tx_granted(cid, issi + 7)),
            mac_resource(gssi, d_release(cid))]


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.35 s of a cell's main carrier (BSCH first) at 0 Hz offset for the simulator."""
    return tetra_modulate(SIM_CELL, example_mcch(k), fs, 0.0, n_frames=6, amplitude=1.0,
                          rng=np.random.default_rng(abs(int(k))))


plan_tuning = make_plan_tuning("TETRA")


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class ChannelizerTetra(_AcarsChannelizer):
    CUTOFF = 15e3


class _Template:
    def __init__(self, name: str, sps: float):
        self.name = name
        bits = TRAIN_BITS[name]
        self.k_train = TRAIN_AT[name]
        self.dphi = DPHI[bits_to_dibits(bits)]
        self.K = self.dphi.size
        self.rot = np.exp(-1j * self.dphi).astype(np.complex64)
        self.R = np.round(np.arange(-1, self.K) * sps).astype(np.int64)      # R[j+1] = symbol j
        self.lags = self.R[1:] - self.R[:-1]


class _TetraDemod:
    PROTOCOL = "tetra"
    THRESH = {"y": 0.72, "n": 0.82, "p": 0.82}
    CHUNK_S = 0.05
    ENC_REPORT_S = 30.0

    def __init__(self, fs: float, cfg: dict, row: int):
        self.fs = fs
        self.cfg = cfg
        self.row = row
        self.freq = float(cfg.get("freq", 0.0))
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.label = str(cfg.get("label") or f"TETRA {self.freq / 1e6:.5f} MHz")
        self.sps = fs / SYM_RATE
        g = rrc_taps(self.sps, 0.35, 8)
        self.h = (g / g.sum()).astype(np.float32)
        self.tm = {k: _Template(k, self.sps) for k in ("y", "n", "p")}
        self.lb = int(126 * self.sps) + 6
        self.la = int(150 * self.sps) + 6
        self.messages: list[dict] = []
        self.counts = {"frames": 0, "messages": 0, "crc_errors": 0, "corrected": 0, "bsch": 0, "bnch": 0,
                       "mcch_blocks": 0, "skipped_traffic": 0, "encrypted_pdus": 0, "no_cell_yet": 0}
        self.cell: dict = {}
        self.sysinfo: dict = {}
        self.scr = None
        if all(k in cfg for k in ("mcc", "mnc", "color_code")):
            self.scr = scramble_init(int(cfg["mcc"]), int(cfg["mnc"]), int(cfg["color_code"]))
        self.anchor = None                  # (absolute burst start sample, slot count)
        self.calls: dict[int, dict] = {}
        self.cell_encrypted = False
        self._enc_reported = 0.0
        self.level_db = None
        self.snr_db = None
        self.freq_err = None
        self.last_t = 0.0
        self.cpu = 0.0
        self.base = 0
        self._reset()

    def _reset(self):
        self.zi = np.zeros(self.h.size - 1, np.complex64)
        self.y = np.zeros(0, np.complex64)
        self.search_from = 0
        self.pending = 0

    def gap(self) -> None:
        self._search(time.time(), final=True)
        self.base += self.y.size + 10 ** 6
        self.anchor = None
        self._reset()

    def feed(self, z: np.ndarray, now: float) -> None:
        t0 = time.thread_time()
        if z.size == 0:
            return
        yy, self.zi = signal.lfilter(self.h, [1.0], z.astype(np.complex64), zi=self.zi)
        self.y = np.concatenate([self.y, yy.astype(np.complex64)])
        self.pending += z.size
        if self.pending >= self.CHUNK_S * self.fs:
            self._search(now, final=False)
            self.pending = 0
        self.cpu += time.thread_time() - t0

    # ---- sync search ------------------------------------------------------------------
    def _metrics(self, Y: np.ndarray, start: int, L: int) -> dict:
        lagd = {}
        for t in self.tm.values():
            for lag in set(t.lags.tolist()):
                if lag not in lagd:
                    d = Y[lag:] * np.conj(Y[:-lag])
                    lagd[lag] = (d, np.abs(d))
        out = {}
        pw_np = None
        for name, t in self.tm.items():
            C = np.zeros(L, np.complex64)
            P = np.zeros(L, np.float32)
            same_np = name == "p" and pw_np is not None
            for j in range(t.K):
                lag = int(t.lags[j])
                i0 = start + int(t.R[j])            # index into the lag-d array (d[i] = Y[i+lag] Y*[i])
                d, a = lagd[lag]
                C += d[i0:i0 + L] * t.rot[j]
                if not same_np:
                    P += a[i0:i0 + L]
            if same_np:
                P = pw_np
            elif name == "n":
                pw_np = P
            out[name] = (C, P)
        return out

    def _search(self, now: float, final: bool) -> None:
        Y = self.y
        start = max(self.search_from, self.lb)
        end = Y.size - (int(30 * self.sps) if final else self.la)
        if end > start:
            L = end - start
            met = self._metrics(Y, start, L)
            score = {k: np.abs(C) / (P + 1e-12) for k, (C, P) in met.items()}
            hit = np.zeros(L, bool)
            for k, s in score.items():
                hit |= s >= self.THRESH[k]
            cand = np.flatnonzero(hit)
            pos = start
            w = int(math.ceil(self.sps))
            for i in cand:
                n = int(i) + start
                if n < pos:
                    continue
                lo = int(i)
                best = None
                for k, s in score.items():
                    seg = s[lo:lo + w + 1]
                    j = int(np.argmax(seg))
                    v = float(seg[j]) - self.THRESH[k]
                    if best is None or v > best[0]:
                        best = (v, k, lo + j)
                _v, k, j = best
                nxt = self._burst(k, j + start, now)
                pos = nxt
            self.search_from = max(pos, end)
        cut = min(self.search_from, Y.size) - self.lb
        if cut > 0:
            self.y = self.y[cut:]
            self.search_from -= cut
            self.base += cut

    def _interp(self, t) -> np.ndarray:
        t = np.asarray(t, np.float64)
        i = np.floor(t).astype(np.int64)
        fr = (t - i).astype(np.float32)
        return self.y[i] * (1 - fr) + self.y[i + 1] * fr

    def _burst(self, name: str, n: int, now: float) -> int:
        t = self.tm[name]
        skip = int(n + 200 * self.sps)
        # needs the cell's scrambling for normal bursts
        if name != "y" and self.scr is None:
            self.counts["no_cell_yet"] += 1
            return skip
        # fine timing over +-1 sample, symbol-exact (fractional) positions
        rel = np.arange(-1, t.K) * self.sps
        best = None
        for dt in np.arange(-1.0, 1.0001, 0.25):
            v = self._interp(n + dt + rel)
            d = v[1:] * np.conj(v[:-1])
            C = complex(np.sum(d * t.rot))
            m = abs(C) / (float(np.sum(np.abs(d))) + 1e-12)
            if best is None or m > best[0]:
                best = (m, n + dt, C)
        m, t0, C = best
        if m < self.THRESH[name]:
            return n + 1
        theta = math.atan2(C.imag, C.real)
        start = t0 - t.k_train * self.sps                       # burst symbol 0
        tk = start + np.arange(-1, SLOT_SYMS) * self.sps
        if tk[0] < 0 or tk[-1] + 1 >= self.y.size:
            return n + 1
        v = self._interp(tk)
        d = v[1:] * np.conj(v[:-1]) * np.complex64(np.exp(-1j * theta))
        mag = float(np.mean(np.abs(d))) + 1e-12
        d = d / mag
        soft = np.stack([-d.imag, -d.real], axis=1).ravel() * math.sqrt(2)      # 510 soft bits, + = 1
        ideal = (np.sign(d.real) + 1j * np.sign(d.imag)) / math.sqrt(2)
        snr = 10 * math.log10(1.0 / max(float(np.mean(np.abs(d - ideal) ** 2)), 1e-6))
        level = 10 * math.log10(float(np.mean(np.abs(v) ** 2)) + 1e-20)
        abs_start = self.base + start
        # numbering from the last anchor (BSCH or a decoded control burst)
        slot_no = None
        if self.anchor is not None:
            k = (abs_start - self.anchor[0]) / (SLOT_SYMS * self.sps)
            if abs(k - round(k)) * SLOT_SYMS <= 4.0:
                slot_no = self.anchor[1] + int(round(k))
            elif name != "y":
                return n + 1                                     # off the slot grid: a false sync
        self.counts["frames"] += 1
        meta = {"now": now, "level": level, "snr": snr, "theta": theta}
        if name == "y":
            good = self._sdb(soft, abs_start, meta)
        else:
            good = self._ndb(soft, name == "p", abs_start, slot_no, meta) or slot_no is not None
        if not good:                       # possibly a false sync: don't skip over a real burst
            self.counts["frames"] -= 1
            return int(n + self.sps)
        self.freq_err = theta / (2 * math.pi) * SYM_RATE
        return int(t0 + (SLOT_SYMS - 30) * self.sps)

    # ---- burst contents ---------------------------------------------------------------
    def _tn_fn_mn(self, slot_no) -> tuple:
        if slot_no is None:
            return None, None, None
        tn = slot_no % 4 + 1
        fr = slot_no // 4
        return tn, fr % 18 + 1, (fr // 18) % 60 + 1

    def _sdb(self, soft, abs_start, meta) -> None:
        b, ok, nfix = decode_block(soft[94:214], "bsch", BSCH_INIT)
        if not ok:
            self.counts["crc_errors"] += 1
            return False
        self.counts["bsch"] += 1
        self.counts["corrected"] += nfix > 0
        s = parse_sync(b)
        self.cell = s
        self.scr = scramble_init(s["mcc"], s["mnc"], s["color_code"])
        fr = (s["multiframe"] - 1) * 18 + (s["frame"] - 1)
        self.anchor = (abs_start, fr * 4 + s["timeslot"] - 1)
        self._emit(dict(kind="net_status", name="BSCH (cell synchronisation)", mcc=s["mcc"], mnc=s["mnc"],
                        color_code=s["color_code"], timeslot=s["timeslot"], frame=s["frame"],
                        multiframe=s["multiframe"], system_code=s["system_code"], system_id=None, corrected=nfix,
                        raw=bits_to_int(b).to_bytes(8, "big").hex()), meta)
        self._aach(soft[252:282])
        self._decode_mac(soft[282:498], "sch_hd", self._tn_fn_mn(self.anchor[1]), meta, bnch=True)
        return True

    def _aach(self, soft30) -> tuple:
        bits = (np.asarray(soft30) > 0).astype(np.uint8) ^ scramble_seq(self.scr, 30)
        v, dist = rm3014_decode(bits)
        return (v >> 12) & 3, (v >> 6) & 0x3F, v & 0x3F, dist

    def _ndb(self, soft, split: bool, abs_start, slot_no, meta) -> None:
        tn_fn_mn = self._tn_fn_mn(slot_no)
        tn = tn_fn_mn[0]
        h, f1, _f2, dist = self._aach(np.concatenate([soft[230:244], soft[266:282]]))
        if dist <= 2:
            control = h == 0 or f1 in (1, 2)
        else:
            n_scch = int(self.sysinfo.get("n_scch", 0) or 0)
            control = tn is None or tn <= 1 + n_scch
        if not control:
            self.counts["skipped_traffic"] += 1
            return dist <= 2
        got = False
        if split:
            for seg in (soft[14:230], soft[282:498]):
                got |= self._decode_mac(seg, "sch_hd", tn_fn_mn, meta)
        else:
            got = self._decode_mac(np.concatenate([soft[14:230], soft[282:498]]), "sch_f", tn_fn_mn, meta)
        if got and slot_no is not None:
            self.anchor = (abs_start, slot_no)
        return got

    def _decode_mac(self, soft, kind, tn_fn_mn, meta, bnch: bool = False) -> bool:
        b, ok, nfix = decode_block(soft, kind, self.scr)
        if not ok:
            self.counts["crc_errors"] += 1
            return False
        self.counts["mcch_blocks"] += 1
        self.counts["corrected"] += nfix > 0
        tn = tn_fn_mn[0]
        for p in parse_mac_block(b, kind):
            self._pdu(p, dict(meta, timeslot=tn, frame=tn_fn_mn[1], corrected=nfix, bnch=bnch))
        return True

    def _voice(self, ca: dict | None) -> tuple:
        if not ca:
            return None, None, None
        ts = [i + 1 for i in range(4) if ca["timeslots"] & (8 >> i)]
        band = ca.get("band", self.sysinfo.get("band"))
        off = ca.get("offset", self.sysinfo.get("offset", 0))
        f = carrier_freq(band, ca["carrier"], off) if band is not None else None
        return ca["carrier"], (ts[0] if ts else None), f

    def _pdu(self, p: dict, meta: dict) -> None:
        now = meta["now"]
        common = {"timeslot": meta.get("timeslot"), "corrected": meta.get("corrected", 0),
                  "color_code": self.cell.get("color_code"), "mcc": self.cell.get("mcc"), "mnc": self.cell.get("mnc")}
        name = p.get("pdu")
        if name == "SYSINFO":
            self.counts["bnch"] += 1
            self.sysinfo = p
            self._emit(dict(common, kind="rfss_status", name="SYSINFO (BNCH)", area=p["area"], site=p["area"],
                            system_id=None, channel=p["main_carrier"], main_carrier=p["main_carrier"],
                            main_carrier_freq=p["main_carrier_freq"], band=p["band"], n_scch=p["n_scch"],
                            services=p["services"], aie_service=p["aie_service"]), meta)
            return
        if name == "encrypted":
            self.counts["encrypted_pdus"] += 1
            if not self.cell_encrypted or now - self._enc_reported >= self.ENC_REPORT_S:
                self.cell_encrypted = True
                self._enc_reported = now
                self._emit(dict(common, kind="other", name="Cell uses air-interface encryption (not decoded)",
                                encrypted=True, cell_encrypted=True), meta)
            return
        if p.get("mac") != "MAC-RESOURCE" or "pdu_type" not in p:
            return
        ssi = p.get("ssi")
        cid = p.get("call_id")
        ch, vts, vf = self._voice(p.get("chan_alloc"))
        base = dict(common, name=p["pdu"], call_id=cid, address=ssi)
        if ch is not None:
            base.update(channel=ch, voice_slot=vts, voice_freq=vf)
        t = p["pdu_type"]
        if t == 7:                                   # D-SETUP
            group = p.get("comm_type", "").startswith("point-to-multipoint") or p.get("comm_type") == "broadcast"
            m = dict(base, source=p.get("calling_ssi"), encrypted=p.get("e2e_encrypted"), priority=p.get("priority"),
                     comm_type=p.get("comm_type"), emergency=p.get("priority", 0) >= 15)
            if group:
                m.update(kind="grant", talkgroup=ssi, call_type="group")
                if cid is not None:
                    self.calls[cid] = {"talkgroup": ssi, "t": now, "encrypted": m["encrypted"],
                                       "channel": base.get("channel"), "voice_slot": base.get("voice_slot"),
                                       "voice_freq": base.get("voice_freq")}
            else:
                m.update(kind="other", target=ssi, call_type="individual")
            self._emit(m, meta)
        elif t in (2, 11):                           # D-CONNECT / D-TX-GRANTED
            c = self.calls.get(cid)
            src = ssi if t == 2 else p.get("tx_ssi")
            if c is None:
                self._emit(dict(base, kind="other", source=src), meta)
                return
            c["t"] = now
            m = dict(base, kind="grant_update", talkgroup=c["talkgroup"], source=src, encrypted=c["encrypted"])
            for k in ("channel", "voice_slot", "voice_freq"):
                m.setdefault(k, c[k])
            if ch is not None:
                c.update(channel=ch, voice_slot=vts, voice_freq=vf)
            self._emit(m, meta)
        elif t == 6:                                 # D-RELEASE
            c = self.calls.pop(cid, None)
            if c is None:
                self._emit(dict(base, kind="other"), meta)
            else:
                self._emit(dict(base, kind="call_end", talkgroup=c["talkgroup"], channel=c["channel"],
                                cause=p.get("disconnect_cause")), meta)
        else:
            self._emit(dict(base, kind="other"), meta)
        if len(self.calls) > 500:
            self.calls = {k: v for k, v in self.calls.items() if now - v["t"] < 600}

    def _emit(self, m: dict, meta: dict) -> None:
        now = meta["now"]
        m.update(protocol="tetra", time=now, freq=self.freq, label=self.label,
                 level_db=round(meta["level"], 1), snr_db=round(meta["snr"], 1))
        self.counts["messages"] += 1
        self.level_db, self.snr_db, self.last_t = meta["level"], meta["snr"], now
        self.messages.append(compat(m))

    def status(self, now: float) -> dict:
        d = dict(self.counts)
        c = self.cell
        d.update(freq=self.freq, freq_offset=self.offset, label=self.label,
                 level_db=None if self.level_db is None else round(self.level_db, 1),
                 snr_db=None if self.snr_db is None else round(self.snr_db, 1),
                 freq_error_hz=None if self.freq_err is None else round(self.freq_err),
                 last_message=self.last_t or None, locked=bool(self.last_t and now - self.last_t < 3.0),
                 mcc=c.get("mcc"), mnc=c.get("mnc"), color_code=c.get("color_code"),
                 area=self.sysinfo.get("area"), cell_encrypted=self.cell_encrypted)
        return d


class TETRAReceiver(TrunkReceiverBase):
    """TETRA downlink (a cell's main carrier: BSCH, BNCH and MCCH) for one or more channels.

    channels: [{"freq", "freq_offset", "label", optional "mcc", "mnc", "color_code" (to decode
    before the first BSCH is heard)}].  Messages carry "protocol": "tetra", "timeslot", "mcc",
    "mnc", "color_code"; SYSINFO adds "area" (location area)."""

    PROTOCOL = "tetra"
    CHANNELIZER = ChannelizerTetra
    TARGET = 100e3
    AFC_THRESH_HZ = 3000.0              # differential pi/4-DQPSK fails near 5 kHz (90 deg per symbol)

    def _make_demods(self, fs_out, cfg, row):
        return [_TetraDemod(fs_out, cfg, row)]


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """Cheap 0..1 confidence that the channel at offset_hz is a TETRA downlink, from ~1 s of IQ:
    pi/4-DQPSK training sequences recurring at multiples of the 255-symbol timeslot."""
    x = np.asarray(iq, np.complex64)[:int(1.0 * fs)]
    chz = ChannelizerTetra(fs, [float(offset_hz)], target=100e3)
    z = chz.process(x)[0]
    fo = chz.fs_out
    if z.size < fo * 0.1:
        return 0.0
    dm = _TetraDemod(fo, {}, 0)
    y = signal.lfilter(dm.h, [1.0], z).astype(np.complex64)
    start = dm.lb
    L = y.size - dm.la - start
    if L <= 0:
        return 0.0
    met = dm._metrics(y, start, L)
    s = np.zeros(L)
    for k, (C, P) in met.items():
        s = np.maximum(s, np.abs(C) / (P + 1e-12) - (dm.THRESH[k] - 0.8))
    idx = np.flatnonzero(s >= 0.88)
    pk = []
    w = int(math.ceil(dm.sps))
    last = -10 ** 9
    for i in idx:
        if i <= last:
            continue
        j = int(i + np.argmax(s[i:i + w + 1]))
        pk.append(j)
        last = j + w
    dur = z.size / fo
    return periodic_score(pk, SLOT_SYMS * dm.sps, 2.0, 0.5 * dur * SYM_RATE / SLOT_SYMS, max_k=4)
