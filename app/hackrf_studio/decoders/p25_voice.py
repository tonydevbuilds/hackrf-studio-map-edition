"""P25 Phase 1 voice channel receiver (C4FM, 4800 baud): HackRF IQ in, 8 kHz audio, call
events (talkgroup, source unit, encryption) and statistics out.  Receive only.

Encrypted calls: never decrypted.  A call is encrypted when its encryption sync
(HDU or LDU2) carries an ALGID other than 0x80, or when the link control's
service options or protected bit say so.  Voice frames are held (undecoded) until
the call is known to be clear, and thrown away if it is encrypted, so an
encrypted call produces no audio at all, only an event with encrypted=True,
the ALGID and the key id.

Signal chain
------------
1. One channel cut out of the IQ by p25's overlap-save channelizer (9 kHz
   cut-off, 20-40 kHz out), FM discriminator, one-symbol integrate-and-dump,
   frame-sync correlation with per-frame level/offset fit, status symbols
   skipped (the control-channel front end of p25.py, reused through a subclass).
   The fit is then refined decision-directed over the whole frame, which
   follows small frequency drifts over a 180 ms LDU.
2. NID (BCH 63,16) -> NAC and DUID.  HDU (0), LDU1 (5), LDU2 (A), TDU (3), TDULC (F).
3. LDU: 9 IMBE frames of 72 dibits, 24 hex words (6 bits + Hamming(10,6,3)) in
   six 20-dibit blocks and 16 dibits of low-speed data.  LDU1 words: link
   control, RS(24,12,13) over GF(64); LDU2 words: encryption sync (MI 72 bits,
   ALGID 8, KID 16), RS(24,16,9).  HDU: 36 words each Golay(18,6) (shortened
   Golay 24,12), RS(36,20,17): MI, MFID, ALGID, KID, TGID.
4. IMBE frames -> imbe.ImbeDecoder (one per call) -> 8 kHz float32.

Reed-Solomon: GF(2^6), primitive x^6 + x + 1, generator roots alpha^1..alpha^(n-k),
symbols sent highest power first (the convention DSD/OP25 use).  Hamming(10,6,3)
generator as published in DSD's Hamming.hpp.  The HDU's Golay(18,6) bit order is
NOT verified (see UNVERIFIED); the HDU is only trusted when its RS check passes,
and the LDUs carry the same information anyway.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
from scipy import signal

from . import imbe
from . import p25
from .common import ChannelAfc

UNVERIFIED = [
    "HDU Golay(18,6): data 6 bits then 11 parity bits of IMBE's Golay(23,12) generator (data in the low 6 "
    "of the 12) then an overall parity bit - the bit order of the real code is not checked; the HDU is only "
    "used when its Reed-Solomon check passes.",
    "Hex word bit order (6 data bits MSB first, then the 4 Hamming parity bits) and the RS symbol order "
    "follow DSD's LDU code; not checked against a recording in this project.",
    "Low-speed data (16 dibits per LDU) is skipped, not decoded.",
    "TDULC link control is not parsed (it ends the call).",
] + ["IMBE: " + s for s in imbe.UNVERIFIED]

DUID_HDU, DUID_TDU, DUID_LDU1, DUID_LDU2, DUID_TDULC = 0x0, 0x3, 0x5, 0xA, 0xF
ALGID_CLEAR = 0x80

# data-dibit offsets inside an LDU (sync = 0..23, NID = 24..55), status symbols not counted
IMBE_OFF = (56, 128, 220, 312, 404, 496, 588, 680, 768)
HEX_OFF = (200, 292, 384, 476, 568, 660)       # 4 hex words (5 dibits each) per block
LSD_OFF = 752
LDU_DATA = 840                                  # data dibits; 864 with status symbols
HDU_DATA = 56 + 36 * 9                          # 380; 396 with status and padding
TDU_DATA = 70

ALGORITHMS = {0x80: "clear", 0x81: "DES-OFB", 0x83: "Triple DES", 0x84: "AES-256", 0x85: "AES-128",
              0x9F: "DES-XL", 0xA0: "DVI-XL", 0xA1: "DVP-XL", 0xAA: "ADP (RC4)"}


# --------------------------------------------------------------------------
# GF(64) Reed-Solomon
# --------------------------------------------------------------------------
def _gf_tables():
    exp = np.zeros(128, np.int64)
    log = np.zeros(64, np.int64)
    x = 1
    for i in range(63):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x40:
            x ^= 0x43
    exp[63:126] = exp[:63]
    return exp, log


_EXP, _LOG = _gf_tables()


def _mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(_EXP[_LOG[a] + _LOG[b]])


def _div(a: int, b: int) -> int:
    if a == 0:
        return 0
    return int(_EXP[(_LOG[a] - _LOG[b]) % 63])


def _poly_eval(p, x: int) -> int:
    """p[0] + p[1] x + ..."""
    y = 0
    for c in reversed(p):
        y = _mul(y, x) ^ int(c)
    return y


def _rs_gen(nroots: int) -> list[int]:
    g = [1]                                   # low order first
    for j in range(1, nroots + 1):
        a = int(_EXP[j])
        ng = [0] * (len(g) + 1)
        for i, c in enumerate(g):
            ng[i + 1] ^= c
            ng[i] ^= _mul(c, a)
        g = ng
    return g


_RS_GENS: dict[int, list[int]] = {}


def rs_encode(data, nroots: int) -> list[int]:
    """Systematic RS over GF(64): data symbols (sent first, highest power first) -> parity symbols."""
    g = _RS_GENS.setdefault(nroots, _rs_gen(nroots))
    reg = [0] * nroots                       # remainder, highest power first
    for d in data:
        fb = int(d) ^ reg[0]
        reg = reg[1:] + [0]
        if fb:
            for i in range(nroots):
                reg[i] ^= _mul(fb, g[nroots - 1 - i])
    return reg


def rs_decode(word, nroots: int) -> tuple[list[int], int]:
    """Received symbols (data then parity, sent order) -> (corrected symbols, errors fixed),
    errors = -1 when uncorrectable (symbols returned as received)."""
    r = [int(v) & 0x3F for v in word]
    n = len(r)
    # r[i] is the coefficient of x^(n-1-i)
    S = []
    for j in range(1, nroots + 1):
        a = int(_EXP[j])
        y = 0
        for v in r:
            y = _mul(y, a) ^ v
        S.append(y)
    if not any(S):
        return r, 0
    # Berlekamp-Massey
    C, B = [1], [1]
    Lc, m, b = 0, 1, 1
    for k in range(nroots):
        d = S[k]
        for i in range(1, Lc + 1):
            if i < len(C):
                d ^= _mul(C[i], S[k - i])
        if d == 0:
            m += 1
            continue
        coef = _div(d, b)
        T = list(C)
        need = len(B) + m
        if len(C) < need:
            C = C + [0] * (need - len(C))
        for i, bv in enumerate(B):
            C[i + m] ^= _mul(coef, bv)
        if 2 * Lc <= k:
            Lc, B, b, m = k + 1 - Lc, T, d, 1
        else:
            m += 1
    C = C[:Lc + 1]
    if Lc == 0 or Lc > nroots // 2:
        return r, -1
    # Chien search over the n positions actually sent
    pos = []
    for p in range(n):                        # degree p
        if _poly_eval(C, int(_EXP[(63 - p) % 63])) == 0:
            pos.append(p)
    if len(pos) != Lc:
        return r, -1
    # Forney (first root alpha^1): e = Omega(X^-1) / Lambda'(X^-1)
    Om = [0] * nroots
    for i in range(nroots):
        for j in range(min(i, Lc) + 1):
            Om[i] ^= _mul(C[j], S[i - j])
    dC = [C[i] if i % 2 == 1 else 0 for i in range(1, len(C))]     # formal derivative
    out = list(r)
    for p in pos:
        xinv = int(_EXP[(63 - p) % 63])
        den = _poly_eval(dC, xinv)
        if den == 0:
            return r, -1
        e = _div(_poly_eval(Om, xinv), den)
        out[n - 1 - p] ^= e
    return out, len(pos)


# --------------------------------------------------------------------------
# Hamming(10,6,3) hex words, Golay(18,6) for the HDU
# --------------------------------------------------------------------------
_H10_GEN = (0b1110, 0b1101, 0b1011, 0b0111, 0b0011, 0b1100)    # parity of data bit 0 (MSB) .. 5


def hamming10_encode(d6: int) -> int:
    p = 0
    for i in range(6):
        if (d6 >> (5 - i)) & 1:
            p ^= _H10_GEN[i]
    return ((d6 & 0x3F) << 4) | p


_H10_CODES = np.array([hamming10_encode(d) for d in range(64)], np.int64)


def hamming10_decode(w10: int) -> tuple[int, int]:
    """10-bit word -> (6 data bits, errors: 0, 1 fixed, 2 = uncorrectable (data as received))."""
    dist = np.bitwise_count(_H10_CODES ^ int(w10))
    i = int(np.argmin(dist))
    dmin = int(dist[i])
    if dmin <= 1:
        return i, dmin
    return (int(w10) >> 4) & 0x3F, 2


def golay18_encode(d6: int) -> int:
    c23 = imbe.golay_encode(int(d6) & 0x3F)              # 12 data bits: 6 zeros + d6
    par = c23 & 0x7FF
    ov = bin(c23).count("1") & 1
    return ((int(d6) & 0x3F) << 12) | (par << 1) | ov


_G18_CODES = np.array([golay18_encode(d) for d in range(64)], np.int64)


def golay18_decode(w18: int) -> tuple[int, int]:
    dist = np.bitwise_count(_G18_CODES ^ int(w18))
    i = int(np.argmin(dist))
    return i, int(dist[i]) if dist[i] <= 3 else -1


# --------------------------------------------------------------------------
# bit helpers
# --------------------------------------------------------------------------
def _bytes_to_hex(b: bytes) -> list[int]:
    bits = np.unpackbits(np.frombuffer(bytes(b), np.uint8))
    return [int("".join(map(str, bits[i:i + 6])), 2) for i in range(0, bits.size, 6)]


def _hex_to_bytes(h) -> bytes:
    bits = []
    for v in h:
        bits += [(int(v) >> (5 - i)) & 1 for i in range(6)]
    return bytes(np.packbits(np.array(bits, np.uint8)))


def _int_to_dibits(v: int, nbits: int) -> list[int]:
    return [(v >> (nbits - 2 - 2 * i)) & 3 for i in range(nbits // 2)]


def _dibits_to_int(d) -> int:
    v = 0
    for x in d:
        v = (v << 2) | int(x)
    return v


# --------------------------------------------------------------------------
# Link control / encryption sync
# --------------------------------------------------------------------------
def lc_group_voice(talkgroup: int, source: int, encrypted: bool = False, emergency: bool = False,
                   mfid: int = 0, priority: int = 4) -> bytes:
    """9-byte link control, format 0x00 (group voice channel user)."""
    svc = (0x80 if emergency else 0) | (0x40 if encrypted else 0) | (priority & 7)
    return bytes([0x00, mfid & 0xFF, svc, 0]) + int(talkgroup).to_bytes(2, "big") + int(source).to_bytes(3, "big")


def lc_unit_to_unit(target: int, source: int, encrypted: bool = False, emergency: bool = False) -> bytes:
    svc = (0x80 if emergency else 0) | (0x40 if encrypted else 0) | 4
    return bytes([0x03, 0x00, svc]) + int(target).to_bytes(3, "big") + int(source).to_bytes(3, "big")


def parse_lc(lc: bytes) -> dict:
    """9-byte link control -> fields.  Protected (encrypted) LC is reported, not read."""
    lc = bytes(lc)
    lcf = lc[0]
    d = {"lcf": lcf, "lco": lcf & 0x3F, "mfid": lc[1], "protected": bool(lcf & 0x80)}
    if d["protected"]:
        d["encrypted"] = True
        return d
    if d["mfid"] not in (0x00, 0x01) and not (lcf & 0x40):
        d["vendor"] = True
        return d
    svc = lc[2]
    if d["lco"] == 0x00:
        d.update(kind="group", emergency=bool(svc & 0x80), encrypted=bool(svc & 0x40), service_options=svc,
                 talkgroup=int.from_bytes(lc[4:6], "big"), source=int.from_bytes(lc[6:9], "big"))
    elif d["lco"] == 0x03:
        d.update(kind="unit", emergency=bool(svc & 0x80), encrypted=bool(svc & 0x40), service_options=svc,
                 target=int.from_bytes(lc[3:6], "big"), source=int.from_bytes(lc[6:9], "big"))
    return d


def es_bytes(algid: int = ALGID_CLEAR, kid: int = 0, mi: bytes = bytes(9)) -> bytes:
    """12-byte encryption sync: MI (9), ALGID, KID (2)."""
    return bytes(mi).ljust(9, b"\0")[:9] + bytes([algid & 0xFF]) + int(kid).to_bytes(2, "big")


# --------------------------------------------------------------------------
# Frame building (test signals)
# --------------------------------------------------------------------------
def _place(data_dibits, total: int | None = None, status: int = p25.STATUS_DIBIT) -> np.ndarray:
    data = np.asarray(data_dibits, np.int64)
    n_data = data.size
    if total is None:
        total = n_data + (n_data - 1) // 35
        total = -(-total // 36) * 36
    out = np.zeros(total, np.int64)
    pos = np.arange(total)
    out[(pos % 36) == 35] = status
    out[p25.data_positions(n_data)] = data
    return out


def _header(nac: int, duid: int) -> list[int]:
    return list(p25.SYNC_DIBITS) + _int_to_dibits(p25.nid_encode(nac, duid), 64)


def _hex_words_dibits(words) -> list[int]:
    out = []
    for w in words:
        out += _int_to_dibits(hamming10_encode(int(w)), 10)
    return out


def build_ldu(duid: int, imbe_frames, words, nac: int = 0x293) -> np.ndarray:
    """LDU1/LDU2 dibits (864): 9 IMBE frames (72 dibits each) and 24 hex words."""
    frames = [np.asarray(f, np.int64) for f in imbe_frames]
    if len(frames) != 9:
        raise ValueError("an LDU carries 9 IMBE frames")
    data = np.zeros(LDU_DATA, np.int64)
    data[:56] = _header(nac, duid)
    for off, f in zip(IMBE_OFF, frames):
        data[off:off + 72] = f
    hx = _hex_words_dibits(words)
    for i, off in enumerate(HEX_OFF):
        data[off:off + 20] = hx[20 * i:20 * i + 20]
    data[LSD_OFF:LSD_OFF + 16] = 0                       # low-speed data: zeros (a valid codeword)
    return _place(data)


def build_ldu1(imbe_frames, lc: bytes, nac: int = 0x293) -> np.ndarray:
    h = _bytes_to_hex(lc)
    return build_ldu(DUID_LDU1, imbe_frames, h + rs_encode(h, 12), nac)


def build_ldu2(imbe_frames, es: bytes | None = None, nac: int = 0x293) -> np.ndarray:
    h = _bytes_to_hex(es if es is not None else es_bytes())
    return build_ldu(DUID_LDU2, imbe_frames, h + rs_encode(h, 8), nac)


def build_hdu(talkgroup: int, algid: int = ALGID_CLEAR, kid: int = 0, mi: bytes = bytes(9), mfid: int = 0,
              nac: int = 0x293) -> np.ndarray:
    body = bytes(mi).ljust(9, b"\0")[:9] + bytes([mfid & 0xFF, algid & 0xFF]) + int(kid).to_bytes(2, "big") \
        + int(talkgroup).to_bytes(2, "big")
    h = _bytes_to_hex(body)
    words = h + rs_encode(h, 16)
    data = list(_header(nac, DUID_HDU))
    for w in words:
        data += _int_to_dibits(golay18_encode(w), 18)
    return _place(data)


def build_tdu(nac: int = 0x293) -> np.ndarray:
    return _place(list(_header(nac, DUID_TDU)) + [0] * 14)


def vowel_params(t: float, k: int = 0) -> tuple[float, np.ndarray, callable]:
    """A vowel-like test sound at time t (s): f0 gliding around 110-170 Hz (offset by k),
    voiced up to ~3 kHz, two-formant envelope."""
    f0 = 135.0 + 15.0 * k % 60 + 25.0 * math.sin(2 * math.pi * 1.3 * t)
    F1, F2 = (700.0, 1200.0) if (int(t * 2.5) + k) % 2 == 0 else (400.0, 2000.0)

    def amps(f):
        f = np.asarray(f, np.float64)
        env = np.exp(-((f - F1) / 220.0) ** 2) + 0.6 * np.exp(-((f - F2) / 300.0) ** 2) + 0.05
        return 0.09 * env

    L, _fq = imbe.ImbeEncoder.harmonics(f0)
    voiced = np.arange(1, L + 1) * f0 < 3000.0
    return f0, voiced, amps


def make_call(talkgroup: int = 1001, source: int = 1234501, n_ldu: int = 4, encrypted: bool = False,
              algid: int | None = None, kid: int = 0, nac: int = 0x293, audio=None, k: int = 0,
              hdu: bool = True, tdu: bool = True) -> list[np.ndarray]:
    """Dibit frames of one voice call: HDU, n_ldu LDUs (LDU1/LDU2 alternating), TDU.
    audio: optional 8 kHz float audio (encoded with the light analysis); otherwise a
    vowel-like sound from vowel_params.  encrypted: ALGID 0x84 (AES-256) unless algid given;
    the 'voice' frames of an encrypted call here are just random bits."""
    if algid is None:
        algid = 0x84 if encrypted else ALGID_CLEAR
    enc_flag = algid != ALGID_CLEAR
    rng = np.random.default_rng(1000 + int(k))
    if audio is not None:
        frames = imbe.ImbeEncoder().encode_audio(audio)
        need = 9 * n_ldu
        frames = (frames + [imbe.silence_frame()] * need)[:need]
    else:
        enc = imbe.ImbeEncoder()
        frames = []
        for i in range(9 * n_ldu):
            if enc_flag:
                frames.append(rng.integers(0, 4, 72))
            else:
                frames.append(enc.encode(*vowel_params(i * 0.02, k)))
    mi = bytes(rng.integers(0, 256, 9).tolist()) if enc_flag else bytes(9)
    out = []
    if hdu:
        out.append(build_hdu(talkgroup, algid, kid, mi, nac=nac))
    lc = lc_group_voice(talkgroup, source, encrypted=enc_flag)
    for j in range(n_ldu):
        fr = frames[9 * j:9 * j + 9]
        if j % 2 == 0:
            out.append(build_ldu1(fr, lc, nac))
        else:
            out.append(build_ldu2(fr, es_bytes(algid, kid, mi), nac))
    if tdu:
        out.append(build_tdu(nac))
    return out


def voice_modulate(frames, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, lead_s: float = 0.02,
                   tail_s: float = 0.02, baud_error: float = 0.0, snr_db: float | None = None, rng=None,
                   gap_s: float = 0.0) -> np.ndarray:
    """C4FM IQ (complex64 at fs, carrier at offset_hz) for a list of dibit frames sent back to
    back.  Before/after: lead_s/tail_s of random symbols (carrier up).  gap_s > 0 puts that much
    unmodulated carrier-off (zeros) in front, like a voice channel keying up."""
    rng = rng if rng is not None else np.random.default_rng()
    dib = np.concatenate([rng.integers(0, 4, int(lead_s * p25.BAUD))] + [np.asarray(f, np.int64) for f in frames]
                         + [rng.integers(0, 4, int(tail_s * p25.BAUD) + 8)])
    sps = 10
    fsi = sps * p25.BAUD
    fr = p25.c4fm_frequency(dib, sps, baud_error)
    ph = 2 * np.pi * np.cumsum(fr) / fsi
    n_out = int(fr.size * fs / fsi)
    t = np.arange(n_out) / fs
    phase = np.interp(t * fsi, np.arange(fr.size), ph) + 2 * np.pi * offset_hz * t + rng.uniform(0, 2 * np.pi)
    x = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    if gap_s > 0:
        x = np.concatenate([np.zeros(int(gap_s * fs), np.complex64), x])
    if snr_db is not None:
        p_noise_chan = amplitude ** 2 / 10 ** (snr_db / 10)
        sigma = math.sqrt(p_noise_chan * fs / 12.5e3 / 2)
        x += (rng.normal(0, sigma, x.size) + 1j * rng.normal(0, sigma, x.size)).astype(np.complex64)
    return x


SIM_CALLS = [(1001, 1234501, False), (1002, 1234502, False), (2001, 1234503, True), (1003, 1234504, False)]
_SIM_CACHE: dict[int, list] = {}


def sim_burst(fs: float, k: int) -> np.ndarray:
    """About 0.8 s of one voice call (HDU, 4 LDUs, TDU) at 0 Hz offset for the simulator.
    Talkgroups/units match p25.example_frames (2001 is encrypted)."""
    i = abs(int(k)) % len(SIM_CALLS)
    tg, src, enc = SIM_CALLS[i]
    frames = _SIM_CACHE.get(i)
    if frames is None:
        frames = _SIM_CACHE[i] = make_call(tg, src, 4, encrypted=enc, nac=p25.SIM_SYSTEM["nac"], k=i)
    return voice_modulate(frames, fs, 0.0, amplitude=1.0, rng=np.random.default_rng(abs(int(k))))


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
class Upsampler48k:
    """8 kHz -> 48 kHz (x6), streaming (keeps the filter state between blocks)."""

    def __init__(self):
        self.h = (signal.firwin(97, 3700.0, window=("kaiser", 8.0), fs=48000.0) * 6.0).astype(np.float32)
        self.zi = np.zeros(self.h.size - 1, np.float32)

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if x.size == 0:
            return np.zeros(0, np.float32)
        up = np.zeros(x.size * 6, np.float32)
        up[::6] = x
        y, self.zi = signal.lfilter(self.h, [1.0], up, zi=self.zi)
        return y.astype(np.float32)


def to_48k(x) -> np.ndarray:
    """One-shot 8 -> 48 kHz for a whole recording (use Upsampler48k for a stream)."""
    return signal.resample_poly(np.asarray(x, np.float32), 6, 1).astype(np.float32)


# --------------------------------------------------------------------------
# Channel demodulator: voice frames
# --------------------------------------------------------------------------
class _VoiceChannel(p25._Channel):
    """p25._Channel with voice framing instead of TSBKs; hands decoded frames to `sink`."""

    RATE_RANGE = 4e-4
    RATES = tuple(np.round(np.linspace(-4e-4, 4e-4, 17), 6))

    def __init__(self, fs: float, cfg: dict, sink):
        super().__init__(fs, cfg, 0)
        self.sink = sink
        self.n_min = int(math.ceil((24 + 32 + 16) * self.sps)) + 4
        self.n_full = int(math.ceil((864 * (1 + self.RATE_RANGE) + 12) * self.sps)) + 4
        self.counts.update(voice_frames=0, ldu=0, hdu=0, tdu=0, nid_errors=0)
        self.expect_nac = cfg.get("nac")
        self.sig_t = 0.0                 # signal time (s) at the end of the data fed so far
        self.rate = 0.0                  # last symbol-clock error estimate

    def feed(self, z: np.ndarray, now: float) -> None:
        self.sig_t += z.size / self.fs
        super().feed(z, now)

    def _frame(self, n: int, now: float, final: bool) -> int:
        f = self.f
        best, t0 = -1.0, float(n)
        for dt in np.arange(-1.0, 1.0001, 0.125):
            v = self._sample(n + dt, np.arange(24))
            v = v - v.mean()
            c = abs(float(np.dot(v, self.tmpl))) / (self.tnorm * (float(np.sqrt((v * v).sum())) + 1e-9))
            if c > best:
                best, t0 = c, n + dt
        sv = self._sample(t0, np.arange(24))
        a, b = np.polyfit(p25.SYNC_SYMS, sv, 1)
        if not (150.0 < abs(a) < 1500.0):
            return n + 1

        def raw(first: int, count: int, rate: float = 0.0):
            p = p25.data_positions(count, first)
            if t0 + (p[-1] + 1) * self.sps * (1 + self.RATE_RANGE) + self.h.size >= f.size:
                return None
            return self._sample(t0, p * (1.0 + rate))

        nid_r = raw(24, 32)
        if nid_r is None:
            return n
        nid_d = p25.slice_symbols((nid_r - b) / a)
        nac, duid, nerr = p25.nid_decode(_dibits_to_int(nid_d))
        if nerr > self.MAX_NID_ERRORS or duid not in p25.DUID_NAMES:
            self.counts["nid_failed"] += 1
            return n + 1
        if self.expect_nac is not None and nac != self.expect_nac and nac not in (0xF7E, 0xF7F):
            self.counts["nid_failed"] += 1
            return n + 1
        n_data = {DUID_HDU: HDU_DATA, DUID_LDU1: LDU_DATA, DUID_LDU2: LDU_DATA, DUID_TDU: TDU_DATA}.get(duid, 56)
        r = raw(0, n_data)
        if r is None:
            if final:
                return int(t0 + 56 * self.sps)
            return n                              # wait for the rest of the frame
        if n_data > 200:
            # symbol clock error (transmitter vs HackRF): pick the rate that best fits the levels
            best_e, best_r = None, 0.0
            for rate in self.RATES:
                rr = r if rate == 0.0 else raw(0, n_data, rate)
                ss = (rr - b) / a
                e = float(np.mean((ss - p25.DIBIT_TO_SYM[p25.slice_symbols(ss)]) ** 2))
                if best_e is None or e < best_e:
                    best_e, best_r, rbest = e, rate, rr
            r = rbest
            self.rate = best_r
        # decision-directed refit over the whole frame (follows drift; better SNR than 24 symbols)
        s = (r - b) / a
        hard = p25.DIBIT_TO_SYM[p25.slice_symbols(s)]
        hard[:24] = p25.SYNC_SYMS
        A = np.vstack([hard, np.ones_like(hard)]).T
        a2, b2 = np.linalg.lstsq(A, r, rcond=None)[0]
        if 150.0 < abs(a2) < 1500.0:
            a, b = a2, b2
            s = (r - b) / a
        resid = s - p25.DIBIT_TO_SYM[p25.slice_symbols(s)]
        snr = 10 * math.log10(5.0 / max(float(np.mean(resid ** 2)), 1e-9))
        seg = self.pw[max(0, int(t0)):max(int(t0) + 1, int(t0 + 120 * self.sps))]
        level = 10 * math.log10(float(seg.mean()) + 1e-20) if seg.size else None
        self.counts["frames"] += 1
        self.counts["nid_errors"] += nerr
        name = p25.DUID_NAMES[duid]
        self.duids[name] = self.duids.get(name, 0) + 1
        self.nac = nac
        self.level_db, self.snr_db, self.last_t = level, round(snr, 1), now
        dib = p25.slice_symbols(s)
        # signal time of this frame's start
        t_frame = self.sig_t - (f.size - t0) / self.fs
        self.sink(duid, nac, dib, t_frame, now)
        used = n_data
        last_pos = used + (used - 1) // 35
        return int(t0 + last_pos * self.sps * (1.0 + self.rate))


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class P25VoiceReceiver:
    """Decodes one P25 Phase 1 voice channel inside the IQ stream.

    fs: IQ rate; freq_offset: channel frequency minus the IQ centre (Hz); freq: the
    channel's RF frequency (reported only); nac: only accept this NAC (None = any);
    afc_hz: start with this frequency correction (a control channel receiver's
    stats()["afc_hz"]: same radio, same crystal error).
    process(iq) only queues a copy (radio thread); a worker thread decodes.
    threaded=False decodes inside process().  Outputs: take_audio() (8 kHz float32),
    take_audio_48k(), take_events(), stats()."""

    MAX_QUEUE_BYTES = 128 << 20
    CALL_TIMEOUT_S = 1.0          # no voice frame for this long (signal time) ends a call
    MAX_AUDIO_S = 60.0            # audio not taken is dropped beyond this

    def __init__(self, fs: float, freq_offset: float, threaded: bool = True, freq: float = 0.0,
                 nac: int | None = None, label: str | None = None, afc_hz: float = 0.0):
        self.fs = float(fs)
        self.freq_offset = float(freq_offset)
        if abs(self.freq_offset) > 0.48 * self.fs:
            raise ValueError("voice channel is outside the tuned band")
        self.freq = float(freq)
        cfg = {"freq": self.freq, "freq_offset": self.freq_offset, "nac": nac,
               "label": label or (f"P25 voice {self.freq / 1e6:.5f} MHz" if self.freq else "P25 voice")}
        self.chz = p25._Channelizer(self.fs, [self.freq_offset])
        self.chan = _VoiceChannel(self.chz.fs_out, cfg, self._on_frame)
        self.afc = ChannelAfc(self.chz, [self.freq])
        if afc_hz:
            self.chz.set_shift(afc_hz)       # the control channel's correction (same radio, same ppm)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._audio: deque = deque()
        self._audio_n = 0
        self._events: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu = 0.0
        self._cpu_q = 0.0
        self._sig_s = 0.0
        self.call: dict | None = None
        self._pending: list = []             # IMBE frames held until the call is known to be clear
        self.vocoder = imbe.ImbeDecoder()
        self.counts = {"calls": 0, "encrypted_calls": 0, "imbe_frames": 0, "imbe_bit_errors": 0,
                       "audio_frames": 0, "frames_withheld": 0, "rs_ok": 0, "rs_failed": 0, "hdu_ok": 0}
        self._up = Upsampler48k()
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="p25voice", daemon=True)
            self._thread.start()

    # ---- radio thread ------------------------------------------------------------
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
        """Samples were lost or the radio retuned."""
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
        self.chan.gap()

    # ---- worker ------------------------------------------------------------------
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
                if isinstance(item, str) and item == "end":
                    self._end_call("ended")
                elif isinstance(item, str):
                    self._do_gap()
                else:
                    self._work(item)
            except Exception:                    # never let one bad block kill the receiver
                import traceback
                traceback.print_exc()
                self._do_gap()

    def _work(self, x: np.ndarray) -> None:
        t0 = time.thread_time()
        y = self.chz.process(x)
        self._cpu += time.thread_time() - t0
        if y.shape[1]:
            self.chan.feed(y[0], time.time())
            self.afc.feed(y)
        self._sig_s += x.size / self.fs
        t1 = time.thread_time()
        c = self.call
        if c is not None and self._sig_s - c["sig_last"] > self.CALL_TIMEOUT_S:
            self._end_call("timeout")
        self._cpu += time.thread_time() - t1

    # ---- frames ------------------------------------------------------------------
    def _on_frame(self, duid: int, nac: int, dib: np.ndarray, t_sig: float, now: float) -> None:
        # runs inside the channel's feed(), whose CPU time the channel already counts
        if duid in (DUID_TDU, DUID_TDULC):
            self.chan.counts["tdu"] += 1
            if self.call is not None:
                self._end_call("tdu")
            return
        if duid not in (DUID_HDU, DUID_LDU1, DUID_LDU2):
            return
        data = dib
        c = self.call
        if c is not None and c["nac"] != nac:
            self._end_call("nac")
            c = None
        if c is None:
            c = self._start_call(nac, now)
        c["sig_last"] = self._sig_s
        c["last"] = now
        if duid == DUID_HDU:
            self.chan.counts["hdu"] += 1
            self._hdu(c, data)
        else:
            self.chan.counts["ldu"] += 1
            frames = [data[o:o + 72] for o in IMBE_OFF]
            words, bad = self._hex_words(data)
            if duid == DUID_LDU1:
                self._ldu1(c, words, bad)
            else:
                self._ldu2(c, words, bad)
            self._voice(c, frames)
        self._update_call(c)

    @staticmethod
    def _hex_words(data) -> tuple[list[int], int]:
        words, bad = [], 0
        for off in HEX_OFF:
            for i in range(4):
                w = _dibits_to_int(data[off + 5 * i:off + 5 * i + 5])
                d, e = hamming10_decode(w)
                bad += e == 2
                words.append(d)
        return words, bad

    def _start_call(self, nac: int, now: float) -> dict:
        self.vocoder.reset()
        self._pending = []
        self.counts["calls"] += 1
        self.call = {"time": now, "last": now, "sig_start": self._sig_s, "sig_last": self._sig_s, "nac": nac,
                     "freq": self.freq, "talkgroup": None, "source": None, "target": None, "encrypted": None,
                     "algid": None, "kid": None, "emergency": False, "imbe_frames": 0, "audio_frames": 0,
                     "bit_errors": 0, "_sent": None}
        self._event("call_start", self.call)
        return self.call

    def _end_call(self, why: str) -> None:
        c = self.call
        if c is None:
            return
        if c["encrypted"] is None:
            self.counts["frames_withheld"] += len(self._pending)   # never confirmed clear: stays silent
        self._pending = []
        c["end_reason"] = why
        self._event("call_end", c)
        self.call = None

    def _public(self, c: dict) -> dict:
        d = {k: v for k, v in c.items() if not k.startswith("_") and not k.startswith("sig_")}
        d["duration"] = round(c["sig_last"] - c["sig_start"] + 0.18, 2)
        d["algorithm"] = ALGORITHMS.get(c["algid"], f"0x{c['algid']:02X}") if c["algid"] is not None else None
        d["error_rate"] = round(c["bit_errors"] / (144.0 * c["imbe_frames"]), 4) if c["imbe_frames"] else None
        return d

    def _event(self, kind: str, c: dict) -> None:
        d = self._public(c)
        d["type"] = kind
        d["event_time"] = time.time()
        with self._lock:
            self._events.append(d)
        c["_sent"] = (c["talkgroup"], c["source"], c["encrypted"], c["emergency"])

    def _update_call(self, c: dict) -> None:
        if (c["talkgroup"], c["source"], c["encrypted"], c["emergency"]) != c["_sent"]:
            self._event("call_update", c)

    def _set_encrypted(self, c: dict, enc: bool) -> None:
        if enc:
            if c["encrypted"] is not True:
                self.counts["encrypted_calls"] += 1
                self.counts["frames_withheld"] += len(self._pending)
            c["encrypted"] = True
            self._pending = []
        elif c["encrypted"] is None:
            c["encrypted"] = False

    def _hdu(self, c: dict, data) -> None:
        words = []
        for i in range(36):
            w = _dibits_to_int(data[56 + 9 * i:56 + 9 * i + 9])
            d, _e = golay18_decode(w)
            words.append(d)
        fixed, ne = rs_decode(words, 16)
        if ne < 0:
            return
        self.counts["hdu_ok"] += 1
        body = _hex_to_bytes(fixed[:20])
        algid, kid, tg = body[10], int.from_bytes(body[11:13], "big"), int.from_bytes(body[13:15], "big")
        c["algid"], c["kid"] = algid, kid
        if tg and c["talkgroup"] is None:
            c["talkgroup"] = tg
        self._set_encrypted(c, algid != ALGID_CLEAR)

    def _ldu1(self, c: dict, words, bad: int) -> None:
        fixed, ne = rs_decode(words, 12)
        if ne < 0:
            self.counts["rs_failed"] += 1
            return
        self.counts["rs_ok"] += 1
        lc = parse_lc(_hex_to_bytes(fixed[:12]))
        if lc.get("encrypted"):
            self._set_encrypted(c, True)
        if lc.get("kind") == "group":
            c["talkgroup"], c["source"] = lc["talkgroup"], lc["source"] or c["source"]
            c["emergency"] = c["emergency"] or lc["emergency"]
        elif lc.get("kind") == "unit":
            c["target"], c["source"] = lc["target"], lc["source"]
            c["emergency"] = c["emergency"] or lc["emergency"]

    def _ldu2(self, c: dict, words, bad: int) -> None:
        fixed, ne = rs_decode(words, 8)
        if ne < 0:
            self.counts["rs_failed"] += 1
            raw = _hex_to_bytes(words[:16])
            # RS failed: believe a clean-looking "clear" only (every hex word passed its Hamming check)
            if bad == 0 and raw[9] == ALGID_CLEAR and raw[10:12] == b"\0\0":
                c["algid"], c["kid"] = ALGID_CLEAR, 0
                self._set_encrypted(c, False)
            return
        self.counts["rs_ok"] += 1
        es = _hex_to_bytes(fixed[:16])
        c["algid"], c["kid"] = es[9], int.from_bytes(es[10:12], "big")
        self._set_encrypted(c, es[9] != ALGID_CLEAR)

    def _voice(self, c: dict, frames) -> None:
        c["imbe_frames"] += len(frames)
        self.counts["imbe_frames"] += len(frames)
        if c["encrypted"]:
            self.counts["frames_withheld"] += len(frames)
            return
        self._pending += frames
        if c["encrypted"] is None:
            if len(self._pending) > 9 * 8:                      # don't hold forever
                self.counts["frames_withheld"] += len(self._pending) - 72
                self._pending = self._pending[-72:]
            return
        out = []
        for f in self._pending:
            out.append(self.vocoder.decode(f))
            e = self.vocoder.last_info["errors"]
            c["bit_errors"] += e
            self.counts["imbe_bit_errors"] += e
        c["audio_frames"] += len(self._pending)
        self.counts["audio_frames"] += len(self._pending)
        self._pending = []
        if out:
            a = np.concatenate(out)
            with self._lock:
                self._audio.append(a)
                self._audio_n += a.size
                while self._audio_n > self.MAX_AUDIO_S * imbe.FS and self._audio:
                    self._audio_n -= self._audio.popleft().size

    # ---- GUI side ------------------------------------------------------------------
    def take_audio(self) -> np.ndarray:
        """Decoded audio since the last call: 8 kHz float32 (-1..1).  Empty when nothing is
        decoded, and always empty for encrypted calls."""
        with self._lock:
            parts = list(self._audio)
            self._audio.clear()
            self._audio_n = 0
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)

    def take_audio_48k(self) -> np.ndarray:
        """take_audio() resampled to 48 kHz (streaming filter, no clicks between blocks)."""
        return self._up.process(self.take_audio())

    def take_events(self) -> list[dict]:
        """[{"type": "call_start" | "call_update" | "call_end", "talkgroup", "source", "target",
        "encrypted" (None = not known yet), "algid", "algorithm", "kid", "emergency", "nac",
        "freq", "time", "duration", "imbe_frames", "audio_frames", "error_rate", ...}], oldest first."""
        with self._lock:
            out, self._events = self._events, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait for everything queued to be decoded, then decode what's left and end the call."""
        def wait():
            if self._thread is not None:
                t_end = time.monotonic() + timeout
                with self._cv:
                    while (self._q or self._busy) and time.monotonic() < t_end:
                        self._cv.wait(0.05)
        wait()
        self.gap()
        wait()

    def stats(self) -> dict:
        ch = self.chan
        cpu = self._cpu + self._cpu_q + ch.cpu
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
            audio_s = self._audio_n / imbe.FS
        c = self.call
        n_imbe = self.counts["imbe_frames"]
        return dict(self.counts, freq=self.freq, freq_offset=self.freq_offset, nac=ch.nac, frames=ch.counts["frames"],
                    duids=dict(ch.duids), nid_failed=ch.counts["nid_failed"],
                    level_db=None if ch.level_db is None else round(ch.level_db, 1), snr_db=ch.snr_db,
                    imbe_error_rate=round(self.counts["imbe_bit_errors"] / (144.0 * max(1, self.counts["audio_frames"])), 4)
                    if n_imbe else None,
                    vocoder=self.vocoder.stats(), in_call=c is not None,
                    call=self._public(c) if c is not None else None,
                    encrypted=bool(c and c["encrypted"]),
                    cpu_s_per_s=round(cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                    signal_s=round(self._sig_s, 2), backlog_s=round(backlog, 3), dropped_blocks=self.dropped,
                    audio_buffered_s=round(audio_s, 2), fs=self.fs, channel_rate=self.chz.fs_out,
                    afc_hz=round(self.chz.shift_hz))

    def close(self) -> None:
        self._stop = True
        if self._thread is not None:
            with self._cv:
                self._q.clear()
                self._q_bytes = 0
                self._cv.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None
