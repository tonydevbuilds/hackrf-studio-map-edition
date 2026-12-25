"""IMBE 7200x4400 vocoder (P25 Phase 1 full rate): 144-bit frames in, 8 kHz audio out.
Receive side for listening, plus a small encoder used to build test signals.

What is here
------------
* FEC: u0..u3 (12 bits) in Golay(23,12), u4..u6 (11 bits) in Hamming(15,11), u7
  (7 bits) plain = 144 bits.  u1..u6 are XORed with a pseudo-random sequence
  seeded from u0 (p(0) = 16*u0, p(n) = 173 p(n-1) + 13849 mod 65536, bit = MSB),
  so u0 is decoded first.  Golay decoding by syndrome table (perfect code, all
  patterns of up to 3 errors), Hamming by single-error syndrome.  The 144 bits are
  interleaved over 72 dibits (P25 interleave schedule).  Error counts E0 (c0) and
  ET (all) drive frame repeat / muting.
* Parameters: b0 (8 bits) -> w0 = 4 pi / (b0 + 39.5), L = floor(.9254 floor(pi/w0 + .25)),
  K voicing bands of 3 harmonics (12 max); b2 -> G1 through the B2 table;
  b3..b7 -> G2..G6 (uniform); the six gains are inverse-DCT'd into the block means
  R1..R6; b8..b(L+1) are the higher-order DCT coefficients of the six blocks
  (lengths J1..J6); inverse DCT per block gives the prediction residual T_l;
  log2 M_l = T_l + rho * (interpolated previous log2 M) - rho * mean(...).
  Bit placement inside u0..u7 (the "bit prioritisation") and all quantizer
  tables come from imbe_tables.py.
* Spectral amplitude enhancement (weights clamped to 0.5..1.2, energy kept).
* Synthesis, 160 samples per frame between the previous and the current frame
  centre: voiced harmonics either overlap-added with the 211-point trapezoid
  window (l >= 8 or a pitch change >= 10 %), or with linear amplitude and
  cubic-phase (frequency-matched) interpolation; phases advance by
  (w0(-1) + w0(0)) l N / 2 with a random component on the upper harmonics that
  grows with the number of unvoiced bands.  Unvoiced bands: white noise,
  windowed, 256-point FFT, each unvoiced band's bins scaled to that band's
  amplitude (voiced bands zeroed), inverse FFT, weighted overlap-add between
  frames.
* Frame repeat on a bad frame (invalid pitch, E0 >= 2, or ET >= 10 + 40 eps_R),
  mute after 3 repeats in a row or when the running error rate eps_R > 0.0875.

Output: float32 in -1..1 (16-bit audio is `to_int16`), 160 samples per 20 ms.
Pure numpy; about 1-3 % of one core per voice channel.

Never decrypts: frames of encrypted calls should simply not be fed here (the
P25 voice receiver doesn't).

Sources: the public TIA-102.BABA description as summarised by OP25 / mbelib /
DSD (the tables in imbe_tables.py, the interleave schedule and the FEC
generators below are as published there, mbelib being ISC licensed); the
synthesis is written from the equations of the standard, not from mbelib's
simplified multisine version.  Unverified items are listed in UNVERIFIED.
"""
from __future__ import annotations

import math

import numpy as np

from . import imbe_tables as T

UNVERIFIED = [
    "OUT_GAIN: 16-bit output = 7 x synthesised value (mbelib's scaling); the standard's own scaling is not "
    "reproduced here, so absolute loudness may differ from a reference decoder.",
    "UV_GAIN: an unvoiced band of amplitude M is synthesised with the power of a sinusoid of amplitude M "
    "(the standard's gamma_w = 146.643 normalisation for its own noise generator isn't reproduced).",
    "Frame-repeat rule (E0 >= 2 or ET >= 10 + 40 eps_R) and the mute threshold eps_R > 0.0875 are from memory "
    "of the standard; the adaptive smoothing of amplitudes/voicing at high error rates is not implemented.",
    "Info bit 87 (last bit of u7) is ignored on decode and sent as 0.",
]

N = 160                     # samples per frame
FS = 8000
OUT_GAIN = 7.0 / 32768.0    # synthesised value -> float full scale
UV_GAIN = 1.0

# ---------------------------------------------------------------------------
# FEC
# ---------------------------------------------------------------------------
# parity (11 bits) contributed by data bit i of a Golay(23,12) codeword, data MSB first
GOLAY_GEN = (0x63A, 0x31D, 0x7B4, 0x3DA, 0x1ED, 0x6CC, 0x366, 0x1B3, 0x6E3, 0x54B, 0x49F, 0x475)
# Hamming(15,11): data in bits 14..4 (MSB first), parity in 3..0; check i covers HAMMING_MASKS[i]
HAMMING_MASKS = (0x7F08, 0x78E4, 0x66D2, 0x55B1)


def _golay_parity_table() -> np.ndarray:
    d = np.arange(4096)
    p = np.zeros(4096, np.int64)
    for i, g in enumerate(GOLAY_GEN):
        p ^= np.where((d >> (11 - i)) & 1, g, 0)
    return p


_GOLAY_PAR = _golay_parity_table()


def _golay_syndrome_table() -> np.ndarray:
    tab = np.full(2048, -1, np.int64)

    def syn(e):
        return int(_GOLAY_PAR[e >> 11]) ^ (e & 0x7FF)

    tab[0] = 0
    pats = [1 << i for i in range(23)]
    pats += [(1 << i) | (1 << j) for i in range(23) for j in range(i)]
    pats += [(1 << i) | (1 << j) | (1 << k) for i in range(23) for j in range(i) for k in range(j)]
    for e in pats:
        tab[syn(e)] = e
    assert (tab >= 0).all()
    return tab


_GOLAY_FIX = _golay_syndrome_table()


def golay_encode(d12: int) -> int:
    d12 = int(d12) & 0xFFF
    return (d12 << 11) | int(_GOLAY_PAR[d12])


def golay_decode(c23: int) -> tuple[int, int]:
    """23-bit codeword -> (12 data bits, bits corrected 0..3).  Every word decodes
    to something (perfect code): 4+ errors give a wrong word with 3 'corrections'."""
    c23 = int(c23) & 0x7FFFFF
    e = int(_GOLAY_FIX[int(_GOLAY_PAR[c23 >> 11]) ^ (c23 & 0x7FF)])
    return (c23 ^ e) >> 11, bin(e).count("1")


def _pop(x: int) -> int:
    return bin(x).count("1") & 1


def hamming_encode(d11: int) -> int:
    c = (int(d11) & 0x7FF) << 4
    for i, m in enumerate(HAMMING_MASKS):
        if _pop(c & m):
            c |= 1 << (3 - i)
    return c


def _hamming_syndrome(c: int) -> int:
    s = 0
    for m in HAMMING_MASKS:
        s = (s << 1) | _pop(c & m)
    return s


_HAMMING_FIX = {_hamming_syndrome(1 << b): 1 << b for b in range(15)}
assert len(_HAMMING_FIX) == 15 and 0 not in _HAMMING_FIX


def hamming_decode(c15: int) -> tuple[int, int]:
    """15-bit codeword -> (11 data bits, bits corrected 0/1)."""
    c15 = int(c15) & 0x7FFF
    s = _hamming_syndrome(c15)
    if s:
        c15 ^= _HAMMING_FIX[s]
    return c15 >> 4, 1 if s else 0


U_BITS = (12, 12, 12, 12, 11, 11, 11, 7)
C_BITS = (23, 23, 23, 23, 15, 15, 15, 7)


def pr_sequence(u0: int) -> np.ndarray:
    """114 modulation bits for c1..c6 (c1 bit 22 first) from u0."""
    p = 16 * (int(u0) & 0xFFF)
    out = np.zeros(114, np.int64)
    for n in range(114):
        p = (173 * p + 13849) & 0xFFFF
        out[n] = p >> 15
    return out


def _mod_words(u0: int) -> list[int]:
    bits = pr_sequence(u0)
    words, k = [0], 0
    for nb in (23, 23, 23, 15, 15, 15):
        v = 0
        for b in bits[k:k + nb]:
            v = (v << 1) | int(b)
        words.append(v)
        k += nb
    return words + [0]


def fec_encode(u) -> list[int]:
    """u0..u7 (ints) -> c0..c7 after FEC and pseudo-random modulation."""
    u = [int(x) for x in u]
    c = [golay_encode(u[i]) for i in range(4)] + [hamming_encode(u[i]) for i in (4, 5, 6)] + [u[7] & 0x7F]
    m = _mod_words(u[0])
    return [c[i] ^ m[i] for i in range(8)]


def fec_decode(c) -> tuple[list[int], int, int]:
    """c0..c7 -> (u0..u7, E0, ET): E0 bits corrected in c0, ET in c0..c6."""
    c = [int(x) for x in c]
    u0, e0 = golay_decode(c[0])
    m = _mod_words(u0)
    u, et = [u0], e0
    for i in (1, 2, 3):
        d, e = golay_decode(c[i] ^ m[i])
        u.append(d)
        et += e
    for i in (4, 5, 6):
        d, e = hamming_decode(c[i] ^ m[i])
        u.append(d)
        et += e
    u.append(c[7] & 0x7F)
    return u, e0, et


# P25 Phase 1 IMBE interleave: dibit j carries bit IX[j] of c[IW[j]] (high bit) and bit IZ[j] of c[IY[j]]
IW = (0, 2, 4, 1, 3, 5, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6,
      0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 7, 0, 2, 5, 1, 3, 7, 0, 2, 5, 1, 4, 7, 0, 3, 5, 2, 4, 7)
IX = (22, 20, 10, 20, 18, 0, 20, 18, 8, 18, 16, 13, 18, 16, 6, 16, 14, 11, 16, 14, 4, 14, 12, 9, 14, 12, 2, 12, 10,
      7, 12, 10, 0, 10, 8, 5, 10, 8, 13, 8, 6, 3, 8, 6, 11, 6, 4, 1, 6, 4, 9, 4, 2, 6, 4, 2, 7, 2, 0, 4, 2, 0, 5, 0,
      13, 2, 0, 21, 3, 21, 11, 0)
IY = (1, 3, 5, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 5,
      1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 7, 0, 2, 5, 1, 4, 7, 0, 3, 5, 2, 4, 7, 1, 3, 5)
IZ = (21, 19, 1, 21, 19, 9, 19, 17, 14, 19, 17, 7, 17, 15, 12, 17, 15, 5, 15, 13, 10, 15, 13, 3, 13, 11, 8, 13, 11,
      1, 11, 9, 6, 11, 9, 14, 9, 7, 4, 9, 7, 12, 7, 5, 2, 7, 5, 10, 5, 3, 0, 5, 3, 8, 3, 1, 5, 3, 1, 6, 1, 14, 3, 1,
      22, 4, 22, 12, 1, 22, 20, 2)
_IW, _IX, _IY, _IZ = (np.array(a, np.int64) for a in (IW, IX, IY, IZ))
assert len({(w, x) for w, x in zip(IW, IX)} | {(y, z) for y, z in zip(IY, IZ)}) == 144


def interleave(c) -> np.ndarray:
    """c0..c7 -> 72 dibits as sent."""
    c = np.array([int(x) for x in c], np.int64)
    hi = (c[_IW] >> _IX) & 1
    lo = (c[_IY] >> _IZ) & 1
    return hi * 2 + lo


def deinterleave(dibits) -> list[int]:
    """72 dibits -> c0..c7."""
    d = np.asarray(dibits, np.int64)
    c = [0] * 8
    for j in range(72):
        if d[j] & 2:
            c[IW[j]] |= 1 << IX[j]
        if d[j] & 1:
            c[IY[j]] |= 1 << IZ[j]
    return c


# ---------------------------------------------------------------------------
# Parameters <-> 88 information bits
# ---------------------------------------------------------------------------
def pitch_from_b0(b0: int) -> tuple[float, int, int]:
    """b0 (0..207) -> (w0 rad/sample, L harmonics, K voicing bands)."""
    w0 = 4.0 * math.pi / (b0 + 39.5)
    L = int(0.9254 * int(math.pi / w0 + 0.25))
    K = (L + 2) // 3 if L < 37 else 12
    return w0, L, K


def b0_for_f0(f0_hz: float) -> int:
    """Nearest pitch code for a fundamental in Hz (65..400 Hz)."""
    return int(np.clip(round(16000.0 / float(f0_hz) - 39.5), 0, 207))


def bit_widths(L: int) -> np.ndarray:
    """Widths of b0..b(L+1)."""
    K = (L + 2) // 3 if L < 37 else 12
    return np.concatenate([[8, K, 6], T.BA[L - 9], T.HOBA[L - 9]]).astype(np.int64)


def u_to_bits(u) -> np.ndarray:
    out = []
    for v, nb in zip(u, U_BITS):
        out += [(int(v) >> (nb - 1 - i)) & 1 for i in range(nb)]
    return np.array(out, np.int64)


def bits_to_u(d) -> list[int]:
    d = np.asarray(d, np.int64)
    u, k = [], 0
    for nb in U_BITS:
        v = 0
        for b in d[k:k + nb]:
            v = (v << 1) | int(b)
        u.append(v)
        k += nb
    return u


def unpack_b(d88) -> list[int] | None:
    """88 info bits -> [b0, b1, ..., b(L+1)], or [b0] alone when b0 isn't a pitch (silence/invalid)."""
    d = np.asarray(d88, np.int64)
    b0 = 0
    for b in list(d[0:6]) + [d[85], d[86]]:
        b0 = (b0 << 1) | int(b)
    if b0 > 207:
        return [b0]
    _w0, L, _K = pitch_from_b0(b0)
    order = T.BIT_ORDER[L - 9]
    bb = np.zeros((L + 2, 12), np.int64)
    bb[order[:, 0], order[:, 1]] = d[6:85]
    vals = (bb << np.arange(12)).sum(axis=1)
    vals[0] = b0
    return [int(v) for v in vals]


def pack_b(b) -> np.ndarray:
    """[b0, ..., b(L+1)] -> 88 info bits."""
    b0 = int(b[0])
    _w0, L, _K = pitch_from_b0(b0)
    d = np.zeros(88, np.int64)
    for i in range(6):
        d[i] = (b0 >> (7 - i)) & 1
    d[85], d[86] = (b0 >> 1) & 1, b0 & 1
    order = T.BIT_ORDER[L - 9]
    vals = np.asarray(b, np.int64)
    d[6:85] = (vals[order[:, 0]] >> order[:, 1]) & 1
    return d


def _dct_basis(J: int) -> np.ndarray:
    """Inverse-DCT matrix: x_j = sum_k a_k C_k cos(pi (k-1)(j-.5)/J), a_1 = 1, a_k = 2."""
    j = np.arange(1, J + 1)[:, None]
    k = np.arange(1, J + 1)[None, :]
    a = np.where(k == 1, 1.0, 2.0)
    return a * np.cos(np.pi * (k - 1) * (j - 0.5) / J)


_IDCT = {J: _dct_basis(J) for J in range(1, 12)}
_FDCT = {J: np.cos(np.pi * (np.arange(J)[:, None]) * (np.arange(1, J + 1)[None, :] - 0.5) / J) / J
         for J in range(1, 12)}       # C_k = 1/J sum_j x_j cos(pi (k-1)(j-.5)/J)


def _rho(L: int) -> float:
    return 0.4 if L <= 15 else (0.03 * L - 0.05 if L <= 24 else 0.7)


def _prediction(L: int, prev_log2M: np.ndarray, prev_L: int) -> np.ndarray:
    """rho * (interpolated previous log2 M) - rho * mean, for l = 1..L (array of L)."""
    pm = np.zeros(58)
    pm[:prev_L + 1] = prev_log2M[:prev_L + 1]
    pm[0] = 0.0
    pm[prev_L + 1:] = prev_log2M[prev_L]
    kl = prev_L / L * np.arange(1, L + 1)
    ik = kl.astype(np.int64)
    dl = kl - ik
    interp = (1 - dl) * pm[ik] + dl * pm[ik + 1]
    rho = _rho(L)
    return rho * interp - rho * interp.mean()


def decode_amplitudes(b, L: int, prev_log2M: np.ndarray, prev_L: int) -> np.ndarray:
    """log2 M_l for l = 1..L (array of L) from the gain and HOC indices."""
    L9 = L - 9
    G = np.zeros(6)
    G[0] = T.B2[int(b[2])]
    bits = T.BA[L9]
    step = T.BA_STEP[L9]
    for i in range(5):
        G[i + 1] = step[i] * (int(b[3 + i]) - 2.0 ** (bits[i] - 1) + 0.5)
    R = _IDCT[6] @ G
    ji = T.JI[L9]
    hb = T.HOBA[L9]
    Tl = []
    m = 8
    for i in range(6):
        J = int(ji[i])
        C = np.zeros(J)
        C[0] = R[i]
        for k in range(2, J + 1):
            Bm = int(hb[m - 8])
            if Bm:
                C[k - 1] = T.QUANTSTEP[Bm - 1] * T.STANDDEV[k - 2] * (int(b[m]) - 2.0 ** (Bm - 1) + 0.5)
            m += 1
        Tl.append(_IDCT[J] @ C)
    return np.concatenate(Tl) + _prediction(L, prev_log2M, prev_L)


def voicing(b1: int, L: int, K: int) -> np.ndarray:
    """V_l (bool, l = 1..L) from the K voicing bits (first band = MSB, 3 harmonics a band, the
    last band takes every harmonic above)."""
    band = np.minimum((np.arange(L)) // 3, K - 1)
    return ((int(b1) >> (K - 1 - band)) & 1).astype(bool)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------
def _ws(n) -> np.ndarray:
    """Synthesis window: trapezoid, 1 for |n| <= 55, to 0 at |n| = 105."""
    return np.clip((105.0 - np.abs(np.asarray(n, np.float64))) / 50.0, 0.0, 1.0)


_n = np.arange(N, dtype=np.float64)
_W_PREV = _ws(_n)
_W_CUR = _ws(_n - N)
_WOLA_DEN = _W_PREV ** 2 + _W_CUR ** 2
_NFFT = 256
_W_NOISE = _ws(np.arange(_NFFT) - _NFFT // 2)
_E_W = float((_W_NOISE ** 2).sum())
MAXL = 56


class _State:
    __slots__ = ("w0", "L", "M", "V", "log2M", "phi", "psi", "uw")

    def __init__(self):
        self.w0 = 0.09378
        self.L = 30
        self.M = np.zeros(MAXL + 2)            # index l (0 unused), enhanced amplitudes
        self.V = np.zeros(MAXL + 2, bool)
        self.log2M = np.zeros(MAXL + 2)        # un-enhanced (prediction)
        self.phi = np.zeros(MAXL + 2)
        self.psi = np.full(MAXL + 2, math.pi / 2)
        self.uw = np.zeros(_NFFT)              # shaped noise of this frame, centred


def enhance(M: np.ndarray, w0: float) -> np.ndarray:
    """Spectral amplitude enhancement (formant sharpening), energy preserving.  M: l = 1..L."""
    L = M.size
    l = np.arange(1, L + 1)
    M2 = M * M
    r0 = float(M2.sum())
    if r0 <= 0:
        return M.copy()
    r1 = float((M2 * np.cos(w0 * l)).sum())
    den = w0 * r0 * (r0 * r0 - r1 * r1)
    num = 0.96 * np.pi * (r0 * r0 + r1 * r1 - 2 * r0 * r1 * np.cos(w0 * l))
    with np.errstate(invalid="ignore", divide="ignore"):
        W = np.sqrt(M) * np.power(np.maximum(num / den, 0.0), 0.25) if den > 0 else np.ones(L)
    W = np.where(np.isfinite(W), W, 1.0)
    out = M * np.clip(W, 0.5, 1.2)
    out = np.where(8 * l <= L, M, out)
    s = float((out * out).sum())
    return out * math.sqrt(r0 / s) if s > 0 else out


class ImbeDecoder:
    """Stateful IMBE frame decoder.  decode(dibits72) -> 160 float32 samples at 8 kHz."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.prev = _State()              # synthesis state (enhanced amplitudes)
        self.prev_log2M = np.zeros(MAXL + 2)
        self.prev_L = 30
        self.eps_r = 0.0
        self.repeats = 0
        self.frames = 0
        self.errors = 0                   # total bits corrected
        self.repeated = 0
        self.muted = 0
        self._last_b = None

    # ---- one frame ---------------------------------------------------------------------
    def decode(self, dibits) -> np.ndarray:
        return self.decode_codewords(deinterleave(dibits))

    def decode_codewords(self, c) -> np.ndarray:
        u, e0, et = fec_decode(c)
        self.last_info = {"e0": e0, "errors": et}
        return self._decode_u(u, e0, et)

    def _decode_u(self, u, e0: int, et: int) -> np.ndarray:
        self.frames += 1
        self.errors += et
        self.eps_r = 0.95 * self.eps_r + 0.000365 * et
        b = unpack_b(u_to_bits(u))
        info = self.last_info
        info.update(repeat=False, mute=False, silence=False, f0=None)
        if len(b) == 1 and 216 <= b[0] <= 219:            # silence frame
            info["silence"] = True
            self.repeats = 0
            return self._silence()
        bad = len(b) == 1 or e0 >= 2 or et >= 10 + 40 * self.eps_r
        if bad:
            self.repeats += 1
            self.repeated += 1
            info["repeat"] = True
            if self.repeats > 3 or self._last_b is None:
                info["mute"] = True
                self.muted += 1
                return self._silence(reset=self.repeats > 3)
            b = self._last_b
        else:
            self.repeats = 0
        if self.eps_r > 0.0875:
            info["mute"] = True
            self.muted += 1
            return self._silence()
        self._last_b = b
        w0, L, K = pitch_from_b0(b[0])
        if not bad:
            log2M = decode_amplitudes(b, L, self.prev_log2M, self.prev_L)
            self.prev_log2M = np.zeros(MAXL + 2)
            self.prev_log2M[1:L + 1] = log2M
            self.prev_L = L
        else:
            log2M = self.prev_log2M[1:self.prev_L + 1].copy()
            L = self.prev_L
        info["f0"] = w0 * FS / (2 * np.pi)
        V = voicing(b[1], L, K)
        M = enhance(np.exp2(log2M), w0)
        return self._synth(w0, L, M, V)

    def _silence(self, reset: bool = False) -> np.ndarray:
        if reset:
            self.prev = _State()
            self.prev_log2M = np.zeros(MAXL + 2)
            self.prev_L = 30
            self._last_b = None
        else:
            # fade: synthesise nothing new but keep phases running
            p = self.prev
            p.M[:] = 0.0
            p.uw[:] = 0.0
        return np.zeros(N, np.float32)

    # ---- synthesis ---------------------------------------------------------------------
    def _synth(self, w0: float, L: int, M: np.ndarray, V: np.ndarray) -> np.ndarray:
        p = self.prev
        c = _State()
        c.w0, c.L = w0, L
        c.M[1:L + 1] = M
        c.V[1:L + 1] = V
        wp = p.w0
        l_all = np.arange(MAXL + 2, dtype=np.float64)
        n_uv = int(L - V.sum())
        c.psi = p.psi + (wp + w0) * l_all * N / 2.0
        c.psi = np.mod(c.psi + np.pi, 2 * np.pi) - np.pi
        rnd = self.rng.uniform(-np.pi, np.pi, MAXL + 2)
        c.phi = np.where(l_all <= L // 4, c.psi, c.psi + n_uv * rnd / L)

        maxl = max(L, p.L)
        l = np.arange(1, maxl + 1)
        Mc, Mp = c.M[1:maxl + 1], p.M[1:maxl + 1]
        # beyond its own L a frame counts as voiced with zero amplitude
        Vc = np.where(l <= L, c.V[1:maxl + 1], True)
        Vp = np.where(l <= p.L, p.V[1:maxl + 1], True)
        phc, php = c.phi[1:maxl + 1], p.phi[1:maxl + 1]
        n = _n[None, :]
        lf = l[:, None].astype(np.float64)
        out = np.zeros(N)

        # previous frame's voiced harmonics fading out / current fading in (OLA)
        both = Vc & Vp
        interp = both & (l < 8) & (abs(w0 - wp) < 0.1 * w0)
        ola = both & ~interp
        use_p = (Vp & ~Vc) | ola
        use_c = (Vc & ~Vp) | ola
        if use_p.any():
            k = use_p
            out += (_W_PREV * (Mp[k, None] * np.cos(wp * lf[k] * n + php[k, None]))).sum(axis=0)
        if use_c.any():
            k = use_c
            out += (_W_CUR * (Mc[k, None] * np.cos(w0 * lf[k] * (n - N) + phc[k, None]))).sum(axis=0)
        if interp.any():
            k = interp
            lk = lf[k]
            dphi = phc[k, None] - php[k, None] - (wp + w0) * lk * N / 2.0
            dw = (dphi - 2 * np.pi * np.floor((dphi + np.pi) / (2 * np.pi))) / N
            theta = php[k, None] + (wp * lk + dw) * n + (w0 - wp) * lk * n * n / (2.0 * N)
            amp = Mp[k, None] + (n / N) * (Mc[k, None] - Mp[k, None])
            out += (amp * np.cos(theta)).sum(axis=0)

        # unvoiced: shaped noise for this frame, weighted overlap-add with the previous one
        c.uw = self._noise(w0, L, c.M, c.V)
        h = _NFFT // 2
        up = np.zeros(N)
        up[:_NFFT - h] = p.uw[h:]                 # previous frame's noise, n = 0..127
        uc = np.zeros(N)
        uc[N - h:] = c.uw[:h]                     # current frame's, n - N = -128..-1
        out += (_W_PREV * up + _W_CUR * uc) / _WOLA_DEN

        self.prev = c
        return np.clip(out * OUT_GAIN, -1.0, 1.0).astype(np.float32)

    def _noise(self, w0: float, L: int, M: np.ndarray, V: np.ndarray) -> np.ndarray:
        uvl = np.flatnonzero(~V[1:L + 1]) + 1
        if uvl.size == 0:
            return np.zeros(_NFFT)
        u = self.rng.standard_normal(_NFFT) * _W_NOISE
        U = np.fft.rfft(u)
        S = np.zeros_like(U)
        scale = _NFFT / (2 * np.pi) * w0
        for li in uvl:
            a = int(math.ceil((li - 0.5) * scale))
            b = int(math.ceil((li + 0.5) * scale))
            b = min(b, _NFFT // 2)
            if b <= a:
                continue
            seg = U[a:b]
            rms = math.sqrt(float(np.mean(seg.real ** 2 + seg.imag ** 2))) + 1e-12
            P = (UV_GAIN * M[li]) ** 2 / 2.0
            A = math.sqrt(P * _E_W * _NFFT / (2.0 * (b - a)))
            S[a:b] = seg * (A / rms)
        return np.fft.irfft(S, _NFFT)

    def stats(self) -> dict:
        return {"frames": self.frames, "bit_errors": self.errors, "repeated": self.repeated,
                "muted": self.muted, "error_rate": round(self.eps_r, 4)}


def to_int16(x) -> np.ndarray:
    return np.clip(np.round(np.asarray(x) * 32767.0), -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# Encoder (test signals): parameters -> frames, and a light analysis of audio
# ---------------------------------------------------------------------------
class ImbeEncoder:
    """Quantises (pitch, voicing, harmonic amplitudes) into IMBE frames, tracking the decoder's
    amplitude predictor so the result decodes to the intended spectrum.

    encode(f0_hz, voiced, amps) -> 72 dibits.  voiced: bool, or one bool per harmonic.
    amps: amplitudes (float full scale) of harmonics 1..L, or a function of frequency in Hz."""

    def __init__(self):
        self.prev_log2M = np.zeros(MAXL + 2)
        self.prev_L = 30

    @staticmethod
    def harmonics(f0_hz: float) -> tuple[int, float]:
        """(L, quantised f0) for a requested f0."""
        w0, L, _K = pitch_from_b0(b0_for_f0(f0_hz))
        return L, w0 * FS / (2 * np.pi)

    def params_to_b(self, f0_hz: float, voiced, amps) -> list[int]:
        b0 = b0_for_f0(f0_hz)
        w0, L, K = pitch_from_b0(b0)
        f = w0 * FS / (2 * np.pi) * np.arange(1, L + 1)
        a = np.asarray(amps(f) if callable(amps) else amps, np.float64)
        if a.size < L:
            a = np.concatenate([a, np.full(L - a.size, a[-1] if a.size else 0.0)])
        a = a[:L]
        v = np.broadcast_to(np.asarray(voiced, bool), (L,)) if np.ndim(voiced) == 0 else np.asarray(voiced, bool)
        if v.size < L:
            v = np.concatenate([v, np.full(L - v.size, bool(v[-1]) if v.size else False)])
        b1 = 0
        for k in range(K):
            band = v[3 * k:3 * k + 3] if k < K - 1 else v[3 * k:]
            b1 = (b1 << 1) | int(band.size > 0 and band.mean() >= 0.5)
        target = np.log2(np.maximum(a / OUT_GAIN, 1.0))
        Tl = target - _prediction(L, self.prev_log2M, self.prev_L)
        L9 = L - 9
        ji = T.JI[L9]
        hb = T.HOBA[L9]
        R = np.zeros(6)
        b = [b0, b1, 0, 0, 0, 0, 0, 0]
        hoc = []
        j0 = 0
        for i in range(6):
            J = int(ji[i])
            C = _FDCT[J] @ Tl[j0:j0 + J]
            j0 += J
            R[i] = C[0]
            hoc.append(C[1:])
        G = _FDCT[6] @ R
        b[2] = int(np.argmin(np.abs(T.B2 - G[0])))
        bits = T.BA[L9]
        step = T.BA_STEP[L9]
        for i in range(5):
            q = int(np.floor(G[i + 1] / step[i] + 2.0 ** (bits[i] - 1)))
            b[3 + i] = int(np.clip(q, 0, 2 ** bits[i] - 1))
        m = 8
        for i in range(6):
            for k, cval in enumerate(hoc[i], start=2):
                Bm = int(hb[m - 8])
                if Bm:
                    s = T.QUANTSTEP[Bm - 1] * T.STANDDEV[k - 2]
                    q = int(np.clip(np.floor(cval / s + 2.0 ** (Bm - 1)), 0, 2 ** Bm - 1))
                else:
                    q = 0
                b.append(q)
                m += 1
        assert len(b) == L + 2
        # follow the decoder
        log2M = decode_amplitudes(b, L, self.prev_log2M, self.prev_L)
        self.prev_log2M = np.zeros(MAXL + 2)
        self.prev_log2M[1:L + 1] = log2M
        self.prev_L = L
        return b

    def encode_u(self, f0_hz: float, voiced, amps) -> list[int]:
        return bits_to_u(pack_b(self.params_to_b(f0_hz, voiced, amps)))

    def encode(self, f0_hz: float, voiced, amps) -> np.ndarray:
        return interleave(fec_encode(self.encode_u(f0_hz, voiced, amps)))

    def encode_audio(self, x) -> list[np.ndarray]:
        """8 kHz audio (float, -1..1) -> one 72-dibit frame per 160 samples (light analysis)."""
        x = np.asarray(x, np.float64)
        pad = np.concatenate([np.zeros(_NFFT), x, np.zeros(_NFFT)])
        frames = []
        for k in range(x.size // N):
            ctr = _NFFT + k * N + N // 2
            seg = pad[ctr - _NFFT // 2:ctr + _NFFT // 2]
            f0, voiced, amps = analyze(seg)
            frames.append(self.encode(f0, voiced, amps))
        return frames


def silence_frame() -> np.ndarray:
    """72 dibits of the IMBE silence frame (b0 = 216)."""
    d = np.zeros(88, np.int64)
    for i in range(6):
        d[i] = (216 >> (7 - i)) & 1
    d[85], d[86] = (216 >> 1) & 1, 216 & 1
    return interleave(fec_encode(bits_to_u(d)))


def analyze(seg) -> tuple[float, np.ndarray, callable]:
    """Very light IMBE-style analysis of a 256-sample segment around a frame centre:
    (f0 Hz, voiced per harmonic, amplitude function of frequency).  Pitch from the normalised
    autocorrelation (65..400 Hz); amplitudes from the windowed spectrum (a sinusoid of amplitude
    A reads A); a harmonic counts as voiced when the spectrum peaks near it and the frame is
    periodic.  Good enough for test signals, not a speech-quality encoder."""
    seg = np.asarray(seg, np.float64)
    w = np.hanning(seg.size)
    x = seg - seg.mean()
    r = np.correlate(x, x, "full")[x.size - 1:]
    lo, hi = int(FS / 400), int(FS / 65)
    if r[0] <= 1e-12:
        return 150.0, np.zeros(1, bool), lambda f: np.zeros_like(f)
    rn = r / (r[0] * (1 - np.arange(r.size) / r.size) + 1e-12)
    lag = lo + int(np.argmax(rn[lo:hi]))
    # prefer the shortest lag with nearly the best correlation (avoid pitch halving)
    for div in (4, 3, 2):
        cand = lag / div
        if cand >= lo:
            ci = int(round(cand))
            if rn[ci] > 0.85 * rn[lag]:
                lag = ci
                break
    periodic = rn[lag] > 0.45
    f0 = FS / lag
    nfft = 2048
    S = np.abs(np.fft.rfft(seg * w, nfft)) * 2.0 / w.sum()
    fr = np.fft.rfftfreq(nfft, 1.0 / FS)
    L, f0q = ImbeEncoder.harmonics(f0)
    fh = f0q * np.arange(1, L + 1)
    amps = np.zeros(L)
    voiced = np.zeros(L, bool)
    for i, fc in enumerate(fh):
        band = (fr >= fc - f0q / 2) & (fr < fc + f0q / 2)
        if not band.any():
            continue
        amps[i] = S[band].max()
        if periodic:
            pk = fr[band][int(np.argmax(S[band]))]
            voiced[i] = abs(pk - fc) < 0.25 * f0q and amps[i] > 2.0 * np.median(S[band]) + 1e-9
    a_fn = (lambda f, fh=fh, amps=amps: np.interp(f, fh, amps))
    return f0q, voiced, a_fn
