"""Meteor-M LRPT channel coding: convolutional code + Viterbi, Reed-Solomon,
CCSDS randomiser, NRZ-M and the 80k-mode convolutional interleaver.

Everything here is plain numpy; the Viterbi decoder runs many overlapping
blocks of the stream side by side so the per-step Python overhead is shared
(about 30 ms of CPU per second of 72 kbit/s data).

Conventions (checked against the reference implementations, see the tests):

* Convolutional code: rate 1/2, K = 7, G1 = 0x79 (171 octal) sent first,
  G2 = 0x5B (133 octal) second, neither output inverted.  The shift register
  holds the newest bit in bit 6 (meteor_decode `conv_encode_u32`).  The
  encoded ASM 0x1ACFFC1D from the zero state is 0x035D49C24FF2686B, i.e. the
  bit-inverse of SatDump's QPSK correlator word 0xFCA2B63DB00D9794 (SatDump's
  soft-bit sign is the opposite of ours).
* Differential coding ("diff", NRZ-M) is applied to the CADU bit stream
  *before* the convolutional encoder: NRZ-M then conv-encoding the ASM gives
  the inverse of SatDump's diff correlator word 0xFC4EF4FD0CC2DF89, and
  SatDump's M2-x decoders NRZ-M decode the Viterbi output.
* Reed-Solomon (255,223), interleave depth 4, CCSDS field polynomial 0x187,
  generator roots alpha^(11*j), j = 112..143, in the *conventional* (not dual
  basis) representation (meteor_decode rs.c; SatDump "rs_dualbasis": false).
* Randomiser: CCSDS PN sequence x^8+x^7+x^5+x^3+1 seeded with 0xFF, applied
  to the 1020 bytes after the ASM (FF 48 0E C0 9A ...).
* 80k interleaver (meteor_decode / medet / MeteorDemod): after the
  convolutional encoder, coded bit m goes to branch b = m mod 36 and is delayed
  by b * 36 * 2048 bits; after every 72 coded bits an 8-bit marker 0x27 is
  inserted, so the bit right after a marker is on branch 0.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Convolutional code (K=7, r=1/2) and the batched Viterbi decoder
# --------------------------------------------------------------------------
G1, G2 = 0x79, 0x5B
_G1_DELAYS = (0, 1, 2, 3, 6)      # bit 6 of the register = newest input (delay 0)
_G2_DELAYS = (0, 2, 3, 5, 6)


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


# Butterfly signs: for new state j (0..31) reached with input 0 from the even
# predecessor 2j, the two coded bits are parity((2j) & G); the other three
# transitions of the butterfly are the complements (both polynomials have their
# top and bottom taps set).
_S1 = np.array([1 - 2 * _parity((j << 1) & G1) for j in range(32)], np.float32)
_S2 = np.array([1 - 2 * _parity((j << 1) & G2) for j in range(32)], np.float32)


def conv_encode(bits: np.ndarray, history: np.ndarray | None = None) -> np.ndarray:
    """Encode 0/1 bits -> coded bits [c1(0), c2(0), c1(1), c2(1), ...] (uint8).

    `history` = the 6 previous input bits (oldest first), zeros if None.
    """
    b = np.asarray(bits, np.uint8)
    h = np.zeros(6, np.uint8) if history is None else np.asarray(history, np.uint8)[-6:]
    u = np.concatenate((h, b))
    n = b.size
    out = np.empty(2 * n, np.uint8)
    for k, delays in enumerate((_G1_DELAYS, _G2_DELAYS)):
        acc = np.zeros(n, np.uint8)
        for d in delays:
            acc ^= u[6 - d: 6 - d + n]
        out[k::2] = acc
    return out


def viterbi_blocks(s1: np.ndarray, s2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode B independent blocks at once.

    s1, s2: float32 (steps, B) soft values of the first/second coded bit of each
    trellis step, positive = bit 0 (correlation metric, bigger is better).
    All blocks start with equal state metrics.  Returns (bits (steps, B) uint8,
    final best metric per block).
    """
    steps, nb = s1.shape
    beta = s1[:, :, None] * _S1 + s2[:, :, None] * _S2          # (steps, B, 32)
    m = np.zeros((nb, 64), np.float32)
    dec = np.empty((steps, nb, 64), np.bool_)
    u = np.empty((nb, 32), np.float32)
    v = np.empty_like(u)
    w = np.empty_like(u)
    z = np.empty_like(u)
    new = np.empty((nb, 64), np.float32)
    for t in range(steps):
        mm = m.reshape(nb, 32, 2)
        a = mm[:, :, 0]
        c = mm[:, :, 1]
        bt = beta[t]
        np.add(a, bt, out=u)
        np.subtract(c, bt, out=v)
        np.subtract(a, bt, out=w)
        np.add(c, bt, out=z)
        np.maximum(u, v, out=new[:, :32])
        np.maximum(w, z, out=new[:, 32:])
        d = dec[t]
        np.greater(v, u, out=d[:, :32])
        np.greater(z, w, out=d[:, 32:])
        m, new = new, m
        if (t & 63) == 63:
            m -= m.max(axis=1, keepdims=True)
    state = np.argmax(m, axis=1)
    best = m[np.arange(nb), state]
    bits = np.empty((steps, nb), np.uint8)
    rows = np.arange(nb)
    for t in range(steps - 1, -1, -1):
        bits[t] = state >> 5
        state = ((state & 31) << 1) | dec[t, rows, state]
    return bits, best


def viterbi_decode(soft: np.ndarray, block: int = 600, head: int = 48, tail: int = 64) -> np.ndarray:
    """Decode a whole soft stream [s1, s2, s1, s2, ...] (positive = 0) -> bits.

    The stream is cut into blocks of `block` bits that overlap their neighbours
    by `head` / `tail` trellis steps (a block's first `head` and last `tail`
    decisions are thrown away), and all blocks are decoded at once.
    """
    s = np.asarray(soft, np.float32)
    n = s.size // 2
    if n == 0:
        return np.zeros(0, np.uint8)
    nb = max(1, -(-n // block))
    L = -(-n // nb)
    total = head + nb * L + tail
    p1 = np.zeros(total, np.float32)
    p2 = np.zeros(total, np.float32)
    p1[head:head + n] = s[0:2 * n:2]
    p2[head:head + n] = s[1:2 * n:2]
    idx = np.arange(head + L + tail)[:, None] + (np.arange(nb) * L)[None, :]
    bits, _ = viterbi_blocks(p1[idx], p2[idx])
    return bits[head:head + L].T.reshape(-1)[:n]


class ViterbiStream:
    """Streaming wrapper around viterbi_blocks (output lags the input by `tail` bits).

    viterbi_blocks costs ~16 us of numpy call overhead per trellis step plus
    ~0.3 us per step and block, so it pays to decode many short blocks at once:
    input is collected until `min_steps` pairs are pending (unless flushing)
    and then cut into blocks of about `block` steps.
    """

    def __init__(self, block: int = 600, head: int = 48, tail: int = 64, min_steps: int = 0):
        self.block, self.head, self.tail = block, head, tail
        self.min_steps = min_steps
        self.reset()

    def reset(self) -> None:
        self._p1 = np.zeros(self.head, np.float32)      # warm-up history + pending pairs
        self._p2 = np.zeros(self.head, np.float32)
        self._hist_bits = np.zeros(6, np.uint8)         # last decoded bits (for re-encoding)

    def pending(self) -> int:
        return self._p1.size - self.head

    def push(self, s1: np.ndarray, s2: np.ndarray, flush: bool = False):
        """Add soft pairs; decode what can be decided.

        Returns (bits, s1_used, s2_used, history) where s*_used are the soft
        values of the decoded steps and history the 6 bits decoded before them
        (for a re-encoding error check).
        """
        p1 = np.concatenate((self._p1, np.asarray(s1, np.float32)))
        p2 = np.concatenate((self._p2, np.asarray(s2, np.float32)))
        h, t = self.head, self.tail
        n_out = p1.size - h - (0 if flush else t)
        if n_out <= 0 or (not flush and n_out < self.min_steps):
            self._p1, self._p2 = p1, p2
            return np.zeros(0, np.uint8), np.zeros(0, np.float32), np.zeros(0, np.float32), self._hist_bits
        nb = max(1, -(-n_out // self.block))
        L = -(-n_out // nb)
        need = h + nb * L + t
        if p1.size < need:
            q1 = np.zeros(need, np.float32)
            q2 = np.zeros(need, np.float32)
            q1[:p1.size] = p1
            q2[:p2.size] = p2
        else:
            q1, q2 = p1, p2
        idx = np.arange(h + L + t)[:, None] + (np.arange(nb) * L)[None, :]
        bits, _ = viterbi_blocks(q1[idx], q2[idx])
        out = bits[h:h + L].T.reshape(-1)[:n_out]
        used1 = p1[h:h + n_out].copy()
        used2 = p2[h:h + n_out].copy()
        hist = self._hist_bits
        allb = np.concatenate((hist, out))
        self._hist_bits = allb[-6:].copy()
        keep = n_out
        self._p1 = p1[keep:].copy()
        self._p2 = p2[keep:].copy()
        return out, used1, used2, hist


def reencode_errors(bits: np.ndarray, s1: np.ndarray, s2: np.ndarray, history=None,
                    min_abs: float = 1e-6) -> tuple[int, int]:
    """(disagreements, compared) between re-encoded `bits` and hard decisions of s1/s2."""
    if bits.size == 0:
        return 0, 0
    c = conv_encode(bits, history)
    hard1 = s1 < 0
    hard2 = s2 < 0
    ok1 = np.abs(s1) > min_abs
    ok2 = np.abs(s2) > min_abs
    err = int(np.count_nonzero((hard1 != c[0::2].astype(bool)) & ok1)
              + np.count_nonzero((hard2 != c[1::2].astype(bool)) & ok2))
    return err, int(np.count_nonzero(ok1) + np.count_nonzero(ok2))


# --------------------------------------------------------------------------
# NRZ-M
# --------------------------------------------------------------------------
def nrzm_encode(bits: np.ndarray, prev: int = 0) -> np.ndarray:
    """out[k] = out[k-1] ^ in[k] (a 1 is sent as a transition)."""
    b = np.asarray(bits, np.uint8)
    return ((np.cumsum(b, dtype=np.int64) + prev) & 1).astype(np.uint8)


def nrzm_decode(bits: np.ndarray, prev: int = 0) -> np.ndarray:
    b = np.asarray(bits, np.uint8)
    if b.size == 0:
        return b.copy()
    out = np.empty_like(b)
    out[0] = b[0] ^ prev
    np.bitwise_xor(b[1:], b[:-1], out=out[1:])
    return out


# --------------------------------------------------------------------------
# CCSDS randomiser
# --------------------------------------------------------------------------
def _pn_sequence(n: int) -> np.ndarray:
    state = 0xFF
    out = np.zeros(n, np.uint8)
    for i in range(n):
        byte = 0
        for _ in range(8):
            newbit = ((state >> 7) ^ (state >> 5) ^ (state >> 3) ^ state) & 1
            byte = (byte << 1) | (state & 1)
            state = (state >> 1) | (newbit << 7)
        out[i] = byte
    return out


PN = _pn_sequence(1020)          # period 255; XOR over the 1020 bytes after the ASM

ASM = 0x1ACFFC1D
ASM_BITS = np.array([(ASM >> (31 - i)) & 1 for i in range(32)], np.uint8)
ASM_BYTES = np.array([0x1A, 0xCF, 0xFC, 0x1D], np.uint8)

# --------------------------------------------------------------------------
# Reed-Solomon (255,223), CCSDS generator, conventional representation
# --------------------------------------------------------------------------
RS_N, RS_K, RS_T2 = 255, 223, 32
RS_FCR, RS_PRIM = 112, 11
RS_DEPTH = 4

_EXP = np.zeros(512, np.int32)
_LOG = np.zeros(256, np.int32)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x187
_EXP[255:510] = _EXP[0:255]
_LOG[0] = 0             # never used for 0 (guarded)

# full multiplication table (64 KB) for vectorised products
_a = np.arange(256)
GF_MUL = np.zeros((256, 256), np.uint8)
_nz = _a[1:]
GF_MUL[1:, 1:] = _EXP[(_LOG[_nz][:, None] + _LOG[_nz][None, :]) % 255]
_EXP_L = _EXP.tolist()
_LOG_L = _LOG.tolist()


def _gmul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP_L[_LOG_L[a] + _LOG_L[b]]


def _ginv(a: int) -> int:
    return _EXP_L[255 - _LOG_L[a]]


def _gpow(a: int, e: int) -> int:
    if a == 0:
        return 0
    return _EXP_L[(_LOG_L[a] * e) % 255]


def _rs_generator() -> list[int]:
    g = [1]
    for j in range(RS_FCR, RS_FCR + RS_T2):
        root = _EXP_L[(RS_PRIM * j) % 255]
        ng = [0] * (len(g) + 1)
        for i, c in enumerate(g):            # g(x) * (x + root), g[0] = highest degree
            ng[i] ^= c
            ng[i + 1] ^= _gmul(c, root)
        g = ng
    return g


RS_GEN = np.array(_rs_generator(), np.uint8)     # 33 coefficients, highest degree first
# syndrome evaluation table: SYN_POW[i, k] = (alpha^(11*(112+i)))^(254-k)
_deg = 254 - np.arange(255)
SYN_POW = _EXP[((RS_PRIM * (RS_FCR + np.arange(RS_T2)))[:, None] * _deg[None, :]) % 255].astype(np.uint8)


def rs_encode(data: np.ndarray) -> np.ndarray:
    """Systematic RS(255,223): data (C, 223) uint8 -> codewords (C, 255)."""
    d = np.atleast_2d(np.asarray(data, np.uint8))
    nc = d.shape[0]
    reg = np.zeros((nc, RS_T2), np.uint8)
    g = RS_GEN[1:]                              # 32 coefficients after the leading 1
    for i in range(RS_K):
        fb = d[:, i] ^ reg[:, 0]
        reg[:, :-1] = reg[:, 1:]
        reg[:, -1] = 0
        reg ^= GF_MUL[fb[:, None], g[None, :]]
    return np.concatenate((d, reg), axis=1)


def rs_syndromes(cw: np.ndarray) -> np.ndarray:
    """(C, 255) -> (C, 32) syndromes."""
    c = np.atleast_2d(np.asarray(cw, np.uint8))
    prod = GF_MUL[c[:, None, :], SYN_POW[None, :, :]]          # (C, 32, 255)
    return np.bitwise_xor.reduce(prod, axis=2)


_BETA_LOG = 116          # log_alpha(x) * 116 = log_beta(x), beta = alpha^11 (11 * 116 = 1 mod 255)


def rs_decode_one(cw: np.ndarray, synd: np.ndarray | None = None) -> int:
    """Correct one codeword in place.  Returns number of corrected symbols, -1 if uncorrectable."""
    if synd is None:
        synd = rs_syndromes(cw)[0]
    S = [int(v) for v in synd]
    if not any(S):
        return 0
    # Berlekamp-Massey over the syndrome sequence S_0..S_31 (locators X = beta^degree)
    lam = [1] + [0] * RS_T2
    prev = [1] + [0] * RS_T2
    L, m, b = 0, 1, 1
    for n in range(RS_T2):
        d = S[n]
        for i in range(1, L + 1):
            d ^= _gmul(lam[i], S[n - i])
        if d == 0:
            m += 1
            continue
        coef = _gmul(d, _ginv(b))
        if 2 * L <= n:
            tmp = lam[:]
            for i in range(m, RS_T2 + 1):
                lam[i] ^= _gmul(coef, prev[i - m])
            L = n + 1 - L
            prev = tmp
            b = d
            m = 1
        else:
            for i in range(m, RS_T2 + 1):
                lam[i] ^= _gmul(coef, prev[i - m])
            m += 1
    if L == 0 or L > RS_T2 // 2:
        return -1
    lam = lam[:L + 1]
    # Chien search: lambda(beta^-d) for every degree d (vectorised)
    lam_arr = np.array(lam, np.int64)
    d_all = np.arange(255)
    ev = np.zeros(255, np.int64)
    for i, c in enumerate(lam):
        if c:
            # c * beta^(-d*i) = alpha^(log c - 11*d*i)
            ev ^= _EXP[(_LOG[c] - (RS_PRIM * d_all * i) % 255 + 255 * 4) % 255]
    degs = np.nonzero(ev == 0)[0]
    if degs.size != L:
        return -1
    # Forney: e = X^(1-fcr) * Omega(X^-1) / Lambda'(X^-1), Omega = S(x) Lambda(x) mod x^32
    omega = [0] * RS_T2
    for i in range(RS_T2):
        acc = 0
        for j in range(min(i, L) + 1):
            acc ^= _gmul(S[i - j], lam[j])
        omega[i] = acc
    del lam_arr
    for dgr in degs.tolist():
        x = _EXP_L[(RS_PRIM * dgr) % 255]          # X = beta^d
        xinv = _ginv(x)
        num = 0
        xp = 1
        for i in range(RS_T2):
            if omega[i]:
                num ^= _gmul(omega[i], xp)
            xp = _gmul(xp, xinv)
        den = 0
        xp2 = 1                                     # Lambda'(x) = sum over odd i of lam[i] x^(i-1)
        xinv2 = _gmul(xinv, xinv)
        for i in range(1, L + 1, 2):
            if lam[i]:
                den ^= _gmul(lam[i], xp2)
            xp2 = _gmul(xp2, xinv2)
        if den == 0:
            return -1
        e = _gmul(_gmul(num, _ginv(den)), _gpow(x, (1 - RS_FCR) % 255))
        k = 254 - dgr
        cw[k] ^= e
    if rs_syndromes(cw)[0].any():
        return -1
    return L


def rs_encode_frame(vcdu: np.ndarray) -> np.ndarray:
    """892 VCDU bytes -> 1020 bytes (4 interleaved codewords: byte j*4+i is codeword i)."""
    v = np.asarray(vcdu, np.uint8).reshape(RS_K, RS_DEPTH).T          # (4, 223)
    cw = rs_encode(v)                                                  # (4, 255)
    return cw.T.reshape(-1)


def rs_decode_frame(block: np.ndarray) -> tuple[np.ndarray, int]:
    """1020 interleaved bytes -> (corrected bytes, corrected count or -1 if any codeword failed)."""
    cw = np.asarray(block, np.uint8).reshape(RS_N, RS_DEPTH).T.copy()   # (4, 255)
    synd = rs_syndromes(cw)
    total = 0
    for i in range(RS_DEPTH):
        if synd[i].any():
            r = rs_decode_one(cw[i], synd[i])
            if r < 0:
                return block, -1
            total += r
    return cw.T.reshape(-1), total


# --------------------------------------------------------------------------
# 80k convolutional interleaver
# --------------------------------------------------------------------------
INTER_BRANCHES = 36
INTER_DELAY = 2048
INTER_D = INTER_BRANCHES * INTER_DELAY              # bits of delay per branch step (73728)
INTER_SPAN = (INTER_BRANCHES - 1) * INTER_D         # 2580480 bits (~17.9 s at 144 kbit/s)
INTER_MARKER = 0x27
INTER_MARKER_BITS = np.array([(INTER_MARKER >> (7 - i)) & 1 for i in range(8)], np.uint8)
INTER_DATA = 72                                     # coded bits between markers
INTER_PERIOD = 80


def interleave(coded: np.ndarray, fill: np.ndarray | None = None) -> np.ndarray:
    """Transmit side: coded bit m (branch m % 36) is sent INTER_D*(m % 36) bits later.

    Output length = input length (positions whose source would be before the
    start take `fill`, default zeros), with the 0x27 marker inserted before
    every 72 bits.  The input length must be a multiple of 72.
    """
    u = np.asarray(coded, np.uint8)
    n = u.size
    assert n % INTER_DATA == 0
    idx = np.arange(n, dtype=np.int64)
    src = idx - (idx % INTER_BRANCHES) * INTER_D
    out = np.zeros(n, np.uint8) if fill is None else np.asarray(fill, np.uint8)[:n].copy()
    ok = src >= 0
    out[ok] = u[src[ok]]
    rows = out.reshape(-1, INTER_DATA)
    mk = np.broadcast_to(INTER_MARKER_BITS, (rows.shape[0], 8))
    return np.concatenate((mk, rows), axis=1).reshape(-1)


class Deinterleaver:
    """Receive side of the 80k interleaver, working on soft values (int8 storage).

    `write(soft, n0)` stores data soft bits whose interleaved index (counting
    data bits only; n % 72 == 0 right after a marker) starts at n0; `read()`
    returns the soft bits that are complete, in coded order.  Output starts
    EARLY bits before the first written index: those bits miss up to
    EARLY/INTER_D of their 36 branches (left as erasures, soft 0), which the
    Viterbi decoder and RS absorb, and it shortens the wait after a start or
    a gap by EARLY bits (about 3 s).
    """

    SIZE = INTER_BRANCHES * INTER_D        # 2654208 > INTER_SPAN + max write burst
    SCALE = 32.0
    EARLY = 6 * INTER_D

    def __init__(self):
        self.mem = np.zeros(self.SIZE, np.int8)
        self.reset()

    def reset(self, n_start: int | None = None) -> None:
        self.mem.fill(0)
        self.n_start = n_start             # first data index written after the reset
        self.n_hi = n_start if n_start is not None else 0
        self.m_next = n_start - self.EARLY if n_start is not None else 0

    def write(self, soft: np.ndarray, n0: int) -> None:
        s = np.asarray(soft, np.float32)
        if s.size == 0:
            return
        if self.n_start is None:
            self.n_start = n0
            self.m_next = n0 - self.EARLY
        n = np.arange(n0, n0 + s.size, dtype=np.int64)
        pos = (n - (n % INTER_BRANCHES) * INTER_D) % self.SIZE
        self.mem[pos] = np.clip(np.rint(s * self.SCALE), -127, 127).astype(np.int8)
        self.n_hi = max(self.n_hi, n0 + s.size)

    def ready(self) -> int:
        if self.n_start is None:
            return 0
        return max(0, self.n_hi - INTER_SPAN - self.m_next)

    def read(self) -> np.ndarray:
        k = self.ready()
        if k <= 0:
            return np.zeros(0, np.float32)
        m = np.arange(self.m_next, self.m_next + k, dtype=np.int64) % self.SIZE
        out = self.mem[m].astype(np.float32) * (1.0 / self.SCALE)
        self.m_next += k
        return out
