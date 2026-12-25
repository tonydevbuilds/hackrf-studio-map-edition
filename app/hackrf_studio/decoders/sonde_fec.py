"""Error-correction helpers for the radiosonde decoders (pure Python/numpy).

* Reed-Solomon over GF(2^8), systematic, with a configurable field polynomial,
  first consecutive root b and root step p:
    - RS41:  RS(255,231), field 0x11D, generator roots alpha^0..alpha^23 (b=0, p=1)
    - LMS6:  RS(255,223) "CCSDS" roots, field 0x187, roots (alpha^11)^(112..143)
  Codewords are coefficient lists: cw[i] is the coefficient of X^i, parity in
  cw[0:R], message in cw[R:N] (the layout of rs1729's bch_ecc_mod.c).
* CRC-16 (polynomial 0x1021) with init 0xFFFF (RS41) or 0 (LMS6).
* The LMS6 rate-1/2, K=7 convolutional code (generators 0x4F, 0x6D) and a soft
  Viterbi decoder.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# CRC-16, polynomial 0x1021
# ----------------------------------------------------------------------------
def _crc_table() -> list[int]:
    t = []
    for i in range(256):
        r = i << 8
        for _ in range(8):
            r = ((r << 1) ^ 0x1021) if r & 0x8000 else (r << 1)
        t.append(r & 0xFFFF)
    return t


_CRC_T = _crc_table()


def crc16(data, init: int = 0xFFFF) -> int:
    """CRC-16 poly 0x1021, MSB first, no final XOR (init 0xFFFF: CCITT-FALSE, init 0: XMODEM)."""
    r = init & 0xFFFF
    t = _CRC_T
    for b in bytes(data):
        r = ((r << 8) & 0xFFFF) ^ t[((r >> 8) ^ b) & 0xFF]
    return r


# ----------------------------------------------------------------------------
# Reed-Solomon
# ----------------------------------------------------------------------------
class GF256:
    def __init__(self, poly: int):
        self.poly = poly
        exp = np.zeros(512, dtype=np.int64)
        log = np.zeros(256, dtype=np.int64)
        x = 1
        for i in range(255):
            exp[i] = x
            log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= poly
        if len(set(exp[:255].tolist())) != 255:
            raise ValueError("polynomial is not primitive")
        exp[255:510] = exp[:255]
        self.exp = exp
        self.log = log
        self.exp_l = exp.tolist()
        self.log_l = log.tolist()

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp_l[self.log_l[a] + self.log_l[b]]

    def div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError
        if a == 0:
            return 0
        return self.exp_l[(self.log_l[a] - self.log_l[b]) % 255]

    def pow_a(self, e: int) -> int:
        return self.exp_l[e % 255]


class ReedSolomon:
    """RS(n=255, k=255-R) with roots alpha^(p*(b+j)), j=0..R-1."""

    def __init__(self, poly: int, R: int, b: int = 0, p: int = 1):
        self.gf = GF256(poly)
        self.R = R
        self.b = b
        self.p = p
        self.N = 255
        self.K = 255 - R
        gf = self.gf
        g = [1]                                  # g[i] = coefficient of X^i
        for j in range(R):
            root = gf.pow_a(p * (b + j))
            ng = [0] * (len(g) + 1)
            for i, c in enumerate(g):
                ng[i + 1] ^= c                   # c * X
                ng[i] ^= gf.mul(c, root)         # c * root
            g = ng
        self.g = g
        # syndrome matrix: logs of root_j^i
        e = np.array([(p * (b + j)) % 255 for j in range(R)], dtype=np.int64)
        self._syn_exp = (e[:, None] * np.arange(255)[None, :]) % 255     # (R, 255)

    # -- encode ---------------------------------------------------------------
    def encode(self, msg) -> list[int]:
        """msg: K coefficients for X^R..X^254 (msg[i] -> X^(R+i)); returns the 255-entry codeword."""
        msg = list(msg)
        if len(msg) != self.K:
            raise ValueError(f"need {self.K} message symbols")
        gf = self.gf
        R = self.R
        g = self.g
        rem = [0] * R                            # remainder of msg(X)*X^R mod g(X)
        for c in reversed(msg):                  # highest degree first
            fb = c ^ rem[R - 1]
            for i in range(R - 1, 0, -1):
                rem[i] = rem[i - 1] ^ gf.mul(fb, g[i])
            rem[0] = gf.mul(fb, g[0])
        return rem + msg

    # -- decode ---------------------------------------------------------------
    def syndromes(self, cw) -> list[int]:
        c = np.asarray(cw, dtype=np.int64)
        nz = np.nonzero(c)[0]
        if nz.size == 0:
            return [0] * self.R
        lc = self.gf.log[c[nz]]
        terms = self.gf.exp[(self._syn_exp[:, nz] + lc[None, :]) % 255]
        return np.bitwise_xor.reduce(terms, axis=1).tolist()

    def decode(self, cw) -> tuple[list[int], int]:
        """Returns (corrected codeword, number of corrected symbols) or (cw, -1) if uncorrectable."""
        cw = [int(v) & 0xFF for v in cw]
        S = self.syndromes(cw)
        if not any(S):
            return cw, 0
        gf = self.gf
        R = self.R
        # Berlekamp-Massey
        C = [1] + [0] * R
        B = [1] + [0] * R
        L = 0
        m = 1
        bb = 1
        for n in range(R):
            d = S[n]
            for i in range(1, L + 1):
                if C[i] and S[n - i]:
                    d ^= gf.mul(C[i], S[n - i])
            if d == 0:
                m += 1
            elif 2 * L <= n:
                T = C[:]
                coef = gf.div(d, bb)
                for i in range(m, R + 1):
                    if B[i - m]:
                        C[i] ^= gf.mul(coef, B[i - m])
                L = n + 1 - L
                B = T
                bb = d
                m = 1
            else:
                coef = gf.div(d, bb)
                for i in range(m, R + 1):
                    if B[i - m]:
                        C[i] ^= gf.mul(coef, B[i - m])
                m += 1
        lam = C[:L + 1]
        if L == 0 or L > R // 2:
            return cw, -1
        # Chien search: position i has locator X_i = alpha^(p*i); root of Lambda at X_i^-1
        pos = []
        loglam = [(gf.log_l[c] if c else None) for c in lam]
        for i in range(255):
            xinv = (-self.p * i) % 255
            v = 0
            for k, lk in enumerate(loglam):
                if lk is not None:
                    v ^= gf.exp_l[(lk + k * xinv) % 255]
            if v == 0:
                pos.append(i)
        if len(pos) != L:
            return cw, -1
        # Omega = S(x) * Lambda(x) mod x^R
        omega = [0] * R
        for i in range(R):
            v = 0
            for k in range(min(i, L) + 1):
                if lam[k] and S[i - k]:
                    v ^= gf.mul(lam[k], S[i - k])
            omega[i] = v
        # formal derivative of Lambda
        dlam = [lam[k] if k % 2 == 1 else 0 for k in range(1, L + 1)]     # coefficient of x^(k-1)
        out = cw[:]
        for i in pos:
            xinv_e = (-self.p * i) % 255
            ov = 0
            for k, c in enumerate(omega):
                if c:
                    ov ^= gf.exp_l[(gf.log_l[c] + k * xinv_e) % 255]
            dv = 0
            for k, c in enumerate(dlam):
                if c:
                    dv ^= gf.exp_l[(gf.log_l[c] + k * xinv_e) % 255]
            if dv == 0:
                return cw, -1
            # e = X^(1-b) * Omega(X^-1) / Lambda'(X^-1)
            x_pow = gf.pow_a(self.p * i * (1 - self.b))
            e = gf.mul(x_pow, gf.div(ov, dv))
            out[i] ^= e
        if any(self.syndromes(out)):
            return cw, -1
        return out, len(pos)


_RS_CACHE: dict = {}


def rs41_code() -> ReedSolomon:
    if "rs41" not in _RS_CACHE:
        _RS_CACHE["rs41"] = ReedSolomon(0x11D, 24, b=0, p=1)
    return _RS_CACHE["rs41"]


def lms6_code() -> ReedSolomon:
    if "lms6" not in _RS_CACHE:
        _RS_CACHE["lms6"] = ReedSolomon(0x187, 32, b=112, p=11)
    return _RS_CACHE["lms6"]


# ----------------------------------------------------------------------------
# LMS6 convolutional code: R=1/2, K=7, generators 0x4F (c0) and 0x6D (c1);
# register bit 0 = newest input bit.
# ----------------------------------------------------------------------------
CONV_K = 7
CONV_GA = 0x4F
CONV_GB = 0x6D


def _parity(v: int) -> int:
    return bin(v).count("1") & 1


_OUT_A = np.array([_parity(r & CONV_GA) for r in range(128)], dtype=np.int8)
_OUT_B = np.array([_parity(r & CONV_GB) for r in range(128)], dtype=np.int8)


def conv_encode(bits, state: int = 0) -> tuple[np.ndarray, int]:
    """bits (0/1) -> coded bits c0,c1,c0,c1,... ; returns (coded, final 6-bit state)."""
    out = np.empty(2 * len(bits), dtype=np.uint8)
    s = state & 0x3F
    for i, u in enumerate(bits):
        r = ((s << 1) | (int(u) & 1)) & 0x7F
        out[2 * i] = _OUT_A[r]
        out[2 * i + 1] = _OUT_B[r]
        s = r & 0x3F
    return out, s


# trellis: next state ns = ((s<<1)|u)&63; predecessors s = (ns>>1) | (x<<5)
_NS = np.arange(64)
_REG0 = _NS                    # x = 0 -> register (x<<6)|ns
_REG1 = _NS | 64
_EA0 = 2.0 * _OUT_A[_REG0] - 1.0
_EB0 = 2.0 * _OUT_B[_REG0] - 1.0
_EA1 = 2.0 * _OUT_A[_REG1] - 1.0
_EB1 = 2.0 * _OUT_B[_REG1] - 1.0
_PRED0 = _NS >> 1
_PRED1 = (_NS >> 1) | 32


def viterbi_decode(soft, start_state: int | None = 0) -> np.ndarray:
    """soft: interleaved c0,c1 soft values (positive = 1).  Returns decoded bits (uint8)."""
    s = np.asarray(soft, dtype=np.float64)
    n = s.size // 2
    if n == 0:
        return np.zeros(0, dtype=np.uint8)
    sa = s[0:2 * n:2]
    sb = s[1:2 * n:2]
    pm = np.zeros(64)
    if start_state is not None:
        pm[:] = 1e9
        pm[start_state] = 0.0
    dec = np.empty((n, 64), dtype=bool)
    # branch metrics: negative correlation (lower is better)
    bm0 = -(np.outer(sa, _EA0) + np.outer(sb, _EB0))
    bm1 = -(np.outer(sa, _EA1) + np.outer(sb, _EB1))
    for t in range(n):
        m0 = pm[_PRED0] + bm0[t]
        m1 = pm[_PRED1] + bm1[t]
        d = m1 < m0
        dec[t] = d
        pm = np.where(d, m1, m0)
        pm -= pm.min()
    st = int(np.argmin(pm))
    out = np.empty(n, dtype=np.uint8)
    for t in range(n - 1, -1, -1):
        out[t] = st & 1
        x = 1 if dec[t, st] else 0
        st = (st >> 1) | (x << 5)
    return out
