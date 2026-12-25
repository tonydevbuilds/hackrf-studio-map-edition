"""MSU-MR image compression as used in Meteor LRPT (a cut-down baseline JPEG).

Each image packet carries 14 consecutive 8x8 blocks ("MCUs") of one channel's
8-line strip.  The blocks use the standard JPEG luminance quantisation table
(ITU T.81 Annex K.1) scaled by the packet's quality factor QF, standard zig-zag
order, and the standard luminance DC/AC Huffman tables (Annex K.3 / K.5).  The
DC predictor starts at 0 in every packet; there is no byte stuffing and no
restart markers.  This matches dbdexter-dev/meteor_decode (jpeg/huffman.c,
jpeg/jpeg.c), artlav/meteor_decoder (met_jpg.pas) and SatDump's MSU-MR LRPT
reader (lrpt/huffman.cpp, segment.cpp).

Quality scaling (medet `fill_dqt_by_q`, SatDump `GetQuantizationTable`):
    f = 5000 / QF if 20 <= QF < 50 else 200 - 2 * QF
    q[i] = max(1, round(f / 100 * std[i]))
"""
from __future__ import annotations

import math

import numpy as np

STD_QUANT = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], np.float64)

# zig-zag scan position k -> natural (row-major) index
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63], np.int64)

# Annex K.3: luminance DC (BITS, HUFFVAL)
DC_BITS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
DC_VALS = tuple(range(12))
# Annex K.5: luminance AC
AC_BITS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D)
AC_VALS = (
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA)
EOB, ZRL = 0x00, 0xF0
MCU_PER_PACKET = 14


def _canonical(bits, vals) -> dict[int, tuple[int, int]]:
    """value -> (code, length), canonical Huffman code from (BITS, HUFFVAL)."""
    table = {}
    code = 0
    k = 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            table[vals[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return table


DC_CODES = _canonical(DC_BITS, DC_VALS)
AC_CODES = _canonical(AC_BITS, AC_VALS)


def _lut(codes: dict[int, tuple[int, int]]) -> tuple[list[int], list[int]]:
    """16-bit peek -> (value, code length); length 0 = invalid code."""
    val = np.zeros(65536, np.int32)
    ln = np.zeros(65536, np.int32)
    for v, (c, n) in codes.items():
        lo = c << (16 - n)
        hi = (c + 1) << (16 - n)
        val[lo:hi] = v
        ln[lo:hi] = n
    return val.tolist(), ln.tolist()


_DC_VAL, _DC_LEN = _lut(DC_CODES)
_AC_VAL, _AC_LEN = _lut(AC_CODES)


def quant_table(qf: int) -> np.ndarray:
    """64 quantiser steps (natural order) for quality factor `qf`."""
    q = float(qf)
    if q <= 0:
        q = 1.0
    f = 5000.0 / q if 20 <= q < 50 else 200.0 - 2.0 * q
    t = np.floor(f / 100.0 * STD_QUANT + 0.5)
    return np.maximum(t, 1.0)


_QCACHE: dict[int, np.ndarray] = {}


def _qt(qf: int) -> np.ndarray:
    t = _QCACHE.get(qf)
    if t is None:
        t = _QCACHE[qf] = quant_table(qf)
    return t


# orthonormal DCT-II matrix: F = C f C^T is exactly the JPEG FDCT
_C = np.array([[(math.sqrt(0.125) if u == 0 else 0.5) * math.cos((2 * x + 1) * u * math.pi / 16)
                for x in range(8)] for u in range(8)])


def fdct(blocks: np.ndarray) -> np.ndarray:
    """(N, 8, 8) level-shifted pixels -> (N, 8, 8) DCT coefficients."""
    return _C @ blocks @ _C.T


def idct(coefs: np.ndarray) -> np.ndarray:
    return _C.T @ coefs @ _C


def _category(v: int) -> int:
    return int(abs(v)).bit_length()


def _extra(v: int, cat: int) -> int:
    return v if v >= 0 else v + (1 << cat) - 1


def encode_blocks(pixels: np.ndarray, qf: int) -> bytes:
    """(N, 8, 8) uint8 blocks -> entropy-coded bytes (DC predictor starts at 0)."""
    qt = _qt(qf).reshape(8, 8)
    coef = fdct(np.asarray(pixels, np.float64) - 128.0)
    q = np.rint(coef / qt).astype(np.int64).reshape(-1, 64)[:, ZIGZAG]
    q[:, 0] = np.clip(q[:, 0], -2047, 2047)
    q[:, 1:] = np.clip(q[:, 1:], -1023, 1023)
    acc = 0
    nbits = 0
    out = bytearray()
    pred = 0

    def put(code, length):
        nonlocal acc, nbits
        acc = (acc << length) | code
        nbits += length
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
        acc &= (1 << nbits) - 1

    for row in q.tolist():
        d = row[0] - pred
        pred = row[0]
        cat = _category(d)
        code, ln = DC_CODES[cat]
        put(code, ln)
        if cat:
            put(_extra(d, cat), cat)
        run = 0
        last = 63
        while last > 0 and row[last] == 0:
            last -= 1
        for k in range(1, last + 1):
            v = row[k]
            if v == 0:
                run += 1
                continue
            while run > 15:
                code, ln = AC_CODES[ZRL]
                put(code, ln)
                run -= 16
            cat = _category(v)
            code, ln = AC_CODES[(run << 4) | cat]
            put(code, ln)
            put(_extra(v, cat), cat)
            run = 0
        if last < 63:
            code, ln = AC_CODES[EOB]
            put(code, ln)
    if nbits:
        put((1 << (8 - nbits)) - 1, 8 - nbits)      # pad with 1 bits
    return bytes(out)


def _windows(data: bytes) -> tuple[list[int], int]:
    """16-bit big-endian bit windows starting at every bit position."""
    b = np.frombuffer(bytes(data) + b"\x00\x00\x00", np.uint8).astype(np.uint32)
    nbits = len(data) * 8
    p = np.arange(nbits, dtype=np.uint32)
    i = p >> 3
    v = (b[i] << 16) | (b[i + 1] << 8) | b[i + 2]
    w = (v >> (8 - (p & 7))) & 0xFFFF
    return w.tolist(), nbits


def decode_blocks(data: bytes, count: int = MCU_PER_PACKET) -> tuple[np.ndarray, int]:
    """Huffman-decode up to `count` blocks -> ((n, 64) zig-zag coefficients, n decoded)."""
    w, nbits = _windows(data)
    out = np.zeros((count, 64), np.int64)
    p = 0
    pred = 0
    dc_val, dc_len, ac_val, ac_len = _DC_VAL, _DC_LEN, _AC_VAL, _AC_LEN
    n = 0
    try:
        for blk in range(count):
            if p >= nbits:
                break
            x = w[p]
            ln = dc_len[x]
            if ln == 0:
                break
            cat = dc_val[x]
            p += ln
            if cat:
                if cat > 11 or p + cat > nbits:
                    break
                e = w[p] >> (16 - cat)
                p += cat
                d = e if e >> (cat - 1) else e - (1 << cat) + 1
            else:
                d = 0
            pred += d
            row = out[blk]
            row[0] = pred
            k = 1
            ok = True
            while k < 64:
                if p >= nbits:
                    ok = False
                    break
                x = w[p]
                ln = ac_len[x]
                if ln == 0:
                    ok = False
                    break
                rs = ac_val[x]
                p += ln
                if rs == EOB:
                    break
                run = rs >> 4
                cat = rs & 15
                k += run
                if cat:
                    if k > 63:
                        ok = False
                        break
                    e = w[p] >> (16 - cat)
                    p += cat
                    row[k] = e if e >> (cat - 1) else e - (1 << cat) + 1
                k += 1
            if not ok:
                n = blk          # this block is corrupt: keep the ones before it
                break
            n = blk + 1
    except IndexError:
        pass
    return out[:n], n


def blocks_to_pixels(zz: np.ndarray, qf: int) -> np.ndarray:
    """(n, 64) zig-zag quantised coefficients -> (n, 8, 8) uint8 pixels."""
    if zz.shape[0] == 0:
        return np.zeros((0, 8, 8), np.uint8)
    nat = np.zeros_like(zz, dtype=np.float64)
    nat[:, ZIGZAG] = zz
    nat *= _qt(qf)
    pix = idct(nat.reshape(-1, 8, 8)) + 128.0
    return np.clip(np.rint(pix), 0, 255).astype(np.uint8)


def encode_strip(strip: np.ndarray, mcu: int, qf: int) -> bytes:
    """Encode the 14 blocks at block column `mcu` of an (8, 1568) strip."""
    seg = np.asarray(strip, np.uint8)[:, mcu * 8:(mcu + MCU_PER_PACKET) * 8]
    blocks = seg.reshape(8, MCU_PER_PACKET, 8).transpose(1, 0, 2)
    return encode_blocks(blocks, qf)


def decode_strip(data: bytes, qf: int) -> tuple[np.ndarray, int]:
    """Entropy-coded packet data -> ((8, 112) pixels, number of good blocks)."""
    zz, n = decode_blocks(data, MCU_PER_PACKET)
    pix = blocks_to_pixels(zz, qf)
    out = np.zeros((8, MCU_PER_PACKET * 8), np.uint8)
    if n:
        out[:, :n * 8] = pix.transpose(1, 0, 2).reshape(8, n * 8)
    return out, n
