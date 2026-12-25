"""Lockheed Martin LMS6 radiosondes: LMS6-400 (403 MHz) and LMS6-1680 (1680 MHz, the
"Mk2a" format).  Frame layers and frame builders for tests/simulation.

LMS6-400 (format after rs1729's lms6Xmod.c / lms6.txt, reimplemented):
  4800 baud 2-FSK, continuous.  Data bits (LSB first) are convolutionally coded
  (R=1/2, K=7, generators 0x4F/0x6D; the second coded bit is sent inverted).
  The coded stream is a sequence of 260-byte blocks: 00 58 F3 3F B8 sync +
  RS(255,223) codeword (field 0x187, roots (a^11)^112..143, highest degree first).
  The 223 data bytes of consecutive blocks form a byte stream holding one
  223-byte telemetry frame per second: 24 54 00 00|05, serial (24 bit),
  frame counter, GPS time of week (ms), lat/lon (2^32/360 units), altitude (mm),
  east/north/up velocity (mm/s, 24-bit), ..., CRC16 (poly 0x1021, init 0) over
  bytes 0..220, big endian.
LMS6-1680 (after rs1729's mk2a1680mod.c, reimplemented):
  9616 baud, wide FM (about +/-50 kHz), 8N1 bytes LSB first, idle bytes 0xCA.
  Frame: CA CA CA 24 52 <type> ...; type 0x54 carries GPS (same fields as
  LMS6-400, other offsets), 0x4D the full serial number.  CRC16 init 0 over the
  frame from 0x24, big endian.
"""
from __future__ import annotations

import math
import struct

import numpy as np

from .sonde_fec import conv_encode, crc16, lms6_code, viterbi_decode

# ---------------------------------------------------------------- LMS6-400
LMS6_BAUD = 4800.0
SYNC_BYTES = bytes([0x00, 0x58, 0xF3, 0x3F, 0xB8])
BLOCK_LEN = 260                       # sync + 255
RAW_BLOCK_BITS = BLOCK_LEN * 16       # coded bits per block
FRM_LEN = 223
B60B60 = (1 << 30) / 90.0             # 2^32/360

GPS_EPOCH = 315964800
GPS_LEAP = 18


def _bits_lsb(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8), bitorder="little")


def _sync_coded() -> np.ndarray:
    c, _ = conv_encode(_bits_lsb(SYNC_BYTES))
    return c


SYNC_CODED = _sync_coded()                        # (c0, c1) of the sync from state 0
_INV = np.tile(np.array([0, 1], dtype=np.uint8), RAW_BLOCK_BITS)
SYNC_RAW = SYNC_CODED ^ _INV[:SYNC_CODED.size]    # as sent (c0, not c1)
HEADER_RAW = SYNC_RAW[16:]                        # 64 raw bits after the 0x00 byte


def block_encode(data223: bytes) -> bytes:
    """223 data bytes -> 260-byte block (sync + RS codeword in transmission order)."""
    rs = lms6_code()
    msg = list(bytes(data223))[::-1]              # data[0] is X^254
    cw = rs.encode(msg)
    return SYNC_BYTES + bytes(cw[::-1])


def block_decode(block255: bytes) -> tuple[bytes, int]:
    """255 bytes after the sync -> (223 corrected data bytes, corrected symbols or -1)."""
    rs = lms6_code()
    cw = list(bytes(block255))[::-1]
    out, n = rs.decode(cw)
    if n < 0:
        return bytes(block255[:FRM_LEN]), -1
    return bytes(out[::-1][:FRM_LEN]), n


def encode_stream(blocks: list[bytes], state: int = 0) -> tuple[np.ndarray, int]:
    """260-byte blocks -> raw channel bits (with c1 inversion)."""
    bits = _bits_lsb(b"".join(blocks))
    coded, state = conv_encode(bits, state)
    return coded ^ np.resize(np.array([0, 1], dtype=np.uint8), coded.size), state


def decode_raw_block(soft: np.ndarray) -> np.ndarray:
    """soft: raw soft bits of one block from the start of its 0x00 sync byte (c1 still inverted,
    positive = 1), at least 260*16 values.  Returns the decoded bytes (len >= 260)."""
    s = np.array(soft[:RAW_BLOCK_BITS + 16], dtype=np.float64)
    inv = np.resize(np.array([1.0, -1.0]), s.size)
    s *= inv                                     # undo the c1 inversion
    amp = float(np.median(np.abs(s))) or 1.0
    s /= amp
    np.clip(s, -1.5, 1.5, out=s)                 # FM clicks: keep outliers from dominating
    s[:80] = 2.0 * SYNC_CODED - 1.0              # known sync, encoder state 0 at the block start
    bits = viterbi_decode(s, 0)
    nbytes = bits.size // 8
    return np.packbits(bits[:nbytes * 8], bitorder="little")


def check_frame(fr: bytes) -> bool:
    return len(fr) >= FRM_LEN and crc16(fr[:221], 0) == ((fr[221] << 8) | fr[222])


def _s24(b: bytes) -> int:
    v = (b[0] << 16) | (b[1] << 8) | b[2]
    return v - (1 << 24) if v & 0x800000 else v


def _s32(b: bytes) -> int:
    return struct.unpack(">i", bytes(b[:4]))[0]


def parse_lms6_frame(fr: bytes) -> dict:
    fr = bytes(fr)
    sn = struct.unpack(">I", fr[4:8])[0] & 0xFFFFFF
    out = {"type": "LMS6", "subtype": "LMS6-400", "serial": f"LMS6-{sn}", "sn": sn,
           "frame_no": (fr[8] << 8) | fr[9], "crc_ok": check_frame(fr)}
    tow = struct.unpack(">I", fr[10:14])[0]
    if tow < 604800000:
        out["gps_tow"] = tow / 1000.0
    lat = _s32(fr[18:22]) / B60B60
    lon = _s32(fr[22:26]) / B60B60
    alt = _s32(fr[26:30]) / 1000.0
    if -90 <= lat <= 90 and -180 <= lon <= 180 and -200 < alt < 60000:
        ve, vn, vu = (_s24(fr[30:33]) / 1e3, _s24(fr[33:36]) / 1e3, _s24(fr[36:39]) / 1e3)
        out.update(lat=lat, lon=lon, alt_m=alt, vel_h_ms=math.hypot(ve, vn),
                   heading=math.degrees(math.atan2(ve, vn)) % 360.0, vel_v_ms=vu)
    return out


def build_lms6_frame(sn: int = 8034890, frame_no: int = 1, tow_ms: int = 0, lat: float = 35.0,
                     lon: float = -97.0, alt: float = 1000.0, ve: float = 3.0, vn: float = 4.0,
                     vu: float = 5.0) -> bytes:
    fr = bytearray(FRM_LEN)
    fr[0:4] = b"\x24\x54\x00\x00"
    fr[4:8] = struct.pack(">I", sn & 0xFFFFFF)
    fr[8:10] = struct.pack(">H", frame_no & 0xFFFF)
    fr[10:14] = struct.pack(">I", tow_ms & 0xFFFFFFFF)
    fr[18:22] = struct.pack(">i", int(round(lat * B60B60)))
    fr[22:26] = struct.pack(">i", int(round(lon * B60B60)))
    fr[26:30] = struct.pack(">i", int(round(alt * 1000)))
    for off, v in ((30, ve), (33, vn), (36, vu)):
        fr[off:off + 3] = (int(round(v * 1000)) & 0xFFFFFF).to_bytes(3, "big")
    fr[221:223] = crc16(bytes(fr[:221]), 0).to_bytes(2, "big")
    return bytes(fr)


def lms6_stream_bits(frames: list[bytes], fill: int = 34, state: int = 0) -> np.ndarray:
    """Telemetry frames -> raw channel bits (data stream -> blocks -> conv code)."""
    data = bytearray()
    for f in frames:
        data += bytes(f) + bytes([0xCA]) * fill
    data += bytes([0xCA]) * (-len(data) % FRM_LEN + FRM_LEN)
    blocks = [block_encode(bytes(data[i:i + FRM_LEN])) for i in range(0, len(data), FRM_LEN)]
    bits, _ = encode_stream(blocks, state)
    return bits


# ---------------------------------------------------------------- LMS6-1680 (Mk2a)
MK2A_BAUD = 9616.0
MK2A_HEADER = bytes([0xCA, 0xCA, 0xCA, 0x24, 0x52])
MK2A_MAX = 176
MK2A_B60 = float(0xB60B60)


def bytes_8n1(data: bytes) -> np.ndarray:
    out = []
    for b in bytes(data):
        out.append(0)
        out.extend((b >> i) & 1 for i in range(8))
        out.append(1)
    return np.array(out, dtype=np.uint8)


MK2A_HEADER_BITS = bytes_8n1(MK2A_HEADER)
MK2A_SYNC4_BITS = bytes_8n1(bytes([0xCA] * 4))


def bits_8n1_to_bytes(bits) -> bytes:
    b = np.asarray(bits, dtype=np.uint8)
    n = b.size // 10
    if n == 0:
        return b""
    d = b[:n * 10].reshape(n, 10)[:, 1:9]
    return np.packbits(d, axis=1, bitorder="little").ravel().tobytes()


def mk2a_frame_end(fr: bytes) -> int | None:
    """Length (incl. CRC) of a frame starting with 24 52, found by the CRC; None if no CRC fits."""
    n = len(fr)
    while n > 4 and fr[n - 1] == 0xCA:
        n -= 1
    for ln in (n, n + 1, n + 2):
        if 4 < ln <= len(fr) and crc16(fr[:ln - 2], 0) == ((fr[ln - 2] << 8) | fr[ln - 1]):
            return ln
    # known lengths
    for ln in (174, 69):
        if ln <= len(fr) and crc16(fr[:ln - 2], 0) == ((fr[ln - 2] << 8) | fr[ln - 1]):
            return ln
    return None


def parse_mk2a_frame(fr: bytes, ids: dict | None = None) -> dict | None:
    """fr: bytes from 0x24 0x52 on.  ids: {short_id: full_id} kept by the caller."""
    fr = bytes(fr)
    if len(fr) < 8 or fr[0] != 0x24 or fr[1] != 0x52:
        return None
    ln = mk2a_frame_end(fr)
    ok = ln is not None
    typ = fr[2]
    short = (fr[4] << 8) | fr[5]
    if typ == 0x4D:
        if ok and len(fr) >= 54 and fr[4:6] == fr[50:52] and ids is not None:
            ids[short] = (fr[52] << 24) | (fr[53] << 16) | (fr[50] << 8) | fr[51]
        return {"type": "LMS6", "subtype": "LMS6-1680", "kind": "id", "crc_ok": ok, "short_id": short}
    if typ != 0x54 or len(fr) < 40:
        return None
    full = (ids or {}).get(short)
    out = {"type": "LMS6", "subtype": "LMS6-1680", "crc_ok": ok, "short_id": short,
           "serial": f"LMS6-{full}" if full else f"LMS6-{short:04X}",
           "frame_no": (fr[6] << 8) | fr[7]}
    tow = struct.unpack(">I", fr[10:14])[0]
    if tow < 604800000:
        out["gps_tow"] = tow / 1000.0
    lat = _s32(fr[18:22]) / MK2A_B60
    lon = _s32(fr[22:26]) / MK2A_B60
    alt = _s32(fr[26:30]) / 1000.0
    if -90 <= lat <= 90 and -180 <= lon <= 180 and -100 < alt < 60000:
        ve, vn, vu = (_s24(fr[30:33]) / 1e3, _s24(fr[33:36]) / 1e3, _s24(fr[36:39]) / 1e3)
        out.update(lat=lat, lon=lon, alt_m=alt, vel_h_ms=math.hypot(ve, vn),
                   heading=math.degrees(math.atan2(ve, vn)) % 360.0, vel_v_ms=vu)
    return out


def build_mk2a_frames(short_id: int = 0x1234, full_id: int = 0x00451234, frame_no: int = 1, tow_ms: int = 0,
                      lat: float = 35.0, lon: float = -97.0, alt: float = 1000.0, ve: float = 3.0,
                      vn: float = 4.0, vu: float = 5.0) -> tuple[bytes, bytes]:
    """(GPS frame 0x54, ID frame 0x4D), each starting with 24 52 and ending with the CRC."""
    g = bytearray(172)
    g[0:3] = b"\x24\x52\x54"
    g[4:6] = short_id.to_bytes(2, "big")
    g[6:8] = (frame_no & 0xFFFF).to_bytes(2, "big")
    g[10:14] = struct.pack(">I", tow_ms & 0xFFFFFFFF)
    g[18:22] = struct.pack(">i", int(round(lat * MK2A_B60)))
    g[22:26] = struct.pack(">i", int(round(lon * MK2A_B60)))
    g[26:30] = struct.pack(">i", int(round(alt * 1000)))
    for off, v in ((30, ve), (33, vn), (36, vu)):
        g[off:off + 3] = (int(round(v * 1000)) & 0xFFFFFF).to_bytes(3, "big")
    g += crc16(bytes(g), 0).to_bytes(2, "big")
    m = bytearray(67)
    m[0:3] = b"\x24\x52\x4D"
    m[4:6] = short_id.to_bytes(2, "big")
    m[50:52] = (full_id & 0xFFFF).to_bytes(2, "big")
    m[52:54] = ((full_id >> 16) & 0xFFFF).to_bytes(2, "big")
    m += crc16(bytes(m), 0).to_bytes(2, "big")
    return bytes(g), bytes(m)
