"""Minimal Motion-JPEG AVI writer (no extra dependencies).

Each frame is a JPEG; the file plays in VLC, ffmpeg-based players and most
editors. Frames are written as they come; the header sizes and the index are
fixed up in close().
"""
from __future__ import annotations

import struct


class MjpegAviWriter:
    def __init__(self, path: str, width: int, height: int, fps: float = 15.0):
        self.path = path
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.frames = 0
        self._index: list[tuple[int, int]] = []   # (offset from 'movi', size)
        self._max = 0
        self.f = open(path, "wb")
        self._write_headers()

    # ---- layout -----------------------------------------------------------------
    def _write_headers(self):
        f = self.f
        us = int(round(1e6 / self.fps))
        rate, scale = int(round(self.fps * 1000)), 1000
        avih = struct.pack("<14I", us, 0, 0, 0x10, 0, 0, 1, 0, self.width, self.height, 0, 0, 0, 0)
        # flags, priority, language, initial frames, scale, rate, start, length, buffer, quality, sample size
        strh = (b"vids" + b"MJPG" + struct.pack("<IHHIIIIIIII", 0, 0, 0, 0, scale, rate, 0, 0, 0, 0xFFFFFFFF, 0)
                + struct.pack("<4h", 0, 0, self.width, self.height))
        strf = struct.pack("<IiiHH4sIiiII", 40, self.width, self.height, 1, 24, b"MJPG",
                           self.width * self.height * 3, 0, 0, 0, 0)
        strl = b"strl" + self._chunk(b"strh", strh) + self._chunk(b"strf", strf)
        hdrl = b"hdrl" + self._chunk(b"avih", avih) + b"LIST" + struct.pack("<I", len(strl)) + strl
        f.write(b"RIFF" + struct.pack("<I", 0) + b"AVI ")
        self._hdrl_pos = f.tell()
        f.write(b"LIST" + struct.pack("<I", len(hdrl)) + hdrl)
        self._movi_pos = f.tell()                  # position of the movi LIST header
        f.write(b"LIST" + struct.pack("<I", 0) + b"movi")

    @staticmethod
    def _chunk(fourcc: bytes, data: bytes) -> bytes:
        pad = b"\0" if len(data) % 2 else b""
        return fourcc + struct.pack("<I", len(data)) + data + pad

    # ---- frames ---------------------------------------------------------------
    def add_jpeg(self, jpeg: bytes) -> None:
        if self.f is None:
            return
        off = self.f.tell() - (self._movi_pos + 8)   # relative to the 'movi' fourcc
        self.f.write(self._chunk(b"00dc", jpeg))
        self._index.append((off, len(jpeg)))
        self._max = max(self._max, len(jpeg))
        self.frames += 1

    @property
    def seconds(self) -> float:
        return self.frames / self.fps

    def close(self) -> None:
        f = self.f
        if f is None:
            return
        self.f = None
        end_movi = f.tell()
        idx = b"".join(b"00dc" + struct.pack("<III", 0x10, off, size) for off, size in self._index)
        f.write(b"idx1" + struct.pack("<I", len(idx)) + idx)
        end = f.tell()
        # sizes
        f.seek(4)
        f.write(struct.pack("<I", end - 8))
        f.seek(self._movi_pos + 4)
        f.write(struct.pack("<I", end_movi - self._movi_pos - 8))
        # avih: total frames and suggested buffer size
        avih_data = self._hdrl_pos + 8 + 4 + 8          # LIST hdr, 'hdrl', 'avih'+size
        f.seek(avih_data + 16)
        f.write(struct.pack("<I", self.frames))
        f.seek(avih_data + 28)
        f.write(struct.pack("<I", self._max))
        # strh: length and suggested buffer size
        strh_data = avih_data + 56 + 8 + 4 + 8           # avih, 'LIST'+size, 'strl', 'strh'+size
        f.seek(strh_data + 32)
        f.write(struct.pack("<II", self.frames, self._max))
        f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
