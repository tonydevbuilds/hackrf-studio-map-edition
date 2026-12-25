"""RDS / RBDS decoder: station name (PS), radio text (song), programme type, PI and call sign.

Input is the FM multiplex (the raw FM discriminator output, before
de-emphasis) at the demodulator's intermediate rate (~250 kHz).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..dsp import DecimationChain, Mixer
from .common import ComplexResampler

BITRATE = 1187.5
SPB = 16                      # samples per bit after resampling
FS_BITS = BITRATE * SPB       # 19 kHz

POLY = 0x5B9                  # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}
_BY_OFFSET = {v: k for k, v in OFFSETS.items()}
NEXT = {"A": "B", "B": "C", "C": "D", "C'": "D", "D": "A"}

# RBDS (North America) programme types
PTY_RBDS = ["", "News", "Information", "Sports", "Talk", "Rock", "Classic Rock", "Adult Hits", "Soft Rock",
            "Top 40", "Country", "Oldies", "Soft", "Nostalgia", "Jazz", "Classical", "Rhythm and Blues",
            "Soft R&B", "Language", "Religious Music", "Religious Talk", "Personality", "Public", "College",
            "Spanish Talk", "Spanish Music", "Hip Hop", "", "", "Weather", "Emergency Test", "Emergency"]


def crc10(data16: int) -> int:
    reg = data16 << 10
    for i in range(25, 9, -1):
        if reg & (1 << i):
            reg ^= POLY << (i - 10)
    return reg & 0x3FF


def encode_block(data16: int, offset: str) -> int:
    return (data16 << 10) | (crc10(data16) ^ OFFSETS[offset])


def block_offset(block26: int) -> str | None:
    return _BY_OFFSET.get(crc10(block26 >> 10) ^ (block26 & 0x3FF))


def callsign(pi: int) -> str:
    """US call letters from an RBDS PI code (NRSC-4 algorithm), or ''."""
    if pi >> 8 == 0xAF:
        pi = (pi & 0xFF) << 8
    elif pi >> 12 == 0xA:
        pi = ((pi >> 8) & 0xF) << 12 | (pi & 0xFF)
    if 4096 <= pi <= 21671:
        n, first = pi - 4096, "K"
    elif 21672 <= pi <= 39247:
        n, first = pi - 21672, "W"
    else:
        return ""
    return first + chr(65 + n // 676) + chr(65 + (n // 26) % 26) + chr(65 + n % 26)


def _chars(word: int) -> str:
    out = ""
    for c in (word >> 8, word & 0xFF):
        out += chr(c) if 32 <= c < 127 else ("\r" if c == 13 else " ")
    return out


class RdsDecoder:
    name = "RDS"

    def __init__(self, mpx_rate: float, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.mixer = Mixer(mpx_rate, 57_000.0)
        self.chain = DecimationChain(mpx_rate, 4 * FS_BITS, 4_800.0)
        self.res = ComplexResampler(self.chain.out_rate, FS_BITS)
        tpl = np.concatenate((np.ones(SPB // 2), -np.ones(SPB // 2))).astype(np.float32)
        self.template = tpl[::-1]
        self.hist = np.zeros(SPB - 1, np.complex64)
        self.energy = np.zeros(SPB)
        self.pos = 0                     # global sample counter (mod SPB matters)
        self.prev_sym = 0j
        self.reg = 0
        self.nbits = 0
        self.synced = False
        self.expect = "A"
        self.bit_in_block = 0
        self.bad_blocks = 0
        self.group: dict[str, int] = {}
        self.reset_station()

    def reset_station(self):
        self.pi = None
        self.pty = None
        self.ps = [" "] * 8
        self.ps_seen = 0
        self.ps_text = ""
        self.rt = [" "] * 64
        self.rt_ab = None
        self.rt_seen = 0
        self.rt_text = ""
        self.groups = 0
        self.last_good = 0.0

    # ------------------------------------------------------------------ DSP
    def process(self, mpx: np.ndarray) -> None:
        x = self.mixer.process(mpx.astype(np.complex64))
        x = self.res.process(self.chain.process(x))
        if x.size == 0:
            return
        xx = np.concatenate((self.hist, x))
        y = np.convolve(xx, self.template, mode="valid")      # y[i] ends at x[i]
        self.hist = xx[-(SPB - 1):]
        p = np.abs(y) ** 2
        phases = (self.pos + np.arange(y.size)) % SPB
        e = np.bincount(phases, weights=p, minlength=SPB)
        self.energy = 0.8 * self.energy + 0.2 * e / max(1.0, y.size / SPB)
        best = int(np.argmax(self.energy))
        idx = np.nonzero(phases == best)[0]
        self.pos += y.size
        for s in y[idx]:
            d = s * np.conj(self.prev_sym)
            self.prev_sym = s
            self._bit(1 if d.real < 0 else 0)

    # ------------------------------------------------------------- framing
    def _bit(self, b: int):
        self.reg = ((self.reg << 1) | b) & 0x3FFFFFF
        self.nbits += 1
        if not self.synced:
            if self.nbits >= 26:
                off = block_offset(self.reg)
                if off is not None:
                    self.synced = True
                    self.bad_blocks = 0
                    self.bit_in_block = 0
                    self._block(off, self.reg)
            return
        self.bit_in_block += 1
        if self.bit_in_block < 26:
            return
        self.bit_in_block = 0
        off = block_offset(self.reg)
        want = self.expect
        if off == want or (want == "C" and off == "C'"):
            self.bad_blocks = 0
            self._block(off, self.reg)
        else:
            self.bad_blocks += 1
            self.group = {}
            self.expect = NEXT.get(want, "A")
            if self.bad_blocks > 10:
                self.synced = False

    def _block(self, off: str, reg: int):
        data = reg >> 10
        self.expect = NEXT[off]
        if off == "A":
            self.group = {"A": data}
            return
        if not self.group:
            return
        self.group["C" if off == "C'" else off] = data
        if off == "D" and len(self.group) == 4:
            self._group(self.group)
            self.group = {}

    # ------------------------------------------------------------- groups
    def _group(self, g: dict[str, int]):
        a, b, c, d = g["A"], g["B"], g["C"], g["D"]
        if self.pi is not None and a != self.pi:
            self.reset_station()
        self.groups += 1
        self.last_good = time.monotonic()
        if self.pi != a:
            self.pi = a
            self.emit("RDS", f"PI {a:04X}" + (f" ({callsign(a)})" if callsign(a) else ""), pi=a)
        gtype, ver = b >> 12, (b >> 11) & 1
        pty = (b >> 5) & 0x1F
        if pty != self.pty:
            self.pty = pty
        if gtype == 0:
            seg = b & 3
            ch = _chars(d)
            self.ps[seg * 2:seg * 2 + 2] = list(ch)
            self.ps_seen |= 1 << seg
            if self.ps_seen == 0xF:
                text = "".join(self.ps).strip()
                self.ps_seen = 0
                if text and text != self.ps_text:
                    self.ps_text = text
                    self.emit("RDS", f"Station: {text}", ps=text)
        elif gtype == 2:
            ab = (b >> 4) & 1
            if self.rt_ab is not None and ab != self.rt_ab:
                self.rt = [" "] * 64
                self.rt_seen = 0
            self.rt_ab = ab
            seg = b & 0xF
            per = 4 if ver == 0 else 2
            wrapped = seg == 0 and self.rt_seen & 1
            if ver == 0:
                self.rt[seg * 4:seg * 4 + 4] = list(_chars(c) + _chars(d))
            else:
                self.rt[seg * 2:seg * 2 + 2] = list(_chars(d))
            full = "".join(self.rt[: 16 * per])
            end = full.find("\r")
            prefix = 0
            while prefix < 16 and self.rt_seen >> prefix & 1:
                prefix += 1
            if wrapped and prefix:
                # the station started over: what we have so far is the whole text
                complete, full = True, full[: prefix * per]
            else:
                self.rt_seen |= 1 << seg
                prefix = 0
                while prefix < 16 and self.rt_seen >> prefix & 1:
                    prefix += 1
                if end >= 0:
                    complete = prefix >= end // per + 1
                    full = full[:end]
                else:
                    complete = prefix == 16
            if wrapped:
                self.rt_seen = 1
            text = " ".join(full.split("\r")[0].split())
            if complete and text and text != self.rt_text:
                self.rt_text = text
                self.emit("RDS", f"Text: {text}", rt=text)

    # ------------------------------------------------------------- status
    def summary(self) -> dict:
        alive = time.monotonic() - self.last_good < 5.0 if self.last_good else False
        return {
            "pi": self.pi, "call": callsign(self.pi) if self.pi is not None else "",
            "ps": self.ps_text or "".join(self.ps).strip(), "rt": self.rt_text,
            "pty": PTY_RBDS[self.pty] if self.pty is not None else "", "alive": alive, "groups": self.groups,
        }


# --------------------------------------------------------------------------
# Encoder (tests and the simulator)
# --------------------------------------------------------------------------
def encode_groups(pi: int, ps: str, rt: str, pty: int = 5) -> list[int]:
    """Bits (0/1) for one cycle of 0A groups (PS) and 2A groups (RT)."""
    ps = (ps + " " * 8)[:8]
    rt = rt + "\r"
    rt = (rt + " " * ((-len(rt)) % 4))[:64]
    groups = []
    for seg in range(4):
        b = (0 << 12) | (0 << 11) | (pty << 5) | seg
        groups.append((pi, b, 0xE0CD, ord(ps[seg * 2]) << 8 | ord(ps[seg * 2 + 1])))
    for seg in range(len(rt) // 4):
        b = (2 << 12) | (0 << 11) | (pty << 5) | seg
        s = rt[seg * 4:seg * 4 + 4]
        groups.append((pi, b, ord(s[0]) << 8 | ord(s[1]), ord(s[2]) << 8 | ord(s[3])))
    bits = []
    for a, b, c, d in groups:
        for data, off in ((a, "A"), (b, "B"), (c, "C"), (d, "D")):
            blk = encode_block(data, off)
            bits.extend((blk >> (25 - i)) & 1 for i in range(26))
    return bits


class RdsModulator:
    """Streams the 57 kHz RDS subcarrier for a list of bits (looped)."""

    def __init__(self, bits: list[int], fs: float):
        if sum(bits) % 2:
            bits = list(bits) * 2        # keep the differential coding continuous when the list loops
        self.bits = np.array(bits, np.int8)
        self.fs = fs
        self.n = 0
        self.diff = 0
        # differential encoding happens per bit as the stream advances
        self.levels = np.empty(len(bits), np.int8)
        e = 0
        for i, b in enumerate(self.bits):
            e ^= int(b)
            self.levels[i] = 1 if e else -1

    def block(self, n: int) -> np.ndarray:
        t = (self.n + np.arange(n)) / self.fs
        bit_pos = t * BITRATE
        k = np.floor(bit_pos).astype(np.int64)
        half = (bit_pos - k) < 0.5
        lvl = self.levels[k % self.levels.size].astype(np.float64)
        sym = np.where(half, lvl, -lvl)
        # gentle shaping: RDS is band-limited to about +-2.4 kHz
        out = sym * np.sin(2 * math.pi * 57_000.0 * t)
        self.n += n
        return out
