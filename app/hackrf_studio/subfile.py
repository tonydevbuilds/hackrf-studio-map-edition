"""Flipper Zero .sub files: read them (raw timings and key files) and describe what is in them.

The .sub layout is plain "Name: value" text; RAW_Data lines hold microseconds, positive while the
carrier is on and negative while it is off.  Key values are never kept or shown by the viewer.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

MAX_BYTES = 20_000_000
MAX_TIMINGS = 400_000

PRESETS = {"FuriHalSubGhzPresetOok270Async": "OOK (AM), 270 kHz wide",
           "FuriHalSubGhzPresetOok650Async": "OOK (AM), 650 kHz wide",
           "FuriHalSubGhzPreset2FSKDev238Async": "2-FSK, 2.38 kHz deviation",
           "FuriHalSubGhzPreset2FSKDev476Async": "2-FSK, 47.6 kHz deviation",
           "FuriHalSubGhzPresetMSK99_97KbAsync": "MSK, 99.97 kb/s",
           "FuriHalSubGhzPresetGFSK9_99KbAsync": "GFSK, 9.99 kb/s",
           "FuriHalSubGhzPresetCustom": "Custom radio settings"}


class SubFileError(ValueError):
    """Not a .sub file, or one this reader can't use."""


@dataclass
class SubFile:
    path: str
    frequency: float | None = None      # Hz
    preset: str = ""
    protocol: str = ""                  # "RAW", "BinRAW" or the protocol of a key file
    bits: int | None = None             # key length of a key file
    has_key: bool = False
    timings: list[int] = field(default_factory=list, repr=False)    # + on, - off, us
    truncated: bool = False

    @property
    def is_raw(self) -> bool:
        return bool(self.timings)

    @property
    def fsk(self) -> bool:
        return "FSK" in self.preset or "MSK" in self.preset

    @property
    def modulation(self) -> str:
        return PRESETS.get(self.preset, self.preset)

    @property
    def seconds(self) -> float:
        return sum(abs(t) for t in self.timings) / 1e6

    def pulses(self) -> tuple[list[float], list[float]]:
        return to_pulses(self.timings)


def to_pulses(timings) -> tuple[list[float], list[float]]:
    """Signed timings to equal-length pulse and gap lists (same-sign neighbours are added up)."""
    p: list[float] = []
    g: list[float] = []
    for t in timings:
        if t > 0:
            if p and g[-1] == 0:
                p[-1] += t
            else:
                p.append(float(t))
                g.append(0.0)
        elif t < 0 and p:
            g[-1] -= t
    if g and g[-1] == 0:
        g[-1] = 1e6
    return p, g


def _ints(text: str) -> list[int]:
    out = []
    for w in text.replace(",", " ").split():
        try:
            v = int(w)
        except ValueError:
            continue
        if v and abs(v) <= 10_000_000:
            out.append(v)
    return out


def _bin_raw(chunks: list[tuple[int, bytes]], te: int) -> list[int]:
    """BinRAW: packed on/off levels, one bit per `te` microseconds."""
    out: list[int] = []
    for nbits, data in chunks:
        level, run = None, 0
        for i in range(min(nbits, 8 * len(data))):
            b = data[i // 8] >> (7 - i % 8) & 1
            if b == level:
                run += 1
                continue
            if run:
                out.append(run * te if level else -run * te)
            level, run = b, 1
        if run:
            out.append(run * te if level else -run * te)
    return out


def load(path: str) -> SubFile:
    if os.path.getsize(path) > MAX_BYTES:
        raise SubFileError("This file is too large to be a Flipper .sub file.")
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    s = SubFile(path)
    kind = ""
    te, nbits = 0, 0
    chunks: list[tuple[int, bytes]] = []
    for line in text.splitlines():
        name, sep, val = line.partition(":")
        if not sep or line.startswith("#"):
            continue
        name, val = name.strip(), val.strip()
        if name == "Filetype":
            kind = val
        elif name == "Frequency" and val.isdigit():
            s.frequency = float(val)
        elif name == "Preset":
            s.preset = val
        elif name == "Protocol":
            s.protocol = val
        elif name in ("Bit", "Bit_RAW") and val.isdigit():
            nbits = int(val)
            if name == "Bit":
                s.bits = nbits
        elif name == "TE" and val.isdigit():
            te = int(val)
        elif name == "Key":
            s.has_key = True
        elif name == "Data_RAW":
            try:
                chunks.append((nbits, bytes.fromhex(val)))
            except ValueError:
                continue
        elif name == "RAW_Data" and not s.truncated:
            s.timings += _ints(val)
            if len(s.timings) > MAX_TIMINGS:
                del s.timings[MAX_TIMINGS:]
                s.truncated = True
    if "Flipper SubGhz" not in kind:
        raise SubFileError("This isn't a Flipper .sub file.")
    if chunks and te:
        s.timings = _bin_raw(chunks, te)
        s.bits = None
    return s
