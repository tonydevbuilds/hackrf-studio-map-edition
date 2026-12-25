"""Macros: a named snapshot of how the radio is set up, brought back with one key.

A macro holds where the app listens and how (or which receiver runs). It never holds
anything about transmitting.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields

FILE_NAME = "macros.json"


@dataclass
class Macro:
    name: str
    key: str = ""                           # "Ctrl+1", or "" for menu only
    freq: float = 0.0                       # Hz
    mode: str = "NFM"
    bw: float = 0.0                         # Hz; 0 = the mode's usual one
    rate: float = 0.0                       # Hz; 0 = leave it
    lna: int = 16
    vga: int = 20
    amp: bool = False
    squelch: int = -120
    volume: int = 50
    decoders: list[str] = field(default_factory=list)
    receiver: str = ""                      # "adsb", "ais", ...: starts that instead of listening

    @classmethod
    def from_dict(cls, d) -> Macro | None:
        """None if it isn't a usable macro (a hand-edited or damaged file)."""
        if not isinstance(d, dict):
            return None
        out = cls(str(d.get("name") or "").strip()[:60])
        for f in fields(cls):
            v = d.get(f.name)
            want = type(getattr(out, f.name))
            if f.name == "name" or v is None:
                continue
            if want in (int, float) and isinstance(v, (int, float)) and not isinstance(v, bool):
                setattr(out, f.name, want(v))
            elif want is list and isinstance(v, list):
                out.decoders = [str(x) for x in v]
            elif want in (str, bool) and isinstance(v, want):
                setattr(out, f.name, v)
        return out if out.name and (out.receiver or 1e5 <= out.freq <= 7.25e9) else None


def load(path: str) -> list[Macro]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    found = (Macro.from_dict(d) for d in (data if isinstance(data, list) else []))
    return [m for m in found if m is not None]


def save(path: str, macros: list[Macro]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in macros], f, indent=1)
    os.replace(tmp, path)


def free_key(macros: list[Macro], taken=()) -> str:
    """The first of Ctrl+1 ... Ctrl+9 that nothing uses."""
    used = {m.key for m in macros} | set(taken)
    return next((k for k in (f"Ctrl+{n}" for n in range(1, 10)) if k not in used), "")
