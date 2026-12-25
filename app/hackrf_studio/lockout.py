"""Auto-tune lockouts: frequencies that "Snap to signal" and "Jump to strongest" must skip.

Each lockout is a centre frequency, a width and a tag (a short label such as "Birdie" or the
name of the station that keeps winning). The list is kept in lockouts.json next to
my_frequencies.json, so both editions share it. Nothing here needs Qt, so it is easy to test.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

FILE_NAME = "lockouts.json"
MIN_WIDTH_HZ = 1e3
DEFAULT_WIDTH_HZ = 25e3


@dataclass
class Lockout:
    freq: float                     # centre, Hz
    width: float = DEFAULT_WIDTH_HZ  # Hz, the whole width (freq +/- width/2 is skipped)
    tag: str = ""
    enabled: bool = True

    @property
    def lo(self) -> float:
        return self.freq - self.width / 2

    @property
    def hi(self) -> float:
        return self.freq + self.width / 2

    def contains(self, hz: float) -> bool:
        return self.lo <= hz <= self.hi

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> Lockout:
        return cls(freq=float(d["freq"]),
                   width=max(MIN_WIDTH_HZ, float(d.get("width", DEFAULT_WIDTH_HZ))),
                   tag=str(d.get("tag", "") or ""),
                   enabled=bool(d.get("enabled", True)))


def ranges(items) -> list[tuple[float, float]]:
    """(low, high) Hz of every enabled lockout: what autotune.snap()/strongest() take."""
    return [(x.lo, x.hi) for x in items if x.enabled]


def find(items, hz: float) -> Lockout | None:
    """The enabled lockout covering `hz`, if any."""
    for x in items:
        if x.enabled and x.contains(hz):
            return x
    return None


def suggest_tag(hz: float, presets=(), sigid: tuple[float, dict] | None = None,
                tolerance: float = 15e3) -> str:
    """A label for a new lockout at `hz`.

    The name of the frequency-list preset at that frequency wins; otherwise the last signal
    identifier result (freq, result dict) if it was taken within `tolerance`; otherwise the
    frequency itself.
    """
    best, best_d = None, tolerance
    for p in presets:
        if getattr(p, "to", None):          # ranges are not one station
            continue
        d = abs(float(p.freq) - hz)
        if d <= best_d:
            best, best_d = p, d
    if best is not None and best.name:
        return str(best.name)
    if sigid is not None:
        f, res = sigid
        if res and abs(float(f) - hz) <= tolerance:
            cands = res.get("candidates") or []
            if cands and cands[0].get("name"):
                return str(cands[0]["name"])
            mod = res.get("modulation")
            if mod and mod != "?":
                return str(mod)
    return f"{hz / 1e6:.4f} MHz"


def add(items: list[Lockout], hz: float, width: float, tag: str = "") -> Lockout:
    """Add a lockout (or widen/retag the one already at that frequency) and return it."""
    width = max(MIN_WIDTH_HZ, float(width))
    for x in items:
        if abs(x.freq - hz) < 1.0:
            x.width = max(x.width, width)
            x.enabled = True
            if tag:
                x.tag = tag
            return x
    x = Lockout(float(hz), width, tag)
    items.append(x)
    items.sort(key=lambda o: o.freq)
    return x


def load(path: str) -> list[Lockout]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for d in data if isinstance(data, list) else []:
        try:
            out.append(Lockout.from_json(d))
        except (KeyError, TypeError, ValueError):
            continue
    out.sort(key=lambda o: o.freq)
    return out


def save(path: str, items) -> None:
    """Written to a temporary file first, so a crash or full disk can't leave half a list."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([x.to_json() for x in items], f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
