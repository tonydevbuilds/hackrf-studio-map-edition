"""Name that remote: what kind of remote control or key fob sent a burst.

Only the type is worked out, from the pulse timing and the length of the message.  The code itself
is never returned, shown or stored: callers get a name, "fixed" or "rolling", and the bit count.

The timings are facts about the remotes (checked against the test recordings of the Flipper Zero
firmware); the matching code is our own.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FIXED, ROLLING = "fixed", "rolling"
MIN_FRAME = 8                   # pulses


@dataclass(frozen=True)
class Remote:
    name: str
    enc: str                    # pg: a bit is pulse+gap, gp: gap+pulse, any: Manchester or similar
    p: tuple                    # pulse widths a frame may hold, us
    g: tuple                    # gap widths inside a frame, us
    n: tuple                    # pulses in a frame (min, max)
    bits: int                   # message length shown to the user
    code: str = FIXED
    tol: float = 0.28           # of each width
    scale: tuple = (1.0, 1.0)   # the remotes that let the clock drift: allowed stretch
    sums: tuple = ()            # allowed pulse+gap totals (default: smallest + largest)
    once: bool = False          # a single frame is proof enough
    pause: float = 0.0          # silence that must follow a message, us


def _pwm(name, short, long, bits, code=FIXED, enc="pg", extra=(0, 1), **kw) -> Remote:
    return Remote(name, enc, (short, long), (short, long), (bits + extra[0], bits + extra[1]), bits, code, **kw)


# Order matters: the first match wins, so exact lengths come before stretchy ones.
REMOTES: list[Remote] = [
    # rolling codes
    Remote("Chamberlain/LiftMaster Security+ 1.0", "gp", (500, 1000, 1500), (500, 1000, 1500), (20, 22), 40, ROLLING,
           sums=(2000,)),
    Remote("Came Twee/Atomo", "any", (550, 1100), (550, 1100), (42, 56), 54, ROLLING, tol=0.3),
    _pwm("Alutech AT-4N", 400, 800, 72, ROLLING, once=True),
    _pwm("Nice One", 500, 1000, 72, ROLLING, extra=(1, 3), once=True),
    Remote("Nice FLOR-S", "pg", (500, 1000), (500, 1000), (52, 54), 52, ROLLING, sums=(1500,), once=True),
    _pwm("KeeLoq (HCS200/HCS300, FAAC and others)", 400, 800, 66, ROLLING, extra=(-2, 1), once=True, scale=(0.7, 1.35)),
    Remote("King Gates Stylo 4K", "pg", (400, 1100), (400, 1100), (88, 104), 89, ROLLING, once=True),
    Remote("Somfy RTS/Telis", "any", (640, 1280, 2560), (640, 1280, 2560), (30, 60), 56, ROLLING, tol=0.2),
    Remote("Chamberlain/LiftMaster Security+ 2.0", "any", (250, 500), (250, 500), (30, 75), 124, ROLLING, tol=0.3, pause=5000),
    Remote("Magellan sensor", "pg", (200, 400), (200, 400), (32, 35), 32, sums=(600,)),
    # fixed codes with a length or clock of their own
    Remote("Linear 10-switch (Delta 3)", "pg", (500, 2000), (2000, 3500), (8, 8), 8, sums=(4000,)),
    Remote("Linear/Multi-Code 10-switch", "pg", (500, 1500), (500, 1500), (10, 10), 10, sums=(2000,)),
    Remote("Chamberlain 7/8/9-switch", "gp", (1000, 2000, 3000), (1000, 2000, 3000), (8, 11), 9, sums=(4000,)),
    Remote("MegaCode (Linear)", "pg", (1000,), (2000, 5000, 8000), (24, 24), 24, tol=0.12, sums=(3000, 6000, 9000)),
    Remote("BETT", "pg", (340, 2000), (340, 2000), (18, 18), 18),
    Remote("Clemsa", "pg", (385, 2695), (385, 2695), (18, 18), 18),
    Remote("Elplast", "pg", (230, 1550), (230, 1550), (18, 18), 18),
    Remote("Legrand switch", "pg", (375, 1125), (375, 1125), (18, 18), 18),
    Remote("Marantec 24", "pg", (800, 1600), (2400, 3200), (24, 25), 24, sums=(4000,)),
    Remote("Dooya blinds", "pg", (366, 733), (366, 733), (39, 41), 40, sums=(1100,), pause=5000),
    Remote("Hollarm alarm", "pg", (200,), (1000, 1600), (41, 42), 42, sums=(1200, 1800)),
    Remote("GangQi alarm", "pg", (500, 1200), (500, 1200), (34, 35), 34, sums=(1700,)),
    Remote("iDo alarm", "pg", (450,), (500, 1450), (47, 49), 48, sums=(950, 1900)),
    Remote("Intertechno V3 outlet", "pg", (275,), (275, 1375), (64, 67), 32, sums=(550, 1650)),
    Remote("Hay21", "pg", (300, 700), (300, 700), (21, 21), 21),
    Remote("Feron light", "pg", (350, 750), (350, 750), (32, 33), 32, sums=(1100,)),
    Remote("Roger gate", "pg", (500, 1000), (500, 1000), (28, 28), 28),
    Remote("Honeywell doorbell", "pg", (160, 320), (160, 320), (48, 52), 48, sums=(480,)),
    Remote("Hormann HSM", "pg", (500, 1000), (500, 1000), (44, 45), 44),
    Remote("Doitrand gate", "gp", (400, 1100), (400, 1100), (38, 38), 37),
    Remote("Dickert MAHS", "gp", (400, 800), (400, 800), (37, 37), 36),
    Remote("Mastercode", "pg", (1072, 2145), (1072, 2145), (36, 36), 36),
    Remote("Phoenix V2", "gp", (427, 853), (427, 853), (53, 53), 52),
    Remote("Holtek HT640", "gp", (430, 870), (430, 870), (41, 41), 40),
    Remote("Gate-TX", "gp", (350, 700), (350, 700), (24, 25), 24),
    Remote("Nice FLO", "gp", (700, 1400), (700, 1400), (13, 13), 12, tol=0.2),
    Remote("Nice FLO", "gp", (700, 1400), (700, 1400), (25, 25), 24, tol=0.2),
    Remote("Ansonic", "gp", (555, 1111), (555, 1111), (13, 13), 12, tol=0.15),
    Remote("CAME / Holtek HT12", "gp", (320, 640), (320, 640), (13, 13), 12, scale=(0.75, 1.3)),
    Remote("CAME", "gp", (320, 640), (320, 640), (25, 26), 24),
    # the chips in most cheap remotes; their clock depends on a resistor
    Remote("SMC5326", "pg", (300, 900), (300, 900), (26, 26), 25, scale=(0.6, 2.0)),
    Remote("Princeton/EV1527/PT2262", "pg", (390, 1170), (390, 1170), (25, 25), 24, scale=(0.3, 2.2)),
]


def _fit(x: np.ndarray, widths, k: float, tol: float) -> np.ndarray:
    w = np.asarray(widths, float) * k
    return np.min(np.abs(x[:, None] - w[None, :]) / w[None, :], axis=1) <= tol


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _frames(r: Remote, p: np.ndarray, g: np.ndarray) -> list[tuple[int, int, bytes]]:
    """(first pulse, pulses, bits) of each message: stretches where every width fits the remote and
    that have the length of one of its messages.  The bits stay inside this file."""
    if r.enc == "gp":
        a, b = p[1:], g[:-1]                    # bit = gap, then the pulse after it
    else:
        a, b = p, g
    sums = np.asarray(r.sums or (min(r.p) + max(r.p),), float)
    k = 1.0
    if r.scale != (1.0, 1.0):
        inner = (a + b)[b < 4 * np.median(b)]
        if inner.size < MIN_FRAME:
            return []
        k = float(np.median(inner)) / float(sums.mean())
        if not r.scale[0] <= k <= r.scale[1]:
            return []
    pa = _fit(a, r.p, k, r.tol)
    ok = pa & _fit(b, r.g, k, r.tol + 0.06)
    if r.enc in ("pg", "gp"):
        ok &= _fit(a + b, sums, k, 0.17)
    out = []
    for i, j in _runs(ok):
        size = j - i
        if r.enc == "gp":
            size += 1                           # the start pulse
        elif j < a.size and pa[j]:
            size += 1                           # the last pulse: its gap runs into the pause
        if not r.n[0] <= size <= r.n[1] or (j < b.size and b[j] < r.pause):
            continue
        if r.enc == "any":                      # two-phase codes use both widths on both sides
            mid, x, y = 0.5 * (r.p[0] + r.p[1]) * k, a[i:j], b[i:j]
            if not (0.05 < np.mean(x > mid) < 0.9 and 0.05 < np.mean(y > mid) < 0.9
                    and float(np.std(x + y)) > 0.15 * r.p[0]):
                continue
        elif len(r.p) == 2 and len(r.g) == 2 and size > 12 and np.ptp(a[i:j]) < 0.3 * (max(r.p) - min(r.p)) * k:
            continue                            # all ones or all zeros: a plain square wave
        # the short/long pattern is the code; a remote's shortest bit tells pulse from gap coding
        out.append((i, size, ((a[i:j] > b[i:j]) | (a[i:j] > 1.5 * np.min(a[i:j]))).tobytes()))
    return out


def _count(r: Remote, p: np.ndarray, g: np.ndarray) -> tuple[int, int]:
    """(messages, pulses in them)."""
    f = _frames(r, p, g)
    return len(f), sum(size for _, size, _ in f)


def one_code_part(p, g, max_us: float = 1.5e6) -> tuple[int, int] | None:
    """Which pulses (first, end) hold one press of one fixed-code remote.  None for rolling codes,
    unknown signals, and files that hold more than one code (code-guessing files)."""
    who = identify(p, g)
    if who is None or who["code"] != FIXED:
        return None
    r = next(x for x in REMOTES if x.name == who["name"] and x.bits == who["bits"])
    p, g = np.asarray(p, float), np.asarray(g, float)
    frames = _frames(r, p, g)
    codes = [bits for _, _, bits in frames]
    if len(frames) < 2:
        return None
    usual = max(set(codes), key=codes.count)
    # a noisy frame or a cut-off last bit is fine, a second code is not
    if sum(len(c) == len(usual) and c != usual for c in codes) > 0.1 * len(codes):
        return None
    at = np.concatenate(([0.0], np.cumsum(p + g)))
    first = frames[0][0]
    end = first
    for i, size, _ in frames:
        if at[min(i + size, p.size)] - at[first] > max_us:
            break
        end = min(i + size, p.size)
    return (first, end) if end > first else None


def identify(p, g) -> dict | None:
    """{"name", "code" (fixed or rolling), "bits", "repeats"} or None when it isn't a remote we know."""
    p, g = np.asarray(p, float), np.asarray(g, float)
    m = min(p.size, g.size)
    keep = p[:m] >= 0.12 * float(np.median(p[:m])) if m else np.zeros(0, bool)
    p, g = p[:m][keep], g[:m][keep]
    if p.size < MIN_FRAME:
        return None
    best = None
    for r in REMOTES:
        n, used = _count(r, p, g)
        if n >= (1 if r.once else 2) and used >= 0.12 * p.size and (best is None or used > 1.1 * best[2]):
            best = (r, n, used)
    if best is None:
        return None
    r, n, _ = best
    return {"name": r.name, "code": r.code, "bits": r.bits, "repeats": n}


def summary(info: dict) -> str:
    kind = "rolling code, changes at every press" if info["code"] == ROLLING else "fixed code, the same every press"
    return f"{info['name']} ({info['bits']}-bit {kind})"
