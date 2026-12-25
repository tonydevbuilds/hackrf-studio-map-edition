"""Would transmitting here be legal in the US? A plain-language answer for the help assistant.

This only explains. What the app may really send is decided by transmit.check(), whose ham and remote
bands are used here so that both always agree. General information, not legal advice.
"""
from __future__ import annotations

from dataclasses import dataclass

from .transmit import HAM_BANDS, REMOTE_BANDS

NO, LICENSE, LIMITED = "no", "license", "limited"

# Unlicensed (Part 15) bands
ISM = [(902.0, 928.0), (2400.0, 2483.5), (5725.0, 5850.0)]
# Places where a stray signal can hurt someone, or that people ask about: MHz lo, hi, whose it is
PROTECTED = [
    (0.53, 1.71, "AM broadcast stations"),
    (26.96, 27.41, "CB radio, which needs a certified CB set"),
    (87.5, 108.0, "FM broadcast stations"),
    (108.0, 137.0, "aircraft navigation and air traffic control"),
    (151.82, 151.94, "MURS, which needs a certified MURS radio"),
    (154.57, 154.6, "MURS, which needs a certified MURS radio"),
    (156.0, 162.025, "marine radio and ship tracking"),
    (162.4, 162.55, "NOAA weather radio"),
    (225.0, 400.0, "military aircraft"),
    (406.0, 406.1, "emergency distress beacons"),
    (462.55, 462.73, "FRS and GMRS, which need a certified radio"),
    (467.55, 467.73, "FRS and GMRS, which need a certified radio"),
    (470.0, 608.0, "TV stations"),
    (617.0, 894.0, "cell phones and public safety radio"),
    (960.0, 1215.0, "aircraft navigation and collision avoidance"),
    (1215.0, 1240.0, "GPS"),
    (1559.0, 1610.0, "GPS"),
    (1710.0, 2200.0, "cell phones"),
]


@dataclass(frozen=True)
class Verdict:
    level: str                 # NO, LICENSE or LIMITED
    headline: str
    why: str


def _inside(bands, lo: float, hi: float):
    return next((b for b in bands if b[0] <= lo and hi <= b[1]), None)


def check(hz: float, bw: float = 0.0) -> Verdict:
    """Verdict for a signal `bw` Hz wide centered on `hz`."""
    lo, hi = (hz - abs(bw) / 2) / 1e6, (hz + abs(bw) / 2) / 1e6
    at = f"{hz / 1e6:.4f}".rstrip("0").rstrip(".") + " MHz"
    hit = next((b for b in PROTECTED if lo <= b[1] and hi >= b[0]), None)
    ham, ism = _inside(HAM_BANDS, lo, hi), _inside(ISM, lo, hi)
    remote = _inside(REMOTE_BANDS, lo, hi)
    own = " The Transmit tab can also send one press of your own fixed-code remote here." if remote else ""
    if ham:
        uses = sorted(ham[2])
        what = uses[0] if len(uses) == 1 else ", ".join(uses[:-1]) + " and " + uses[-1]
        why = (f"{ham[0]:g} to {ham[1]:g} MHz is a ham band for {what}. You need an amateur license that covers this "
               "part of it, and your call sign goes out with every transmission.")
        return Verdict(LICENSE, f"Only with a ham license on {at}.", why + own)
    if remote:
        return Verdict(LIMITED, f"Only your own remote on {at}.",
                       "The Transmit tab can send one press of your own fixed-code remote here, at low power. "
                       "Nothing else may be sent on it.")
    if hit:
        return Verdict(NO, f"No, don't transmit on {at}.",
                       f"That belongs to {hit[2]}. Transmitting there is illegal and can put people at risk or "
                       "bring a large fine.")
    if ism:
        return Verdict(LIMITED, f"Only at very low power on {at}.",
                       "This is a shared unlicensed band, but devices must meet the FCC's Part 15 limits and a bare "
                       "HackRF isn't certified for that.")
    return Verdict(NO, f"No, not without a license on {at}.",
                   "Almost every frequency in the US needs a license for that exact service.")

