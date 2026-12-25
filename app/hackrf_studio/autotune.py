"""Auto tune: put the receiver right on a signal.

snap()      : find the signal nearest the tuned frequency and return its centre (the middle of
              its -6 dB edges, so an FM or AM channel lands on its carrier, not on a sideband peak).
strongest() : the centre of the strongest signal in the spectrum on screen.
Both work on a power spectrum in dB (FFT order already shifted: lowest frequency first).
Both take `lockouts`: (low, high) Hz ranges the user locked out (see lockout.py); a signal
whose peak falls in one is never picked.
"""
from __future__ import annotations

import numpy as np

DC_GUARD_HZ = 30e3          # the HackRF's own spike in the middle of the spectrum
MIN_SNR_DB = 8.0            # a "signal" must stand this far above the noise floor


def _freqs(n: int, center: float, rate: float) -> np.ndarray:
    return center + (np.arange(n) - n / 2) * (rate / n)


def _smooth(p: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return p
    lin = 10 ** (p / 10)
    return 10 * np.log10(np.convolve(lin, np.ones(k) / k, mode="same") + 1e-30)


def _prep(psd_db, center, rate):
    p = np.asarray(psd_db, dtype=np.float64)
    f = _freqs(p.size, center, rate)
    p = _smooth(p, max(1, p.size // 512))
    p = p.copy()
    dc = np.abs(f - center) < DC_GUARD_HZ
    if dc.any() and (~dc).any():
        p[dc] = np.median(p[~dc])
    edge = int(p.size * 0.05)                  # the anti-alias filter roll-off at both ends
    if edge:
        p[:edge] = p[-edge:] = np.median(p)
    return p, f


def _mask(p: np.ndarray, f: np.ndarray, lockouts, floor: float) -> np.ndarray:
    """Flatten the locked-out ranges to the noise floor."""
    if not lockouts:
        return p
    p = p.copy()
    for lo, hi in lockouts:
        p[(f >= lo) & (f <= hi)] = floor
    return p


def _centre(p: np.ndarray, f: np.ndarray, i: int) -> float:
    """Middle of the -6 dB edges around peak bin i."""
    lvl = p[i] - 6.0
    a = i
    while a > 0 and p[a - 1] >= lvl:
        a -= 1
    b = i
    while b < p.size - 1 and p[b + 1] >= lvl:
        b += 1
    return float((f[a] + f[b]) / 2)


def snap(psd_db, center: float, rate: float, tuned: float, search_hz: float = 100e3,
         lockouts=()) -> float | None:
    """Centre of the strongest signal within +/- search_hz of `tuned`, or None if nothing stands out."""
    p, f = _prep(psd_db, center, rate)
    floor = float(np.median(p))
    p = _mask(p, f, lockouts, floor)
    win = np.abs(f - tuned) <= search_hz
    if not win.any():
        return None
    idx = np.flatnonzero(win)
    i = int(idx[np.argmax(p[idx])])
    if p[i] - floor < MIN_SNR_DB:
        return None
    return _centre(p, f, i)


def strongest(psd_db, center: float, rate: float, avoid: float | None = None,
              avoid_hz: float = 0.0, lockouts=()) -> float | None:
    """Centre of the strongest signal on screen (optionally skipping the one at `avoid`)."""
    p, f = _prep(psd_db, center, rate)
    floor = float(np.median(p))
    p = _mask(p, f, lockouts, floor)
    if avoid is not None and avoid_hz > 0:
        p = p.copy()
        p[np.abs(f - avoid) <= avoid_hz] = floor
    i = int(np.argmax(p))
    if p[i] - floor < MIN_SNR_DB:
        return None
    return _centre(p, f, i)
