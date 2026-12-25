"""Drone signal finder: sweep the bands drones use and guess what each signal is.

hackrf_sweep (see survey.py) sweeps 900 MHz, 1.2-1.3 GHz, 2.4 GHz, 3.3 GHz
and 5.8 GHz. Each signal it finds gets a best guess from its width, its shape
and whether it is on all the time or comes in bursts:

  analog FPV video   steady, several MHz wide, peaky (FM), on a known FPV channel
  digital video link steady, 10/20/40 MHz wide, flat-topped (OFDM): DJI O3/O4,
                     Walksnail, HDZero... These are encrypted or proprietary:
                     the app only shows them as signals and never decodes them.
  RC control link    narrow bursts that hop around 902-928 MHz or 2.4 GHz
                     (ExpressLRS, TBS Crossfire, FrSky...)
  Wi-Fi              bursty 20/40 MHz signals on Wi-Fi channels

These are guesses from the spectrum only. Receive only (hackrf_sweep never
gets the antenna-power option).
"""
from __future__ import annotations

import numpy as np

from .survey import SweepAccumulator, band_name, sweep_args

# (key, label, MHz from, MHz to)
FINDER_BANDS = [
    ("900", "900 MHz", 860, 1000),
    ("1200", "1.2-1.3 GHz", 1000, 1400),
    ("2400", "2.4 GHz", 2350, 2530),
    ("3300", "3.3 GHz", 3250, 3520),
    ("5800", "5.8 GHz", 5150, 5960),
]
BAND_BY_KEY = {k: (label, lo, hi) for k, label, lo, hi in FINDER_BANDS}

# Hopping control links live in these ISM bands (MHz)
CONTROL_BANDS = [(902.0, 928.0, "915 MHz"), (863.0, 870.0, "868 MHz"), (2400.0, 2483.5, "2.4 GHz")]

# Fallback FPV channel list (MHz) if the video module isn't available
_FALLBACK_FPV = {
    "A": (5865, 5845, 5825, 5805, 5785, 5765, 5745, 5725),
    "B": (5733, 5752, 5771, 5790, 5809, 5828, 5847, 5866),
    "E": (5705, 5685, 5665, 5645, 5885, 5905, 5925, 5945),
    "F": (5740, 5760, 5780, 5800, 5820, 5840, 5860, 5880),
    "R": (5658, 5695, 5732, 5769, 5806, 5843, 5880, 5917),
    "L": (5333, 5373, 5413, 5453, 5493, 5533, 5573, 5613),
    "1.2G": (1010, 1040, 1080, 1100, 1120, 1140, 1160, 1200, 1240, 1258, 1280, 1320, 1360),
    "900": (910, 980),
    "2.4G": (2370, 2390, 2410, 2414, 2430, 2432, 2450, 2468, 2470, 2490, 2510),
    "3.3G": (3310, 3320, 3330, 3345, 3350, 3355, 3370, 3380, 3390, 3395, 3405, 3410, 3420, 3430, 3445,
             3450, 3455, 3470, 3480, 3495),
}


def fpv_channel(hz: float, tol: float = 3e6) -> str | None:
    """'R1' style name of the FPV channel at `hz`, if any."""
    try:
        from . import fpv
        hit = fpv.find_channel(hz, tol)
        return str(hit[1]) if hit else None
    except ImportError:
        pass
    best, bd = None, tol
    for band, chans in _FALLBACK_FPV.items():
        for i, f in enumerate(chans):
            d = abs(f * 1e6 - hz)
            if d <= bd:
                best, bd = (f"{band}{i + 1}" if len(band) == 1 else f"{f} MHz ({band})"), d
    return best


def finder_args(band_keys: list[str], bin_hz: int, lna: int, vga: int, amp: bool) -> list[str]:
    """hackrf_sweep arguments for several ranges at once (lowest first, never -p)."""
    ranges = sorted(BAND_BY_KEY[k][1:] for k in band_keys)
    base = sweep_args(ranges[0][0], ranges[0][1], bin_hz, lna, vga, amp, False)
    i = base.index("-f")
    rest = base[:i] + base[i + 2:]
    args = []
    for lo, hi in ranges:
        args += ["-f", f"{int(lo)}:{int(hi)}"]
    return args + rest


def accumulator_for(band_keys: list[str], bin_hz: float) -> SweepAccumulator:
    lo = min(BAND_BY_KEY[k][1] for k in band_keys)
    hi = max(BAND_BY_KEY[k][2] for k in band_keys)
    return SweepAccumulator(lo * 1e6, hi * 1e6, bin_hz)


def band_of(hz: float) -> str | None:
    mhz = hz / 1e6
    for k, _label, lo, hi in FINDER_BANDS:
        if lo <= mhz < hi:
            return k
    return None


def _in_control_band(hz: float) -> bool:
    mhz = hz / 1e6
    return any(lo <= mhz <= hi for lo, hi, _ in CONTROL_BANDS)


def _wifi_channel(hz: float) -> bool:
    mhz = hz / 1e6
    if 2400 <= mhz <= 2495:
        return min(abs(mhz - (2407 + 5 * n)) for n in range(1, 14)) <= 2.5
    if 5150 <= mhz <= 5895:
        return min(abs(mhz - (5000 + 5 * n)) for n in range(36, 178, 4)) <= 2.5 or \
            min(abs(mhz - (5010 + 5 * n)) for n in range(36, 178, 8)) <= 2.5     # 40 MHz centres
    return False


def _other_service(hz: float) -> bool:
    """Inside a band where wide steady signals are usually not drones (cellular, TV, 5G...)."""
    name = band_name(hz).lower()
    return any(w in name for w in ("cellular", "tv ", "5g", "cbrs", "pcs", "aws", "paging"))


def _drone_video_band(hz: float) -> bool:
    """Where digital drone video links (DJI, Walksnail, HDZero) operate."""
    mhz = hz / 1e6
    return 2400 <= mhz <= 2483.5 or 5150 <= mhz <= 5895


def classify(freq: float, width: float, above: float, steady_db: float, flat_db: float) -> tuple[str, str]:
    """Best guess for one signal -> (kind, text). kind: analog / digital / control / wifi / other.

    width     6 dB width (Hz) on the max-hold spectrum
    above     dB over the noise floor (max hold)
    steady_db how much lower the average is than the max hold (0 = always on, big = bursts)
    flat_db   spread (dB) of the average across the middle of the signal (small = flat top)
    """
    ch = fpv_channel(freq)
    steady = steady_db <= 6.0
    if width >= 2.5e6 and steady and ch and flat_db > 2.0:
        return "analog", f"Analog FPV video, channel {ch}: you can watch it"
    if width >= 7e6 and flat_db <= 2.5:
        if not _drone_video_band(freq):
            name = band_name(freq) or "wideband signal"
            return "other", f"{name} (wide digital signal, {'steady' if steady else 'bursts'})"
        if steady:
            busy = " (or a very busy Wi-Fi network)" if _wifi_channel(freq) else ""
            return "digital", ("Digital video link (DJI O3/O4, Walksnail, HDZero, ...)" + busy +
                               ". Encrypted or proprietary: shown as a signal only")
        if _wifi_channel(freq):
            return "wifi", "Wi-Fi (a router, or a drone's Wi-Fi link)"
        return "digital", "Bursty wideband data link (digital video or Wi-Fi-style link)"
    if width >= 2.5e6 and steady and band_of(freq) and flat_db > 2.0 and not _other_service(freq):
        return "analog", "Wide steady carrier, probably analog video off the standard channels: try watching it"
    if width < 2e6 and _in_control_band(freq) and not steady:
        return "control", "RC control or telemetry link hopping (ExpressLRS, Crossfire, FrSky, ...)"
    if width >= 7e6 and _wifi_channel(freq) and not steady:
        return "wifi", "Wi-Fi"
    name = band_name(freq) or "Unknown"
    shape = "steady" if steady else "bursts"
    return "other", f"{name} ({'wide' if width >= 2e6 else 'narrow'}, {shape})"


KIND_RANK = {"analog": 0, "digital": 1, "control": 2, "wifi": 3, "other": 4}


def _wide_regions(acc: SweepAccumulator, floor: np.ndarray, min_above_db: float) -> list[tuple[int, int]]:
    """Bin ranges where the (1 MHz smoothed) average stands over the floor: wide, mostly-on signals."""
    from scipy import ndimage
    avg = np.where(np.isnan(acc.avg), floor, acc.avg)
    k = max(1, int(round(1e6 / acc.bin)))
    sm = 10 * np.log10(ndimage.uniform_filter1d(10 ** (avg / 10), k, mode="nearest"))
    on = (sm - floor) >= min_above_db
    out, i, n = [], 0, acc.n
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and on[j + 1]:
            j += 1
        if (j - i + 1) * acc.bin >= 2.5e6:
            out.append((i, j + 1))
        i = j + 1
    return out


def analyze(acc: SweepAccumulator, band_keys: list[str], min_above_db: float = 8.0,
            count: int = 80) -> tuple[list[dict], dict]:
    """Signals with guesses (strongest first), and a per-band summary
    {key: {"above", "freq", "text", "kind", "hops"}}."""
    summary = {k: {"above": 0.0, "freq": None, "text": "", "kind": "", "hops": 0} for k in band_keys}
    if not np.isfinite(acc.avg).any():
        return [], summary
    floor = acc.noise_floor()
    f = acc.freqs()
    avg = np.where(np.isnan(acc.avg), floor, acc.avg)
    mx = np.where(np.isnan(acc.peak), floor, acc.peak)
    rows = []
    taken = np.zeros(acc.n, bool)

    def add(freq, width, lo, hi):
        k = band_of(freq)
        if k not in summary:
            return
        above = float(np.max(mx[lo:hi] - floor[lo:hi]))
        steady_db = float(np.max(mx[lo:hi]) - np.max(avg[lo:hi]))
        w = hi - lo
        core = avg[lo + int(0.2 * w):hi - int(0.2 * w)] if w >= 5 else avg[lo:hi]
        flat_db = float(np.std(core)) if core.size >= 3 else 99.0
        kind, text = classify(freq, width, above, steady_db, flat_db)
        i = int(np.clip(np.searchsorted(f, freq), 0, acc.n - 1))
        rows.append({"freq": float(freq), "level": float(np.max(mx[lo:hi])), "above": above, "width": float(width),
                     "band": band_name(freq), "band_key": k, "kind": kind, "guess": text,
                     "steady_db": round(steady_db, 1), "flat_db": round(flat_db, 1),
                     "avg_above": float(avg[i] - floor[i])})

    # 1) wide signals that are on most of the time (video links, Wi-Fi, cellular)
    for lo, hi in _wide_regions(acc, floor, 6.0):
        lin = 10 ** ((avg[lo:hi] - floor[lo:hi]) / 10)
        centre = float(np.sum(f[lo:hi] * lin) / np.sum(lin))
        taken[max(0, lo - 2):hi + 2] = True
        add(centre, (hi - lo) * acc.bin, lo, hi)
    # 2) everything else from the max-hold spectrum (narrow carriers, hopping bursts)
    for p in acc.peaks(min_above_db=min_above_db, count=count, use_max=True):
        i = int(np.clip(np.searchsorted(f, p["freq"]), 0, acc.n - 1))
        if taken[i]:
            continue
        half = max(1, int(p["width"] / acc.bin / 2))
        add(p["freq"], p["width"], max(0, i - half), min(acc.n, i + half + 1))

    rows.sort(key=lambda r: -r["above"])
    for r in rows:
        s = summary[r["band_key"]]
        if r["kind"] == "control":
            s["hops"] += 1
        better = (not s["kind"] or KIND_RANK[r["kind"]] < KIND_RANK[s["kind"]]
                  or (r["kind"] == s["kind"] and r["above"] > s["above"]))
        if r["kind"] != "other" and better:
            s.update(freq=r["freq"], text=r["guess"], kind=r["kind"])
        s["above"] = max(s["above"], r["above"])
        if not s["kind"] and s["freq"] is None:
            s.update(freq=r["freq"], text=r["guess"])
    for s in summary.values():
        if s["hops"] >= 4 and s["kind"] in ("control", ""):
            s["text"] = f"Frequency hopping on {s['hops']} frequencies: RC control link (ExpressLRS, Crossfire, ...)?"
    return rows, summary


class SimFinderSweep:
    """Fake hackrf_sweep output over several ranges for the simulator (drone signals included)."""

    def __init__(self, band_keys: list[str], bin_hz: float):
        from .survey import SimSweep
        self.parts = [SimSweep(BAND_BY_KEY[k][1], BAND_BY_KEY[k][2], int(bin_hz))
                      for k in sorted(band_keys, key=lambda k: BAND_BY_KEY[k][1])]
        self.i = 0

    def lines(self, max_lines: int = 200) -> list[str]:
        out = []
        while len(out) < max_lines:
            sim = self.parts[self.i]
            n_left = int(np.ceil((sim.f_hi - sim.pos) / 5e6))
            take = min(max_lines - len(out), max(1, n_left))
            out += sim.lines(take)
            if sim.pos == sim.f_lo:                   # this range wrapped: next one
                self.i = (self.i + 1) % len(self.parts)
        return out
