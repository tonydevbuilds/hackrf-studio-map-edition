"""Band survey: sweep 1 MHz to 6 GHz with hackrf_sweep and find what's on the air.

hackrf_sweep (part of the HackRF tools) retunes the radio thousands of times a
second and prints power levels as CSV. This module finds and runs it, keeps a
live / average / max-hold spectrum and picks out the strongest signals.
Receive only: the antenna power option of hackrf_sweep is never used.
"""
from __future__ import annotations

import math
import os
import shutil
import sys

import numpy as np

# Well-known allocations, for naming what the survey finds (US-centric, MHz)
BANDS = [
    (0.53, 1.71, "AM broadcast"), (1.8, 2.0, "160 m ham"), (2.3, 26.1, "Shortwave"),
    (3.5, 4.0, "80 m ham"), (7.0, 7.3, "40 m ham"), (14.0, 14.35, "20 m ham"), (26.965, 27.405, "CB radio"),
    (28.0, 29.7, "10 m ham"), (50.0, 54.0, "6 m ham"), (54.0, 88.0, "TV VHF-low / misc"),
    (88.0, 108.0, "FM broadcast"), (108.0, 118.0, "Aviation navigation (VOR/ILS)"),
    (118.0, 137.0, "Airband (AM voice)"), (137.0, 138.0, "Weather satellites"),
    (144.0, 148.0, "2 m ham"), (148.0, 156.0, "VHF land mobile"), (156.0, 162.0, "Marine VHF"),
    (161.975, 162.025, "AIS (ships)"), (162.4, 162.55, "NOAA weather radio"),
    (162.0, 174.0, "Federal / land mobile"), (174.0, 216.0, "TV VHF-high"),
    (216.0, 225.0, "1.25 m ham / misc"), (225.0, 400.0, "Military aviation"),
    (400.0, 406.1, "Radiosondes / satellites"), (406.0, 406.1, "Emergency beacons (EPIRB)"),
    (420.0, 450.0, "70 cm ham"), (450.0, 470.0, "UHF land mobile"),
    (462.5, 467.75, "FRS / GMRS"), (470.0, 608.0, "TV UHF"), (614.0, 698.0, "600 MHz cellular"),
    (698.0, 806.0, "700 MHz cellular / public safety"), (806.0, 824.0, "800 MHz public safety / trunked"),
    (824.0, 896.0, "Cellular 850"), (902.0, 928.0, "ISM 915 (LoRa, meters, sensors)"),
    (929.0, 932.0, "Paging"), (960.0, 1215.0, "Aviation (DME, transponders)"),
    (1089.0, 1091.0, "ADS-B 1090 MHz"), (1164.0, 1300.0, "GNSS L5/L2 / radar"),
    (1525.0, 1559.0, "Satellite (Inmarsat)"), (1559.0, 1610.0, "GPS L1 / GNSS"),
    (1616.0, 1626.5, "Iridium"), (1695.0, 1710.0, "Weather satellites (GOES/HRPT)"),
    (1710.0, 1780.0, "AWS cellular uplink"), (1850.0, 1995.0, "PCS cellular"),
    (2110.0, 2200.0, "AWS cellular downlink"), (2300.0, 2360.0, "WCS / satellite radio"),
    (2400.0, 2483.5, "Wi-Fi 2.4 GHz / Bluetooth / ISM"), (2496.0, 2690.0, "2.5 GHz cellular"),
    (2700.0, 3100.0, "Radar (airport / weather)"), (3300.0, 3550.0, "Radar / 5G"),
    (3550.0, 3700.0, "CBRS"), (3700.0, 3980.0, "C-band 5G"), (5150.0, 5895.0, "Wi-Fi 5 GHz"),
    (5650.0, 5925.0, "FPV video (5.8 GHz)"), (1010.0, 1360.0, "FPV video 1.2-1.3 GHz / GNSS"),
    (3300.0, 3500.0, "FPV video 3.3 GHz / radar"),
]


def band_name(hz: float) -> str:
    """The narrowest well-known allocation containing `hz`."""
    mhz = hz / 1e6
    best, width = "", 1e9
    for lo, hi, name in BANDS:
        if lo <= mhz <= hi and hi - lo < width:
            best, width = name, hi - lo
    return best


def guess_listen(hz: float) -> tuple[float, str]:
    """A sensible listening frequency and mode for a signal found near `hz`."""
    mhz = hz / 1e6
    if 87.9 <= mhz <= 108.0:                      # US FM channels end in an odd tenth
        return (round((mhz - 0.1) / 0.2) * 0.2 + 0.1) * 1e6, "WFM"
    if 0.53 <= mhz <= 1.71:
        return round(mhz * 100) / 100 * 1e6, "AM"
    if 108.0 <= mhz <= 137.0:
        return round(mhz / 0.025) * 0.025 * 1e6, "AM"
    if 26.965 <= mhz <= 27.405:
        return round(mhz / 0.01) * 0.01 * 1e6, "AM"
    if mhz < 30:
        return round(mhz * 1000) / 1000 * 1e6, "LSB" if mhz < 10 else "USB"
    return round(mhz / 0.0125) * 0.0125 * 1e6, "NFM"


def find_hackrf_sweep() -> str | None:
    exe = "hackrf_sweep.exe" if sys.platform == "win32" else "hackrf_sweep"
    here = []
    if getattr(sys, "frozen", False):
        here += [os.path.dirname(sys.executable), getattr(sys, "_MEIPASS", "")]
    here.append(os.path.dirname(os.path.abspath(__file__)))
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    here += [os.path.join(prefix, "Library", "bin"), os.path.join(prefix, "bin")]
    for d in here:
        p = os.path.join(d, exe)
        if d and os.path.isfile(p):
            return p
    return shutil.which(exe)


def stop_process(p) -> None:
    """Stop a running hackrf_sweep QProcess and free it.

    On Windows QProcess.terminate() only posts WM_CLOSE, which a console program with no
    window never sees, so waiting for it would freeze the window for seconds: kill it
    straight away there (Windows frees the HackRF when the process ends)."""
    try:
        p.readyReadStandardOutput.disconnect()
    except (RuntimeError, TypeError):
        pass
    if sys.platform == "win32":
        p.kill()
    else:
        p.terminate()
        if not p.waitForFinished(1500):
            p.kill()
    p.waitForFinished(2000)
    p.deleteLater()


def sweep_args(f_lo_mhz: int, f_hi_mhz: int, bin_hz: int, lna: int, vga: int, amp: bool,
               one_shot: bool) -> list[str]:
    """Command-line arguments for hackrf_sweep (never -p: no antenna power)."""
    lna = int(min(40, max(0, lna)) // 8 * 8)
    vga = int(min(62, max(0, vga)) // 2 * 2)
    args = ["-f", f"{int(f_lo_mhz)}:{int(f_hi_mhz)}", "-w", str(int(bin_hz)),
            "-l", str(lna), "-g", str(vga), "-a", "1" if amp else "0"]
    if one_shot:
        args.append("-1")
    return args


class SweepAccumulator:
    """Spectrum over the whole surveyed range, built from hackrf_sweep CSV lines."""

    def __init__(self, f_lo: float, f_hi: float, bin_hz: float):
        self.f_lo, self.f_hi, self.bin = float(f_lo), float(f_hi), float(bin_hz)
        self.n = max(1, int(math.ceil((self.f_hi - self.f_lo) / self.bin)))
        self.live = np.full(self.n, np.nan)
        self.avg = np.full(self.n, np.nan)
        self.peak = np.full(self.n, np.nan)
        self.hits = np.zeros(self.n, np.int32)
        self.sweeps = 0
        self._last_low = None
        self.lines = 0

    def freqs(self) -> np.ndarray:
        return self.f_lo + (np.arange(self.n) + 0.5) * self.bin

    def feed_line(self, line: str) -> bool:
        """Add one CSV line. Returns True when a sweep just finished."""
        parts = line.strip().split(",")
        if len(parts) < 7:
            return False
        try:
            lo = float(parts[2])
            width = float(parts[4])
            db = np.array([float(x) for x in parts[6:]])
        except ValueError:
            return False
        done = False
        if self._last_low is not None and lo <= self._last_low - 10e6:     # back to the start: a new sweep
            self.sweeps += 1
            done = True
        self._last_low = lo
        self.lines += 1
        f = lo + (np.arange(db.size) + 0.5) * width
        idx = np.floor((f - self.f_lo) / self.bin).astype(int)
        ok = (idx >= 0) & (idx < self.n) & np.isfinite(db)
        idx, db = idx[ok], db[ok]
        if idx.size == 0:
            return done
        self.live[idx] = db
        a = self.avg[idx]
        k = np.minimum(self.hits[idx], 9)              # running mean, then a 10-sweep average
        self.avg[idx] = np.where(np.isnan(a), db, (a * k + db) / (k + 1))
        p = self.peak[idx]
        self.peak[idx] = np.where(np.isnan(p), db, np.maximum(p, db))
        self.hits[idx] += 1
        return done

    def reset_peaks(self):
        self.peak[:] = self.avg

    def noise_floor(self) -> np.ndarray:
        """Local noise floor: a running low percentile of the average."""
        a = np.where(np.isnan(self.avg), np.nanmedian(self.avg) if np.isfinite(self.avg).any() else -100,
                     self.avg)
        w = max(5, min(401, self.n // 20 * 2 + 1))
        from scipy import ndimage
        return ndimage.percentile_filter(a, 20, size=w, mode="nearest")

    def peaks(self, min_above_db: float = 10.0, count: int = 40, use_max: bool = False) -> list[dict]:
        """Strongest signals: local maxima standing `min_above_db` over the noise floor."""
        if not np.isfinite(self.avg).any():
            return []
        src = self.peak if use_max else self.avg
        s = np.where(np.isnan(src), -200.0, src)
        floor = self.noise_floor()
        above = s - floor
        from scipy import ndimage
        # one peak per few bins: merge a signal that covers several bins
        span = max(3, int(round(150e3 / self.bin)) | 1)
        is_max = (s == ndimage.maximum_filter1d(s, span)) & (above >= min_above_db)
        idx = np.nonzero(is_max)[0]
        idx = idx[np.argsort(-above[idx])]
        f = self.freqs()
        out, taken = [], np.zeros(self.n, bool)
        for i in idx:
            if taken[i]:
                continue                               # part of a wider signal already listed
            # the signal's extent: bins around the peak within 6 dB of it
            lo = i
            while lo > 0 and s[lo - 1] > s[i] - 6:
                lo -= 1
            hi = i
            while hi < self.n - 1 and s[hi + 1] > s[i] - 6:
                hi += 1
            if taken[lo:hi + 1].any():
                taken[lo:hi + 1] = True
                continue
            taken[max(0, lo - 1):hi + 2] = True
            out.append({"freq": float(f[(lo + hi) // 2] if hi - lo > 4 else f[i]), "level": float(s[i]),
                        "above": float(above[i]), "width": float((hi - lo + 1) * self.bin),
                        "band": band_name(f[i])})
            if len(out) >= count:
                break
        return out


class SimSweep:
    """Fake hackrf_sweep output for the simulator."""

    SIGNALS = [  # MHz, width MHz, dB above floor
        (98.7, 0.2, 35), (100.1, 0.2, 40), (101.9, 0.2, 30), (104.3, 0.2, 33), (106.7, 0.2, 28),
        (121.5, 0.02, 12), (155.5, 0.02, 18), (162.55, 0.02, 25), (462.6, 0.02, 15),
        (739.0, 10.0, 22), (869.0, 10.0, 25), (1090.0, 1.0, 14), (1575.42, 2.0, 6),
        (1960.0, 15.0, 24), (5180.0, 20.0, 12),
    ]
    # drone-ish signals: MHz, width MHz, dB above floor, shape ("fm" peaky / "flat" OFDM), duty (0..1)
    SHAPED = [
        (5800.0, 12.0, 34, "fm", 1.0),        # analog FPV video, channel F4
        (1280.0, 10.0, 22, "fm", 1.0),        # analog FPV video, 1.3 GHz
        (5745.0, 20.0, 18, "flat", 1.0),      # digital video link (DJI-style), steady
        (2437.0, 20.0, 22, "flat", 0.35),     # Wi-Fi channel 6, bursty
        (2462.0, 20.0, 15, "flat", 0.25),     # Wi-Fi channel 11, bursty
    ]
    HOPPING = [(903.0, 927.0, 24), (2402.0, 2478.0, 20)]   # RC control links: narrow hops

    def __init__(self, f_lo_mhz: int, f_hi_mhz: int, bin_hz: int):
        self.f_lo, self.f_hi, self.bin = f_lo_mhz * 1e6, f_hi_mhz * 1e6, float(bin_hz)
        self.pos = self.f_lo
        self.rng = np.random.default_rng()

    def lines(self, max_lines: int = 200) -> list[str]:
        out = []
        for _ in range(max_lines):
            lo = self.pos
            hi = min(lo + 5e6, self.f_hi)
            n = max(1, int(round((hi - lo) / self.bin)))
            f = (lo + (np.arange(n) + 0.5) * self.bin) / 1e6
            db = -75 + 2 * self.rng.standard_normal(n) - 8 * (f / 6000.0)
            for c, w, a in self.SIGNALS:
                db = np.maximum(db, -75 + a - 12 * ((f - c) / max(w / 2, self.bin / 2e6)) ** 2
                                + self.rng.standard_normal(n))
            for c, w, a, shape, duty in self.SHAPED:
                if abs(c - (lo + hi) / 2e6) > w + 5 or (duty < 1 and self.rng.random() > duty):
                    continue
                if shape == "flat":
                    edge = np.clip(np.abs(f - c) - w / 2 + 0.6, 0, None)
                    lvl = -75 + a - 30 * edge + 0.7 * self.rng.standard_normal(n)
                else:
                    lvl = -75 + a - 12 * ((f - c) / (w / 2)) ** 2 + 4 * np.cos((f - c) * 2.3) \
                        + self.rng.standard_normal(n)
                db = np.maximum(db, lvl)
            for h_lo, h_hi, a in self.HOPPING:
                if h_lo < hi / 1e6 and h_hi > lo / 1e6:
                    for _k in range(int(self.rng.integers(0, 3))):
                        c = self.rng.uniform(max(h_lo, lo / 1e6), min(h_hi, hi / 1e6))
                        db = np.maximum(db, -75 + a - 40 * ((f - c) / 0.25) ** 2)
            out.append(f"2026-01-01, 00:00:00.000000, {int(lo)}, {int(hi)}, {self.bin:.2f}, 20, "
                       + ", ".join(f"{v:.2f}" for v in db))
            self.pos = hi if hi < self.f_hi else self.f_lo
        return out
