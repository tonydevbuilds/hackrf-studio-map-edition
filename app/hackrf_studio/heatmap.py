"""Signal strength heat map: log how strong one signal is at each place you go, then paint it
on the map as coloured squares (strongest = red).

The level comes from the live spectrum the app already computes (no extra radio work), so it
runs alongside listening, ADS-B, the scanner, anything. Each sample is tied to the latest GPS
fix; samples are averaged (in dB) per grid cell of `cell_m` metres. Pure logic, no Qt.
"""
from __future__ import annotations

import calendar
import csv
import io
import json
import math
import time

import numpy as np

EARTH_M_PER_DEG = 111_320.0


def band_power(psd_db: np.ndarray, center: float, fs: float, freq: float, bw: float) -> tuple[float, float] | None:
    """(power in the band in dB, noise floor of the whole spectrum per band width in dB) from one
    fft-shifted PSD row in dB, or None when `freq` isn't inside the spectrum."""
    p = np.asarray(psd_db, dtype=np.float64)
    n = p.size
    if n < 8 or fs <= 0:
        return None
    lo = (freq - bw / 2 - center) / fs * n + n / 2
    hi = (freq + bw / 2 - center) / fs * n + n / 2
    a, b = int(math.floor(lo)), int(math.ceil(hi))
    if b <= 0 or a >= n or (freq - center) ** 2 > (fs / 2) ** 2:
        return None
    a, b = max(0, a), min(n, max(b, a + 1))
    lin = 10 ** (p / 10)
    power = 10 * math.log10(float(lin[a:b].sum()) + 1e-30)
    noise = 10 * math.log10(float(np.median(lin)) * (b - a) + 1e-30)
    return power, noise


class HeatLogger:
    """Samples (lat, lon, dB) -> grid cells."""

    def __init__(self, freq: float, bw: float, cell_m: float = 15.0):
        self.freq, self.bw, self.cell_m = float(freq), float(bw), float(cell_m)
        self.samples: list[tuple[float, float, float, float, float]] = []   # t, lat, lon, level, above
        self._cells: dict[tuple[int, int], list[float]] = {}   # (iy, ix) -> [sum dB, count, max dB, sum above]
        self._lat0 = None
        self.version = 0

    # grid: metres north/east of the first sample, so cells are square everywhere
    def _key(self, lat: float, lon: float) -> tuple[int, int]:
        if self._lat0 is None:
            self._lat0 = lat
        dy = lat * EARTH_M_PER_DEG
        dx = lon * EARTH_M_PER_DEG * math.cos(math.radians(self._lat0))
        return int(math.floor(dy / self.cell_m)), int(math.floor(dx / self.cell_m))

    def _cell_bounds(self, key) -> tuple[float, float, float, float]:
        iy, ix = key
        k = EARTH_M_PER_DEG * math.cos(math.radians(self._lat0 or 0.0))
        lat0, lat1 = iy * self.cell_m / EARTH_M_PER_DEG, (iy + 1) * self.cell_m / EARTH_M_PER_DEG
        lon0, lon1 = ix * self.cell_m / k, (ix + 1) * self.cell_m / k
        return lat0, lon0, lat1, lon1

    def add(self, lat: float, lon: float, level_db: float, above_db: float = 0.0, t: float | None = None):
        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(level_db)):
            return
        t = time.time() if t is None else t
        self.samples.append((t, lat, lon, float(level_db), float(above_db)))
        c = self._cells.setdefault(self._key(lat, lon), [0.0, 0, -1e9, 0.0])
        c[0] += level_db
        c[1] += 1
        c[2] = max(c[2], level_db)
        c[3] += above_db
        self.version += 1

    def set_cell_size(self, cell_m: float):
        """Re-grid everything (the slider on the Map tab)."""
        self.cell_m = float(cell_m)
        self._cells.clear()
        self._lat0 = None
        old, self.samples = self.samples, []
        for t, lat, lon, lv, ab in old:
            self.add(lat, lon, lv, ab, t)

    def clear(self):
        self.samples.clear()
        self._cells.clear()
        self._lat0 = None
        self.version += 1

    def cells(self) -> list[dict]:
        out = []
        for key, (s, n, mx, sa) in self._cells.items():
            la0, lo0, la1, lo1 = self._cell_bounds(key)
            out.append({"b": [round(la0, 7), round(lo0, 7), round(la1, 7), round(lo1, 7)],
                        "db": round(s / n, 1), "max": round(mx, 1), "above": round(sa / n, 1), "n": n})
        return out

    def summary(self) -> dict:
        if not self.samples:
            return {"samples": 0, "cells": 0}
        lv = [s[3] for s in self.samples]
        best = max(self.samples, key=lambda s: s[3])
        return {"samples": len(self.samples), "cells": len(self._cells), "min": min(lv), "max": max(lv),
                "best_lat": best[1], "best_lon": best[2]}

    # ---- files --------------------------------------------------------------------
    def save_csv(self, path: str):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_utc", "latitude", "longitude", "level_db", "above_noise_db", "freq_mhz", "bw_khz"])
            for t, lat, lon, lv, ab in self.samples:
                w.writerow([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), f"{lat:.7f}", f"{lon:.7f}",
                            f"{lv:.1f}", f"{ab:.1f}", f"{self.freq / 1e6:.6f}", f"{self.bw / 1e3:g}"])

    def save_geojson(self, path: str):
        feats = []
        for c in self.cells():
            la0, lo0, la1, lo1 = c["b"]
            feats.append({"type": "Feature",
                          "geometry": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1],
                                                                          [lo0, la1], [lo0, la0]]]},
                          "properties": {"level_db": c["db"], "max_db": c["max"], "above_noise_db": c["above"],
                                         "samples": c["n"], "freq_mhz": self.freq / 1e6}})
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)

    @classmethod
    def load_csv(cls, path: str, cell_m: float = 15.0) -> HeatLogger:
        """Read a file save_csv wrote, also after Excel re-saved it (ANSI code page, semicolons,
        decimal commas, its own date format). Rows that can't be read are skipped."""
        with open(path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
        first = text.split("\n", 1)[0]
        delim = ";" if first.count(";") > first.count(",") else "\t" if "\t" in first else ","
        rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(io.StringIO(text, newline=""), delimiter=delim)]
        if not rows:
            raise ValueError("the file has no samples")

        def num(v) -> float:
            return float(str(v).replace(",", "."))

        def when(v) -> float | None:
            for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    return float(calendar.timegm(time.strptime(v, fmt)))
                except (TypeError, ValueError):
                    continue
            return None

        try:
            freq = num(rows[0].get("freq_mhz") or 0) * 1e6
            bw = num(rows[0].get("bw_khz") or 0) * 1e3
        except ValueError:
            freq = bw = 0.0
        h = cls(freq, bw, cell_m)
        for r in rows:
            try:
                lat, lon, lv = num(r["latitude"]), num(r["longitude"]), num(r["level_db"])
                ab = num(r.get("above_noise_db") or 0)
            except (KeyError, ValueError):
                continue
            h.add(lat, lon, lv, ab, when(r.get("time_utc", "")))
        if not h.samples:
            raise ValueError("no rows with latitude, longitude and level_db")
        return h
