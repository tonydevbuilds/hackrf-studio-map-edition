"""Frequency scanner.

Runs on the radio thread (the engine calls `step()` after every block), so it
knows exactly when a retune took effect. Channels that fit in the receiver's
bandwidth are checked together from one spectrum, so a whole service such as
FRS or marine VHF is watched at once without retuning. When a channel is
busy the scanner tunes the listening channel to it, stays while it is
active, then waits `hang_s` seconds and moves on.
"""
from __future__ import annotations

import collections
import csv
import datetime as _dt
import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np

from .dsp import MODES, psd_db


@dataclass
class Channel:
    freq: float          # Hz
    mode: str
    bw: float
    name: str


@dataclass
class Window:
    center: float
    channels: list[Channel]


def plan_windows(channels: list[Channel], fs: float) -> list[Window]:
    """Group channels into receiver tunings that keep each channel clear of the
    band edges and of the HackRF's centre (DC) spike."""
    half = 0.4 * fs
    todo = sorted(channels, key=lambda c: c.freq)
    out: list[Window] = []
    while todo:
        first = todo[0]
        guard = first.bw / 2 + 60e3
        # put the lowest channel near the low edge so the window covers as much as possible
        center = first.freq + half - first.bw / 2
        if center - first.freq < guard:            # very narrow receiver: just offset it
            center = first.freq + guard
        inside, rest = [], []
        for c in todo:
            d = c.freq - center
            if -half + c.bw / 2 <= d <= half - c.bw / 2 and abs(d) >= c.bw / 2 + 60e3:
                inside.append(c)
            else:
                rest.append(c)
        if not inside:                             # can't happen often; take the channel alone
            inside, rest = [first], todo[1:]
            center = first.freq - guard
        out.append(Window(center, inside))
        todo = rest
    return out


class Scanner:
    SETTLE_BLOCKS = 2                              # blocks thrown away after a retune

    def __init__(self, channels: list[Channel], label: str = "", threshold_db: float = 10.0,
                 hang_s: float = 2.0):
        self.channels = channels
        self.label = label
        self.threshold_db = threshold_db
        self.hang_s = hang_s
        self.lockout: set[float] = set()
        self.hold = False                          # stay on the current channel
        self.skip = False                          # leave the current channel now ...
        self.skip_s = 10.0                         # ... and ignore it this long
        self._skipped: dict[float, float] = {}

        self.state = "starting"                    # scanning / listening
        self.windows: list[Window] = []
        self.wi = 0
        self.settle = 0
        self.fs = 0.0
        self.current: Channel | None = None
        self.snr = 0.0
        self.last_active = 0.0
        self.sweeps = 0
        self.hits: collections.deque = collections.deque(maxlen=500)
        self._new_hits: list[dict] = []
        self._hit: dict | None = None
        self._hit_start = 0.0
        self._resume_index = 0
        self.lock = threading.Lock()

    # ---- GUI side -------------------------------------------------------------
    def take_new_hits(self) -> list[dict]:
        with self.lock:
            out, self._new_hits = self._new_hits, []
        return out

    def hit_open(self, hit: dict) -> bool:
        """Is the scanner still on this hit (its duration still growing)?"""
        return hit is self._hit

    def status(self) -> dict:
        w = self.windows[self.wi] if self.windows and self.wi < len(self.windows) else None
        return {"state": self.state, "current": self.current, "snr": self.snr,
                "windows": len(self.windows), "window": self.wi, "sweeps": self.sweeps,
                "center": w.center if w else None}

    # ---- radio thread ---------------------------------------------------------
    def _nfft(self, fs: float) -> int:
        return int(min(8192, max(512, 2 ** math.ceil(math.log2(fs / 3000.0)))))

    def _levels(self, iq: np.ndarray, fs: float, center: float, chans: list[Channel]) -> list[float]:
        """Level of each channel over the noise floor (dB). A channel that is only the
        edge of a stronger signal next to it counts as quiet."""
        nfft = self._nfft(fs)
        p = psd_db(iq, nfft)
        if p is None:
            return []
        floor = float(np.median(p))
        lin = 10 ** (p / 10)
        df = fs / nfft

        def level(f: float, bw: float) -> float:
            k = (f - center) / df + nfft / 2
            w = max(0.5, 0.3 * bw / df)
            lo, hi = int(max(0, math.floor(k - w))), int(min(nfft, math.floor(k + w) + 1))
            if hi <= lo:
                return -99.0
            return 10 * math.log10(float(np.mean(lin[lo:hi])) + 1e-30) - floor

        out = []
        for c in chans:
            lv = level(c.freq, c.bw)
            if lv > 0:
                side = max(level(c.freq - c.bw, c.bw), level(c.freq + c.bw, c.bw))
                if side > lv + 3:
                    lv = min(lv, 0.0)          # just the skirt of the stronger neighbour
            out.append(lv)
        return out

    def _retune(self, engine, src, center: float):
        src.set_center_freq(center)
        engine._retune_demod()
        self.settle = self.SETTLE_BLOCKS

    def _listen(self, engine, src, c: Channel, snr: float):
        engine.listen_freq = c.freq
        if engine.mode != c.mode or engine.bandwidth != c.bw:
            engine.mode, engine.bandwidth = c.mode, c.bw
            engine._new_demod()
        else:
            engine._retune_demod()
        self.current, self.snr = c, snr
        self.state = "listening"
        self.last_active = self._hit_start = time.monotonic()
        hit = {"time": time.time(), "freq": c.freq, "name": c.name, "mode": c.mode,
               "snr": round(snr, 1), "duration": 0.0}
        self._hit = hit
        with self.lock:
            self.hits.append(hit)
            self._new_hits.append(hit)

    def _next_window(self, engine, src):
        self.wi += 1
        if self.wi >= len(self.windows):
            self.wi = 0
            self.sweeps += 1
        if len(self.windows) > 1:
            self._retune(engine, src, self.windows[self.wi].center)
        self.state = "scanning"

    def step(self, engine, src, iq: np.ndarray) -> None:
        fs = src.sample_rate
        if fs != self.fs or self.state == "starting":
            self.fs = fs
            self.windows = plan_windows(self.channels, fs)
            self.wi = 0
            self.state = "scanning"
            if self.windows:
                self._retune(engine, src, self.windows[0].center)
            return
        if not self.windows:
            return
        if self.settle > 0:
            self.settle -= 1
            return
        win = self.windows[self.wi]
        if self.state == "listening":
            c = self.current
            snr = self._levels(iq, fs, src.center_freq, [c])
            now = time.monotonic()
            if snr:
                self.snr = snr[0]
                if snr[0] > self.threshold_db - 4.0:
                    self.last_active = now
            if self._hit is not None:
                self._hit["duration"] = round(self.last_active - self._hit_start, 1)
            done = self.skip or (not self.hold and now - self.last_active > self.hang_s)
            if self.skip:
                self.skip = False
                self._skipped[c.freq] = now + self.skip_s
            if done:
                self.current = None
                self._hit = None
                # finish this window's other channels before moving on
                self.state = "scanning"
                self._resume_index = win.channels.index(c) + 1 if c in win.channels else 0
            return
        now = time.monotonic()
        start, self._resume_index = self._resume_index, 0
        chans = [c for k, c in enumerate(win.channels) if k >= start and c.freq not in self.lockout
                 and self._skipped.get(c.freq, 0) < now]
        if chans:
            levels = self._levels(iq, fs, src.center_freq, chans)
            busy = [(lv, i) for i, lv in enumerate(levels) if lv > self.threshold_db]
            if busy:
                lv, i = max(busy)                  # the strongest busy channel
                self._listen(engine, src, chans[i], lv)
                return
        self._next_window(engine, src)


def channels_from_presets(presets, default_bw: dict | None = None) -> list[Channel]:
    """Scanner channels from catalog presets (ranges expand to every step)."""
    out = []
    for p in presets:
        if p.mode not in MODES:
            continue
        bw = p.bw or (default_bw or {}).get(p.mode) or MODES[p.mode][1]
        if p.is_range:
            name = p.name.split(" (")[0]
            for f in p.channels():
                out.append(Channel(f, p.mode, bw, name))
        else:
            out.append(Channel(p.freq, p.mode, bw, p.name))
    # drop duplicates (the same frequency listed twice)
    seen, uniq = set(), []
    for c in out:
        key = round(c.freq)
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


# ---------------------------------------------------------------------------
# scheduled scanning
# ---------------------------------------------------------------------------
def _hm(text: str) -> tuple[int, int]:
    """(hour, minute) from "HH:MM"; ValueError if it isn't a time of day."""
    h, m = (int(x) for x in str(text).strip().split(":")[:2])
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(f"not a time of day: {text!r}")
    return h, m


@dataclass
class ScanWindow:
    """One scheduled scan of a frequency-list group: from `start` to `end` (24-hour "HH:MM",
    local time) every day, or only on `date` ("YYYY-MM-DD"). An end at or before the start
    runs past midnight (22:00 to 06:00 is overnight; 00:00 to 00:00 is the whole day)."""
    start: str = "22:00"
    end: str = "06:00"
    group: str = ""
    date: str = ""                 # "" = every day
    enabled: bool = True

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "ScanWindow":
        w = cls(start=str(d.get("start", "22:00")), end=str(d.get("end", "06:00")),
                group=str(d.get("group", "") or ""), date=str(d.get("date", "") or ""),
                enabled=bool(d.get("enabled", True)))
        _hm(w.start), _hm(w.end)
        if w.date:
            _dt.date.fromisoformat(w.date)
        return w

    def runs(self, around: _dt.datetime, days: int = 8) -> list[tuple[_dt.datetime, _dt.datetime]]:
        """(start, end) of every run that could cover `around` or start within `days` after it."""
        sh, sm = _hm(self.start)
        eh, em = _hm(self.end)
        if self.date:
            dates = [_dt.date.fromisoformat(self.date)]
        else:
            dates = [around.date() + _dt.timedelta(days=k) for k in range(-1, days + 1)]
        out = []
        for d in dates:
            s = _dt.datetime.combine(d, _dt.time(sh, sm))
            e = _dt.datetime.combine(d, _dt.time(eh, em))
            if e <= s:
                e += _dt.timedelta(days=1)
            out.append((s, e))
        return out

    def when_text(self) -> str:
        day = "Every day" if not self.date else _dt.date.fromisoformat(self.date).strftime("%a %d %b %Y")
        return f"{day}, {self.start}–{self.end}"


class Run(NamedTuple):
    """One run of a window: the scan that should be going between `start` and `end`."""
    window: ScanWindow
    start: _dt.datetime
    end: _dt.datetime


class ScanSchedule:
    """When the scheduled scans run. Plain Python (no Qt) so it is easy to test: the Scanner tab
    asks `active(now)` every few seconds and starts or stops the scanner when the answer changes.

    Where windows overlap, the one that started last wins; when it ends the other carries on."""

    def __init__(self, windows=(), enabled: bool = True):
        self.windows: list[ScanWindow] = list(windows)
        self.enabled = enabled

    def _live(self) -> list[ScanWindow]:
        return [w for w in self.windows if w.enabled and w.group] if self.enabled else []

    def active(self, now: _dt.datetime) -> Run | None:
        """The run that should be scanning at `now`, or None."""
        best: Run | None = None
        for w in self._live():
            for s, e in w.runs(now, days=0):
                if s <= now < e and (best is None or s > best.start):
                    best = Run(w, s, e)
        return best

    def next_event(self, now: _dt.datetime) -> tuple[_dt.datetime, str, Run] | None:
        """The next moment the scanner should start ("start", the run that begins) or stop
        ("stop", the run that ends), within the next week; None if nothing is planned."""
        cur = self.active(now)
        times = sorted({t for w in self._live() for s, e in w.runs(now) for t in (s, e) if t > now})
        for t in times:
            a = self.active(t)
            if a != cur:
                return (t, "start", a) if a is not None else (t, "stop", cur)
        return None

    def next_start(self, now: _dt.datetime) -> Run | None:
        """The next run that begins after `now` (not one already going, nor one carrying on
        after an overlapping window ends)."""
        t = now
        for _ in range(8 * max(1, len(self.windows)) + 4):
            ev = self.next_event(t)
            if ev is None:
                return None
            t, kind, run = ev
            if kind == "start" and run.start == t:
                return run
        return None

    def to_json(self) -> str:
        return json.dumps({"enabled": self.enabled, "windows": [w.to_json() for w in self.windows]})

    @classmethod
    def from_json(cls, text) -> "ScanSchedule":
        try:
            d = json.loads(text) if text else {}
        except (TypeError, ValueError):
            d = {}
        out = []
        for x in d.get("windows", []) if isinstance(d, dict) else []:
            try:
                out.append(ScanWindow.from_json(x))
            except (AttributeError, TypeError, ValueError):
                continue                      # a hand-edited or broken entry: drop it
        return cls(out, enabled=bool(d.get("enabled", True)) if isinstance(d, dict) else True)


def when_text(t: _dt.datetime, now: _dt.datetime) -> str:
    """"today 22:00", "tomorrow 06:00" or "Thu 31 Dec 22:00"."""
    days = (t.date() - now.date()).days
    day = "today" if days == 0 else "tomorrow" if days == 1 else t.strftime("%a %d %b")
    return f"{day} {t:%H:%M}"


LOG_HEADER = ["Time", "MHz", "Channel", "Mode", "Strength (dB)", "Seconds"]


def log_path(folder: str, day: _dt.date) -> str:
    """The daily scanner log: <folder>/scan-YYYY-MM-DD.csv."""
    return os.path.join(folder, f"scan-{day:%Y-%m-%d}.csv")


def append_log(folder: str, rows: list[dict]) -> list[str]:
    """Append rows to the daily logs and return the files written. A row is a hit
    ({"time", "freq", "name", "mode", "snr", "duration"}) or a schedule note ({"time", "note"});
    each goes into the file of the day it happened, which gets the column names when new."""
    by_day: dict[str, list] = {}
    for r in rows:
        t = _dt.datetime.fromtimestamp(float(r["time"]))
        stamp = t.strftime("%Y-%m-%d %H:%M:%S")
        if "note" in r:
            line = [stamp, "", r["note"], "schedule", "", ""]
        else:
            line = [stamp, f"{r['freq'] / 1e6:.4f}", r.get("name", ""), r.get("mode", ""),
                    f"{float(r.get('snr', 0.0)):.0f}", f"{float(r.get('duration', 0.0)):.0f}"]
        by_day.setdefault(log_path(folder, t.date()), []).append(line)
    if by_day:
        os.makedirs(folder, exist_ok=True)
    for path, lines in by_day.items():
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(LOG_HEADER)
            w.writerows(lines)
    return list(by_day)
