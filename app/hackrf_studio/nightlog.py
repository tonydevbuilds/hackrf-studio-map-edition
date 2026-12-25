"""The overnight log: remembers what every receiver hears until morning, then sums it up.

Everything goes to log.csv as it comes in, and the summary is rewritten every few minutes, so
a power cut loses next to nothing.  No Qt in here; app_extras.py feeds it.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import html
import os
import time
from dataclasses import dataclass

import numpy as np

# kind -> (one, many), in the order of the summary
KINDS = {
    "alert": ("alert", "alerts"), "aircraft": ("aircraft", "aircraft"), "ship": ("ship", "ships"),
    "drone": ("drone", "drones"), "balloon": ("weather balloon", "weather balloons"),
    "acars": ("ACARS aircraft", "ACARS aircraft"), "mesh": ("Meshtastic node", "Meshtastic nodes"),
    "aprs": ("APRS station", "APRS stations"), "sensor": ("sensor", "sensors"),
    "scan": ("busy scanner channel", "busy scanner channels"), "decoded": ("decoded message", "decoded messages"),
    "signal": ("strong signal", "strong signals"), "problem": ("problem", "problems"),
}
SHOWN = 12                                  # lines per kind in the summary
STEP_HZ = 25e3                              # signals closer than this are the same one


@dataclass
class Heard:
    name: str
    detail: str
    first: float
    last: float
    count: int = 1


def _clock(t: float) -> str:
    return dt.datetime.fromtimestamp(t).strftime("%I:%M %p").lstrip("0")


def next_time(hour: int, minute: int, now: float | None = None) -> float:
    """When the clock next shows hour:minute (local time)."""
    n = dt.datetime.fromtimestamp(time.time() if now is None else now)
    t = n.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (t if t > n else t + dt.timedelta(days=1)).timestamp()


class Rotation:
    """Takes turns between jobs, each for `minutes`; one job runs all night."""

    def __init__(self, jobs: list[str], minutes: float, start: float):
        self.jobs, self.each, self.start = list(jobs), max(60.0, minutes * 60.0), start

    def current(self, now: float) -> str | None:
        return self.jobs[int(max(0.0, now - self.start) // self.each) % len(self.jobs)] if self.jobs else None


class NightLog:
    SAVE_S = 300.0

    def __init__(self, folder: str, until: float, now: float | None = None):
        self.started = self.now = time.time() if now is None else now
        self.until = until
        self.folder = os.path.join(folder, dt.datetime.fromtimestamp(self.started).strftime("%Y-%m-%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.heard: dict[str, dict[str, Heard]] = {k: {} for k in KINDS}
        self.hours: dict[str, collections.Counter] = {k: collections.Counter() for k in KINDS}
        self._file = open(os.path.join(self.folder, "log.csv"), "w", newline="", encoding="utf-8-sig")  # noqa: SIM115
        self._csv = csv.writer(self._file)
        self._csv.writerow(["Time", "Kind", "Name", "Details"])
        self._saved = self.started
        self._above: dict[int, int] = {}

    # ---- what was heard ------------------------------------------------------------------
    def seen(self, kind: str, key, name: str, detail: str = "", t: float | None = None, again: bool = False) -> None:
        """Something identified by `key`. The log gets its first time, or every time with `again`."""
        t = time.time() if t is None else t
        if t < self.started:                # on the list from before the log began
            return
        h = self.heard[kind].get(key)
        if h is None:
            self.heard[kind][key] = Heard(name, detail, t, t)
            self.hours[kind][dt.datetime.fromtimestamp(t).hour] += 1
        else:
            h.count += t > h.last
            h.last, h.name, h.detail = max(h.last, t), name or h.name, detail or h.detail
        if h is None or again:
            self._csv.writerow([dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S"), KINDS[kind][0],
                                *(_plain(x) for x in (name, detail))])

    def spectrum(self, psd_db: np.ndarray, center: float, rate: float, t: float | None = None) -> None:
        """Strong signals on screen. Call about once a second; it has to last for two calls in a row,
        and the radio's own spike in the middle and the filter edges don't count."""
        p = np.asarray(psd_db, np.float32)
        n = p.size
        if n < 256:
            return
        f = center + (np.arange(n) - n // 2) * rate / n
        ok = (np.abs(f - center) > max(20e3, 3 * rate / n)) & (np.abs(f - center) < 0.42 * rate)
        up = np.flatnonzero(ok & (p > np.median(p) + 20.0))
        best: dict[int, int] = {}
        for i in up:
            s = round(f[i] / STEP_HZ)
            if s not in best or p[i] > p[best[s]]:
                best[s] = i
        # a wide signal covers many steps: keep only the tops
        tops = {s: i for s, i in best.items() if all(p[i] >= p[best[s + d]] for d in range(-4, 5) if s + d in best)}
        now = {}
        for s, i in tops.items():
            old = next((o for o in (s, s - 1, s + 1) if o in self._above), None)
            s = s if old is None else old
            now[s] = i
            if old is not None:
                self.seen("signal", s, f"{s * STEP_HZ / 1e6:.3f} MHz", f"{p[i] - np.median(p):.0f} dB above the noise", t)
        self._above = now

    # ---- summary -----------------------------------------------------------------------
    def _top(self, kind: str) -> list[Heard]:
        hs = list(self.heard[kind].values())
        if kind in ("alert", "problem"):
            return sorted(hs, key=lambda h: h.first)
        return sorted(hs, key=lambda h: (-h.count, h.first))

    def headline(self) -> str:
        parts = [f"{len(v)} {KINDS[k][len(v) != 1]}" for k, v in self.heard.items() if v]
        if not parts:
            return "Nothing was heard."
        return "Heard " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."

    def sections(self) -> list[tuple[str, list[str]]]:
        """(title, lines) for each kind that has something."""
        out = []
        for k, v in self.heard.items():
            if not v:
                continue
            title = f"{KINDS[k][1][0].upper()}{KINDS[k][1][1:]}: {len(v)}"
            if len(v) >= 5:
                hour, n = self.hours[k].most_common(1)[0]
                title += f" (busiest hour from {hour % 12 or 12} {'AM' if hour < 12 else 'PM'}, {n} new)"
            lines = []
            for h in self._top(k)[:SHOWN]:
                when = _clock(h.first) + (f" to {_clock(h.last)}" if _clock(h.last) != _clock(h.first) else "")
                lines.append(h.name + (f": {h.detail}" if h.detail else "") + f" ({when})")
            if len(v) > SHOWN:
                lines.append(f"and {len(v) - SHOWN} more in log.csv")
            out.append((title, lines))
        return out

    def html(self) -> str:
        e = html.escape
        day = dt.datetime.fromtimestamp(self.started).strftime("%A, %B %d, %Y")
        body = "".join(f"<h3>{e(t)}</h3><ul>" + "".join(f"<li>{e(x)}</li>" for x in lines) + "</ul>"
                       for t, lines in self.sections())
        return (f"<h2>Overnight log, {e(day)}</h2><p>{_clock(self.started)} to {_clock(self.now)}. "
                f"<b>{e(self.headline())}</b></p>{body}")

    def save(self) -> None:
        self._file.flush()
        path = os.path.join(self.folder, "summary.html")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write('<!DOCTYPE html><meta charset="utf-8"><title>Overnight log</title>'
                    '<body style="font-family:sans-serif;max-width:50em;margin:2em auto">' + self.html())
        os.replace(path + ".tmp", path)

    def tick(self, now: float | None = None) -> bool:
        """Saves now and then. True once the end time has come."""
        self.now = time.time() if now is None else now
        if self.now - self._saved >= self.SAVE_S:
            self._saved = self.now
            self.save()
        return self.now >= self.until

    def close(self) -> None:
        if not self._file.closed:
            self.now = max(self.now, min(time.time(), self.until))
            self.save()
            self._file.close()


def _plain(text: str) -> str:
    """Text from the air, safe to open in Excel: never a formula, always one line."""
    s = " ".join(str(text).split())
    return "'" + s if s[:1] in ("=", "+", "-", "@") else s


def keep_awake(on: bool) -> None:
    """Windows: don't let the PC go to sleep while the log runs (the screen still may)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
