"""Activity monitors: they report only THAT something transmitted - when, on which
frequency, for how long and how strong - and never what it said.  Receive only.

* PTC: Positive Train Control radios (ITCM, 220-222 MHz): bursts per 25 kHz slot.
* Toll: toll-tag readers and tags (E-ZPass and others, 902-928 MHz): bursts per
  250 kHz slice.  Tag IDs are never demodulated, stored or shown.
* Fobs: car/garage key fobs at 315 and 433.92 MHz, shown only as "fob pressed"
  with time, frequency and signal strength.  The bit pattern / rolling code is
  never demodulated, kept, logged or shown, and nothing is captured for replay.

How: the IQ block is cut into short Hann-windowed FFT frames and only the power
per bin is kept (|FFT|^2 - phase and samples are thrown away at once; the only
IQ held between blocks is the less-than-one-frame remainder).  Each bin keeps
its own noise floor; a channel is active in a frame when its strongest bin is
DETECT_DB above its floor and it is the local maximum among its neighbours (so
one strong signal's splatter isn't counted in the next slots).  Active frames
close together form a burst; bursts close together on the same channel are
merged into one reported event (a toll reader polling, a fob repeating its
frame) with a burst count.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
from scipy import fft as sfft

from .rxqueue import QueuedReceiver

__all__ = ["ActivityMonitor", "ActivityTracker", "KINDS", "plan_tuning", "channels_for", "sim_burst",
           "EVENT_KEYS"]

DETECT_DB = 13.0

# kind -> settings.  bin_hz: target FFT bin width; end_gap_s: silence that ends a burst;
# coalesce_s: bursts on one channel this close are one event; min_s/max_s: burst length limits
KINDS = {
    "ptc": {"title": "PTC (ITCM 220-222 MHz)", "label": "PTC burst", "lo": 220.0e6, "hi": 222.0e6,
            "centre": 221.0e6, "fs": 4e6, "bin_hz": 8e3, "end_gap_s": 0.02, "coalesce_s": 0.5,
            "min_s": 0.0005, "max_s": 10.0},
    "toll": {"title": "Toll tags (902-928 MHz)", "label": "Toll reader/tag activity", "lo": 902.0e6, "hi": 928.0e6,
             "centre": 914.0e6, "fs": 10e6, "bin_hz": 150e3, "end_gap_s": 0.002, "coalesce_s": 1.0,
             "min_s": 0.000015, "max_s": 10.0},
    "fob315": {"title": "Key fobs 315 MHz", "label": "fob pressed", "nominal": 315.0e6, "fs": 2e6,
               "bin_hz": 16e3, "end_gap_s": 0.03, "coalesce_s": 0.7, "min_s": 0.003, "max_s": 3.0},
    "fob433": {"title": "Key fobs 433.92 MHz", "label": "fob pressed", "nominal": 433.92e6, "fs": 2e6,
               "bin_hz": 16e3, "end_gap_s": 0.03, "coalesce_s": 0.7, "min_s": 0.003, "max_s": 3.0},
}

# the only keys an event ever has (tests check this)
EVENT_KEYS = {"time", "end_time", "kind", "label", "channel", "freq", "duration_ms", "bursts", "rssi_db", "snr_db",
              "continuous"}


def plan_tuning(kind: str, wide: bool = False) -> tuple[float, float, dict]:
    """(centre, sample rate, {"kind": kind}) for a monitor.  wide=True for "toll" uses
    20 Msps (906-924 MHz) instead of 10 Msps (909.5-918.5 MHz)."""
    k = KINDS[kind]
    if kind.startswith("fob"):
        fs = k["fs"]
        return float(k["nominal"] + 0.2 * fs), float(fs), {"kind": kind}     # nominal 400 kHz below centre
    fs = 20e6 if (wide and kind == "toll") else k["fs"]
    centre = 915.0e6 if (wide and kind == "toll") else k["centre"]
    return float(centre), float(fs), {"kind": kind}


def channels_for(kind: str, centre: float, fs: float) -> list[dict]:
    """Channels of a monitor that fall inside |f - centre| < 0.45 fs:
    [{"name", "freq", "lo", "hi"}] (absolute Hz)."""
    k = KINDS[kind]
    lo_ok, hi_ok = centre - 0.45 * fs, centre + 0.45 * fs
    out = []
    if kind == "ptc":
        for n in range(80):
            f = 220.0125e6 + 25e3 * n
            out.append({"name": f"{f / 1e6:.4f} MHz", "freq": f, "lo": f - 12.5e3, "hi": f + 12.5e3, "slot": n})
    elif kind == "toll":
        for n in range(105):                   # 250 kHz slices centred on 902.00, 902.25, ... 928.00 MHz
            c = 902.0e6 + 250e3 * n
            out.append({"name": f"{c / 1e6:.2f} MHz", "freq": c, "lo": c - 125e3, "hi": c + 125e3})
    else:
        nom = k["nominal"]
        out.append({"name": f"{nom / 1e6:g} MHz", "freq": nom, "lo": lo_ok, "hi": hi_ok})
    return [c for c in out if c["lo"] >= lo_ok - 1 and c["hi"] <= hi_ok + 1]


class _Burst:
    __slots__ = ("f0", "f1", "peak", "peak_bin")

    def __init__(self, f0, f1, peak, peak_bin):
        self.f0, self.f1, self.peak, self.peak_bin = f0, f1, peak, peak_bin


class _Pending:
    __slots__ = ("t0", "t1", "bursts", "peak", "peak_bin", "airtime", "continuous")

    def __init__(self, t0, t1, peak, peak_bin, airtime, continuous=False):
        self.t0, self.t1, self.peak, self.peak_bin = t0, t1, peak, peak_bin
        self.bursts, self.airtime, self.continuous = 1, airtime, continuous


class ActivityMonitor(QueuedReceiver):
    """Burst activity per channel for one KINDS entry.

    fs: sample rate; kind: "ptc" | "toll" | "fob315" | "fob433"; centre_freq: the
    frequency at the middle of the IQ stream.  take_events() returns dicts with
    exactly the keys in EVENT_KEYS (no payload of any kind)."""

    THREAD_NAME = "activity"

    def __init__(self, fs: float, kind: str, centre_freq: float, threaded: bool = True,
                 detect_db: float = DETECT_DB):
        super().__init__(fs, threaded)
        if kind not in KINDS:
            raise ValueError(f"unknown monitor {kind}")
        self.kind = kind
        self.cfg = KINDS[kind]
        self.centre = float(centre_freq)
        self.channels = channels_for(kind, self.centre, self.fs)
        if not self.channels:
            raise ValueError(f"{self.cfg['title']} isn't inside the tuned band")
        n = 2 ** int(round(math.log2(max(16.0, self.fs / self.cfg["bin_hz"]))))
        self.N = n
        self.frame_s = n / self.fs
        self.win = np.hanning(n + 2)[1:-1].astype(np.float32)
        self._norm = float(self.win.sum()) ** 2              # a full-scale tone -> 0 dBFS
        freqs = np.fft.fftshift(np.fft.fftfreq(n, 1 / self.fs)) + self.centre
        self.bin_freqs = freqs
        self.ch_bins = []
        for c in self.channels:
            idx = np.flatnonzero((freqs >= c["lo"]) & (freqs < c["hi"]))
            if idx.size == 0:
                idx = np.array([int(np.argmin(np.abs(freqs - c["freq"])))])
            self.ch_bins.append((int(idx[0]), int(idx[-1]) + 1))
        self._perm = np.fft.fftshift(np.arange(n))
        self._a0 = min(a for a, _ in self.ch_bins)
        self._b1 = max(b for _, b in self.ch_bins)
        self._starts = np.array([a - self._a0 for a, _ in self.ch_bins], np.int64)
        if np.any(np.diff(self._starts) <= 0):
            raise ValueError("channels must be in frequency order and not overlap")
        self.thr = 10 ** (detect_db / 10)
        self.end_gap = max(1, int(round(self.cfg["end_gap_s"] / self.frame_s)))
        self.min_frames = max(2, int(math.ceil(self.cfg["min_s"] / self.frame_s)))
        self.max_frames = int(self.cfg["max_s"] / self.frame_s)
        self.floor: np.ndarray | None = None
        self._tail = np.zeros(0, np.complex64)
        self._frame = 0                                   # absolute index of the next frame
        self._t_anchor: float | None = None
        self._open: dict[int, _Burst] = {}
        self._pending: dict[int, _Pending] = {}
        self.counts = {"bursts": 0, "events": 0, "too_short": 0, "too_long": 0}
        self._start_thread()

    # ---- worker --------------------------------------------------------------------
    def _t(self, frame: int) -> float:
        return (self._t_anchor or 0.0) + frame * self.frame_s

    def _reset(self) -> None:
        for c in list(self._open):
            self._end_burst(c)
        self._flush_pending(force=True)
        self._tail = np.zeros(0, np.complex64)
        self._t_anchor = None
        self._frame += 10 * self.end_gap + 1

    def _work(self, x: np.ndarray, wall: float) -> None:
        buf = np.concatenate([self._tail, x]) if self._tail.size else x
        nf = buf.size // self.N
        self._tail = buf[nf * self.N:].copy()
        frame0 = self._frame
        self._frame += nf
        end_t = self._t_anchor + self._frame * self.frame_s if self._t_anchor is not None else None
        if self._t_anchor is None or wall - end_t > 2.0:
            self._t_anchor = wall - self._frame * self.frame_s
        if nf == 0:
            return
        fr = buf[:nf * self.N].reshape(nf, self.N) * self.win
        X = sfft.fft(fr, axis=1, overwrite_x=True)
        del fr, buf                                        # power only from here on
        P = X.real ** 2 + X.imag ** 2
        del X
        P = P[:, self._perm]                               # fftshift: bins in frequency order
        if self.floor is None:
            self.floor = np.median(P, axis=0) / math.log(2) + 1e-20
        ratio = P[:, self._a0:self._b1] / self.floor[self._a0:self._b1]
        rc = np.maximum.reduceat(ratio, self._starts, axis=1)
        active = rc > self.thr
        if rc.shape[1] > 1:                                # local maxima only (no splatter in neighbours)
            left = np.concatenate([np.zeros((nf, 1), np.float32), rc[:, :-1]], axis=1)
            right = np.concatenate([rc[:, 1:], np.zeros((nf, 1), np.float32)], axis=1)
            active &= (rc >= left) & (rc >= right)
        for c in set(np.flatnonzero(active.any(axis=0)).tolist()) | set(self._open):
            col = active[:, c]
            fidx = np.flatnonzero(col)
            if fidx.size == 0:
                b = self._open.get(c)
                if b is not None and frame0 + nf - 1 - b.f1 > self.end_gap:
                    self._end_burst(c)
                continue
            # runs of active frames, joined when closer than end_gap
            brk = np.flatnonzero(np.diff(fidx) > self.end_gap)
            starts = np.concatenate([[0], brk + 1])
            ends = np.concatenate([brk, [fidx.size - 1]])
            for s, e in zip(starts, ends):
                f0, f1 = frame0 + int(fidx[s]), frame0 + int(fidx[e])
                seg = rc[fidx[s]:fidx[e] + 1, c]
                k = int(np.argmax(seg))
                a_, z_ = self.ch_bins[c]
                pb = a_ + int(np.argmax(ratio[fidx[s] + k, a_ - self._a0:z_ - self._a0]))
                pk = float(seg[k]) * float(self.floor[pb])
                b = self._open.get(c)
                if b is not None and f0 - b.f1 <= self.end_gap:
                    b.f1 = f1
                    if pk > b.peak:
                        b.peak, b.peak_bin = pk, pb
                else:
                    if b is not None:
                        self._end_burst(c)
                    self._open[c] = _Burst(f0, f1, pk, pb)
                b = self._open[c]
                if b.f1 - b.f0 >= self.max_frames:          # a steady carrier: absorb it into the floor
                    self._end_burst(c, continuous=True)
                    a_, z_ = self.ch_bins[c]
                    self.floor[a_:z_] = np.maximum(self.floor[a_:z_], P[:, a_:z_].mean(axis=0))
            b = self._open.get(c)
            if b is not None and frame0 + nf - 1 - b.f1 > self.end_gap:
                self._end_burst(c)
        # noise floor from frames where nothing is active
        quiet = ~(rc > self.thr).any(axis=1)
        if quiet.any():
            m = P[quiet].mean(axis=0)
            a = min(0.5, 0.05 * quiet.sum() / max(1, 1.0 / self.frame_s / 30))
            self.floor = (1 - a) * self.floor + a * m + 1e-20
        self._flush_pending()

    def _end_burst(self, c: int, continuous: bool = False) -> None:
        b = self._open.pop(c, None)
        if b is None:
            return
        nfr = b.f1 - b.f0 + 1
        if nfr < self.min_frames:
            self.counts["too_short"] += 1
            return
        if (not continuous and nfr > self.max_frames) or (continuous and self.kind.startswith("fob")):
            self.counts["too_long"] += 1            # a steady carrier is not a fob press
            return
        self.counts["bursts"] += 1
        t0, t1 = self._t(b.f0), self._t(b.f1 + 1)
        p = self._pending.get(c)
        if p is not None and t0 - p.t1 <= self.cfg["coalesce_s"] and not continuous:
            p.t1 = t1
            p.bursts += 1
            p.airtime += t1 - t0
            if b.peak > p.peak:
                p.peak, p.peak_bin = b.peak, b.peak_bin
            return
        if p is not None:
            self._emit_pending(c)
        self._pending[c] = _Pending(t0, t1, b.peak, b.peak_bin, t1 - t0, continuous)

    def _flush_pending(self, force: bool = False) -> None:
        now_t = self._t(self._frame)
        for c in list(self._pending):
            if force or now_t - self._pending[c].t1 > self.cfg["coalesce_s"]:
                self._emit_pending(c)

    def _emit_pending(self, c: int) -> None:
        p = self._pending.pop(c)
        ch = self.channels[c]
        floor = float(self.floor[p.peak_bin]) if self.floor is not None else None
        freq = float(self.bin_freqs[p.peak_bin]) if self.kind.startswith("fob") else ch["freq"]
        ev = {"time": p.t0, "end_time": p.t1, "kind": self.kind, "label": self.cfg["label"], "channel": ch["name"],
              "freq": freq, "duration_ms": round(1e3 * p.airtime, 2), "bursts": p.bursts,
              "rssi_db": round(10 * math.log10(p.peak / self._norm + 1e-30), 1),
              "snr_db": round(10 * math.log10(p.peak / floor), 1) if floor else None,
              "continuous": p.continuous}
        self.counts["events"] += 1
        self._emit([ev])

    def finish(self) -> None:
        self.flush()
        self._reset()

    def stats(self) -> dict:
        st = self.base_stats()
        st.update(self.counts)
        st.update(kind=self.kind, channels=len(self.channels), centre=self.centre,
                  active=[self.channels[c]["name"] for c in list(self._open)])
        if self.floor is not None:
            st["noise_floor_dbfs"] = round(float(10 * np.log10(np.median(self.floor) / self._norm)), 1)
        return st


# ---------------------------------------------------------------------------
# tracker (GUI side)
# ---------------------------------------------------------------------------
class ActivityTracker:
    """Per-channel activity summary and an event log (time, frequency, length,
    strength only - there is nothing else to keep)."""

    MAX_LOG = 5000

    def __init__(self):
        self.lock = threading.RLock()
        self.channels: dict[tuple, dict] = {}
        self.log: deque = deque(maxlen=self.MAX_LOG)
        self.version = 0
        self.seq = 0
        self.counts: dict[str, int] = {}

    def handle(self, ev: dict) -> None:
        e = {k: v for k, v in ev.items() if k in EVENT_KEYS}          # never keep anything else
        with self.lock:
            self.seq += 1
            e["seq"] = self.seq
            e.setdefault("time", time.time())
            kind = e.get("kind", "")
            self.counts[kind] = self.counts.get(kind, 0) + 1
            self.log.append(e)
            k = (kind, e.get("channel"))
            c = self.channels.get(k)
            if c is None:
                c = {"key": k, "kind": kind, "channel": e.get("channel"), "freq": e.get("freq"), "events": 0,
                     "bursts": 0, "airtime_ms": 0.0, "first_seen": e["time"], "peak_rssi_db": None}
                self.channels[k] = c
            c["events"] += 1
            c["bursts"] += int(e.get("bursts") or 1)
            c["airtime_ms"] += float(e.get("duration_ms") or 0.0)
            c["last_seen"] = e["time"]
            c["last_rssi_db"] = e.get("rssi_db")
            if e.get("rssi_db") is not None and (c["peak_rssi_db"] is None or e["rssi_db"] > c["peak_rssi_db"]):
                c["peak_rssi_db"] = e["rssi_db"]
            if kind.startswith("fob"):
                c["freq"] = e.get("freq")
            self.version += 1

    def snapshot(self, kind: str | None = None) -> dict:
        with self.lock:
            chans = [dict(c) for c in self.channels.values() if kind is None or c["kind"] == kind]
            chans.sort(key=lambda c: -c.get("last_seen", 0))
            log = [dict(e) for e in self.log if kind is None or e.get("kind") == kind]
            return {"channels": chans, "log": log, "counts": dict(self.counts), "version": self.version}

    def clear(self) -> None:
        with self.lock:
            self.channels.clear()
            self.log.clear()
            self.counts = {}
            self.version += 1


# ---------------------------------------------------------------------------
# simulator / test signals (synthetic: they carry no real data)
# ---------------------------------------------------------------------------
def sim_burst(fs: float, kind: str, k: int = 0, amplitude: float = 1.0) -> np.ndarray:
    """A burst at 0 Hz that looks like the kind's traffic to the monitor.
    ptc: 40 ms of 16 kbaud QPSK-like noise; toll: a reader polling (30 pulses of
    500 us, 10 ms apart); fob*: an OOK press (three ~25 ms frames of pseudo-random
    on/off chips - made up, not any real fob's code)."""
    rng = np.random.default_rng(1000 + k)
    fs = float(fs)
    if kind == "ptc":
        sps = max(1, int(fs / 16e3))
        nsym = int(0.04 * 16e3)
        sym = (rng.choice([-1, 1], nsym) + 1j * rng.choice([-1, 1], nsym)) / math.sqrt(2)
        x = np.repeat(sym, sps)
        h = np.hanning(sps * 2 + 1)
        x = np.convolve(x, h / h.sum(), mode="same")
        return (amplitude * x / (np.abs(x).max() + 1e-12)).astype(np.complex64)
    if kind == "toll":
        on, period = int(500e-6 * fs), int(0.01 * fs)
        x = np.zeros(30 * period, np.complex64)
        for i in range(30):
            x[i * period:i * period + on] = amplitude
        return x
    chip = int(400e-6 * fs)
    frame = np.repeat(rng.integers(0, 2, 60).astype(np.float32), chip)
    gap = np.zeros(int(0.01 * fs), np.float32)
    x = np.concatenate([frame, gap, frame, gap, frame])
    return (amplitude * x).astype(np.complex64)
