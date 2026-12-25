"""Railroad VHF: the AAR channel plan and a recorder for wayside defect detector
calls (and any other voice on the chosen channels).  Receive only.

US railroads use 91 voice channels from 160.215 to 161.565 MHz, 15 kHz apart,
numbered AAR 07 to AAR 97 (AAR 07 = 160.215, AAR 08 = 160.230, ... AAR 97 =
161.565), narrowband FM since the 2013 narrowbanding.  Defect detectors are
trackside boxes that announce in synthesized speech what they measured as a
train passes ("BNSF detector, milepost 123.4, no defects, axle count 412...").
The recorder does not try to transcribe them: it saves every transmission as a
WAV clip (with time, AAR channel and frequency in the file name) and appends a
line to a CSV log in the same folder.

DefectDetectorRecorder works on the whole IQ stream: an FFT channelizer picks
every chosen channel at about 31 kHz, a per-channel squelch on the channel's
level (dB above its own noise floor) opens and closes recordings, and each clip
is FM-demodulated, band-passed to 250-3400 Hz and written at 8 kHz when the
transmission ends.  All 91 channels fit in one 4 Msps tuning; a handful of
nearby channels fit in 2 Msps.
"""
from __future__ import annotations

import csv
import datetime as _dt
import math
import os
import threading
import time
import wave
from collections import deque
from fractions import Fraction

import numpy as np
from scipy import signal as ssig

from .decoders.acars import Channelizer
from .decoders.acars import plan_tuning as _plan
from .decoders.rxqueue import QueuedReceiver

__all__ = ["AAR_FIRST", "AAR_LAST", "AAR_CHANNELS", "aar_freq", "aar_of", "channel_name", "PRESETS",
           "plan_tuning", "DefectDetectorRecorder", "ClipTracker", "sim_defect_call", "nfm_modulate",
           "LOG_NAME", "read_wav"]

AAR_FIRST, AAR_LAST = 7, 97
BASE_HZ = 160.215e6
STEP_HZ = 15e3
AAR_CHANNELS = {n: BASE_HZ + (n - AAR_FIRST) * STEP_HZ for n in range(AAR_FIRST, AAR_LAST + 1)}
EOT_FREQ = 457.9375e6
HOT_FREQ = 452.9375e6
LOG_NAME = "railroad_clips.csv"


def aar_freq(n: int) -> float:
    if n not in AAR_CHANNELS:
        raise ValueError(f"AAR channels run from {AAR_FIRST:02d} to {AAR_LAST}")
    return AAR_CHANNELS[n]


def aar_of(freq_hz: float, tol_hz: float = 3e3) -> int | None:
    """AAR channel number of a frequency (None if it isn't one)."""
    n = AAR_FIRST + int(round((float(freq_hz) - BASE_HZ) / STEP_HZ))
    if n in AAR_CHANNELS and abs(AAR_CHANNELS[n] - freq_hz) <= tol_hz:
        return n
    return None


def channel_name(n: int) -> str:
    return f"AAR {n:02d}"


# Presets in the shape of presets.json entries (freq Hz, mode, bandwidth Hz, name, notes)
PRESETS = ([{"freq": f, "mode": "NFM", "bw": 11250, "name": f"{channel_name(n)} ({f / 1e6:.3f} MHz)",
             "aar": n, "group": "Railroad (AAR)", "notes": "Railroad voice, defect detectors"}
            for n, f in AAR_CHANNELS.items()]
           + [{"freq": EOT_FREQ, "mode": "NFM", "bw": 11250, "name": "End-of-Train (EOT) telemetry",
               "group": "Railroad (AAR)", "notes": "1200 baud data, decoded in the Railroad tab", "decoder": "eot"},
              {"freq": HOT_FREQ, "mode": "NFM", "bw": 11250, "name": "Head-of-Train (HOT) telemetry",
               "group": "Railroad (AAR)", "notes": "1200 baud data, decoded in the Railroad tab", "decoder": "eot"}])


def plan_tuning(channels, rates=(2e6, 4e6, 8e6, 10e6)) -> tuple[float, float, list[dict]]:
    """channels: AAR numbers, frequencies (Hz) or dicts with "freq".  Returns (centre, fs,
    [{"aar", "freq", "name", "freq_offset"}]).  The HackRF's DC spike is kept at least
    20 kHz from every channel.  Raises ValueError for an empty list or a bad number."""
    chans = []
    for c in channels:
        if isinstance(c, dict):
            d = dict(c)
        elif isinstance(c, (int, np.integer)) and AAR_FIRST <= int(c) <= AAR_LAST:
            d = {"freq": aar_freq(int(c))}
        else:
            d = {"freq": float(c)}
        n = d.get("aar") or aar_of(d["freq"])
        d["aar"] = n
        d.setdefault("name", channel_name(n) if n else f"{d['freq'] / 1e6:.4f} MHz")
        chans.append(d)
    if not chans:
        raise ValueError("no channels chosen")
    return _plan(chans, rates, dc_guard=20e3)


# ---------------------------------------------------------------------------
# test / simulator signal
# ---------------------------------------------------------------------------
def nfm_modulate(audio: np.ndarray, audio_fs: float, fs: float, offset_hz: float = 0.0,
                 deviation_hz: float = 2500.0, amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Narrowband FM IQ at fs from audio (-1..1) at audio_fs."""
    r = Fraction(float(fs) / float(audio_fs)).limit_denominator(1000)
    a = ssig.resample_poly(np.asarray(audio, np.float64), r.numerator, r.denominator)
    ph = phase + 2 * math.pi * np.cumsum(offset_hz + deviation_hz * np.clip(a, -1.5, 1.5)) / fs
    return (amplitude * np.exp(1j * ph)).astype(np.complex64)


def _talk(seconds: float, afs: float, seed: int) -> np.ndarray:
    """Speech-like test audio (vowel-ish tone pairs in syllables); not speech."""
    rng = np.random.default_rng(seed)
    n = int(seconds * afs)
    t = np.arange(n) / afs
    out = np.zeros(n)
    i = 0
    while i < n:
        ln = int(rng.uniform(0.12, 0.3) * afs)
        f1, f2 = rng.uniform(300, 800), rng.uniform(900, 2400)
        seg = slice(i, min(n, i + ln))
        env = np.sin(np.linspace(0, np.pi, seg.stop - seg.start)) ** 0.5
        out[seg] = env * (0.6 * np.sin(2 * np.pi * f1 * t[seg]) + 0.3 * np.sin(2 * np.pi * f2 * t[seg]))
        i += ln + int(rng.uniform(0.02, 0.12) * afs)
    return out


def sim_defect_call(fs: float, k: int = 0, seconds: float = 2.5) -> np.ndarray:
    """Simulator: a defect-detector-like FM transmission at 0 Hz (synthetic audio)."""
    afs = 8000.0
    return nfm_modulate(_talk(seconds, afs, k), afs, fs, 0.0)


# ---------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------
class _RailChannelizer(Channelizer):
    CUTOFF = 5.5e3                  # 12.5 kHz channels 15 kHz apart


def _write_wav(path: str, audio: np.ndarray, rate: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """(float audio -1..1, rate) of a 16-bit mono WAV (tests, previews)."""
    with wave.open(path, "rb") as w:
        rate = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767.0
    return a, rate


class _Rec:
    __slots__ = ("t0", "parts", "n_above", "quiet", "peak", "last_above")

    def __init__(self, t0: float, pre: np.ndarray):
        self.t0 = t0
        self.parts = [pre] if pre.size else []
        self.n_above = 0
        self.quiet = 0
        self.peak = 0.0
        self.last_above = 0            # samples recorded up to the end of the last loud window


class DefectDetectorRecorder(QueuedReceiver):
    """Saves every transmission on the chosen railroad channels as a WAV clip.

    fs: IQ sample rate; channels: from plan_tuning (dicts with aar, freq, name,
    freq_offset); folder: where clips and the CSV log go (created if needed).
    squelch_db: a channel opens when its level is this far above its own noise
    floor (may be changed while running).  take_events() returns one dict per
    saved clip: time, end_time, aar, name, freq, duration_s, level_dbfs, snr_db,
    path.  With monitor=True, take_audio() gives 48 kHz audio of the channel that
    opened first (for listening live while recording)."""

    THREAD_NAME = "railrec"
    WIN_S = 0.02

    def __init__(self, fs: float, channels: list[dict], folder: str, squelch_db: float = 10.0,
                 threaded: bool = True, audio_rate: int = 8000, min_s: float = 0.5, hang_s: float = 1.5,
                 max_s: float = 120.0, preroll_s: float = 0.25, monitor: bool = False):
        super().__init__(fs, threaded)
        if not channels:
            raise ValueError("no channels")
        for c in channels:
            if abs(float(c.get("freq_offset", 0.0))) > 0.48 * self.fs:
                raise ValueError(f"channel {c.get('freq')} is outside the tuned band")
        self.channels = [dict(c) for c in channels]
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.squelch_db = float(squelch_db)
        self.audio_rate = int(audio_rate)
        self.min_s, self.hang_s, self.max_s, self.preroll_s = float(min_s), float(hang_s), float(max_s), \
            float(preroll_s)
        self.monitor = monitor
        self.chz = _RailChannelizer(self.fs, [float(c.get("freq_offset", 0.0)) for c in channels])
        self.fs_ch = self.chz.fs_out
        self.W = max(16, int(round(self.WIN_S * self.fs_ch)))
        C = len(channels)
        self._tail = np.zeros((C, 0), np.complex64)
        self._hist = np.zeros((C, 0), np.complex64)
        self._nhist = int(round(self.preroll_s * self.fs_ch))
        self.floor: np.ndarray | None = None
        self.level = np.full(C, -200.0)
        self._recs: dict[int, _Rec] = {}
        self._mon_ch: int | None = None
        self._mon_audio: deque = deque()
        self._mon_state = None
        self.counts = {"clips": 0, "too_short": 0, "write_errors": 0}
        self.last_error = ""
        self._log_lock = threading.Lock()
        self._start_thread()

    # ---- worker --------------------------------------------------------------------
    def _reset(self) -> None:
        for i in list(self._recs):
            self._close(i, time.time())
        self.chz.reset()
        C = len(self.channels)
        self._tail = np.zeros((C, 0), np.complex64)
        self._hist = np.zeros((C, 0), np.complex64)

    def _work(self, x: np.ndarray, wall: float) -> None:
        y = self.chz.process(x)
        if not y.shape[1]:
            return
        if self._tail.shape[1]:
            y = np.concatenate([self._tail, y], axis=1)
        W = self.W
        nw = y.shape[1] // W
        self._tail = y[:, nw * W:].copy()
        if nw == 0:
            return
        yw = y[:, :nw * W]
        p = (yw.real.astype(np.float64) ** 2 + yw.imag.astype(np.float64) ** 2).reshape(len(self.channels), nw,
                                                                                         W).mean(axis=2) + 1e-20
        if self.floor is None:
            own = p.min(axis=1)
            self.floor = np.minimum(own, 2.0 * float(np.median(own)))
        on = self.floor * 10 ** (self.squelch_db / 10)
        off = self.floor * 10 ** ((self.squelch_db - 3.0) / 10)
        self.level = 10 * np.log10(p[:, -1])
        t_end = wall                                   # time at the end of this block's windows
        busy = set(np.flatnonzero((p > on[:, None]).any(axis=1)).tolist()) | set(self._recs)
        for c in sorted(busy):
            self._run_channel(c, p[c], on[c], off[c], yw[c], t_end, nw)
        # noise floor: follow the quiet windows of quiet channels
        quiet = p < off[:, None]
        for c in np.flatnonzero(quiet.any(axis=1)):
            if c in self._recs:
                continue
            m = float(p[c][quiet[c]].mean())
            a = 0.3 if m < self.floor[c] else 0.02
            self.floor[c] = (1 - a) * self.floor[c] + a * m
        if self.monitor and self._mon_ch is not None and self._mon_ch in self._recs:
            self._monitor_audio(yw[self._mon_ch])
        h = np.concatenate([self._hist, yw], axis=1) if self._hist.shape[1] else yw
        self._hist = h[:, -self._nhist:].copy() if self._nhist else np.zeros((len(self.channels), 0), np.complex64)

    def _run_channel(self, c: int, pc: np.ndarray, on: float, off: float, z: np.ndarray, t_end: float, nw: int):
        W = self.W
        hang = max(1, int(round(self.hang_s / self.WIN_S)))
        r = self._recs.get(c)
        start = 0                                  # first window of this block not yet in the recording
        for j in range(nw):
            pj = float(pc[j])
            if r is None:
                if pj > on:
                    pre = np.concatenate([self._hist[c], z[:j * W]])[-self._nhist:] if self._nhist else \
                        np.zeros(0, np.complex64)
                    t0 = t_end - (nw - j) * self.WIN_S - pre.size / self.fs_ch
                    r = self._recs[c] = _Rec(t0, pre.copy())
                    r.last_above = pre.size + W
                    r.n_above = 1
                    r.peak = pj
                    start = j
                    if self._mon_ch is None or self._mon_ch not in self._recs:
                        self._mon_ch = c
                        self._mon_state = None
                continue
            if pj > off:
                r.quiet = 0
                r.n_above += 1
                r.peak = max(r.peak, pj)
                r.last_above = sum(p.size for p in r.parts) + (j - start + 1) * W
            else:
                r.quiet += 1
            dur = (sum(p.size for p in r.parts) + (j - start + 1) * W) / self.fs_ch
            if r.quiet >= hang or dur >= self.max_s:
                r.parts.append(z[start * W:(j + 1) * W].copy())
                self._close(c, t_end - (nw - j - 1) * self.WIN_S)
                r = None
                start = j + 1
        if r is not None:
            r.parts.append(z[start * W:nw * W].copy())

    def _close(self, c: int, t_end: float) -> None:
        r = self._recs.pop(c, None)
        if self._mon_ch == c:
            self._mon_ch = None
        if r is None:
            return
        if r.n_above * self.WIN_S < self.min_s:
            self.counts["too_short"] += 1
            return
        z = np.concatenate(r.parts) if r.parts else np.zeros(0, np.complex64)
        keep = min(z.size, r.last_above + int(0.25 * self.fs_ch))
        z = z[:keep]
        if z.size < 16:
            return
        audio = self._demod(z)
        ch = self.channels[c]
        aar = ch.get("aar")
        stamp = _dt.datetime.fromtimestamp(r.t0)
        tag = f"AAR{aar:02d}" if aar else "chan"
        fname = f"rail_{stamp:%Y%m%d-%H%M%S}_{tag}_{ch['freq'] / 1e6:.3f}MHz.wav"
        path = os.path.join(self.folder, fname)
        k = 1
        while os.path.exists(path):
            path = os.path.join(self.folder, fname[:-4] + f"_{k}.wav")
            k += 1
        dur = audio.size / self.audio_rate
        floor = float(self.floor[c]) if self.floor is not None else None
        ev = {"time": r.t0, "end_time": r.t0 + z.size / self.fs_ch, "aar": aar, "name": ch.get("name", tag),
              "freq": ch["freq"], "duration_s": round(dur, 2),
              "level_dbfs": round(10 * math.log10(r.peak + 1e-20), 1),
              "snr_db": round(10 * math.log10((r.peak + 1e-20) / floor), 1) if floor else None, "path": path}
        try:
            _write_wav(path, audio, self.audio_rate)
        except OSError as e:
            self.counts["write_errors"] += 1
            self.last_error = str(e)
            return
        try:
            self._append_log(ev)
        except OSError as e:
            # e.g. the log is open in Excel, which locks it on Windows: the clip itself is saved
            self.counts["write_errors"] += 1
            self.last_error = f"Couldn't add the clip to {LOG_NAME} (is it open in another program?): {e}"
        self.counts["clips"] += 1
        self._emit([ev])

    def _demod(self, z: np.ndarray) -> np.ndarray:
        d = np.angle(z[1:] * np.conj(z[:-1])) * (self.fs_ch / (2 * math.pi))      # Hz
        r = Fraction(self.audio_rate / self.fs_ch).limit_denominator(2000)
        a = ssig.resample_poly(d, r.numerator, r.denominator)
        sos = ssig.butter(4, [250.0, 3400.0], btype="bandpass", fs=self.audio_rate, output="sos")
        a = ssig.sosfiltfilt(sos, a) if a.size > 60 else a
        return (a / 3000.0 * 0.9).astype(np.float32)                              # 3 kHz deviation ~ full scale

    def _monitor_audio(self, z: np.ndarray) -> None:
        st = self._mon_state
        if st is None:
            r = Fraction(48000 / self.fs_ch).limit_denominator(2000)
            st = self._mon_state = {"prev": np.complex64(0), "up": r.numerator, "down": r.denominator}
        zz = np.concatenate([[st["prev"]], z])
        st["prev"] = z[-1]
        d = np.angle(zz[1:] * np.conj(zz[:-1])) * (self.fs_ch / (2 * math.pi)) / 3000.0 * 0.5
        a = ssig.resample_poly(d, st["up"], st["down"]).astype(np.float32)
        with self._lock:
            self._mon_audio.append(np.clip(a, -1, 1))
            while len(self._mon_audio) > 50:
                self._mon_audio.popleft()

    def _append_log(self, ev: dict) -> None:
        path = os.path.join(self.folder, LOG_NAME)
        with self._log_lock:
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["time", "aar_channel", "freq_mhz", "duration_s", "level_dbfs", "snr_db", "file"])
                w.writerow([_dt.datetime.fromtimestamp(ev["time"]).isoformat(timespec="seconds"),
                            "" if ev["aar"] is None else f"{ev['aar']:02d}", f"{ev['freq'] / 1e6:.4f}",
                            ev["duration_s"], ev["level_dbfs"], ev["snr_db"], os.path.basename(ev["path"])])

    # ---- GUI side ------------------------------------------------------------------
    def take_audio(self) -> np.ndarray | None:
        with self._lock:
            if not self._mon_audio:
                return None
            a = np.concatenate(list(self._mon_audio))
            self._mon_audio.clear()
        return a

    def active_channels(self) -> list[int]:
        return [self.channels[c].get("aar") for c in list(self._recs)]

    def stats(self) -> dict:
        st = self.base_stats()
        st.update(self.counts)
        st["recording"] = self.active_channels()
        st["channels"] = len(self.channels)
        st["folder"] = self.folder
        st["squelch_db"] = self.squelch_db
        if self.floor is not None:
            st["noise_floor_dbfs"] = round(float(10 * np.log10(np.median(self.floor))), 1)
        st["last_error"] = self.last_error
        return st

    def close(self) -> None:
        """Stops the worker and saves recordings still open."""
        super().close()
        for c in list(self._recs):
            try:
                self._close(c, time.time())
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# tracker (GUI side)
# ---------------------------------------------------------------------------
class ClipTracker:
    """Clips saved this session (newest last), per-channel counts."""

    MAX = 5000

    def __init__(self):
        self.lock = threading.RLock()
        self.clips: deque = deque(maxlen=self.MAX)
        self.per_channel: dict = {}
        self.version = 0
        self.seq = 0

    def handle(self, ev: dict) -> None:
        with self.lock:
            self.seq += 1
            e = dict(ev, seq=self.seq)
            self.clips.append(e)
            k = e.get("aar")
            c = self.per_channel.setdefault(k, {"aar": k, "freq": e.get("freq"), "count": 0, "seconds": 0.0})
            c["count"] += 1
            c["seconds"] += float(e.get("duration_s") or 0)
            c["last_seen"] = e.get("time")
            self.version += 1

    def remove_path(self, path: str) -> None:
        with self.lock:
            self.clips = deque((c for c in self.clips if c.get("path") != path), maxlen=self.MAX)
            self.version += 1

    def snapshot(self) -> dict:
        with self.lock:
            return {"clips": list(self.clips), "channels": [dict(v) for v in self.per_channel.values()],
                    "version": self.version, "counts": {"clips": len(self.clips)}}

    def clear(self) -> None:
        with self.lock:
            self.clips.clear()
            self.per_channel.clear()
            self.version += 1
