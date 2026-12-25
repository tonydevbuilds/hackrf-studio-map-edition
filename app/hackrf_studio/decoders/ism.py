"""ISM-band sensor receiver (433.92 / 915 / 315 MHz): weather stations, tyre
pressure sensors, door/window and leak sensors, utility meters.  Receive only.

In the spirit of rtl_433: bursts are found by energy, sliced into pulse lists
(OOK pulse/gap timing, and 2-FSK through a frequency discriminator), and every
device decoder in ism_proto.DEVICES gets the pulse list of its modulation.  A
decoder only reports a message that passes its protocol's checks (CRC,
checksum, parity, repeats).  Bursts nobody claims are reported as "Unknown"
with their timing and a best-guess bit dump (like rtl_433 -A), so new devices
are at least visible.  Remotes and key fobs are named by type only (remotes.py): codes are never kept.

PHY, per block of HackRF IQ (complex64 at fs, any rate from 250 ksps up):

1. Detection over the whole usable band (|f| < 0.45 fs): frames of N samples
   (N ~ fs / 16 kHz, a power of two, so 64 us frames and ~16 kHz bins) are
   Hann-windowed and FFT'd.  Each bin keeps its own noise floor (average of
   the frames without a signal), so a steady carrier or the DC spike is not a
   burst.  A frame is active when any bin is 12 dB over its floor.  Active
   frames less than 20 ms apart form one burst (sensors repeat their packet
   with a few ms between copies); a burst is cut at 1 s.
2. For each burst: the carrier comes from the burst's averaged spectrum
   (power-weighted centre of the bins within 15 dB of the peak, so an FSK
   signal centres between its tones, and drift of +-150 kHz or more is
   simply followed).  The burst's samples (with 1.5 ms before for the noise
   level) are mixed to 0 Hz, decimated to ~400 ksps and low-passed to the
   occupied bandwidth.
3. OOK: the envelope is sliced with hysteresis at half the pulse level (never
   below 3x the noise) into pulse/gap widths in microseconds; glitches
   shorter than 4 us are merged.
4. FSK: every carrier-on run longer than 1 ms whose instantaneous frequency
   is bimodal (two tones >= 6 kHz apart) is sliced at the midpoint into
   high-tone "pulses" and low-tone "gaps" (rtl_433's FSK convention).
5. Decoders (ism_proto) run on the pulse lists; identical messages within a
   burst and repeats within 2 s are merged into one event (with a count).

process() (radio thread) only copies blocks onto a queue; a worker thread does
the rest.  CPU: about 0.05 CPU-s per second of signal at 2 Msps on a quiet
band (mostly the detection FFT), plus a few ms per burst.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
from scipy import signal as ssig

from . import ism_proto as P
from . import remotes

__all__ = ["IsmReceiver", "SensorTracker", "ism_modulate", "plan_tuning", "BANDS", "demo_burst"]

BANDS = {                       # label -> nominal frequency
    "433.92 MHz": 433.92e6,
    "915 MHz": 915.0e6,
    "315 MHz (TPMS, remotes)": 315.0e6,
}

DETECT_DB = 12.0                # frame active when a bin is this far over its floor
END_GAP_S = 0.020               # silence that ends a burst
MAX_BURST_S = 1.0
PRE_S = 0.0015                  # samples kept before a burst (noise level)
POST_S = 0.0010
MIN_ACTIVE_FRAMES = 4
FS_WORK = 400e3                 # bursts are processed at about this rate
DEDUPE_S = 2.0


def plan_tuning(freq_hz: float, fs: float = 2e6) -> tuple[float, float, float]:
    """Where to tune for sensors near `freq_hz`: (centre, sample rate, offset of freq_hz from centre).
    The nominal frequency sits 400 kHz below the centre, clear of the DC spike, with
    room for transmitters that drift a few hundred kHz either way."""
    off = -0.2 * fs
    return float(freq_hz - off), float(fs), float(off)


# ---------------------------------------------------------------------------
# modulator (tests, simulator)
# ---------------------------------------------------------------------------
def ism_modulate(pulses, fs: float, offset_hz: float = 0.0, modulation: str = "OOK", deviation_hz: float = 30e3,
                 amplitude: float = 1.0, lead_s: float = 0.002, tail_s: float = 0.002, phase: float = 0.0,
                 noise_rms: float = 0.0, rng=None) -> np.ndarray:
    """Make one burst from a pulse list [(pulse_us, gap_us), ...].

    OOK: carrier on for each pulse, off for each gap.  FSK: the carrier stays on
    from the first pulse to the end of the last gap, at +deviation for pulses and
    -deviation for gaps (a leading (0, gap) pair starts on the low tone).
    `lead_s`/`tail_s` of silence (or noise) surround the burst."""
    fs = float(fs)
    widths = []
    levels = []
    for pw, gw in pulses:
        widths += [pw, gw]
        levels += [1, 0]
    t_edges = np.concatenate([[0.0], np.cumsum(widths)]) * 1e-6
    idx = np.round(t_edges * fs).astype(np.int64)
    lead = int(round(lead_s * fs))
    tail = int(round(tail_s * fs))
    n_body = int(idx[-1])
    lv = np.repeat(np.array(levels, np.int8), np.diff(idx)) if widths else np.zeros(0, np.int8)
    n = lead + n_body + tail
    out = np.zeros(n, np.complex64)
    t = np.arange(n_body) / fs
    if modulation.upper() == "FSK":
        f = offset_hz + np.where(lv > 0, deviation_hz, -deviation_hz)
        ph = phase + 2 * np.pi * np.cumsum(f) / fs
        out[lead:lead + n_body] = amplitude * np.exp(1j * ph)
    else:
        ph = phase + 2 * np.pi * offset_hz * t
        out[lead:lead + n_body] = amplitude * lv * np.exp(1j * ph)
    if noise_rms > 0:
        rng = rng or np.random.default_rng()
        out += (noise_rms / math.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    return out.astype(np.complex64)


def demo_burst(fs: float, k: int = 0) -> np.ndarray:
    """A decodable sensor burst at 0 Hz for the simulator (cycles through device types)."""
    from . import ism_tx
    return ism_tx.demo_burst(fs, k)


# ---------------------------------------------------------------------------
# pulse helpers
# ---------------------------------------------------------------------------
def _runs(state: np.ndarray):
    """Start and end indices of the True runs of a boolean array."""
    s = state.astype(np.int8)
    d = np.diff(s)
    starts = np.flatnonzero(d == 1) + 1
    ends = np.flatnonzero(d == -1) + 1
    if s.size and s[0]:
        starts = np.concatenate([[0], starts])
    if s.size and s[-1]:
        ends = np.concatenate([ends, [s.size]])
    return starts, ends


def _hysteresis(x: np.ndarray, hi: float, lo: float) -> np.ndarray:
    s = np.full(x.size, -1, np.int8)
    s[x > hi] = 1
    s[x < lo] = 0
    known = s >= 0
    idx = np.where(known, np.arange(x.size), 0)
    np.maximum.accumulate(idx, out=idx)
    out = s[idx]
    out[out < 0] = 0
    return out.astype(bool)


def _merge_glitches(starts, ends, min_len: int):
    """Drop pulses and gaps shorter than min_len samples (merging their neighbours)."""
    st = list(starts)
    en = list(ends)
    changed = True
    while changed and st:
        changed = False
        # short gaps: join the pulses around them
        ns, ne = [st[0]], [en[0]]
        for k in range(1, len(st)):
            if st[k] - ne[-1] < min_len:
                ne[-1] = en[k]
                changed = True
            else:
                ns.append(st[k])
                ne.append(en[k])
        st, en = ns, ne
        # short pulses: drop
        keep = [(a, b) for a, b in zip(st, en) if b - a >= min_len]
        if len(keep) != len(st):
            changed = True
            st = [a for a, _ in keep]
            en = [b for _, b in keep]
    return st, en


def _pulse_list(starts, ends, total: int, us_per_sample: float, last_gap_us: float | None = None):
    p = [(b - a) * us_per_sample for a, b in zip(starts, ends)]
    g = [(starts[k + 1] - ends[k]) * us_per_sample for k in range(len(starts) - 1)]
    if p:
        g.append(last_gap_us if last_gap_us is not None else (total - ends[-1]) * us_per_sample)
    return p, g


# ---------------------------------------------------------------------------
# unknown-signal analysis (rtl_433 -A style)
# ---------------------------------------------------------------------------
def _drop_spikes(p, g):
    """Fold pulses far shorter than the usual one into the gap around them, and short dropouts
    into their pulse.  Returns None when there is nothing to clean."""
    if len(p) < 12:
        return None
    usual = float(np.median([x for x in p if x >= 100] or p))
    lim = usual / 4
    if usual < 100 or (min(p) >= lim and min(g) >= lim):
        return None
    qp: list[float] = []
    qg: list[float] = []
    for a, b in zip(p, g):              # dropouts inside a pulse
        if qp and qg[-1] < lim:
            qp[-1] += qg[-1] + a
            qg[-1] = b
        else:
            qp.append(a)
            qg.append(b)
    rp: list[float] = []
    rg: list[float] = []
    for a, b in zip(qp, qg):            # spikes inside a gap
        if a < lim:
            if rp:
                rg[-1] += a + b
        else:
            rp.append(a)
            rg.append(b)
    return (rp, rg) if len(rp) >= 8 else None


def _clusters(widths, tol: float = 0.2) -> list[tuple[float, int]]:
    out: list[list[float]] = []
    for w in sorted(widths):
        if out and w <= out[-1][0] * (1 + tol) + 4:
            c = out[-1]
            c[1] += w
            c[2] += 1
            c[0] = c[1] / c[2]
        else:
            out.append([w, w, 1])
    return [(c[0], int(c[2])) for c in out]


def _pwm_like(pc, gc) -> bool:
    """Two pulse widths that are not simple multiples of each other (PCM would be), or two
    widths with a roughly constant symbol period (pulse + gap), as PWM codes have."""
    short, long = pc[0][0], pc[1][0]
    ratio = long / short
    if abs(ratio - round(ratio)) > 0.25:
        return True
    if len(pc) == 2 and len(gc) <= 2:
        g_short = gc[0][0] if gc else 0.0
        g_long = gc[-1][0] if gc else 0.0
        return abs((short + g_long) - (long + g_short)) < 0.25 * (long + g_short)
    return False


def analyze_pulses(p, g, modulation: str) -> dict:
    """Timing summary and a best-guess slicing for an undecoded burst."""
    n = len(p)
    gi = g[:-1] if n > 1 else []
    pc = [c for c in _clusters(p) if c[1] >= max(2, n // 20)] or _clusters(p)
    gc = [c for c in _clusters(gi) if c[1] >= max(2, n // 20)] if gi else []
    res = {"pulses": n, "pulse_us": [round(c[0]) for c in pc[:4]], "gap_us": [round(c[0]) for c in gc[:4]]}
    guess, rows = "", []
    try:
        base = min([c[0] for c in pc] + [c[0] for c in gc]) if gc else (pc[0][0] if pc else 0)
        if len(pc) == 1 and len(gc) >= 2:
            guess = "PPM"
            short, long = gc[0][0], gc[1][0]
            lim = (gc[2][0] if len(gc) > 2 else long * 1.5) + 1
            for pk in P.slice_ppm(p, g, short, long, max(lim * 2, long * 3), gap_limit=lim):
                rows += pk
        elif len(pc) >= 2 and _pwm_like(pc, gc):
            guess = "PWM"
            short, long = pc[0][0], pc[1][0]
            sym_gaps = [c[0] for c in gc if c[0] <= 3 * long]      # longer gaps separate rows
            gap_max = max(sym_gaps) if sym_gaps else long
            for pk in P.slice_pwm(p, g, short, long, gap_max * 2.5 + 1, gap_limit=gap_max * 1.5 + 1):
                rows += pk
        elif base > 0:
            ok = all(abs(w / base - round(w / base)) < 0.25 for w in list(p) + list(gi))
            if ok:
                guess = "PCM/NRZ" if modulation == "FSK" else "PCM (NRZ or Manchester)"
                for pk in P.slice_pcm(p, g, base, base, base * 40):
                    rows += pk
    except (ValueError, ZeroDivisionError, IndexError):
        rows = []
    rows = [r for r in rows if r][:8]
    res["guess"] = guess
    res["rows"] = [f"{{{len(r)}}}{P.to_bytes(r).hex()}" for r in rows]
    return res


# ---------------------------------------------------------------------------
# receiver
# ---------------------------------------------------------------------------
class _Burst:
    __slots__ = ("f0", "f1", "spec", "smax", "n_active", "forced")

    def __init__(self, f0: int, spec: np.ndarray, smax: np.ndarray, n: int):
        self.f0 = f0          # first active frame (absolute)
        self.f1 = f0          # last active frame
        self.spec = spec      # summed power of the active frames
        self.smax = smax      # max-hold of the active frames
        self.n_active = n
        self.forced = False


class IsmReceiver:
    """rtl_433-style sensor receiver over a HackRF IQ stream.

    fs: sample rate.  offset_hz: where the nominal frequency (433.92 / 915 / 315 MHz)
    sits in the IQ stream; events report freq_offset_hz relative to it.  The whole
    usable band (|f| < 0.45 fs) is searched, so drifting transmitters are found
    wherever they are.  threaded=False decodes inside process()."""

    MAX_QUEUE_BYTES = 64 << 20

    def __init__(self, fs: float, offset_hz: float = 0.0, threaded: bool = True, devices=None,
                 show_unknown: bool = True):
        self.fs = float(fs)
        self.offset_hz = float(offset_hz)
        self.devices = devices or P.all_devices()
        self.show_unknown = show_unknown
        n = 2 ** int(round(math.log2(max(8.0, self.fs / 16e3))))
        self.N = max(8, n)
        self.frame_s = self.N / self.fs
        self.freqs = np.fft.fftfreq(self.N, 1 / self.fs)
        self.usable = np.abs(self.freqs) < 0.45 * self.fs
        if self.usable.sum() < 2:
            self.usable[:] = True
        self.win = np.hanning(self.N + 2)[1:-1].astype(np.float32)
        self.thr = 10 ** (DETECT_DB / 10)
        self.end_gap_frames = max(2, int(round(END_GAP_S / self.frame_s)))
        self.max_frames = int(MAX_BURST_S / self.frame_s)
        self.D = max(1, int(self.fs // FS_WORK))
        self.fs_b = self.fs / self.D
        self._h1 = (ssig.firwin(6 * self.D + 1, 0.42 * self.fs_b, fs=self.fs).astype(np.float32)
                    if self.D > 1 else None)
        self._pre = int(PRE_S * self.fs)
        self._last_fsk = None
        self._t_anchor: float | None = None
        self._last_peak_f = 0.0
        self._post = int(POST_S * self.fs)

        self._floor: np.ndarray | None = None
        self._tail = np.zeros(0, np.complex64)
        self._frame_next = 0            # absolute index of the next frame
        self._ring: deque = deque()     # (abs start, array)
        self._ring_end = 0              # absolute sample index after the last stored sample
        self._cur: _Burst | None = None
        self._recent: deque = deque()   # (mono time, key, event) for de-duplication

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._events: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self.counts = {"bursts": 0, "decoded": 0, "unknown": 0, "fsk_bursts": 0, "repeats": 0}
        self._cpu = 0.0
        self._sig_s = 0.0
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="ism", daemon=True)
            self._thread.start()

    # ---- radio thread ------------------------------------------------------------
    def process(self, iq) -> None:
        if iq is None or len(iq) == 0 or self._stop:
            return
        now = time.time()
        if self._thread is None:
            self._work(np.asarray(iq, np.complex64), now)
            return
        t0 = time.thread_time()
        x = np.array(iq, dtype=np.complex64, copy=True)
        with self._lock:
            self._q.append((x, now))
            self._q_bytes += x.nbytes
            if self._q_bytes > self.MAX_QUEUE_BYTES:
                while self._q and self._q_bytes > self.MAX_QUEUE_BYTES // 2:
                    it = self._q.popleft()
                    if isinstance(it, tuple):
                        self._q_bytes -= it[0].nbytes
                        self.dropped += 1
                self._q.appendleft("gap")
            self._cpu += time.thread_time() - t0
            self._cv.notify()

    def gap(self) -> None:
        """Samples were lost (or the radio retuned) before the next block."""
        if self._stop:
            return
        if self._thread is None:
            self._reset_stream()
            return
        with self._lock:
            self._q.append("gap")
            self._cv.notify()

    # ---- worker --------------------------------------------------------------------
    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    self._cv.wait(0.5)
                if self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    return
                item = self._q.popleft()
                if isinstance(item, tuple):
                    self._q_bytes -= item[0].nbytes
                self._busy = True
            try:
                if isinstance(item, str):
                    self._reset_stream()
                else:
                    self._work(*item)
            except Exception:                     # never let one bad block kill the receiver
                import traceback
                traceback.print_exc()
                self._reset_stream()

    def _reset_stream(self):
        if self._cur is not None:
            self._finish(self._cur, time.time())
        self._cur = None
        self._t_anchor = None
        self._tail = np.zeros(0, np.complex64)
        self._ring.clear()
        # restart the frame grid after a gap; keep the noise floor
        self._frame_next = self._ring_end = self._ring_end + 10 * self.N

    def _work(self, x: np.ndarray, wall: float) -> None:
        t0 = time.thread_time()
        self._sig_s += x.size / self.fs
        start = self._ring_end
        self._ring.append((start, x))
        self._ring_end = start + x.size
        # stream clock: sample n was received at t_anchor + n / fs.  Re-anchored when the
        # wall clock runs ahead of the samples (lost samples, a stalled radio); when blocks
        # come faster than real time (files, tests) the times stay in order and spaced right.
        if self._t_anchor is None or wall - (self._t_anchor + self._ring_end / self.fs) > 2.0:
            self._t_anchor = wall - self._ring_end / self.fs
        buf = np.concatenate([self._tail, x]) if self._tail.size else x
        nf = buf.size // self.N
        frame0 = self._frame_next // self.N
        done: list[_Burst] = []
        if nf:
            fr = buf[:nf * self.N].reshape(nf, self.N)
            self._tail = buf[nf * self.N:].copy()
            self._frame_next += nf * self.N
            Pw = np.fft.fft(fr * self.win, axis=1)
            Pw = (Pw.real * Pw.real + Pw.imag * Pw.imag).astype(np.float32)
            if self._floor is None:
                self._floor = np.median(Pw, axis=0) / math.log(2) + 1e-20
            ratio = Pw[:, self.usable] / self._floor[self.usable]
            peak = ratio.max(axis=1)
            active = peak > self.thr
            quiet = ~active
            if quiet.sum() >= 4:
                m = Pw[quiet].mean(axis=0)
                a = min(0.2, 0.05 * quiet.sum() / max(1, 500 * 2e6 / self.fs / self.N))
                self._floor = (1 - a) * self._floor + a * m + 1e-20
            idx = np.flatnonzero(active)
            if idx.size:
                brk = np.flatnonzero(np.diff(idx) > self.end_gap_frames) + 1
                for grp in np.split(idx, brk):
                    g0 = frame0 + int(grp[0])
                    sel = Pw[grp]
                    spec = sel.sum(axis=0)
                    smax = sel.max(axis=0)
                    cur = self._cur
                    if cur is not None and g0 - cur.f1 <= self.end_gap_frames:
                        cur.f1 = frame0 + int(grp[-1])
                        cur.spec += spec
                        np.maximum(cur.smax, smax, out=cur.smax)
                        cur.n_active += grp.size
                    else:
                        if cur is not None:
                            done.append(cur)
                        self._cur = cur = _Burst(g0, spec, smax, grp.size)
                        cur.f1 = frame0 + int(grp[-1])
                    if cur.f1 - cur.f0 >= self.max_frames:
                        cur.forced = True
                        done.append(cur)
                        # a carrier that never stops: let its bins' floor follow it
                        self._absorb(cur)
                        self._cur = None
            end_frame = frame0 + nf
            if self._cur is not None and end_frame - 1 - self._cur.f1 > self.end_gap_frames:
                done.append(self._cur)
                self._cur = None
        else:
            self._tail = buf.copy()
        for b in done:
            self._finish(b, wall)
        self._trim_ring()
        self._cpu += time.thread_time() - t0

    def _absorb(self, b: _Burst):
        mean = b.spec / max(1, b.n_active)
        hot = mean > self._floor * self.thr
        self._floor[hot] = mean[hot]
        # the whole band rose (gain turned up, a junk first block set the floor too low):
        # every frame is "active", so the quiet-frame update never runs.  Re-learn the floor.
        lift = float(np.median((mean / self._floor)[self.usable]))
        if lift > 2.0:
            np.maximum(self._floor, mean, out=self._floor)

    def _trim_ring(self):
        keep_from = self._ring_end - int(1.3 * MAX_BURST_S * self.fs)
        if self._cur is not None:
            keep_from = max(keep_from, self._cur.f0 * self.N - self._pre)
        else:
            keep_from = max(keep_from, self._frame_next - self._pre - 2 * self.N)
        while self._ring and self._ring[0][0] + self._ring[0][1].size < keep_from:
            self._ring.popleft()

    def _samples(self, a: int, b: int) -> tuple[np.ndarray, int]:
        parts = []
        first = None
        for s, arr in self._ring:
            e = s + arr.size
            if e <= a or s >= b:
                continue
            lo = max(a, s)
            hi = min(b, e)
            if first is None:
                first = lo
            parts.append(arr[lo - s:hi - s])
        if not parts:
            return np.zeros(0, np.complex64), a
        return (np.concatenate(parts) if len(parts) > 1 else parts[0]), first

    # ---- one burst -------------------------------------------------------------
    def _finish(self, b: _Burst, wall: float) -> None:
        if b.n_active < MIN_ACTIVE_FRAMES:
            return
        a0 = b.f0 * self.N - self._pre
        a1 = (b.f1 + 1) * self.N + self._post
        x, s0 = self._samples(a0, a1)
        if x.size < 8 * self.D:
            return
        self.counts["bursts"] += 1
        if self._t_anchor is None:
            self._t_anchor = wall - self._ring_end / self.fs
        t_burst = self._t_anchor + b.f0 * self.N / self.fs
        try:
            evs = self._decode_burst(x, s0 - a0, b, t_burst)
        except Exception:
            import traceback
            traceback.print_exc()
            evs = []
        if evs:
            with self._lock:
                self._events += evs

    def _carrier(self, b: _Burst) -> tuple[float, float, float]:
        spec = np.fft.fftshift(b.spec / (self._floor * b.n_active))
        freqs = np.fft.fftshift(self.freqs)
        use = np.fft.fftshift(self.usable)
        snr = np.where(use, spec - 1.0, 0.0)
        k0 = int(np.argmax(snr))
        pk = snr[k0]
        binw = self.fs / self.N
        # occupied band: the bins around the peak holding 95 % of the excess power
        span = int(250e3 / binw) + 1
        a_ = max(0, k0 - span)
        z_ = min(snr.size, k0 + span + 1)
        w = np.clip(snr[a_:z_], 0, None)
        w = np.where(w > max(pk / 1000.0, 1.0), w, 0.0)
        c = np.cumsum(w)
        tot = c[-1]
        if tot <= 0:
            fc, half = float(freqs[k0]), binw
        else:
            lo = a_ + int(np.searchsorted(c, 0.025 * tot))
            hi = a_ + int(np.searchsorted(c, 0.975 * tot))
            ww = w[lo - a_:hi - a_ + 1]
            fc = float((ww * freqs[lo:hi + 1]).sum() / ww.sum()) if ww.sum() > 0 else float(freqs[k0])
            half = max(abs(freqs[lo] - fc), abs(freqs[hi] - fc)) + binw / 2
        self._last_peak_f = float(freqs[k0])
        return fc, half, 10 * math.log10(max(pk, 1e-3))

    def _channelize(self, x: np.ndarray, fc: float, cutoff: float) -> np.ndarray:
        n = np.arange(x.size, dtype=np.float64)
        lo = np.exp(-2j * np.pi * (fc / self.fs) * n).astype(np.complex64)
        y = x * lo
        if self.D > 1:
            h = self._h1
            d = (h.size - 1) // 2
            y = ssig.upfirdn(h, y, 1, self.D)
            k = d // self.D
            y = y[k:k + int(math.ceil(x.size / self.D))]
        cut = min(cutoff, 0.45 * self.fs_b)
        taps = int(4 * self.fs_b / cut) | 1
        taps = max(15, min(taps, 255))
        h2 = ssig.firwin(taps, cut, fs=self.fs_b).astype(np.float32)
        return ssig.oaconvolve(y, h2, mode="same").astype(np.complex64)

    def _alt_peaks(self, b: _Burst, fc: float) -> list[float]:
        """Other narrow carriers in the burst (two sensors at once, or a centroid between them)."""
        snr = b.smax / self._floor
        snr = np.where(self.usable, snr, 0.0)
        binw = self.fs / self.N
        order = np.argsort(snr)[::-1]
        pk = snr[order[0]]
        out: list[float] = []
        for k in order[:12]:
            if snr[k] < max(40.0, pk / 1000.0):
                break
            f = float(self.freqs[k])
            if abs(f - fc) < 1.5 * binw or any(abs(f - o) < 2.5 * binw for o in out):
                continue
            out.append(f)
            if len(out) >= 2:
                break
        return out

    def _decode_burst(self, x: np.ndarray, pre_skip: int, b: _Burst, t_burst: float) -> list[dict]:
        fc, half, _snr = self._carrier(b)
        cutoff = min(max(half + 20e3, 30e3), 0.45 * self.fs_b)
        self._last_fsk = None
        evs, unk = self._attempt(x, pre_skip, b, t_burst, fc, cutoff)
        if not evs and self._last_fsk is not None:
            # FSK: retry centred between the tones with a filter just wide enough for them
            mid, dev = self._last_fsk
            narrow = max(dev + 25e3, 35e3)
            if narrow < 0.8 * cutoff or abs(mid) > 10e3:
                evs, _ = self._attempt(x, pre_skip, b, t_burst, fc + mid, narrow)
        if not evs:
            # weak or crowded: retry narrow at the strongest bin and at other carriers in the burst
            alts = [self._last_peak_f] + self._alt_peaks(b, fc)
            tried: list[float] = []
            binw = self.fs / self.N
            for f2 in alts:
                if any(abs(f2 - t) < binw for t in tried):
                    continue
                tried.append(f2)
                evs, _ = self._attempt(x, pre_skip, b, t_burst, f2, 12e3)
                if evs:
                    break
        if evs:
            return self._dedupe(evs)
        if unk and self.show_unknown:
            self.counts["unknown"] += 1
            return unk
        return []

    def _attempt(self, x: np.ndarray, pre_skip: int, b: _Burst, t_burst: float, fc: float, cutoff: float):
        y = self._channelize(x, fc, cutoff)
        fsb = self.fs_b
        us = 1e6 / fsb
        a = np.abs(y)
        pre = max(0, (self._pre - pre_skip) // self.D - int(0.3e-3 * fsb))
        post = int(0.5 * self._post / self.D)
        noise_parts = [a[:pre]] if pre > 8 else []
        if post > 8 and not b.forced:
            noise_parts.append(a[-post:])
        noise = float(np.median(np.concatenate(noise_parts))) if noise_parts else float(np.percentile(a, 10))
        noise = max(noise, 1e-9)
        cand = a[a > 4 * noise]
        if cand.size < 8:
            return [], []
        hi = float(np.median(cand))
        thr_hi = max(0.5 * hi, 3 * noise)
        thr_lo = 0.8 * thr_hi
        on = _hysteresis(a, thr_hi, thr_lo)
        st, en = _runs(on)
        min_len = max(1, int(round(4e-6 * fsb)))
        st, en = _merge_glitches(st, en, min_len)
        if not st:
            return [], []
        rssi = 20 * math.log10(hi + 1e-12)
        snr = 20 * math.log10(hi / (noise * 1.2011))
        # residual carrier offset during the pulses
        ph = np.angle(y[1:] * np.conj(y[:-1])) * fsb / (2 * np.pi)
        on_mask = np.zeros(a.size, bool)
        for s_, e_ in zip(st, en):
            if e_ - s_ > 4:
                on_mask[s_ + 2:e_ - 2] = True
        f_on = ph[on_mask[1:]]
        f_resid = float(np.median(f_on)) if f_on.size else 0.0

        ook_p, ook_g = _pulse_list(st, en, a.size, us, last_gap_us=1e6)
        events: list[dict] = []
        base = {"time": t_burst, "rssi_db": round(rssi, 1), "snr_db": round(snr, 1),
                "freq_offset_hz": round(fc + f_resid - self.offset_hz)}

        # FSK runs
        fsk_lists = []
        L = max(1, int(round(6e-6 * fsb)))
        kern = np.ones(L, np.float32) / L
        for k, (s_, e_) in enumerate(zip(st, en)):
            if (e_ - s_) * us < 1000:
                continue
            seg = ph[s_:e_ - 1]
            if L > 1:
                seg = np.convolve(seg, kern, mode="same")
            core = seg[L + 2:-(L + 2)] if seg.size > 2 * L + 8 else seg
            if core.size < 32:
                continue
            lo_f, hi_f = np.percentile(core, [2, 98])
            if hi_f - lo_f < 6e3:
                continue
            mid = 0.5 * (lo_f + hi_f)
            for _ in range(3):              # two-cluster refinement (tones need not be equally used)
                up_m = core > mid
                if up_m.all() or not up_m.any():
                    break
                lo_f = float(np.median(core[~up_m]))
                hi_f = float(np.median(core[up_m]))
                mid = 0.5 * (lo_f + hi_f)
            spread = hi_f - lo_f
            if spread < 6e3:
                continue
            near = np.mean(np.abs(core - mid) < spread / 4)
            up = np.mean(core > mid)
            if near > 0.3 or min(up, 1 - up) * core.size < 20 or min(up, 1 - up) < 0.03:
                continue
            hs = _hysteresis(seg - mid, spread / 8, -spread / 8)
            fs_st, fs_en = _runs(hs)
            fs_st, fs_en = _merge_glitches(fs_st, fs_en, min_len)
            if len(fs_st) < 4:
                continue
            off_gap = ((st[k + 1] - en[k]) * us) if k + 1 < len(st) else 1e6
            p_, g_ = _pulse_list(fs_st, fs_en, seg.size, us, last_gap_us=None)
            g_[-1] += off_gap
            if fs_st[0] > 0:
                p_.insert(0, 0.0)
                g_.insert(0, fs_st[0] * us)
            fsk_lists.append((p_, g_, (hi_f - lo_f) / 2, mid))
        if fsk_lists:
            self.counts["fsk_bursts"] += 1
            if self._last_fsk is None:
                best = max(fsk_lists, key=lambda t: len(t[0]))
                self._last_fsk = (best[3], best[2])

        seen = set()

        def add(evs, modulation, dev_hz=None, fsk_mid=None):
            for e in evs:
                key = (e["model"], str(e.get("id")), str(e.get("channel")), e.get("raw"))
                if key in seen:
                    for ee in events:
                        if (ee["model"], str(ee.get("id")), str(ee.get("channel")), ee.get("raw")) == key:
                            ee["repeats"] = ee.get("repeats", 1) + 1
                    continue
                seen.add(key)
                e.update(base)
                e["modulation"] = modulation
                if dev_hz is not None:
                    e["fsk_deviation_hz"] = round(dev_hz)
                    e["freq_offset_hz"] = round(fc + fsk_mid - self.offset_hz)
                e["repeats"] = 1
                events.append(e)

        add(P.decode_pulses(ook_p, ook_g, False, self.devices), "OOK")
        for p_, g_, dev, mid in fsk_lists:
            add(P.decode_pulses(p_, g_, True, self.devices), "FSK", dev, mid)
        clean = None
        if not events:                      # weak signals: noise spikes split the gaps
            clean = _drop_spikes(ook_p, ook_g)
            if clean:
                add(P.decode_pulses(*clean, False, self.devices), "OOK")

        if not events:
            who = remotes.identify(ook_p, ook_g)
            if who is None and clean:
                who = remotes.identify(*clean)
            if who:                         # only the type: a remote's code is never shown or kept
                events.append({"model": who["name"], "id": None, "channel": None, "kind": "remote",
                               "protocol": who["name"], "modulation": "OOK", "mic": "", "raw": "",
                               "repeats": who["repeats"],
                               "fields": {"code": who["code"], "bits": who["bits"]}, **base})
        if events:
            return events, []
        # unknown signal: report the richest pulse list
        if fsk_lists:
            p_, g_, dev, mid = max(fsk_lists, key=lambda t: len(t[0]))
            if len(p_) < 12:
                return [], []
            info = analyze_pulses(p_, g_, "FSK")
            mod = "FSK"
            fo = round(fc + mid - self.offset_hz)
        else:
            if len(ook_p) < 12:
                return [], []
            info = analyze_pulses(ook_p, ook_g, "OOK")
            mod = "OOK"
            fo = base["freq_offset_hz"]
            dev = None
        ev = dict(base)
        ev.update({"model": "Unknown", "id": None, "channel": None, "protocol": "", "kind": "unknown",
                   "modulation": mod, "freq_offset_hz": fo, "mic": "", "repeats": 1,
                   "fields": {}, "pulses": info["pulses"], "pulse_us": info["pulse_us"],
                   "gap_us": info["gap_us"], "guess": info["guess"], "bits": " ".join(info["rows"]),
                   "raw": " ".join(info["rows"]), "duration_ms": round((en[-1] - st[0]) * us / 1000, 1)})
        if dev is not None:
            ev["fsk_deviation_hz"] = round(dev)
        return [], [ev]

    def _dedupe(self, events: list[dict]) -> list[dict]:
        now = time.monotonic()
        while self._recent and now - self._recent[0][0] > DEDUPE_S:
            self._recent.popleft()
        out = []
        for e in events:
            key = (e["model"], str(e.get("id")), str(e.get("channel")), repr(sorted(e["fields"].items())))
            prev = next((r for r in self._recent if r[1] == key), None)
            if prev is not None:
                self.counts["repeats"] += 1
                continue
            self._recent.append((now, key, e))
            self.counts["decoded"] += 1
            out.append(e)
        return out

    # ---- GUI side ------------------------------------------------------------------
    def take_events(self) -> list[dict]:
        with self._lock:
            out, self._events = self._events, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued has been decoded (threaded mode)."""
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)

    def finish(self) -> None:
        """Treat the stream as ended: decode a burst still open (tests, file playback)."""
        self.flush()
        if self._cur is not None:
            cur, self._cur = self._cur, None
            self._finish(cur, time.time())

    def stats(self) -> dict:
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        floor_db = None
        if self._floor is not None:
            # per-bin noise floor -> dBFS per Hz-ish: mean power of a bin over the window energy
            f = float(np.median(self._floor[self.usable])) / (self.N * float((self.win ** 2).sum()))
            floor_db = round(10 * math.log10(f * self.N + 1e-30), 1)
        return dict(self.counts, cpu_s_per_s=round(self._cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                    signal_s=round(self._sig_s, 2), backlog_s=round(backlog, 3), dropped_blocks=self.dropped,
                    noise_floor_dbfs=floor_db, fs=self.fs, offset_hz=self.offset_hz)

    def close(self) -> None:
        """Stops the worker; process() and gap() do nothing afterwards."""
        self._stop = True
        if self._thread is not None:
            with self._cv:
                self._q.clear()
                self._q_bytes = 0
                self._cv.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None


# ---------------------------------------------------------------------------
# tracker (GUI side)
# ---------------------------------------------------------------------------
class SensorTracker:
    """Devices heard (keyed by model + id + channel) and an event log."""

    MAX_LOG = 5000
    MAX_UNKNOWN = 1000
    MAX_DEVICES = 2000          # hours near a road: every passing car adds four TPMS IDs

    def __init__(self):
        self.lock = threading.RLock()
        self.devices: dict[tuple, dict] = {}
        self.log: deque = deque(maxlen=self.MAX_LOG)
        self.unknown: deque = deque(maxlen=self.MAX_UNKNOWN)
        self.version = 0
        self.seq = 0
        self.counts = {"events": 0, "decoded": 0, "unknown": 0}

    @staticmethod
    def key_of(ev: dict) -> tuple:
        return (ev.get("model", ""), str(ev.get("id", "")), str(ev.get("channel", "")))

    def handle(self, ev: dict) -> None:
        with self.lock:
            self.seq += 1
            e = dict(ev)
            e["seq"] = self.seq
            e.setdefault("time", time.time())
            e.setdefault("fields", {})
            self.counts["events"] += 1
            self.version += 1
            if e.get("model") == "Unknown":
                self.counts["unknown"] += 1
                self.unknown.append(e)
                return
            self.counts["decoded"] += 1
            self.log.append(e)
            k = self.key_of(e)
            d = self.devices.get(k)
            if d is None:
                d = {"key": k, "model": e.get("model"), "id": e.get("id"), "channel": e.get("channel"),
                     "kind": e.get("kind", ""), "protocol": e.get("protocol", ""), "first_seen": e["time"],
                     "count": 0, "fields": {}}
                self.devices[k] = d
                if len(self.devices) > self.MAX_DEVICES:
                    old = sorted((kk for kk in self.devices if kk != k),
                                 key=lambda kk: self.devices[kk].get("last_seen", 0))
                    for kk in old[:len(self.devices) - self.MAX_DEVICES * 9 // 10]:
                        del self.devices[kk]
            d["fields"].update(e["fields"])
            d["last_seen"] = e["time"]
            d["count"] += 1
            for f in ("rssi_db", "snr_db", "freq_offset_hz", "raw", "modulation"):
                if f in e:
                    d[f] = e[f]

    def snapshot(self) -> dict:
        with self.lock:
            devs = []
            for d in self.devices.values():
                c = dict(d)
                c["fields"] = dict(d["fields"])
                devs.append(c)
            devs.sort(key=lambda d: -d.get("last_seen", 0))
            return {"devices": devs, "log": list(self.log), "unknown": list(self.unknown),
                    "counts": dict(self.counts), "version": self.version}

    def clear(self) -> None:
        with self.lock:
            self.devices.clear()
            self.log.clear()
            self.unknown.clear()
            self.counts = dict.fromkeys(self.counts, 0)
            self.version += 1
