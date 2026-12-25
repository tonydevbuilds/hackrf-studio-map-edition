"""Weather-balloon radiosonde receiver: Vaisala RS41, Lockheed Martin LMS6-400 and
LMS6-1680 (Mk2a format).  Receive only, pure numpy/scipy.

Wiring (the app owns the radio):

    centre, fs, chans = plan_tuning(requests)      # requests from SondeView.startRequested
    radio.tune(centre, fs)
    rx = SondeReceiver(fs, chans)                  # chans carry freq_offset from the IQ centre
    radio thread:  rx.process(iq)   (rx.gap() after lost samples or a retune)
    GUI timer:     for f in rx.take_frames(): tracker.handle(f); view.refresh(rx.stats())
    stop:          rx.close()

A channel is {"freq_offset": Hz from the IQ centre, "freq": absolute Hz,
"type": "RS41" | "LMS6" (LMS6-400) | "LMS6-1680" | "auto" (RS41 or LMS6-400)}.
A search spec {"type": "search", "center": IQ centre Hz, "lo": Hz, "hi": Hz,
"kind": "400" | "1680"} makes the receiver look for sonde-like carriers in that
range every few seconds and add a decoder for each one (up to MAX_DYNAMIC).

Signal chain: one overlap-save FFT front end for the whole IQ stream (the same
FFT feeds the carrier search), each channel takes a few hundred bins around its
frequency and inverse-transforms them into a 62.5 kHz (400 MHz sondes) or
500 kHz (LMS6-1680) complex stream; then a low-pass, FM discriminator, symbol
matched filter, normalised correlation against each format's sync word,
bit sampling with a Gardner timing loop, and the format's frame layer
(sonde_rs41 / sonde_lms6, error correction in sonde_fec).
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
import scipy.fft as sfft
from scipy import signal as ss

from . import sonde_lms6 as L6
from . import sonde_rs41 as R41

__all__ = ["SondeReceiver", "SondeTracker", "find_carriers", "plan_tuning", "rs41_modulate",
           "lms6_modulate", "mk2a_modulate", "simulate_rs41", "SondeSimulator", "BANDS"]

BANDS = {
    "400": {"lo": 400.0e6, "hi": 406.0e6, "center": 403.0e6, "fs": 8e6, "label": "400-406 MHz (RS41, LMS6-400)"},
    "1680": {"lo": 1676.0e6, "hi": 1682.0e6, "center": 1679.0e6, "fs": 8e6, "label": "1676-1682 MHz (LMS6-1680)"},
}
MAX_DYNAMIC = 6
NARROW_FS = 62500.0          # channel rate for 4800-baud sondes
WIDE_FS = 500000.0           # channel rate for LMS6-1680 (+/-50 kHz FM)


def _norm_type(t) -> str:
    t = str(t or "auto").upper().replace("_", "-")
    if t in ("RS41", "RS-41"):
        return "RS41"
    if t in ("LMS6", "LMS6-400", "LMS6-403", "LMS"):
        return "LMS6"
    if t in ("LMS6-1680", "MK2A", "LMS1680", "1680"):
        return "MK2A"
    if t == "SEARCH":
        return "SEARCH"
    return "AUTO"


# =============================================================================
# tuning
# =============================================================================
def plan_tuning(requests: list[dict]) -> tuple[float, float, list[dict]]:
    """Turns SondeView requests into (centre Hz, sample rate, receiver channels).

    requests: [{"type": "search", "band": "400"|"1680"}] and/or
              [{"freq": Hz, "type": "RS41"|"LMS6"|"LMS6-1680"|"auto"}]
    Search: the band's centre at 8 Msps (400-406 MHz or 1676-1682 MHz in one tuning).
    Fixed frequencies only: tuned 250 kHz beside the lowest one (keeps the sonde away
    from the HackRF's DC spike) at 2 Msps when they fit, else the smallest rate that does.
    """
    search = [r for r in requests if _norm_type(r.get("type")) == "SEARCH"]
    fixed = [r for r in requests if _norm_type(r.get("type")) != "SEARCH" and r.get("freq")]
    if not search and not fixed:
        raise ValueError("nothing to listen to")
    if search:
        band = BANDS.get(str(search[0].get("band", "400")), BANDS["400"])
        centre, fs = band["center"], band["fs"]
        for r in fixed:
            if abs(float(r["freq"]) - centre) > 0.45 * fs:
                raise ValueError(f"{float(r['freq']) / 1e6:.3f} MHz is outside the search band")
    else:
        fr = sorted(float(r["freq"]) for r in fixed)
        span = fr[-1] - fr[0]
        fs = 2e6
        for cand in (2e6, 4e6, 8e6, 10e6, 16e6, 20e6):
            if span + 2 * 250e3 + 300e3 <= 0.8 * cand:
                fs = cand
                break
        else:
            raise ValueError("these frequencies are too far apart for one tuning")
        mid = (fr[0] + fr[-1]) / 2
        centre = mid - 250e3 if len(fr) == 1 else mid
        if any(abs(f - centre) < 100e3 for f in fr):
            centre -= 250e3
    chans = []
    for r in search:
        band = BANDS.get(str(r.get("band", "400")), BANDS["400"])
        chans.append({"type": "search", "kind": str(r.get("band", "400")), "center": centre,
                      "lo": float(r.get("lo", band["lo"])), "hi": float(r.get("hi", band["hi"]))})
    for r in fixed:
        f = float(r["freq"])
        t = _norm_type(r.get("type"))
        if t == "AUTO" and f > 1e9:
            t = "MK2A"
        chans.append({"freq": f, "freq_offset": f - centre, "type": t})
    return centre, fs, chans


# =============================================================================
# FFT front end (overlap-save down-conversion of many narrow channels at once)
# =============================================================================
class _FrontEnd:
    MAX_SEG_BATCH = 48

    def __init__(self, fs: float):
        self.fs = float(fs)
        N = 1 << int(round(math.log2(max(fs, 256e3) / 244.140625)))
        self.N = N
        self.P = N // 8                           # discarded overlap (P/2 at each end)
        self.H = N - self.P
        self.bin_hz = self.fs / N
        self.buf = np.zeros(self.P // 2, dtype=np.complex64)
        self.seg_count = 0
        self.chans: dict[int, dict] = {}
        self._next_id = 0
        self.psd_on = False
        self.psd = np.zeros(N, dtype=np.float64)
        self.psd_n = 0
        dc = np.arange(-2, 3) % N
        self._dc = set(dc.tolist())

    def add_channel(self, offset_hz: float, out_fs: float, pass_hz: float, stop_hz: float) -> tuple[int, float, float]:
        """Returns (id, actual output rate, actual centre offset)."""
        M = 1 << int(round(math.log2(out_fs / self.bin_hz)))
        M = max(64, min(M, self.N // 2))
        k0 = int(round(offset_hz / self.bin_hz))
        r = np.concatenate([np.arange(0, M // 2), np.arange(-M // 2, 0)])
        idx = (k0 + r) % self.N
        f = np.abs(r) * self.bin_hz
        mask = np.ones(M)
        tr = (f > pass_hz) & (f < stop_hz)
        mask[tr] = 0.5 * (1 + np.cos(math.pi * (f[tr] - pass_hz) / (stop_hz - pass_hz)))
        mask[f >= stop_hz] = 0.0
        for i, k in enumerate(idx.tolist()):
            if k in self._dc:
                mask[i] = 0.0
        mask *= M / self.N
        D = self.N // M
        cid = self._next_id
        self._next_id += 1
        self.chans[cid] = {"idx": idx, "mask": mask.astype(np.complex64), "M": M, "D": D, "k0": k0,
                           "a": (self.P // 2) // D, "b": (self.N - self.P // 2) // D}
        return cid, self.fs / D, k0 * self.bin_hz

    def remove_channel(self, cid: int) -> None:
        self.chans.pop(cid, None)

    def reset(self) -> None:
        self.buf = np.zeros(self.P // 2, dtype=np.complex64)
        self.seg_count = 0

    def process(self, x: np.ndarray) -> dict[int, np.ndarray]:
        buf = np.concatenate((self.buf, x)) if self.buf.size else np.asarray(x, np.complex64)
        N, H = self.N, self.H
        nseg = 0 if buf.size < N else (buf.size - N) // H + 1
        outs: dict[int, list] = {cid: [] for cid in self.chans}
        s = 0
        while s < nseg:
            nb = min(self.MAX_SEG_BATCH, nseg - s)
            view = np.lib.stride_tricks.as_strided(buf[s * H:], shape=(nb, N), strides=(H * buf.itemsize, buf.itemsize))
            X = sfft.fft(view, axis=1)
            if self.psd_on:
                self.psd += np.einsum("ij,ij->j", X.real, X.real) + np.einsum("ij,ij->j", X.imag, X.imag)
                self.psd_n += nb
            segs = self.seg_count + s + np.arange(nb)
            for cid, c in self.chans.items():
                Y = X[:, c["idx"]] * c["mask"]
                y = sfft.ifft(Y, axis=1)[:, c["a"]:c["b"]]
                ph = np.exp(-2j * np.pi * ((c["k0"] * H * segs) % N) / N).astype(np.complex64)
                outs[cid].append((y * ph[:, None]).ravel())
            s += nb
        self.seg_count += nseg
        self.buf = buf[nseg * H:].copy()
        return {cid: (np.concatenate(v) if v else np.zeros(0, np.complex64)) for cid, v in outs.items()}

    def take_psd(self) -> np.ndarray | None:
        if self.psd_n == 0:
            return None
        p = np.fft.fftshift(self.psd / self.psd_n)
        self.psd[:] = 0
        self.psd_n = 0
        return p


# =============================================================================
# carrier search
# =============================================================================
def _detect(psd: np.ndarray, bin_hz: float, center: float, kind: str = "400",
            lo: float | None = None, hi: float | None = None, min_db: float = 6.0) -> list[tuple[float, float]]:
    """psd: fftshifted power spectrum.  Returns [(absolute Hz, dB above floor)]."""
    n = psd.size
    f = center + (np.arange(n) - n // 2) * bin_hz
    wide = kind == "1680"
    sm_hz, sep_hz, cen_hz, max_w = (120e3, 250e3, 160e3, 400e3) if wide else (5e3, 20e3, 8e3, 30e3)
    w = max(1, int(round(sm_hz / bin_hz)))
    p = psd.astype(np.float64).copy()
    dc = n // 2
    p[dc - 2:dc + 3] = np.median(p[max(0, dc - 50):dc + 50])
    sm = np.convolve(p, np.ones(w) / w, mode="same")
    valid = np.ones(n, bool)
    edge = int(0.05 * n)
    valid[:edge] = False
    valid[n - edge:] = False
    if lo is not None:
        valid &= f >= lo - 20e3
    if hi is not None:
        valid &= f <= hi + 20e3
    if not valid.any():
        return []
    floor = float(np.median(sm[valid]))
    if floor <= 0:
        return []
    thr = floor * 10 ** (min_db / 10)
    cand = np.nonzero(valid & (sm > thr))[0]
    out = []
    sep = int(sep_hz / bin_hz)
    used = np.zeros(n, bool)
    for i in cand[np.argsort(-sm[cand])]:
        if used[i]:
            continue
        a, b = max(0, i - sep), min(n, i + sep + 1)
        used[a:b] = True
        # width of the region above floor+3 dB (or 25 dB under the peak, so a strong nearby sonde,
        # whose spectral skirts rise far above the floor, still counts as narrow)
        half = max(floor * 2.0, sm[i] * 10 ** -2.5)
        j0 = i
        while j0 > 0 and sm[j0 - 1] > half and i - j0 < 4 * max_w / bin_hz:
            j0 -= 1
        j1 = i
        while j1 < n - 1 and sm[j1 + 1] > half and j1 - i < 4 * max_w / bin_hz:
            j1 += 1
        if (j1 - j0) * bin_hz > max_w:
            continue
        c = int(cen_hz / bin_hz)
        a, b = max(0, i - c), min(n, i + c + 1)
        wgt = np.maximum(p[a:b] - floor, 0)
        fc = float(np.sum(wgt * f[a:b]) / np.sum(wgt)) if wgt.sum() > 0 else float(f[i])
        if wide:                         # two tones 100 kHz apart, unequal with the data: use the edges
            fc = float(0.5 * (f[j0] + f[j1]))
        if lo is not None and fc < lo - 10e3:
            continue
        if hi is not None and fc > hi + 10e3:
            continue
        out.append((fc, 10 * math.log10(sm[i] / floor)))
    out.sort()
    return out


def find_carriers(iq, fs: float, center: float, kind: str = "400", lo: float | None = None,
                  hi: float | None = None, min_db: float = 6.0) -> list[float]:
    """Absolute frequencies (Hz) of narrow carriers that look like sondes.

    iq: complex samples (a second or more), or a precomputed fftshifted PSD (real array).
    kind "400": 4800-baud FSK sondes (a few kHz wide), "1680": LMS6-1680 (~100 kHz wide).
    """
    x = np.asarray(iq)
    N = 1 << int(round(math.log2(max(fs, 256e3) / 244.140625)))
    if np.iscomplexobj(x):
        nseg = x.size // N
        if nseg < 1:
            return []
        win = np.hanning(N).astype(np.float32)
        p = np.zeros(N)
        for i in range(0, nseg, 32):
            k = min(32, nseg - i)
            X = sfft.fft(x[i * N:(i + k) * N].astype(np.complex64).reshape(k, N) * win, axis=1)
            p += (X.real ** 2 + X.imag ** 2).sum(axis=0)
        p = np.fft.fftshift(p / nseg)
    else:
        p = x.astype(np.float64)
        N = p.size
    return [f for f, _ in _detect(p, fs / N, center, kind, lo, hi, min_db)]


# =============================================================================
# per-channel demodulator
# =============================================================================
def _bits_lsb(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(b), dtype=np.uint8), bitorder="little")


_SYNCS = {
    "RS41": _bits_lsb(R41.HEADER_RAW),
    "LMS6": L6.HEADER_RAW.astype(np.uint8),
    "MK2A": L6.MK2A_HEADER_BITS,
}
_BAUD = {"RS41": R41.BAUD, "LMS6": L6.LMS6_BAUD, "MK2A": L6.MK2A_BAUD}
FRAME_KEYS = ("time", "type", "subtype", "serial", "frame_no", "lat", "lon", "alt_m", "vel_h_ms", "heading",
              "vel_v_ms", "temp_C", "humidity", "pressure_hPa", "sats", "batt_V", "burst_timer", "freq",
              "snr_db", "crc_ok", "gps_time")
GARDNER = 0.08
DC_TRACK = 1.0 / 48
_THR = {"RS41": 0.62, "LMS6": 0.62, "MK2A": 0.70}


class _Channel:
    UNLOCK_S = 20.0

    def __init__(self, fe: _FrontEnd, cfg: dict, cal_store: dict, mk2a_ids: dict, dynamic: bool = False):
        self.cfg = dict(cfg)
        self.type = _norm_type(cfg.get("type"))
        self.dynamic = dynamic
        self.freq = float(cfg.get("freq") or 0.0)
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.cal_store = cal_store
        self.mk2a_ids = mk2a_ids
        wide = self.type == "MK2A"
        if wide:
            cid, fs_out, off = fe.add_channel(self.offset, WIDE_FS, 200e3, 230e3)
            self.lp_wide = ss.firwin(41, 115e3, fs=fs_out)       # same length: same delay
            self.lp_narrow = ss.firwin(41, 68e3, fs=fs_out)
            self.sig_hz, self.noise_band = 80e3, (170e3, 200e3)
            self.max_nco = 90e3
        else:
            cid, fs_out, off = fe.add_channel(self.offset, NARROW_FS, 20e3, 24e3)
            self.lp_wide = ss.firwin(63, 9.5e3, fs=fs_out)        # same length: same delay
            self.lp_narrow = ss.firwin(63, 5.5e3, fs=fs_out)
            self.sig_hz, self.noise_band = 8e3, (15e3, 19.5e3)
            self.max_nco = 12e3
        self.fe_id = cid
        self.fs = fs_out
        self.true_offset = off
        self.nco_hz = 0.0
        self.nco_ph = 0.0
        self.locked = False
        self.lock_t = 0.0
        self.now = time.time()
        self.formats = ["MK2A"] if wide else (["RS41", "LMS6"] if self.type == "AUTO" else [self.type])
        self.detected: str | None = None if self.type == "AUTO" else self.type
        self.tpl = {}
        for fmt in self.formats:
            sps = self.fs / _BAUD[fmt]
            bits = _SYNCS[fmt]
            n = int(math.ceil(len(bits) * sps))
            t = 2.0 * bits[np.minimum((np.arange(n) / sps).astype(int), len(bits) - 1)] - 1.0
            t = t - t.mean()
            self.tpl[fmt] = (t[::-1].copy(), float(np.sqrt(np.sum(t * t))), n)
        self.L = {fmt: max(3, int(round(self.fs / _BAUD[fmt])) | 1) for fmt in self.formats}
        self.Lf = self.L[self.formats[0]]
        self.reset()
        if dynamic and not wide:          # found by the search: the centre is already close
            self._set_lock(True, 0.0)
        self.counts = {"syncs": 0, "frames": 0, "crc_errors": 0, "rs_fixed": 0}
        self.cpu = 0.0
        self.sig_s = 0.0
        self.last_ok: float | None = None
        self.created = time.time()
        self.last_snr: float | None = None
        self.last_offset_hz: float | None = None

    def reset(self):
        self.prev = np.complex64(0)
        self.d_tail = np.zeros(self.Lf - 1, dtype=np.float32)
        self.x = np.zeros(0, dtype=np.float32)
        self.y = np.zeros(0, dtype=np.complex64)
        self.base = 0                 # absolute index of x[0] / y[0]
        self.total = 0
        self.search_from = 0
        self.pending = None
        self.lms_stream = bytearray()
        self.lms_last_block = None
        self.zi_w = np.zeros(self.lp_wide.size - 1, dtype=np.complex128)
        self.zi_n = np.zeros(self.lp_narrow.size - 1, dtype=np.complex128)
        self.nco_ph = 0.0

    # ---------------------------------------------------------------------------------
    def feed(self, y: np.ndarray, now: float) -> list[dict]:
        if y.size == 0:
            return []
        t0 = time.thread_time()
        self.now = now
        if self.locked and now - self.lock_t > self.UNLOCK_S:
            self._set_lock(False)
        if self.nco_hz:
            w = 2 * math.pi * self.nco_hz / self.fs
            ph = self.nco_ph + w * np.arange(y.size)
            y = y * np.exp(-1j * ph).astype(np.complex64)
            self.nco_ph = float((ph[-1] + w) % (2 * math.pi))
        # both filters run all the time so that switching after an AFC lock has no transient
        yw, self.zi_w = ss.lfilter(self.lp_wide, 1.0, y, zi=self.zi_w)
        yn, self.zi_n = ss.lfilter(self.lp_narrow, 1.0, y, zi=self.zi_n)
        yl = (yn if self.locked else yw).astype(np.complex64)
        prev = np.concatenate(([self.prev], yl[:-1]))
        d = np.angle(yl * np.conj(prev)).astype(np.float32)
        if self.nco_hz:
            d += np.float32(2 * math.pi * self.nco_hz / self.fs)      # keep the output relative to the channel centre
        self.prev = yl[-1]
        dd = np.concatenate((self.d_tail, d))
        cs = np.cumsum(dd, dtype=np.float64)
        Lf = self.Lf
        xf = np.empty(d.size, dtype=np.float32)
        xf[0] = cs[Lf - 1]
        xf[1:] = cs[Lf:] - cs[:-Lf]
        xf /= Lf
        self.d_tail = dd[-(Lf - 1):] if Lf > 1 else dd[:0]
        self.x = np.concatenate((self.x, xf))
        self.y = np.concatenate((self.y, y.astype(np.complex64)))
        self.total += d.size
        self.sig_s += d.size / self.fs
        out = self._scan()
        self._trim()
        self.cpu += time.thread_time() - t0
        return out

    def _set_lock(self, on: bool, carrier_hz: float = 0.0) -> None:
        """AFC: re-centre the channel on the measured carrier (Hz from the channel centre) and
        switch to the narrow filter; applies to samples arriving from now on."""
        if on:
            self.nco_hz = float(np.clip(carrier_hz, -self.max_nco, self.max_nco))
            self.lock_t = self.now
        else:
            self.nco_hz = 0.0
        self.locked = on

    def _trim(self):
        keep_from = self.search_from
        if self.pending is not None:
            keep_from = min(keep_from, int(self.pending[0]))
        keep_from -= int(40 * self.fs / 4800.0) + 64
        cut = keep_from - self.base
        if cut > 0:
            cut = min(cut, self.x.size)
            self.x = self.x[cut:]
            self.y = self.y[cut:]
            self.base += cut

    # ---------------------------------------------------------------------------------
    def _ncc(self, seg: np.ndarray, fmt: str) -> np.ndarray:
        trev, tn, n = self.tpl[fmt]
        c = ss.oaconvolve(seg.astype(np.float64), trev, mode="valid")
        cs = np.concatenate(([0.0], np.cumsum(seg, dtype=np.float64)))
        cs2 = np.concatenate(([0.0], np.cumsum(seg.astype(np.float64) ** 2)))
        s1 = cs[n:] - cs[:-n]
        s2 = cs2[n:] - cs2[:-n]
        var = np.maximum(s2 - s1 * s1 / n, 1e-12)
        return c / (tn * np.sqrt(var))

    def _active_formats(self) -> list[str]:
        if self.detected and self.detected in self.formats:
            return [self.detected]
        return self.formats

    def _scan(self) -> list[dict]:
        out = []
        guard = 0
        while guard < 50:
            guard += 1
            if self.pending is not None:
                r = self._try_pending()
                if r is None:
                    return out
                out += r
                continue
            fmts = self._active_formats()
            nmax = max(self.tpl[f][2] for f in fmts)
            w0 = self.search_from - self.base
            if w0 < 0:
                self.search_from = self.base
                w0 = 0
            n_av = self.x.size - w0 - nmax + 1
            if n_av <= 0:
                return out
            seg = self.x[w0:w0 + n_av + nmax - 1]
            best = None
            for fmt in fmts:
                n = self.tpl[fmt][2]
                r = self._ncc(seg[:n_av + n - 1], fmt)
                hit = np.nonzero(np.abs(r) > _THR[fmt])[0]
                if hit.size and (best is None or hit[0] < best[0]):
                    best = (int(hit[0]), fmt, r)
            if best is None:
                self.search_from += n_av
                return out
            i0, fmt, r = best
            sps = self.fs / _BAUD[fmt]
            G = int(6 * sps)
            if i0 + G >= r.size:
                self.search_from += i0
                return out
            k = i0 + int(np.argmax(np.abs(r[i0:i0 + G])))
            frac = 0.0
            if 0 < k < r.size - 1:
                a, b, c = abs(r[k - 1]), abs(r[k]), abs(r[k + 1])
                den = a - 2 * b + c
                if den < 0:
                    frac = 0.5 * (a - c) / den
            self.counts["syncs"] += 1
            self.pending = (self.search_from + k + frac, fmt, 1.0 if r[k] > 0 else -1.0, float(abs(r[k])))
            self.search_from += k + 1
        return out

    # ---------------------------------------------------------------------------------
    def _levels(self, p: float, fmt: str, sps: float):
        """DC and amplitude from the sync word at p."""
        bits = _SYNCS[fmt]
        t = p + (np.arange(bits.size) + 0.5) * sps - self.base
        v = np.interp(t, np.arange(self.x.size), self.x)
        one = v[bits == 1]
        zero = v[bits == 0]
        dc = 0.5 * (one.mean() + zero.mean())
        amp = 0.5 * (one.mean() - zero.mean())
        return float(dc), float(amp)

    def _sample(self, p: float, k0: int, nbits: int, sps: float, dc: float, amp: float) -> np.ndarray:
        """Soft bits k0..k0+nbits-1 (bit 0 = first bit of the sync word at p), Gardner timing."""
        i_start = int(p + (k0 - 1) * sps) - self.base - 2
        i_end = int(p + (k0 + nbits + 1) * sps) - self.base + 3
        i_start = max(0, i_start)
        seg = (self.x[i_start:i_end] - dc).tolist()
        nseg = len(seg)
        out = np.empty(nbits)
        tau = 0.0
        prev = None
        g = GARDNER * sps / (4.0 * amp * amp) if amp != 0 else 0.0
        half = sps / 2
        lim = sps / 2
        sgn = 1.0 if amp > 0 else -1.0
        aa = abs(amp)
        dtr = 0.0                     # decision-directed DC tracking (AFC steps, drift)
        mu = DC_TRACK
        base_t = p - self.base - i_start
        for j in range(nbits):
            t = base_t + (k0 + j + 0.5) * sps + tau
            i = int(t)
            if i < 0 or i + 1 >= nseg:
                out[j:] = 0.0
                break
            f = t - i
            v = seg[i] + (seg[i + 1] - seg[i]) * f - dtr
            err = v - aa if v > 0 else v + aa
            if err > aa:
                err = aa
            elif err < -aa:
                err = -aa
            dtr += mu * err
            if prev is not None and (v > 0) != (prev > 0):
                tm = t - half
                im = int(tm)
                if 0 <= im < nseg - 1:
                    mid = seg[im] + (seg[im + 1] - seg[im]) * (tm - im) - dtr
                    tau -= g * (v - prev) * mid
                    if tau > lim:
                        tau = lim
                    elif tau < -lim:
                        tau = -lim
            out[j] = v * sgn
            prev = v
        return out

    def _snr(self, a: int, b: int, offset_hz: float) -> float | None:
        a -= self.base
        b -= self.base
        a, b = max(0, a), min(self.y.size, b)
        n = 1 << int(math.log2(max(64, min(b - a, 16384))))
        if b - a < n:
            return None
        Y = np.abs(np.fft.fft(self.y[a:a + n] * np.hanning(n))) ** 2
        f = np.fft.fftfreq(n, 1 / self.fs)
        sig = np.abs(f - offset_hz) <= self.sig_hz
        nb = (np.abs(f) >= self.noise_band[0]) & (np.abs(f) <= self.noise_band[1])
        if not nb.any() or not sig.any():
            return None
        noise = float(np.mean(Y[nb]))
        if noise <= 0:
            return None
        s = float(np.sum(Y[sig])) - noise * sig.sum()
        return 10 * math.log10(max(s / (noise * sig.sum()), 1e-3))

    def _try_pending(self) -> list[dict] | None:
        p, fmt, _pol, score = self.pending
        sps = self.fs / _BAUD[fmt]
        if fmt == "RS41":
            k0, nbits, skip_ok = 0, R41.FRAME_LEN * 8, (R41.NDATA_LEN * 8 - 200)
        elif fmt == "LMS6":
            k0, nbits, skip_ok = -16, L6.RAW_BLOCK_BITS + 16, L6.RAW_BLOCK_BITS - 200
        else:
            k0, nbits, skip_ok = 30, L6.MK2A_MAX * 10, 60
        end = self.base + self.x.size
        need = int(p + (k0 + nbits + 2) * sps) + 4
        if fmt == "RS41" and need > end:
            # a standard 320-byte frame doesn't need to wait for the 518-byte maximum
            if int(p + (R41.NDATA_LEN * 8 + 2) * sps) + 4 > end:
                return None
            dc, amp = self._levels(p, fmt, sps)
            head = self._sample(p, 0, (R41.POS_FRAME) * 8, sps, dc, amp)
            hb = np.packbits((head > 0).astype(np.uint8), bitorder="little").tobytes()
            if R41.frame_length(R41.descramble(hb)) != R41.NDATA_LEN:
                return None
            nbits = R41.NDATA_LEN * 8
        elif need > end:
            return None
        self.pending = None
        dc, amp = self._levels(p, fmt, sps)
        if abs(amp) < 1e-6:
            return []
        soft = self._sample(p, k0, nbits, sps, dc, amp)
        offset_hz = dc * self.fs / (2 * math.pi)
        if score > 0.7 and (not self.locked or abs(offset_hz - self.nco_hz) > (3e3 if fmt == "MK2A" else 400.0)):
            self._set_lock(True, offset_hz)
        frames: list[dict] = []
        ok = False
        if fmt == "RS41":
            raw = np.packbits((soft > 0).astype(np.uint8), bitorder="little").tobytes()
            d = R41.decode_frame(raw, self.cal_store)
            if d is not None:
                if d.get("crc_ok"):
                    ok = True
                    if d.get("rs_errors", 0) > 0:
                        self.counts["rs_fixed"] += 1
                    frames.append(d)
                else:
                    self.counts["crc_errors"] += 1
            else:
                self.counts["crc_errors"] += 1
            if ok:
                ln = R41.frame_length(R41.descramble(raw[:64])) if raw else R41.NDATA_LEN
                skip_ok = ln * 8 - 200
        elif fmt == "LMS6":
            ok = self._lms6_block(p, soft, sps, frames)
        else:
            raw = L6.bits_8n1_to_bytes((soft > 0).astype(np.uint8))
            cut = raw.find(b"\xca\xca\xca\xca", 3)
            if cut > 0:
                raw = raw[:cut]
            d = L6.parse_mk2a_frame(raw, self.mk2a_ids)
            if d is not None and d.get("crc_ok"):
                ok = True
                skip_ok = 30 + 10 * len(raw) - 60
                if d.get("kind") != "id":
                    frames.append(d)
            elif d is not None:
                self.counts["crc_errors"] += 1
        if ok:
            self.search_from = max(self.search_from, int(p + skip_ok * sps))
            self.last_ok = self.now
            if self.locked:
                self.lock_t = self.now
            if self.detected is None:
                self.detected = fmt
        else:
            self.search_from = max(self.search_from, int(p + 8 * sps))
        if frames:
            snr = self._snr(int(p), int(p + min(nbits, 3000) * sps), offset_hz)
            self.last_snr = snr
            self.last_offset_hz = offset_hz
            for d in frames:
                for k in FRAME_KEYS:
                    d.setdefault(k, None)
                d["time"] = self.now
                d["freq"] = (self.freq or 0.0) + offset_hz
                d["snr_db"] = None if snr is None else round(snr, 1)
                d["sync_score"] = round(score, 2)
                d.setdefault("crc_ok", True)
                self.counts["frames"] += 1
        return frames

    def _lms6_block(self, p: float, soft: np.ndarray, sps: float, frames: list) -> bool:
        blk = L6.decode_raw_block(soft)
        data, nerr = L6.block_decode(bytes(blk[5:260]))
        start = p - 16 * sps
        if self.lms_last_block is not None:
            gap = (start - self.lms_last_block) / sps
            if abs(gap - L6.RAW_BLOCK_BITS) > 12:
                self.lms_stream = bytearray()
        else:
            self.lms_stream = bytearray()
        self.lms_last_block = start
        if nerr < 0:
            self.counts["crc_errors"] += 1
        elif nerr > 0:
            self.counts["rs_fixed"] += 1
        self.lms_stream += data
        s = self.lms_stream
        found = False
        i = 0
        while True:
            j = s.find(b"\x24\x54\x00", i)
            if j < 0:
                i = max(i, len(s) - 3)
                break
            if j + L6.FRM_LEN > len(s):
                i = j
                break
            if s[j + 3] in (0x00, 0x05) and L6.check_frame(bytes(s[j:j + L6.FRM_LEN])):
                d = L6.parse_lms6_frame(bytes(s[j:j + L6.FRM_LEN]))
                frames.append(d)
                found = True
                i = j + L6.FRM_LEN
            else:
                i = j + 1
        del s[:i]
        return nerr >= 0 or found


# =============================================================================
# receiver
# =============================================================================
class SondeReceiver:
    """Decodes radiosondes on listed channels and/or everything found in a search band.

    process(iq) (radio thread) only queues the block; a worker thread runs the
    front end and the decoders.  threaded=False decodes inside process().
    """

    MAX_QUEUE_BYTES = 128 << 20
    SEARCH_EVERY_S = 2.0
    IDLE_DROP_S = 90.0

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True):
        self.fs = float(fs)
        self.fe = _FrontEnd(self.fs)
        self._cal: dict = {}
        self._mk2a_ids: dict = {}
        self.channels: list[_Channel] = []
        self.search: list[dict] = []
        for c in channels:
            if _norm_type(c.get("type")) == "SEARCH":
                self.search.append(dict(c))
            else:
                self.channels.append(_Channel(self.fe, c, self._cal, self._mk2a_ids))
        self.fe.psd_on = bool(self.search)
        self.center = float(self.search[0]["center"]) if self.search else None
        self.carriers: list[dict] = []
        self._rejected: dict[float, float] = {}
        self._search_sig = 0.0
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._frames: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu = 0.0
        self._cpu_q = 0.0
        self._sig_s = 0.0
        self._removed_counts = {"syncs": 0, "frames": 0, "crc_errors": 0}
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="sonde", daemon=True)
            self._thread.start()

    # ---- radio thread ------------------------------------------------------------
    def process(self, iq) -> None:
        if iq is None or len(iq) == 0 or self._stop:
            return
        if self._thread is None:
            self._work(np.asarray(iq, np.complex64))
            return
        t0 = time.thread_time()
        x = np.array(iq, dtype=np.complex64, copy=True)
        with self._lock:
            self._q.append(x)
            self._q_bytes += x.nbytes
            if self._q_bytes > self.MAX_QUEUE_BYTES:
                while self._q and self._q_bytes > self.MAX_QUEUE_BYTES // 2:
                    it = self._q.popleft()
                    if isinstance(it, np.ndarray):
                        self._q_bytes -= it.nbytes
                        self.dropped += 1
                self._q.appendleft("gap")
            self._cpu_q += time.thread_time() - t0
            self._cv.notify()

    def gap(self) -> None:
        """Samples were lost (or the radio retuned) before the next block."""
        if self._stop:
            return
        if self._thread is None:
            self._do_gap()
            return
        with self._lock:
            self._q.append("gap")
            self._cv.notify()

    def _do_gap(self):
        self.fe.reset()
        for ch in self.channels:
            ch.reset()

    # ---- worker ----------------------------------------------------------------------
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
                if isinstance(item, np.ndarray):
                    self._q_bytes -= item.nbytes
                self._busy = True
            try:
                if isinstance(item, str):
                    self._do_gap()
                else:
                    self._work(item)
            except Exception:  # noqa: BLE001 - one bad block must not kill the receiver
                import traceback
                traceback.print_exc()
                self._do_gap()

    def _work(self, x: np.ndarray) -> None:
        t0 = time.thread_time()
        now = time.time()
        ys = self.fe.process(x)
        out = []
        for ch in list(self.channels):
            y = ys.get(ch.fe_id)
            if y is not None and y.size:
                out += ch.feed(y, now)
        self._sig_s += x.size / self.fs
        if self.search:
            self._search_sig += x.size / self.fs
            if self._search_sig >= self.SEARCH_EVERY_S:
                self._search_sig = 0.0
                self._do_search(now)
        self._cpu += time.thread_time() - t0
        if out:
            out.sort(key=lambda f: f["time"])
            with self._lock:
                self._frames += out

    def _do_search(self, now: float):
        psd = self.fe.take_psd()
        if psd is None:
            return
        found = []
        for sp in self.search:
            kind = str(sp.get("kind", "400"))
            for f, db in _detect(psd, self.fe.bin_hz, self.center, kind, sp.get("lo"), sp.get("hi")):
                found.append((f, db, kind))
        self.carriers = [{"freq": f, "level_db": round(db, 1), "kind": k} for f, db, k in found]
        for f in [k for k, t in self._rejected.items() if now - t > 600]:
            self._rejected.pop(f, None)
        for f, db, kind in found:
            tol = 150e3 if kind == "1680" else 12e3
            if any(abs(ch.freq - f) < tol for ch in self.channels):
                continue
            if any(abs(r - f) < tol for r in self._rejected):
                continue
            if sum(1 for ch in self.channels if ch.dynamic) >= MAX_DYNAMIC:
                break
            cfg = {"freq": f, "freq_offset": f - self.center, "type": "MK2A" if kind == "1680" else "auto"}
            ch = _Channel(self.fe, cfg, self._cal, self._mk2a_ids, dynamic=True)
            ch.now = now
            self.channels.append(ch)
        # drop dynamic channels that never decoded / stopped decoding and no longer show a carrier
        for ch in list(self.channels):
            if not ch.dynamic:
                continue
            last = ch.last_ok if ch.last_ok is not None else ch.created
            visible = any(abs(ch.freq - f) < (150e3 if k == "1680" else 12e3) for f, _, k in found)
            if now - last > self.IDLE_DROP_S and not visible or now - last > 4 * self.IDLE_DROP_S:
                if ch.last_ok is None:
                    self._rejected[ch.freq] = now
                for k in self._removed_counts:
                    self._removed_counts[k] += ch.counts.get(k, 0)
                self.fe.remove_channel(ch.fe_id)
                self.channels.remove(ch)

    # ---- GUI side ------------------------------------------------------------------
    def take_frames(self) -> list[dict]:
        with self._lock:
            out, self._frames = self._frames, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued has been decoded (threaded mode)."""
        if self._thread is None:
            return
        t_end = time.monotonic() + timeout
        with self._cv:
            while (self._q or self._busy) and time.monotonic() < t_end:
                self._cv.wait(0.05)

    def stats(self) -> dict:
        chans = []
        for ch in list(self.channels):
            d = dict(ch.counts)
            d.update(freq=ch.freq, freq_offset=ch.offset, type=ch.detected or ch.type, dynamic=ch.dynamic,
                     snr_db=None if ch.last_snr is None else round(ch.last_snr, 1),
                     offset_hz=None if ch.last_offset_hz is None else round(ch.last_offset_hz),
                     last_ok=ch.last_ok,
                     cpu_s_per_s=round(ch.cpu / ch.sig_s, 4) if ch.sig_s > 0 else 0.0)
            chans.append(d)
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        tot = {k: sum(c[k] for c in chans) + self._removed_counts.get(k, 0) for k in ("syncs", "frames", "crc_errors")}
        return {"channels": chans,
                "carriers": list(self.carriers),
                "searching": bool(self.search),
                **tot,
                "cpu_s_per_s": round((self._cpu + self._cpu_q) / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                "signal_s": round(self._sig_s, 2),
                "backlog_s": round(backlog, 3),
                "dropped_blocks": self.dropped}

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


# =============================================================================
# modulators (tests and the app's simulator)
# =============================================================================
def _gfsk_into(out: np.ndarray, start: int, bits, baud: float, fs: float, dev: float, bt: float,
               offset: float, amp: float = 1.0, phase0: float = 0.0) -> float:
    """Adds a GFSK burst of `bits` (1 = +dev) starting at sample `start`; returns the end phase."""
    bits = np.asarray(bits, dtype=np.float64)
    os_ = 16
    nrz = np.repeat(2.0 * bits - 1.0, os_)
    if bt:
        sigma = math.sqrt(math.log(2)) / (2 * math.pi * bt) * os_
        k = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
        g = np.exp(-0.5 * (k / sigma) ** 2)
        nrz = np.convolve(nrz, g / g.sum(), mode="same")
    n = int(math.ceil(len(bits) * fs / baud))
    n = min(n, out.size - start)
    if n <= 0:
        return phase0
    grid = np.arange(nrz.size)
    ph0 = phase0
    for a in range(0, n, 1 << 20):                  # in chunks: bursts at 8 Msps are millions of samples
        b = min(n, a + (1 << 20))
        t_sym = np.arange(a, b) * (baud / fs * os_)
        fr = np.interp(t_sym, grid, nrz) * dev + offset
        ph = ph0 + (2 * np.pi / fs) * np.cumsum(fr)
        ph0 = float(ph[-1])
        out[start + a:start + b] += (amp * np.exp(1j * ph)).astype(np.complex64)
    return ph0


def _noise(n: int, snr_db: float | None, fs: float, sig_bw: float, rng) -> np.ndarray:
    if snr_db is None:
        return np.zeros(n, np.complex64)
    p_n = (fs / sig_bw) * 10 ** (-snr_db / 10)          # noise power in fs for the requested SNR in sig_bw
    s = np.float32(math.sqrt(p_n / 2))
    out = np.empty(n, np.complex64)
    out.real = rng.standard_normal(n, dtype=np.float32) * s
    out.imag = rng.standard_normal(n, dtype=np.float32) * s
    return out


def rs41_modulate(frames: list[bytes], fs: float, offset_hz: float = 0.0, period_s: float = 1.0,
                  start_s: float = 0.05, h: float = 0.8, bt: float = 0.5, amp: float = 1.0,
                  total_s: float | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """IQ (complex64 at fs) of RS41 frames (scrambled bytes, e.g. sonde_rs41.build_frame()), one per
    period: 320-bit 0101 preamble, then the frame; the transmitter is quiet in between.
    Pass `out` to add into an existing buffer."""
    n_total = int(round((total_s if total_s is not None else start_s + len(frames) * period_s) * fs))
    if out is None:
        out = np.zeros(n_total, np.complex64)
    pre = np.tile([0, 1], 160)
    dev = h * R41.BAUD / 2
    for i, fr in enumerate(frames):
        bits = np.concatenate((pre, R41.frame_bits(fr)))
        s0 = int(round((start_s + i * period_s) * fs))
        _gfsk_into(out, s0, bits, R41.BAUD, fs, dev, bt, offset_hz, amp, phase0=1.234 * i)
    return out


def lms6_modulate(frames: list[bytes], fs: float, offset_hz: float = 0.0, h: float = 0.9, bt: float = 0.5,
                  amp: float = 1.0, total_s: float | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """IQ of an LMS6-400 transmission carrying `frames` (sonde_lms6.build_lms6_frame()), continuous."""
    bits = L6.lms6_stream_bits(frames)
    n = int(math.ceil(len(bits) * fs / L6.LMS6_BAUD))
    if out is None:
        out = np.zeros(int(round(total_s * fs)) if total_s else n + int(0.1 * fs), np.complex64)
    _gfsk_into(out, int(0.02 * fs), bits, L6.LMS6_BAUD, fs, h * L6.LMS6_BAUD / 2, bt, offset_hz, amp)
    return out


def mk2a_modulate(frames: list[bytes], fs: float, offset_hz: float = 0.0, dev: float = 50e3, amp: float = 1.0,
                  out: np.ndarray | None = None) -> np.ndarray:
    """IQ of an LMS6-1680 transmission: idle 0xCA bytes, then each frame (from 0x24 0x52 on)."""
    data = bytearray(b"\xca" * 12)
    for f in frames:
        data += b"\xca\xca\xca" + bytes(f) + b"\xca" * 8
    bits = L6.bytes_8n1(bytes(data))
    n = int(math.ceil(len(bits) * fs / L6.MK2A_BAUD))
    if out is None:
        out = np.zeros(n + int(0.05 * fs), np.complex64)
    _gfsk_into(out, int(0.01 * fs), bits, L6.MK2A_BAUD, fs, dev, 0.0, offset_hz, amp)
    return out


def sim_flight(t: float, lat0: float = 41.6, lon0: float = -88.1, alt0: float = 200.0,
               burst_alt: float = 30000.0, ascent: float = 5.0, descent_sl: float = 5.0) -> dict:
    """Position/velocity of a simulated balloon t seconds after launch (simple winds, drifting east)."""
    t_burst = (burst_alt - alt0) / ascent

    def wind(h):
        return 5.0 + 25.0 * math.exp(-((h - 11000.0) / 4000.0) ** 2), 1.5

    H = 7200.0
    if t <= t_burst:
        alt, vu = alt0 + ascent * t, ascent
    else:
        td = t - t_burst
        # v(h) = descent_sl * exp(h / 2H): integrate dh/dt = -v
        k = 2 * H
        e = math.exp(-burst_alt / k) + descent_sl * td / k
        alt = max(alt0, -k * math.log(e)) if e > 0 else alt0
        vu = -descent_sl * math.exp(alt / k) if alt > alt0 else 0.0
    # horizontal drift: integrate wind over altitude history (coarse)
    east = north = 0.0
    steps = 60
    for i in range(steps):
        tt = (i + 0.5) * t / steps
        if tt <= t_burst:
            hh = alt0 + ascent * tt
        else:
            e = math.exp(-burst_alt / (2 * H)) + descent_sl * (tt - t_burst) / (2 * H)
            hh = max(alt0, -2 * H * math.log(e))
        if hh <= alt0 and tt > t_burst:
            break
        we, wn = wind(hh)
        east += we * t / steps
        north += wn * t / steps
    ve, vn = wind(alt) if alt > alt0 or t <= t_burst else (0.0, 0.0)
    lat = lat0 + north / 111320.0
    lon = lon0 + east / (111320.0 * math.cos(math.radians(lat0)))
    return {"lat": lat, "lon": lon, "alt": alt, "ve": ve, "vn": vn, "vu": vu}


def simulate_rs41(fs: float, seconds: float, offset_hz: float = 0.0, serial: str = "W1234567",
                  t_launch: float = 0.0, snr_db: float | None = 20.0, seed: int = 1, **flight) -> np.ndarray:
    """IQ of a simulated RS41 in flight: frames 1/s from t_launch seconds after launch."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    out = _noise(n, snr_db, fs, 10e3, rng)
    cal = R41.sim_calibration()
    frames = []
    now = time.time()
    for i in range(int(seconds)):
        st = sim_flight(t_launch + i, **flight)
        temp = 15.0 - 6.5 * min(st["alt"], 11000) / 1000.0
        frames.append(R41.build_frame(serial, int(t_launch + i) + 1, st["lat"], st["lon"], st["alt"], st["ve"],
                                      st["vn"], st["vu"], temp=temp, rh=40.0, cal=cal, gps_time=now + i,
                                      descending=st["vu"] < 0))
    rs41_modulate(frames, fs, offset_hz, out=out, total_s=seconds)
    return out


class SondeSimulator:
    """Streams simulated RS41 sondes for the app's simulator: read(n) returns the next n samples.

    sondes: [{"freq_offset": Hz from the IQ centre, "serial": "S1234567", "t_launch": seconds since
    launch at the start, optional "lat0"/"lon0"/"burst_alt"}]; one frame per second each.
    """

    def __init__(self, fs: float, sondes: list[dict], snr_db: float | None = 20.0, seed: int = 7):
        self.fs = float(fs)
        self.sondes = [dict(s) for s in sondes]
        self.snr_db = snr_db
        self.rng = np.random.default_rng(seed)
        self.cal = R41.sim_calibration()
        self.sec = 0
        self.buf = np.zeros(0, np.complex64)

    def _second(self) -> np.ndarray:
        n = int(round(self.fs))
        x = _noise(n, self.snr_db, self.fs, 10e3, self.rng)
        now = time.time()
        for k, sd in enumerate(self.sondes):
            t = float(sd.get("t_launch", 0.0)) + self.sec
            fl = {key: sd[key] for key in ("lat0", "lon0", "alt0", "burst_alt") if key in sd}
            st = sim_flight(t, **fl)
            temp = 15.0 - 6.5 * min(st["alt"], 11000.0) / 1000.0
            fr = R41.build_frame(sd.get("serial", f"S{k:07d}"), int(t) + 1, st["lat"], st["lon"], st["alt"],
                                 st["ve"], st["vn"], st["vu"], temp=temp, rh=40.0, cal=self.cal, gps_time=now,
                                 descending=st["vu"] < 0)
            rs41_modulate([fr], self.fs, float(sd.get("freq_offset", 0.0)), start_s=0.05 + 0.3 * (k % 3),
                          out=x, total_s=1.0)
        self.sec += 1
        return x

    def read(self, n: int) -> np.ndarray:
        while self.buf.size < n:
            self.buf = np.concatenate((self.buf, self._second()))
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


# =============================================================================
# tracker
# =============================================================================
_H_SCALE = 7200.0          # density scale height for the parachute descent model (m)


def _move(lat: float, lon: float, east_m: float, north_m: float) -> tuple[float, float]:
    lat2 = lat + north_m / 111320.0
    lon2 = lon + east_m / (111320.0 * max(0.05, math.cos(math.radians(lat))))
    return lat2, ((lon2 + 180) % 360) - 180


class SondeTracker:
    """Collects decoded frames per sonde: track, ascent/descent state, burst, predicted landing."""

    MAX_TRACK = 20000
    LANDED_S = 45.0
    LOST_S = 600.0

    def __init__(self):
        self.lock = threading.RLock()
        self.sondes: dict[str, dict] = {}
        self.version = 0
        self.counts = {"frames": 0, "bad": 0, "sondes": 0}
        self.log: deque = deque(maxlen=500)
        self._log_seq = 0

    def clear(self) -> None:
        with self.lock:
            self.sondes.clear()
            self.counts = {"frames": 0, "bad": 0, "sondes": 0}
            self.log.clear()
            self.version += 1

    def _note(self, t: float, text: str) -> None:
        self._log_seq += 1
        self.log.append({"seq": self._log_seq, "time": t, "text": text})

    def handle(self, f: dict) -> None:
        with self.lock:
            if not f.get("crc_ok") or not f.get("serial"):
                self.counts["bad"] += 1
                return
            now = float(f.get("time") or time.time())
            sn = str(f["serial"])
            s = self.sondes.get(sn)
            if s is None:
                s = self.sondes[sn] = {
                    "serial": sn, "type": f.get("type"), "subtype": f.get("subtype") or f.get("type"),
                    "first_seen": now, "last_seen": None, "frames": 0, "track": [], "state": "unknown", "max_alt": None,
                    "burst_alt": None, "burst_time": None, "landed_at": None, "prediction": None,
                    "winds": {}, "ground_alt": None, "_still_since": None, "_vv": deque(maxlen=15),
                    "_seen_up": False,
                    "_last_fn": None}
                self.counts["sondes"] += 1
                self._note(now, f"New sonde {sn} ({f.get('subtype') or f.get('type')})"
                           + (f" on {f['freq'] / 1e6:.3f} MHz" if f.get("freq") and f["freq"] > 1e6 else ""))
            if f.get("frame_no") is not None and f.get("frame_no") == s["_last_fn"] and s["last_seen"] and \
                    now - s["last_seen"] < 3:
                return                                     # same frame heard twice
            s["_last_fn"] = f.get("frame_no")
            self.counts["frames"] += 1
            s["frames"] += 1
            s["last_seen"] = now
            if f.get("subtype"):
                s["subtype"] = f["subtype"]
            for k in ("frame_no", "freq", "snr_db", "temp_C", "humidity", "pressure_hPa", "sats", "batt_V",
                      "burst_timer", "sonde_freq", "gps_time"):
                if f.get(k) is not None:
                    s[k] = f[k]
            if f.get("lat") is None:
                self.version += 1
                return
            lat, lon, alt = float(f["lat"]), float(f["lon"]), float(f["alt_m"])
            vv = float(f.get("vel_v_ms") or 0.0)
            s.update(lat=lat, lon=lon, alt_m=alt, vel_h_ms=f.get("vel_h_ms"), heading=f.get("heading"), vel_v_ms=vv)
            tr = s["track"]
            tr.append((now, lat, lon, alt))
            if len(tr) > self.MAX_TRACK:
                del tr[1:len(tr) // 2:2]                   # thin the older half
            if s["ground_alt"] is None:
                s["ground_alt"] = alt if alt < 2500 and abs(vv) < 8 else 0.0
            s["_vv"].append(vv)
            vvs = sorted(s["_vv"])
            vv_med = vvs[len(vvs) // 2]
            prev_state = s["state"]
            if s["max_alt"] is None or alt > s["max_alt"]:
                s["max_alt"] = alt
            # winds during ascent, 500 m layers
            if vv_med > 1.0 and f.get("vel_h_ms") is not None and f.get("heading") is not None:
                hd = math.radians(float(f["heading"]))
                ve, vn = float(f["vel_h_ms"]) * math.sin(hd), float(f["vel_h_ms"]) * math.cos(hd)
                layer = int(alt // 500)
                w = s["winds"].setdefault(layer, [0.0, 0.0, 0])
                w[0] += ve
                w[1] += vn
                w[2] += 1
            state = prev_state
            if vv_med > 1.5:
                state = "ascending"
                s["_seen_up"] = True
                s["_still_since"] = None
            elif vv_med < -2.0:
                state = "descending"
                s["_still_since"] = None
                if s["burst_alt"] is None and s["_seen_up"] and (s["max_alt"] or 0) - alt > 150:
                    s["burst_alt"] = s["max_alt"]
                    s["burst_time"] = now
                    self._note(now, f"{sn}: burst at {s['burst_alt']:.0f} m")
            elif abs(vv_med) < 1.0 and prev_state in ("descending", "landed"):
                if s["_still_since"] is None:
                    s["_still_since"] = now
                if now - s["_still_since"] >= self.LANDED_S and prev_state != "landed":
                    state = "landed"
                    s["landed_at"] = (lat, lon, alt)
                    self._note(now, f"{sn}: landed near {lat:.5f}, {lon:.5f}")
            s["state"] = state
            s["prediction"] = self._predict(s)
            self.version += 1

    # ---------------------------------------------------------------------------------
    def _wind_at(self, s: dict, h: float, fallback: tuple[float, float]) -> tuple[float, float]:
        w = s["winds"].get(int(h // 500))
        if w and w[2]:
            return w[0] / w[2], w[1] / w[2]
        return fallback

    def _predict(self, s: dict) -> dict | None:
        if s.get("lat") is None:
            return None
        lat, lon, alt = s["lat"], s["lon"], s["alt_m"]
        ground = s.get("ground_alt") or 0.0
        hv = s.get("vel_h_ms") or 0.0
        hd = math.radians(s.get("heading") or 0.0)
        cur = (hv * math.sin(hd), hv * math.cos(hd))
        if s["state"] == "landed":
            return {"lat": lat, "lon": lon, "time": s.get("_still_since"), "kind": "landed"}
        if s["state"] == "descending":
            v_now = max(1.0, -float(s.get("vel_v_ms") or -5.0))
            vvs = list(s["_vv"])
            if vvs:
                v_now = max(1.0, -sum(vvs[-5:]) / len(vvs[-5:]))
            k = 2 * _H_SCALE
            v_sl = v_now * math.exp(-alt / k)                 # sea-level equivalent rate
            t_total = 0.0
            east = north = 0.0
            h = alt
            step = 250.0
            while h > ground:
                dz = min(step, h - ground)
                hm = h - dz / 2
                v = max(0.5, v_sl * math.exp(hm / k))
                dt = dz / v
                we, wn = self._wind_at(s, hm, cur) if s["winds"] else cur
                east += we * dt
                north += wn * dt
                t_total += dt
                h -= dz
            plat, plon = _move(lat, lon, east, north)
            return {"lat": plat, "lon": plon, "time": s["last_seen"] + t_total, "kind": "descent",
                    "descent_rate_sl": round(v_sl, 1)}
        if s["state"] == "ascending":
            burst = max(30000.0, alt + 1000.0)
            v_up = max(1.0, float(s.get("vel_v_ms") or 5.0))
            east = north = 0.0
            t_total = 0.0
            h = alt
            while h < burst:                                   # rest of the ascent at the current wind
                dz = min(500.0, burst - h)
                dt = dz / v_up
                east += cur[0] * dt
                north += cur[1] * dt
                t_total += dt
                h += dz
            k = 2 * _H_SCALE
            v_sl = 5.0
            while h > ground:
                dz = min(250.0, h - ground)
                hm = h - dz / 2
                dt = dz / max(0.5, v_sl * math.exp(hm / k))
                we, wn = self._wind_at(s, hm, cur)
                east += we * dt
                north += wn * dt
                t_total += dt
                h -= dz
            plat, plon = _move(lat, lon, east, north)
            return {"lat": plat, "lon": plon, "time": s["last_seen"] + t_total, "kind": "assumed burst",
                    "burst_alt": burst}
        return None

    # ---------------------------------------------------------------------------------
    def _public(self, s: dict, now: float, track: bool = True) -> dict:
        d = {k: v for k, v in s.items() if not k.startswith("_") and k not in ("track", "winds")}
        st = d["state"]
        if st not in ("landed",) and now - (s.get("last_seen") or now) > self.LOST_S:
            d["status"] = "lost" if st != "descending" else "lost (descending)"
        else:
            d["status"] = st
        if track:
            d["track"] = [list(p) for p in s["track"]]
        return d

    def snapshot(self, track: bool = True) -> list[dict]:
        now = time.time()
        with self.lock:
            out = [self._public(s, now, track) for s in self.sondes.values()]
        out.sort(key=lambda d: -(d.get("last_seen") or 0))
        return out

    def positions(self) -> list[dict]:
        """For the map: the newest position of each sonde, its track and the predicted landing."""
        now = time.time()
        out = []
        with self.lock:
            for s in self.sondes.values():
                if s.get("lat") is None:
                    continue
                p = s.get("prediction")
                out.append({"id": s["serial"], "serial": s["serial"], "type": s.get("subtype") or s.get("type"),
                            "lat": s["lat"], "lon": s["lon"], "alt": s.get("alt_m"),
                            "last_heard": s.get("last_seen"), "state": self._public(s, now, False)["status"],
                            "track": [(p_[1], p_[2]) for p_ in s["track"]],
                            "landing": (p["lat"], p["lon"]) if p else None,
                            "landing_kind": p["kind"] if p else None})
        return out

    def log_since(self, seq: int) -> list[dict]:
        with self.lock:
            return [e for e in self.log if e["seq"] > seq]
