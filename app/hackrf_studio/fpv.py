"""Analog FPV drone video: channel tables and an FM NTSC/PAL composite decoder.

Hobby FPV transmitters send the camera picture as analog composite video
(NTSC or PAL) frequency-modulated onto a carrier.  `VideoDecoder` takes the
HackRF's IQ (16-20 Msps; PAL colour wants 20), FM-demodulates the newest
frame's worth of samples, finds line and field sync, normalises the levels
from sync tip and back porch and weaves the two fields into a 4:3 picture
(640x480 NTSC, 768x576 PAL; black and white, or colour with color=True).

How a chunk is decoded (`VideoDecoder.decode`):

1. FM discriminator: angle(x[n] * conj(x[n-1])), rotated by -offset_hz.
2. One real FFT of the discriminator output; band-limited copies are made
   from it by truncating the spectrum: a ~2 MHz "sync" signal at ~5 Msps, a
   ~4.5 MHz luma signal at ~10 Msps (this also removes the 5.5-6.5 MHz audio
   subcarrier and most of the FM noise, which rises with frequency) and, for
   colour, the chroma band shifted down from the colour subcarrier.
3. Sync polarity and standard: the sync slicer runs on both polarities; the
   right one gives ~4.7 us pulses one line apart (63.556 us NTSC, 64 us PAL)
   plus equalising/broad pulses half a line apart.  The spacing picks the
   standard.
4. Line flywheel: a robust least-squares fit of the leading edges against line
   number, refined per line by an edge search around the prediction and
   smoothed over ~31 lines, so missing or noisy pulses are bridged.
5. Field sync: the fraction of time at sync level in each half line is folded
   modulo one field and matched against the broad-pulse pattern; whether the
   broad pulses start on a line or mid-line gives the field parity.  If field
   sync is missed the previous field position is carried forward.
6. Levels from sync tip and back porch (medians over all lines, smoothed
   between frames); every active line is resampled to a fixed width and
   written to its row of the frame (field weave).  Colour: per-line burst
   phase (PAL: with the +-45 degree swing deciding the V sign), automatic
   colour gain from the burst amplitude, colour killer when there is no burst.

`process()` only copies IQ into a ring buffer; a worker thread decodes the
newest contiguous frame's worth of samples at up to `max_fps` frames per
second and skips stale data when it falls behind.  The optional audio
subcarrier (`audio_subcarrier_hz`, e.g. 6.5e6) is demodulated from every
sample and read with `take_audio()`.

Receive only: `test_pattern`, `composite_video` and `fm_video_modulate` exist to
make test signals for the self-tests and the simulator.
"""
from __future__ import annotations

import cmath
import math
import threading
import time
from collections import deque

import numpy as np
from scipy import fft as sfft
from scipy import signal

from . import accel

# --------------------------------------------------------------------------
# Channel tables
# --------------------------------------------------------------------------


def _chans(prefix: str, mhz: tuple, numbered: bool = True) -> list[tuple[str, float]]:
    if numbered:
        return [(f"{prefix}{i + 1}", f * 1e6) for i, f in enumerate(mhz)]
    return [(f"{prefix} {f}", f * 1e6) for f in mhz]


BANDS: dict[str, list[tuple[str, float]]] = {
    "5.8G Band A": _chans("A", (5865, 5845, 5825, 5805, 5785, 5765, 5745, 5725)),
    "5.8G Band B": _chans("B", (5733, 5752, 5771, 5790, 5809, 5828, 5847, 5866)),
    "5.8G Band E": _chans("E", (5705, 5685, 5665, 5645, 5885, 5905, 5925, 5945)),
    "5.8G Fatshark/ImmersionRC": _chans("F", (5740, 5760, 5780, 5800, 5820, 5840, 5860, 5880)),
    "5.8G Raceband": _chans("R", (5658, 5695, 5732, 5769, 5806, 5843, 5880, 5917)),
    "5.8G Lowband": _chans("L", (5333, 5373, 5413, 5453, 5493, 5533, 5573, 5613)),
    "3.3G Set A": _chans("3.3A", (3320, 3345, 3370, 3395, 3420, 3445, 3470, 3495)),
    "3.3G Set B": _chans("3.3B", (3310, 3330, 3355, 3380, 3405, 3430, 3455, 3480)),
    "3.3G 20 MHz spacing": _chans("3.3G", (3330, 3350, 3370, 3390, 3410, 3430, 3450, 3470), False),
    "2.4G 4-ch": _chans("2.4G", (2414, 2432, 2450, 2468), False),
    "2.4G 8-ch": _chans("2.4G", (2370, 2390, 2410, 2430, 2450, 2470, 2490, 2510), False),
    "1.2-1.3G": _chans("1.2G", (1010, 1040, 1080, 1100, 1120, 1140, 1160, 1200, 1240, 1258, 1280,
                                1320, 1360), False),
    "900 MHz": _chans("0.9G", (910, 980), False),
}

BAND_RANGES: dict[str, tuple[float, float]] = {
    "900 MHz": (860e6, 1000e6),
    "1.2–1.3 GHz": (1000e6, 1400e6),
    "2.4 GHz": (2350e6, 2530e6),
    "3.3 GHz": (3250e6, 3520e6),
    "5.8 GHz": (5300e6, 5960e6),
}

# band name -> its BAND_RANGES group
BAND_GROUP: dict[str, str] = {
    name: next((g for g, (lo, hi) in BAND_RANGES.items() if lo <= chans[0][1] < hi), "")
    for name, chans in BANDS.items()
}


def all_channels() -> list[tuple[str, str, float]]:
    """Every channel as (band, label, Hz), in table order."""
    return [(band, label, hz) for band, chans in BANDS.items() for label, hz in chans]


def find_channel(hz: float, tol: float = 3e6) -> tuple[str, str] | None:
    """(band, label) of the channel nearest `hz` if within `tol` (first in table order on ties)."""
    best, best_d = None, float(tol)
    for band, label, f in all_channels():
        d = abs(f - hz)
        if d < best_d or (best is None and d <= best_d):
            best, best_d = (band, label), d
    return best


# --------------------------------------------------------------------------
# Video standards
# --------------------------------------------------------------------------
NONE, HSYNC, EQ, BROAD = 0, 1, 2, 3


class _Spec:
    """Timing and levels of one composite standard.

    Composite levels are normalised 0 = sync tip, 1 = peak white.  `y_black`
    and `y_white` are in units of the sync depth above blanking (what the
    decoder measures).  Half-line index hl = 2*(line-1) (+1 for the second
    half); `pulses[hl]` is the sync pulse that starts that half line.
    """

    def __init__(self, name, lines, fh, eq_w, a0, front, tip_win, blank_win, rows, width,
                 lvl_blank, lvl_black, v1, nbroad, field1, field2, field1_top):
        self.name = name
        self.lines = lines
        self.H = 1.0 / fh
        self.fps = fh / lines
        self.hsync_w = 4.7e-6
        self.eq_w = eq_w
        self.broad_w = self.H / 2 - 4.7e-6
        self.a0 = a0                         # active video start after the sync leading edge
        self.adur = self.H - a0 - front      # active video duration
        self.tip_win = tip_win
        self.blank_win = blank_win
        self.rows, self.width = rows, width
        self.lvl_blank, self.lvl_black, self.lvl_white = lvl_blank, lvl_black, 1.0
        depth = lvl_blank
        self.y_black = (lvl_black - lvl_blank) / depth
        self.y_white = (1.0 - lvl_blank) / depth
        self.v1 = v1                          # hl of the first broad pulse of field 1
        self.v2 = v1 + lines                  # ... and of field 2
        self.nbroad = nbroad
        self.pulses = np.zeros(2 * lines, np.int8)
        # line number (1-based) -> output row, -1 outside the picture
        self.row_of_line = np.full(lines + 1, -1, np.int32)
        f1 = np.arange(field1[0], field1[1] + 1)
        f2 = np.arange(field2[0], field2[1] + 1)
        top, bot = (f1, f2) if field1_top else (f2, f1)
        self.row_of_line[top] = 2 * np.arange(top.size)
        self.row_of_line[bot] = 2 * np.arange(bot.size) + 1
        self.widths = np.array([0.0, self.hsync_w, self.eq_w, self.broad_w])
        # colour: subcarrier, burst window (after the sync leading edge), chroma scale
        if name == "NTSC":
            self.fsc = 315e6 / 88.0
            self.burst = (5.3e-6, 9.0 / self.fsc)
            self.chroma_amp = 92.5 / 140.0       # U/V (0..1 picture units) -> composite units
            self.burst_amp = 20.0 / 140.0
        else:
            self.fsc = 4433618.75
            self.burst = (5.6e-6, 10.0 / self.fsc)
            self.chroma_amp = 0.7
            self.burst_amp = 0.15
        self.pal = name == "PAL"


def _build_specs() -> dict[str, _Spec]:
    ntsc = _Spec("NTSC", 525, 4.5e6 / 286, 2.3e-6, 9.4e-6, 1.5e-6, (1.0e-6, 3.7e-6), (5.4e-6, 9.1e-6),
                 480, 640, 40 / 140, 47.5 / 140, 6, 6, (23, 262), (285, 524), False)
    p = ntsc.pulses
    p[0:6] = EQ
    p[6:12] = BROAD
    p[12:18] = EQ
    p[18:525:2] = HSYNC          # lines 10..263
    p[525:531] = EQ              # 263.5 .. 266
    p[531:537] = BROAD           # 266.5 .. 269
    p[537:543] = EQ              # 269.5 .. 272
    p[544:1050:2] = HSYNC        # lines 273..525
    pal = _Spec("PAL", 625, 15625.0, 2.35e-6, 10.4e-6, 1.65e-6, (1.0e-6, 3.7e-6), (5.5e-6, 10.1e-6),
                576, 768, 0.3, 0.3, 0, 5, (23, 310), (336, 623), True)
    p = pal.pulses
    p[0:5] = BROAD               # 1 .. 3
    p[5:10] = EQ                 # 3.5 .. 5.5
    p[10:620:2] = HSYNC          # lines 6..310
    p[620:625] = EQ              # 311 .. 313
    p[625:630] = BROAD           # 313.5 .. 315.5
    p[630:635] = EQ              # 316 .. 318
    p[636:1245:2] = HSYNC        # lines 319..623
    p[1245:1250] = EQ            # 623.5 .. 625.5
    return {"NTSC": ntsc, "PAL": pal}


SPECS = _build_specs()


def _spec(standard: str) -> _Spec:
    s = str(standard).upper()
    if s not in SPECS:
        raise ValueError(f"unknown video standard {standard!r} (use 'NTSC' or 'PAL')")
    return SPECS[s]


# --------------------------------------------------------------------------
# Test pattern and modulator (self-tests and simulator only)
# --------------------------------------------------------------------------
_TP_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _tp_base(width: int, height: int):
    key = (width, height)
    if key in _TP_CACHE:
        return _TP_CACHE[key]
    img = np.full((height, width), 40, np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]
    # step wedge of 8 gray bars across the top 38 %
    bar_h = int(height * 0.38)
    levels = np.linspace(255, 0, 8).round().astype(np.uint8)
    img[:bar_h] = levels[np.minimum(xx[:bar_h] * 8 // width, 7)]
    # circle and crosshair in the lower part
    cy, cx = height * 0.68, width / 2.0
    rad = height * 0.27
    r = np.hypot(yy - cy, xx - cx)
    lower = yy >= bar_h + 4
    img[lower & (np.abs(r - rad) < max(1.5, height / 160))] = 235
    t = max(1, height // 240)
    img[lower & (np.abs(yy - cy) <= t) & (np.abs(xx - cx) <= rad * 1.15)] = 235
    img[lower & (np.abs(xx - cx) <= t) & (np.abs(yy - cy) <= rad * 1.15)] = 235
    # thin border
    b = max(2, height // 120)
    img[:b] = img[-b:] = 128
    img[:, :b] = img[:, -b:] = 128
    # radar hand: sample distances along one radius
    s = np.linspace(0.0, rad * 0.95, int(rad))
    _TP_CACHE[key] = (img, s, np.array([cy, cx]))
    return _TP_CACHE[key]


def test_pattern(t: float, width: int = 640, height: int = 480) -> np.ndarray:
    """Live-looking B/W test picture: gray bars, circle and crosshair, a white box
    bouncing left-right (4 s period) and a sweeping radar hand (2 s per turn)."""
    width, height = int(width), int(height)
    base, s, (cy, cx) = _tp_base(width, height)
    img = base.copy()
    bw, bh = max(4, width // 10), max(4, height // 8)
    ph = (float(t) / 4.0) % 1.0
    x0 = int(round((1.0 - abs(2.0 * ph - 1.0)) * (width - bw)))
    y0 = int(height * 0.42)
    img[y0:y0 + bh, x0:x0 + bw] = 255
    ang = 2.0 * math.pi * float(t) / 2.0
    ys = np.clip(np.rint(cy - s * math.cos(ang)).astype(np.intp), 0, height - 1)
    xs = np.clip(np.rint(cx + s * math.sin(ang)).astype(np.intp), 0, width - 1)
    img[ys, xs] = 255
    img[ys, np.minimum(xs + 1, width - 1)] = 255
    return img


def _vresize(a: np.ndarray, rows: int) -> np.ndarray:
    h = a.shape[0]
    if h == rows:
        return a
    y = (np.arange(rows) + 0.5) * h / rows - 0.5
    i0 = np.clip(np.floor(y).astype(np.intp), 0, h - 1)
    i1 = np.minimum(i0 + 1, h - 1)
    f = np.clip(y - i0, 0.0, 1.0).astype(np.float32).reshape((-1,) + (1,) * (a.ndim - 1))
    return a[i0] * (1 - f) + a[i1] * f


def _picture_levels(frame: np.ndarray, sp: _Spec):
    """Frame (HxW gray or HxWx3 RGB uint8) -> composite luma levels (rows x W, float32) and,
    for RGB, band-limited (U, V) planes in picture units (None for gray)."""
    a = np.clip(_vresize(np.asarray(frame, np.float32), sp.rows), 0.0, 255.0) / 255.0
    uv = None
    if a.ndim == 3 and a.shape[2] >= 3:
        rgb = a[..., :3]
        y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        u = 0.492 * (rgb[..., 2] - y)
        v = 0.877 * (rgb[..., 0] - y)
        k = np.hanning(max(3, int(round(a.shape[1] / 100.0)) * 2 + 1)).astype(np.float32)
        k /= k.sum()                                   # ~1.3 MHz chroma bandwidth
        uv = (signal.oaconvolve(u, k[None, :], mode="same", axes=1).astype(np.float32),
              signal.oaconvolve(v, k[None, :], mode="same", axes=1).astype(np.float32))
    elif a.ndim == 3:
        y = a[..., 0]
    else:
        y = a
    return (sp.lvl_black + (sp.lvl_white - sp.lvl_black) * y).astype(np.float32), uv


def composite_video(frames: list[np.ndarray], fs: float, standard: str = "NTSC") -> np.ndarray:
    """Band-limited composite (0 = sync tip, 1 = peak white) at `fs`, starting at line 1 of field 1.

    Equalising pulses, serrated broad pulses and the half-line interlace offset
    follow the standard; field 1 lines 23..262 (NTSC) / 23..310 (PAL) carry the
    picture rows they interleave with.  Gray frames give a black-and-white
    signal; RGB frames (HxWx3) add colour (NTSC, or PAL with its line-alternating
    V axis and swinging burst).
    """
    sp = _spec(standard)
    fs = float(fs)
    planes = [_picture_levels(f, sp) for f in frames]
    pics = np.stack([p[0] for p in planes])                        # (nf, rows, W)
    nf, rows, win = pics.shape
    colour = any(p[1] is not None for p in planes)
    n = int(round(nf * sp.lines * sp.H * fs))
    t = np.arange(n, dtype=np.float64) * (1.0 / fs)
    half = sp.H / 2.0
    hl_abs = (t * (1.0 / half)).astype(np.int64)
    tau_h = t - hl_abs * half                                     # time into the half line
    hl = hl_abs % (2 * sp.lines)
    comp = np.full(n, sp.lvl_blank, np.float32)
    line_abs = hl_abs >> 1
    row = sp.row_of_line[(hl >> 1) + 1]
    x = (t - line_abs * sp.H - sp.a0) * (win / sp.adur) - 0.5      # picture column
    act = (row >= 0) & (x > -0.5) & (x < win - 0.5)
    xa = x[act]
    i0 = np.clip(np.floor(xa).astype(np.int64), 0, win - 1)
    fr = np.clip(xa - i0, 0.0, 1.0).astype(np.float32)
    base = (np.minimum(line_abs[act] // sp.lines, nf - 1) * rows + row[act]) * win
    flat = pics.reshape(-1)
    i1 = np.minimum(i0 + 1, win - 1)
    comp[act] = flat[base + i0] * (1 - fr) + flat[base + i1] * fr
    if colour:
        # chroma: U sin(wt) + V cos(wt) on a continuous subcarrier (PAL: V flips every line)
        zero = np.zeros((rows, win), np.float32)
        us = np.stack([p[1][0] if p[1] is not None else zero for p in planes]).reshape(-1)
        vs = np.stack([p[1][1] if p[1] is not None else zero for p in planes]).reshape(-1)
        wt = (2.0 * np.pi * sp.fsc) * t
        pal_sw = np.where(line_abs % 2 == 0, 1.0, -1.0) if sp.pal else 1.0
        ua = us[base + i0] * (1 - fr) + us[base + i1] * fr
        va = vs[base + i0] * (1 - fr) + vs[base + i1] * fr
        sw_a = pal_sw[act] if sp.pal else 1.0
        comp[act] += sp.chroma_amp * (ua * np.sin(wt[act]) + sw_a * va * np.cos(wt[act]))
        # colour burst on lines with a normal line sync
        hl_e = (hl >> 1) << 1
        normal = (sp.pulses[hl_e] == HSYNC) & (sp.pulses[(hl_e + 1) % (2 * sp.lines)] == NONE)
        tau_l = t - line_abs * sp.H
        bm = normal & (tau_l >= sp.burst[0]) & (tau_l < sp.burst[0] + sp.burst[1])
        if sp.pal:
            c45 = np.sqrt(0.5)
            comp[bm] += sp.burst_amp * c45 * (-np.sin(wt[bm]) + pal_sw[bm] * np.cos(wt[bm]))
        else:
            comp[bm] -= sp.burst_amp * np.sin(wt[bm])
    comp[tau_h < sp.widths[sp.pulses[hl]]] = 0.0
    # camera/transmitter video bandwidth (~4.2 MHz NTSC, 5 MHz PAL)
    fc = min(4.2e6 if sp.name == "NTSC" else 5.0e6, 0.45 * fs)
    ntap = int(2 * round(1.6 * fs / 1e6)) + 1
    taps = signal.firwin(ntap, fc / (fs / 2), window="hamming").astype(np.float32)
    comp = signal.oaconvolve(comp, taps, mode="same").astype(np.float32)
    return comp


def fm_video_modulate(frames: list[np.ndarray], fs: float, standard: str = "NTSC",
                      deviation_hz: float = 4e6, invert: bool = False, *,
                      audio_subcarrier_hz: float | None = None, audio_tone_hz: float = 1000.0,
                      subcarrier_dev_hz: float = 50e3) -> np.ndarray:
    """FM-modulate composite video of `frames` (uint8 HxW, any size) at 0 Hz.

    `deviation_hz` is peak-to-peak: sync tip at -dev/2, peak white at +dev/2
    (swapped when `invert`).  Optionally adds an FM audio subcarrier
    (e.g. 6.5e6) carrying a test tone, injected at 10 % of the deviation.
    Returns complex64 with |x| = 1, len = n_frames * frame period * fs.
    """
    fs = float(fs)
    comp = composite_video(frames, fs, standard)
    f_inst = (comp.astype(np.float64) - 0.5) * float(deviation_hz)
    if invert:
        f_inst = -f_inst
    n = f_inst.size
    if audio_subcarrier_hz:
        t = np.arange(n) / fs
        loop = n / fs
        fsc = round(float(audio_subcarrier_hz) * loop) / loop      # whole cycles per loop
        ft = max(1.0, round(float(audio_tone_hz) * loop)) / loop
        beta = float(subcarrier_dev_hz) / ft
        f_inst += 0.1 * float(deviation_hz) * np.cos(2 * np.pi * fsc * t + beta * np.sin(2 * np.pi * ft * t))
    phase = np.cumsum(f_inst) * (2.0 * np.pi / fs)
    out = np.empty(n, np.complex64)
    out.real = np.cos(phase)
    out.imag = np.sin(phase)
    return out


# --------------------------------------------------------------------------
# Decoder helpers
# --------------------------------------------------------------------------
_FD_TARGET = 10.5e6       # luma processing rate (sync signal at half of it)


def _taper(f: np.ndarray, f1: float, f2: float) -> np.ndarray:
    """1 below f1, 0 above f2, raised cosine in between."""
    x = np.clip((f - f1) / (f2 - f1), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))


def _pulses(u: np.ndarray, thr: float, min_gap: float, min_w: float):
    """Runs of u < thr: (sub-sample start times, widths) in samples.
    Dropouts shorter than `min_gap` are bridged; runs shorter than `min_w` dropped."""
    b = (u < thr).view(np.int8)
    db = np.diff(b)
    st = np.flatnonzero(db == 1)
    en = np.flatnonzero(db == -1)
    if st.size and en.size and en[0] < st[0]:
        en = en[1:]
    m = min(st.size, en.size)
    if m == 0:
        return np.zeros(0), np.zeros(0)
    st, en = st[:m], en[:m]
    a0, a1 = u[st], u[st + 1]
    ts = st + (a0 - thr) / np.maximum(a0 - a1, 1e-12)
    b0, b1 = u[en], u[en + 1]
    te = en + (thr - b0) / np.maximum(b1 - b0, 1e-12)
    big = ts[1:] - te[:-1] >= min_gap
    ts = ts[np.r_[True, big]]
    te = te[np.r_[big, True]]
    w = te - ts
    ok = w >= min_w
    return ts[ok], w[ok]


def _linefit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares y = b*x + a -> (b, a)."""
    xm, ym = float(x.mean()), float(y.mean())
    dx = x - xm
    b = float(np.dot(dx, y - ym) / max(float(np.dot(dx, dx)), 1e-12))
    return b, ym - b * xm


def _smooth(y: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average of length n with shrinking windows at the ends."""
    if y.size < 3 or n < 2:
        return y
    k = np.ones(min(n, y.size), np.float64)
    num = np.convolve(y, k, mode="same")
    den = np.convolve(np.ones(y.size), k, mode="same")
    return num / den


class _Timing:
    """Line grid of one chunk, in sync-signal samples."""
    __slots__ = ("sp", "pol", "t0", "L", "k", "start", "score", "rms", "found", "u", "thr")


# --------------------------------------------------------------------------
# Audio subcarrier
# --------------------------------------------------------------------------
class _Decim:
    """Stateful FIR low-pass + decimate-by-d with one or more real tap sets.

    Uses scipy.signal.upfirdn (single-threaded C loops: no BLAS thread pool,
    no per-sample Python).  Complex input is filtered as real and imaginary parts.
    """

    def __init__(self, taps, d: int):
        t = np.atleast_2d(np.asarray(taps, np.float64))
        d = int(d)
        k = ((t.shape[1] - 1 + d - 1) // d) * d + 1          # (K-1) multiple of d
        self.h = np.zeros((t.shape[0], k), np.float32)
        self.h[:, :t.shape[1]] = t
        self.D, self.K = d, k
        self.buf: np.ndarray | None = None

    def _run(self, h, seg, m0, j):
        return signal.upfirdn(h, seg, 1, self.D)[m0:m0 + j]

    def process(self, x: np.ndarray) -> list[np.ndarray]:
        if self.buf is None:
            self.buf = np.zeros(self.K - 1, x.dtype)
        zz = np.concatenate((self.buf, x))
        j = (zz.size - self.K) // self.D + 1
        if j <= 0:
            self.buf = zz
            return [np.zeros(0, x.dtype) for _ in self.h]
        seg = zz[:(j - 1) * self.D + self.K]
        m0 = (self.K - 1) // self.D
        outs = []
        for h in self.h:
            if np.iscomplexobj(seg):
                y = self._run(h, seg.real, m0, j) + 1j * self._run(h, seg.imag, m0, j)
            else:
                y = self._run(h, seg, m0, j)
            outs.append(y)
        self.buf = zz[j * self.D:].copy()
        return outs


class _SubcarrierAudio:
    """FM audio subcarrier (e.g. 6.5 MHz) of the video baseband -> 48 kHz float32.

    Input: FM discriminator output of the RF carrier (radians/sample, real,
    contiguous blocks).  The subcarrier is complex band-pass filtered and
    decimated in two upfirdn stages (to ~1.25 MHz, then ~250 kHz),
    FM-demodulated (+-50 kHz = full scale), de-emphasised (50 us) and
    resampled to 48 kHz.  ~12 ms CPU per million input samples.
    """

    def __init__(self, fs: float, fsc: float, rate: int = 48_000):
        from .dsp import IIR, Resampler, dc_block, deemphasis
        self.fs, self.fsc = float(fs), float(fsc)
        d1 = max(2, int(round(fs / 1.25e6)))
        r1 = fs / d1
        h1 = signal.firwin(4 * d1 + 1, 0.5 * r1, fs=fs, window=("kaiser", 5.0))
        w = 2 * np.pi * self.fsc / fs * np.arange(h1.size)
        self.st1 = _Decim([h1 * np.cos(w), h1 * np.sin(w)], d1)   # complex band-pass at +fsc
        self.step1 = (self.fsc * d1 / fs) % 1.0          # post-mix phase step per output (cycles)
        self.ph1 = 0.0
        d2 = max(1, int(round(r1 / 250e3)))
        r2 = r1 / d2
        self.st2 = _Decim(signal.firwin(12 * d2 + 1, min(100e3, 0.4 * r2), fs=r1), d2) if d2 > 1 else None
        self.r2 = r2
        self.prev = np.complex64(1.0)
        self.deemph = deemphasis(r2, 50e-6)
        self.dcb = dc_block(r2, 20.0)
        b, a = signal.butter(4, 12e3 / (r2 / 2))
        self.lp = IIR(b, a)
        self.res = Resampler(r2, rate)

    def process(self, ph: np.ndarray) -> np.ndarray:
        yc, ys = self.st1.process(ph)
        if yc.size == 0:
            return np.zeros(0, np.float32)
        cyc = self.ph1 + self.step1 * np.arange(yc.size)
        y = (yc + 1j * ys) * np.exp(-2j * np.pi * cyc)
        self.ph1 = float((self.ph1 + self.step1 * yc.size) % 1.0)
        if self.st2 is not None:
            y = self.st2.process(y)[0]
            if y.size == 0:
                return np.zeros(0, np.float32)
        prev = np.concatenate(([self.prev], y[:-1]))
        self.prev = y[-1]
        a = np.angle(y * np.conj(prev)) * (self.r2 / (2 * np.pi * 50e3))
        a = self.lp.process(self.dcb.process(self.deemph.process(a)))
        return np.clip(self.res.process(a), -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------
class _Front:
    """The heavy first half of decoding a chunk: FM discriminator, one big FFT of it, and
    the filtered/decimated sync, luma and chroma signals made from that spectrum.
    On the GPU the spectrum stays on the card and only the small results come back."""

    def __init__(self, x: np.ndarray, fs: float, off: float, gpu: bool):
        self.gpu = gpu
        n = x.size
        xp = accel.xp() if gpu else np
        self.xp = xp
        xd = accel.to_device(x) if gpu else x
        p = float(xp.vdot(xd, xd).real) / n
        self.carrier_db = 10.0 * math.log10(p + 1e-20)
        d = xd[1:] * xp.conj(xd[:-1])
        if off:
            d *= np.complex64(cmath.exp(-2j * math.pi * off / fs))
        ph = xp.angle(d)
        del d
        self.lf = lf = sfft.next_fast_len(ph.size, real=True)
        self.spec = xp.fft.rfft(ph, lf).astype(xp.complex64, copy=False) if gpu else sfft.rfft(ph, lf)
        del ph
        ms = sfft.next_fast_len(int(math.ceil(lf * min(0.5, _FD_TARGET / 2 / fs))) + 1, real=True)
        ms += ms & 1
        self.ms, self.m = ms, 2 * ms
        self.fd = fs * self.m / lf
        self.fds = self.fd / 2.0
        self.n_ok = int((n - 1) * ms / lf) - 1          # the rest is FFT zero padding
        self._dev: dict = {}

    def _on(self, a):
        if not self.gpu:
            return a
        k = id(a)
        r = self._dev.get(k)
        if r is None:
            r = _dev_cache(a)
            self._dev[k] = r
        return r

    def shaped(self, resp: np.ndarray, m: int) -> np.ndarray:
        xp, spec = self.xp, self.spec
        k = m // 2 + 1
        y = xp.zeros(k, xp.complex64)
        j = min(k, spec.size)
        y[:j] = spec[:j] * self._on(resp)[:j]
        if self.gpu:
            return accel.to_host(xp.fft.irfft(y, m).astype(xp.float32, copy=False))
        return sfft.irfft(y, m)

    def chroma(self, cmap, mc: int) -> np.ndarray:
        src, dst, w = cmap
        xp = self.xp
        y = xp.zeros(mc, xp.complex64)
        y[self._on(dst)] = self.spec[self._on(src)] * self._on(w)
        if self.gpu:
            return accel.to_host(xp.fft.ifft(y).astype(xp.complex64, copy=False))
        return sfft.ifft(y)


_dcache: dict = {}


def _dev_cache(a: np.ndarray):
    """Device copies of the (few, reused) filter responses."""
    k = (id(a), a.size)
    r = _dcache.get(k)
    if r is None or r[0] is not a:
        if len(_dcache) > 64:
            _dcache.clear()
        r = _dcache[k] = (a, accel.to_device(a))
    return r[1]


_front_decoders: dict = {}


def video_front(x: np.ndarray, fs: float, off: float = 0.0, force: str | None = None):
    """Sync, luma and chroma of one chunk (for the GPU tuner and tests)."""
    # one decoder per setting: its filter responses (and their GPU copies) are reused
    # instead of being rebuilt and uploaded again for every chunk the tuner times
    k = (float(fs), force)
    dec = _front_decoders.get(k)
    if dec is None:
        if len(_front_decoders) > 8:
            _front_decoders.clear()
        dec = _front_decoders[k] = VideoDecoder(fs, "NTSC", threaded=False)
        dec.force = force
    fr = _Front(x, fs, off, force == "gpu")
    sp = _spec("NTSC")
    s = fr.shaped(dec._response("sync", None, fr.lf, fr.ms), fr.ms)[:fr.n_ok]
    v = fr.shaped(dec._response("lumac", sp, fr.lf, fr.m), fr.m)[:2 * fr.n_ok]
    c = fr.chroma(dec._chroma_map(fr.lf, fr.m // 4, sp), fr.m // 4)[:fr.n_ok // 2]
    return [np.asarray(s, np.float32), np.asarray(v, np.float32), np.asarray(c, np.complex64)]


class VideoDecoder:
    """FM analog FPV video (NTSC/PAL composite) -> uint8 pictures.

    process(iq) is cheap (ring-buffer copy).  With threaded=True (default) a
    worker thread decodes the newest frame of contiguous samples at up to
    `max_fps`; with threaded=False call `run_once()` (ring buffer) or
    `decode(iq)` (one chunk) yourself.
    """

    def __init__(self, fs: float, standard: str = "auto", invert="auto", max_fps: float = 25.0,
                 color: bool = False, *, threaded: bool = True):
        self.fs = float(fs)
        if str(standard).lower() != "auto":
            _spec(standard)
        self.standard = standard
        self.invert = invert
        self.max_fps = float(max_fps)
        self.color = bool(color)
        self.offset_hz = 0.0
        self.audio_subcarrier_hz: float | None = None
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        cap = int(self.fs * 0.1) + 1
        cap = max(cap, int(1.3 * self._chunk_len_for(SPECS["PAL"])))
        self._ring = np.zeros(cap, np.complex64)
        self._total = 0        # samples ever written
        self._contig = 0       # absolute index where the current contiguous run starts
        self._taken = 0        # _total when the last chunk was taken
        self._epoch = 0        # bumped by gap()
        self._stop = False
        # decoder state (worker thread)
        self._pol: int | None = None
        self._sp: _Spec | None = None
        self._lv: tuple[float, float] | None = None       # (blank, depth) in Hz, sync-positive
        self._vref: tuple[int, float, float] | None = None  # (epoch, abs sample of a frame start, line len)
        self._frame: np.ndarray | None = None
        self._cframe: np.ndarray | None = None
        self._resp: dict = {}
        self._out: np.ndarray | None = None
        self._out_new = False
        self._fps_t: deque = deque(maxlen=50)
        self._miss = 0
        self.cpu_ms = 0.0      # worker CPU time of the last decode
        self._stats = {"locked": False, "standard": self._std_name(), "inverted": self.invert is True,
                       "fps": 0.0, "line_rate_hz": 0.0, "quality_db": None, "carrier_db": None,
                       "hsync": False, "vsync": False, "frames": 0}
        # audio
        self._audio: list[np.ndarray] = []
        self._audio_n = 0
        self._apos = 0
        self._aprev = np.complex64(1.0)
        self._ademod = None
        self._ahz = None
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="fpv-video", daemon=True)
            self._thread.start()

    # ---- public API ---------------------------------------------------------------
    def process(self, iq) -> None:
        """Queue one contiguous block of IQ (radio thread; only copies)."""
        x = np.asarray(iq)
        n = x.size
        if n == 0:
            return
        cap = self._ring.size
        with self._lock:
            tail = x[-cap:] if n > cap else x
            m = tail.size
            pos = (self._total + n - m) % cap
            first = min(m, cap - pos)
            self._ring[pos:pos + first] = tail[:first]
            if first < m:
                self._ring[:m - first] = tail[first:]
            self._total += n
            if n > cap:
                self._contig = max(self._contig, self._total - cap)
            self._cv.notify()

    def gap(self) -> None:
        """Samples were dropped (or the radio retuned) before the next block."""
        with self._lock:
            self._contig = self._total
            self._epoch += 1

    def reset(self) -> None:
        """Forget the stream and the lock (e.g. after retuning)."""
        self.gap()
        with self._lock:
            self._pol = None
            self._lv = None
            self._vref = None

    def take_frame(self) -> np.ndarray | None:
        """Newest finished picture (uint8 HxW, HxWx3 if color) or None if nothing new."""
        with self._lock:
            if not self._out_new:
                return None
            self._out_new = False
            return self._out

    def stats(self) -> dict:
        with self._lock:
            st = dict(self._stats)
            if self._fps_t and time.monotonic() - self._fps_t[-1] > 2.0:
                st["fps"] = 0.0
            return st

    def take_audio(self) -> np.ndarray:
        """Audio from the FM subcarrier at `audio_subcarrier_hz` (float32 mono 48 kHz)."""
        with self._lock:
            if not self._audio:
                return np.zeros(0, np.float32)
            a = np.concatenate(self._audio)
            self._audio = []
            self._audio_n = 0
        return a

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._cv.notify_all()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=2.0)
        self._thread = None

    # ---- synchronous helpers (tests, offline use) -----------------------------
    def decode(self, iq) -> np.ndarray | None:
        """Decode one chunk now (uses its newest ~1 frame) and return the picture."""
        x = np.asarray(iq, np.complex64)
        need = self._chunk_len()
        if x.size > need:
            x = x[-need:]
        self._decode_chunk(x, None, None)
        with self._lock:
            self._out_new = False
            return self._out

    def run_once(self) -> bool:
        """One worker step without the thread or the fps limit; True if a picture was made."""
        self._audio_step()
        got = self._grab(force=True)
        if got is None:
            return False
        self._decode_chunk(*got)
        return True

    # ---- worker -------------------------------------------------------------------
    def _std_name(self) -> str:
        if str(self.standard).lower() != "auto":
            return _spec(self.standard).name
        return self._sp.name if getattr(self, "_sp", None) is not None else "NTSC"

    def _chunk_len_for(self, sp: _Spec) -> int:
        return int((sp.lines + 10) * sp.H * self.fs)

    def _chunk_len(self) -> int:
        if str(self.standard).lower() != "auto":
            sp = _spec(self.standard)
        else:
            sp = self._sp or SPECS["PAL"]
        return min(self._chunk_len_for(sp), self._ring.size)

    def _grab(self, force: bool = False):
        """Newest contiguous chunk (copy) if enough fresh data: (iq, abs_start, epoch)."""
        need = self._chunk_len()
        with self._lock:
            avail = self._total - self._contig
            fresh = self._total - self._taken
            if avail < need or (fresh < need // 3 and not force) or fresh <= 0:
                return None
            cap = self._ring.size
            end = self._total
            start = end - need
            p0 = start % cap
            if p0 + need <= cap:
                x = self._ring[p0:p0 + need].copy()
            else:
                k = cap - p0
                x = np.concatenate((self._ring[p0:], self._ring[:need - k]))
            self._taken = end
            return x, start, self._epoch

    def _run(self):
        last = 0.0
        while not self._stop:
            try:
                self._audio_step()
                wait = last + 1.0 / max(self.max_fps, 0.1) - time.monotonic()
                got = self._grab() if wait <= 0 else None
                if got is None:
                    with self._cv:
                        if not self._stop:
                            self._cv.wait(min(max(wait, 0.002), 0.05))
                    continue
                last = time.monotonic()
                self._decode_chunk(*got)
            except Exception:       # keep the worker alive; the next chunk may be fine
                import traceback
                traceback.print_exc()
                time.sleep(0.05)

    # ---- the decoder --------------------------------------------------------------
    def _response(self, kind: str, sp: _Spec | None, lf: int, m: int) -> np.ndarray:
        key = (kind, sp.name if sp else "", lf, m)
        r = self._resp.get(key)
        if r is None:
            k = m // 2 + 1
            f = np.arange(k) * (self.fs / lf)
            if kind == "sync":
                h = _taper(f, 1.2e6, 2.2e6)
            elif sp is not None and sp.name == "PAL":
                h = _taper(f, 3.6e6, 5.0e6)
            else:
                h = _taper(f, 3.4e6, 4.6e6)
            if kind == "lumac" and sp is not None:        # colour: chroma trap in the luma
                h *= 1.0 - 0.95 * _taper(np.abs(f - sp.fsc), 0.0, 0.7e6)
            h *= (m / lf) * self.fs / (2.0 * np.pi)          # rad/sample -> Hz, irfft length change
            r = h.astype(np.float32)
            if len(self._resp) > 16:
                self._resp.clear()
            self._resp[key] = r
        return r

    force: str | None = None        # "cpu" / "gpu" (tests); None = ask accel

    def _use_gpu(self) -> bool:
        if self.force is not None:
            return self.force == "gpu"
        return accel.use_gpu("fpv", accel.key("fpv", self.fs, ""))

    def _chroma_map(self, lf: int, mc: int, sp: _Spec):
        key = ("chroma", sp.name, lf, mc)
        r = self._resp.get(key)
        if r is None:
            k0 = int(round(sp.fsc * lf / self.fs))
            half = min(int(1.0e6 * lf / self.fs), mc // 2 - 1)
            j = np.arange(-half, half + 1)
            ok = (k0 + j >= 0) & (k0 + j < lf // 2 + 1)
            w = _taper(np.abs(j) * self.fs / lf, 0.6e6, 1.0e6) * (2.0 * mc / lf * self.fs / (2.0 * np.pi))
            r = (k0 + j[ok], j[ok] % mc, w[ok].astype(np.float32))
            self._resp[key] = r
        return r

    def _decode_chunk(self, x: np.ndarray, abs0, epoch) -> None:
        c0 = time.thread_time()
        fs = self.fs
        n = x.size
        if n < int(60 * 64e-6 * fs):
            return
        gpu = self._use_gpu()
        fr = _Front(x, fs, float(self.offset_hz or 0.0), gpu)
        carrier_db, lf, ms, m, fd, fds, n_ok = fr.carrier_db, fr.lf, fr.ms, fr.m, fr.fd, fr.fds, fr.n_ok
        s = fr.shaped(self._response("sync", None, lf, ms), ms)[:n_ok]
        tm = self._find_timing(s, fds)
        sp = tm.sp if tm is not None else (self._sp or _spec(self._std_name()))
        colour = self.color
        v = fr.shaped(self._response("lumac" if colour else "luma", sp, lf, m), m)[:2 * n_ok]
        c = fr.chroma(self._chroma_map(lf, m // 4, sp), m // 4)[:n_ok // 2] if colour else None
        del fr
        if tm is not None and tm.found:
            info = self._assemble(tm, s, v, fds, fd, lf / ms, abs0, epoch, c)
        else:
            info = None
        if info is None:
            self._snow(v, fd, sp)
            self._miss += 1
            if self._miss >= 3:
                self._pol = None if self.invert == "auto" else self._pol
                self._lv = None
        else:
            self._miss = 0
        self.cpu_ms = (time.thread_time() - c0) * 1e3
        self._publish(info, tm, sp, carrier_db, fs / (tm.L * lf / ms) if tm is not None and tm.found else 0.0)

    # -- sync detection --------------------------------------------------------------
    def _find_timing(self, s: np.ndarray, fds: float) -> _Timing | None:
        n = s.size
        sub = s[::3].copy()
        nn = sub.size - 1
        kth = [int(f * nn) for f in (0.04, 0.13, 0.87, 0.96)]
        sub.partition(kth)
        q4, q13, q87, q96 = (float(sub[i]) for i in kth)
        if self.invert in (True, False):
            pols = [-1 if self.invert else 1]
        elif self._pol is not None:
            pols = [self._pol, -self._pol]
        else:
            pols = [1, -1]
        expected = n / fds / 63.8e-6
        cands = []
        for pol in pols:
            u = s if pol > 0 else -s
            tip, blank = (q4, q13) if pol > 0 else (-q96, -q87)
            thr = 0.5 * (tip + blank)
            st, w = _pulses(u, thr, 0.6e-6 * fds, 0.9e-6 * fds)
            hs = st[(w > 3.4e-6 * fds) & (w < 6.4e-6 * fds)]
            if hs.size < 30:
                continue
            dd = np.diff(hs)
            good = (dd > 62.6e-6 * fds) & (dd < 65.0e-6 * fds)
            score = float(good.sum()) / expected
            # field-sync evidence: equalising/broad pulses half a line apart
            vp = (w < 3.3e-6 * fds) | ((w > 20e-6 * fds) & (w < 30e-6 * fds))
            dv = np.diff(st)
            half = (dv > 30.8e-6 * fds) & (dv < 33.0e-6 * fds) & vp[:-1] & vp[1:]
            vh = int(half.sum())
            cands.append(((vh >= 3, score), score, pol, u, thr, hs, dd, good))
            if pol == self._pol and score > 0.6 and vh >= 3:
                break
        if not cands:
            return None
        best = max(cands, key=lambda c: c[0])[1:]
        score, pol, u, thr, hs, dd, good = best
        tm = _Timing()
        tm.pol, tm.u, tm.thr, tm.score, tm.found = pol, u, thr, score, False
        tm.sp = self._sp or SPECS["NTSC"]
        tm.L = tm.sp.H * fds
        tm.t0 = 0.0
        tm.rms = 1e9
        if score < 0.3 or good.sum() < 20:
            return tm
        l_est = float(np.median(dd[good]))
        if str(self.standard).lower() != "auto":
            sp = _spec(self.standard)
        else:
            sp = SPECS["NTSC"] if l_est / fds < 63.778e-6 else SPECS["PAL"]
        tm.sp = sp
        # robust straight-line fit of the leading edges against line number
        ref = hs[int(np.flatnonzero(good)[good.sum() // 2])]
        k = np.rint((hs - ref) / l_est)
        r = hs - ref - k * l_est
        sel = np.abs(r) < 3e-6 * fds
        if sel.sum() < 20:
            return tm
        for gate in (1.0e-6, 0.4e-6):
            b, a = _linefit(k[sel], hs[sel])
            k = np.rint((hs - a) / b)
            r = hs - a - k * b
            sel = np.abs(r) < gate * fds
            if sel.sum() < 20:
                return tm
        b, a = _linefit(k[sel], hs[sel])
        rr = hs[sel] - a - k[sel] * b
        tm.L, tm.t0 = float(b), float(a)
        tm.rms = float(np.sqrt(np.mean(rr * rr))) / fds
        nk = len(np.unique(k[sel]))
        if (abs(tm.L / fds - sp.H) / sp.H < 0.008 and nk > 0.35 * expected and tm.rms < 0.35e-6):
            tm.found = True
        return tm

    # -- picture ---------------------------------------------------------------------
    def _assemble(self, tm: _Timing, s, v, fds, fd, in_per_sync, abs0, epoch, chroma=None):
        sp, pol, u, L, t0 = tm.sp, tm.pol, tm.u, tm.L, tm.t0
        ns, nv = s.size, v.size
        marg = 6e-6 * fds
        k_lo = int(math.ceil((marg + 2e-6 * fds - t0) / L))
        k_hi = int(math.floor((ns - marg - L - t0) / L))
        if k_hi - k_lo < 40:
            return None
        k = np.arange(k_lo, k_hi + 1)
        pred = t0 + k * L
        # per-line leading edges near the prediction (sync signal)
        w0 = int(round(1.5e-6 * fds))
        nwin = 2 * w0 + 2
        base = np.floor(pred).astype(np.intp) - w0
        idx = base[:, None] + np.arange(nwin)[None, :]
        seg = u[idx]
        thr = tm.thr
        below = seg < thr
        cross = below[:, 1:] & ~below[:, :-1]
        j = np.argmax(cross, axis=1)
        has = cross[np.arange(k.size), j]
        i0 = base + j
        a0, a1 = u[i0], u[i0 + 1]
        e = i0 + (a0 - thr) / np.maximum(a0 - a1, 1e-12)
        res = e - pred
        ok = has & (np.abs(res) < 0.6e-6 * fds)
        if ok.sum() > 0.2 * k.size:
            res = np.interp(k, k[ok], res[ok])
            res = _smooth(res, 31)
            # don't draw long runs of lines with no sync where the flywheel expects it
            # (a deep fade, or an unreported jump in the stream): keep the old rows there
            drawn = np.convolve(ok.astype(np.int32), np.ones(9, np.int32), mode="same") > 0
        else:
            res = np.zeros(k.size)
            drawn = np.ones(k.size, bool)
        start = (pred + res) * 2.0             # leading edges in luma samples
        # levels from sync tip and back porch (luma signal, sync-positive units)
        uv = v if pol > 0 else -v

        def window(lo, hi):
            a = int(round(lo * fd))
            nw = max(2, int(round((hi - lo) * fd)))
            ii = np.floor(start).astype(np.intp)[:, None] + (a + np.arange(nw))[None, :]
            np.clip(ii, 0, nv - 1, out=ii)
            return uv[ii]
        tipw = window(*sp.tip_win)
        blkw = window(*sp.blank_win)
        tip_k = tipw.mean(axis=1)
        blank_k = blkw.mean(axis=1)
        # field sync: fraction of each half line at sync level
        thr_v = 0.5 * (float(np.median(tip_k)) + float(np.median(blank_k)))
        cum = np.concatenate(([0], np.cumsum(u < thr_v, dtype=np.int32)))
        hh = np.arange(2 * k_lo, 2 * k_hi + 2)
        ha = np.floor(t0 + hh * (L / 2) + 4e-6 * fds).astype(np.intp)
        hb = ha + int(round(20e-6 * fds))
        inside = (ha >= 0) & (hb < ns)
        hh, ha, hb = hh[inside], ha[inside], hb[inside]
        frac = (cum[hb] - cum[ha]) / float(hb[0] - ha[0]) if hh.size else np.zeros(0)
        P = sp.lines
        cidx = hh % P
        cnt = np.bincount(cidx, minlength=P)
        bm = np.bincount(cidx, weights=frac, minlength=P) / np.maximum(cnt, 1)
        nb = sp.nbroad
        tot = np.zeros(P)
        for jj in range(nb):
            tot += np.roll(bm, -jj)
        score = tot / nb - 0.5 * (np.roll(bm, 1) + np.roll(bm, -nb))
        c = int(np.argmax(score))
        vconf = float(score[c])
        off = None
        if vconf > 0.5:
            off = ((sp.v1 if c % 2 == 0 else sp.v2) - c) % (2 * P)
            if abs0 is not None:
                # remember where a frame starts (absolute input samples) for the flywheel
                h0 = -off
                self._vref = (epoch, abs0 + 1 + (t0 + h0 * L / 2) * in_per_sync, L * in_per_sync)
        elif self._vref is not None and abs0 is not None and self._vref[0] == epoch:
            ep, fa, lin = self._vref
            t0_abs = abs0 + 1 + t0 * in_per_sync
            if abs(t0_abs - fa) < 4 * self.fs:
                h = (fa - t0_abs) / (lin / 2)          # half line (grid units) of a frame start
                hr = int(round(h))
                if abs(h - hr) < 0.3:
                    o = (-hr) % (2 * P)
                    if o % 2 == 0:
                        off = o
        vlock = off is not None
        if off is None:
            off = 0
        hl = (2 * k + off) % (2 * P)
        lnum = hl // 2 + 1
        if vlock:
            pt = sp.pulses
            normal = (pt[hl] == HSYNC) & (pt[(hl + 1) % (2 * P)] == NONE) & (pt[hl - 1] == NONE)
            if normal.sum() < 20:
                normal = np.ones(k.size, bool)
        else:
            normal = np.ones(k.size, bool)
        tip = float(np.median(tip_k[normal]))
        blank = float(np.median(blank_k[normal]))
        depth = blank - tip
        if not depth > 0:
            return None
        noise = float(np.median(tipw[normal].std(axis=1)))
        if self._lv is not None and self._pol == pol:
            ob, od = self._lv
            if abs(blank - ob) < 0.3 * od and abs(depth - od) < 0.3 * od:
                blank = 0.5 * (blank + ob)
                depth = 0.5 * (depth + od)
        self._lv = (blank, depth)
        self._pol = pol
        self._sp = sp
        # resample the active part of every picture line
        row = sp.row_of_line[lnum]
        a_start = start + sp.a0 * fd
        W = sp.width
        step = sp.adur * fd / W
        sel = drawn & (row >= 0) & (a_start >= 0) & (a_start + (W + 1) * step < nv - 1)
        if not sel.any():
            return None
        rows_k = row[sel]
        # later lines win when a row occurs twice
        _, first_rev = np.unique(rows_k[::-1], return_index=True)
        pick = np.flatnonzero(sel)[rows_k.size - 1 - first_rev]
        rows_k = row[pick]
        a_int = np.floor(a_start[pick])
        pos = (a_start[pick] - a_int).astype(np.float32)[:, None] + ((np.arange(W) + 0.5) * step).astype(np.float32)
        ii = pos.astype(np.int32)
        fr = pos - ii
        ii += a_int.astype(np.int32)[:, None]
        va = np.take(v, ii)
        val = np.take(v[1:], ii)
        val -= va
        val *= fr
        val += va
        g = 255.0 / ((sp.y_white - sp.y_black) * depth)
        cst = -blank * g - 255.0 * sp.y_black / (sp.y_white - sp.y_black)
        val *= np.float32(pol * g)
        val += np.float32(cst)
        np.clip(val, 0, 255, out=val)
        frame = self._frame
        if frame is None or frame.shape != (sp.rows, W):
            frame = self._frame = np.zeros((sp.rows, W), np.uint8)
        frame[rows_k] = val.astype(np.uint8)
        if chroma is not None:
            rgb = self._colour(chroma, sp, start, k, pick, a_int, pos, val, fd, normal)
            cf = self._cframe
            if cf is None or cf.shape != (sp.rows, W, 3):
                cf = self._cframe = np.zeros((sp.rows, W, 3), np.uint8)
            cf[rows_k] = rgb
        qdb = 20.0 * math.log10((sp.y_white - sp.y_black) * depth / max(noise, 1e-9 * depth))
        return {"vlock": vlock, "quality_db": min(qdb, 60.0)}

    def _colour(self, c, sp, start, k, pick, a_int, pos, val, fd, normal):
        """Burst-locked chroma demodulation of the picked lines -> RGB uint8 (rows x W x 3)."""
        nc = c.size
        # burst phasor of every line
        b0 = sp.burst[0] + 0.55e-6                       # middle of the burst (chroma rise time)
        nb = max(2, int(round((sp.burst[1] - 1.1e-6) * fd / 4)) + 1)
        bi = np.floor((start + b0 * fd) / 4).astype(np.intp)[:, None] + np.arange(nb)
        np.clip(bi, 0, nc - 1, out=bi)
        b = c[bi].mean(axis=1) * np.complex64(-1j)      # nominal burst angle 90 deg (NTSC) -> 0
        n_avg = 8 if sp.pal else 9                        # PAL: even, so the +-45 deg swing cancels
        zs = _smooth(b.real.astype(np.float64), n_avg) + 1j * _smooth(b.imag.astype(np.float64), n_avg)
        acc = float(np.median(np.abs(zs[normal]))) if normal.any() else 0.0
        if sp.pal:
            acc *= math.sqrt(2.0)                         # the +-45 deg swing averaged out
        lv = self._lv
        depth = lv[1] if lv else 1.0
        g_rows = val.shape[0]
        if not acc > 0.15 * depth:                        # no burst (B/W camera) or too noisy: colour killer
            return np.repeat(val.astype(np.uint8)[:, :, None], 3, axis=2)
        rot = np.exp(-1j * np.angle(zs[pick])) * (0.5 / (acc * (sp.y_white - sp.y_black)))
        if sp.pal:
            swing = np.angle(b * np.conj(zs))            # -45 deg on +V lines, +45 on -V lines
            alt = np.where(k % 2 == 0, 1.0, -1.0)
            par = 1.0 if np.sum(-np.sign(swing[normal]) * alt[normal]) >= 0 else -1.0
            vsign = (par * alt)[pick]
        else:
            vsign = np.ones(g_rows)
        # chroma at every pair of output pixels (chroma rate = luma rate / 4)
        h, w = val.shape
        w2 = w // 2
        step2 = float(pos[0, 1] - pos[0, 0]) if w > 1 else 0.0
        q = np.floor(a_int * 0.25)
        pc = (a_int * 0.25 - q).astype(np.float32)[:, None] + (pos[:, 0:2 * w2:2] + np.float32(0.5 * step2)) * 0.25
        ci = pc.astype(np.int32)
        cf = pc - ci
        ci += q.astype(np.int32)[:, None]
        np.clip(ci, 0, nc - 2, out=ci)
        ca = np.take(c, ci)
        a = np.take(c[1:], ci)
        a -= ca
        a *= cf
        a += ca
        a *= rot.astype(np.complex64)[:, None]
        vv = a.real * (vsign.astype(np.float32) * np.float32(255.0))[:, None]
        uu = a.imag * np.float32(-255.0)
        out = np.empty((h, w, 3), np.uint8)
        for ch, term in enumerate((1.140 * vv, -0.395 * uu - 0.581 * vv, 2.032 * uu)):
            p = np.repeat(term, 2, axis=1)
            p += val[:, :2 * w2]
            np.clip(p, 0, 255, out=p)
            out[:, :2 * w2, ch] = p
        if w > 2 * w2:
            out[:, 2 * w2:] = out[:, 2 * w2 - 1:2 * w2]
        return out

    def _snow(self, v: np.ndarray, fd: float, sp: _Spec) -> None:
        """No sync: show the demodulated signal free-running (snow or a rolling picture)."""
        W = sp.width
        L = sp.H * fd
        nl = min(sp.rows, int((v.size - 2) / L) - 1)
        if nl < 1:
            return
        lo, hi = np.percentile(v[:: 7], [1.0, 99.0])
        if self._pol == -1 or self.invert is True:
            lo, hi = hi, lo
        step = sp.adur * fd / W
        pos = (np.arange(nl) * L + sp.a0 * fd)[:, None] + (np.arange(W) + 0.5) * step
        val = v[pos.astype(np.intp)]
        g = 255.0 / (hi - lo) if hi != lo else 0.0
        val = np.clip((val - lo) * g, 0, 255).astype(np.uint8)
        frame = self._frame
        if frame is None or frame.shape != (sp.rows, W):
            frame = self._frame = np.zeros((sp.rows, W), np.uint8)
        frame[:nl] = val
        if self.color:
            cf = self._cframe
            if cf is None or cf.shape != (sp.rows, W, 3):
                cf = self._cframe = np.zeros((sp.rows, W, 3), np.uint8)
            cf[:nl] = val[:, :, None]

    def _publish(self, info, tm, sp, carrier_db, line_rate):
        frame = self._frame
        if frame is None:
            return
        cf = self._cframe
        if self.color and cf is not None and cf.shape[:2] == frame.shape:
            out = cf.copy()
        elif self.color:
            out = np.repeat(frame[:, :, None], 3, axis=2)
        else:
            out = frame.copy()
        now = time.monotonic()
        with self._lock:
            self._out = out
            self._out_new = True
            self._fps_t.append(now)
            ts = [t for t in self._fps_t if now - t < 2.0]
            fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0
            st = self._stats
            hs = tm is not None and tm.found and info is not None
            st["hsync"] = bool(hs)
            st["vsync"] = bool(hs and info["vlock"])
            st["locked"] = bool(hs and info["vlock"])
            st["standard"] = (sp.name if hs else self._std_name())
            st["inverted"] = bool((self._pol or (-1 if self.invert is True else 1)) < 0)
            st["fps"] = round(fps, 1)
            st["line_rate_hz"] = float(line_rate) if hs else 0.0
            st["quality_db"] = round(info["quality_db"], 1) if hs else None
            st["carrier_db"] = round(carrier_db, 1)
            st["frames"] = st.get("frames", 0) + 1
            st["cpu_ms"] = round(self.cpu_ms, 1)

    # -- audio subcarrier ------------------------------------------------------------
    def _audio_step(self) -> None:
        hz = self.audio_subcarrier_hz
        if not hz:
            self._ademod = None
            with self._lock:
                self._apos = self._total
            return
        if self._ademod is None or self._ahz != hz:
            self._ademod = _SubcarrierAudio(self.fs, float(hz))
            self._ahz = hz
            self._aprev = np.complex64(0.0)
        cap = self._ring.size
        blk = int(0.05 * self.fs)
        for _ in range(4):                   # <= 0.2 s per call, so video gets its turn
            if self._stop:
                return
            with self._lock:
                lo = max(self._contig, self._total - cap + blk)
                if self._apos < lo:          # gap, or fell behind: drop the stale part
                    self._apos = max(lo, self._total - blk)
                    self._aprev = np.complex64(0.0)
                m = min(blk, self._total - self._apos)
                if m <= 0:
                    return
                p0 = self._apos % cap
                if p0 + m <= cap:
                    x = self._ring[p0:p0 + m].copy()
                else:
                    x = np.concatenate((self._ring[p0:], self._ring[:m - (cap - p0)]))
                self._apos += m
            d = np.empty_like(x)
            np.multiply(x[1:], np.conj(x[:-1]), out=d[1:])
            d[0] = x[0] * np.conj(self._aprev)
            self._aprev = x[-1]
            if self.offset_hz:
                d *= np.complex64(cmath.exp(-2j * math.pi * float(self.offset_hz) / self.fs))
            a = self._ademod.process(np.angle(d))
            if not self._stats.get("locked"):
                a = np.zeros_like(a)
            with self._lock:
                self._audio.append(a)
                self._audio_n += a.size
                while self._audio_n > 48000 and len(self._audio) > 1:
                    self._audio_n -= self._audio.pop(0).size
