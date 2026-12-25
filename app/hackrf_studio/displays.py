"""Display settings and the number-crunching behind the spectrum, waterfall and scopes.

Everything here is plain numpy (no Qt widgets), so it can be tested headless:

* `DisplaySettings`: every adjustable look of the spectrum / waterfall / scopes, saved in
  QSettings under ``display/…`` (`load()` / `save()`).
* `PALETTES` and `palette_stops()` / `gamma_lut()`: waterfall colours with a contrast
  (gamma) curve.
* `RowDecimator`: turns the engine's 30 spectra a second into the waterfall speed the user
  picked (averaging or keeping the peak of the rows it merges).
* `Traces`: the live (smoothed), long-average, peak-hold (with optional fall-off) and
  min-hold lines.
* `pool_bins()`: shrink a 65536-bin spectrum to what a screen can show, keeping peaks.
* `Persistence`: the density ("persistence") spectrum, numpy or GPU (accel.xp()).
* `latest_iq()` / `channel_iq()` / `AudioTap`: read-only taps on data the app already
  has (the History tab's IQ ring and the speaker output), for the scopes.
* `effective_fft()` / `fft_sizes()` / `gpu_extras()`: what the edition and the sample
  rate allow.
"""
from __future__ import annotations

import collections
import threading
from dataclasses import asdict, dataclass, fields

import numpy as np

# --------------------------------------------------------------------------------------
# palettes
# --------------------------------------------------------------------------------------
# key -> (label, stops). A stop list of one name is a pyqtgraph colour map; "skin" follows
# the skin picked in the Skins menu.
PALETTES: dict[str, tuple[str, tuple]] = {
    "skin": ("Skin colours", ()),
    "inferno": ("Inferno", ("inferno",)),
    "turbo": ("Turbo (rainbow)", ("turbo",)),
    "viridis": ("Viridis", ("viridis",)),
    "plasma": ("Plasma", ("plasma",)),
    "magma": ("Magma", ("magma",)),
    "cividis": ("Cividis (colour-blind safe)", ("cividis",)),
    "classic": ("Classic SDR (blue-yellow-red)",
                ("#000000", "#000060", "#0040ff", "#00e0ff", "#ffff00", "#ff4000", "#ffffff")),
    "heat": ("Heat (black-red-white)", ("#000000", "#500000", "#c00000", "#ff8000", "#ffff40", "#ffffff")),
    "grey": ("Greyscale", ("#000000", "#ffffff")),
    "phosphor": ("Green phosphor", ("#000000", "#002a05", "#006b12", "#1fbf2a", "#7dff5a", "#eaffd8")),
    "night": ("Night red", ("#000000", "#2a0000", "#6b0000", "#b30000", "#ff2020", "#ffb0b0")),
    "ice": ("Ice (black-blue-white)", ("#000000", "#001030", "#00306a", "#2a7fd4", "#9fd8ff", "#ffffff")),
}


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def palette_stops(key: str, skin_stops: tuple = ("inferno",)) -> tuple:
    """The colour stops of palette `key` ("skin" = the skin's own)."""
    label_stops = PALETTES.get(key)
    if label_stops is None or key == "skin":
        return tuple(skin_stops)
    return label_stops[1]


def stops_to_rgb(stops: tuple, n: int = 256) -> np.ndarray:
    """(n, 3) uint8 colour table for hex stops. pyqtgraph map names need pyqtgraph."""
    if len(stops) == 1 and not str(stops[0]).startswith("#"):
        import pyqtgraph as pg
        return np.asarray(pg.colormap.get(stops[0]).getLookupTable(0.0, 1.0, n, alpha=False), np.uint8)[:, :3]
    cols = np.array([_hex(c) for c in stops], np.float64)
    pos = np.linspace(0.0, 1.0, len(cols))
    x = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(x, pos, cols[:, i]) for i in range(3)], axis=1).round().astype(np.uint8)


def gamma_lut(rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Re-sample a colour table so position x shows colour x**gamma.
    gamma < 1 lifts weak signals (brighter), > 1 darkens the noise (more contrast)."""
    n = len(rgb)
    g = float(min(5.0, max(0.1, gamma)))
    idx = np.clip(np.rint((np.linspace(0.0, 1.0, n) ** g) * (n - 1)), 0, n - 1).astype(int)
    return rgb[idx]


# --------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------
SCOPES = ["off", "scope", "constellation", "persistence", "audio", "3d"]
SCOPE_LABELS = {
    "off": "Off",
    "scope": "Oscilloscope (I/Q or audio)",
    "constellation": "IQ constellation",
    "persistence": "Persistence (density) spectrum",
    "audio": "Audio spectrum",
    "3d": "3D waterfall (GPU edition)",
}
GPU_ONLY_SCOPES = {"3d"}


@dataclass
class DisplaySettings:
    # waterfall
    palette: str = "skin"
    gamma: float = 1.0            # contrast curve of the waterfall colours
    wf_rate: float = 30.0         # waterfall rows per second
    wf_span_s: float = 15.0       # seconds of history on screen
    wf_merge: str = "mean"        # how rows are merged when slower than the spectrum: mean / max
    # spectrum
    fft: int = 2048
    response: int = 40            # % per spectrum of the live line's smoothing (lower = smoother)
    floor: int = -100             # dB, bottom of the waterfall colours
    ceiling: int = -40            # dB, top
    fps: float = 30.0             # spectra a second from the radio
    line_width: float = 1.0
    fill: bool = True
    fill_alpha: int = 40
    trace_color: str = ""         # "" = the skin's colours
    peak: bool = False
    peak_color: str = ""
    peak_decay_db_s: float = 0.0  # 0 = hold until reset
    minhold: bool = False
    min_color: str = "#81c784"
    average: bool = False
    avg_color: str = "#e0e0e0"
    avg_time_s: float = 5.0       # long average time constant
    split: str = ""               # "spectrum,waterfall" heights, saved splitter
    # scopes
    scope1: str = "off"
    scope2: str = "off"
    scope_rate: float = 15.0      # scope updates a second
    scope_split: str = ""         # "main,scopes" widths
    osc_source: str = "iq"        # iq / audio
    osc_ms: float = 1.0           # oscilloscope time span
    osc_trigger: bool = True
    const_points: int = 2048
    const_density: bool = False   # draw the constellation as a density picture
    persist_decay: float = 0.92   # per update, persistence fade
    audio_spec_mode: str = "line"  # line / spectrogram
    smooth: bool = True           # GPU edition: blurred persistence, finer bins
    # startup
    start_fm: bool = True
    start_fm_mhz: float = 98.0


_PREFIX = "display/"


def _coerce(kind, raw, default):
    try:
        if kind is bool:
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in ("1", "true", "yes", "on")
        if kind is int:
            return int(float(raw))
        if kind is float:
            v = float(raw)
            return v if np.isfinite(v) else default
        return str(raw)
    except (TypeError, ValueError):
        return default


def load(settings) -> DisplaySettings:
    """Read the display settings (missing or unreadable values keep their defaults)."""
    d = DisplaySettings()
    for f in fields(d):
        default = getattr(d, f.name)
        raw = settings.value(_PREFIX + f.name, None)
        if raw is None:
            continue
        setattr(d, f.name, _coerce(type(default), raw, default))
    return sanitize(d)


def save(settings, d: DisplaySettings) -> None:
    for k, v in asdict(d).items():
        settings.setValue(_PREFIX + k, v)


def sanitize(d: DisplaySettings) -> DisplaySettings:
    if d.palette not in PALETTES:
        d.palette = "skin"
    d.gamma = float(min(3.0, max(0.2, d.gamma)))
    d.wf_rate = float(min(60.0, max(1.0, d.wf_rate)))
    d.wf_span_s = float(min(600.0, max(2.0, d.wf_span_s)))
    if d.wf_merge not in ("mean", "max"):
        d.wf_merge = "mean"
    d.fft = int(d.fft) if int(d.fft) in ALL_FFT_SIZES else 2048
    d.fps = float(min(60.0, max(5.0, d.fps)))
    d.response = int(min(100, max(1, d.response)))
    d.floor = int(min(-1, max(-140, d.floor)))
    d.ceiling = int(min(0, max(d.floor + 1, d.ceiling)))
    d.line_width = float(min(5.0, max(0.5, d.line_width)))
    d.fill_alpha = int(min(255, max(0, d.fill_alpha)))
    d.peak_decay_db_s = float(min(60.0, max(0.0, d.peak_decay_db_s)))
    d.avg_time_s = float(min(120.0, max(0.2, d.avg_time_s)))
    for k in ("scope1", "scope2"):
        if getattr(d, k) not in SCOPES:
            setattr(d, k, "off")
    d.scope_rate = float(min(30.0, max(2.0, d.scope_rate)))
    if d.osc_source not in ("iq", "audio"):
        d.osc_source = "iq"
    d.osc_ms = float(min(200.0, max(0.1, d.osc_ms)))
    d.const_points = int(min(65536, max(64, d.const_points)))
    d.persist_decay = float(min(0.999, max(0.5, d.persist_decay)))
    if d.audio_spec_mode not in ("line", "spectrogram"):
        d.audio_spec_mode = "line"
    d.start_fm_mhz = float(min(108.0, max(87.5, d.start_fm_mhz)))
    for k in ("trace_color", "peak_color", "min_color", "avg_color"):
        v = getattr(d, k)
        if v and not _is_hex(v):
            setattr(d, k, "")
    return d


def _is_hex(s: str) -> bool:
    s = str(s)
    if len(s) != 7 or not s.startswith("#"):
        return False
    try:
        int(s[1:], 16)
        return True
    except ValueError:
        return False


def parse_sizes(text: str, n: int) -> list[int] | None:
    """A saved splitter state "300,500" -> [300, 500] (None if it isn't n positive ints)."""
    try:
        v = [int(float(x)) for x in str(text).split(",") if x.strip()]
    except ValueError:
        return None
    if len(v) != n or any(x < 0 for x in v) or sum(v) <= 0:
        return None
    return v


# --------------------------------------------------------------------------------------
# edition / FFT
# --------------------------------------------------------------------------------------
STD_FFT_SIZES = [1024, 2048, 4096, 8192, 16384]
GPU_FFT_SIZES = [32768, 65536]
ALL_FFT_SIZES = STD_FFT_SIZES + GPU_FFT_SIZES

STD_LIMITS = {"fps": 30.0, "wf_cols": 4096, "wf_rows": 1500, "persist_rows": 200, "persist_cols": 1024}
GPU_LIMITS = {"fps": 60.0, "wf_cols": 8192, "wf_rows": 4000, "persist_rows": 400, "persist_cols": 4096}


def gpu_extras() -> bool:
    """The GPU edition, with a working, switched-on graphics card."""
    try:
        from . import accel, edition
        return bool(edition.IS_GPU and accel.enabled())
    except Exception:  # noqa: BLE001 - a broken CUDA install is just "no extras"
        return False


def gpu_reason() -> str:
    """Why the GPU extras are off (tooltip text)."""
    try:
        from . import accel, edition
        if not edition.IS_GPU:
            return "In the GPU edition (HackRF Studio GPU) with an NVIDIA graphics card."
        if not accel.available():
            return "Needs a working NVIDIA graphics card: " + (accel.info().reason or "none found")
        if not accel.enabled():
            return "GPU acceleration is switched off (GPU menu)."
    except Exception:  # noqa: BLE001
        pass
    return ""


def limits(gpu: bool) -> dict:
    return GPU_LIMITS if gpu else STD_LIMITS


def fft_sizes(gpu: bool) -> list[int]:
    return ALL_FFT_SIZES if gpu else STD_FFT_SIZES


def engine_block(fs: float) -> int:
    """Samples per radio block (engine._run: about 20 ms, at least 16384)."""
    return max(16384, int(fs * 0.02)) // 1024 * 1024


def effective_fft(n: int, fs: float) -> int:
    """The FFT size to ask the engine for: the chosen one, unless one radio block is too
    short for it (then the largest power of two that fits)."""
    blk = engine_block(fs)
    n = int(n)
    while n > 1024 and n > blk:
        n //= 2
    return n


# --------------------------------------------------------------------------------------
# waterfall rows
# --------------------------------------------------------------------------------------
class RowDecimator:
    """Spectra come at `fps` a second; the waterfall wants `rate` rows a second.
    `feed(rows, now)` returns the rows to add (merged by mean or max). With a rate at or
    above the input rate every row passes straight through."""

    def __init__(self, rate: float = 30.0, merge: str = "mean", max_pending: int = 240):
        self.rate = float(rate)
        self.merge = merge
        self.max_pending = max_pending
        self._pending: list[np.ndarray] = []
        self._credit = 0.0
        self._last: float | None = None

    def reset(self) -> None:
        self._pending = []
        self._credit = 0.0
        self._last = None

    def feed(self, rows: list[np.ndarray], now: float) -> list[np.ndarray]:
        if self._last is None:
            self._last = now
            self._credit = 1.0                # first row shows straight away
        self._credit = min(self._credit + (now - self._last) * self.rate, 4.0 + self.rate)
        self._last = now
        self._pending.extend(rows)
        if len(self._pending) > self.max_pending:
            self._pending = self._pending[-self.max_pending:]
        k = min(int(self._credit), len(self._pending))
        if k <= 0:
            return []
        self._credit -= k
        if k == len(self._pending):
            out, self._pending = self._pending, []
            return out
        groups = np.array_split(np.asarray(self._pending, np.float32), k)
        self._pending = []
        red = np.max if self.merge == "max" else np.mean
        return [red(g, axis=0) for g in groups]


def history_rows(rate: float, span_s: float, gpu: bool) -> int:
    lim = limits(gpu)["wf_rows"]
    return int(min(lim, max(50, round(rate * span_s))))


def pool_bins(p: np.ndarray, max_cols: int) -> np.ndarray:
    """Shrink a spectrum (or rows of them, last axis) to at most `max_cols` columns by
    keeping the maximum of each group, so narrow signals don't vanish."""
    n = p.shape[-1]
    if n <= max_cols:
        return p
    f = int(np.ceil(n / max_cols))
    m = n // f * f
    a = p[..., :m]
    return a.reshape(a.shape[:-1] + (m // f, f)).max(axis=-1)


# --------------------------------------------------------------------------------------
# traces
# --------------------------------------------------------------------------------------
class Traces:
    """Live (exponential average, `alpha` per spectrum), long average (time constant
    `avg_time_s` at `fps`), peak hold with a fall-off in dB/s, and min hold."""

    def __init__(self):
        self.alpha = 0.4
        self.fps = 30.0
        self.avg_time_s = 5.0
        self.peak_decay = 0.0
        self.live = self.long = self.peak = self.min = None

    def reset(self, peak=True, minimum=True, long=True):
        if peak:
            self.peak = None
        if minimum:
            self.min = None
        if long:
            self.long = None

    def clear(self):
        self.live = None
        self.reset()

    def push(self, p: np.ndarray, want_peak=False, want_min=False, want_long=False) -> None:
        p = np.asarray(p, np.float32)
        if self.live is None or self.live.shape != p.shape:
            self.live = p.copy()
            self.reset()
        else:
            self.live += self.alpha * (p - self.live)
        dt = 1.0 / max(1.0, self.fps)
        if want_long:
            a = min(1.0, dt / max(dt, self.avg_time_s))
            self.long = p.copy() if self.long is None else self.long + a * (p - self.long)
        if want_peak:
            if self.peak is None:
                self.peak = self.live.copy()
            else:
                if self.peak_decay > 0:
                    self.peak -= self.peak_decay * dt
                np.maximum(self.peak, self.live, out=self.peak)
        if want_min:
            self.min = self.live.copy() if self.min is None else np.minimum(self.min, self.live)


# --------------------------------------------------------------------------------------
# persistence (density) spectrum
# --------------------------------------------------------------------------------------
class Persistence:
    """A (rows x cols) density picture: each spectrum adds 1 where its line passes, and the
    whole picture fades by `decay` per update. `xp` is numpy or cupy (GPU edition)."""

    def __init__(self, rows: int = 200, cols: int = 1024, lo: float = -120.0, hi: float = -20.0, xp=None):
        self.xp = xp or np
        self.rows, self.cols = int(rows), int(cols)
        self.lo, self.hi = float(lo), float(hi)
        self.decay = 0.92
        self.grid = self.xp.zeros((self.rows, self.cols), self.xp.float32)

    def resize(self, rows: int, cols: int) -> None:
        if (rows, cols) != (self.rows, self.cols):
            self.rows, self.cols = int(rows), int(cols)
            self.grid = self.xp.zeros((self.rows, self.cols), self.xp.float32)

    def clear(self) -> None:
        self.grid[...] = 0

    def add(self, spectra) -> None:
        xp = self.xp
        h = np.asarray(spectra, np.float32)
        if h.ndim == 1:
            h = h[None, :]
        if h.shape[1] > self.cols:
            h = pool_bins(h, self.cols)
        if h.shape[1] != self.cols:               # fewer bins than columns: stretch
            h = h[:, np.arange(self.cols) * h.shape[1] // self.cols]
        a = xp.asarray(h)
        self.grid *= self.decay ** a.shape[0]
        span = max(1e-6, self.hi - self.lo)
        y = xp.clip(((a - self.lo) / span * (self.rows - 1)).round(), 0, self.rows - 1).astype(xp.int64)
        x = xp.broadcast_to(xp.arange(self.cols), y.shape)
        flat = (y * self.cols + x).ravel()
        self.grid += xp.bincount(flat, minlength=self.rows * self.cols).reshape(self.rows, self.cols)

    def image(self, smooth: bool = False) -> np.ndarray:
        """0..1 picture (log-scaled), row 0 = `lo` dB; host numpy."""
        g = self.grid
        if smooth:
            g = _blur(g, self.xp)
        m = float(g.max()) if g.size else 0.0
        if m <= 0:
            out = np.zeros((self.rows, self.cols), np.float32)
        else:
            out = self.xp.log1p(g) / np.log1p(m)
        if not isinstance(out, np.ndarray):
            out = out.get()
        return out.astype(np.float32, copy=False)


def _blur(g, xp):
    """3x3 binomial blur (cheap, works on numpy and cupy)."""
    p = xp.pad(g, 1, mode="edge")
    v = (p[:-2, :] + 2 * p[1:-1, :] + p[2:, :]) / 4.0
    return (v[:, :-2] + 2 * v[:, 1:-1] + v[:, 2:]) / 4.0


# --------------------------------------------------------------------------------------
# taps for the scopes
# --------------------------------------------------------------------------------------
def latest_iq(scrub, n: int):
    """The newest `n` IQ samples kept by the History tab's buffer (scrubback.ScrubBuffer),
    as (complex64, centre Hz, rate). None when it keeps no IQ."""
    if scrub is None or not getattr(scrub, "keep_iq", False):
        return None
    lock = getattr(scrub, "_lock", None)
    ring = getattr(scrub, "_iq", None)
    if lock is None or ring is None:
        return None
    parts = []
    got = 0
    with lock:
        if not ring:
            return None
        last = ring[-1]
        center, fs = last.center, last.fs
        for c in reversed(ring):
            if c.center != center or c.fs != fs:
                break
            parts.append(c.data)
            got += c.data.size // 2
            if got >= n:
                break
    raw = np.concatenate(parts[::-1]) if len(parts) > 1 else parts[0]
    raw = raw[-2 * n:]
    iq = raw.astype(np.float32).view(np.complex64) / 128.0
    return iq, float(center), float(fs)


def channel_iq(iq: np.ndarray, fs: float, offset_hz: float, bw_hz: float, max_out: int = 4096):
    """Mix the channel at `offset_hz` to 0 Hz and decimate (boxcar) to about 2x its
    bandwidth. Returns (complex64 samples, their rate). Good enough to look at."""
    x = np.asarray(iq, np.complex64)
    if x.size == 0:
        return x, fs
    d = max(1, int(fs / max(1.0, 2.0 * bw_hz)))
    need = max_out * d
    if x.size > need:
        x = x[-need:]
    if offset_hz:
        n = np.arange(x.size, dtype=np.float64)
        x = x * np.exp(-2j * np.pi * offset_hz / fs * n).astype(np.complex64)
    if d > 1:
        m = x.size // d * d
        x = x[:m].reshape(-1, d).mean(axis=1)
    return x.astype(np.complex64, copy=False), fs / d


def rising_trigger(x: np.ndarray, length: int) -> int:
    """Index of the first rising zero crossing that leaves `length` samples after it
    (0 if there is none), so a steady tone stands still on the oscilloscope."""
    x = np.asarray(x, np.float32)
    if x.size <= length + 1:
        return 0
    lvl = float(np.mean(x))
    s = x[: x.size - length] - lvl
    idx = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
    return int(idx[0] + 1) if idx.size else 0


def audio_spectrum(a: np.ndarray, rate: float, nfft: int = 2048):
    """(Hz, dB) of the newest `nfft` audio samples (Hann window)."""
    a = np.asarray(a, np.float32)
    if a.size < 16:
        return np.zeros(0), np.zeros(0)
    a = a[-nfft:]
    if a.size < nfft:
        a = np.pad(a, (nfft - a.size, 0))
    w = np.hanning(nfft).astype(np.float32)
    s = np.fft.rfft(a * w)
    db = 20 * np.log10(np.abs(s) / (w.sum() / 2) + 1e-9)
    return np.fft.rfftfreq(nfft, 1.0 / rate), db.astype(np.float32)


def constellation_density(z: np.ndarray, size: int = 128) -> np.ndarray:
    """2-D histogram (size x size, log-scaled 0..1) of normalised IQ points."""
    z = np.asarray(z, np.complex64)
    if z.size == 0:
        return np.zeros((size, size), np.float32)
    r = float(np.percentile(np.abs(z), 99)) or 1.0
    h, _, _ = np.histogram2d(z.imag / r, z.real / r, bins=size, range=[[-1.3, 1.3], [-1.3, 1.3]])
    m = h.max()
    return (np.log1p(h) / np.log1p(m)).astype(np.float32) if m > 0 else h.astype(np.float32)


class AudioTap:
    """Keeps the last `seconds` of speaker audio for the scopes. It wraps the
    AudioOutput's write() on that one object (the remote's `tap` stays free), and
    `remove()` puts it back."""

    def __init__(self, audio, seconds: float = 1.0):
        self.audio = audio
        self.rate = int(getattr(audio, "rate", 48000))
        self._buf: collections.deque = collections.deque()
        self._n = 0
        self._max = int(self.rate * seconds)
        self._lock = threading.Lock()
        self._orig = None
        if audio is not None:
            self._orig = audio.write
            audio.write = self._write

    def _write(self, a):
        try:
            if a is not None and getattr(a, "size", 0):
                with self._lock:
                    self._buf.append(np.asarray(a, np.float32))
                    self._n += a.size
                    while self._n - self._buf[0].size >= self._max:
                        self._n -= self._buf.popleft().size
        except Exception:  # noqa: BLE001 - never break the speaker
            pass
        return self._orig(a)

    def latest(self, n: int) -> np.ndarray:
        with self._lock:
            if not self._buf:
                return np.zeros(0, np.float32)
            a = np.concatenate(list(self._buf))
        return a[-n:]

    def remove(self) -> None:
        if self.audio is not None and self._orig is not None:
            try:
                del self.audio.write           # back to the class method
            except AttributeError:
                pass
            self._orig = None


# --------------------------------------------------------------------------------------
# start-up: FM broadcast
# --------------------------------------------------------------------------------------
def strongest_fm(psd_db: np.ndarray, center: float, rate: float, min_snr_db: float = 10.0,
                 grid_hz: float = 100e3) -> float | None:
    """The strongest FM broadcast station (87.5-108 MHz, on a 100 kHz grid) in a spectrum
    (fft-shifted dB, as the engine makes), or None if nothing stands `min_snr_db` above the
    noise. The hardware centre (DC spike) is skipped."""
    p = np.asarray(psd_db, np.float64)
    n = p.size
    if n < 16:
        return None
    f = center + (np.arange(n) - n / 2) * rate / n
    lo = max(87.5e6, f[0] + 100e3)
    hi = min(108.0e6, f[-1] - 100e3)
    if hi <= lo:
        return None
    noise = float(np.median(p))
    best, best_db = None, -1e9
    lin = 10 ** (p / 10)
    for fc in np.arange(np.ceil(lo / grid_hz) * grid_hz, hi + 1, grid_hz):
        if abs(fc - center) < 60e3:
            continue
        m = np.abs(f - fc) <= 60e3
        if not m.any():
            continue
        db = 10 * np.log10(np.mean(lin[m]))
        if db > best_db:
            best, best_db = float(fc), db
    if best is None or best_db - noise < min_snr_db:
        return None
    return best
