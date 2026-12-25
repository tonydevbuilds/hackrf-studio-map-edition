"""Streaming DSP building blocks: mixer, decimators, demodulators, PSD.

Every block keeps its own state between calls, so IQ can be fed in
arbitrary-sized chunks without clicks or phase jumps.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from . import accel

AUDIO_RATE = 48_000


# --------------------------------------------------------------------------
# Basic blocks
# --------------------------------------------------------------------------
class Mixer:
    """Phase-continuous frequency shifter (multiplies by exp(-j*2*pi*f*t)).

    The oscillator for a block length is computed once and cached; each block
    then costs only two complex multiplies per sample.
    """

    def __init__(self, sample_rate: float, offset_hz: float = 0.0):
        self.fs = float(sample_rate)
        self.phase = 0.0
        self.offset = float(offset_hz)
        self._cache: tuple[int, float, np.ndarray] | None = None

    def set_offset(self, offset_hz: float) -> None:
        self.offset = float(offset_hz)

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.offset == 0.0:
            return x
        n = x.size
        step = -2.0 * math.pi * self.offset / self.fs
        c = self._cache
        if c is None or c[0] != n or c[1] != step:
            osc = np.exp(1j * step * np.arange(n, dtype=np.float64)).astype(np.complex64)
            self._cache = c = (n, step, osc)
        y = x * c[2]
        y *= np.complex64(complex(math.cos(self.phase), math.sin(self.phase)))
        self.phase = float((self.phase + step * n) % (2.0 * math.pi))
        return y

    def process_dev(self, x):
        """Same as process() for an array on the GPU (the oscillator is cached there)."""
        if self.offset == 0.0:
            return x
        xp = accel.xp()
        n = x.size
        step = -2.0 * math.pi * self.offset / self.fs
        c = getattr(self, "_dcache", None)
        if c is None or c[0] != n or c[1] != step:
            if self._cache is None or self._cache[0] != n or self._cache[1] != step:
                osc = np.exp(1j * step * np.arange(n, dtype=np.float64)).astype(np.complex64)
                self._cache = (n, step, osc)
            self._dcache = c = (n, step, accel.to_device(self._cache[2]))
        y = x * c[2]
        y *= xp.complex64(complex(math.cos(self.phase), math.sin(self.phase)))
        self.phase = float((self.phase + step * n) % (2.0 * math.pi))
        return y


class FirDecimator:
    """Stateful polyphase FIR low-pass + decimate-by-D.

    Cost is ~len(taps) multiply-adds per *output* sample, so it is cheap
    enough to run at the HackRF's full 20 Msps in numpy.
    """

    def __init__(self, taps: np.ndarray, decim: int):
        d = int(decim)
        taps = np.asarray(taps, dtype=np.float32)
        q = int(math.ceil(taps.size / d))
        padded = np.zeros(q * d, dtype=np.float32)
        padded[: taps.size] = taps
        self.D = d
        self.Q = q
        self.Lp = q * d
        # branch r holds taps h[q*D + r]
        self.branches = [padded[r::d].copy() for r in range(d)]
        self.hist = np.zeros(self.Lp - 1, dtype=np.complex64)
        self.n0 = self.Lp - 1  # index (into hist+x) of next output's newest sample

    def process(self, x: np.ndarray) -> np.ndarray:
        if not isinstance(self.hist, np.ndarray):
            self.hist = accel.to_host(self.hist)
        xx = np.concatenate((self.hist, x.astype(np.complex64, copy=False)))
        m = xx.size
        d, q = self.D, self.Q
        if m - 1 < self.n0:
            k = 0
        else:
            k = (m - 1 - self.n0) // d + 1
        if k > 0:
            # real and imaginary parts filtered separately with float32 taps: numpy's
            # complex convolve is ~3x slower than two real ones
            yr = np.zeros(k, dtype=np.float32)
            yi = np.zeros(k, dtype=np.float32)
            span = (k + q - 1) * d
            re, im = xx.real, xx.imag
            for r, h_r in enumerate(self.branches):
                a = self.n0 - r - (q - 1) * d
                yr += np.convolve(re[a: a + span: d], h_r, mode="valid")[:k]
                yi += np.convolve(im[a: a + span: d], h_r, mode="valid")[:k]
            y = np.empty(k, dtype=np.complex64)
            y.real = yr
            y.imag = yi
        else:
            y = np.zeros(0, dtype=np.complex64)
        keep = self.Lp - 1
        self.n0 = self.n0 + k * d - (m - keep)
        self.hist = xx[m - keep:].copy() if keep else np.zeros(0, np.complex64)
        return y

    def process_dev(self, x):
        """process() on the GPU: the same outputs, from one FFT convolution of the block."""
        xp = accel.xp()
        hist = accel.to_device(self.hist)
        xx = xp.concatenate((hist.astype(xp.complex64, copy=False), x.astype(xp.complex64, copy=False)))
        m = xx.size
        d = self.D
        k = 0 if m - 1 < self.n0 else (m - 1 - self.n0) // d + 1
        if k > 0:
            nf = _fast_len(m + self.Lp - 1)
            h = getattr(self, "_hf", None)
            if h is None or h[0] != nf:
                taps = np.zeros(self.Lp, np.float32)
                for r, b in enumerate(self.branches):
                    taps[r::d] = b
                self._hf = h = (nf, xp.fft.fft(xp.asarray(taps.astype(np.complex64)), nf))
            full = xp.fft.ifft(xp.fft.fft(xx, nf) * h[1])
            y = full[self.n0: self.n0 + (k - 1) * d + 1: d].astype(xp.complex64)
        else:
            y = xp.zeros(0, xp.complex64)
        keep = self.Lp - 1
        self.n0 = self.n0 + k * d - (m - keep)
        self.hist = xx[m - keep:].copy() if keep else xp.zeros(0, xp.complex64)
        return y


def _fast_len(n: int) -> int:
    """Smallest 2^a * 3^b >= n (sizes cuFFT and numpy both do quickly)."""
    best = 1 << max(0, (n - 1).bit_length())
    p3 = 1
    while p3 < best:
        v = p3
        while v < n:
            v *= 2
        best = min(best, v)
        p3 *= 3
    return best


def lowpass_taps(cutoff_norm: float, transition_norm: float) -> np.ndarray:
    """cutoff and transition are fractions of the sample rate (0..0.5)."""
    n = int(math.ceil(4.0 / max(transition_norm, 1e-3)))
    n = max(n | 1, 15)  # odd, at least 15 taps
    return signal.firwin(n, cutoff_norm * 2.0, window=("kaiser", 7.0)).astype(np.float32)


class DecimationChain:
    """Multi-stage decimation from `fs_in` down to roughly `target_rate`.

    The last stage applies the channel filter (`channel_bw` Hz wide).
    Returns samples at `self.out_rate` (not necessarily equal to target).
    """

    def __init__(self, fs_in: float, target_rate: float, channel_bw: float):
        self.stages: list[FirDecimator] = []
        rate = float(fs_in)
        factors = []
        ratio = rate / target_rate
        while ratio >= 2.0:
            d = int(min(8, math.floor(ratio)))
            factors.append(d)
            ratio /= d
        final_rate = fs_in / max(1, math.prod(factors))
        keep = 0.5 * final_rate  # band that must stay alias-free through the early stages
        for i, d in enumerate(factors):
            out = rate / d
            last = i == len(factors) - 1
            if last:
                cutoff = min(channel_bw / 2.0, 0.45 * out) / rate
                trans = max(0.1 * out / rate, cutoff * 0.25)
            else:
                # aliases only need to stay out of +-keep, so the transition can be wide
                cutoff = 0.5 * out / rate
                trans = max(out - 2.0 * keep, 0.2 * out) / rate
            self.stages.append(FirDecimator(lowpass_taps(cutoff, trans), d))
            rate = out
        if not factors:  # already at/below target: just channel filter
            cutoff = min(channel_bw / 2.0, 0.45 * rate) / rate
            self.stages.append(FirDecimator(lowpass_taps(cutoff, max(cutoff * 0.25, 0.02)), 1))
        self.out_rate = rate

    def process(self, x: np.ndarray) -> np.ndarray:
        for st in self.stages:
            x = st.process(x)
        return x

    GPU_MIN = 32768      # stages with fewer input samples than this run on the processor

    def process_dev(self, x) -> np.ndarray:
        """Input on the GPU; the big early stages run there, the small late ones here."""
        on_dev = True
        for st in self.stages:
            if on_dev and x.size >= self.GPU_MIN:
                x = st.process_dev(x)
            else:
                if on_dev:
                    x, on_dev = accel.to_host(x), False
                x = st.process(x)
        return accel.to_host(x) if on_dev else x


class Resampler:
    """Stateful linear-interpolation resampler for already band-limited audio."""

    def __init__(self, fs_in: float, fs_out: float):
        self.step = fs_in / fs_out
        self.pos = 0.0
        self.last = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x.astype(np.float32)
        xx = np.concatenate(([self.last], x)).astype(np.float64)
        n_avail = xx.size - 1  # can interpolate up to index n_avail
        t = np.arange(self.pos, n_avail, self.step)
        i = t.astype(np.int64)
        frac = t - i
        y = xx[i] * (1.0 - frac) + xx[np.minimum(i + 1, n_avail)] * frac
        self.pos = (t[-1] + self.step - n_avail) if t.size else self.pos - n_avail
        self.last = xx[-1]
        return y.astype(np.float32)


class IIR:
    """Stateful wrapper around scipy lfilter."""

    def __init__(self, b, a):
        self.b, self.a = np.asarray(b, float), np.asarray(a, float)
        self.zi = np.zeros(max(len(self.a), len(self.b)) - 1)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = signal.lfilter(self.b, self.a, x, zi=self.zi)
        return y


def deemphasis(fs: float, tau: float) -> IIR:
    """Single-pole FM de-emphasis (75 us Americas/Korea, 50 us Europe)."""
    a1 = math.exp(-1.0 / (fs * tau))
    return IIR([1.0 - a1], [1.0, -a1])


def dc_block(fs: float, corner_hz: float = 30.0) -> IIR:
    r = math.exp(-2.0 * math.pi * corner_hz / fs)
    return IIR([1.0, -1.0], [1.0, -r])


# --------------------------------------------------------------------------
# Demodulator
# --------------------------------------------------------------------------
MODES = {
    # mode: (intermediate rate target, default bandwidth Hz, allowed bandwidths)
    "WFM": (250_000, 200_000, [150_000, 200_000, 250_000]),
    "NFM": (50_000, 12_500, [6_250, 12_500, 25_000]),
    "AM": (50_000, 10_000, [5_000, 8_000, 10_000, 15_000, 25_000]),
    "USB": (50_000, 3_000, [2_400, 3_000]),
    "LSB": (50_000, 3_000, [2_400, 3_000]),
    "CW": (50_000, 500, [250, 500, 1_000]),
}

CW_PITCH = 700.0   # Hz: a CW carrier at the tuned frequency is heard as this tone


class Demodulator:
    """Channelize at `offset_hz` from the IQ centre and demodulate to audio."""

    def __init__(self, fs: float, mode: str = "WFM", offset_hz: float = 0.0,
                 bandwidth: float | None = None, deemph_tau: float = 75e-6, force: str | None = None):
        self.fs = float(fs)
        self.force = force                     # "cpu" / "gpu" (GPU tuner); None = ask accel
        self.mode = mode
        self.deemph_tau = deemph_tau
        self.bandwidth = bandwidth or MODES[mode][1]
        self.offset = float(offset_hz)
        self.mixer = Mixer(fs, offset_hz)
        self._build()
        self.squelch_db = -200.0
        self.level_db = -200.0
        self._agc = 1.0
        self.channel = None                    # the last block of the tuned channel at if_rate (plugins)
        self.audio_gain = 1.0                  # AGC gain applied to the last block (decoders undo it)
        self.mpx: np.ndarray | None = None     # last FM discriminator output (decoders tap this)
        self.envelope: np.ndarray | None = None  # last AM envelope at if_rate (the VOR decoder taps this)

    def _build(self):
        target = MODES[self.mode][0]
        bw = self.bandwidth
        ssb = self.mode in ("USB", "LSB", "CW")
        cw = self.mode == "CW"
        self.bfo = CW_PITCH if cw else 0.0
        self.mixer.set_offset(self.offset - self.bfo)
        # SSB: keep both sidebands here, then shift the wanted one to 0 Hz
        # and low-pass it to select it. CW is the same with a narrow filter
        # centred on the pitch tone.
        chan = 2 * (CW_PITCH + bw) if cw else (2 * bw if ssb else bw)
        self.chain = DecimationChain(self.fs, target, chan)
        self.if_rate = self.chain.out_rate
        if ssb:
            if cw:
                shift = CW_PITCH
            else:
                shift = bw / 2.0 if self.mode == "USB" else -bw / 2.0
            self.ssb_down = Mixer(self.if_rate, shift)   # sideband -> centred on 0 Hz
            self.ssb_up = Mixer(self.if_rate, -shift)    # and back after filtering
            ssb_lp = lowpass_taps(bw / 2.0 / self.if_rate, 0.15 * bw / self.if_rate)
            self.ssb_filter = FirDecimator(ssb_lp, 1)
        self.prev = np.complex64(1.0)
        self.deemph = deemphasis(self.if_rate, self.deemph_tau) if self.mode == "WFM" else None
        self.dcb = dc_block(self.if_rate)
        # post-demod audio low-pass before resampling to 48 kHz
        audio_bw = {"WFM": 15_000, "NFM": min(self.bandwidth / 2, 5_000),
                    "AM": min(self.bandwidth / 2, 7_500), "USB": self.bandwidth,
                    "LSB": self.bandwidth, "CW": CW_PITCH + self.bandwidth}[self.mode]
        audio_bw = min(audio_bw, 0.45 * AUDIO_RATE, 0.45 * self.if_rate)
        b = signal.firwin(63, audio_bw / (self.if_rate / 2))
        self.audio_lp = IIR(b, [1.0])
        self.resampler = Resampler(self.if_rate, AUDIO_RATE)

    # -- parameters -------------------------------------------------------
    def set_offset(self, offset_hz: float) -> None:
        self.offset = float(offset_hz)
        self.mixer.set_offset(offset_hz - self.bfo)

    def set_mode(self, mode: str, bandwidth: float | None = None) -> None:
        self.mode = mode
        self.bandwidth = bandwidth or MODES[mode][1]
        self._build()

    def set_bandwidth(self, bw: float) -> None:
        self.bandwidth = float(bw)
        self._build()

    # -- processing --------------------------------------------------------
    def _gpu(self) -> bool:
        if self.force is not None:
            return self.force == "gpu"
        return accel.use_gpu("demod", accel.key("demod", self.fs, self.mode if self.mode in ("WFM", "NFM") else "NFM"))

    def process(self, iq: np.ndarray) -> np.ndarray:
        x = None
        if self._gpu() and iq.size >= DecimationChain.GPU_MIN:
            # the blocks replace (never modify) their state, so this snapshot lets a GPU
            # failure (out of memory, driver reset) redo the block on the processor
            snap = (self.mixer.phase, [(st.hist, st.n0) for st in self.chain.stages])
            try:
                x = self.chain.process_dev(self.mixer.process_dev(accel.shared_upload(iq)))
            except Exception:  # noqa: BLE001
                if self.force == "gpu":
                    raise
                self.mixer.phase = snap[0]
                for st, (h, n0) in zip(self.chain.stages, snap[1]):
                    st.hist, st.n0 = h, n0
                x = None
        if x is None:
            x = self.chain.process(self.mixer.process(iq))
        self.channel = x
        if x.size == 0:
            return np.zeros(0, np.float32)
        p = float(np.mean(np.abs(x) ** 2)) + 1e-20
        self.level_db = 10.0 * math.log10(p)

        if self.mode == "WFM" or self.mode == "NFM":
            prev = np.concatenate(([self.prev], x[:-1]))
            self.prev = x[-1]
            a = np.angle(x * np.conj(prev)).astype(np.float64)
            # scale so that peak deviation -> ~1.0
            dev = 75_000.0 if self.mode == "WFM" else max(self.bandwidth / 4.0, 2_500.0)
            a *= self.if_rate / (2.0 * math.pi * dev)
            self.mpx = a
            if self.deemph is not None:
                a = self.deemph.process(a)
            a = self.dcb.process(a)
        elif self.mode == "AM":
            self.envelope = np.abs(x).astype(np.float64)
            a = self.dcb.process(self.envelope)
            a = self._apply_agc(a)
        else:  # SSB
            y = self.ssb_up.process(self.ssb_filter.process(self.ssb_down.process(x)))
            a = self._apply_agc(y.real.astype(np.float64))

        a = self.audio_lp.process(a)
        out = self.resampler.process(a)
        if self.level_db < self.squelch_db:
            out = np.zeros_like(out)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def _apply_agc(self, a: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(a))) + 1e-12
        target = 0.5 / peak
        # fast attack, slow decay
        self._agc = target if target < self._agc else self._agc + 0.05 * (target - self._agc)
        self.audio_gain = self._agc
        return a * self._agc


# --------------------------------------------------------------------------
# Spectrum
# --------------------------------------------------------------------------
_windows: dict[int, np.ndarray] = {}


def psd_db(iq: np.ndarray, nfft: int, max_frames: int = 16) -> np.ndarray | None:
    """Averaged, fft-shifted power spectrum in dBFS for one block of IQ.

    With a GPU that the tuner found faster, every sample of the block is used
    (50 % overlapping frames) instead of `max_frames` of them: same levels, a much
    smoother noise floor, so weak signals stand out more."""
    if iq.size >= 2 * nfft and accel.use_gpu("psd", accel.key("psd", iq.size / 0.02, nfft)):
        try:
            return _psd_gpu(iq, nfft)
        except Exception:  # noqa: BLE001 - out of GPU memory etc.: this block on the processor
            pass
    return _psd_cpu(iq, nfft, max_frames)


def _psd_cpu(iq: np.ndarray, nfft: int, max_frames: int = 16) -> np.ndarray | None:
    frames = min(iq.size // nfft, max_frames)
    if frames < 1:
        return None
    w = _windows.get(nfft)
    if w is None:
        w = signal.windows.blackmanharris(nfft).astype(np.float32)
        _windows[nfft] = w
    # spread the frames across the whole block
    step = iq.size // frames
    idx = (np.arange(frames) * step)[:, None] + np.arange(nfft)[None, :]
    seg = iq[idx] * w
    spec = np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)
    p = np.mean(np.abs(spec) ** 2, axis=0) / (np.sum(w) ** 2)
    return (10.0 * np.log10(p + 1e-20)).astype(np.float32)


_dwindows: dict[int, object] = {}
_PSD_CHUNK = 1 << 23          # complex samples per GPU FFT batch (64 MB)


def _psd_gpu(iq: np.ndarray, nfft: int) -> np.ndarray | None:
    xp = accel.xp()
    x = accel.shared_upload(iq)
    hop = nfft // 2
    nfr = (x.size - nfft) // hop + 1
    if nfr < 1:
        return None
    w = _dwindows.get(nfft)
    if w is None:
        if nfft not in _windows:
            _windows[nfft] = signal.windows.blackmanharris(nfft).astype(np.float32)
        w = _dwindows[nfft] = (accel.to_device(_windows[nfft]), float(np.sum(_windows[nfft]) ** 2))
    win, norm = w
    from numpy.lib.stride_tricks import as_strided as np_strided
    strided = np_strided if xp is np else xp.lib.stride_tricks.as_strided
    acc = xp.zeros(nfft, xp.float32)
    per = max(1, _PSD_CHUNK // nfft)
    for f0 in range(0, nfr, per):
        nf = min(per, nfr - f0)
        base = x[f0 * hop:]
        seg = strided(base, shape=(nf, nfft), strides=(hop * base.itemsize, base.itemsize)) * win
        sp = xp.fft.fft(seg, axis=1)
        acc += (sp.real * sp.real + sp.imag * sp.imag).sum(axis=0)
    p = xp.fft.fftshift(acc / (nfr * norm))
    return accel.to_host((10.0 * xp.log10(p + 1e-20)).astype(xp.float32))


class PsdComputer:
    """psd_db with a fixed size and a forced place to run (for the GPU tuner and tests)."""

    def __init__(self, nfft: int, force: str | None = None, max_frames: int = 16):
        self.nfft, self.force, self.max_frames = int(nfft), force, max_frames

    def compute(self, iq: np.ndarray):
        if self.force == "gpu":
            return _psd_gpu(iq, self.nfft)
        if self.force == "ref":                  # the processor doing exactly what the GPU does
            return _psd_ref(iq, self.nfft)
        if self.force == "cpu":
            return _psd_cpu(iq, self.nfft, self.max_frames)
        return psd_db(iq, self.nfft, self.max_frames)


def _psd_ref(iq: np.ndarray, nfft: int) -> np.ndarray | None:
    hop = nfft // 2
    nfr = (iq.size - nfft) // hop + 1
    if nfr < 1:
        return None
    w = signal.windows.blackmanharris(nfft).astype(np.float32)
    idx = (np.arange(nfr) * hop)[:, None] + np.arange(nfft)[None, :]
    sp = np.fft.fft(iq[idx] * w, axis=1)
    p = np.fft.fftshift((np.abs(sp) ** 2).sum(axis=0) / (nfr * np.sum(w) ** 2))
    return (10.0 * np.log10(p + 1e-20)).astype(np.float32)
