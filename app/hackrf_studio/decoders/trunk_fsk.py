"""Shared plumbing for the binary-FSK trunking control-channel decoders
(smartnet.py, edacs.py, ltr.py, mpt1327.py).  Receive only.

Signal chain, per channel
-------------------------
1. Channelizer: the overlap-save filter bank from acars.py (one FFT per hop for
   every channel), with a per-protocol cut-off and output rate.
2. FM discriminator (Hz).  Optional protocol stage on the discriminator output:
   * "ffsk": audio FFSK (MPT 1327: 1200 / 1800 Hz tones) is mixed down by its
     centre tone (1500 Hz), low-passed and FM-discriminated a second time, which
     turns it into plain binary FSK (+-300 Hz).
   * "lowpass": sub-audible data (LTR) is low-passed and decimated to ~16
     samples per bit, which also removes the voice above it.
3. Matched filter: integrate-and-dump over one bit (boxcar, fractional taps).
4. BitSlicer: symbol timing from the baud-rate spectral line of the squared
   signal (Oerder & Meyr), re-estimated every 64 bits and followed with a
   loop gain of 1/2; bits are read by linear interpolation at the bit centres.
   Frequency offset and level are removed with a per-hop 10/90 percentile
   fit, so the output is a soft bit stream with nominal values +-1.
5. Framer (protocol): sync-word correlation on the hard bits (both
   polarities), then the protocol's own error correction and CRC/BCH check.
   A frame that fails its check is dropped and the search goes on one bit later.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import signal

from .acars import Channelizer as _AcarsChannelizer
from .acars import plan_tuning as _acars_plan_tuning
from .common import ChannelAfc
from .rxqueue import QueuedReceiver

DEFAULT_RATES = (2e6, 2.4e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def bits_of(value: int, n: int) -> np.ndarray:
    """MSB first."""
    return np.array([(int(value) >> (n - 1 - i)) & 1 for i in range(n)], np.int8)


def int_of(bits) -> int:
    v = 0
    for b in np.asarray(bits).ravel():
        v = (v << 1) | int(b)
    return v


def poly_mod(value: int, gen: int) -> int:
    """Remainder of value(x) / gen(x) over GF(2) (ints, MSB = highest power)."""
    g_deg = gen.bit_length() - 1
    for i in range(value.bit_length() - 1, g_deg - 1, -1):
        if value >> i & 1:
            value ^= gen << (i - g_deg)
    return value


def poly_mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


class CyclicCode:
    """Systematic (shortened) cyclic code over n_info info bits with generator gen;
    corrects up to t bit errors by syndrome table look-up (the table is checked to be
    unambiguous for the error patterns it holds)."""

    def __init__(self, gen: int, n_info: int, t: int):
        self.gen = gen
        self.r = gen.bit_length() - 1
        self.k = n_info
        self.n = n_info + self.r
        self.t = t
        self.table: dict[int, int] = {}
        single = [poly_mod(1 << i, gen) for i in range(self.n)]
        pats = [(1 << i, single[i]) for i in range(self.n)]
        if t >= 2:
            pats += [((1 << i) | (1 << j), single[i] ^ single[j]) for i in range(self.n) for j in range(i)]
        for e, s in pats:
            if s == 0 or s in self.table:
                raise ValueError("code cannot correct this many errors")
            self.table[s] = e

    def encode(self, info: int) -> int:
        v = (int(info) & ((1 << self.k) - 1)) << self.r
        return v | poly_mod(v, self.gen)

    def decode(self, word: int) -> tuple[int | None, int]:
        """n-bit word -> (info or None if uncorrectable, bit errors corrected)."""
        s = poly_mod(int(word), self.gen)
        if s == 0:
            return word >> self.r, 0
        e = self.table.get(s)
        if e is None:
            return None, -1
        return (word ^ e) >> self.r, bin(e).count("1")


# --------------------------------------------------------------------------
# Tuning plan
# --------------------------------------------------------------------------
def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4,
                label: str = "CC") -> tuple[float, float, list[dict]]:
    """Centre frequency and the lowest sample rate that holds every control channel
    (Hz, or dicts with "freq") at least dc_guard from the DC spike.  Returns
    (centre_hz, fs, channels with "freq_offset").  Raises ValueError if they don't fit."""
    chans = []
    for c in control_freqs:
        d = dict(c) if isinstance(c, dict) else {"freq": float(c)}
        d.setdefault("label", f"{label} {d['freq'] / 1e6:.5f} MHz")
        chans.append(d)
    return _acars_plan_tuning(chans, rates, dc_guard=dc_guard, edge=edge)


# --------------------------------------------------------------------------
# Demodulation
# --------------------------------------------------------------------------
def boxcar(sps: float) -> np.ndarray:
    """Integrate-and-dump over one bit at a fractional samples/bit."""
    half = sps / 2.0
    m = int(math.ceil(half))
    j = np.arange(-m, m + 1, dtype=np.float64)
    w = np.clip(np.minimum(j + 0.5, half) - np.maximum(j - 0.5, -half), 0.0, None)
    return w / w.sum()


class BitSlicer:
    """Matched-filtered FSK samples -> soft bits (nominal +-1) at the bit centres."""

    HOP_BITS = 64
    GAIN = 0.5

    def __init__(self, fs: float, baud: float):
        self.fs = float(fs)
        self.sps = self.fs / float(baud)
        self.hop = int(round(self.HOP_BITS * self.sps))
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, np.float64)
        self.base = 0                  # absolute index of buf[0]
        self.t = None                  # next bit centre (index into buf)
        self.dc = 0.0
        self.amp = 0.0

    def _timing(self, i0: int, seg: np.ndarray) -> tuple[float, float]:
        """Bit-centre phase (index into buf, nearest to i0) and its quality 0..1."""
        s = seg - seg.mean()
        p = s * s
        n = (self.base + i0 + np.arange(seg.size)) / self.sps
        e = complex(np.dot(p, np.exp(-2j * np.pi * (n % 1.0))))
        q = abs(e) / (float(p.sum()) + 1e-12)
        c = (-math.atan2(e.imag, e.real) / (2 * math.pi)) * self.sps     # absolute phase mod sps
        rel = (c - (self.base + i0)) % self.sps
        return i0 + rel, q

    def process(self, y: np.ndarray) -> np.ndarray:
        self.buf = np.concatenate([self.buf, np.asarray(y, np.float64)])
        out = []
        while True:
            if self.t is None:
                if self.buf.size < self.hop + 2:
                    break
                self.t, _q = self._timing(0, self.buf[:self.hop])
            i0 = int(self.t)
            if self.buf.size - i0 < self.hop + int(self.sps) + 3:
                break
            c, q = self._timing(i0, self.buf[i0:i0 + self.hop])
            if q > 0.05:
                err = (c - self.t + self.sps / 2) % self.sps - self.sps / 2
                self.t += self.GAIN * err
            nb = int((i0 + self.hop - self.t) // self.sps) + 1
            pos = self.t + np.arange(nb) * self.sps
            v = np.interp(pos, np.arange(self.buf.size), self.buf)
            lo, hi = np.percentile(v, (10, 90))
            amp = 0.5 * (hi - lo)
            if amp > 1e-9:
                self.dc, self.amp = 0.5 * (hi + lo), amp
            out.append((v - self.dc) / (self.amp if self.amp > 1e-9 else 1.0))
            self.t += nb * self.sps
            cut = max(0, int(self.t) - 2)
            self.buf = self.buf[cut:]
            self.base += cut
            self.t -= cut
        return np.concatenate(out) if out else np.zeros(0)


class _Channelizer(_AcarsChannelizer):
    pass


def make_channelizer(fs: float, offsets, cutoff: float, target: float):
    cls = type("_Chz", (_Channelizer,), {"CUTOFF": float(cutoff)})
    return cls(fs, offsets, target=target)


class FskDemod:
    """Channel samples (complex, fs) -> soft bits.  mode: "fsk" | "ffsk" | "lowpass"."""

    def __init__(self, fs: float, baud: float, mode: str = "fsk", ffsk_centre: float = 1500.0,
                 lowpass_hz: float = 0.0):
        self.fs = float(fs)
        self.baud = float(baud)
        self.mode = mode
        self.ffsk_centre = ffsk_centre
        rate = self.fs
        self.pre = None
        self.dec = 1
        if mode == "ffsk":
            self.pre = signal.firwin(63, 900.0, fs=self.fs).astype(np.float64)
        elif mode == "lowpass":
            self.dec = max(1, int(self.fs / (16 * self.baud)))
            self.sos = signal.butter(4, lowpass_hz, fs=self.fs, output="sos")
            rate = self.fs / self.dec
        self.rate = rate
        # the Butterworth low-pass already band-limits sub-audible data; a boxcar on top only adds ISI
        self.h = np.array([1.0]) if mode == "lowpass" else boxcar(rate / self.baud)
        self.slicer = BitSlicer(rate, self.baud)
        self.reset()

    def reset(self) -> None:
        self.z_last = None
        self.zi_pre = None
        if self.mode == "ffsk":
            self.zi_pre = np.zeros(self.pre.size - 1, np.complex128)
        elif self.mode == "lowpass":
            self.zi_pre = np.zeros((self.sos.shape[0], 2))
        self.zi = np.zeros(self.h.size - 1)
        self.n_abs = 0                    # samples seen (ffsk mixer phase / decimation phase)
        self.a_last = None
        self.mix_ph = 0.0
        self.slicer.reset()

    def process(self, z: np.ndarray) -> np.ndarray:
        if z.size == 0:
            return np.zeros(0)
        prev = z[:1] if self.z_last is None else np.array([self.z_last], np.complex64)
        zz = np.concatenate([prev, z])
        d = np.angle(zz[1:] * np.conj(zz[:-1])).astype(np.float64) * (self.fs / (2 * np.pi))
        self.z_last = z[-1]
        n0 = self.n_abs
        self.n_abs += z.size
        if self.mode == "ffsk":
            w = 2 * np.pi * self.ffsk_centre / self.fs
            a = d * np.exp(-1j * (self.mix_ph + w * np.arange(d.size)))
            self.mix_ph = (self.mix_ph + w * d.size) % (2 * np.pi)
            a, self.zi_pre = signal.lfilter(self.pre, [1.0], a, zi=self.zi_pre)
            pa = a[:1] if self.a_last is None else np.array([self.a_last])
            aa = np.concatenate([pa, a])
            d = -np.angle(aa[1:] * np.conj(aa[:-1])) * (self.fs / (2 * np.pi))     # low tone = 1
            self.a_last = a[-1]
        elif self.mode == "lowpass":
            d, self.zi_pre = signal.sosfilt(self.sos, d, zi=self.zi_pre)
            first = (-n0) % self.dec
            d = d[first::self.dec]
        y, self.zi = signal.lfilter(self.h, [1.0], d, zi=self.zi)
        return self.slicer.process(y)


# --------------------------------------------------------------------------
# Framing
# --------------------------------------------------------------------------
class Framer:
    """Sync search on a soft bit stream.  Subclasses set SYNC (bit string), SYNC_AT
    (bit index of the sync inside the frame), FRAME_BITS, MAX_SYNC_ERRORS and
    implement decode(frame_soft (polarity already applied, nominal +-1)) ->
    (ok, info) ; ok frames are passed to on_frame(info, now)."""

    SYNC = "1"
    SYNC_AT = 0
    FRAME_BITS = 1
    MAX_SYNC_ERRORS = 0
    INVERTED_OK = True
    BAUD = 1.0

    def __init__(self):
        self.sync = np.array([1.0 if c == "1" else -1.0 for c in self.SYNC])
        self.buf = np.zeros(0)
        self.counts = {"frames": 0, "check_failed": 0, "corrected": 0}
        self.polarity = 0
        self.buf0 = 0                 # absolute bit index of buf[0]
        self.sig_t = 0.0              # signal time (s) of the frame being handed to on_frame

    def reset(self) -> None:
        self.buf0 += self.buf.size
        self.buf = np.zeros(0)

    def feed(self, soft: np.ndarray, now: float) -> None:
        self.buf = np.concatenate([self.buf, soft])
        L = self.sync.size
        n = self.buf.size
        last_start = n - self.FRAME_BITS              # last frame start we can decode now
        if last_start < 0:
            return
        hard = np.where(self.buf >= 0, 1.0, -1.0)
        # sync of a frame starting at s sits at s + SYNC_AT
        lo = self.SYNC_AT
        hi = last_start + self.SYNC_AT + L
        corr = np.correlate(hard[lo:hi], self.sync, "valid")    # index i -> frame start i
        thr = L - 2 * self.MAX_SYNC_ERRORS
        cand = np.flatnonzero((corr >= thr) | ((corr <= -thr) if self.INVERTED_OK else False))
        nxt = 0
        for i in cand:
            i = int(i)
            if i < nxt:
                continue
            pol = 1.0 if corr[i] > 0 else -1.0
            fr = self.buf[i:i + self.FRAME_BITS] * pol
            # level fit on the sync bits
            sv = fr[self.SYNC_AT:self.SYNC_AT + L]
            a = float(np.dot(sv, self.sync)) / L
            b = float(sv.mean() - a * self.sync.mean())
            if a <= 0.2:
                continue
            fr = (fr - b) / a
            ok, info = self.decode(fr)
            if ok:
                self.counts["frames"] += 1
                self.polarity = int(pol)
                self.sig_t = (self.buf0 + i) / self.BAUD
                self.on_frame(info, now)
                nxt = i + self.FRAME_BITS - self.SYNC_AT
            elif info == "check":
                self.counts["check_failed"] += 1
        keep = min(max(nxt, last_start + 1), n)
        self.buf = self.buf[keep:]
        self.buf0 += keep

    def decode(self, fr: np.ndarray):            # pragma: no cover - abstract
        raise NotImplementedError

    def on_frame(self, info, now: float) -> None:     # pragma: no cover - abstract
        raise NotImplementedError


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class _Channel:
    def __init__(self, rx: FskTrunkReceiver, fs: float, cfg: dict, index: int):
        self.cfg = cfg
        self.index = index
        self.freq = float(cfg.get("freq", 0.0))
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.label = str(cfg.get("label", f"{rx.PROTOCOL} {self.freq / 1e6:.5f} MHz"))
        self.demod = FskDemod(fs, rx.BAUD, rx.DEMOD, lowpass_hz=rx.LOWPASS_HZ)
        self.framer = rx.make_framer(self)
        self.messages: list[dict] = []
        self.level_db = None
        self.last_t = 0.0
        self.cpu = 0.0

    def feed(self, z: np.ndarray, now: float) -> None:
        t0 = time.thread_time()
        if z.size:
            p = float(np.mean(z.real * z.real + z.imag * z.imag))
            self.level_db = 10 * math.log10(p + 1e-20)
            self.framer.feed(self.demod.process(z), now)
        self.cpu += time.thread_time() - t0

    def gap(self) -> None:
        self.framer.feed(np.zeros(0), time.time())
        self.framer.reset()
        self.demod.reset()

    def emit(self, m: dict, now: float) -> None:
        m.setdefault("time", now)
        m.update(freq=self.freq, label=self.label)
        m.setdefault("level_db", None if self.level_db is None else round(self.level_db, 1))
        self.last_t = now
        self.messages.append(m)


class FskTrunkReceiver(QueuedReceiver):
    """Base receiver: one or more control channels inside the IQ stream.

    channels: [{"freq": Hz (reported), "freq_offset": Hz from the IQ centre, "label": str}]
    process(iq) (radio thread) only queues a copy; a worker thread demodulates.
    threaded=False decodes inside process()."""

    PROTOCOL = ""
    BAUD = 1.0
    DEMOD = "fsk"
    LOWPASS_HZ = 0.0
    CUTOFF = 8e3
    TARGET = 20e3
    FRAMES_PER_S = 1.0           # on a busy control channel (for detect())
    MAX_QUEUE_BYTES = 128 << 20

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True):
        super().__init__(fs, threaded)
        self.THREAD_NAME = self.PROTOCOL or "trunk"
        if not channels:
            raise ValueError("no channels")
        for c in channels:
            if abs(float(c.get("freq_offset", 0.0))) > 0.48 * self.fs:
                raise ValueError(f"channel {c.get('freq')} is outside the tuned band")
        self.chz = make_channelizer(self.fs, [float(c.get("freq_offset", 0.0)) for c in channels],
                                    self.CUTOFF, self.TARGET)
        self.channels = [_Channel(self, self.chz.fs_out, dict(c), i) for i, c in enumerate(channels)]
        # narrow channel filters: correct sooner, before the signal reaches the filter edge
        self.afc = ChannelAfc(self.chz, [c.get("freq", 0.0) for c in channels], min(4000.0, 0.45 * self.CUTOFF))
        self._start_thread()

    def make_framer(self, ch: _Channel) -> Framer:       # pragma: no cover - abstract
        raise NotImplementedError

    def _work(self, x: np.ndarray, wall: float) -> None:
        y = self.chz.process(x)
        if y.shape[1]:
            for i, ch in enumerate(self.channels):
                ch.feed(y[i], wall)
            self.afc.feed(y, [i for i, ch in enumerate(self.channels) if ch.messages])
        self._collect()

    def _reset(self) -> None:
        self.chz.reset()
        for ch in self.channels:
            ch.gap()
        self._collect()

    def _collect(self) -> None:
        out = []
        for ch in self.channels:
            if ch.messages:
                out += ch.messages
                ch.messages = []
        self._emit(out)

    def take_messages(self) -> list[dict]:
        """Decoded messages (check passed) since the last call, oldest first."""
        return self.take_events()

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued is decoded, then decode what's left in the buffers."""
        super().flush(timeout)
        self.gap()
        super().flush(timeout)

    def stats(self) -> dict:
        now = time.time()
        chans = []
        for ch in self.channels:
            d = dict(ch.framer.counts)
            d.update(freq=ch.freq, freq_offset=ch.offset, label=ch.label,
                     level_db=None if ch.level_db is None else round(ch.level_db, 1),
                     last_message=ch.last_t or None, locked=bool(ch.last_t and now - ch.last_t < 3.0))
            d.update(ch.framer.extra_stats() if hasattr(ch.framer, "extra_stats") else {})
            chans.append(d)
        st = self.base_stats()
        st.update(protocol=self.PROTOCOL, channels=chans,
                  frames=sum(c["frames"] for c in chans),
                  check_failed=sum(c["check_failed"] for c in chans),
                  corrected=sum(c["corrected"] for c in chans),
                  locked=any(c["locked"] for c in chans), channel_rate=self.chz.fs_out,
                  afc_hz=round(self.chz.shift_hz))
        return st

    # ---- auto-detection
    @classmethod
    def detect_frames(cls, iq, fs: float, offset_hz: float = 0.0, **kw) -> tuple[int, float]:
        """(frames that passed their check, seconds of signal)."""
        rx = cls(fs, [{"freq": 0.0, "freq_offset": float(offset_hz), "label": "detect"}], threaded=False, **kw)
        x = np.asarray(iq, np.complex64)
        step = 1 << 16
        for i in range(0, x.size, step):
            rx.process(x[i:i + step])
        rx.flush()
        rx.take_messages()
        n = sum(ch.framer.counts["frames"] for ch in rx.channels)
        rx.close()
        return n, x.size / float(fs)

    @classmethod
    def detect(cls, iq, fs: float, offset_hz: float = 0.0) -> float:
        """0..1 confidence that the channel at offset_hz carries this protocol's control
        channel (decodes ~1 s; frames must pass their CRC/BCH check)."""
        n, dur = cls.detect_frames(iq, fs, offset_hz)
        need = max(2.0, 0.25 * cls.FRAMES_PER_S * dur)
        return float(min(1.0, n / need)) if n >= 2 else 0.0


# --------------------------------------------------------------------------
# Modulation (test signals)
# --------------------------------------------------------------------------
def _nrz_freq(bits, sps: int, bt: float = 0.5) -> np.ndarray:
    """+-1 NRZ at sps samples/bit, Gaussian-filtered (BT), peak ~1."""
    b = np.asarray(bits, np.float64) * 2 - 1
    x = np.repeat(b, sps)
    sigma = math.sqrt(math.log(2)) / (2 * math.pi * bt) * sps
    m = int(3 * sigma) + 1
    g = np.exp(-0.5 * (np.arange(-m, m + 1) / sigma) ** 2)
    g /= g.sum()
    return np.convolve(x, g, mode="same")


def fsk_modulate(bits, baud: float, deviation: float, fs: float, offset_hz: float = 0.0,
                 amplitude: float = 0.5, snr_db: float | None = None, rng=None, mode: str = "fsk",
                 baud_error: float = 0.0, bt: float = 0.5, audio=None, ffsk_tones=(1200.0, 1800.0),
                 noise_bw: float = 12.5e3) -> np.ndarray:
    """Binary FSK test signal, complex64 IQ at fs with the carrier at offset_hz.

    mode "fsk": bit 1 -> +deviation.  mode "ffsk": phase-continuous audio FFSK
    (bit 1 -> ffsk_tones[0], bit 0 -> ffsk_tones[1]) frequency-modulated with peak
    deviation.  audio: optional function t -> extra modulating signal in Hz (voice).
    snr_db: complex white noise for that SNR in noise_bw."""
    rng = rng if rng is not None else np.random.default_rng()
    bits = np.asarray(bits, np.int64)
    baud_tx = baud * (1 + baud_error)
    if mode == "ffsk":
        fsi = 48000.0
        nb = bits.size
        n = int(nb * fsi / baud_tx)
        t = np.arange(n) / fsi
        k = np.minimum((t * baud_tx).astype(np.int64), nb - 1)
        tone = np.where(bits[k] == 1, ffsk_tones[0], ffsk_tones[1])
        ph = 2 * np.pi * np.cumsum(tone) / fsi
        fr = deviation * np.sin(ph)
    else:
        sps = max(8, int(math.ceil(48000.0 / baud)))
        fsi_nom = sps * baud
        fr = deviation * _nrz_freq(bits, sps, bt)
        fsi = fsi_nom * (1 + baud_error)
    if audio is not None:
        fr = fr + audio(np.arange(fr.size) / fsi)
    ph = 2 * np.pi * np.cumsum(fr) / fsi
    n_out = int(fr.size * fs / fsi)
    t = np.arange(n_out) / fs
    phase = np.interp(t * fsi, np.arange(fr.size), ph) + 2 * np.pi * offset_hz * t + rng.uniform(0, 2 * np.pi)
    x = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    if snr_db is not None:
        p_noise_chan = amplitude ** 2 / 10 ** (snr_db / 10)
        sigma = math.sqrt(p_noise_chan * fs / noise_bw / 2)
        x += (rng.normal(0, sigma, n_out) + 1j * rng.normal(0, sigma, n_out)).astype(np.complex64)
    return x


def message(protocol: str, kind: str, name: str, **kw) -> dict:
    """Message dict with the keys every trunking decoder fills (P25-compatible names)."""
    d = {"protocol": protocol, "kind": kind, "name": name, "talkgroup": None, "source": None, "channel": None,
         "voice_freq": None, "encrypted": False, "emergency": False}
    d.update(kw)
    return d
