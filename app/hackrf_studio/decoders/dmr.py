"""DMR (ETSI TS 102 361) base-station control-channel receiver: HackRF IQ in, decoded
CSBKs and call headers out.  Receive only; nothing here ever decrypts anything.

What it does and does not do
----------------------------
* Decodes the BS-sourced (repeater / base station) outbound channel: Tier III trunking
  CSBKs (channel grants, C_ALOHA with the system identity code, C_BCAST announcements),
  Motorola Capacity Plus channel status (rest channel, active channels) and Connect Plus
  channel grants, voice LC headers / terminators (group or private call, source,
  destination, FLCO, the privacy bit of the service options) and privacy (PI) headers,
  which are reported only as "this call is encrypted".  Talkgroups, radio ids, colour code
  and the time slot of every message are reported.
* Voice (AMBE+2) is not decoded.  Data bursts after a data header, multi-block CSBKs (MBC),
  the short LC in the CACH and the embedded LC in voice superframes are counted, not parsed.
* MS-sourced and direct-mode (TDMA DMO) sync patterns are not searched for.

Signal chain
------------
1. Channelizer shared with P25 (overlap-save filter bank, 9 kHz cut-off, ~31 kHz out).
2. FM discriminator (Hz) and a root-raised-cosine matched filter (alpha 0.2, 4800 sym/s).
3. Sync: normalised DC-free correlation with the 24-symbol BS data sync at every sample
   (the BS voice sync is its negative, so |c| finds both); a least-squares fit of the sync
   samples gives level, offset (tuning error) and polarity.
4. The 144-symbol slot around the sync (CACH + burst) is sampled.  CACH: TACT Hamming(7,4)
   gives the time slot of the burst; slot type: Golay(20,8) gives colour code and data type;
   info: BPTC(196,96) (interleave 181 mod 196, Hamming(15,11) rows, Hamming(13,9) columns),
   then the CRC-CCITT (CSBK, PI and data headers, each with its own mask) or RS(12,9)
   (voice LC header / terminator, masked) check.  The uncorrected bits are tried first, so a
   clean burst passes even if an FEC table differs from the radios'.

This module also holds the helpers the other digital trunking decoders (nxdn.py, tetra.py)
share: the root-raised-cosine filter, a 4FSK modulator, a K=5 convolutional code with a
soft Viterbi decoder, a bitwise CRC, the threaded multi-channel receiver base and the 4FSK
sync/symbol engine.

Formats re-implemented from memory of ETSI TS 102 361-1/-2/-4 and of the descriptions in
the open-source DSD-FME, OP25, SDRTrunk and MMDVM projects (nothing pasted).  They round-trip
with dmr_modulate; items NOT checked against an over-the-air recording are listed in
UNVERIFIED.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from fractions import Fraction

import numpy as np
from scipy import signal

from .acars import Channelizer as _AcarsChannelizer
from .acars import plan_tuning as _acars_plan_tuning
from .common import ChannelAfc
from .p25 import crc_ccitt

UNVERIFIED = [
    "Golay(20,8) slot type: built as the shortened extended Golay(24,12) (g=0xC75); the info bits "
    "are systematic, and a failed slot type falls back to trying every CRC mask",
    "Hamming(15,11)/(13,9) parity equations of BPTC(196,96) (as recalled from MMDVM); the CRC is "
    "checked on the uncorrected bits first",
    "CACH TACT bit positions (0,4,8,12,14,18,22), its Hamming(7,4) equations and that TC names the "
    "slot of the burst that follows the CACH",
    "Tier III CSBK opcodes/fields: C_ALOHA 0x19, C_BCAST 0x28 (Adjacent_Site parms layout is a guess), "
    "PV/TV/BTV/PD/TD grants 0x30-0x36, P_CLEAR 0x2E, P_PROTECT 0x2F, C_AHOY 0x1C",
    "Capacity Plus channel status (FID 0x10, CSBKO 0x3E): rest LSN in the low nibble of octet 2, "
    "activity bitmap in octet 3, one 8-bit talkgroup per active LSN",
    "Connect Plus voice grant (FID 0x06, CSBKO 0x03): source 24, group 24, LCN 5, slot 1",
    "Privacy (PI) header field layout (algorithm octet 0, key id octet 2) - only reported as encrypted",
    "DMR deviation 648 Hz per symbol unit and RRC alpha 0.2 shaping in the test modulator",
]

BAUD = 4800.0
DEV_UNIT = 648.0                       # +-1 -> +-648 Hz, +-3 -> +-1944 Hz
DEFAULT_RATES = (2e6, 2.4e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)
DIBIT_TO_SYM = np.array([1.0, 3.0, -1.0, -3.0])          # dibit 00:+1 01:+3 10:-1 11:-3


# ==========================================================================
# Shared helpers (also used by nxdn.py and tetra.py)
# ==========================================================================
def hex_to_dibits(v: int, n_dibits: int) -> np.ndarray:
    return np.array([(v >> (2 * (n_dibits - 1 - i))) & 3 for i in range(n_dibits)], np.int64)


def bits_to_dibits(bits) -> np.ndarray:
    b = np.asarray(bits, np.int64).reshape(-1, 2)
    return b[:, 0] * 2 + b[:, 1]


def dibits_to_bits(d) -> np.ndarray:
    d = np.asarray(d, np.int64)
    return np.stack([(d >> 1) & 1, d & 1], axis=1).ravel()


def slice_symbols(s) -> np.ndarray:
    """Normalised 4FSK symbols (nominal +-1, +-3) -> dibits."""
    s = np.asarray(s)
    return np.where(s >= 0, np.where(s > 2, 1, 0), np.where(s < -2, 3, 2)).astype(np.int64)


def soft_bits(s) -> np.ndarray:
    """Normalised 4FSK symbols -> soft bits (positive = 1), two per symbol."""
    s = np.asarray(s, np.float64)
    return np.stack([-s, np.abs(s) - 2.0], axis=1).ravel()


def int_to_bits(v: int, n: int) -> np.ndarray:
    return np.array([(int(v) >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)


def bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def bits_to_bytes(bits) -> bytes:
    return bytes(np.packbits(np.asarray(bits, np.uint8)))


def bytes_to_bits(b, n: int | None = None) -> np.ndarray:
    out = np.unpackbits(np.frombuffer(bytes(b), np.uint8))
    return out if n is None else out[:n]


def crc_bits(bits, poly: int, width: int, init: int = 0, xorout: int = 0) -> int:
    """Bitwise MSB-first CRC over a bit sequence (any length)."""
    top = 1 << (width - 1)
    mask = (1 << width) - 1
    reg = init & mask
    for b in bits:
        fb = (1 if reg & top else 0) ^ (int(b) & 1)
        reg = (reg << 1) & mask
        if fb:
            reg ^= poly
    return reg ^ xorout


def rrc_taps(sps: float, alpha: float, span: int = 8) -> np.ndarray:
    """Root-raised-cosine impulse response at a (fractional) samples/symbol, peak-normalised."""
    n = int(math.ceil(span * sps / 2))
    t = np.arange(-n, n + 1) / sps
    h = np.empty(t.size)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - alpha + 4 * alpha / math.pi
        elif abs(abs(ti) - 1 / (4 * alpha)) < 1e-9:
            h[i] = alpha / math.sqrt(2) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * alpha))
                                           + (1 - 2 / math.pi) * math.cos(math.pi / (4 * alpha)))
        else:
            h[i] = (math.sin(math.pi * ti * (1 - alpha)) + 4 * alpha * ti * math.cos(math.pi * ti * (1 + alpha))) \
                / (math.pi * ti * (1 - (4 * alpha * ti) ** 2))
    return h / h.max()


def add_noise(x: np.ndarray, amplitude: float, snr_db: float | None, fs: float, bw: float, rng) -> np.ndarray:
    """Complex white noise for snr_db measured in a bw-wide channel."""
    if snr_db is None:
        return x
    p = amplitude ** 2 / 10 ** (snr_db / 10)
    sigma = math.sqrt(p * fs / bw / 2)
    n = x.size
    return x + (rng.normal(0, sigma, n) + 1j * rng.normal(0, sigma, n)).astype(np.complex64)


def fsk4_modulate(dibits, baud: float, dev_unit: float, fs: float, offset_hz: float = 0.0,
                  amplitude: float = 0.5, alpha: float = 0.2, snr_db: float | None = None,
                  noise_bw: float = 12.5e3, baud_error: float = 0.0, rng=None) -> np.ndarray:
    """4FSK test signal (complex64 at fs, carrier at offset_hz): RRC-shaped frequency pulses,
    dibit map 01:+3 00:+1 10:-1 11:-3, dev_unit Hz per symbol unit."""
    rng = rng if rng is not None else np.random.default_rng()
    sps = 10
    fsi = sps * baud
    g = rrc_taps(sps, alpha, 10)
    g = g / np.convolve(g, g / g.sum()).max()            # cascade with the receiver's RRC: unit peak
    syms = DIBIT_TO_SYM[np.asarray(dibits, np.int64)] * dev_unit
    imp = np.zeros(syms.size * sps)
    imp[::sps] = syms
    fr = np.convolve(imp, g, mode="same")
    if baud_error:
        n = fr.size
        t_new = np.arange(int(n / (1 + baud_error))) * (1 + baud_error)
        fr = np.interp(t_new, np.arange(n), fr)
    ph = 2 * np.pi * np.cumsum(fr) / fsi
    n_out = int(fr.size * fs / fsi)
    t = np.arange(n_out) / fs
    phase = np.interp(t * fsi, np.arange(fr.size), ph) + 2 * np.pi * offset_hz * t + rng.uniform(0, 2 * np.pi)
    x = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    return add_noise(x, amplitude, snr_db, fs, noise_bw, rng)


def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling by the nearest small rational ratio."""
    r = Fraction(fs_out / fs_in).limit_denominator(4000)
    return signal.resample_poly(x, r.numerator, r.denominator)


class ConvCode:
    """Rate 1/n, K=5 feed-forward convolutional code with zero tail; soft Viterbi decoder.

    gens: generator ints, bit i = coefficient of D^i.  Soft values: positive = bit 1,
    0 = erased (punctured)."""

    def __init__(self, gens, K: int = 5):
        self.gens = list(gens)
        self.K = K
        self.n = len(self.gens)
        S = 1 << (K - 1)
        self.S = S
        out = np.zeros((S, 2, self.n))
        for s in range(S):
            for b in range(2):
                reg = b | (s << 1)                       # bit i = u(k-i)
                for j, g in enumerate(self.gens):
                    out[s, b, j] = bin(reg & g).count("1") & 1
        self.sign = 1.0 - 2.0 * out                      # +1 for a 0 bit, -1 for a 1 bit
        ns = np.arange(S)
        self.b = ns & 1
        self.p0 = ns >> 1
        self.p1 = (ns >> 1) | (S >> 1)

    def encode(self, bits) -> np.ndarray:
        u = np.asarray(bits, np.int64)
        out = np.zeros((u.size, self.n), np.uint8)
        for j, g in enumerate(self.gens):
            taps = [(g >> i) & 1 for i in range(self.K)]
            out[:, j] = np.convolve(u, taps)[:u.size] & 1
        return out.ravel()

    def invert_first(self, soft) -> np.ndarray | None:
        """Error-free shortcut: recover the input from the first generator's output alone and
        accept it only if re-encoding reproduces every received (unpunctured) hard bit."""
        r = np.asarray(soft, np.float64).reshape(-1, self.n)
        if np.any(r[:, 0] == 0):
            return None
        g = self.gens[0]
        if not g & 1:
            return None
        y = (r[:, 0] > 0).astype(np.int64)
        taps = [i for i in range(1, self.K) if (g >> i) & 1]
        u = np.zeros(y.size, np.int64)
        for k in range(y.size):
            v = int(y[k])
            for i in taps:
                if k - i >= 0:
                    v ^= int(u[k - i])
            u[k] = v
        enc = self.encode(u).reshape(-1, self.n)
        known = r != 0
        if np.any((enc == 1)[known] != (r > 0)[known]):
            return None
        return u.astype(np.uint8)

    def errors(self, soft, bits) -> int:
        """Received (unpunctured) hard bits that differ from the re-encoded decision."""
        r = np.asarray(soft, np.float64)
        enc = self.encode(bits)
        known = r != 0
        return int(np.count_nonzero((enc == 1)[known] != (r > 0)[known]))

    def decode(self, soft, terminated: bool = True) -> np.ndarray:
        r = np.asarray(soft, np.float64).reshape(-1, self.n)
        n_in = r.shape[0]
        fast = self.invert_first(r.ravel())
        if fast is not None and (not terminated or not np.any(fast[-(self.K - 1):])):
            return fast
        bm = -np.einsum("kn,sbn->ksb", r, self.sign)     # correlation metric, maximised
        BM0 = bm[:, self.p0, self.b]
        BM1 = bm[:, self.p1, self.b]
        pm = np.full(self.S, -1e18)
        pm[0] = 0.0
        dec = np.empty((n_in, self.S), bool)
        p0, p1 = self.p0, self.p1
        for k in range(n_in):
            m0 = pm[p0] + BM0[k]
            m1 = pm[p1] + BM1[k]
            sel = m1 > m0
            pm = np.where(sel, m1, m0)
            dec[k] = sel
        s = 0 if terminated else int(np.argmax(pm))
        bits = np.empty(n_in, np.uint8)
        half = self.S >> 1
        for k in range(n_in - 1, -1, -1):
            bits[k] = s & 1
            s = (s >> 1) | (half if dec[k, s] else 0)
        return bits


def depuncture(rx, keep_mask: np.ndarray, n_total: int) -> np.ndarray:
    """Spread received soft values into a mother-code sequence (zeros where punctured)."""
    keep = np.resize(np.asarray(keep_mask, bool), n_total)
    out = np.zeros(n_total)
    out[keep] = np.asarray(rx, np.float64)[:int(keep.sum())]
    return out


def puncture(bits, keep_mask: np.ndarray) -> np.ndarray:
    keep = np.resize(np.asarray(keep_mask, bool), len(bits))
    return np.asarray(bits)[keep]


def make_plan_tuning(prefix: str, half_bw: float = 12.5e3):
    def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4
                    ) -> tuple[float, float, list[dict]]:
        """Centre frequency and the lowest sample rate that holds every control channel (Hz, or
        dicts with "freq") at least dc_guard from the DC spike.  Returns (centre_hz, fs,
        channels with "freq_offset").  Raises ValueError if they don't fit."""
        chans = []
        for c in control_freqs:
            d = dict(c) if isinstance(c, dict) else {"freq": float(c)}
            d.setdefault("label", f"{prefix} {d['freq'] / 1e6:.5f} MHz")
            chans.append(d)
        return _acars_plan_tuning(chans, rates, dc_guard=dc_guard, edge=edge)
    return plan_tuning


def periodic_score(peaks, period: float, tol: float, expected: float, max_k: int = 6) -> float:
    """Fraction (0..1) of `expected` sync hits that have another hit k*period away (k=1..max_k)."""
    p = np.sort(np.asarray(peaks, np.float64))
    if p.size < 2 or expected <= 0:
        return 0.0
    good = np.zeros(p.size, bool)
    for k in range(1, max_k + 1):
        for sgn in (1, -1):
            tgt = p + sgn * k * period
            j = np.clip(np.searchsorted(p, tgt), 1, p.size - 1)
            d = np.minimum(np.abs(p[j] - tgt), np.abs(p[j - 1] - tgt))
            good |= d <= tol
    return float(min(1.0, good.sum() / expected))


def sync_peaks(f: np.ndarray, sps: float, tmpl_syms: np.ndarray, thr: float) -> np.ndarray:
    """Sample indices where the normalised correlation of f with the symbol template
    (taken every sps samples) peaks above thr in magnitude."""
    K = tmpl_syms.size
    dk = np.round(np.arange(K) * sps).astype(np.int64)
    L = f.size - int(dk[-1]) - 1
    if L <= 0:
        return np.zeros(0, np.int64)
    tm = tmpl_syms - tmpl_syms.mean()
    A = np.zeros(L)
    S1 = np.zeros(L)
    S2 = np.zeros(L)
    f2 = f.astype(np.float64)
    for k in range(K):
        seg = f2[dk[k]:dk[k] + L]
        A += tm[k] * seg
        S1 += seg
        S2 += seg * seg
    var = np.maximum(S2 - S1 * S1 / K, 1e-9)
    c = np.abs(A / (np.sqrt((tm ** 2).sum()) * np.sqrt(var)))
    idx = np.flatnonzero(c >= thr)
    out = []
    w = int(math.ceil(sps))
    last = -10 ** 9
    for i in idx:
        if i <= last:
            continue
        pk = int(i + np.argmax(c[i:i + w + 1]))
        out.append(pk)
        last = pk + w
    return np.array(out, np.int64)


def fm_discriminate(z: np.ndarray, fs: float) -> np.ndarray:
    z = np.asarray(z, np.complex64)
    if z.size < 2:
        return np.zeros(0, np.float32)
    return (np.angle(z[1:] * np.conj(z[:-1])) * (fs / (2 * np.pi))).astype(np.float32)


class Channelizer4FSK(_AcarsChannelizer):
    CUTOFF = 9e3


# ==========================================================================
# Threaded multi-channel receiver base
# ==========================================================================
class TrunkReceiverBase:
    """Control-channel receiver for one or more channels inside the IQ stream.

    channels: [{"freq": Hz (reported), "freq_offset": Hz from the IQ centre, "label": str, ...}]
    process(iq) (radio thread) only queues a copy; a worker thread demodulates.
    threaded=False decodes inside process().  Subclasses set PROTOCOL, CHANNELIZER, TARGET
    and _make_demods(fs_out, cfg, row) -> [demodulator objects]."""

    PROTOCOL = "?"
    CHANNELIZER = Channelizer4FSK
    TARGET = 20e3
    AFC_THRESH_HZ = 4000.0              # frequency error the demodulators handle by themselves
    MAX_QUEUE_BYTES = 128 << 20

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True):
        if not channels:
            raise ValueError("no channels")
        self.fs = float(fs)
        for c in channels:
            if abs(float(c.get("freq_offset", 0.0))) > 0.48 * self.fs:
                raise ValueError(f"channel {c.get('freq')} is outside the tuned band")
        self.chz = self.CHANNELIZER(fs, [float(c.get("freq_offset", 0.0)) for c in channels], target=self.TARGET)
        self.channels = []
        for i, c in enumerate(channels):
            self.channels += self._make_demods(self.chz.fs_out, dict(c), i)
        self.afc = ChannelAfc(self.chz, [c.get("freq", 0.0) for c in channels], self.AFC_THRESH_HZ)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._msgs: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu = 0.0
        self._cpu_q = 0.0
        self._sig_s = 0.0
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name=self.PROTOCOL, daemon=True)
            self._thread.start()

    def _make_demods(self, fs_out: float, cfg: dict, row: int) -> list:
        raise NotImplementedError

    # ---- radio thread ----------------------------------------------------------------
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

    def _do_gap(self) -> None:
        self.chz.reset()
        for ch in self.channels:
            ch.gap()
        self._collect()

    # ---- worker ------------------------------------------------------------------------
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
            except Exception:                    # never let one bad block kill the receiver
                import traceback
                traceback.print_exc()
                self._do_gap()

    def _work(self, x: np.ndarray) -> None:
        t0 = time.thread_time()
        now = time.time()
        y = self.chz.process(x)
        self._cpu += time.thread_time() - t0
        if y.shape[1]:
            for ch in self.channels:
                ch.feed(y[ch.row], now)
            self.afc.feed(y, [ch.row for ch in self.channels if ch.messages])
        self._sig_s += x.size / self.fs
        self._collect()

    def _collect(self) -> None:
        out = []
        for ch in self.channels:
            if ch.messages:
                out += ch.messages
                ch.messages = []
        if out:
            out.sort(key=lambda m: m.get("time", 0.0))
            with self._lock:
                self._msgs += out

    # ---- GUI side ----------------------------------------------------------------------
    def take_messages(self) -> list[dict]:
        """Decoded messages (CRC checked) since the last call, oldest first."""
        with self._lock:
            out, self._msgs = self._msgs, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued is decoded, then decode what's left in the buffers."""
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)
        self.gap()
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)

    def stats(self) -> dict:
        now = time.time()
        chans = [ch.status(now) for ch in self.channels]
        cpu = self._cpu + self._cpu_q + sum(c.cpu for c in self.channels)
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        tot = {}
        for c in chans:
            for k in ("frames", "messages", "crc_errors", "corrected"):
                tot[k] = tot.get(k, 0) + int(c.get(k, 0))
        return {"protocol": self.PROTOCOL, "channels": chans,
                "frames": tot.get("frames", 0), "messages": tot.get("messages", 0),
                "tsbks": tot.get("messages", 0),
                "crc_errors": tot.get("crc_errors", 0), "corrected": tot.get("corrected", 0),
                "locked": any(c["locked"] for c in chans),
                "cpu_s_per_s": round(cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                "signal_s": round(self._sig_s, 2), "backlog_s": round(backlog, 3),
                "dropped_blocks": self.dropped, "fs": self.fs, "channel_rate": self.chz.fs_out,
                "afc_hz": round(self.chz.shift_hz)}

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


def compat(m: dict) -> dict:
    """Make sure the keys p25.TrunkTracker.handle reads for a kind are present (None if unknown)."""
    k = m.get("kind")
    need = {"net_status": ("wacn", "system_id", "lra", "service_class"),
            "rfss_status": ("system_id", "rfss", "site", "lra", "service_class", "channel"),
            "adjacent": ("system_id", "rfss", "site", "channel"),
            "grant": ("talkgroup", "channel", "source", "encrypted", "emergency"),
            "grant_update": ("talkgroup", "channel", "encrypted", "emergency"),
            "call_end": ("talkgroup", "channel")}.get(k, ())
    for key in need:
        m.setdefault(key, None)
    return m


def channel_map(cfg: dict) -> dict:
    """Optional {"channel_map": {channel number: Hz}} in a channel config (LCN/LSN/LPCN -> Hz)."""
    out = {}
    for k, v in (cfg.get("channel_map") or {}).items():
        try:
            out[int(k)] = float(v)
        except (TypeError, ValueError):
            pass
    return out


# ==========================================================================
# 4FSK sync / symbol engine (DMR, NXDN)
# ==========================================================================
class Fsk4Demod:
    """FM discriminator + RRC matched filter + sync search over a channel's complex samples.
    Subclasses set BAUD, ALPHA, SYNC_SYMS, THRESHOLD, LOOKBACK/LOOKAHEAD (symbols around the
    sync start a frame needs), DEV_RANGE (|level| Hz per symbol unit accepted) and implement
    _on_sync(n, now) -> next sample to search from."""

    BAUD = 4800.0
    ALPHA = 0.2
    SYNC_SYMS = np.array([3.0, -3.0])
    THRESHOLD = 0.8
    LOOKBACK = 0
    LOOKAHEAD = 100
    DEV_RANGE = (150.0, 3000.0)
    CHUNK_S = 0.05
    PROTOCOL = "?"

    def __init__(self, fs: float, cfg: dict, row: int):
        self.fs = fs
        self.cfg = cfg
        self.row = row
        self.freq = float(cfg.get("freq", 0.0))
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.label = str(cfg.get("label") or f"{self.PROTOCOL.upper()} {self.freq / 1e6:.5f} MHz")
        self.chan_map = channel_map(cfg)
        self.sps = fs / self.BAUD
        g = rrc_taps(self.sps, self.ALPHA, 8)
        self.h = (g / g.sum()).astype(np.float32)
        K = self.SYNC_SYMS.size
        self.K = K
        self.dk = np.round(np.arange(K) * self.sps).astype(np.int64)
        s = self.SYNC_SYMS - self.SYNC_SYMS.mean()
        self.tmpl = s
        self.tnorm = float(np.sqrt((s ** 2).sum()))
        self.messages: list[dict] = []
        self.counts = {"frames": 0, "messages": 0, "crc_errors": 0, "corrected": 0}
        self.level_db = None
        self.snr_db = None
        self.last_t = 0.0
        self.cpu = 0.0
        self.base = 0                       # absolute sample index of f[0]
        self._reset()

    def _reset(self):
        self.z_last = None
        self.zi = np.zeros(self.h.size - 1, np.float32)
        self.f = np.zeros(0, np.float32)
        self.pw = np.zeros(0, np.float32)
        self.search_from = 0
        self.pending = 0

    def _on_gap(self) -> None:
        pass

    def gap(self) -> None:
        self._search(time.time(), final=True)
        self.base += self.f.size + 10 ** 6
        self._reset()
        self._on_gap()

    def feed(self, z: np.ndarray, now: float) -> None:
        t0 = time.thread_time()
        if z.size == 0:
            return
        prev = z[:1] if self.z_last is None else np.array([self.z_last], np.complex64)
        zz = np.concatenate([prev, z])
        d = np.angle(zz[1:] * np.conj(zz[:-1])).astype(np.float32) * np.float32(self.fs / (2 * np.pi))
        self.z_last = z[-1]
        y, self.zi = signal.lfilter(self.h, [1.0], d, zi=self.zi)
        p = (z.real * z.real + z.imag * z.imag).astype(np.float32)
        self.f = np.concatenate([self.f, y.astype(np.float32)])
        self.pw = np.concatenate([self.pw, p])
        self.pending += z.size
        if self.pending >= self.CHUNK_S * self.fs:
            self._search(now, final=False)
            self.pending = 0
        self.cpu += time.thread_time() - t0

    def _search(self, now: float, final: bool) -> None:
        f = self.f
        lb = int(self.LOOKBACK * self.sps) + 4
        start = max(self.search_from, lb)
        end = f.size - (int(self.dk[-1]) + 4 if final else int(self.LOOKAHEAD * self.sps) + 8)
        if end > start:
            L = end - start
            A = np.zeros(L)
            S1 = np.zeros(L)
            S2 = np.zeros(L)
            f2 = f.astype(np.float64)
            for k in range(self.K):
                seg = f2[start + self.dk[k]:start + self.dk[k] + L]
                A += self.tmpl[k] * seg
                S1 += seg
                S2 += seg * seg
            var = np.maximum(S2 - S1 * S1 / self.K, 1e-9)
            ac = np.abs(A / (self.tnorm * np.sqrt(var)))
            cand = np.flatnonzero(ac >= self.THRESHOLD)
            pos = start
            w = int(math.ceil(self.sps))
            for i in cand:
                i = int(i) + start
                if i < pos:
                    continue
                lo = i - start
                pk = lo + int(np.argmax(ac[lo:lo + w + 1]))
                pos = self._on_sync(pk + start, now)
            self.search_from = max(pos, end)
        cut = min(self.search_from, f.size) - lb
        if cut > 0:
            self.f = self.f[cut:]
            self.pw = self.pw[cut:]
            self.search_from -= cut
            self.base += cut

    # ---- helpers for _on_sync ----------------------------------------------------------
    def _sample(self, t0: float, positions) -> np.ndarray | None:
        x = t0 + np.asarray(positions, np.float64) * self.sps
        if x.size and (x.min() < 0 or x.max() >= self.f.size - 1):
            return None
        return np.interp(x, np.arange(self.f.size), self.f)

    def _fit(self, n: int):
        """Fine timing (1/8 sample) and least-squares level fit of the sync at sample n:
        returns (t0, a, b, snr_db); sample ~ a*symbol + b."""
        best, t0 = -1.0, float(n)
        for dt in np.arange(-1.0, 1.0001, 0.125):
            v = self._sample(n + dt, np.arange(self.K))
            if v is None:
                continue
            v = v - v.mean()
            c = abs(float(np.dot(v, self.tmpl))) / (self.tnorm * (float(np.sqrt((v * v).sum())) + 1e-9))
            if c > best:
                best, t0 = c, n + dt
        sv = self._sample(t0, np.arange(self.K))
        if sv is None:
            return t0, 0.0, 0.0, 0.0
        a, b = np.polyfit(self.SYNC_SYMS, sv, 1)
        resid = sv - (a * self.SYNC_SYMS + b)
        snr = 10 * math.log10(max(a * a * 5.0, 1e-9) / max(float(np.mean(resid ** 2)), 1e-9))
        return t0, float(a), float(b), snr

    def _level(self, t0: float, n_syms: int) -> float | None:
        seg = self.pw[max(0, int(t0)):max(int(t0) + 1, int(t0 + n_syms * self.sps))]
        return 10 * math.log10(float(seg.mean()) + 1e-20) if seg.size else None

    def _emit(self, m: dict, now: float, level, snr) -> None:
        m.setdefault("protocol", self.PROTOCOL)
        m.update(time=now, freq=self.freq, label=self.label,
                 level_db=None if level is None else round(level, 1), snr_db=round(snr, 1))
        self.counts["messages"] += 1
        self.level_db, self.snr_db, self.last_t = level, snr, now
        self.messages.append(compat(m))

    def status(self, now: float) -> dict:
        d = dict(self.counts)
        d.update(freq=self.freq, freq_offset=self.offset, label=self.label,
                 level_db=None if self.level_db is None else round(self.level_db, 1),
                 snr_db=None if self.snr_db is None else round(self.snr_db, 1),
                 last_message=self.last_t or None, locked=bool(self.last_t and now - self.last_t < 3.0))
        return d


# ==========================================================================
# DMR coding
# ==========================================================================
BS_VOICE_SYNC = 0x755FD7DF75F7
BS_DATA_SYNC = 0xDFF57D75DF5D
MS_VOICE_SYNC = 0x7F7D5DD57DFD
MS_DATA_SYNC = 0xD5D7F77FD757
BS_DATA_DIBITS = hex_to_dibits(BS_DATA_SYNC, 24)
BS_VOICE_DIBITS = hex_to_dibits(BS_VOICE_SYNC, 24)
BS_DATA_SYMS = DIBIT_TO_SYM[BS_DATA_DIBITS]

DT_PI, DT_VLC, DT_TLC, DT_CSBK, DT_MBC_HDR, DT_MBC_CONT, DT_DATA_HDR, DT_R12, DT_R34, DT_IDLE, DT_R1, \
    DT_USBD = range(12)
DATA_TYPES = {0: "PI header", 1: "Voice LC header", 2: "Terminator with LC", 3: "CSBK", 4: "MBC header",
              5: "MBC continuation", 6: "Data header", 7: "Rate 1/2 data", 8: "Rate 3/4 data", 9: "Idle",
              10: "Rate 1 data", 11: "Unified single block data"}
CRC16_MASK = {DT_PI: 0x6969, DT_CSBK: 0xA5A5, DT_MBC_HDR: 0xAAAA, DT_DATA_HDR: 0xCCCC}
RS_MASK = {DT_VLC: 0x969696, DT_TLC: 0x999999}
IDLE_PAYLOAD = bytes.fromhex("ff83df173221094e1cb9fe00")


# ---- Golay(20,8) -------------------------------------------------------------------
def _golay23_parity(m12: int) -> int:
    g = 0xC75
    r = m12 << 11
    for i in range(22, 10, -1):
        if r >> i & 1:
            r ^= g << (i - 11)
    return r


GOLAY_20_8 = np.array([(((m << 11) | _golay23_parity(m)) << 1)
                       | (bin((m << 11) | _golay23_parity(m)).count("1") & 1) for m in range(256)], np.uint64)


def golay2087_encode(info8: int) -> int:
    return int(GOLAY_20_8[info8 & 0xFF])


def golay2087_decode(cw20: int) -> tuple[int, int]:
    """-> (8 info bits, Hamming distance to the nearest codeword)."""
    d = np.bitwise_count(GOLAY_20_8 ^ np.uint64(cw20 & 0xFFFFF))
    i = int(np.argmin(d))
    return i, int(d[i])


# ---- Hamming codes and BPTC(196,96) ---------------------------------------------------
def _parity_matrix(eqs, k):
    P = np.zeros((k, len(eqs)), np.uint8)
    for j, e in enumerate(eqs):
        for i in e:
            P[i, j] = 1
    return P


P15 = _parity_matrix([(0, 1, 2, 3, 5, 7, 8), (1, 2, 3, 4, 6, 8, 9), (2, 3, 4, 5, 7, 9, 10), (0, 1, 2, 4, 6, 7, 10)], 11)
P13 = _parity_matrix([(0, 1, 3, 5, 6), (0, 1, 2, 4, 6, 7), (0, 1, 2, 3, 5, 7, 8), (0, 2, 4, 5, 8)], 9)
H15 = np.concatenate([P15.T, np.eye(4, dtype=np.uint8)], axis=1)       # (4, 15)
H13 = np.concatenate([P13.T, np.eye(4, dtype=np.uint8)], axis=1)       # (4, 13)


def _syndrome_table(H):
    t = {}
    for j in range(H.shape[1]):
        t[int(bits_to_int(H[:, j]))] = j
    return t


SYN15 = _syndrome_table(H15)
SYN13 = _syndrome_table(H13)
BPTC_INTERLEAVE = (np.arange(196) * 181) % 196      # deinterleaved bit k is sent at position (k*181) % 196
_DATA_POS = np.array([1 + 15 * r + c for r in range(9) for c in range(11) if not (r == 0 and c < 3)])


def bptc_encode(data96) -> np.ndarray:
    d = np.asarray(data96, np.uint8)
    M = np.zeros((13, 15), np.uint8)
    flat = np.zeros(196, np.uint8)
    flat[_DATA_POS] = d
    M[:9, :11] = flat[1:].reshape(13, 15)[:9, :11]
    M[:9, 11:] = (M[:9, :11].astype(np.int64) @ P15) % 2
    M[9:, :] = ((M[:9, :].T.astype(np.int64) @ P13) % 2).T
    D = np.concatenate([[0], M.ravel()]).astype(np.uint8)
    out = np.zeros(196, np.uint8)
    out[BPTC_INTERLEAVE] = D
    return out


def bptc_decode(rx196) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """196 received bits (as sent) -> (raw data 96, corrected data 96, bits fixed, all syndromes 0)."""
    D = np.asarray(rx196, np.uint8)[BPTC_INTERLEAVE]
    raw = D[_DATA_POS].copy()
    M = D[1:].reshape(13, 15).copy()
    fixed = 0
    clean = False
    for _ in range(4):
        changed = False
        s = (M[:9].astype(np.int64) @ H15.T) % 2
        for r in np.flatnonzero(s.any(axis=1)):
            j = SYN15.get(bits_to_int(s[r]))
            if j is not None:
                M[r, j] ^= 1
                fixed += 1
                changed = True
        s = (M.T.astype(np.int64) @ H13.T) % 2                         # (15, 4)
        for c in np.flatnonzero(s.any(axis=1)):
            j = SYN13.get(bits_to_int(s[c]))
            if j is not None:
                M[j, c] ^= 1
                fixed += 1
                changed = True
        if not changed:
            clean = not ((M[:9].astype(np.int64) @ H15.T) % 2).any() and \
                not ((M.T.astype(np.int64) @ H13.T) % 2).any()
            break
    flat = np.concatenate([[0], M.ravel()])
    return raw, flat[_DATA_POS].astype(np.uint8), fixed, clean


# ---- Reed-Solomon (12,9) over GF(256), poly 0x11D --------------------------------------
_GF_EXP = np.zeros(512, np.int64)
_GF_LOG = np.zeros(256, np.int64)
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
_GF_EXP[255:510] = _GF_EXP[:255]


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(_GF_EXP[_GF_LOG[a] + _GF_LOG[b]])


RS129_GEN = (14, 56, 64)          # g(x) = (x+a)(x+a^2)(x+a^3) = x^3 + 14x^2 + 56x + 64


def rs129_parity(data9: bytes) -> bytes:
    p = [0, 0, 0]
    for byte in bytes(data9)[:9]:
        fb = byte ^ p[0]
        p = [p[1] ^ gf_mul(fb, RS129_GEN[0]), p[2] ^ gf_mul(fb, RS129_GEN[1]), gf_mul(fb, RS129_GEN[2])]
    return bytes(p)


# ---- CACH TACT Hamming(7,4) ------------------------------------------------------------
CACH_TACT_POS = np.array([0, 4, 8, 12, 14, 18, 22])
CACH_PAYLOAD_POS = np.array([i for i in range(24) if i not in (0, 4, 8, 12, 14, 18, 22)])


def tact_encode(at: int, tc: int, lcss: int) -> np.ndarray:
    d3, d2, d1, d0 = at & 1, tc & 1, (lcss >> 1) & 1, lcss & 1
    return np.array([d3, d2, d1, d0, d3 ^ d2 ^ d1, d2 ^ d1 ^ d0, d3 ^ d2 ^ d0], np.uint8)


_TACT_TABLE = {bits_to_int(tact_encode(v >> 3, v >> 2, v & 3)): v for v in range(16)}


def tact_decode(bits7) -> tuple[int, int, int, int] | None:
    """-> (at, tc, lcss, bits corrected) or None."""
    v = bits_to_int(bits7)
    for e in [0] + [1 << i for i in range(7)]:
        x = _TACT_TABLE.get(v ^ e)
        if x is not None:
            return x >> 3, (x >> 2) & 1, x & 3, int(e != 0)
    return None


# ==========================================================================
# DMR messages
# ==========================================================================
CSBK_NAMES = {
    0x19: "C_ALOHA", 0x1C: "C_AHOY", 0x1F: "C_RAND", 0x20: "C_ACKD", 0x21: "C_ACKU", 0x23: "P_ACKD",
    0x28: "C_BCAST", 0x2E: "P_CLEAR", 0x2F: "P_PROTECT", 0x30: "PV_GRANT (private voice grant)",
    0x31: "TV_GRANT (talkgroup voice grant)", 0x32: "BTV_GRANT (broadcast talkgroup grant)",
    0x33: "PD_GRANT (private data grant)", 0x34: "TD_GRANT (talkgroup data grant)",
    0x35: "PV_GRANT_DX (duplex private voice)", 0x36: "PD_GRANT_DX (duplex private data)",
    0x38: "BS outbound activation", 0x3D: "Preamble CSBK",
}
BCAST_TYPES = {0: "Ann_WD_TSCC", 1: "CallTimer_Parms", 2: "Vote_Now", 3: "Local_Time", 4: "MassReg",
               5: "Chan_Freq", 6: "Adjacent_Site", 7: "Gen_Site_Params"}
SYSCODE_MODELS = {0: ("Tiny", 9, 3), 1: ("Small", 7, 5), 2: ("Large", 4, 8), 3: ("Huge", 2, 10)}
FID_NAMES = {0x00: "ETSI", 0x04: "Flyde Micro", 0x06: "Motorola Connect Plus", 0x08: "Hytera",
             0x10: "Motorola", 0x68: "Hytera", 0x58: "Tait"}


def syscode_encode(model: int, net: int, site: int, par: int = 0) -> int:
    _, nb, sb = SYSCODE_MODELS[model & 3]
    return ((model & 3) << 14) | ((net & ((1 << nb) - 1)) << (sb + 2)) | ((site & ((1 << sb) - 1)) << 2) | (par & 3)


def syscode_decode(v: int) -> dict:
    model = (v >> 14) & 3
    name, nb, sb = SYSCODE_MODELS[model]
    return {"syscode": v, "model": name, "net": (v >> (sb + 2)) & ((1 << nb) - 1),
            "site_id": (v >> 2) & ((1 << sb) - 1), "par": v & 3}


def parse_csbk(block: bytes) -> dict:
    """12-byte CSBK (CRC already checked) -> dict (kind, name, opcode, fid and fields)."""
    b = bytes(block)
    v = int.from_bytes(b[2:10], "big")

    def f(start: int, n: int) -> int:
        return (v >> (64 - start - n)) & ((1 << n) - 1)

    op = b[0] & 0x3F
    fid = b[1]
    d: dict = {"last": bool(b[0] & 0x80), "protected": bool(b[0] & 0x40), "opcode": op, "fid": fid,
               "name": CSBK_NAMES.get(op, f"CSBK opcode 0x{op:02X}") if fid == 0 else
               f"{FID_NAMES.get(fid, f'FID 0x{fid:02X}')} CSBK 0x{op:02X}", "kind": "other"}
    if d["protected"]:
        d["name"] = "Protected CSBK (contents not readable)"
        return d
    if fid == 0x00:
        if op == 0x19:                       # C_ALOHA
            sc = syscode_decode(f(24, 16))
            d.update(kind="net_status", site_ts_sync=bool(f(2, 1)), version=f(3, 3), active_connection=bool(f(7, 1)),
                     mask=f(8, 5), service_function=f(13, 2), nrand_wait=f(15, 4), registration_required=bool(f(19, 1)),
                     backoff=f(20, 4), ms_address=f(40, 24), system_id=sc["net"], site=sc["site_id"], **sc)
        elif op == 0x28:                     # C_BCAST
            at = f(0, 5)
            sc = syscode_decode(f(24, 16))
            d.update(ann_type=at, announcement=BCAST_TYPES.get(at, f"type {at}"), parms1=f(5, 14),
                     registration_required=bool(f(19, 1)), backoff=f(20, 4), parms2=f(40, 24))
            d["name"] = f"C_BCAST {d['announcement']}"
            if at == 6:
                d.update(kind="adjacent", system_id=sc["net"], site=sc["site_id"], channel=f(52, 12),
                         neighbor_syscode=sc["syscode"], model=sc["model"])
            else:
                d.update(system_id=sc["net"], site=sc["site_id"], syscode=sc["syscode"])
        elif 0x30 <= op <= 0x36:             # channel grants
            d.update(channel=f(0, 12), voice_slot=f(12, 1) + 1, late_entry=bool(f(13, 1)),
                     emergency=bool(f(14, 1)), target=f(16, 24), source=f(40, 24))
            if op in (0x31, 0x32):
                d.update(kind="grant", talkgroup=d["target"], call_type="group", encrypted=None)
            elif op in (0x30, 0x35):
                d.update(call_type="private")
            else:
                d.update(call_type="data")
        elif op == 0x2E:                     # P_CLEAR
            d.update(channel=f(0, 12), group_call=bool(f(15, 1)), target=f(16, 24), source=f(40, 24))
        elif op in (0x1C, 0x2F, 0x3D, 0x20, 0x21, 0x23):
            d.update(target=f(16, 24), source=f(40, 24))
    elif fid == 0x10 and op == 0x3E:         # Capacity Plus channel status
        bitmap = f(8, 8)
        active = {}
        k = 0
        for i in range(8):
            if bitmap & (0x80 >> i) and k < 6:
                active[i + 1] = f(16 + 8 * k, 8)
                k += 1
        d.update(kind="rfss_status", name="Capacity Plus channel status", fl=f(0, 2), ts=f(2, 1),
                 rest_channel=f(4, 4), channel=f(4, 4), active=active)
    elif fid == 0x06 and op == 0x03:         # Connect Plus voice grant
        d.update(kind="grant", name="Connect Plus voice grant", source=f(0, 24), talkgroup=f(24, 24),
                 channel=f(48, 5), voice_slot=f(53, 1) + 1, encrypted=None, call_type="group")
    elif fid == 0x06 and op == 0x01:
        d.update(name="Connect Plus neighbour report")
    return d


def encode_csbk(opcode: int, payload, fid: int = 0, last: bool = True, protected: bool = False) -> bytes:
    if isinstance(payload, int):
        payload = payload.to_bytes(8, "big")
    payload = bytes(payload).ljust(8, b"\0")[:8]
    body = bytes([(0x80 if last else 0) | (0x40 if protected else 0) | (opcode & 0x3F), fid & 0xFF]) + payload
    crc = crc_ccitt(body) ^ CRC16_MASK[DT_CSBK]
    return body + bytes([crc >> 8, crc & 0xFF])


def _pack(*fields) -> int:
    v, n = 0, 0
    for val, bits in fields:
        v = (v << bits) | (int(val) & ((1 << bits) - 1))
        n += bits
    assert n == 64, n
    return v


def csbk_aloha(syscode: int, ms_address: int = 0, reg: bool = True, version: int = 1, nrand_wait: int = 5,
               backoff: int = 3, mask: int = 0) -> bytes:
    return encode_csbk(0x19, _pack((0, 2), (1, 1), (version, 3), (0, 1), (0, 1), (mask, 5), (0, 2), (nrand_wait, 4),
                                   (1 if reg else 0, 1), (backoff, 4), (syscode, 16), (ms_address, 24)))


def csbk_grant(talkgroup: int, source: int, lpcn: int, slot: int = 1, emergency: bool = False,
               opcode: int = 0x31) -> bytes:
    """TV_GRANT (0x31) by default; 0x30 = private voice (talkgroup = target radio)."""
    return encode_csbk(opcode, _pack((lpcn, 12), (slot - 1, 1), (0, 1), (1 if emergency else 0, 1), (0, 1),
                                     (talkgroup, 24), (source, 24)))


def csbk_bcast_adjacent(syscode: int, channel: int, own_syscode: int | None = None) -> bytes:
    return encode_csbk(0x28, _pack((6, 5), (0, 14), (0, 1), (0, 4), (syscode, 16), (channel & 0xFFF, 24)))


def csbk_capplus_status(rest: int, active: dict) -> bytes:
    bitmap, tgs = 0, []
    for lsn in sorted(active)[:6]:
        bitmap |= 0x80 >> (lsn - 1)
        tgs.append(active[lsn])
    fields = [(0, 2), (0, 1), (0, 1), (rest, 4), (bitmap, 8)] + [(t, 8) for t in tgs]
    fields += [(0, 8)] * (6 - len(tgs))
    return encode_csbk(0x3E, _pack(*fields), fid=0x10)


def csbk_conplus_grant(talkgroup: int, source: int, lcn: int, slot: int = 1) -> bytes:
    return encode_csbk(0x03, _pack((source, 24), (talkgroup, 24), (lcn, 5), (slot - 1, 1), (0, 10)), fid=0x06)


FLCO_NAMES = {0: "Group voice", 3: "Unit-to-unit voice", 0x30: "Terminator data link"}


def parse_lc(lc9: bytes) -> dict:
    """9-byte full link control (voice LC header / terminator) -> dict."""
    b = bytes(lc9)
    flco = b[0] & 0x3F
    so = b[2]
    d = {"protected": bool(b[0] & 0x80), "flco": flco, "fid": b[1], "service_options": so,
         "emergency": bool(so & 0x80), "encrypted": bool(so & 0x40), "broadcast": bool(so & 0x08),
         "ovcm": bool(so & 0x04), "priority": so & 0x03,
         "target": int.from_bytes(b[3:6], "big"), "source": int.from_bytes(b[6:9], "big")}
    if d["protected"]:
        d["encrypted"] = True
    if flco == 0:
        d.update(call_type="group", talkgroup=d["target"])
    elif flco == 3:
        d.update(call_type="private")
    else:
        d.update(call_type=f"FLCO 0x{flco:02X}")
    return d


def encode_lc(target: int, source: int, flco: int = 0, fid: int = 0, privacy: bool = False,
              emergency: bool = False, priority: int = 0) -> bytes:
    so = (0x80 if emergency else 0) | (0x40 if privacy else 0) | (priority & 3)
    return bytes([flco & 0x3F, fid & 0xFF, so]) + int(target).to_bytes(3, "big") + int(source).to_bytes(3, "big")


def lc_block(lc9: bytes, terminator: bool = False) -> bytes:
    mask = RS_MASK[DT_TLC if terminator else DT_VLC]
    p = rs129_parity(lc9)
    m = mask.to_bytes(3, "big")
    return bytes(lc9) + bytes(x ^ y for x, y in zip(p, m))


def crc_block(body10: bytes, dt: int) -> bytes:
    crc = crc_ccitt(bytes(body10)) ^ CRC16_MASK[dt]
    return bytes(body10) + bytes([crc >> 8, crc & 0xFF])


def pi_header(alg_id: int = 1, key_id: int = 1, mi: int = 0x12345678, talkgroup: int = 0) -> bytes:
    return crc_block(bytes([alg_id & 0xFF, 0, key_id & 0xFF]) + int(mi).to_bytes(4, "big")
                     + int(talkgroup).to_bytes(3, "big"), DT_PI)


def data_header(target: int, source: int, group: bool = True, dpf: int = 2) -> bytes:
    return crc_block(bytes([(0x80 if group else 0) | (dpf & 0xF), 0]) + int(target).to_bytes(3, "big")
                     + int(source).to_bytes(3, "big") + bytes(2), DT_DATA_HDR)


def check_block(dt: int, data: bytes) -> bool:
    if dt in CRC16_MASK:
        return (crc_ccitt(data[:10]) ^ CRC16_MASK[dt]) == int.from_bytes(data[10:12], "big")
    if dt in RS_MASK:
        p = rs129_parity(data[:9])
        return bytes(x ^ y for x, y in zip(p, RS_MASK[dt].to_bytes(3, "big"))) == data[9:12]
    return False


# ==========================================================================
# Burst building and modulation (test signals)
# ==========================================================================
def cach_dibits(tc: int, at: int = 1, lcss: int = 0, payload=None, rng=None) -> np.ndarray:
    bits = np.zeros(24, np.uint8)
    bits[CACH_TACT_POS] = tact_encode(at, tc, lcss)
    if payload is None:
        payload = np.zeros(17, np.uint8) if rng is None else rng.integers(0, 2, 17)
    bits[CACH_PAYLOAD_POS] = np.asarray(payload, np.uint8)[:17]
    return bits_to_dibits(bits)


def data_burst_dibits(dt: int, payload12: bytes, cc: int = 1) -> np.ndarray:
    """132 dibits of a BS data/control burst: info, slot type, BS data sync, slot type, info."""
    info = bptc_encode(bytes_to_bits(payload12, 96))
    st = int_to_bits(golay2087_encode(((cc & 0xF) << 4) | (dt & 0xF)), 20)
    bits = np.concatenate([info[:98], st[:10], dibits_to_bits(BS_DATA_DIBITS), st[10:], info[98:]])
    return bits_to_dibits(bits)


def voice_burst_dibits(rng, sync: bool = True) -> np.ndarray:
    bits = rng.integers(0, 2, 264).astype(np.uint8)
    if sync:
        bits[108:156] = dibits_to_bits(BS_VOICE_DIBITS)
    return bits_to_dibits(bits)


def build_stream(items, cc: int = 1, rng=None, lead_bursts: int = 4, tail_bursts: int = 4) -> np.ndarray:
    """Dibits of a continuous BS outbound channel.  items: dicts {"slot": 1|2, "type": "csbk" |
    "vlc" | "tlc" | "pi" | "data_header" | "idle" | "voice" | "voice_emb", "payload": 12 bytes or LC 9 bytes}.
    Bursts alternate between slot 1 and 2; a slot with nothing to send gets an idle burst."""
    rng = rng if rng is not None else np.random.default_rng()
    seq = [None] * lead_bursts
    pos = len(seq)
    for it in items:
        slot = int(it.get("slot", 1))
        while (pos % 2) + 1 != slot:
            seq.append(None)
            pos += 1
        seq.append(it)
        pos += 1
    seq += [None] * tail_bursts
    out = []
    dtmap = {"csbk": DT_CSBK, "vlc": DT_VLC, "tlc": DT_TLC, "pi": DT_PI, "data_header": DT_DATA_HDR,
             "mbc": DT_MBC_HDR}
    for i, it in enumerate(seq):
        slot = (i % 2) + 1
        out.append(cach_dibits(slot - 1, rng=rng))
        typ = "idle" if it is None else it.get("type", "csbk")
        if typ in ("voice", "voice_emb"):
            out.append(voice_burst_dibits(rng, sync=typ == "voice"))
            continue
        if typ == "idle":
            out.append(data_burst_dibits(DT_IDLE, IDLE_PAYLOAD, cc))
            continue
        pl = bytes(it["payload"])
        if typ in ("vlc", "tlc") and len(pl) == 9:
            pl = lc_block(pl, terminator=typ == "tlc")
        out.append(data_burst_dibits(dtmap[typ], pl, it.get("cc", cc)))
    return np.concatenate(out)


def dmr_modulate(items, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, cc: int = 1,
                 baud_error: float = 0.0, snr_db: float | None = None, rng=None, lead_bursts: int = 4,
                 tail_bursts: int = 4) -> np.ndarray:
    """DMR BS outbound test signal (complex64 IQ at fs, carrier at offset_hz); see build_stream.
    snr_db: complex white noise for that SNR measured in a 12.5 kHz channel."""
    rng = rng if rng is not None else np.random.default_rng()
    d = build_stream(items, cc, rng, lead_bursts, tail_bursts)
    return fsk4_modulate(d, BAUD, DEV_UNIT, fs, offset_hz, amplitude, 0.2, snr_db, 12.5e3, baud_error, rng)


# example system for tests and the simulator (made up)
SIM_SYSTEM = {"cc": 3, "syscode": syscode_encode(1, 37, 4)}


def example_items(k: int = 0) -> list:
    """A few hundred ms of a Tier III control channel (slot 1 = TSCC) with a group call
    (voice LC header + voice) on slot 2, a Capacity Plus status and a Connect Plus grant."""
    s = SIM_SYSTEM
    calls = [(101, 3100001, 12, False), (102, 3100002, 13, False), (201, 3100003, 14, True), (103, 3100004, 15, False)]
    tg, src, ch, enc = calls[k % len(calls)]
    tg2, src2, ch2, _ = calls[(k + 1) % len(calls)]
    return [
        {"slot": 1, "type": "csbk", "payload": csbk_aloha(s["syscode"])},
        {"slot": 2, "type": "vlc", "payload": encode_lc(tg, src, privacy=enc)},
        {"slot": 1, "type": "csbk", "payload": csbk_grant(tg, src, ch, slot=2)},
        {"slot": 2, "type": "voice"},
        {"slot": 1, "type": "csbk", "payload": csbk_bcast_adjacent(syscode_encode(1, 37, 5), 40)},
        {"slot": 2, "type": "voice_emb"},
        {"slot": 1, "type": "csbk", "payload": csbk_capplus_status(2, {1: tg & 0xFF, 3: tg2 & 0xFF})},
        {"slot": 2, "type": "tlc", "payload": encode_lc(tg, src, privacy=enc)},
        {"slot": 1, "type": "csbk", "payload": csbk_conplus_grant(tg2, src2, ch2 & 0x1F, slot=1)},
        {"slot": 1, "type": "csbk", "payload": csbk_grant(tg2, src2, ch2, slot=1, emergency=True)},
    ]


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.7 s of control channel at 0 Hz offset for the simulator (SimulatedSource._add_bursts)."""
    return dmr_modulate(example_items(k), fs, 0.0, amplitude=1.0, cc=SIM_SYSTEM["cc"],
                        rng=np.random.default_rng(abs(int(k))))


plan_tuning = make_plan_tuning("DMR")


# ==========================================================================
# Receiver
# ==========================================================================
class _DMRDemod(Fsk4Demod):
    BAUD = BAUD
    ALPHA = 0.2
    SYNC_SYMS = BS_DATA_SYMS
    THRESHOLD = 0.78
    LOOKBACK = 66                          # CACH (12) + info (49) + slot type (5)
    LOOKAHEAD = 80
    DEV_RANGE = (200.0, 3000.0)
    PROTOCOL = "dmr"
    FALLBACK_TYPES = (DT_CSBK, DT_VLC, DT_TLC, DT_PI, DT_DATA_HDR, DT_MBC_HDR)

    def __init__(self, fs, cfg, row):
        super().__init__(fs, cfg, row)
        self.counts.update(voice_bursts=0, idle=0, slot_type_errors=0, other_data=0)
        self.polarity = 1
        self.good = 0
        self.inv_votes = 0
        self.color_code = None
        self.last_abs = None
        self.last_slot = None
        self.slot_seen = {1: 0.0, 2: 0.0}

    def _on_gap(self):
        self.last_abs = None
        self.last_slot = None

    def _on_sync(self, n: int, now: float) -> int:
        t0, a, b, snr = self._fit(n)
        if not (self.DEV_RANGE[0] < abs(a) < self.DEV_RANGE[1]):
            return n + 1
        pos = np.arange(-66, 78)
        v = self._sample(t0, pos)
        if v is None:
            return n
        self.counts["frames"] += 1
        true = (v - b) / (self.polarity * abs(a))
        abs_pos = self.base + t0
        slot = self._slot(true[:12], abs_pos)
        level = self._level(t0 - 66 * self.sps, 144)
        meta = {"slot": slot, "level": level, "snr": snr, "now": now}
        is_data = (a > 0) == (self.polarity > 0)
        if is_data:
            if self._data(true[12:], meta):
                self.good += 1
                self.inv_votes = 0
            else:                                    # possibly a false sync: look again just after it
                self.counts["frames"] -= 1
                return int(n + self.sps)
        else:
            ok = False
            if self.good < 3:
                ok = self._data((v[12:] - b) / a, meta)
                if ok:
                    self.inv_votes += 1
                    if self.inv_votes >= 2:
                        self.polarity = -self.polarity
                        self.inv_votes = 0
            if not ok:
                self.counts["voice_bursts"] += 1
                if slot:
                    self.slot_seen[slot] = now
        return int(t0 + 78 * self.sps)

    def _slot(self, cach_syms, abs_pos) -> int | None:
        bits = dibits_to_bits(slice_symbols(cach_syms))
        t = tact_decode(bits[CACH_TACT_POS])
        slot = None
        if t is not None:
            slot = t[1] + 1
        elif self.last_abs is not None and self.last_slot:
            k = (abs_pos - self.last_abs) / (144 * self.sps)
            if abs(k - round(k)) < 0.1 and 0 < round(k) < 2000:
                slot = self.last_slot if round(k) % 2 == 0 else 3 - self.last_slot
        if slot:
            self.last_abs, self.last_slot = abs_pos, slot
        return slot

    def _data(self, syms132, meta) -> bool:
        bits = dibits_to_bits(slice_symbols(syms132))
        info = np.concatenate([bits[:98], bits[166:264]])
        st = np.concatenate([bits[98:108], bits[156:166]])
        stv = bits_to_int(st)
        info8, gerr = golay2087_decode(stv)
        golay_ok = gerr <= 3
        if golay_ok:
            cc, dt = info8 >> 4, info8 & 0xF
        else:
            cc, dt = stv >> 16, (stv >> 12) & 0xF
            self.counts["slot_type_errors"] += 1
        if golay_ok and dt == DT_IDLE:
            self.counts["idle"] += 1
            self.color_code = cc
            return True
        raw, fixed, nfix, _clean = bptc_decode(info)
        cands = [dt] if golay_ok else list(self.FALLBACK_TYPES)
        for cdt in cands:
            if cdt not in CRC16_MASK and cdt not in RS_MASK:
                continue
            for data_bits, nf in ((raw, 0), (fixed, nfix)):
                data = bits_to_bytes(data_bits)
                if check_block(cdt, data):
                    self.color_code = cc
                    if nf:
                        self.counts["corrected"] += 1
                    self._message(cdt, data, cc, nf + (gerr if golay_ok else 0), meta)
                    return True
        if golay_ok and (dt in CRC16_MASK or dt in RS_MASK):
            self.counts["crc_errors"] += 1
        elif golay_ok:
            self.counts["other_data"] += 1
            self.color_code = cc
        return golay_ok

    def _message(self, dt: int, data: bytes, cc: int, nfix: int, meta) -> None:
        now = meta["now"]
        slot = meta["slot"]
        if slot:
            self.slot_seen[slot] = now
        base = {"slot": slot, "color_code": cc, "data_type": DATA_TYPES.get(dt, str(dt)), "corrected": nfix,
                "raw": data.hex()}
        out = []
        if dt == DT_CSBK:
            m = parse_csbk(data)
            m.update(base)
            if m["kind"] == "rfss_status" and "active" in m:          # Capacity Plus
                out.append(m)
                for lsn, tg in m["active"].items():
                    out.append(dict(base, kind="grant_update", name="Capacity Plus active channel",
                                    talkgroup=tg, channel=lsn, voice_slot=(lsn - 1) % 2 + 1,
                                    voice_freq=self.chan_map.get(lsn), encrypted=None, fid=0x10, opcode=0x3E))
            else:
                if m.get("channel") is not None and m.get("kind") in ("grant", "grant_update") or \
                        m.get("call_type") in ("private", "data"):
                    m["voice_freq"] = self.chan_map.get(m.get("channel"))
                out.append(m)
        elif dt in (DT_VLC, DT_TLC):
            m = parse_lc(data[:9])
            m.update(base)
            if dt == DT_VLC:
                m.update(name=f"{FLCO_NAMES.get(m['flco'], 'Call')} (voice LC header)",
                         kind="grant" if m["call_type"] == "group" else "other",
                         channel=None, voice_freq=self.freq, voice_slot=slot)
            else:
                m.update(name=f"{FLCO_NAMES.get(m['flco'], 'Call')} ended (terminator)",
                         kind="call_end" if m["call_type"] == "group" else "other", channel=None, voice_slot=slot)
            out.append(m)
        elif dt == DT_PI:
            out.append(dict(base, kind="other", name="Privacy header (call is encrypted)", encrypted=True,
                            alg_id=data[0], key_id=data[2], voice_slot=slot))
        elif dt == DT_DATA_HDR:
            out.append(dict(base, kind="other", name="Data header", group=bool(data[0] & 0x80), dpf=data[0] & 0xF,
                            target=int.from_bytes(data[2:5], "big"), source=int.from_bytes(data[5:8], "big")))
        else:
            out.append(dict(base, kind="other", name=DATA_TYPES.get(dt, "data")))
        for m in out:
            self._emit(m, now, meta["level"], meta["snr"])

    def status(self, now: float) -> dict:
        d = super().status(now)
        d.update(color_code=self.color_code, polarity=self.polarity,
                 slots_active={s: bool(t and now - t < 3.0) for s, t in self.slot_seen.items()})
        return d


class DMRReceiver(TrunkReceiverBase):
    """DMR BS outbound (Tier III control channel, Capacity Plus rest channel, Connect Plus control
    channel, or a conventional repeater) for one or more channels inside the IQ stream.

    channels: [{"freq", "freq_offset", "label", optional "channel_map": {LPCN/LCN/LSN: Hz}}]
    Messages: CSBKs, voice LC headers/terminators, privacy and data headers, with "slot" (1/2),
    "color_code" and "protocol": "dmr"."""

    PROTOCOL = "dmr"
    CHANNELIZER = Channelizer4FSK
    TARGET = 20e3

    def _make_demods(self, fs_out, cfg, row):
        return [_DMRDemod(fs_out, cfg, row)]


def _channel_samples(iq, fs, offset_hz, chz_cls=Channelizer4FSK, target=20e3, seconds=1.0):
    x = np.asarray(iq, np.complex64)[:int(seconds * fs)]
    chz = chz_cls(fs, [float(offset_hz)], target=target)
    return chz.process(x)[0], chz.fs_out


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """Cheap 0..1 confidence that the channel at offset_hz is a DMR BS outbound channel, from
    ~1 s of IQ: BS syncs (data or voice) recurring at multiples of the 30 ms slot pair."""
    z, fo = _channel_samples(iq, fs, offset_hz)
    if z.size < fo * 0.1:
        return 0.0
    sps = fo / BAUD
    g = rrc_taps(sps, 0.2, 8)
    f = signal.lfilter(g / g.sum(), [1.0], fm_discriminate(z, fo))
    pk = sync_peaks(f, sps, BS_DATA_SYMS, 0.85)
    dur = z.size / fo
    return periodic_score(pk, 144 * sps, 1.5, 0.5 * dur / 0.03)
