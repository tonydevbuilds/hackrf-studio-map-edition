"""LoRa (chirp spread spectrum) receiver: HackRF IQ in, LoRa PHY frames out. Receive only.

Per channel:

1. Front end: mix the channel to 0 Hz and FIR-decimate to exactly 2 samples
   per chip (fs = 2*BW), the last stage being the channel filter (flat to
   0.62*BW, stop from 0.80*BW, so CFO up to about +-0.12*BW passes).  When
   fs/BW is not an integer, decimate to >= 4*BW and cubic-interpolate to 2*BW.
2. Preamble search: windows of N = 2^SF chips (every other sample) are
   dechirped (times the conjugate base upchirp) and FFT'd.  A run of >= 4
   windows peaking in the same bin (+-1) is a preamble, whatever the window
   alignment (the preamble is periodic).
3. Sync: the 2.25 down-chirp SFD dechirped with an upchirp peaks at
   k_down = CFO + delay, the preamble at k_up = CFO - delay, so
   CFO = (k_up + k_down)/2 and delay = k_down - CFO (the N/2 ambiguity is
   resolved by trying the smaller CFO first and checking the SFD and the
   header checksum).  From then on every symbol window is rebuilt from the
   2-samples/chip buffer: CFO derotation, then a 64-tap, 64-phase fractional
   delay low-pass that lands exactly on the chip instants, so symbols are
   demodulated with the timing error below 1/128 chip.  (At one sample per
   chip a fractional timing error is *not* a pure frequency shift: it leaves
   a phase step where the chirp wraps, which costs whole-bin errors.)  CFO
   and timing are then refined iteratively from the fractional tone offsets
   of the preamble (CFO - delay) and the SFD (CFO + delay), the clock drift
   from the slope across the preamble (initial guess: both radios derive RF
   and chip clocks from one crystal, drift = CFO / carrier), and the CFO
   from the phase advance between preamble symbols.  The two sync-word
   symbols are reported (8 * nibble each: 0x2B Meshtastic, 0x34 LoRaWAN,
   0x12 private networks; any is accepted).
4. Explicit header (8 symbols, reduced rate SF-2 bits/symbol, CR 4/8):
   gray mapping, diagonal deinterleaving, Hamming decoding, header checksum
   -> payload length, coding rate, CRC present.
5. Payload: blocks of 4+CR symbols, SF bits each (SF-2 with low data rate
   optimisation, used when the symbol time exceeds 16 ms), dewhitening of
   the payload bytes, CRC-16 check.  Timing is tracked through the payload
   (second-order loop on the fractional tone offsets, 8 symbols at a time);
   if the CRC fails the untracked timing is tried as well.

Sources (re-implemented from reading them, no code copied):
* tapparelj/gr-lora_sdr (EPFL, lib/*.cc, tables.h): whitening sequence,
  header checksum equations, CRC (CRC-16/CCITT over the first n-2 bytes,
  XORed with the last two), Hamming parity bits, diagonal interleaver, gray
  (de)mapping and the +1 / x4 symbol offsets, sync word -> symbol mapping,
  2.25-symbol SFD, LDRO threshold (16 ms).
* jkadbear/LoRaPHY (MATLAB): the same stages written independently (the
  whitening LFSR x^8+x^6+x^5+x^4+1, header checksum matrix, Hamming
  encoder, interleaver, symbol count formula); both agree.
* Semtech AN1200.22 / SX127x datasheet: symbol count formula.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
from scipy import fft as sfft

from ..dsp import FirDecimator, Mixer, lowpass_taps

LDRO_SYMBOL_S = 16e-3       # low data rate optimisation when the symbol lasts longer than this
SFD_SYMBOLS = 2.25


# --------------------------------------------------------------------------
# Coding (reference-checked in tests/test_lora.py)
# --------------------------------------------------------------------------
def whitening_sequence(n: int = 255) -> bytes:
    """LFSR x^8+x^6+x^5+x^4+1 seeded 0xFF (gr-lora_sdr tables.h / LoRaPHY.m)."""
    reg, out = 0xFF, bytearray()
    for _ in range(n):
        out.append(reg)
        fb = ((reg >> 7) ^ (reg >> 5) ^ (reg >> 4) ^ (reg >> 3)) & 1
        reg = ((reg << 1) & 0xFF) | fb
    return bytes(out)


WHITENING = whitening_sequence(255)


def crc16_ccitt(data: bytes, crc: int = 0x0000) -> int:
    """CRC-16, polynomial 0x1021, MSB first, no reflection (CRC-16/XMODEM with init 0)."""
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def payload_crc(payload: bytes) -> int:
    """LoRa payload CRC as the radio computes it: CRC-16 of all but the last two
    bytes, XORed with those two bytes.  Sent low byte first, not whitened."""
    p = bytes(payload)
    last = p[-1] if len(p) >= 1 else 0
    prev = p[-2] if len(p) >= 2 else 0
    return crc16_ccitt(p[:-2]) ^ ((prev << 8) | last)


def header_checksum(n0: int, n1: int, n2: int) -> int:
    """5-bit explicit header checksum over the first three header nibbles."""
    def b(n, i):
        return (n >> i) & 1
    c4 = b(n0, 3) ^ b(n0, 2) ^ b(n0, 1) ^ b(n0, 0)
    c3 = b(n0, 3) ^ b(n1, 3) ^ b(n1, 2) ^ b(n1, 1) ^ b(n2, 0)
    c2 = b(n0, 2) ^ b(n1, 3) ^ b(n1, 0) ^ b(n2, 3) ^ b(n2, 1)
    c1 = b(n0, 1) ^ b(n1, 2) ^ b(n1, 0) ^ b(n2, 2) ^ b(n2, 1) ^ b(n2, 0)
    c0 = b(n0, 0) ^ b(n1, 1) ^ b(n2, 3) ^ b(n2, 2) ^ b(n2, 1) ^ b(n2, 0)
    return (c4 << 4) | (c3 << 3) | (c2 << 2) | (c1 << 1) | c0


def hamming_encode(nibble: int, cr: int) -> int:
    """Codeword bit i (LSB = i 0): data bits d0..d3 then the parity bits
    p0=d0^d1^d2, p1=d1^d2^d3, p2=d0^d1^d3, p3=d0^d2^d3 (CR 4/5: one parity bit
    over all four).  cr is 1..4 for 4/5..4/8."""
    d = [(nibble >> i) & 1 for i in range(4)]
    if cr == 1:
        return nibble | ((d[0] ^ d[1] ^ d[2] ^ d[3]) << 4)
    par = [d[0] ^ d[1] ^ d[2], d[1] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3]]
    cw = nibble
    for i in range(cr):
        cw |= par[i] << (4 + i)
    return cw


def _hamming_tables():
    """cr -> (nibble[cw], status[cw]) with status 0 clean, 1 corrected, 2 error detected."""
    tabs = {}
    for cr in (1, 2, 3, 4):
        n = cr + 4
        code = [hamming_encode(v, cr) for v in range(16)]
        nib = np.zeros(1 << n, np.uint8)
        st = np.zeros(1 << n, np.uint8)
        for w in range(1 << n):
            dist = [bin(w ^ c).count("1") for c in code]
            best = min(dist)
            if best == 0:
                nib[w], st[w] = dist.index(0), 0
            elif cr >= 3 and best == 1 and dist.count(1) == 1:
                nib[w], st[w] = dist.index(1), 1          # single error corrected
            else:
                nib[w], st[w] = w & 0xF, 2                # detected only: keep the data bits
        tabs[cr] = (nib, st)
    return tabs


HAMMING = _hamming_tables()


def gray(x: int) -> int:
    return x ^ (x >> 1)


def gray_inverse(g: int) -> int:
    x = g
    s = g >> 1
    while s:
        x ^= s
        s >>= 1
    return x


def interleave(codewords: list[int], cw_len: int, sf_app: int) -> list[int]:
    """Diagonal interleaver: symbol i bit p = codeword[(i+p) % sf_app] bit i."""
    return [sum(((codewords[(i + p) % sf_app] >> i) & 1) << p for p in range(sf_app)) for i in range(cw_len)]


def deinterleave(values: list[int], cw_len: int, sf_app: int) -> list[int]:
    return [sum(((values[i] >> ((m - i) % sf_app)) & 1) << i for i in range(cw_len)) for m in range(sf_app)]


def use_ldro(sf: int, bw: float) -> bool:
    return (1 << sf) / bw > LDRO_SYMBOL_S


def symbol_count(length: int, sf: int, cr: int, crc: bool = True, ldro: bool = False) -> int:
    """Payload symbols after the preamble/SFD, explicit header included (AN1200.22)."""
    num = 2 * length - sf + 7 + 4 * int(crc)
    blocks = max(0, -(-num // (sf - 2 * int(ldro))))
    return 8 + blocks * (cr + 4)


def encode_symbols(payload: bytes, sf: int, cr: int = 1, crc: bool = True, ldro: bool = False) -> list[int]:
    """Bytes -> transmitted chirp values (0..2^SF-1), explicit header mode."""
    payload = bytes(payload)
    n = len(payload)
    if not 1 <= n <= 255 or not 7 <= sf <= 12 or cr not in (1, 2, 3, 4):
        raise ValueError("payload 1..255 bytes, SF 7..12, cr 1..4")
    data = bytes(payload[i] ^ WHITENING[i] for i in range(n))
    if crc:
        c = payload_crc(payload)
        data += bytes([c & 0xFF, c >> 8])
    nib = []
    for b in data:
        nib += [b & 0xF, b >> 4]
    hdr = [n >> 4, n & 0xF, (cr << 1) | int(crc)]
    chk = header_checksum(*hdr)
    hdr += [chk >> 4, chk & 0xF]
    nsym = symbol_count(n, sf, cr, crc, ldro)
    sf_app = sf - 2 * int(ldro)
    total = (sf - 2) + (nsym - 8) // (cr + 4) * sf_app
    allnib = (hdr + nib + [0] * total)[:total]
    N = 1 << sf
    out = []
    # header block: SF-2 codewords at CR 4/8, 8 reduced-rate symbols
    cws = [hamming_encode(v, 4) for v in allnib[: sf - 2]]
    for v in interleave(cws, 8, sf - 2):
        out.append((4 * gray_inverse(v) + 1) % N)
    i = sf - 2
    while i < total:
        cws = [hamming_encode(v, cr) for v in allnib[i:i + sf_app]]
        for v in interleave(cws, cr + 4, sf_app):
            out.append(((4 * gray_inverse(v) + 1) if ldro else (gray_inverse(v) + 1)) % N)
        i += sf_app
    assert len(out) == nsym
    return out


def decode_header(bins: list[int], sf: int) -> dict:
    """First 8 symbol values (FFT bins) -> header dict (valid False if the checksum fails)."""
    vals = [gray(((k + 1) >> 2) % (1 << (sf - 2))) for k in bins[:8]]
    cws = deinterleave(vals, 8, sf - 2)
    nib_t, st_t = HAMMING[4]
    nibs = [int(nib_t[c]) for c in cws]
    errs = sum(int(st_t[c] != 0) for c in cws)
    length = (nibs[0] << 4) | nibs[1]
    cr = nibs[2] >> 1
    has_crc = bool(nibs[2] & 1)
    chk = ((nibs[3] & 1) << 4) | nibs[4]
    ok = chk == header_checksum(nibs[0], nibs[1], nibs[2]) and length > 0 and 1 <= cr <= 4
    return {"valid": ok, "length": length, "cr": cr, "crc": has_crc, "extra": nibs[5:], "fec": errs}


def decode_payload(bins: list[int], sf: int, hdr: dict, ldro: bool) -> tuple[bytes, bool | None, int]:
    """Symbol values after the header -> (payload, crc_ok or None, Hamming corrections)."""
    cr, n = hdr["cr"], hdr["length"]
    sf_app = sf - 2 * int(ldro)
    N = 1 << sf
    nib_t, st_t = HAMMING[cr]
    nibs = list(hdr["extra"])
    fec = 0
    cw_len = cr + 4
    for b0 in range(0, len(bins) - cw_len + 1, cw_len):
        blk = bins[b0:b0 + cw_len]
        if ldro:
            vals = [gray(((k + 1) >> 2) % (1 << sf_app)) for k in blk]
        else:
            vals = [gray((k - 1) % N) for k in blk]
        for c in deinterleave(vals, cw_len, sf_app):
            nibs.append(int(nib_t[c]))
            fec += int(st_t[c] != 0)
    need = 2 * (n + 2 * int(hdr["crc"]))
    nibs = (nibs + [0] * need)[:need]
    raw = bytes((nibs[2 * i] | (nibs[2 * i + 1] << 4)) for i in range(need // 2))
    payload = bytes(raw[i] ^ WHITENING[i] for i in range(n))
    crc_ok = None
    if hdr["crc"]:
        crc_ok = (raw[n] | (raw[n + 1] << 8)) == payload_crc(payload)
    return payload, crc_ok, fec


def sync_word_symbols(sync_word: int) -> tuple[int, int]:
    return ((sync_word >> 4) & 0xF) << 3, (sync_word & 0xF) << 3


# --------------------------------------------------------------------------
# Modulator (tests and the app's simulator)
# --------------------------------------------------------------------------
def base_upchirp(sf: int) -> np.ndarray:
    """Discrete upchirp at 1 sample/chip, starting at -BW/2 (periodic in N)."""
    N = 1 << sf
    n = np.arange(N, dtype=np.float64)
    return np.exp(1j * np.pi * (n * n / N - n)).astype(np.complex64)


def modulate_symbols(symbols, fs: float, sf: int, bw: float, sync_word: int = 0x2B, offset_hz: float = 0.0,
                     preamble_len: int = 16, clock_ppm: float = 0.0, rf_hz: float = 915e6,
                     lead_s: float | None = None, tail_s: float | None = None, amplitude: float = 0.5,
                     phase: float = 0.0, snr_db: float | None = None, rng=None) -> np.ndarray:
    """Chirp values -> complex64 baseband at `fs`, carrier `offset_hz` from the IQ centre.

    The waveform is computed from its continuous-time phase, so any fs works and
    the start can fall between samples.  clock_ppm: transmitter crystal error
    (chips faster by ppm and carrier offset by ppm * rf_hz, as on a real radio).
    snr_db: white noise added so that signal/noise in the LoRa bandwidth is snr_db.
    """
    N = 1 << sf
    k = 1.0 + clock_ppm * 1e-6
    Ts = N / bw / k                       # symbol duration (transmitter clock)
    bwe = N / Ts                          # chirp sweep rate x Ts = N
    s1, s2 = sync_word_symbols(sync_word)
    kinds, vals = [], []
    for _ in range(preamble_len):
        kinds.append(0)
        vals.append(0)
    kinds += [0, 0, 1, 1, 2]
    vals += [s1, s2, 0, 0, 0]
    for v in symbols:
        kinds.append(0)
        vals.append(int(v) % N)
    kinds = np.asarray(kinds)
    vals = np.asarray(vals, np.float64)
    dur = np.where(kinds == 2, Ts / 4.0, Ts)
    starts = np.concatenate(([0.0], np.cumsum(dur)[:-1]))
    frame_s = float(starts[-1] + dur[-1])
    # phase at each symbol start (cycles): full chirps return to 0, the quarter down-chirp adds 3N/32
    sym_phase = np.cumsum(np.where(kinds == 2, 3.0 * N / 32.0, 0.0))
    sym_phase = np.concatenate(([0.0], sym_phase[:-1]))
    lead = 4 * N / bw if lead_s is None else lead_s
    tail = 4 * N / bw if tail_s is None else tail_s
    total = int(math.ceil((lead + frame_s + tail) * fs))
    out = np.zeros(total, np.complex64)
    i0 = int(math.ceil(lead * fs))
    i1 = min(total, int(math.floor((lead + frame_s) * fs)))
    step = 1 << 20
    f_carrier = offset_hz + clock_ppm * 1e-6 * rf_hz
    for a in range(i0, i1, step):
        n = np.arange(a, min(i1, a + step), dtype=np.float64)
        t = n / fs - lead
        j = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(starts) - 1)
        tau = t - starts[j]
        kd, kv = kinds[j], vals[j]
        tw = Ts * (1.0 - kv / N)
        up = bwe * ((kv / N - 0.5) * tau + tau * tau / (2 * Ts) - np.where(tau >= tw, tau - tw, 0.0))
        down = -bwe * (tau * tau / (2 * Ts) - tau / 2.0)
        ph = sym_phase[j] + np.where(kd == 0, up, down)
        ph = 2 * np.pi * (ph + f_carrier * n / fs) + phase
        out[a - 0:a + len(n)] = (amplitude * np.exp(1j * ph)).astype(np.complex64)
    if snr_db is not None:
        rng = rng if rng is not None else np.random.default_rng()
        sigma2 = amplitude ** 2 * (fs / bw) / 10 ** (snr_db / 10.0)
        s = np.float32(math.sqrt(sigma2 / 2.0))
        out += (rng.standard_normal(total, dtype=np.float32) * s
                + 1j * rng.standard_normal(total, dtype=np.float32) * s).astype(np.complex64)
    return out


def lora_modulate(payload: bytes, fs: float, sf: int, bw: float, cr: int = 1, sync_word: int = 0x2B,
                  offset_hz: float = 0.0, ldro=None, snr_db=None, preamble_len: int = 16, crc: bool = True,
                  clock_ppm: float = 0.0, rf_hz: float = 915e6, lead_s: float | None = None,
                  tail_s: float | None = None, amplitude: float = 0.5, phase: float = 0.0, rng=None) -> np.ndarray:
    """One LoRa frame (explicit header) as complex64 IQ at `fs`, `offset_hz` from the centre.

    cr 1..4 = 4/5..4/8; ldro None = automatic (symbol > 16 ms); preamble_len 16 is
    Meshtastic's (LoRaWAN uses 8).  lead_s/tail_s: silence (or noise) around the
    frame, 4 symbols each by default.  Receive-side test signal only.
    """
    if ldro is None:
        ldro = use_ldro(sf, bw)
    syms = encode_symbols(payload, sf, cr, crc, bool(ldro))
    return modulate_symbols(syms, fs, sf, bw, sync_word, offset_hz, preamble_len, clock_ppm, rf_hz,
                            lead_s, tail_s, amplitude, phase, snr_db, rng)


def plan_tuning(channels: list[dict], rates=(2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6),
                dc_guard: float = 150e3, edge: float = 0.4) -> tuple[float, float, list[dict]]:
    """Pick a centre frequency and the lowest sample rate that hold every channel
    (absolute "freq" in Hz) within +-edge*fs of the centre and at least dc_guard
    from the HackRF's DC spike.  Returns (centre_hz, fs, channels with
    "freq_offset" filled in).  Raises ValueError if they do not fit in 20 MHz."""
    if not channels:
        raise ValueError("no channels")
    lo = min(c["freq"] - c["bw"] / 2 for c in channels)
    hi = max(c["freq"] + c["bw"] / 2 for c in channels)
    for fs in sorted(rates):
        half = edge * fs
        if hi - lo > 2 * half:
            continue
        # try centres from the middle outwards until every channel clears the DC guard
        mid = 0.5 * (lo + hi)
        slack = half - 0.5 * (hi - lo)
        for d in np.linspace(0.0, slack, 41).tolist() + (-np.linspace(0.0, slack, 41)).tolist():
            ctr = float(round(mid + d))
            if all(abs(c["freq"] - ctr) - c["bw"] / 2 >= dc_guard for c in channels):
                out = [dict(c, freq_offset=float(c["freq"] - ctr)) for c in channels]
                return ctr, float(fs), out
    raise ValueError("the channels span more than the HackRF can take at once")


# --------------------------------------------------------------------------
# Front end: channel -> exactly 2 samples per chip
# --------------------------------------------------------------------------
def _prime_factors(n: int) -> list[int]:
    out, p = [], 2
    while p * p <= n:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    if n > 1:
        out.append(n)
    return out


def _group(primes: list[int], limit: int = 8) -> list[int]:
    groups: list[int] = []
    for p in sorted(primes, reverse=True):
        for i, g in enumerate(groups):
            if g * p <= limit:
                groups[i] = g * p
                break
        else:
            groups.append(p)
    return sorted(groups, reverse=True)


class _Cubic:
    """Stateful 4-point Lagrange resampler (input well oversampled)."""

    def __init__(self, fs_in: float, fs_out: float):
        self.step = fs_in / fs_out
        self.hist = np.zeros(3, np.complex64)
        self.t = 1.0                 # next output time, in samples of hist+x (needs t-1 .. t+2)

    def process(self, x: np.ndarray) -> np.ndarray:
        xx = np.concatenate((self.hist, x.astype(np.complex64, copy=False)))
        last = xx.size - 3           # need idx+2 <= size-1
        if self.t >= last:
            t = np.zeros(0)
        else:
            t = np.arange(self.t, last, self.step)
        i = np.floor(t).astype(np.int64)
        u = (t - i).astype(np.float32)
        w0 = -u * (u - 1) * (u - 2) / 6
        w1 = (u + 1) * (u - 1) * (u - 2) / 2
        w2 = -(u + 1) * u * (u - 2) / 2
        w3 = (u + 1) * u * (u - 1) / 6
        y = (xx[i - 1] * w0 + xx[i] * w1 + xx[i + 1] * w2 + xx[i + 2] * w3) if t.size else np.zeros(0, np.complex64)
        nt = (t[-1] + self.step) if t.size else self.t
        keep = 3
        shift = xx.size - keep
        self.t = nt - shift
        self.hist = xx[-keep:].copy()
        return y.astype(np.complex64)


class _FrontEnd:
    """Mix the channel to 0 Hz and decimate to exactly 2*bw samples/s (2 per chip).

    The last filter (at 2*bw) passes +-0.62*BW, so a carrier offset of up to
    0.12*BW keeps the whole chirp; the exact BW/2 low-pass is applied per frame
    after the CFO is removed (see _Channel._aligned).
    """

    KEEP = 0.62          # +-KEEP*BW stays alias-free and unattenuated
    STOP = 0.80          # final filter stop band (detection uses every other sample)

    def __init__(self, fs: float, offset_hz: float, bw: float):
        self.fs, self.bw = float(fs), float(bw)
        self.mixer = Mixer(fs, offset_hz)
        self.stages: list = []
        out = 2.0 * bw
        ratio = fs / out
        D = int(round(ratio))
        rate = float(fs)
        if D >= 1 and abs(ratio - D) < 1e-9 * ratio:
            for d in _group(_prime_factors(D)) if D > 1 else []:
                self.stages.append(self._wide(rate, d))
                rate /= d
        else:
            d1 = max(1, int(math.floor(fs / (4.0 * bw))))
            for d in _group(_prime_factors(d1)) if d1 > 1 else []:
                self.stages.append(self._wide(rate, d))
                rate /= d
            self.stages.append(_Cubic(rate, out))
            rate = out
        cut = 0.5 * (self.KEEP + self.STOP) * bw / out
        trans = (self.STOP - self.KEEP) * bw / out
        self.stages.append(FirDecimator(lowpass_taps(cut, trans), 1))

    def _wide(self, rate: float, d: int) -> FirDecimator:
        out = rate / d
        keep = self.KEEP * self.bw
        trans = max(out - 2.0 * keep, 0.1 * out) / rate
        return FirDecimator(lowpass_taps(0.5 / d, trans), d)

    def process(self, x: np.ndarray) -> np.ndarray:
        y = self.mixer.process(x)
        for s in self.stages:
            y = s.process(y)
        return y


def _fd_table(taps: int = 64, phases: int = 64, beta: float = 6.0) -> np.ndarray:
    """Fractional-delay low-pass kernels at 2 samples/chip: cut-off BW/2 (a quarter
    of the rate), so filtering + taking every other sample gives 1 sample/chip at
    any sub-sample timing.  Row q: delay q/phases; taps[l] = h(mu + L/2 - 1 - l)."""
    L = taps
    tab = np.zeros((phases + 1, L), np.float32)
    for q in range(phases + 1):
        mu = q / phases
        x = mu + L / 2 - 1 - np.arange(L)
        w = np.i0(beta * np.sqrt(np.clip(1 - (x / (L / 2)) ** 2, 0, 1))) / np.i0(beta)
        h = 0.5 * np.sinc(x / 2.0) * w
        tab[q] = h / h.sum()
    return tab


class _Buf:
    """Growable sample buffer addressed by absolute sample index."""

    def __init__(self):
        self.data = np.zeros(1 << 16, np.complex64)
        self.base = 0          # absolute index of data[0]
        self.n = 0             # valid samples

    @property
    def end(self) -> int:
        return self.base + self.n

    def append(self, y: np.ndarray) -> None:
        m = y.size
        if self.n + m > self.data.size:
            cap = self.data.size
            while cap < self.n + m:
                cap *= 2
            d = np.zeros(cap, np.complex64)
            d[:self.n] = self.data[:self.n]
            self.data = d
        self.data[self.n:self.n + m] = y
        self.n += m

    def trim(self, keep_from: int) -> None:
        drop = keep_from - self.base
        if drop <= 0:
            return
        drop = min(drop, self.n)
        if drop < self.data.size // 2 and self.n - drop > 1 << 15:
            return
        self.data[:self.n - drop] = self.data[drop:self.n].copy()
        self.n -= drop
        self.base += drop

    def reset(self, at: int) -> None:
        self.base, self.n = at, 0


# --------------------------------------------------------------------------
# Per-channel decoder
# --------------------------------------------------------------------------
def _circ(a: int, b: int, n: int) -> int:
    d = (a - b) % n
    return min(d, n - d)


def _wrap(x: float, n: int) -> float:
    return (x + n / 2.0) % n - n / 2.0


def _candan(X: np.ndarray, k: np.ndarray, N: int) -> np.ndarray:
    """Fractional tone offset from three DFT bins (Candan 2011, rectangular window)."""
    r = np.arange(X.shape[0])
    xm, x0, xp = X[r, (k - 1) % N], X[r, k], X[r, (k + 1) % N]
    den = 2 * x0 - xm - xp
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.real((xm - xp) / den)
    d = np.where(np.isfinite(d), d, 0.0)
    return np.clip(d * (math.tan(math.pi / N) / (math.pi / N)), -0.5, 0.5)


_FD = None


class _Channel:
    """One LoRa channel.  Positions are in chips (1-sample/chip units); the buffer
    holds 2 samples per chip."""

    MIN_RUN = 4          # preamble windows needed
    THR = 5.0            # dechirped peak / mean of the other bins
    MAX_RUN_KEEP = 24
    FD_PHASES = 64

    def __init__(self, fs: float, cfg: dict, index: int):
        global _FD
        if _FD is None:
            _FD = _fd_table(64, self.FD_PHASES)
        self.fd = _FD
        self.cfg = dict(cfg)
        self.fs = float(fs)
        self.sf = int(cfg.get("sf", 11))
        self.bw = float(cfg.get("bw", 250e3))
        self.N = 1 << self.sf
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.label = str(cfg.get("label", f"LoRa SF{self.sf} {self.bw / 1e3:g} kHz"))
        self.freq = float(cfg["freq"]) if cfg.get("freq") is not None else self.offset
        self.rf_hz = float(cfg["freq"]) if cfg.get("freq") else float(cfg.get("rf_hz", 915e6))
        ld = cfg.get("ldro")
        self.ldro = use_ldro(self.sf, self.bw) if ld is None else bool(ld)
        self.index = index
        self.up = base_upchirp(self.sf)
        self.down = np.conj(self.up)
        self.m = np.arange(self.N)
        self.counts = {"preambles": 0, "frames": 0, "crc_errors": 0, "header_errors": 0, "no_sfd": 0}
        self.cpu = 0.0
        self.sig_s = 0.0
        self.frames: list[dict] = []
        self.wall = time.time()
        self.fe = _FrontEnd(self.fs, self.offset, self.bw)
        self.buf = _Buf()
        self.pos = 0
        self.run: list[tuple] = []
        self.run_len = 0
        self.pending = None

    def gap(self):
        nxt = (self.buf.end // 2 + 4 * self.N) * 2
        self.fe = _FrontEnd(self.fs, self.offset, self.bw)
        self.buf.reset(nxt)
        self.pos = nxt // 2
        self.run, self.run_len, self.pending = [], 0, None

    @property
    def end1(self) -> int:
        """Chips available (exclusive end, chip units)."""
        return self.buf.end // 2

    # ---- streaming -------------------------------------------------------------
    def feed(self, x: np.ndarray, now: float | None = None) -> None:
        t0 = time.thread_time()
        y = self.fe.process(x)
        if y.size:
            self.buf.append(y)
        self.sig_s += x.size / self.fs
        self.wall = time.time() if now is None else now
        guard = 0
        while guard < 1000:
            guard += 1
            if self.pending is not None:
                if not self._try_pending():
                    break
                continue
            if not self._search():
                break
        keep = self.pos - 2 * self.N
        if self.run:
            keep = min(keep, self.run[0][0] - 2 * self.N)
        if self.pending is not None:
            keep = min(keep, self.pending["keep"])
        self.buf.trim(2 * keep - 128)
        self.cpu += time.thread_time() - t0

    def _det(self, start: int, nwin: int) -> np.ndarray | None:
        """nwin consecutive windows of N chips (every other sample) from chip `start`."""
        a = 2 * start - self.buf.base
        n = 2 * nwin * self.N
        if a < 0 or a + n > self.buf.n:
            return None
        return self.buf.data[a:a + n:2].reshape(nwin, self.N)

    def _search(self) -> bool:
        """Scan complete windows.  Returns True if there is more to do."""
        N = self.N
        if 2 * self.pos < self.buf.base:
            self.pos = -(-self.buf.base // 2)
        nwin = (self.end1 - self.pos) // N
        if nwin <= 0:
            return False
        nwin = min(nwin, 512)
        W = self._det(self.pos, nwin) * self.down
        P = np.abs(sfft.fft(W, axis=1)) ** 2
        k = np.argmax(P, axis=1)
        pk = P[np.arange(nwin), k]
        other = (P.sum(axis=1) - pk) / (N - 1) + 1e-30
        good = pk / other > self.THR
        if not self.run and not good.any():
            self.pos += nwin * N
            return (self.end1 - self.pos) >= N
        for i in range(nwin):
            s = self.pos
            kk = int(k[i])
            if good[i] and self.run and _circ(kk, self.run[-1][1], N) <= 1:
                self.run.append((s, kk, float(pk[i])))
                self.run_len += 1
                if len(self.run) > self.MAX_RUN_KEEP:
                    self.run.pop(0)
            else:
                if self.run_len >= self.MIN_RUN:
                    self.counts["preambles"] += 1
                    run = self.run
                    self.run, self.run_len = [], 0
                    self.pending = {"stage": "sync", "run": run, "run_end": s, "keep": run[0][0] - 2 * N,
                                    "need": s + 18 * N}
                    return True
                self.run = [(s, kk, float(pk[i]))] if good[i] else []
                self.run_len = len(self.run)
            self.pos = s + N
        return (self.end1 - self.pos) >= N

    def _try_pending(self) -> bool:
        p = self.pending
        if self.end1 < p["need"]:
            return False
        if p["stage"] == "sync":
            self._sync(p)
        else:
            self._finish(p)
        return True

    # ---- aligned symbols ---------------------------------------------------------------
    def _aligned(self, t, c: float) -> np.ndarray | None:
        """Windows of N chips starting at fractional chip positions t, CFO (c bins)
        removed, low-passed to +-BW/2 and taken at exactly 1 sample per chip."""
        N, L, Q = self.N, self.fd.shape[1], self.FD_PHASES
        t = np.atleast_1d(np.asarray(t, np.float64))
        u0 = 2.0 * t
        f = np.floor(u0).astype(np.int64)
        q = np.rint((u0 - f) * Q).astype(np.int64)
        s0 = f - L // 2 + 1 - self.buf.base
        span = 2 * N + L
        if t.size == 0 or s0.min() < 0 or s0.max() + span > self.buf.n:
            return None
        ref = int(s0[0])
        rot = np.exp(-2j * np.pi * (c / (2.0 * N)) * np.arange(span)).astype(np.complex64)
        out = np.empty((t.size, N), np.complex64)
        data = self.buf.data
        for i in range(t.size):
            seg = data[s0[i]:s0[i] + span] * rot
            seg *= np.complex64(np.exp(-2j * np.pi * ((c * (s0[i] - ref)) % (2 * N)) / (2.0 * N)))
            h = self.fd[q[i]]
            he, ho = h[0::2], h[1::2]
            re, im = seg.real, seg.imag
            o_re = np.correlate(re[0::2], he, "valid")[:N] + np.correlate(re[1::2], ho, "valid")[:N]
            o_im = np.correlate(im[0::2], he, "valid")[:N] + np.correlate(im[1::2], ho, "valid")[:N]
            out[i].real = o_re
            out[i].imag = o_im
        return out

    def _spectra(self, t, c: float, down: bool = False, shift=None) -> np.ndarray | None:
        W = self._aligned(t, c)
        if W is None:
            return None
        if shift is not None:
            sh = np.broadcast_to(np.asarray(shift, np.float64), (W.shape[0],))
            W = W * np.exp(-2j * np.pi * np.outer(sh, self.m) / self.N).astype(np.complex64)
        W = W * (self.up if down else self.down)
        return sfft.fft(W, axis=1)

    def _fine_peak(self, W: np.ndarray, k: float) -> float:
        """Sub-bin peak of the summed power spectra of dechirped windows W near bin k
        (direct DTFT on a 0.05-bin grid, no BLAS)."""
        N = self.N
        d = np.linspace(-1.0, 1.0, 41)
        E = np.exp(-2j * np.pi * np.outer(k + d, self.m) / N).astype(np.complex64)
        P = np.zeros(d.size)
        for w in W:
            P += np.abs((E * w[None, :]).sum(axis=1)) ** 2
        i = int(np.argmax(P))
        off = 0.0
        if 0 < i < len(d) - 1:
            y0, y1, y2 = P[i - 1], P[i], P[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        return k + d[i] + off * (d[1] - d[0])

    # ---- sync + header -------------------------------------------------------------
    def _sync(self, p: dict) -> None:
        N = self.N
        run, run_end = p["run"], p["run_end"]
        self.pending = None
        self.pos = run_end
        use = run[1:-1] if len(run) >= 4 else run
        k_up = int(np.bincount([r[1] for r in use]).argmax())
        pref = float(np.median([r[2] for r in use]))
        # SFD: windows on the detection grid just after the run, dechirped with an upchirp
        W = self._det(run_end - N, 7)
        if W is None:
            return
        Pd = np.abs(sfft.fft(W * self.up, axis=1)) ** 2
        kd = np.argmax(Pd, axis=1)
        pkd = Pd[np.arange(7), kd]
        best = int(np.argmax(pkd))
        if pkd[best] < 0.15 * pref:
            self.counts["no_sfd"] += 1
            return
        k_down = int(kd[best])
        w_d = run_end + (best - 1) * N
        c0 = _wrap((k_up + k_down) / 2.0, N)
        hyps = sorted([c0, _wrap(c0 + N / 2.0, N)], key=abs)
        header_seen = False
        for c in hyps:
            b = w_d + (k_down - c) % N           # a symbol boundary inside window w_d
            res = self._try_hyp(c, b, pref)
            if res is None:
                continue
            header_seen = True
            if res["hdr"]["valid"]:
                self._start_payload(res)
                return
        self.counts["header_errors" if header_seen else "no_sfd"] += 1

    def _locate(self, c: float, b: float, Ne: float, pref: float):
        """Aligned look around the SFD for boundary b: returns (t, js, Xu, Xd, jsfd, pre)."""
        N = self.N
        js = np.arange(-(self.MAX_RUN_KEEP + 4), 3)
        t = b + js * Ne
        keep = (np.floor(2 * t) - 32 - self.buf.base >= 0) & (np.ceil(2 * (t + N)) + 34 <= self.buf.end)
        js, t = js[keep], t[keep]
        if js.size < 8:
            return None
        Xu = self._spectra(t, c)
        Xd = self._spectra(t, c, down=True)
        if Xu is None or Xd is None:
            return None
        near = [0, 1, N - 1]
        pd0 = (np.abs(Xd[:, near]) ** 2).max(axis=1)
        pu0 = (np.abs(Xu[:, near]) ** 2).max(axis=1)
        idx = {int(j): i for i, j in enumerate(js)}
        cand = [j for j in (-2, -1, 0) if j in idx and j + 1 in idx]
        if not cand:
            return None
        jsfd = max(cand, key=lambda j: pd0[idx[j]] + pd0[idx[j + 1]])
        pre = []
        for j in range(jsfd - 3, int(js[0]) - 1, -1):
            if pu0[idx[j]] < 0.3 * pref:
                break
            pre.append(idx[j])
        if len(pre) < 2 or jsfd - 2 not in idx:
            return None
        pre_pow = float(np.median(pu0[pre]))
        i0 = idx[jsfd]
        if min(pd0[i0], pd0[i0 + 1]) < 0.25 * pre_pow or pre_pow < 0.2 * pref:
            return None
        return t, js, Xu, Xd, jsfd, sorted(pre), idx

    def _try_hyp(self, c: float, b: float, pref: float) -> dict | None:
        N = self.N
        loc = None
        s_acc = 0.0                  # measured drift beyond the CFO model (chips per symbol)
        for it in range(4):
            eps = c * (self.bw / N) / self.rf_hz
            Ne = N * (1.0 - eps) - s_acc
            loc = self._locate(c, b, Ne, pref)
            if loc is None:
                return None
            t, js, Xu, Xd, jsfd, pre, idx = loc
            if it == 3:
                break
            i0 = idx[jsfd]
            if it < 2:
                # preamble tone at dc + late, SFD tone at dc - late (late: window lateness)
                u = self._fine_peak(np.fft.ifft(Xu[pre[-8:]], axis=1), 0.0)
                v = self._fine_peak(np.fft.ifft(Xd[[i0, i0 + 1]], axis=1), 0.0)
                c += (u + v) / 2.0
                b += (v - u) / 2.0
            else:
                # symbol-length error from the slope of the preamble tone offsets
                if len(pre) >= 5:
                    zz = Xu[pre]
                    fr = _candan(zz, np.zeros(len(pre), np.int64), N)
                    w = np.abs(zz[:, 0]) ** 2
                    x = js[pre].astype(np.float64)
                    mx = (w * x).sum() / w.sum()
                    vx = (w * (x - mx) ** 2).sum()
                    if vx > 0:
                        slope = (w * (x - mx) * (fr - (w * fr).sum() / w.sum())).sum() / vx
                        s_acc += float(np.clip(slope, -0.25, 0.25))
                # final CFO touch from the phase advance between preamble symbols
                z = Xu[pre, 0]
                if z.size >= 3:
                    c += float(np.angle(np.sum(z[1:] * np.conj(z[:-1])))) / (2 * np.pi)
        t, js, Xu, Xd, jsfd, pre, idx = loc
        i0 = idx[jsfd]
        s1 = int(np.argmax(np.abs(Xu[idx[jsfd - 2]])))
        s2 = int(np.argmax(np.abs(Xu[idx[jsfd - 1]])))
        t_sfd = t[i0]
        t_h = t_sfd + SFD_SYMBOLS * Ne
        th = t_h + np.arange(8) * Ne
        Xh = self._spectra(th, c)
        if Xh is None:
            return None
        kh = np.argmax(np.abs(Xh), axis=1)
        hdr = decode_header([int(v) for v in kh], self.sf)
        Ppre = np.abs(Xu[pre]) ** 2
        near = [0, 1, N - 1]
        sig = Ppre[:, near].sum(axis=1)
        noise_bin = (Ppre.sum(axis=1) - sig) / (N - 3)
        snr_lin = float(np.median((sig - 3 * noise_bin) / (noise_bin * N + 1e-30)))
        return {"c": c, "eps": eps, "Ne": Ne, "t_sfd": t_sfd, "t_h": t_h, "hdr": hdr,
                "sync": (s1, s2), "snr_db": 10 * math.log10(max(snr_lin, 1e-3)),
                "pre_start": t_sfd - (len(pre) + 4) * Ne}

    def _start_payload(self, res: dict) -> None:
        hdr = res["hdr"]
        nsym = symbol_count(hdr["length"], self.sf, hdr["cr"], hdr["crc"], self.ldro)
        res["nsym"] = nsym
        t_end = res["t_h"] + nsym * res["Ne"]
        res["stage"] = "payload"
        res["need"] = int(math.ceil(t_end)) + 2 * self.N
        res["keep"] = int(res["pre_start"]) - 2 * self.N
        res["t_end"] = t_end
        self.pending = res

    # ---- payload --------------------------------------------------------------------
    def _demod(self, t_h: float, Ne: float, c: float, nsym: int, tracked: bool) -> list[int] | None:
        """Symbol values of the header + payload.  tracked: follow the symbol timing
        with a second-order loop driven by each symbol's fractional tone offset (a late
        window raises the tone by the lateness), so clock drift the preamble did not
        reveal is followed.  Untracked: the fixed grid."""
        N = self.N
        if not tracked:
            X = self._spectra(t_h + np.arange(nsym) * Ne, c)
            return None if X is None else [int(v) for v in np.argmax(np.abs(X), axis=1)]
        out = []
        tau, rate = 0.0, 0.0
        step = 8                                  # windows per batch (timing updated per batch)
        i = 0
        while i < nsym:
            n = min(step, nsym - i)
            t = t_h + (i + np.arange(n)) * Ne + tau + rate * np.arange(n)
            X = self._spectra(t, c)
            if X is None:
                return None
            P = np.abs(X) ** 2
            k = np.argmax(P, axis=1)
            out += [int(v) for v in k]
            pk = P[np.arange(n), k]
            q = pk / ((P.sum(axis=1) - pk) / (N - 1) + 1e-30)
            d = _candan(X, k, N)
            ok = q > 12.0
            if ok.any():
                e = float(np.clip(np.median(d[ok]), -0.3, 0.3))
                tau -= 0.5 * e
                rate -= 0.25 * e / n
            tau += rate * n
            i += n
        return out

    def _finish(self, p: dict) -> None:
        N = self.N
        self.pending = None
        nsym = p["nsym"]
        c = p["c"]
        self.pos = int(math.ceil(p["t_end"]))
        best = None
        for tracked in (True, False):
            bins = self._demod(p["t_h"], p["Ne"], c, nsym, tracked)
            if bins is None:
                return
            hdr = decode_header(bins[:8], self.sf)
            if not hdr["valid"]:
                hdr = p["hdr"]
            payload, crc_ok, fec = decode_payload(bins[8:], self.sf, hdr, self.ldro)
            if best is None or (crc_ok and not best[1]):
                best = (payload, crc_ok, fec, hdr)
            if crc_ok is not False:
                break
        payload, crc_ok, fec, hdr = best
        s1, s2 = p["sync"]
        sync = ((int(round(s1 / 8.0)) & 0xF) << 4) | (int(round(s2 / 8.0)) & 0xF)
        a0 = max(2 * int(math.floor(p["pre_start"])), self.buf.base)
        a1 = min(2 * int(math.ceil(p["t_end"])), self.buf.end)
        seg = self.buf.data[a0 - self.buf.base:a1 - self.buf.base]
        pw = float(np.mean(np.abs(seg) ** 2)) if seg.size else 0.0
        self.counts["frames"] += 1
        if crc_ok is False:
            self.counts["crc_errors"] += 1
        lag_s = (self.end1 - p["pre_start"]) / self.bw
        self.frames.append({
            "time": float(self.wall - lag_s),
            "stream_s": max(0.0, float(p["pre_start"] / self.bw)),
            "label": self.label,
            "channel": self.index,
            "freq": self.freq,
            "freq_offset": self.offset,
            "sf": self.sf,
            "bw": self.bw,
            "cr": hdr["cr"],
            "ldro": self.ldro,
            "crc_present": hdr["crc"],
            "sync_word": sync,
            "sync_symbols": (s1, s2),
            "payload": payload,
            "length": hdr["length"],
            "crc_ok": crc_ok,
            "fec_errors": fec,
            "snr_db": round(p["snr_db"], 1),
            "rssi_dbfs": round(10 * math.log10(pw + 1e-20), 1),
            "cfo_hz": round(float(c) * self.bw / N, 1),
            "drift_ppm": round((1.0 - float(p["Ne"]) / N) * 1e6, 2),
        })


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class LoraReceiver:
    """LoRa receiver for one or more channels inside the HackRF's IQ stream.

    channels: [{"freq_offset": Hz from the IQ centre, "sf": 7..12, "bw": 125e3/250e3/500e3,
                "label": str, optional "freq": absolute Hz (reported, and used for the
                clock-drift model), optional "ldro": None/True/False}]
    process(iq) (radio thread) only copies the block onto a queue; a worker thread
    channelizes and decodes.  threaded=False decodes inside process() instead.
    """

    MAX_QUEUE_BYTES = 96 << 20

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True):
        self.fs = float(fs)
        self.channels = [_Channel(fs, c, i) for i, c in enumerate(channels)]
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._frames: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu_q = 0.0
        self._sig_s = 0.0
        self._t_start = time.monotonic()
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="lora", daemon=True)
            self._thread.start()

    # ---- radio thread ------------------------------------------------------------
    def process(self, iq: np.ndarray) -> None:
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
            for ch in self.channels:
                ch.gap()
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
                if isinstance(item, np.ndarray):
                    self._q_bytes -= item.nbytes
                self._busy = True
            try:
                if isinstance(item, str):
                    for ch in self.channels:
                        ch.gap()
                else:
                    self._work(item)
            except Exception:                     # never let one bad block kill the receiver
                import traceback
                traceback.print_exc()
                for ch in self.channels:
                    ch.gap()

    def _work(self, x: np.ndarray) -> None:
        now = time.time()
        out = []
        for ch in self.channels:
            ch.feed(x, now)
            if ch.frames:
                out += ch.frames
                ch.frames = []
        self._sig_s += x.size / self.fs
        if out:
            out.sort(key=lambda f: f["time"])
            with self._lock:
                self._frames += out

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
        for ch in self.channels:
            d = dict(ch.counts)
            d.update(label=ch.label, freq=ch.freq, freq_offset=ch.offset, sf=ch.sf, bw=ch.bw,
                     cpu_s_per_s=round(ch.cpu / ch.sig_s, 4) if ch.sig_s > 0 else 0.0)
            chans.append(d)
        cpu = sum(c.cpu for c in self.channels) + self._cpu_q
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        return {"channels": chans,
                "preambles": sum(c["preambles"] for c in chans),
                "frames": sum(c["frames"] for c in chans),
                "crc_errors": sum(c["crc_errors"] for c in chans),
                "header_errors": sum(c["header_errors"] for c in chans),
                "cpu_s_per_s": round(cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                "signal_s": round(self._sig_s, 2),
                "backlog_s": round(backlog, 3),
                "dropped_blocks": self.dropped}

    def close(self) -> None:
        """Stops the worker; process() and gap() do nothing afterwards."""
        self._stop = True
        if self._thread is not None:
            with self._cv:
                self._stop = True
                self._q.clear()
                self._q_bytes = 0
                self._cv.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None
