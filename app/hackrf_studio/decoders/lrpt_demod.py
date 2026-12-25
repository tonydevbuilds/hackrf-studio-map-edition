"""Meteor LRPT physical layer: front end, (O)QPSK demodulator and test modulator.

Pure numpy, block-based and feed-forward (no per-symbol Python loops):

* Front end (radio thread): phase-continuous mixer to bring the carrier to 0 Hz,
  then polyphase FIR decimation to fs_d ~ 333 kHz (fs / round(fs / 333.3k)).
* Matched filter: root-raised cosine, alpha 0.5 (SatDump "rrc_alpha": 0.5).
* Acquisition (cyclostationary features of an FFT block, ~0.2 s):
  - QPSK: |z|^2 has a line at the symbol rate; z^4 a line at 4 * carrier offset.
  - OQPSK: |z|^2 has no symbol-rate line (the half-symbol offset cancels it) but
    z^2 has a pair of lines at 2 * offset +- symbol rate.
  Spectra are normalised by their local mean, so scores are line-to-floor
  ratios (noise ~5-12, threshold 20).  The 80k sync marker puts a 2 kHz comb
  into these spectra; lines that do not stand out from their comb neighbours
  are discounted.  The strongest feature tells QPSK/OQPSK, 72k/80k and the
  carrier offset.
* Tracking, per sub-block of ~32 symbols (sums over all samples):
  - OQPSK: A = sum z^2 e^{-j2pi n/P}, B = sum z^2 e^{+j2pi n/P} with P samples
    per symbol.  A ~ c e^{j(2theta - 2pi t0/P)}, B ~ c e^{j(2theta + 2pi t0/P)},
    so B A* gives the symbol timing t0 independent of the carrier phase theta,
    and A e^{+j2pi t0/P} + B e^{-j2pi t0/P} gives 2 theta.
  - QPSK: sum |z|^2 e^{-j2pi n/P} gives t0, sum z^4 gives 4 theta (+ pi).
  Timing is smoothed over ~60 sub-blocks, carrier phase over ~13 (centred
  windows), both unwrapped so the tracks are continuous, and the residual carrier
  frequency is measured from the phase step between sub-blocks and folded into the
  derotation every batch (handles Doppler drift and the app's Doppler steps).
* Symbols: cubic interpolation of the matched-filter output at the I instants
  (and, for OQPSK, half a symbol later for Q), derotated by the phase track.
  The output is a soft-bit stream I0 Q0 I1 Q1 ... (positive = bit 0).

The remaining ambiguities (QPSK: 0/90/180/270 deg; OQPSK: 0/180 deg or I/Q
instants swapped, which shifts the bit stream by one) are resolved by the
Viterbi stage, which tries all of them (see lrpt.py).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy import signal

from .. import dsp

ALPHA = 0.5
FS_D_TARGET = 333_333.3
PASS_HZ = 76_000.0          # one-sided band kept by the front end (80k signal + Doppler)
FMAX_HZ = 12_000.0          # carrier search range for acquisition (+-)
RATES = (72_000.0, 80_000.0)


def rrc_taps(sps: float, alpha: float = ALPHA, span: int = 6) -> np.ndarray:
    """Root-raised-cosine impulse response, +-span symbols, sum(h^2) = sps."""
    n = int(math.ceil(span * sps))
    t = np.arange(-n, n + 1) / sps
    h = np.zeros(t.size)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1.0 - alpha + 4 * alpha / math.pi
        elif abs(abs(4 * alpha * x) - 1.0) < 1e-9:
            h[i] = (alpha / math.sqrt(2)) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * alpha))
                                             + (1 - 2 / math.pi) * math.cos(math.pi / (4 * alpha)))
        else:
            h[i] = (math.sin(math.pi * x * (1 - alpha)) + 4 * alpha * x * math.cos(math.pi * x * (1 + alpha))) / (
                math.pi * x * (1 - (4 * alpha * x) ** 2))
    h *= math.sqrt(sps / np.sum(h * h))
    return h.astype(np.float32)


def decim_factor(fs: float) -> int:
    return max(1, int(round(fs / FS_D_TARGET)))


def _split(d: int) -> list[int]:
    if d <= 8:
        return [d]
    for a in range(8, 1, -1):
        if d % a == 0:
            return [a] + _split(d // a)
    return [d]


class FrontEnd:
    """Mixer + decimation to fs_d (runs on the radio thread)."""

    def __init__(self, fs: float, offset_hz: float = 0.0):
        self.fs = float(fs)
        self.D = decim_factor(fs)
        self.fs_d = self.fs / self.D
        self.mixer = dsp.Mixer(self.fs, offset_hz)
        self.stages: list[dsp.FirDecimator] = []
        rate = self.fs
        for d in _split(self.D):
            out = rate / d
            stop = out - PASS_HZ
            cutoff = 0.5 * (PASS_HZ + stop) / rate
            trans = (stop - PASS_HZ) / rate
            taps = dsp.lowpass_taps(min(cutoff, 0.45), max(trans, 0.02))
            self.stages.append(dsp.FirDecimator(taps, d))
            rate = out

    def set_offset(self, hz: float) -> None:
        self.mixer.set_offset(hz)

    def process(self, iq: np.ndarray) -> np.ndarray:
        x = self.mixer.process(np.asarray(iq, np.complex64))
        for st in self.stages:
            x = st.process(x)
        return x.astype(np.complex64, copy=False)


class MatchedFilter:
    """Stateful RRC filter (real taps, complex data)."""

    def __init__(self, taps: np.ndarray):
        self.h = np.asarray(taps, np.float32)
        self.hist = np.zeros(self.h.size - 1, np.complex64)

    def reset(self) -> None:
        self.hist[:] = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        xx = np.concatenate((self.hist, np.asarray(x, np.complex64)))
        self.hist = xx[-(self.h.size - 1):].copy()
        y = np.empty(x.size, np.complex64)
        y.real = np.convolve(xx.real, self.h, mode="valid")
        y.imag = np.convolve(xx.imag, self.h, mode="valid")
        return y


# --------------------------------------------------------------------------
# Acquisition
# --------------------------------------------------------------------------
ACQ_LEN = 1 << 16
ACQ_THRESHOLD = 20.0          # spectral line power / local floor of the feature spectrum
ACQ_FLOOR_HZ = 4000.0         # half width of the window the local floor is averaged over
ACQ_COMB_HZ = 2000.0          # 80k sync-marker comb spacing (80 ksym/s / 40 symbols)


def _peak_interp(p: np.ndarray, k: int) -> float:
    """Parabolic interpolation of a peak at index k (log magnitude)."""
    if 0 < k < p.size - 1:
        a, b, c = (math.log(max(float(v), 1e-30)) for v in (p[k - 1], p[k], p[k + 1]))
        den = a - 2 * b + c
        if den < 0:
            return k + 0.5 * (a - c) / den
    return float(k)


def _local_norm(p: np.ndarray, h: int) -> np.ndarray:
    """p divided by its circular moving mean over 2h+1 bins (a white floor -> ~1)."""
    ext = np.concatenate((p[-h:], p, p[:h]))
    cs = np.concatenate(([0.0], np.cumsum(ext)))
    mean = (cs[2 * h + 1:] - cs[:p.size]) / (2 * h + 1)
    return p / (mean + 1e-30)


def _bins(p: np.ndarray, k: float, d: int = 1) -> float:
    n = p.size
    k0 = int(round(k))
    return float(max(p[(k0 + j) % n] for j in range(-d, d + 1)))


def acquire(x: np.ndarray, fs_d: float, candidates, fmax: float = FMAX_HZ) -> dict | None:
    """Find (symbol rate, OQPSK?, carrier offset) from a block of front-end output.

    candidates: iterable of (rate, oqpsk) pairs to consider.
    Returns {"rate", "oqpsk", "freq_hz", "score", "scores"} or None.

    Features (cyclostationary lines of the matched-filter output z):
      OQPSK: z^2 has a pair of lines at 2*df +- Rs (df = carrier offset);
      QPSK:  z^4 has a line at 4*df and |z|^2 one at Rs.
    Each spectrum is divided by its local mean (+-4 kHz) so a score is a
    line-to-floor ratio (noise: ~5-12, a usable signal: hundreds).  The 80k
    sync marker adds a comb of weak lines every 2 kHz to these spectra; a line
    that does not stand well above its comb neighbours is not trusted, which
    keeps an 80k OQPSK signal from passing for 72k (O)QPSK.
    """
    x = np.asarray(x, np.complex64)
    n = min(x.size, ACQ_LEN)
    if n < 8192:
        return None
    x = x[-n:]
    nfft = 1 << int(math.ceil(math.log2(n)))
    df = fs_d / nfft
    h = max(8, int(ACQ_FLOOR_HZ / df))
    k2 = ACQ_COMB_HZ / df
    win = np.hanning(n)
    best = None
    scores = {}
    for rate in sorted({float(r) for r, _ in candidates}):
        mods = [bool(o) for r, o in candidates if float(r) == rate]
        z = MatchedFilter(rrc_taps(fs_d / rate)).process(x).astype(np.complex128)
        pw = np.mean(np.abs(z) ** 2)
        if pw <= 0:
            continue
        z /= math.sqrt(pw)
        kr = rate / df
        if True in mods:
            p2 = _local_norm(np.abs(np.fft.fft(z * z * win, nfft)) ** 2, h)
            kmax = int(2 * fmax / df)
            ks = np.arange(-kmax, kmax + 1)
            best_s, best_k = -1.0, 0
            for dk in (-1, 0, 1):          # the two lines are 2*rate apart; allow a bin of slack
                hi = np.round(ks + kr).astype(int) % nfft
                lo = (np.round(ks - kr).astype(int) + dk) % nfft
                sc = np.minimum(p2[hi], p2[lo])       # both lines must be there
                i = int(np.argmax(sc))
                if sc[i] > best_s:
                    best_s, best_k = float(sc[i]), int(ks[i])
            comb = max(min(_bins(p2, best_k + kr + d * k2), _bins(p2, best_k - kr - d * k2))
                       for d in (-2, -1, 1, 2))
            score = min(best_s, 8.0 * best_s / (comb + 1e-30))
            fh = _peak_interp(p2, int(round(best_k + kr)) % nfft)
            fl = _peak_interp(p2, int(round(best_k - kr)) % nfft)
            fh = fh - nfft if fh > nfft / 2 else fh
            fl = fl - nfft if fl > nfft / 2 else fl
            f2 = 0.5 * (fh + fl) * df
            scores[(rate, True)] = score
            if best is None or score > best["score"]:
                best = {"rate": rate, "oqpsk": True, "freq_hz": f2 / 2, "score": score}
        if False in mods:
            # symbol-rate line of |z|^2 against its floor and its comb neighbours
            pa = _local_norm(np.abs(np.fft.fft((np.abs(z) ** 2 - 1.0) * win, nfft)) ** 2, h)
            line = _bins(pa, kr, 3)
            comb = max(_bins(pa, kr + d * k2, 3) for d in (-2, -1, 1, 2))
            tscore = min(line, 4.0 * line / (comb + 1e-30))
            p4 = _local_norm(np.abs(np.fft.fft(z ** 4 * win, nfft)) ** 2, h)
            kmax = int(4 * fmax / df)
            idx = np.arange(-kmax, kmax + 1) % nfft
            i = int(np.argmax(p4[idx]))
            cscore = float(p4[idx[i]])
            k = _peak_interp(p4, int(idx[i]))
            k = k - nfft if k > nfft / 2 else k
            score = min(cscore, 4.0 * tscore)
            scores[(rate, False)] = score
            if best is None or score > best["score"]:
                best = {"rate": rate, "oqpsk": False, "freq_hz": k * df / 4, "score": score}
    if best is None:
        return None
    best["scores"] = scores
    return best if best["score"] >= ACQ_THRESHOLD else None


# --------------------------------------------------------------------------
# Tracking demodulator
# --------------------------------------------------------------------------
def _centered_mean(a: np.ndarray, w: int) -> np.ndarray:
    """Centred moving sum over w (odd) along axis 0; edges use what is available."""
    if a.size == 0:
        return a
    c = np.concatenate((np.zeros(1, a.dtype), np.cumsum(a)))
    n = a.size
    h = w // 2
    i = np.arange(n)
    lo = np.maximum(i - h, 0)
    hi = np.minimum(i + h + 1, n)
    return c[hi] - c[lo]


def _cubic(z: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Cubic (Catmull-Rom) interpolation of z at fractional positions."""
    i = np.floor(pos).astype(np.int64)
    mu = (pos - i).astype(np.float32)
    zm1 = z[i - 1]
    z0 = z[i]
    z1 = z[i + 1]
    z2 = z[i + 2]
    a0 = -0.5 * zm1 + 1.5 * z0 - 1.5 * z1 + 0.5 * z2
    a1 = zm1 - 2.5 * z0 + 2.0 * z1 - 0.5 * z2
    a2 = -0.5 * zm1 + 0.5 * z1
    return ((a0 * mu + a1) * mu + a2) * mu + z0


class PskDemod:
    """Feed-forward QPSK/OQPSK demodulator (see the module docstring)."""

    SB_SYMBOLS = 32         # symbols per sub-block
    W_CARRIER = 13          # sub-blocks in the carrier phase window (odd)
    W_TIMING = 61           # sub-blocks in the timing window (odd)
    Q_LOCK = 0.03           # carrier feature strength above which the track is trusted

    def __init__(self, fs_d: float, rate: float, oqpsk: bool, freq_hz: float = 0.0):
        self.fs_d = float(fs_d)
        self.rate = float(rate)
        self.oqpsk = bool(oqpsk)
        self.P = self.fs_d / self.rate
        self.Lb = int(round(self.P * self.SB_SYMBOLS))
        self.mf = MatchedFilter(rrc_taps(self.P))
        self.f = freq_hz / self.fs_d            # coarse carrier, cycles/sample
        self.ph = 0.0                           # derotation phase at the next new sample
        self.n_in = 0                           # absolute index of the next new sample
        self.z = np.zeros(0, np.complex64)      # derotated MF output
        self.z0 = 0                             # absolute index of z[0]
        self.sb_next = 0                        # next sub-block to sum
        self.sbF = np.zeros(0, np.complex128)   # per sub-block carrier feature (pre timing removal)
        self.sbA = np.zeros(0, np.complex128)
        self.sbB = np.zeros(0, np.complex128)
        self.sbE = np.zeros(0, np.float64)
        self.sb0 = 0                            # sub-block index of sbA[0]
        self.fin = 0                            # next sub-block to finalise
        self.trk_c = np.zeros(0)                # finalised: centres (abs sample), theta, t0
        self.trk_th = np.zeros(0)
        self.trk_t0 = np.zeros(0)
        self.last_tim = None                    # last unwrapped timing angle
        self.last_car = None                    # last unwrapped carrier angle
        self.k_next = None                      # next symbol number
        self.quality = 0.0                      # carrier feature strength (0..~0.3)
        self.q_ref = None                       # its long-term level while locked
        self.amp = None
        self.snr_db = None
        self.lost = False

    # -- helpers ---------------------------------------------------------------
    def freq_hz(self) -> float:
        return self.f * self.fs_d

    def _sums(self, z: np.ndarray, n0: int):
        """Sub-block sums for z (starting at absolute n0, a multiple of Lb)."""
        Lb = self.Lb
        nb = z.size // Lb
        zz = z[:nb * Lb].astype(np.complex128)
        n = n0 + np.arange(nb * Lb)
        frac = (n / self.P) % 1.0
        w = np.exp(-2j * math.pi * frac)
        p2 = np.abs(zz) ** 2
        if self.oqpsk:
            e = p2.reshape(nb, Lb).sum(axis=1)
            z2 = zz * zz
            A = (z2 * w).reshape(nb, Lb).sum(axis=1)
            B = (z2 * np.conj(w)).reshape(nb, Lb).sum(axis=1)
            return A, B, e
        A = (p2 * w).reshape(nb, Lb).sum(axis=1)                        # timing
        z2 = zz * zz
        B = (z2 * z2).reshape(nb, Lb).sum(axis=1)                       # carrier (4 theta + pi)
        e = (p2 * p2).reshape(nb, Lb).sum(axis=1)                       # for the quality measure
        return A, B, e

    def _carrier_feature(self, A, B, t0=None):
        """Carrier feature (angle = k * theta) given sub-block sums."""
        if self.oqpsk:
            if t0 is None:
                return A * B          # angle 4 theta (timing cancels): only for frequency
            r = np.exp(2j * math.pi * t0 / self.P)
            return A * r + B / r
        return -B

    # -- main ------------------------------------------------------------------
    def process(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Front-end samples -> (soft bits I0 Q0 I1 Q1 ..., complex symbols)."""
        y = self.mf.process(x)
        if y.size == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.complex64)
        Lb = self.Lb
        ph0 = self.ph
        phase = ph0 + 2 * math.pi * self.f * np.arange(y.size, dtype=np.float64)
        znew = y * np.exp(-1j * phase).astype(np.complex64)
        self.ph = float((ph0 + 2 * math.pi * self.f * y.size) % (2 * math.pi))
        self.z = np.concatenate((self.z, znew))
        end = self.z0 + self.z.size
        b_first = self.sb_next
        b_last = end // Lb
        if b_last > b_first:
            s0 = b_first * Lb - self.z0
            A, B, E = self._sums(self.z[s0:s0 + (b_last - b_first) * Lb], b_first * Lb)
            self.sbA = np.concatenate((self.sbA, A))
            self.sbB = np.concatenate((self.sbB, B))
            self.sbE = np.concatenate((self.sbE, E))
            self.sb_next = b_last
        self.n_in = end
        self._finalise()
        return self._symbols()

    def _finalise(self) -> None:
        """Smoothed, unwrapped timing and carrier tracks for sub-blocks whose window is complete."""
        hc = self.W_CARRIER // 2
        n_have = self.sb_next - self.sb0            # sub-blocks stored
        upto = self.sb_next - hc                    # exclusive: needs hc future sub-blocks
        if upto <= self.fin:
            return
        A, B, E = self.sbA, self.sbB, self.sbE
        # timing feature (independent of the carrier phase)
        if self.oqpsk:
            T = B * np.conj(A)                      # angle 4 pi t0 / P
            kt = 4 * math.pi
        else:
            T = np.conj(A)                          # angle 2 pi t0 / P
            kt = 2 * math.pi
        Ts = _centered_mean(T, self.W_TIMING)
        i0 = self.fin - self.sb0
        i1 = upto - self.sb0
        ang = np.angle(Ts[i0:i1])
        if self.last_tim is not None:
            ang = np.concatenate(([self.last_tim], ang))
            ang = np.unwrap(ang)[1:]
        else:
            ang = np.unwrap(ang)
        self.last_tim = float(ang[-1])
        t0 = ang * self.P / kt
        # carrier
        if self.oqpsk:
            t0_all = np.interp(np.arange(n_have), np.arange(i0, i1), t0)
            F = self._carrier_feature(A, B, t0_all)
            kc = 2.0
        else:
            F = self._carrier_feature(A, B)
            kc = 4.0
        Fs = _centered_mean(F, self.W_CARRIER)
        Es = _centered_mean(E, self.W_CARRIER)
        cang = np.angle(Fs[i0:i1])
        if self.last_car is not None:
            cang = np.unwrap(np.concatenate(([self.last_car], cang)))[1:]
        else:
            cang = np.unwrap(cang)
        self.last_car = float(cang[-1])
        th = cang / kc
        q = np.abs(Fs[i0:i1]) / (Es[i0:i1] + 1e-30)
        self.quality = float(np.median(q))
        centres = (np.arange(self.fin, upto) + 0.5) * self.Lb
        # residual carrier frequency = slope of the phase track; fold it into the
        # derotation of the samples still to come (the track stays continuous)
        if self.q_ref is not None and self.quality < 0.6 * self.q_ref and F.size >= 64:
            # the phase track broke (e.g. a big Doppler step): find the residual carrier
            # from an FFT of the 4*theta feature at the sub-block rate (+-1/(8*Lb) cycles/sample)
            G = (A * B if self.oqpsk else -B)[-min(F.size, 512):]
            nf = 4096
            spec = np.abs(np.fft.fft(G / (np.abs(G) + 1e-30), nf))
            kk = int(np.argmax(spec))
            kk = kk - nf if kk > nf // 2 else kk
            fr = kk / nf / (4.0 * self.Lb)
            if abs(fr) * self.fs_d > 5.0:
                self.f += fr
        elif th.size >= 64 and self.quality > self.Q_LOCK:
            cc = centres - centres.mean()
            slope = float(np.dot(cc, th - th.mean()) / np.dot(cc, cc))
            self.f += slope / (2 * math.pi)
        if self.quality > self.Q_LOCK:
            self.q_ref = self.quality if self.q_ref is None else 0.9 * self.q_ref + 0.1 * self.quality
        self.trk_c = np.concatenate((self.trk_c[-4:], centres))
        self.trk_th = np.concatenate((self.trk_th[-4:], th))
        self.trk_t0 = np.concatenate((self.trk_t0[-4:], t0))
        self.fin = upto
        # drop sub-block sums no longer needed for any window
        keep_from = self.fin - max(self.W_TIMING, self.W_CARRIER)
        if keep_from > self.sb0:
            cut = keep_from - self.sb0
            self.sbA = self.sbA[cut:]
            self.sbB = self.sbB[cut:]
            self.sbE = self.sbE[cut:]
            self.sb0 = keep_from

    def _symbols(self) -> tuple[np.ndarray, np.ndarray]:
        if self.trk_c.size == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.complex64)
        P = self.P
        c_last = self.trk_c[-1]
        z_end = self.z0 + self.z.size
        lim = min(c_last, z_end - 3 - P)
        if self.k_next is None:
            t0 = self.trk_t0[0]
            start = max(self.z0 + 2, self.trk_c[0] - 4 * P)
            self.k_next = int(math.ceil((start - t0) / P))
        k_first = self.k_next
        # rough count, then exact positions
        t0_now = float(np.interp(k_first * P, self.trk_c, self.trk_t0))
        k_last = int(math.floor((lim - t0_now - P / 2) / P))
        if k_last < k_first:
            self._trim()
            return np.zeros(0, np.float32), np.zeros(0, np.complex64)
        k = np.arange(k_first, k_last + 1)
        nI = k * P
        nI = nI + np.interp(nI, self.trk_c, self.trk_t0)
        nQ = nI + 0.5 * P
        ok = (nQ + 3 < z_end) & (nI - 2 >= self.z0)
        if not ok.all():
            n_ok = int(np.argmin(ok)) if not ok[-1] else ok.size
            k, nI, nQ = k[:n_ok], nI[:n_ok], nQ[:n_ok]
            # skip any symbols that fall before the buffer (only at start-up)
            good = nI - 2 >= self.z0
            k, nI, nQ = k[good], nI[good], nQ[good]
        if k.size == 0:
            self._trim()
            return np.zeros(0, np.float32), np.zeros(0, np.complex64)
        thI = np.interp(nI, self.trk_c, self.trk_th)
        zi = _cubic(self.z, nI - self.z0) * np.exp(-1j * thI).astype(np.complex64)
        if self.oqpsk:
            thQ = np.interp(nQ, self.trk_c, self.trk_th)
            zq = _cubic(self.z, nQ - self.z0) * np.exp(-1j * thQ).astype(np.complex64)
            sI = zi.real
            sQ = zq.imag
        else:
            sI = zi.real
            sQ = zi.imag
        soft = np.empty(2 * k.size, np.float32)
        soft[0::2] = sI
        soft[1::2] = sQ
        a = float(np.mean(np.abs(soft))) + 1e-12
        self.amp = a if self.amp is None else 0.8 * self.amp + 0.2 * a
        soft /= self.amp
        m2 = float(np.mean(soft.astype(np.float64) ** 2))
        m4 = float(np.mean(soft.astype(np.float64) ** 4))
        s = math.sqrt(max(0.0, (3 * m2 * m2 - m4) / 2))
        nn = max(m2 - s, 1e-6)
        snr = 10 * math.log10(max(s, 1e-6) / nn)
        self.snr_db = snr if self.snr_db is None else 0.7 * self.snr_db + 0.3 * snr
        self.k_next = int(k[-1]) + 1
        self._trim()
        sym = (soft[0::2] + 1j * soft[1::2]).astype(np.complex64)
        return soft, sym

    def _trim(self) -> None:
        if self.k_next is None:
            keep = self.z0 + self.z.size - 8 * self.P
        else:
            t0 = self.trk_t0[-1] if self.trk_t0.size else 0.0
            keep = self.k_next * self.P + t0 - 4 * self.P
        keep = min(keep, self.sb_next * self.Lb)
        cut = int(keep) - self.z0 - 4
        if cut > 0:
            self.z = self.z[cut:]
            self.z0 += cut


# --------------------------------------------------------------------------
# Test modulator (IQ for self-tests and the app's simulator)
# --------------------------------------------------------------------------
class PhyModulator:
    """Coded bits -> (O)QPSK IQ at fs, streaming.

    Bits map to +1 (0) / -1 (1); pairs go to I (first) and Q (second); OQPSK
    delays Q by half a symbol.  RRC alpha 0.5 at 8 samples/symbol, then rational
    resampling to fs.  Output power 1 (before noise); `push(bits)` returns IQ.
    """

    SPS = 8

    def __init__(self, fs: float, rate: float, oqpsk: bool):
        self.fs = float(fs)
        self.rate = float(rate)
        self.oqpsk = bool(oqpsk)
        self.h = rrc_taps(self.SPS, ALPHA, span=8).astype(np.float64)
        r = Fraction(int(round(self.fs)), int(round(self.SPS * self.rate)))
        self.U, self.Dn = r.numerator, r.denominator
        nt = 8 * max(self.U, self.Dn) + 1
        cutoff = min(1.0 / self.U, 1.0 / self.Dn) * 0.9
        self.hr = signal.firwin(nt, cutoff, window=("kaiser", 8.0)) * self.U
        self.hist_sym = np.zeros(0, np.complex128)   # tail of the 8-sps baseband (for the RRC)
        self.bb_hist = np.zeros(0, np.complex128)    # 8-sps samples kept for the resampler
        self.bb_base = 0                             # absolute index of bb_hist[0]
        self.bb_count = 0                            # 8-sps samples produced so far
        self.out_count = 0
        self._rrc_hist = np.zeros(self.h.size - 1, np.complex128)
        self._pend_q = np.zeros(self.SPS // 2, np.float64) if oqpsk else None
        self._carry = np.zeros(0, np.uint8)

    def push(self, bits: np.ndarray) -> np.ndarray:
        b = np.concatenate((self._carry, np.asarray(bits, np.uint8)))
        n = b.size // 2
        self._carry = b[2 * n:]
        if n == 0:
            return np.zeros(0, np.complex64)
        sym_i = 1.0 - 2.0 * b[0:2 * n:2]
        sym_q = 1.0 - 2.0 * b[1:2 * n:2]
        up_i = np.zeros(n * self.SPS)
        up_q = np.zeros(n * self.SPS)
        up_i[::self.SPS] = sym_i
        up_q[::self.SPS] = sym_q
        if self.oqpsk:                                   # delay Q by half a symbol
            half = self.SPS // 2
            q = np.concatenate((self._pend_q, up_q))
            self._pend_q = q[-half:].copy()
            up_q = q[:-half]
        bb = up_i + 1j * up_q
        xx = np.concatenate((self._rrc_hist, bb))
        self._rrc_hist = xx[-(self.h.size - 1):].copy()
        shaped = np.convolve(xx, self.h, mode="valid") / math.sqrt(2.0)
        return self._resample(shaped)

    def _resample(self, x: np.ndarray) -> np.ndarray:
        U, D, h = self.U, self.Dn, self.hr
        # absolute indices: input i (8 sps), output j; y[j] = sum_i x[i] h[j*D - i*U]
        allx = np.concatenate((self.bb_hist, x))
        base = self.bb_base
        i_end = self.bb_count + x.size                 # exclusive
        j_end = ((i_end - 1) * U) // D + 1             # outputs whose newest input is available
        j0 = self.out_count
        if j_end <= j0:
            self.bb_hist, self.bb_count = allx, i_end
            return np.zeros(0, np.complex64)
        # inputs needed: from (j0*D - (len(h)-1)) / U
        need = (j0 * D - (h.size - 1)) // U
        need = max(need, base)
        start = (need // D) * D                         # multiple of D so i*U/D is integral
        start = max(start, base) if base % D == 0 else need
        if start < base:
            start = base
        seg = allx[start - base:]
        y = signal.upfirdn(h, seg, U, D)
        # y[jj] corresponds to global j = jj + start*U/D (start*U divisible by D when start % D == 0)
        off = start * U / D
        if abs(off - round(off)) > 1e-9:
            # fall back: align by computing exact sub-sample (should not happen)
            raise RuntimeError("resampler misaligned")
        off = int(round(off))
        a = j0 - off
        b = j_end - off
        out = y[a:b]
        if out.size < b - a:
            out = np.concatenate((out, np.zeros(b - a - out.size)))
        self.out_count = j_end
        # keep enough history for the next call
        keep_from = (j_end * D - (h.size - 1)) // U - D
        keep_from = max(base, (keep_from // D) * D)
        self.bb_hist = allx[keep_from - base:]
        self.bb_base = keep_from
        self.bb_count = i_end
        return out.astype(np.complex64)
