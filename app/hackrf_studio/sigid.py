"""Signal identifier: what is this signal?  Receive only, never decodes payloads.

From a short IQ snippet (a few tens of ms to ~1 s) around a frequency,
`identify()` measures:

* occupied bandwidth (99 % of the power above the noise) and the -3 dB width,
  centre frequency, SNR and level;
* burstiness: the fraction of time the signal is on, number of bursts, burst
  length;
* a modulation class: Carrier, AM, FM, NFM, 2-FSK, 4-FSK, OOK, PSK (BPSK /
  QPSK / 8PSK), OFDM, LoRa chirp, Noise-like, with a score for each;
* symbol rate (baud) where it can be measured (FSK, OOK, PSK), the FFT size and
  guard interval of OFDM, and the spreading factor of LoRa chirps;

and then cross-checks the frequency against a table of well-known signals and
the app's frequency list (presets.json) to give ranked guesses, each with a
confidence (0-1) and a one-line reason.

These are measurements of the waveform's shape only: nothing is demodulated to
bits, and no payload is ever decoded or stored.

How the modulation is told apart (on the channel filtered to the signal and
decimated to ~3x its bandwidth, active samples only):

* Carrier: occupies a few FFT bins, constant envelope, steady frequency.
* OOK: many on/off bursts close together, steady frequency while on.
* LoRa: the instantaneous frequency ramps linearly over the whole bandwidth
  (chirps), wrapping around.
* 2/4-FSK: the instantaneous-frequency histogram has 2 or 4 clear clusters
  that hold most of the samples.
* PSK: the M-th power of the signal (M = 2, 4, 8) has a strong spectral line
  while M/2 does not, and the frequency stays near zero between transitions.
* AM: a strong carrier line plus a varying, unimodal envelope.
* OFDM: flat-topped spectrum, Rayleigh-like envelope, and usually a cyclic
  prefix correlation peak at the FFT size.
* FM / NFM: constant envelope, frequency spread continuously (not clustered);
  NFM below ~40 kHz occupied bandwidth.
* Noise-like: none of the above (flat, Gaussian, no cyclic prefix).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal as ssig

__all__ = ["identify", "KNOWN_SIGNALS", "MOD_CLASSES", "COMMON_BAUDS", "load_presets", "summary_line"]

MOD_CLASSES = ["Carrier", "AM", "FM", "NFM", "2-FSK", "4-FSK", "OOK", "PSK", "OFDM", "LoRa chirp", "Noise-like"]

COMMON_BAUDS = [50, 75, 110, 300, 512, 600, 1200, 1600, 2400, 3200, 4800, 6250, 9600, 10000, 19200, 38400,
                40000, 50000, 57600, 76800, 100000, 115200, 250000, 500000, 1000000, 2000000]

# Well-known signals: name, [(MHz lo, MHz hi)], modulation classes, occupied bandwidth (Hz lo, hi),
# baud (or None), bursty (True / False / None = either), note.
KNOWN_SIGNALS = [
    ("Broadcast FM radio", [(87.5, 108.0)], {"FM"}, (80e3, 300e3), None, False, "wideband FM station"),
    ("AM broadcast", [(0.53, 1.71)], {"AM"}, (3e3, 20e3), None, False, "AM station"),
    ("Aircraft voice (AM airband)", [(118.0, 137.0)], {"AM"}, (3e3, 12e3), None, None, "AM voice"),
    ("ACARS (aircraft data)", [(129.0, 137.0)], {"AM", "2-FSK"}, (3e3, 12e3), 2400, True, "AM-MSK 2400 baud bursts"),
    ("ADS-B / Mode S", [(1089.0, 1091.0)], {"OOK"}, (0.8e6, 4e6), 1000000, True, "1 Mbit/s pulse bursts"),
    ("AIS (ships)", [(161.95, 162.05)], {"2-FSK"}, (8e3, 20e3), 9600, True, "GMSK 9600 baud bursts"),
    ("APRS / packet radio", [(144.0, 148.0), (430.0, 450.0)], {"NFM"}, (6e3, 16e3), None, True, "AFSK on NFM"),
    ("NOAA Weather Radio", [(162.4, 162.55)], {"NFM"}, (6e3, 16e3), None, False, "continuous NFM voice"),
    ("Two-way radio (analog NFM voice)", [(136.0, 174.0), (400.0, 512.0), (25.0, 54.0), (216.0, 225.0)],
     {"NFM"}, (4e3, 16e3), None, None, "NFM voice"),
    ("FRS / GMRS walkie-talkie", [(462.55, 462.73), (467.55, 467.73)], {"NFM"}, (4e3, 20e3), None, None,
     "NFM voice"),
    ("P25 (digital two-way, C4FM)", [(136.0, 174.0), (380.0, 512.0), (764.0, 870.0)], {"4-FSK"}, (6e3, 14e3), 4800,
     None, "4-level FSK 4800 baud; control channels are continuous"),
    ("DMR / NXDN (digital two-way)", [(136.0, 174.0), (400.0, 512.0), (806.0, 870.0), (896.0, 941.0)], {"4-FSK"},
     (4e3, 14e3), 4800, True, "4-level FSK, TDMA bursts"),
    ("Railroad EOT/HOT telemetry", [(452.9, 452.95), (457.9, 457.95)], {"NFM", "2-FSK"}, (4e3, 16e3), 1200, True,
     "AFSK 1200 baud bursts"),
    ("Radiosonde (RS41 / LMS6)", [(400.0, 406.0)], {"2-FSK"}, (6e3, 25e3), 4800, False, "GFSK 4800 baud, steady"),
    ("Radiosonde (LMS6-1680 / MK2A)", [(1676.0, 1682.0)], {"2-FSK", "FM"}, (50e3, 200e3), 9600, False,
     "wide FSK, steady"),
    ("Pager (POCSAG / FLEX)", [(929.0, 932.0), (152.0, 159.0)], {"2-FSK", "4-FSK"}, (6e3, 25e3), None, True,
     "FSK 512-6400 baud (identified only; pagers are never decoded)"),
    ("ISM sensor / remote (OOK)", [(314.0, 316.0), (433.0, 435.0), (902.0, 928.0), (868.0, 869.0), (300.0, 320.0),
                                    (390.0, 392.0)], {"OOK"}, (5e3, 400e3), None, True,
     "on-off keyed bursts (weather sensor, key fob, doorbell, TPMS)"),
    ("ISM sensor / TPMS (FSK)", [(314.0, 316.0), (433.0, 435.0), (902.0, 928.0), (868.0, 869.0)], {"2-FSK"},
     (10e3, 300e3), None, True, "FSK bursts"),
    ("LoRa / Meshtastic / LoRaWAN", [(902.0, 928.0), (863.0, 870.0), (433.0, 435.0), (2400.0, 2483.5)],
     {"LoRa chirp"}, (60e3, 1.7e6), None, True, "chirp spread spectrum"),
    ("Z-Wave", [(908.0, 917.0), (868.0, 870.0)], {"2-FSK"}, (20e3, 200e3), 40000, True, "FSK 9.6/40/100 kbit/s"),
    ("Wi-Fi (OFDM)", [(2400.0, 2495.0), (5150.0, 5895.0), (5925.0, 7125.0)], {"OFDM"}, (14e6, 22e6), None, True,
     "802.11 OFDM, 20 MHz"),
    ("Wi-Fi 802.11b (DSSS)", [(2400.0, 2495.0)], {"PSK", "Noise-like"}, (10e6, 22e6), None, True,
     "DSSS/CCK, 22 MHz"),
    ("Bluetooth / BLE", [(2400.0, 2483.5)], {"2-FSK"}, (0.6e6, 2.5e6), 1000000, True, "GFSK 1-2 Mbit/s hops"),
    ("Zigbee / Thread (802.15.4)", [(2400.0, 2483.5), (902.0, 928.0)], {"PSK", "2-FSK"}, (1.5e6, 3e6), None, True,
     "O-QPSK 2 Mchip/s"),
    ("RC control link (FHSS)", [(2400.0, 2483.5), (902.0, 928.0), (863.0, 870.0)], {"2-FSK", "LoRa chirp"},
     (50e3, 1.2e6), None, True, "short hopping bursts"),
    ("Analog FPV / video transmitter", [(860.0, 1000.0), (1000.0, 1400.0), (2350.0, 2530.0), (3250.0, 3520.0),
                                         (5300.0, 5960.0)], {"FM"}, (3e6, 22e6), None, False,
     "wide steady FM video"),
    ("Digital video link (DJI, Walksnail...)", [(2400.0, 2483.5), (5150.0, 5895.0)], {"OFDM"}, (8e6, 45e6), None,
     False, "steady OFDM; encrypted, shown only"),
    ("LTE / 5G cellular", [(600.0, 960.0), (1695.0, 2200.0), (2300.0, 2400.0), (2496.0, 2690.0), (3300.0, 4200.0)],
     {"OFDM"}, (1.4e6, 100e6), None, False, "continuous OFDM downlink"),
    ("ATSC digital TV", [(54.0, 88.0), (174.0, 216.0), (470.0, 608.0)], {"Noise-like", "OFDM", "PSK"},
     (5e6, 6.2e6), None, False, "8VSB 6 MHz with pilot"),
    ("Meteor-M LRPT (weather satellite)", [(137.0, 138.0)], {"PSK"}, (80e3, 200e3), 72000, False, "QPSK 72 ksym/s"),
    ("NOAA APT (weather satellite)", [(137.0, 138.0)], {"FM"}, (25e3, 60e3), None, False, "FM 2400 Hz subcarrier"),
    ("Morse / CW", [(1.8, 30.0), (50.0, 54.0), (144.0, 148.0), (108.0, 118.0)], {"OOK", "Carrier"}, (0, 1e3),
     None, None, "keyed carrier"),
    ("CB radio", [(26.96, 27.41)], {"AM", "NFM"}, (3e3, 12e3), None, None, "AM voice"),
    ("Beacon / unmodulated carrier", [], {"Carrier"}, (0, 2e3), None, False, "steady carrier"),
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _db(v) -> float:
    return 10.0 * math.log10(max(float(v), 1e-30))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start, end)] of True runs."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return list(zip(s.tolist(), e.tolist()))


def _bridge(mask: np.ndarray, gap: int) -> np.ndarray:
    """Fill False gaps of at most `gap` between True runs."""
    out = mask.copy()
    r = _runs(mask)
    for (s0, e0), (s1, _e1) in zip(r[:-1], r[1:]):
        if s1 - e0 <= gap:
            out[e0:s1] = True
    return out


def _snap_baud(b: float | None, tol: float = 0.04) -> float | None:
    if b is None or not np.isfinite(b) or b <= 0:
        return None
    best = min(COMMON_BAUDS, key=lambda c: abs(c - b) / c)
    if abs(best - b) / best <= tol:
        return float(best)
    return float(round(b, 1 if b < 100 else 0))


def _line_strength(z: np.ndarray, nfft: int = 1 << 15) -> tuple[float, float]:
    """(~fraction of the power in the strongest spectral line, 0..1; its frequency as a
    fraction of the sample rate)."""
    n = min(z.size, nfft)
    if n < 64:
        return 0.0, 0.0
    s = np.abs(np.fft.fft(z[:n] * np.hanning(n))) ** 2
    k = int(np.argmax(s))
    tot = float(np.sum(s)) + 1e-30
    f = (k if k < n // 2 else k - n) / n
    # a pure tone puts 2/3 of a Hann-windowed spectrum's power into its peak bin
    return float(min(1.0, 1.5 * s[k] / tot)), f


def _spectral_peak_rate(t: np.ndarray, fs: float, lo: float, hi: float) -> float | None:
    """Strongest spectral line of a real sequence between lo and hi Hz."""
    n = t.size
    if n < 64:
        return None
    x = t - t.mean()
    nf = 1 << int(math.ceil(math.log2(n)))
    s = np.abs(np.fft.rfft(x * np.hanning(n), nf)) ** 2
    f = np.fft.rfftfreq(nf, 1 / fs)
    sel = (f >= lo) & (f <= hi)
    if not sel.any():
        return None
    idx = np.flatnonzero(sel)
    k = idx[int(np.argmax(s[idx]))]
    med = float(np.median(s[idx])) + 1e-30
    if s[k] / med < 8.0:
        return None
    # parabolic refinement
    if 0 < k < s.size - 1:
        a, b, c = math.log(s[k - 1] + 1e-30), math.log(s[k] + 1e-30), math.log(s[k + 1] + 1e-30)
        den = a - 2 * b + c
        dk = 0.5 * (a - c) / den if den != 0 else 0.0
        return float((k + max(-0.5, min(0.5, dk))) * fs / nf)
    return float(f[k])


def _clusters(v: np.ndarray, nbins: int = 80) -> list[tuple[float, float]]:
    """Clusters of a 1-D distribution: [(centre, mass fraction)], largest mass first."""
    if v.size < 50:
        return []
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi - lo <= 0:
        return [(float(lo), 1.0)]
    h, edges = np.histogram(v, bins=nbins, range=(lo, hi))
    h = np.convolve(h.astype(float), np.ones(3) / 3, mode="same")
    ctr = 0.5 * (edges[1:] + edges[:-1])
    peaks, _ = ssig.find_peaks(np.concatenate(([0.0], h, [0.0])), prominence=0.12 * h.max(), distance=nbins // 12)
    peaks = peaks - 1
    if peaks.size == 0:
        return []
    # mass: samples nearest to each peak, within half the distance to the neighbour peaks
    pc = ctr[peaks]
    bounds = np.concatenate(([lo - 1], 0.5 * (pc[1:] + pc[:-1]), [hi + 1]))
    tot = float(v.size)
    out = []
    for i, c in enumerate(pc):
        m = np.count_nonzero((v >= bounds[i]) & (v < bounds[i + 1])) / tot
        out.append((float(c), float(m)))
    return out


def _refine_baud(sym: np.ndarray, fs: float, guess: float | None) -> float | None:
    """Symbol rate from the run lengths of a sliced symbol stream: the period T that
    best explains every run as a whole number of symbols (starting from `guess`, or
    from the short runs)."""
    d = np.flatnonzero(np.diff(sym) != 0)
    if d.size < 8:
        return guess
    r = np.diff(d).astype(np.float64)[1:-1] if d.size > 10 else np.diff(d).astype(np.float64)
    r = r[r >= 2]
    if r.size < 5:
        return guess
    cands = []
    if guess:
        cands.append(fs / guess)
    short = np.percentile(r, 10)
    cands += [float(np.median(r[r < 1.5 * short]))] if np.any(r < 1.5 * short) else []
    # every run is a whole number of symbols for T and for T/2, T/3...: take the longest
    # period that explains the runs well
    fits = []
    for T0 in cands:
        for T in (T0 / 2, T0, T0 * 2, T0 * 3):
            if T < 2:
                continue
            for _ in range(4):
                k = np.maximum(1, np.round(r / T))
                T = float(np.sum(r) / np.sum(k))
            k = np.maximum(1, np.round(r / T))
            err = float(np.mean(np.abs(r - k * T)) / T)
            fits.append((T, err))
    ok = [T for T, e in fits if e < 0.12]
    if not ok:
        return guess
    return fs / max(ok)


# ---------------------------------------------------------------------------
# presets (frequency list) cross-check
# ---------------------------------------------------------------------------
_PRESETS_CACHE: list | None = None


def load_presets() -> list:
    """The app's built-in frequency list as catalog.Preset objects (cached)."""
    global _PRESETS_CACHE
    if _PRESETS_CACHE is None:
        try:
            from . import catalog
            _PRESETS_CACHE = [p for _c, _n, ps in catalog.load_builtin() for p in ps]
        except Exception:
            _PRESETS_CACHE = []
    return _PRESETS_CACHE


_PRESET_MODE_TO_MOD = {"WFM": {"FM"}, "NFM": {"NFM", "2-FSK", "4-FSK"}, "AM": {"AM", "OOK", "Carrier"},
                       "USB": {"Carrier", "AM", "OOK"}, "LSB": {"Carrier", "AM", "OOK"}, "CW": {"OOK", "Carrier"},
                       "ADSB": {"OOK"}, "AIS": {"2-FSK"}, "FPV": {"FM"}, "RID": {"OFDM", "2-FSK"},
                       "VIEW": {"OFDM", "Noise-like", "PSK"}}


def _nearby_presets(presets: list, hz: float, bw: float) -> list:
    tol = max(bw / 2.0, 12.5e3)
    out = []
    for p in presets:
        try:
            if p.is_range:
                if p.freq - tol <= hz <= p.to + tol:
                    out.append((abs(hz - (p.freq + p.to) / 2) / max(1.0, p.to - p.freq) * tol, p))
            else:
                pbw = float(p.bw or (p.rate or 0) * 0.8 or 0)
                d = abs(p.freq - hz)
                if d <= max(tol, pbw / 2):
                    out.append((d, p))
        except Exception:
            continue
    out.sort(key=lambda t: t[0])
    return [p for _d, p in out[:5]]


# ---------------------------------------------------------------------------
# the identifier
# ---------------------------------------------------------------------------
def identify(iq, fs: float, center: float = 0.0, freq: float | None = None, search_hz: float | None = None,
             presets: list | None = None, max_samples: int = 1 << 21, notch_hz: float | None = None,
             overloaded: bool = False, library=None) -> dict:
    """Measure and classify the signal near `freq` (absolute Hz; None = the strongest
    signal in the snippet).  iq: complex samples at `fs`, tuned to `center`.
    search_hz: how far from `freq` the signal may be (default: 5 % of fs, at least 50 kHz).
    presets: catalog.Preset list to cross-check (None = the built-in list, [] = none).
    notch_hz: the receiver's own centre (absolute Hz): its DC spike is never taken for a signal
    unless the asked-for frequency is right on it.  overloaded: the receiver reported clipping
    (the guesses are marked less sure and the note says to lower the gain).
    library: siglib.Library of the user's saved signals ("My signals"); a close match goes to the
    top of the guesses as "Looks like your saved signal 'NAME'"."""
    x = np.asarray(iq, np.complex64)[:max_samples]
    fs = float(fs)
    res = {"freq": float(freq if freq is not None else center), "center": float(center), "fs": fs,
           "bandwidth_hz": 0.0, "bw_3db_hz": 0.0, "snr_db": 0.0, "level_dbfs": -200.0, "modulation": "Noise-like",
           "detail": "", "scores": {}, "baud": None, "duty": 0.0, "bursts": 0, "burst_ms": None, "bursty": False,
           "candidates": [], "allocation": "", "presets": [], "features": {}, "notes": []}
    if x.size < 1024:
        res["notes"].append("snippet too short")
        return res
    x = x - x.mean() * 0          # keep DC: a carrier at the centre is a signal
    # ---- 1. spectrum, noise floor, the signal's extent -------------------------------------
    nfft = int(min(8192, 1 << int(math.log2(max(256, x.size // 8)))))
    f, p = ssig.welch(x, fs=fs, window="blackmanharris", nperseg=nfft, noverlap=nfft // 2,
                      return_onesided=False, scaling="density", detrend=False)
    f = np.fft.fftshift(f)
    p = np.fft.fftshift(p).astype(np.float64)
    df = fs / nfft
    usable = np.abs(f) < 0.48 * fs
    # noise floor: a low percentile, so a signal filling most of the snippet (Wi-Fi at 20 Msps) is not taken for noise
    floor = float(np.percentile(np.convolve(p, np.ones(5) / 5, mode="same")[usable], 4))
    want = 0.0 if freq is None else float(freq) - center
    if search_hz is None:
        search_hz = 0.45 * fs if freq is None else max(50e3, 0.05 * fs)
    win = usable & (np.abs(f - want) <= search_hz)
    if not win.any():
        res["notes"].append("frequency outside the snippet")
        return res
    sm = np.convolve(p, np.ones(5) / 5, mode="same")
    if notch_hz is not None:
        # the HackRF's own LO leak at its centre: a narrow spike that is not a signal
        off = float(notch_hz) - center
        dc = np.abs(f - off) <= max(3 * df, 4e3)
        if dc.any() and not (freq is not None and abs(want - off) <= max(3 * df, 4e3)):
            fill = float(np.median(sm[usable & ~dc])) if np.any(usable & ~dc) else floor
            p = p.copy()
            p[dc] = min(fill, floor * 1.5)
            sm = np.convolve(p, np.ones(5) / 5, mode="same")
            win = win & ~dc
            if not win.any():
                res["notes"].append("only the receiver's own centre spike is there")
                return res
    idx = np.flatnonzero(win)
    k0 = int(idx[np.argmax(sm[idx])])
    if freq is not None:
        # prefer the signal that covers the tuned frequency over a stronger neighbour
        kw = int(np.argmin(np.abs(f - want)))
        if usable[kw] and _db(sm[kw] / floor) >= 6.0:
            a_, b_ = kw, kw
            while a_ > 0 and win[a_ - 1] and _db(sm[a_ - 1] / floor) >= 6.0:
                a_ -= 1
            while b_ < sm.size - 1 and win[b_ + 1] and _db(sm[b_ + 1] / floor) >= 6.0:
                b_ += 1
            k0 = int(a_ + np.argmax(sm[a_:b_ + 1]))
        elif abs(f[k0] - want) > max(2 * df, 2e3):
            res["notes"].append(f"nothing right on the tuned frequency: this is the strongest signal nearby, "
                                f"{(f[k0] - want) / 1e3:+.1f} kHz away")
    peak = float(sm[k0])
    snr_peak = _db(peak / floor)
    if snr_peak < 6.0:
        res["notes"].append("no signal stands out of the noise")
        res["snr_db"] = round(snr_peak, 1)
        res["candidates"] = [{"name": "Nothing / noise", "confidence": 0.9,
                              "reason": f"no signal above the noise near {res['freq'] / 1e6:.4f} MHz"}]
        return res
    thr = floor * 10 ** (min(6.0, max(3.0, snr_peak / 3)) / 10)
    mask = (sm > thr) & usable
    runs = _runs(mask)
    # the run holding the peak, plus neighbours separated by gaps narrower than the growing region
    cur = next(((s, e) for s, e in runs if s <= k0 < e), (k0, k0 + 1))
    changed = True
    while changed:
        changed = False
        width = cur[1] - cur[0]
        for s, e in runs:
            if e <= cur[0] and cur[0] - e <= max(4, width) and (e - s) >= 1:
                cur, changed = (s, cur[1]), True
                break
            if s >= cur[1] and s - cur[1] <= max(4, width) and (e - s) >= 1:
                cur, changed = (cur[0], e), True
                break
    lo_i, hi_i = cur
    excess = np.clip(p[lo_i:hi_i] - floor, 0, None)
    tot = float(excess.sum())
    if tot <= 0:
        excess = p[lo_i:hi_i]
        tot = float(excess.sum())
    cs = np.cumsum(excess) / tot
    a = int(np.searchsorted(cs, 0.005))
    b = int(np.searchsorted(cs, 0.995))
    bw99 = max(df, (b - a + 1) * df)
    fc = float(np.sum(f[lo_i:hi_i] * excess) / tot)
    # -3 dB width around the peak
    pk = int(lo_i + np.argmax(p[lo_i:hi_i]))
    half = p[pk] / 2
    l3 = pk
    while l3 > lo_i and p[l3 - 1] >= half:
        l3 -= 1
    h3 = pk
    while h3 < hi_i - 1 and p[h3 + 1] >= half:
        h3 += 1
    bw3 = (h3 - l3 + 1) * df
    sig_pow = float(np.sum(p[lo_i:hi_i] - floor).clip(min=0) * df) if hi_i > lo_i else 0.0
    noise_in_bw = floor * bw99
    snr = _db(max(sig_pow, 1e-30) / max(noise_in_bw, 1e-30))
    res.update(freq=center + fc, bandwidth_hz=float(bw99), bw_3db_hz=float(bw3), snr_db=round(snr, 1),
               level_dbfs=round(_db(sig_pow + noise_in_bw), 1))
    # flatness of the spectrum across its middle (OFDM: flat top)
    w = hi_i - lo_i
    core = p[lo_i + int(0.2 * w): hi_i - int(0.2 * w)] if w >= 10 else p[lo_i:hi_i]
    flat_db = float(np.std(10 * np.log10(core + 1e-30))) if core.size >= 3 else 99.0
    narrow_bins = w <= 4 or bw99 <= 8 * df          # Blackman-Harris main lobe is ~8 bins wide

    # ---- 2. channel: shift to 0 Hz, brick-wall filter, decimate -----------------------------
    half_bw = max(3 * df, 0.6 * bw99)
    n = x.size
    X = np.fft.fft(x * np.exp(-2j * np.pi * fc / fs * np.arange(n)).astype(np.complex64))
    ff = np.fft.fftfreq(n, 1 / fs)
    X[np.abs(ff) > half_bw] = 0
    y_full = np.fft.ifft(X).astype(np.complex64)
    D = max(1, int(fs // max(4.0 * half_bw, 8 * df)))
    D = min(D, max(1, n // 4096))
    y = y_full[::D]
    fs_ch = fs / D
    noise_ch = floor * 2 * half_bw          # noise power per sample in the channel

    # ---- 3. on/off ---------------------------------------------------------------------------
    fr = int(max(4, min(round(4 * fs_ch / max(bw99, 1.0)), y.size // 200)))
    nfr = y.size // fr
    pw = (np.abs(y[:nfr * fr]) ** 2).reshape(nfr, fr).mean(axis=1)
    on_thr = max(noise_ch * 10 ** (6 / 10), float(pw.max()) * 10 ** (-30 / 10))
    on = pw > on_thr
    duty = float(on.mean())
    on_b = _bridge(on, 1)
    bursts = _runs(on_b)
    nb = len(bursts)
    burst_ms = float(np.mean([(e - s) * fr / fs_ch * 1e3 for s, e in bursts])) if bursts else None
    bursty = duty < 0.85 and nb >= 1
    res.update(duty=round(duty, 3), bursts=nb, burst_ms=None if burst_ms is None else round(burst_ms, 3),
               bursty=bool(bursty))
    act = np.repeat(on, fr)
    ya = y[:nfr * fr][act]
    if ya.size < 256:
        ya = y
    ya = ya[: 1 << 19]

    # ---- 4. features -----------------------------------------------------------------------
    amp = np.abs(ya)
    mamp = float(amp.mean()) + 1e-12
    cv = float(amp.std() / mamp)
    good = amp > 0.3 * np.median(amp)
    inst = np.angle(ya[1:] * np.conj(ya[:-1])) * fs_ch / (2 * np.pi)
    gi = good[1:] & good[:-1]
    L = max(1, int(round(fs_ch / max(bw99, 1.0))))
    inst_s = np.convolve(inst, np.ones(L) / L, mode="same") if L > 1 else inst
    fv = inst_s[gi] if gi.sum() > 100 else inst_s
    f_std = float(np.std(fv))
    lines = {}
    for M in (1, 2, 4, 8):
        z = ya / (amp + 1e-12)
        lines[M] = _line_strength(z ** M)
    # cyclic prefix (OFDM): autocorrelation peak at the FFT length
    cp_lag, cp_peak = None, 0.0
    if bw99 > 50e3 and ya.size >= 4096:
        m = min(ya.size, 1 << 17)
        Y = np.fft.fft(ya[:m], 2 * m)
        r = np.fft.ifft(np.abs(Y) ** 2)[:m]
        r = np.abs(r) / (abs(r[0]) + 1e-30)
        lag0 = max(8, int(4 * fs_ch / bw99))
        lag1 = min(m // 4, 4096)
        if lag1 > lag0 + 8:
            seg = r[lag0:lag1]
            k = int(np.argmax(seg))
            med = float(np.median(seg)) + 1e-9
            if seg[k] > 0.05 and seg[k] > 6 * med:
                cp_lag, cp_peak = lag0 + k, float(seg[k])
    clusters = _clusters(fv)
    sig_cl = [c for c in clusters if c[1] >= 0.08]
    # chirp: steady slope of the smoothed instantaneous frequency
    chirp, slope = False, 0.0
    if bw99 > 5e3 and fv.size > 1000:
        Lc = max(L * 4, 4)
        fc_s = np.convolve(inst, np.ones(Lc) / Lc, mode="valid")
        d = np.diff(fc_s) * fs_ch
        lim = 0.25 * bw99 * fs_ch / Lc * 4
        dd = d[np.abs(d) < lim]
        if dd.size > 500:
            pos = dd[dd > 0]
            neg = dd[dd < 0]
            for grp in (pos, neg):
                if grp.size < 0.5 * dd.size:
                    continue
                med = float(np.median(grp))
                near = np.count_nonzero(np.abs(dd - med) < 0.35 * abs(med)) / dd.size
                rng = float(np.percentile(fc_s, 98) - np.percentile(fc_s, 2))
                if near > 0.55 and rng > 0.6 * bw99 and abs(med) > bw99 ** 2 / 2 ** 13.5:
                    chirp, slope = True, med
    # OOK: a train of on/off pulses (gaps short compared with the whole message)
    ook = False
    if nb >= 4:
        gaps = [s1 - e0 for (_s0, e0), (s1, _e1) in zip(bursts[:-1], bursts[1:])]
        lens = [e - s for s, e in bursts]
        span = bursts[-1][1] - bursts[0][0]
        if gaps and np.median(gaps) <= 8 * np.median(lens) + 4 and sum(lens) > 0.1 * span:
            ook = True
    # ... or on/off keying inside each burst (pulse-position / pulse-width bursts like ADS-B)
    env_k = max(1, int(round(fs_ch / max(bw99, 1.0))))
    env_all = np.abs(y[:nfr * fr])
    if env_k > 1:
        env_all = np.convolve(env_all, np.ones(env_k) / env_k, mode="same")
    span = np.repeat(_bridge(on, 8), fr)
    ins = env_all[span]
    low_frac = mid_frac = 0.0
    if ins.size > 64:
        top = float(np.percentile(ins, 90))
        low_frac = float(np.mean(ins < 0.3 * top))
        mid_frac = float(np.mean((ins > 0.4 * top) & (ins < 0.7 * top)))
        if low_frac > 0.2 and mid_frac < 0.2 and top > 3 * math.sqrt(noise_ch):
            ook = True
    res["features"] = {"ook_low_frac": round(low_frac, 2), "ook_mid_frac": round(mid_frac, 2),
                       "envelope_cv": round(cv, 3), "freq_std_hz": round(f_std, 1),
                       "flatness_db": round(flat_db, 2), "line_m1": round(lines[1][0], 1),
                       "line_m2": round(lines[2][0], 1), "line_m4": round(lines[4][0], 1),
                       "line_m8": round(lines[8][0], 1), "clusters": [(round(c, 1), round(m, 2)) for c, m in sig_cl],
                       "cp_lag": cp_lag, "cp_peak": round(cp_peak, 3), "chirp_slope_hz_s": round(slope, 1),
                       "fs_channel": fs_ch, "filter_half_bw": half_bw}

    # ---- 5. classify ----------------------------------------------------------------------
    sc = dict.fromkeys(MOD_CLASSES, 0.0)
    l1, l2, l4, l8 = lines[1][0], lines[2][0], lines[4][0], lines[8][0]
    detail = ""
    if narrow_bins and cv < 0.35 and not ook:
        sc["Carrier"] = 0.9
        detail = "unmodulated carrier"
    if ook:
        sc["OOK"] = 0.85
    if chirp:
        sc["LoRa chirp"] = 0.9
    gfsk = False
    if len(sig_cl) in (2, 3, 4) and not chirp and not ook:
        cs_ = sorted(c for c, _ in sig_cl)
        spread = cs_[-1] - cs_[0]
        # sharp clusters: most samples close to a level (a sine-modulated FM piles up at its
        # extremes too, but with long tails between them)
        tight = float(np.mean(np.min(np.abs(fv[:, None] - np.array(cs_)[None, :]), axis=1) < 0.12 * spread)) \
            if spread > 0 else 0.0
        res["features"]["tight_mass"] = round(tight, 2)
        if spread > 0.1 * bw99 and tight > 0.55:
            inner = None
            if len(cs_) == 4:
                inner = (cs_[2] - cs_[1]) / spread
            elif len(cs_) == 3:
                inner = min(cs_[1] - cs_[0], cs_[2] - cs_[1]) / spread
            if len(cs_) == 2 or (inner is not None and inner > 0.45 and len(cs_) == 4):
                # 2-FSK; Gaussian filtering (GFSK/GMSK) adds inner bumps from alternating bits
                gfsk = len(cs_) > 2
                sc["2-FSK"] = 0.6 + 0.35 * min(1.0, (tight - 0.55) / 0.3)
            elif len(cs_) == 4:
                sc["4-FSK"] = 0.6 + 0.35 * min(1.0, (tight - 0.55) / 0.3)
            else:
                sc["4-FSK"] = 0.3         # 3 levels: 4-FSK missing one, or tone-modulated FM
    if not narrow_bins and not ook and not chirp:
        if l1 > 0.3 and cv > 0.06 and cv < 0.9:
            sc["AM"] = 0.55 + 0.4 * min(1.0, l1)
        for M, lv, prev, name in ((2, l2, l1, "BPSK"), (4, l4, l2, "QPSK"), (8, l8, l4, "8PSK")):
            if lv > 0.15 and prev < 0.5 * lv and abs(lines[M][1]) * fs_ch < 0.1 * bw99 + 2 * df * M:
                s = 0.5 + 0.45 * min(1.0, lv / 0.5)
                if s > sc["PSK"]:
                    sc["PSK"], detail = s, name
                break
        rayleigh = abs(cv - 0.523) < 0.15
        if bw99 > 100e3 and flat_db < 3.0 and rayleigh:
            sc["OFDM"] = 0.85 if cp_lag else 0.45
            sc["Noise-like"] = 0.15 if cp_lag else 0.5
        # FM: constant envelope, frequency spread continuously (a low-index FM keeps a strong
        # carrier line, so l1 is not used: the envelope tells it from AM)
        if cv < 0.25 and f_std > 0.05 * bw99 and max(sc.values()) < 0.6:
            key = "NFM" if bw99 < 40e3 else "FM"
            sc[key] = 0.6 + 0.3 * min(1.0, (0.25 - cv) / 0.15)
    if max(sc.values()) <= 0.0:
        sc["Noise-like"] = 0.4
    if sc["OFDM"] and cp_lag:
        tu = cp_lag / fs_ch
        detail = f"symbol {tu * 1e6:.1f} µs, ~{bw99 * tu:.0f} subcarriers"
    mod = max(sc, key=sc.get)
    if mod == "FM" and bw99 > 3e6:
        detail = "very wide FM (analog video?)"
    if mod in ("2-FSK", "4-FSK") and sig_cl:
        cs_ = sorted(c for c, _ in sig_cl)
        detail = ("GFSK/GMSK, " if gfsk and mod == "2-FSK" else "") + \
            f"deviation ±{(cs_[-1] - cs_[0]) / 2 / 1e3:.1f} kHz"
    if mod == "LoRa chirp" and slope:
        sf_est = int(round(math.log2(max(2.0, bw99 ** 2 / abs(slope)))))
        detail = f"SF≈{sf_est}, {'up' if slope > 0 else 'down'}-chirps"
        res["features"]["lora_sf"] = sf_est

    # ---- 6. symbol rate ------------------------------------------------------------------------
    baud = None
    if mod in ("2-FSK", "4-FSK") and sig_cl:
        cs_ = np.array(sorted(c for c, _ in sig_cl))
        # sliced at the middle: every level change crosses it at a symbol boundary
        sym = (inst_s > 0.5 * (cs_[0] + cs_[-1])).astype(np.int8)
        t = (np.diff(sym) != 0).astype(np.float32)
        baud = _spectral_peak_rate(t, fs_ch, fs_ch / max(t.size, 1) * 20, fs_ch / 2.2)
        baud = _refine_baud(sym, fs_ch, baud)
    elif mod == "OOK":
        env = np.abs(y)
        k = max(1, fr // 4)
        env = np.convolve(env, np.ones(k) / k, mode="same")
        hi_lvl = float(np.median(env[env > math.sqrt(on_thr)])) if np.any(env > math.sqrt(on_thr)) else 0.0
        if hi_lvl > 0:
            sl = env > 0.5 * hi_lvl
            baud = _refine_baud(sl.astype(np.int8), fs_ch, None)
    elif mod == "PSK":
        env = (np.abs(ya) ** 2).astype(np.float64)
        baud = _spectral_peak_rate(env, fs_ch, 0.1 * bw99, 1.2 * bw99)
    if baud is not None:
        baud = _snap_baud(baud)
    res.update(modulation=mod, detail=detail, scores={k: round(v, 2) for k, v in sc.items() if v > 0},
               baud=baud)

    # ---- 7. what it probably is -----------------------------------------------------------------
    hz = res["freq"]
    if presets is None:
        presets = load_presets()
    try:
        from .survey import band_name
        res["allocation"] = band_name(hz) if hz > 0 else ""
    except Exception:
        res["allocation"] = ""
    near = _nearby_presets(presets, hz, bw99) if hz > 0 else []
    res["presets"] = [p.name for p in near]
    res["candidates"] = _rank(res, near, sc, library)
    # real-world caveats: weak or clipped signals make every measurement shakier
    scale = 1.0
    if res["snr_db"] < 12:
        res["notes"].append(f"weak signal ({res['snr_db']:.0f} dB above the noise): the guesses are less sure; "
                            "a better antenna or more gain helps")
        scale *= 0.8
    if overloaded:
        res["notes"].append("the receiver was overloaded (clipping): lower the gain, then identify again; "
                            "overload adds false signals and smears the real ones")
        scale *= 0.75
    if scale < 1.0:
        for c in res["candidates"]:
            c["confidence"] = round(max(0.02, c["confidence"] * scale), 2)
    return res


def _rank(res: dict, near: list, sc: dict, library=None) -> list[dict]:
    hz = res["freq"]
    mhz = hz / 1e6
    mod = res["modulation"]
    bw = res["bandwidth_hz"]
    baud = res["baud"]
    known_freq = hz > 0
    best_mod_score = max(sc.values()) or 1.0
    out = []
    for name, ranges, mods, (bwlo, bwhi), kb, kbursty, note in KNOWN_SIGNALS:
        in_f = any(lo <= mhz <= hi for lo, hi in ranges)
        if known_freq and ranges and not in_f:
            continue
        mod_s = max((sc.get(m, 0.0) for m in mods), default=0.0) / best_mod_score
        if mod_s < 0.3:
            continue
        bw_ok = bwlo * 0.7 <= bw <= bwhi * 1.3
        why = []
        s = 0.45 * mod_s
        why.append(f"{mod} {res['detail']}".strip() if mod in mods else f"could be {'/'.join(sorted(mods))}")
        if known_freq and ranges:
            s += 0.25
            why.append(f"in its band ({mhz:.4f} MHz)")
        elif not ranges:
            s += 0.1
        if bw_ok:
            s += 0.15
            why.append(f"{bw / 1e3:.1f} kHz wide")
        else:
            s -= 0.1
        if kb is not None and baud is not None:
            if abs(baud - kb) / kb < 0.06:
                s += 0.1
                why.append(f"{baud:g} baud")
            else:
                s -= 0.05
        if kbursty is not None:
            s += 0.05 if kbursty == res["bursty"] else -0.05
        out.append({"name": name, "confidence": round(max(0.02, min(0.98, s)), 2),
                    "reason": "; ".join(why) + f" ({note})"})
    for p in near:
        if p.is_range and p.name.startswith("Find "):   # an instruction for the scanner, not a signal's name
            continue
        mods = _PRESET_MODE_TO_MOD.get(p.mode, set())
        mod_s = max((sc.get(m, 0.0) for m in mods), default=0.0) / best_mod_score
        s = 0.3 + 0.35 * mod_s + (0.1 if not p.is_range else 0.0)
        why = f"frequency list: {p.name} ({p.mode})" + (f", matches {mod}" if mod_s >= 0.6 else
                                                        f", but it looks like {mod}")
        out.append({"name": p.name, "confidence": round(min(0.95, s), 2), "reason": why})
    if not out or max(c["confidence"] for c in out) < 0.4:
        what = f"Unknown {mod} signal"
        out.append({"name": what, "confidence": 0.3,
                    "reason": f"{mod}, {bw / 1e3:.1f} kHz wide, " + ("bursts" if res["bursty"] else "steady")
                    + (f", {res['allocation']}" if res["allocation"] else "")})
    # merge duplicates, best first
    seen = {}
    for c in sorted(out, key=lambda c: -c["confidence"]):
        seen.setdefault(c["name"], c)
    ranked = list(seen.values())[:8]
    if library is not None:
        try:                                        # the user's own saved signals ("My signals") first
            ranked = library.promote(res, ranked)
        except Exception:  # noqa: BLE001 - a broken library never stops the identifier
            pass
    return ranked


def summary_line(res: dict) -> str:
    """One line for a status bar or a log."""
    bw = res.get("bandwidth_hz", 0.0)
    bws = f"{bw / 1e6:.2f} MHz" if bw >= 1e6 else f"{bw / 1e3:.1f} kHz"
    parts = [f"{res.get('freq', 0) / 1e6:.4f} MHz", res.get("modulation", "?")]
    if res.get("detail"):
        parts.append(res["detail"])
    parts.append(bws)
    if res.get("baud"):
        parts.append(f"{res['baud']:g} Bd")
    parts.append("bursts" if res.get("bursty") else "steady")
    c = res.get("candidates") or []
    if c and "closeness" in c[0]:
        parts.append(f"→ {c[0]['name']} ({c[0]['closeness']:.0%} close)")
    elif c:
        parts.append(f"→ {c[0]['name']} ({c[0]['confidence']:.0%})")
    return ", ".join(parts)
