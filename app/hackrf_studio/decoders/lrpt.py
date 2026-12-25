"""Meteor-M LRPT weather-satellite picture receiver (and a test modulator).

Meteor-M2-x LRPT on 137.1 / 137.9 MHz, parameters from SatDump's pipeline
definitions (resources/pipelines/Meteor-M.json):

    mode   symbols   modulation  diff (NRZ-M)  interleaved   SatDump pipeline
    72k    72 ksym/s  OQPSK       yes           no            meteor_m2-x_lrpt
    80k    80 ksym/s  OQPSK       yes           yes           meteor_m2-x_lrpt_80k
    (old)  72 ksym/s  QPSK        no            no            meteor_m2_lrpt (Meteor-M2)

All use root-raised-cosine pulses with alpha 0.5, the CCSDS K=7 r=1/2
convolutional code, ASM 0x1ACFFC1D, the CCSDS randomiser and RS(255,223) x4.
Every combination of 72k/80k, QPSK/OQPSK, diff on/off is accepted; "auto"
works them out.

Signal chain (one block of IQ from the HackRF, ~fs/30 samples):

1. Radio thread, `process()`: phase-continuous mix of the carrier (offset_hz)
   to 0 Hz and polyphase FIR decimation to ~333 kHz; the block is queued.
2. Worker thread (or inline with threaded=False), in ~0.1 s batches:
   a. Acquisition (lrpt_demod.acquire): cyclostationary lines of an FFT block
      give QPSK/OQPSK, 72k/80k and the carrier offset.  Noise gives no lines.
   b. Demodulation (lrpt_demod.PskDemod): RRC matched filter, feed-forward
      symbol timing and carrier phase from sub-block sums of z^2 (OQPSK) or
      |z|^2 and z^4 (QPSK), smoothed and unwrapped, frequency tracked from the
      phase slope; cubic interpolation at the symbol instants -> soft bits.
   c. 80k: the 8-bit marker every 80 bits is found by folding the soft stream
      modulo 80; the 72 bits after each marker go into the convolutional
      deinterleaver (36 branches x 2048 x 36 bits, ~18 s delay; lrpt_fec).
   d. Viterbi (lrpt_fec): the remaining ambiguities (bit-pair alignment, I/Q
      swap, sign of one rail - i.e. carrier phase and OQPSK half-symbol
      ambiguity) are tried on a short window; the hypothesis whose re-encoded
      output agrees best with the input is kept while the agreement stays good.
      The decoder runs many overlapping blocks side by side in numpy.
   e. NRZ-M decoding if the mode is differential (auto: both are tried, the one
      whose frames pass Reed-Solomon wins), ASM frame sync with flywheel,
      derandomising, RS(255,223) x4 (lrpt_link, lrpt_fec).
   f. VCDU -> M_PDU -> CCSDS packets; APIDs 64-69 are MSU-MR image channels
      (JPEG-like, lrpt_jpeg), placed by the 43-packet loop and the packet
      sequence counter; APID 70 carries the onboard clock.

`process()` only mixes, decimates and queues; if the worker falls behind by
more than a few seconds the oldest data is dropped (treated as a gap).

Receive only: `lrpt_modulate()` exists to make test signals for the
self-tests and the app's simulator.
"""
from __future__ import annotations

import math
import os
import struct
import threading
import time
import zlib
from collections import deque

import numpy as np

from . import lrpt_demod as phy
from . import lrpt_fec as fec
from . import lrpt_link as link

__all__ = ["LrptReceiver", "lrpt_modulate", "lrpt_modulate_chunks", "parse_mode", "write_png"]

R72, R80 = 72_000.0, 80_000.0


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def parse_mode(mode: str) -> dict:
    """Mode string -> {"rate", "oqpsk", "diff", "interleaved"} (None = find out).

    Accepted: "auto", "72k", "80k", any of those followed by "qpsk"/"oqpsk",
    "diff"/"nodiff", "int"/"noint" (e.g. "72k oqpsk diff"), and the SatDump
    pipeline names "meteor_m2_lrpt", "meteor_m2-x_lrpt", "meteor_m2-x_lrpt_80k".
    """
    m = str(mode or "auto").strip().lower()
    named = {
        "meteor_m2_lrpt": "72k qpsk nodiff",
        "meteor_m2-x_lrpt": "72k oqpsk diff",
        "meteor_m2-x_lrpt_80k": "80k oqpsk diff int",
    }
    m = named.get(m, m)
    toks = m.replace(",", " ").replace("_", " ").split()
    cfg = {"rate": None, "oqpsk": None, "diff": None, "interleaved": None}
    for t in toks:
        if t in ("72k", "72", "72000"):
            cfg["rate"] = R72
        elif t in ("80k", "80", "80000"):
            cfg["rate"] = R80
        elif t == "qpsk":
            cfg["oqpsk"] = False
        elif t == "oqpsk":
            cfg["oqpsk"] = True
        elif t in ("diff", "nrzm", "nrz-m", "differential"):
            cfg["diff"] = True
        elif t in ("nodiff", "nondiff", "plain"):
            cfg["diff"] = False
        elif t in ("int", "interleaved", "inter"):
            cfg["interleaved"] = True
        elif t in ("noint", "nointerleave", "notinterleaved"):
            cfg["interleaved"] = False
        elif t == "auto":
            pass
        else:
            raise ValueError(f"unknown LRPT mode token {t!r} in {mode!r}")
    if cfg["rate"] == R80 and cfg["interleaved"] is None:
        cfg["interleaved"] = True
    if cfg["rate"] == R72 and cfg["interleaved"] is None:
        cfg["interleaved"] = False
    return cfg


def mode_label(rate, oqpsk, diff, interleaved) -> str:
    parts = []
    parts.append("80k" if rate == R80 else "72k" if rate == R72 else "?")
    parts.append("?" if oqpsk is None else "OQPSK" if oqpsk else "QPSK")
    if diff:
        parts.append("diff")
    if interleaved is not None and interleaved != (rate == R80):
        parts.append("int" if interleaved else "noint")
    return " ".join(parts)


def _tx_config(mode: str) -> dict:
    cfg = parse_mode(mode)
    rate = cfg["rate"] or R72
    oq = True if cfg["oqpsk"] is None else cfg["oqpsk"]
    diff = cfg["diff"]
    if diff is None:
        diff = oq              # M2-x (OQPSK) is differential, old M2 (QPSK) is not
    inter = cfg["interleaved"]
    if inter is None:
        inter = rate == R80
    return {"rate": rate, "oqpsk": oq, "diff": diff, "interleaved": inter}


# --------------------------------------------------------------------------
# PNG (no Pillow / Qt)
# --------------------------------------------------------------------------
def write_png(path: str, img: np.ndarray) -> None:
    """8-bit greyscale (H, W) or RGB (H, W, 3) PNG."""
    a = np.ascontiguousarray(np.asarray(img, np.uint8))
    if a.ndim == 2:
        h, w = a.shape
        ctype, ch = 0, 1
    elif a.ndim == 3 and a.shape[2] == 3:
        h, w = a.shape[:2]
        ctype, ch = 2, 3
    else:
        raise ValueError("image must be (H, W) or (H, W, 3)")
    raw = np.zeros((h, 1 + w * ch), np.uint8)       # filter type 0 per row
    raw[:, 1:] = a.reshape(h, w * ch)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# --------------------------------------------------------------------------
# Receiver building blocks
# --------------------------------------------------------------------------
_HYPS = [(shift, op) for shift in (0, 1) for op in range(4)]


def _pairs(s: np.ndarray, op: int) -> tuple[np.ndarray, np.ndarray]:
    a = s[0::2]
    b = s[1::2]
    if op == 0:
        return a, b
    if op == 1:
        return b, a
    if op == 2:
        return a, -b
    return b, -a


class _CodedStage:
    """Soft coded bits -> decoded bits, finding the pair alignment / rotation itself.

    While unlocked, a window of HYP_PAIRS pairs is Viterbi-decoded under all 8
    (pair shift x rail swap/inversion) hypotheses at once and re-encoded; the
    hypothesis whose re-encoded bits disagree least with the hard decisions
    wins if that disagreement is below BER_LOCK.  (Random input re-encodes at
    ~0.15-0.19 disagreement, a real signal at Es/N0 = 2 dB at ~0.08-0.12.)
    Windows with erasures (soft 0: the 80k deinterleaver still filling) are
    not tested, because erased bits make random data look decodable; once a
    clean window locks, up to BACK earlier soft bits are decoded too, so the
    partly erased start of an 80k stream is not lost.  Tests are spaced
    TEST_EVERY soft bits apart to bound the CPU spent on noise.  Locked, the
    disagreement is tracked continuously and the lock dropped above BER_UNLOCK.
    """

    HYP_PAIRS = 512
    HEAD, TAIL = 48, 64
    BER_LOCK = 0.13
    BER_UNLOCK = 0.145
    TEST_EVERY = 32768
    BACK = fec.Deinterleaver.EARLY + 2 * 32768

    def __init__(self):
        self.vs = fec.ViterbiStream(block=240, min_steps=14400)     # ~0.2 s per decode
        self.reset()

    def reset(self) -> None:
        self.vs.reset()
        self.hyp = None
        self.pend = np.zeros(0, np.float32)
        self.p0 = 0                  # stream index of pend[0] (even while searching)
        self.scan = 0                # next window start to consider
        self.next_test = 0           # earliest start of the next real test
        self.err = 0
        self.cmp = 0
        self.ber = None
        self.relocked = False

    def _test(self, s: np.ndarray):
        n = self.HYP_PAIRS
        s1 = np.empty((n, len(_HYPS)), np.float32)
        s2 = np.empty((n, len(_HYPS)), np.float32)
        for j, (shift, op) in enumerate(_HYPS):
            a, b = _pairs(s[shift:shift + 2 * n], op)
            s1[:, j] = a
            s2[:, j] = b
        bits, _ = fec.viterbi_blocks(s1, s2)
        lo, hi = self.HEAD, n - self.TAIL
        rates = []
        for j in range(len(_HYPS)):
            e, c = fec.reencode_errors(bits[lo:hi, j], s1[lo:hi, j], s2[lo:hi, j], bits[lo - 6:lo, j])
            rates.append(e / c if c > 200 else 1.0)
        j = int(np.argmin(rates))
        return j, rates[j], rates

    def _search(self) -> None:
        need = 2 * self.HYP_PAIRS + 2
        while self.hyp is None:
            st = max(self.scan, self.next_test)
            i = st - self.p0
            if self.pend.size - i < need:
                break
            w = self.pend[i:i + need]
            self.scan = st + need
            if np.count_nonzero(w) < need - need // 50:      # erasures: not a fair test
                continue
            self.next_test = st + self.TEST_EVERY
            j, r, _ = self._test(w)
            if r < self.BER_LOCK:
                self.hyp = _HYPS[j]
                self.vs.reset()
                start = max(0, i - self.BACK) & ~1
                self.pend = self.pend[start + self.hyp[0]:]
                self.err = self.cmp = 0
                self.ber = r
                self.relocked = True
                return
        # forget what can no longer be needed (keep BACK before the next window)
        cut = (max(self.scan, self.next_test) - self.p0 - self.BACK) & ~1
        cut = min(cut, self.pend.size & ~1)
        if cut > 0:
            self.pend = self.pend[cut:]
            self.p0 += cut

    def push(self, soft: np.ndarray) -> np.ndarray:
        self.relocked = False
        if soft.size:
            self.pend = np.concatenate((self.pend, np.asarray(soft, np.float32)))
        if self.hyp is None:
            self._search()
            if self.hyp is None:
                return np.zeros(0, np.uint8)
        n = self.pend.size & ~1
        if n == 0:
            return np.zeros(0, np.uint8)
        a, b = _pairs(self.pend[:n], self.hyp[1])
        self.pend = self.pend[n:]
        bits, u1, u2, hist = self.vs.push(a, b)
        if bits.size:
            e, c = fec.reencode_errors(bits, u1, u2, hist)
            self.err += e
            self.cmp += c
            if self.cmp >= 4000:
                self.ber = self.err / self.cmp
                self.err = self.cmp = 0
                if self.ber > self.BER_UNLOCK:
                    self.reset()
                    self.ber = None
        return bits


class _MarkerSync:
    """80k mode: find the 0x27 marker every 80 soft bits and hand out the 72 data bits.

    The marker is found without assuming its polarity: the soft stream is folded
    modulo 80 over the last FOLD periods and the 8 consecutive positions with the
    most consistent sign are the marker.  For QPSK a 90-degree carrier ambiguity
    would swap I and Q *before* the deinterleaver, so the folded pattern is
    compared with the rotations of 0x27 and the data derotated; for OQPSK the
    ambiguity only shifts the stream by one bit (handled by taking the bits after
    the marker wherever it is) and flips the sign of alternate bits (the Viterbi
    stage handles that).
    """

    FOLD = 200
    P = fec.INTER_PERIOD

    def __init__(self, qpsk: bool):
        self.qpsk = qpsk
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, np.float32)
        self.buf0 = 0                 # absolute soft index of buf[0]
        self.phase = None             # absolute index (mod 80) of marker starts
        self.rot = 0
        self.strength = 0.0
        self.weak = 0
        self.next_start = None        # absolute index of the next period to output
        self.n_data = 0               # deinterleaver data index of the next period
        self.since_check = 0

    def _detect(self):
        P, F = self.P, self.FOLD
        end = self.buf0 + self.buf.size
        start = max(end - F * P, self.buf0)
        start += (-start) % P         # fold aligned to absolute multiples of 80
        k = (end - start) // P
        if k < F // 2:
            return None
        seg = self.buf[start - self.buf0:start - self.buf0 + k * P].reshape(k, P)
        m = seg.mean(axis=0)
        am = np.abs(m)
        ext = np.concatenate((am, am[:7]))
        score = np.convolve(ext, np.ones(8), mode="valid")[:P]
        o = int(np.argmax(score))
        strength = float(score[o] / 8.0)
        rest = np.delete(am, [(o + i) % P for i in range(8)])
        contrast = strength / (float(np.median(rest)) + 1e-6)
        pattern = np.array([m[(o + i) % P] for i in range(8)])
        return o, strength, contrast, pattern

    def _rotation(self, pattern: np.ndarray) -> int:
        mk = 1.0 - 2.0 * fec.INTER_MARKER_BITS.astype(np.float64)
        best, best_r = -1e9, 0
        i, q = mk[0::2], mk[1::2]
        for r in range(4):
            v = np.empty(8)
            v[0::2], v[1::2] = i, q
            c = float(np.dot(v, pattern))
            if c > best:
                best, best_r = c, r
            i, q = -q, i                        # multiply by j
        return best_r

    def push(self, soft: np.ndarray):
        """Returns (data (k, 72) float32, n0 data index) or None."""
        if soft.size:
            self.buf = np.concatenate((self.buf, np.asarray(soft, np.float32)))
        self.since_check += soft.size
        P = self.P
        if self.phase is None or self.since_check >= 8 * 1024:
            self.since_check = 0
            d = self._detect()
            if d is not None:
                o, strength, contrast, pattern = d
                self.strength = strength
                good = strength > 0.45 and contrast > 4.0
                if good:
                    self.weak = 0
                    if self.phase is None or o != self.phase:
                        self.phase = o
                        if self.qpsk:
                            self.rot = self._rotation(pattern)
                        if self.next_start is not None:
                            # re-align after a slip: continue at the nearest marker
                            e = self.next_start - self.next_start % P + o
                            self.next_start = e if e >= self.next_start - P // 2 else e + P
                else:
                    self.weak += 1
                    if self.weak >= 3:
                        self.phase = None
                        self.next_start = None
        out = None
        if self.phase is not None:
            end = self.buf0 + self.buf.size
            if self.next_start is None:
                s = self.buf0 - self.buf0 % P + self.phase
                if s < self.buf0:
                    s += P
                self.next_start = s
            s = self.next_start
            k = (end - s) // P
            if k > 0:
                seg = self.buf[s - self.buf0:s - self.buf0 + k * P].reshape(k, P)[:, 8:]
                data = seg.copy()
                if self.qpsk and self.rot:
                    i, q = data[:, 0::2].copy(), data[:, 1::2].copy()
                    for _ in range(self.rot):          # undo r quarter turns: multiply by -j
                        i, q = q, -i
                    data[:, 0::2], data[:, 1::2] = i, q
                out = (data, self.n_data)
                self.n_data += k * fec.INTER_DATA
                self.next_start = s + k * P
        keep = self.FOLD * P + P
        if self.buf.size > keep:
            cut = self.buf.size - keep
            if self.next_start is not None:
                cut = min(cut, self.next_start - self.buf0)
            if cut > 0:
                self.buf = self.buf[cut:]
                self.buf0 += cut
        return out


def marker_strength(soft: np.ndarray) -> float:
    """How strongly an 80-bit periodic 8-bit marker is present (0 .. ~1)."""
    ms = _MarkerSync(False)
    ms.buf = np.asarray(soft, np.float32)
    d = ms._detect()
    if d is None:
        return 0.0
    _, strength, contrast, _ = d
    return strength if contrast > 4.0 else 0.0


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class LrptReceiver:
    """Meteor LRPT receiver: IQ in, MSU-MR channel images out (see module docstring).

    process(iq) is cheap (mix + decimate + queue).  With threaded=True a worker
    thread decodes; with threaded=False decoding happens inside process() in
    ~0.1 s batches (call flush() at the end to decode what is left).
    """

    BATCH_S = 0.1
    MAX_BACKLOG_S = 4.0
    Q_LOST = 0.035           # demod carrier-feature level below which the signal is gone
    NO_LOCK_S = 3.0          # after acquisition, give up on a candidate without Viterbi lock
    ACQ_EVERY_S = 0.4

    def __init__(self, fs: float, offset_hz: float = 0.0, mode: str = "auto", threaded: bool = True):
        self.fs = float(fs)
        self.req = parse_mode(mode)
        self.mode_req = mode
        self._fe = phy.FrontEnd(self.fs, offset_hz)
        self.fs_d = self._fe.fs_d
        self.offset_hz = float(offset_hz)
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_n = 0
        self._stop = False
        self._busy = False
        # statistics
        self._frames = 0
        self._frames_ok = 0
        self._rs_corr = 0
        self._apids: set[int] = set()
        self._const = np.zeros(0, np.complex64)
        self._cpu_fe = 0.0
        self._cpu_wk = 0.0
        self._sig_done = 0.0
        self._cpu_hist: deque = deque()
        self._last_ok_t = -1e9
        self.store = link.ImageStore()
        self.assembler = link.PacketAssembler()
        self._reset_chain(full=True)
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="lrpt", daemon=True)
            self._thread.start()

    # ---- public API ---------------------------------------------------------------
    def process(self, iq: np.ndarray) -> None:
        """Queue one contiguous block of IQ (radio thread: mix + decimate only)."""
        t0 = time.thread_time()
        x = np.asarray(iq)
        if x.size == 0:
            return
        y = self._fe.process(x)
        run_now = False
        with self._lock:
            if y.size:
                self._q.append(y)
                self._q_n += y.size
            if self._q_n > self.MAX_BACKLOG_S * self.fs_d:
                # worker far behind: drop the oldest data, mark the discontinuity
                while self._q and self._q_n > 1.0 * self.fs_d:
                    item = self._q.popleft()
                    if not isinstance(item, str):
                        self._q_n -= item.size
                self._q.appendleft("gap")
            self._cpu_fe += time.thread_time() - t0
            if self._thread is not None:
                self._cv.notify()
            else:
                run_now = self._q_n >= self.BATCH_S * self.fs_d
        if run_now:
            self._work()

    def gap(self) -> None:
        """Samples were dropped or the radio retuned before the next block."""
        with self._lock:
            self._fe = phy.FrontEnd(self.fs, self.offset_hz)
            self._q.append("gap")
            if self._thread is not None:
                self._cv.notify()

    def set_offset(self, hz: float) -> None:
        """Carrier offset from the IQ centre (Doppler updates; phase-continuous)."""
        self.offset_hz = float(hz)
        self._fe.set_offset(hz)

    def flush(self, timeout: float = 30.0) -> None:
        """Decode everything queued so far (threaded: wait for the worker)."""
        if self._thread is None:
            self._work(final=True)
            return
        t_end = time.monotonic() + timeout
        with self._cv:
            self._cv.notify()
            while (self._q or self._busy) and time.monotonic() < t_end:
                self._cv.wait(0.05)

    def stats(self) -> dict:
        """Receiver state for the UI.

        locked: a frame passed Reed-Solomon in the last 3 s of signal;
        signal_db: Es/N0 estimate of the demodulated symbols (M2M4, dB);
        freq_error_hz: carrier relative to offset_hz as tracked by the demod;
        mode: e.g. "72k OQPSK diff" ("auto" until acquired); frames: CADUs cut
        by the frame sync; frames_ok: those that passed RS; rs_corrected: RS
        symbol corrections; apids: APIDs seen; lines: image height;
        onboard_time: satellite clock "HH:MM:SS" (APID 70, else the image
        packets' time stamp); cpu_s_per_s: CPU seconds (radio + worker thread)
        per second of signal over the last ~10 s.  Extras: state (search /
        demod / deinterleaving NN% / viterbi / decoding), viterbi_ber
        (re-encoded disagreement ~ channel bit error rate), carrier_quality,
        packets (image packets decoded).
        """
        with self._lock:
            dm = self._demod
            locked = (self._sig_done - self._last_ok_t) < 3.0
            om = self.store.onboard_ms()
            ot = None
            if om is not None:
                s = om // 1000
                ot = f"{s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d}"
            cpu = 0.0
            if len(self._cpu_hist) >= 2:
                s0, c0 = self._cpu_hist[0]
                s1, c1 = self._cpu_hist[-1]
                if s1 > s0:
                    cpu = (c1 - c0) / (s1 - s0)
            elif self._sig_done > 0:
                cpu = (self._cpu_fe + self._cpu_wk) / self._sig_done
            return {
                "locked": bool(locked),
                "signal_db": float(dm.snr_db) if dm is not None and dm.snr_db is not None else 0.0,
                "freq_error_hz": float(dm.freq_hz()) if dm is not None else 0.0,
                "mode": self._mode_str(),
                "frames": int(self._frames),
                "frames_ok": int(self._frames_ok),
                "rs_corrected": int(self._rs_corr),
                "apids": sorted(self._apids),
                "lines": int(self.store.lines()),
                "onboard_time": ot,
                "cpu_s_per_s": float(cpu),
                # extras
                "state": self._state(),
                "viterbi_ber": None if self._coded.ber is None else float(self._coded.ber),
                "carrier_quality": float(dm.quality) if dm is not None else 0.0,
                "packets": int(self.store.packets),
            }

    def constellation(self, n: int = 1000) -> np.ndarray:
        with self._lock:
            return self._const[-int(n):].copy()

    def channels(self) -> dict[int, np.ndarray]:
        with self._lock:
            return self.store.channels()

    def composite(self) -> np.ndarray | None:
        ch = self.channels()
        if not ch:
            return None
        r, g, b = self._composite_apids(set(ch))
        return np.stack((ch[r], ch[g], ch[b]), axis=2)

    def composite_name(self) -> str | None:
        with self._lock:
            have = set(self.store.strips)
        if not have:
            return None
        r, g, b = self._composite_apids(have)
        return f"RGB{b - 63}{g - 63}{r - 63}"

    def save(self, folder: str, stem: str) -> list[str]:
        """Write <stem>_rgb.png and <stem>_apidNN.png into folder; returns the paths."""
        ch = self.channels()
        if not ch:
            return []
        os.makedirs(folder, exist_ok=True)
        paths = []
        comp = self.composite()
        if comp is not None:
            p = os.path.join(folder, f"{stem}_rgb.png")
            write_png(p, comp)
            paths.append(p)
        for apid, img in sorted(ch.items()):
            p = os.path.join(folder, f"{stem}_apid{apid:02d}.png")
            write_png(p, img)
            paths.append(p)
        return paths

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=3.0)
        self._thread = None

    # ---- helpers ------------------------------------------------------------------
    @staticmethod
    def _composite_apids(have: set[int]) -> tuple[int, int, int]:
        """(R, G, B) APIDs: RGB123 (R=66 G=65 B=64), RGB125 (R=68), RGB122 (R=65),
        otherwise each slot takes an available channel (meteor_decode's preferences)."""
        if {64, 65, 66} <= have:
            return 66, 65, 64
        if {64, 65, 68} <= have:
            return 68, 65, 64
        if {64, 65} <= have:
            return 65, 65, 64
        pref = {0: (66, 68, 67, 65, 64, 69), 1: (65, 67, 64, 66, 68, 69), 2: (64, 69, 65, 66, 67, 68)}
        av = sorted(have)
        out = []
        for slot in range(3):
            pick = next((a for a in pref[slot] if a in have), av[0])
            out.append(pick)
        return out[0], out[1], out[2]

    def _mode_str(self) -> str:
        c = self._cfg
        if c is None:
            return "auto" if self.req["rate"] is None else mode_label(self.req["rate"], self.req["oqpsk"],
                                                                      self.req["diff"], self.req["interleaved"])
        return mode_label(c["rate"], c["oqpsk"], self._diff, self._inter)

    def _state(self) -> str:
        if self._demod is None:
            return "search"
        if self._sig_done - self._last_ok_t < 3.0:
            return "decoding"
        if self._inter and self._marker is not None and self._marker.phase is not None and self._deint is not None:
            fill = self._deint.n_hi - (self._deint.n_start or 0)
            need = fec.INTER_SPAN         # (the partly erased early output cannot lock alone)
            if fill < need:
                return f"deinterleaving {min(99, int(100 * fill / need))}%"
        return "demod" if self._coded.hyp is None else "viterbi"

    def _reset_chain(self, full: bool = False) -> None:
        """Forget the stream position (gap / reacquire).  Images and counters stay."""
        self._demod: phy.PskDemod | None = None
        self._cfg = None
        self._acq_buf: list[np.ndarray] = []
        self._acq_n = 0
        self._acq_wait = 0
        if full:
            self._exclude: dict[tuple, float] = {}
        self._inter = self.req["interleaved"]
        self._diff = self.req["diff"]
        self._probe = np.zeros(0, np.float32)
        self._marker = None
        self._deint = None
        self._coded = _CodedStage()
        self._framers = {d: link.Framer(d) for d in ((True, False) if self._diff is None else (self._diff,))}
        self._diff_votes = {True: 0, False: 0}
        self.assembler.reset()
        self._demod_t0 = 0.0
        self._bad_q = 0
        self._ever_locked = False

    # ---- worker -------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and self._q_n < self.BATCH_S * self.fs_d and not any(
                        isinstance(i, str) for i in self._q):
                    self._cv.wait(0.1)
                    if self._q and not self._stop:
                        break
                if self._stop:
                    return
            try:
                self._work()
            except Exception:           # keep the worker alive; the next batch may be fine
                import traceback
                traceback.print_exc()
                time.sleep(0.05)

    def _work(self, final: bool = False) -> None:
        t0 = time.thread_time()
        with self._lock:
            items = list(self._q)
            self._q.clear()
            self._q_n = 0
            self._busy = True
        try:
            pend = []
            n_pend = 0
            batch = int(self.BATCH_S * self.fs_d)
            for it in items:
                if isinstance(it, str):
                    if pend:
                        self._run_batch(np.concatenate(pend))
                        pend, n_pend = [], 0
                    self._reset_chain()
                    continue
                pend.append(it)
                n_pend += it.size
                if n_pend >= batch:
                    self._run_batch(np.concatenate(pend))
                    pend, n_pend = [], 0
            if pend:
                self._run_batch(np.concatenate(pend))
        finally:
            with self._cv:
                self._cpu_wk += time.thread_time() - t0
                self._cpu_hist.append((self._sig_done, self._cpu_fe + self._cpu_wk))
                while len(self._cpu_hist) > 2 and self._cpu_hist[-1][0] - self._cpu_hist[0][0] > 10.0:
                    self._cpu_hist.popleft()
                self._busy = False
                self._cv.notify_all()

    def _candidates(self, all_: bool = False) -> list[tuple[float, bool]]:
        rates = [self.req["rate"]] if self.req["rate"] else [R72, R80]
        mods = [self.req["oqpsk"]] if self.req["oqpsk"] is not None else [False, True]
        now = self._sig_done
        self._exclude = {k: t for k, t in self._exclude.items() if t >= now}
        c = [(r, o) for r in rates for o in mods if all_ or (r, o) not in self._exclude]
        if not c:
            self._exclude.clear()
            c = [(r, o) for r in rates for o in mods]
        return c

    def _run_batch(self, y: np.ndarray) -> None:
        self._sig_done += y.size / self.fs_d
        if self._demod is None:
            self._acq_buf.append(y)
            self._acq_n += y.size
            while self._acq_n - self._acq_buf[0].size >= phy.ACQ_LEN:
                self._acq_n -= self._acq_buf.pop(0).size
            self._acq_wait -= y.size
            if self._acq_n < phy.ACQ_LEN or self._acq_wait > 0:
                return
            x = np.concatenate(self._acq_buf)
            res = phy.acquire(x[-phy.ACQ_LEN:], self.fs_d, self._candidates())
            if res is None and self._exclude:
                # nothing but a recently failed candidate is there: a weak signal
                # rather than a wrong guess, so keep trying it
                res = phy.acquire(x[-phy.ACQ_LEN:], self.fs_d, self._candidates(all_=True))
            if res is None:
                self._acq_wait = int(self.ACQ_EVERY_S * self.fs_d)
                return
            self._cfg = {"rate": res["rate"], "oqpsk": res["oqpsk"]}
            self._demod = phy.PskDemod(self.fs_d, res["rate"], res["oqpsk"], res["freq_hz"])
            self._demod_t0 = self._sig_done
            self._acq_buf, self._acq_n = [], 0
            y = x
        dm = self._demod
        soft, sym = dm.process(y)
        if sym.size:
            with self._lock:
                self._const = np.concatenate((self._const, sym))[-4096:]
        # health: carrier feature gone -> search again
        if dm.trk_c.size and dm.quality < self.Q_LOST:
            self._bad_q += 1
        else:
            self._bad_q = 0
        no_lock = (self._sig_done - self._demod_t0 > self.NO_LOCK_S and not self._ever_locked
                   and not (self._marker is not None and self._marker.phase is not None))
        if self._bad_q >= 5 or no_lock:
            if no_lock and self._cfg is not None:
                self._exclude[(self._cfg["rate"], self._cfg["oqpsk"])] = self._sig_done + 10.0
            self._reset_chain()
            return
        if soft.size:
            self._downstream(soft)

    def _downstream(self, soft: np.ndarray) -> None:
        if self._inter is None:
            self._probe = np.concatenate((self._probe, soft))
            if self._probe.size < (_MarkerSync.FOLD + 2) * fec.INTER_PERIOD:
                return
            self._inter = marker_strength(self._probe) > 0.45
            soft, self._probe = self._probe, np.zeros(0, np.float32)
        if self._inter:
            if self._marker is None:
                self._marker = _MarkerSync(qpsk=not self._cfg["oqpsk"])
                self._deint = fec.Deinterleaver()
            got = self._marker.push(soft)
            if got is not None:
                data, n0 = got
                self._deint.write(data.reshape(-1), n0)
            coded = self._deint.read()
        else:
            coded = soft
        if coded.size == 0:
            return
        bits = self._coded.push(coded)
        if self._coded.relocked:
            for f in self._framers.values():
                f.reset()
            self.assembler.reset()
        if self._coded.hyp is not None:
            self._ever_locked = True
        if bits.size == 0:
            return
        for d, fr in list(self._framers.items()):
            for cadu in fr.push(bits):
                self._on_cadu(cadu, d)

    def _on_cadu(self, cadu: np.ndarray, diff: bool) -> None:
        vcdu, n = link.decode_cadu(cadu)
        with self._lock:
            # frames = CADUs cut by the framer of the chosen polarity; while NRZ-M
            # is undecided only those that pass RS count (the wrong framer's
            # occasional chance sync is not a frame)
            if diff == self._diff or (self._diff is None and vcdu is not None):
                self._frames += 1
            if vcdu is None:
                return
            if self._diff is None:
                self._diff_votes[diff] += 1
                if self._diff_votes[diff] >= 2:
                    self._diff = diff
                    self._framers = {diff: self._framers[diff]}
            elif diff != self._diff:
                return
            self._frames_ok += 1
            self._rs_corr += n
            self._last_ok_t = self._sig_done
            for pkt in self.assembler.push(vcdu):
                apid = ((pkt[0] & 0x07) << 8) | pkt[1]
                if apid != link.IDLE_APID:
                    self._apids.add(apid)
                self.store.add_packet(pkt)


# --------------------------------------------------------------------------
# Test modulator
# --------------------------------------------------------------------------
def lrpt_modulate_chunks(channels: dict[int, np.ndarray], fs: float, mode: str = "72k", offset_hz: float = 0.0,
                         snr_db: float | None = 20.0, seed: int = 0, *, quality: int = 80, lead_s: float = 1.0,
                         tail_s: float | None = None, chunk_s: float = 0.5, amplitude: float = 0.1,
                         start_ms: int = 12 * 3600 * 1000):
    """Like lrpt_modulate() but yields the IQ in pieces of ~chunk_s seconds (low memory)."""
    cfg = _tx_config(mode)
    rate, oq, diff, inter = cfg["rate"], cfg["oqpsk"], cfg["diff"], cfg["interleaved"]
    rng = np.random.default_rng(seed)
    info_rate = rate if not inter else rate * fec.INTER_DATA / fec.INTER_PERIOD
    cadu_s = link.CADU_BITS / info_rate
    pk = link.image_packets(channels, quality, seq0=int(rng.integers(0, link.SEQ_MOD)), start_ms=start_ms)
    vc = link.packets_to_vcdus(pk, counter0=int(rng.integers(0, 1 << 20)))
    if tail_s is None:
        tail_s = 0.5 + (fec.INTER_SPAN / 2 / info_rate if inter else 0.0)
    n_lead = int(math.ceil(lead_s / cadu_s))
    n_tail = int(math.ceil(tail_s / cadu_s))
    fill_ctr = [int(rng.integers(0, 1 << 20))]

    def vcdus():
        for _ in range(n_lead):
            fill_ctr[0] += 1
            yield link.fill_vcdu(fill_ctr[0], rng)
        yield from vc
        for _ in range(n_tail):
            fill_ctr[0] += 1
            yield link.fill_vcdu(fill_ctr[0], rng)

    mod = phy.PhyModulator(fs, rate, oq)
    prev = 0
    hist = np.zeros(6, np.uint8)
    coded_all = np.zeros(0, np.uint8)      # interleaver memory
    n_int = 0                              # next interleaved data index
    base = 0                               # coded index of coded_all[0]
    out_buf: list[np.ndarray] = []
    out_n = 0
    ph = 0.0
    chunk = max(1, int(chunk_s * fs))
    amp = float(amplitude)
    sigma = None if snr_db is None else amp * math.sqrt(fs / (rate * 10 ** (snr_db / 10.0)) / 2.0)

    def finish(iq: np.ndarray) -> np.ndarray:
        nonlocal ph
        n = iq.size
        w = 2 * math.pi * offset_hz / fs
        y = (iq * amp) * np.exp(1j * (ph + w * np.arange(n))).astype(np.complex64)
        ph = (ph + w * n) % (2 * math.pi)
        if sigma is not None:
            y = y + (rng.standard_normal(n, np.float32) + 1j * rng.standard_normal(n, np.float32)) * np.float32(sigma)
        return y.astype(np.complex64)

    for v in vcdus():
        bits = np.unpackbits(link.cadu_from_vcdu(v))
        if diff:
            nb = fec.nrzm_encode(bits, prev)
            prev = int(nb[-1])
            bits = nb
        coded = fec.conv_encode(bits, hist)
        hist = bits[-6:].copy()
        if inter:
            coded_all = np.concatenate((coded_all, coded))
            avail = coded_all.size - (n_int - base)
            k = avail // fec.INTER_DATA * fec.INTER_DATA
            if k <= 0:
                continue
            # interleaved bit n carries coded bit n - b*D of branch b = n % 36
            n = np.arange(n_int, n_int + k, dtype=np.int64)
            src = n - (n % fec.INTER_BRANCHES) * fec.INTER_D
            data = rng.integers(0, 2, k).astype(np.uint8)       # before the stream: noise
            ok = src >= 0
            data[ok] = coded_all[src[ok] - base]
            rows = data.reshape(-1, fec.INTER_DATA)
            mk = np.broadcast_to(fec.INTER_MARKER_BITS, (rows.shape[0], 8))
            sym_bits = np.concatenate((mk, rows), axis=1).reshape(-1)
            n_int += k
            # keep only what the interleaver can still need (indices stay absolute)
            drop = n_int - fec.INTER_SPAN - base
            if drop > 0:
                coded_all = coded_all[drop:]
                base += drop
        else:
            sym_bits = coded
        iq = mod.push(sym_bits)
        if iq.size:
            out_buf.append(iq)
            out_n += iq.size
        while out_n >= chunk:
            allx = np.concatenate(out_buf)
            yield finish(allx[:chunk])
            rest = allx[chunk:]
            out_buf, out_n = ([rest] if rest.size else []), rest.size
    if out_n:
        yield finish(np.concatenate(out_buf))


def lrpt_modulate(channels: dict[int, np.ndarray], fs: float, mode: str = "72k", offset_hz: float = 0.0,
                  snr_db: float | None = 20.0, seed: int = 0, **kw) -> np.ndarray:
    """Images -> Meteor LRPT IQ (complex64 at fs), the whole transmit chain.

    channels: APID (64..69) -> uint8 (lines, 1568).  mode: "72k" (OQPSK, diff:
    Meteor-M2-x 72k), "80k" (OQPSK, diff, interleaved), "72k qpsk" (old
    Meteor-M2: QPSK, no diff) or any parse_mode() string.  snr_db is Es/N0 per
    symbol (None = no noise).  The image is preceded by lead_s seconds of fill
    frames and followed by fill (80k: long enough to flush the interleaver,
    ~18 s).  Extra keywords: quality (JPEG QF, default 80), lead_s, tail_s,
    amplitude (signal RMS, default 0.1), start_ms (onboard clock, ms of day).
    """
    parts = list(lrpt_modulate_chunks(channels, fs, mode, offset_hz, snr_db, seed, **kw))
    if not parts:
        return np.zeros(0, np.complex64)
    return np.concatenate(parts)
