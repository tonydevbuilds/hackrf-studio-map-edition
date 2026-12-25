"""FT8: short ham radio messages that get through when voice cannot.

A message is 77 bits, protected by a 14-bit checksum and an LDPC code, and sent in 12.6 s as 79
tones, each one of eight steps of 6.25 Hz.  All stations share one 3 kHz channel.  The decoder
looks at the last 20 s every 5 s, so the PC's clock does not have to be right.
"""
from __future__ import annotations

import math
import re
import threading

import numpy as np

from .common import lowpass
from .ft8_tables import CHECKS, GENERATOR

FS = 12_000
SYMBOL = 1920                                   # samples in a tone: 0.16 s
TONE_HZ = 6.25
COSTAS = (3, 1, 4, 0, 6, 5, 2)
GRAY = (0, 1, 3, 2, 5, 6, 4, 7)                 # three bits to a tone
SYMBOLS = 79
DATA_AT = np.array([k for k in range(SYMBOLS) if k % 36 >= 7])
SYNC_AT = [(b + i, tone) for b in (0, 36, 72) for i, tone in enumerate(COSTAS)]

SECONDS = SYMBOLS * SYMBOL / FS

# ---- checksum and error correction -----------------------------------------------------
_PARITY = np.array([[int(c) for c in f"{int(row, 16):092b}"[:91]] for row in GENERATOR], np.int64)
_WIDE = max(len(c) for c in CHECKS)
_CHECK = np.array([[b - 1 for b in c] + [174] * (_WIDE - len(c)) for c in CHECKS])     # 174 = no bit
_BIT = np.array([[(m, c.index(b)) for m, c in enumerate(CHECKS) if b in c] for b in range(1, 175)])


def _crc14(bits: np.ndarray) -> int:
    r = 0
    for b in [*bits, 0, 0, 0, 0, 0, *[0] * 14]:
        r = (r << 1) | int(b)
        if r & 0x4000:
            r ^= 0x6757
    return r


def add_code(payload: np.ndarray) -> np.ndarray:
    """77 message bits to the 174 bits sent."""
    crc = _crc14(payload)
    a = np.concatenate((payload, [(crc >> k) & 1 for k in range(13, -1, -1)])).astype(np.int64)
    return np.concatenate((a, _PARITY @ a % 2))


def correct(llr: np.ndarray, rounds: int = 30) -> list[np.ndarray | None]:
    """Error-correct many candidates at once (belief propagation).  llr: n x 174, above 0 = a one."""
    n = llr.shape[0]
    out: list[np.ndarray | None] = [None] * n
    left = np.arange(n)
    news = np.zeros((n, len(CHECKS), _WIDE))
    for _ in range(rounds):
        total = llr[left] + news[:, _BIT[..., 0], _BIT[..., 1]].sum(-1)
        full = np.concatenate((total, np.full((left.size, 1), -50.0)), 1)
        hard = full > 0
        solved = ~np.any(hard[:, _CHECK].sum(-1) % 2, axis=1)
        for i in np.nonzero(solved)[0]:
            out[left[i]] = hard[i, :174].astype(np.int64)
        left, news, full = left[~solved], news[~solved], full[~solved]
        if not left.size:
            break
        t = np.tanh(np.clip(news - full[:, _CHECK], -20, 20) / 2)      # sign: above 0 = a zero
        before = np.cumprod(np.concatenate((np.ones_like(t[..., :1]), t[..., :-1]), -1), -1)
        after = np.cumprod(np.concatenate((np.ones_like(t[..., :1]), t[..., :0:-1]), -1), -1)[..., ::-1]
        news = -2 * np.arctanh(np.clip(before * after, -0.9999999, 0.9999999))
    return out


# ---- messages --------------------------------------------------------------------------
_FREE = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+-./?"
_CALL = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/"
_SETS = (" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789",
         *[" ABCDEFGHIJKLMNOPQRSTUVWXYZ"] * 3)
_TOKENS, _HASHES, _NO_GRID = 2_063_592, 4_194_304, 32_400
_WORDS = {2: "RRR", 3: "RR73", 4: "73"}


class MessageError(ValueError):
    pass


def _hash22(call: str) -> int:
    n = 0
    for c in f"{call:<11}"[:11]:
        n = n * 38 + _CALL.index(c)
    return (47055833459 * n & (1 << 64) - 1) >> 42


class Codec:
    """Text to 77 bits and back.  Remembers callsigns, because long ones are sent as a short hash."""

    def __init__(self):
        self.calls: dict[int, str] = {}

    def remember(self, call: str) -> None:
        if len(call) >= 3 and all(c in _CALL for c in call):
            if len(self.calls) > 5000:
                self.calls.clear()
            self.calls[_hash22(call)] = call

    def _lookup(self, h: int, bits: int) -> str:
        for k, call in self.calls.items():
            if k >> (22 - bits) == h:
                return f"<{call}>"
        return "<...>"

    # ---- to bits
    def pack(self, text: str) -> np.ndarray:
        """A normal message ("CQ K1ABC FN42", "K1ABC W9XYZ -11"), or free text of up to 13 letters."""
        text = " ".join(text.upper().split())
        value = self._pack_standard(text)
        if value is None:
            value = self._pack_long_cq(text)
        if value is None:
            if not text or len(text) > 13 or any(c not in _FREE for c in text):
                raise MessageError("Use a normal FT8 message, or up to 13 letters, digits and + - . / ?")
            n = 0
            for c in f"{text:<13}":
                n = n * 42 + _FREE.index(c)
            value = n << 6
        return np.array([(value >> k) & 1 for k in range(76, -1, -1)], np.int64)

    @staticmethod
    def _call28(call: str) -> tuple[int, int] | None:
        words = {"DE": 0, "QRZ": 1, "CQ": 2}
        if call in words:
            return words[call], 0
        if m := re.fullmatch(r"CQ (\d{3})", call):
            return 3 + int(m[1]), 0
        if m := re.fullmatch(r"CQ ([A-Z]{1,4})", call):
            n = 0
            for c in m[1]:
                n = n * 27 + ord(c) - 64
            return 1003 + n, 0
        base, slash, end = call.partition("/")
        if slash and end not in ("R", "P"):
            return None
        for c6 in (base, " " + base):
            c6 = f"{c6:<6}"
            if len(c6) == 6 and all(c in s for c, s in zip(c6, _SETS)) and not re.fullmatch(r"\s*\d+\s*", c6):
                n = 0
                for c, s in zip(c6, _SETS):
                    n = n * len(s) + s.index(c)
                return _TOKENS + _HASHES + n, int(bool(slash))
        return None

    def _pack_standard(self, text: str) -> int | None:
        w = text.split()
        if len(w) > 2 and w[0] == "CQ" and re.fullmatch(r"\d{3}|[A-Z]{1,4}", w[1]) and self._call28(w[2]):
            w[:2] = [f"CQ {w[1]}"]
        if not 2 <= len(w) <= 4 or len(w) == 4 and w[2] != "R":
            return None
        a, b = self._call28(w[0]), self._call28(w[1])
        if not a or not b or b[0] < _TOKENS:
            return None
        r, g = 0, _NO_GRID + 1
        if len(w) > 2:
            last = w[-1]
            r = int(len(w) == 4)
            if re.fullmatch(r"[A-R]{2}\d\d", last) and last != "RR73":
                g = ((ord(last[0]) - 65) * 18 + ord(last[1]) - 65) * 100 + int(last[2:])
            elif last in _WORDS.values() and not r:
                g = _NO_GRID + next(k for k, v in _WORDS.items() if v == last)
            elif (m := re.fullmatch(r"(R?)([+-]\d\d)", last)) and not r and -30 <= int(m[2]) <= 49:
                r, g = int(bool(m[1])), _NO_GRID + 35 + int(m[2])
            else:
                return None
        kind = 2 if "/P" in text else 1
        for call in w[:2]:
            self.remember(call)
        value = a[0]
        for v, bits in ((a[1], 1), (b[0], 28), (b[1], 1), (r, 1), (g, 15), (kind, 3)):
            value = value << bits | v
        return value

    def _pack_long_cq(self, text: str) -> int | None:
        m = re.fullmatch(r"CQ ([A-Z0-9/]{3,11})", text)
        if not m:
            return None
        n = 0
        for c in f"{m[1]:>11}":
            n = n * 38 + _CALL.index(c)
        self.remember(m[1])
        return ((n << 4 | 1) << 3) | 4              # hash 0, not flipped, no report, "CQ" flag, type 4

    # ---- to text
    def unpack(self, bits: np.ndarray) -> str | None:
        """None for the contest types this app does not read."""
        v = int("".join(map(str, bits[:77])), 2)
        kind, sub = v & 7, v >> 3 & 7
        if kind in (1, 2):
            g, r = v >> 3 & 0x7FFF, v >> 18 & 1
            to = self._name28(v >> 48, "/P" if kind == 2 else "/R")
            de = self._name28(v >> 19 & (1 << 29) - 1, "/P" if kind == 2 else "/R")
            if to is None or de is None:
                return None
            if g < _NO_GRID:
                a, b = divmod(g, 100)
                extra = ("R " if r else "") + chr(65 + a // 18) + chr(65 + a % 18) + f"{b:02d}"
            elif g - _NO_GRID in (0, 1):
                extra = ""
            elif g - _NO_GRID in _WORDS:
                extra = _WORDS[g - _NO_GRID]
            else:
                extra = ("R" if r else "") + f"{g - _NO_GRID - 35:+03d}"
            return f"{to} {de} {extra}".strip()
        if kind == 4:
            cq, report, flip, n = v >> 3 & 1, v >> 4 & 3, v >> 6 & 1, v >> 7 & (1 << 58) - 1
            call = ""
            for _ in range(11):
                n, c = divmod(n, 38)
                call = _CALL[c] + call
            call = call.strip()
            self.remember(call)
            other = self._lookup(v >> 65, 12)
            if cq:
                return f"CQ {call}"
            pair = (call, other) if flip else (other, call)
            return " ".join((*pair, *([("RRR", "RR73", "73")[report - 1]] if report else [])))
        if kind == 0 and sub == 0:
            n, text = v >> 6, ""
            for _ in range(13):
                n, c = divmod(n, 42)
                text = _FREE[c] + text
            return text.strip() or None
        return None

    def _name28(self, n29: int, suffix: str) -> str | None:
        n, extra = n29 >> 1, n29 & 1
        if n < _TOKENS:
            if n < 3:
                return ("DE", "QRZ", "CQ")[n]
            if n < 1003:
                return f"CQ {n - 3:03d}"
            if n > 532_443:
                return None
            n, text = n - 1003, ""
            for _ in range(4):
                n, c = divmod(n, 27)
                text = _SETS[3][c] + text
            return f"CQ {text.strip()}"
        n -= _TOKENS
        if n < _HASHES:
            return self._lookup(n, 22)
        n, call = n - _HASHES, ""
        for s in reversed(_SETS):
            n, c = divmod(n, len(s))
            call = s[c] + call
        call = call.strip()
        if n or len(call) < 3 or " " in call:
            return None
        call += suffix if extra else ""
        self.remember(call)
        return call


# ---- sound ------------------------------------------------------------------------------
def ft8_tones(bits: np.ndarray) -> list[int]:
    word = add_code(bits)
    out = [0] * SYMBOLS
    for at, tone in SYNC_AT:
        out[at] = tone
    for k, at in enumerate(DATA_AT):
        b = word[3 * k:3 * k + 3]
        out[at] = GRAY[int(b[0]) * 4 + int(b[1]) * 2 + int(b[2])]
    return out


def ft8_encode(text: str, fs: float = 48_000.0, base_hz: float = 1500.0) -> np.ndarray:
    """Audio of one message, 12.6 s, with the smoothed tone steps FT8 uses."""
    n = int(round(fs * SYMBOL / FS))
    t = ft8_tones(Codec().pack(text))
    t = np.array([t[0], *t, t[-1]], float)              # a steady tone before and after
    x = (np.arange(3 * n) - 1.5 * n) / n
    from scipy.special import erf
    c = math.pi * math.sqrt(2 / math.log(2)) * 2.0      # Gaussian shaping, BT = 2
    pulse = (erf(c * (x + 0.5)) - erf(c * (x - 0.5))) / 2
    f = np.zeros((t.size + 2) * n)
    for k, tone in enumerate(t):
        f[k * n:(k + 3) * n] += tone * pulse
    f = f[2 * n:2 * n + SYMBOLS * n]
    y = np.sin(2 * math.pi * np.cumsum(base_hz + TONE_HZ * f) / fs)
    ramp = n // 8
    edge = (1 - np.cos(math.pi * np.arange(ramp) / ramp)) / 2
    y[:ramp] *= edge
    y[-ramp:] *= edge[::-1]
    return y.astype(np.float32)


def find_messages(x: np.ndarray, codec: Codec, lo: float = 200.0, hi: float = 2900.0,
                  limit: int = 150) -> list[dict]:
    """Every message in 12 kHz audio: {"text", "freq", "start" (sample), "snr"}."""
    step, pad = SYMBOL // 4, 2
    if x.size < SYMBOLS * SYMBOL:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float32), SYMBOL)[::step]
    p = np.abs(np.fft.rfft(frames, SYMBOL * pad, axis=1)[:, :int((hi + 60) / TONE_HZ) * pad]) ** 2
    p = p.astype(np.float32) + 1e-12
    loud = 10 * np.log10(p)
    first = int(lo / TONE_HZ) * pad
    nf = p.shape[1] - first - 8 * pad
    nt = p.shape[0] - 4 * (SYMBOLS - 1)
    # how far each sync tone stands above the other seven
    smooth = np.cumsum(np.concatenate((np.zeros((loud.shape[0], pad)), loud), 1), axis=1)
    score = np.zeros((nt, nf))
    for at, tone in SYNC_AT:
        row = loud[4 * at:4 * at + nt]
        around = (smooth[4 * at:4 * at + nt, first + pad * 8:first + pad * 8 + nf]
                  - smooth[4 * at:4 * at + nt, first:first + nf]) / (8 * pad)
        score += row[:, first + pad * tone:first + pad * tone + nf] - around
    score /= len(SYNC_AT)
    # the best few peaks
    from scipy.ndimage import maximum_filter
    peak = (score == maximum_filter(score, (5, 3))) & (score > 2.0)
    ti, fi = np.nonzero(peak)
    order = np.argsort(-score[ti, fi])[:limit]
    if not order.size:
        return []
    ti, fi = ti[order], fi[order] + first
    rows = ti[:, None] + 4 * np.arange(SYMBOLS)
    tone_p = p[rows[..., None], fi[:, None, None] + pad * np.arange(8)]           # candidate, symbol, tone
    amp = np.log(tone_p[:, DATA_AT][:, :, GRAY])                              # in order of the three bits
    bit = np.array([[v >> k & 1 for v in range(8)] for k in (2, 1, 0)], bool)
    llr = np.stack([amp[..., b].max(-1) - amp[..., ~b].max(-1) for b in bit], -1).reshape(order.size, 174)
    llr *= 2.83 / np.maximum(llr.std(axis=1, keepdims=True), 1e-9)
    noise = np.median(p[:, first:first + nf], axis=0)
    noise = float(np.percentile(noise, 25)) / math.log(2)
    found: dict[str, dict] = {}
    for k, word in enumerate(correct(llr)):
        if word is None or not word.any() or _crc14(word[:77]) != int("".join(map(str, word[77:91])), 2):
            continue
        text = codec.unpack(word)
        if not text or text in found:
            continue
        sent = np.array(ft8_tones(word[:77]))
        s = float(np.mean(tone_p[k, np.arange(SYMBOLS), sent]))
        snr = 10 * math.log10(max(s / noise - 1, 1e-3)) - 10 * math.log10(2500 / TONE_HZ)
        found[text] = {"text": text, "freq": float(fi[k] * TONE_HZ / pad), "start": int(ti[k] * step),
                       "snr": max(-24, round(snr))}
    return sorted(found.values(), key=lambda m: m["freq"])


class Ft8Decoder:
    name = "FT8"
    WINDOW, EVERY = 20 * FS, 5 * FS

    def __init__(self, fs_audio: float = 48_000.0, emit=None, threaded: bool = True):
        self.emit = emit or (lambda *a, **k: None)
        self.decim = int(round(fs_audio / FS))
        self.lp = lowpass(fs_audio, 4000.0, 95)
        self.phase = 0
        self.codec = Codec()
        self.buf = np.zeros(self.WINDOW, np.float32)
        self.total = 0                              # samples taken in so far
        self.next = 15 * FS
        self.seen: dict[str, int] = {}              # message -> sample where it began
        self.threaded = threaded
        self.worker: threading.Thread | None = None

    def process(self, audio: np.ndarray, gain: float = 1.0) -> None:
        y = self.lp.process(np.asarray(audio, float) / max(gain, 1e-9))
        first = (-self.phase) % self.decim
        self.phase = (self.phase + y.size) % self.decim
        y = y[first::self.decim].astype(np.float32)
        self.buf = np.concatenate((self.buf, y))[-self.WINDOW:]
        self.total += y.size
        if self.total < self.next:
            return
        if self.worker is not None and self.worker.is_alive():
            return                                  # a slow PC skips a turn rather than fall behind
        self.next = self.total + self.EVERY
        job = (self.buf, self.total - self.WINDOW)
        if self.threaded:
            self.worker = threading.Thread(target=self._decode, args=job, daemon=True, name="ft8")
            self.worker.start()
        else:
            self._decode(*job)

    def _decode(self, x: np.ndarray, begin: int) -> None:
        for m in find_messages(x, self.codec):
            at = begin + m["start"]
            if abs(at - self.seen.get(m["text"], -10 ** 12)) < 5 * FS:
                continue                            # the same transmission, seen by an earlier look
            self.seen[m["text"]] = at
            self.emit("FT8", f"{m['snr']:+3d} dB  {m['freq']:4.0f} Hz  {m['text']}", ft8=m)
        self.seen = {k: v for k, v in self.seen.items() if v > begin - 60 * FS}
