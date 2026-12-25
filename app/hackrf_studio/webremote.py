"""Remote web view: run the radio from a phone's browser on the home Wi-Fi.

Standard library only (http.server + a small RFC 6455 WebSocket implementation)
plus numpy/scipy, which the app already ships. Nothing here touches Qt.

Threads
-------
* ``RemoteServer.start()`` runs the HTTP server in a daemon thread; every HTTP
  connection gets its own short-lived thread (at most ``MAX_HTTP``), every
  WebSocket client a reader thread (the connection's handler thread) and a
  writer thread, plus one housekeeping thread (state flush, pings, expiry).
* ``push_spectrum`` / ``push_audio`` / ``push_state`` / ``push_presets`` /
  ``push_trackers`` are cheap and never block: they throttle, encode once and
  drop the result into per-client slots that the writer threads send.
* Commands from phones are validated on the server threads and queued; the app
  drains them with ``take_commands()`` on its GUI thread (e.g. from a 30 Hz
  QTimer) and applies them there. Nothing in this module calls back into the
  app's GUI objects.
* ``Controller.presets()`` / ``Controller.trackers()`` are only used as a
  fallback when the app has never called ``push_presets`` / ``push_trackers``,
  and they are called on a server thread. The app should prefer pushing.

Wire format (server -> page)
----------------------------
Text frames are JSON: ``{"type": "hello"|"state"|"error"|"pong"|"bye", ...}``.
Binary frames start with a type byte:

* spectrum ``<BBHddff`` = 1, version 1, n bins, centre Hz, sample rate Hz,
  dB offset, dB per step; then n uint8 (dB = offset + value * step).
* audio ``<BBHI`` = 2, version 1, 0, sample rate; then int16 LE mono PCM.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.server
import ipaddress
import json
import math
import os
import secrets
import socket
import struct
import threading
import time
from collections import deque
from typing import Any, Protocol
from urllib.parse import urlsplit

import numpy as np

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

DEFAULT_PORT = 8765
FREQ_MIN, FREQ_MAX = 1e6, 6e9            # HackRF One tuning range (the app's frequency box uses the same)
BW_MIN, BW_MAX = 100.0, 20e6
DEFAULT_MODES = ("WFM", "NFM", "AM", "USB", "LSB", "CW")
COOKIE = "hrs_session"
WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class Controller(Protocol):
    """What the app may implement. Both methods are optional and are called on
    the server's threads (so return snapshots, don't touch widgets); prefer
    ``RemoteServer.push_presets`` / ``push_trackers`` from the GUI thread."""

    def presets(self) -> list[dict]:  # [{"name", "freq" (Hz), "mode", "group"}]
        ...

    def trackers(self) -> dict:  # {"aircraft": [...], "ships": [...], "drones": [...], "home": {"lat","lon"}}
        ...


# ==========================================================================
# QR code (byte mode, versions 1-10, any ECC level, ISO/IEC 18004)
# ==========================================================================
# version -> {ecl: (ec codewords per block, [(block count, data codewords per block), ...])}
_QR_BLOCKS = {
    1: {"L": (7, [(1, 19)]), "M": (10, [(1, 16)]), "Q": (13, [(1, 13)]), "H": (17, [(1, 9)])},
    2: {"L": (10, [(1, 34)]), "M": (16, [(1, 28)]), "Q": (22, [(1, 22)]), "H": (28, [(1, 16)])},
    3: {"L": (15, [(1, 55)]), "M": (26, [(1, 44)]), "Q": (18, [(2, 17)]), "H": (22, [(2, 13)])},
    4: {"L": (20, [(1, 80)]), "M": (18, [(2, 32)]), "Q": (26, [(2, 24)]), "H": (16, [(4, 9)])},
    5: {"L": (26, [(1, 108)]), "M": (24, [(2, 43)]), "Q": (18, [(2, 15), (2, 16)]), "H": (22, [(2, 11), (2, 12)])},
    6: {"L": (18, [(2, 68)]), "M": (16, [(4, 27)]), "Q": (24, [(4, 19)]), "H": (28, [(4, 15)])},
    7: {"L": (20, [(2, 78)]), "M": (18, [(4, 31)]), "Q": (18, [(2, 14), (4, 15)]), "H": (26, [(4, 13), (1, 14)])},
    8: {"L": (24, [(2, 97)]), "M": (22, [(2, 38), (2, 39)]), "Q": (22, [(4, 18), (2, 19)]),
        "H": (26, [(4, 14), (2, 15)])},
    9: {"L": (30, [(2, 116)]), "M": (22, [(3, 36), (2, 37)]), "Q": (20, [(4, 16), (4, 17)]),
        "H": (24, [(4, 12), (4, 13)])},
    10: {"L": (18, [(2, 68), (2, 69)]), "M": (26, [(4, 43), (1, 44)]), "Q": (24, [(6, 19), (2, 20)]),
         "H": (28, [(6, 15), (2, 16)])},
}
_QR_ALIGN = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
             7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50]}
_QR_ECL_BITS = {"L": 1, "M": 0, "Q": 3, "H": 2}

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_remainder(data: list[int], n_ec: int) -> list[int]:
    gen = [1]
    for i in range(n_ec):     # gen *= (x - a^i), highest degree first
        nxt = gen + [0]
        for j in range(len(gen)):
            nxt[j + 1] ^= _gf_mul(gen[j], _GF_EXP[i])
        gen = nxt
    rem = [0] * n_ec
    for d in data:
        f = d ^ rem[0]
        rem = rem[1:] + [0]
        for j in range(n_ec):
            rem[j] ^= _gf_mul(gen[j + 1], f)
    return rem


def _qr_capacity(version: int, ecl: str) -> int:
    return sum(c * d for c, d in _QR_BLOCKS[version][ecl][1])


def _qr_codewords(data: bytes, version: int, ecl: str) -> list[int]:
    cap = _qr_capacity(version, ecl)
    bits: list[int] = []

    def put(val, n):
        bits.extend((val >> (n - 1 - i)) & 1 for i in range(n))

    put(0b0100, 4)
    put(len(data), 8 if version < 10 else 16)
    for b in data:
        put(b, 8)
    put(0, min(4, cap * 8 - len(bits)))
    put(0, (-len(bits)) % 8)
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < cap:
        words.append(pad)
        pad ^= 0xEC ^ 0x11
    n_ec, groups = _QR_BLOCKS[version][ecl]
    blocks, pos = [], 0
    for count, size in groups:
        for _ in range(count):
            blocks.append(words[pos:pos + size])
            pos += size
    ecs = [_rs_remainder(b, n_ec) for b in blocks]
    out = []
    for i in range(max(len(b) for b in blocks)):
        out.extend(b[i] for b in blocks if i < len(b))
    for i in range(n_ec):
        out.extend(e[i] for e in ecs)
    return out


def _qr_mask_fn(mask: int):
    return [lambda r, c: (r + c) % 2 == 0, lambda r, c: r % 2 == 0, lambda r, c: c % 3 == 0,
            lambda r, c: (r + c) % 3 == 0, lambda r, c: (r // 2 + c // 3) % 2 == 0,
            lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
            lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
            lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0][mask]


def _qr_format_bits(ecl: str, mask: int) -> int:
    data = (_QR_ECL_BITS[ecl] << 3) | mask
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return ((data << 10) | (rem & 0x3FF)) ^ 0x5412


def _qr_version_bits(version: int) -> int:
    rem = version
    for _ in range(12):
        rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
    return (version << 12) | (rem & 0xFFF)


def _qr_build(codewords: list[int], version: int, ecl: str, mask: int) -> list[list[bool]]:
    size = 17 + 4 * version
    m = [[False] * size for _ in range(size)]
    fn = [[False] * size for _ in range(size)]

    def setf(r, c, v):
        m[r][c] = bool(v)
        fn[r][c] = True

    for i in range(size):                         # timing patterns
        setf(6, i, i % 2 == 0)
        setf(i, 6, i % 2 == 0)
    for (r0, c0) in ((3, 3), (3, size - 4), (size - 4, 3)):   # finders + separators
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < size and 0 <= c < size:
                    d = max(abs(dr), abs(dc))
                    setf(r, c, d not in (2, 4))
    al = _QR_ALIGN[version]
    for i, r0 in enumerate(al):
        for j, c0 in enumerate(al):
            if (i == 0 and j == 0) or (i == 0 and j == len(al) - 1) or (i == len(al) - 1 and j == 0):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    setf(r0 + dr, c0 + dc, max(abs(dr), abs(dc)) != 1)
    fmt = _qr_format_bits(ecl, mask)
    bit = [(fmt >> i) & 1 for i in range(15)]
    for i in range(6):
        setf(i, 8, bit[i])
    setf(7, 8, bit[6])
    setf(8, 8, bit[7])
    setf(8, 7, bit[8])
    for i in range(9, 15):
        setf(8, 14 - i, bit[i])
    for i in range(8):
        setf(8, size - 1 - i, bit[i])
    for i in range(8, 15):
        setf(size - 15 + i, 8, bit[i])
    setf(size - 8, 8, True)                       # dark module
    if version >= 7:
        vb = _qr_version_bits(version)
        for i in range(18):
            v = (vb >> i) & 1
            a, b = size - 11 + i % 3, i // 3
            setf(b, a, v)
            setf(a, b, v)
    # data, zigzag from the bottom-right corner
    bits = [(w >> (7 - k)) & 1 for w in codewords for k in range(8)]
    i, right = 0, size - 1
    while right >= 1:
        if right == 6:
            right = 5
        upward = ((right + 1) & 2) == 0
        for vert in range(size):
            r = size - 1 - vert if upward else vert
            for j in range(2):
                c = right - j
                if not fn[r][c]:
                    m[r][c] = bool(bits[i]) if i < len(bits) else False
                    i += 1
        right -= 2
    mf = _qr_mask_fn(mask)
    for r in range(size):
        for c in range(size):
            if not fn[r][c] and mf(r, c):
                m[r][c] = not m[r][c]
    return m


def _qr_penalty(m: list[list[bool]]) -> int:
    """ISO 18004 mask penalty, counted the way Nayuki's reference QR library counts it."""
    size = len(m)
    score = 0

    def add_hist(run, hist):
        if hist[0] == 0:
            run += size            # the light border before the symbol
        hist.pop()
        hist.insert(0, run)

    def finders(hist):
        n = hist[1]
        core = n > 0 and hist[2] == hist[4] == hist[5] == n and hist[3] == n * 3
        return (int(core and hist[0] >= n * 4 and hist[6] >= n)
                + int(core and hist[6] >= n * 4 and hist[0] >= n))

    for line in m + [list(col) for col in zip(*m)]:
        color, run, hist = False, 0, [0] * 7
        for v in line:
            if v == color:
                run += 1
                if run == 5:
                    score += 3
                elif run > 5:
                    score += 1
            else:
                add_hist(run, hist)
                if not color:
                    score += finders(hist) * 40
                color, run = v, 1
        if color:
            add_hist(run, hist)
            run = 0
        add_hist(run + size, hist)
        score += finders(hist) * 40
    for r in range(size - 1):
        for c in range(size - 1):
            v = m[r][c]
            if v == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1]:
                score += 3
    dark = sum(sum(row) for row in m)
    total = size * size
    score += 10 * ((abs(dark * 20 - total * 10) + total - 1) // total - 1)
    return score


def qr_matrix(data: str | bytes, ecl: str = "M", version: int | None = None,
              mask: int | None = None) -> list[list[bool]]:
    """QR code for `data` (UTF-8 for str) in byte mode; True = dark module.
    Smallest version 1-10 that fits unless `version` is given; best mask by the
    standard penalty rules unless `mask` is given. No quiet zone."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    ecl = ecl.upper()
    versions = [version] if version else list(range(1, 11))
    for v in versions:
        if 4 + (8 if v < 10 else 16) + 8 * len(data) <= _qr_capacity(v, ecl) * 8:
            break
    else:
        raise ValueError("data too long for a version 1-10 QR code")
    cw = _qr_codewords(bytes(data), v, ecl)
    if mask is not None:
        return _qr_build(cw, v, ecl, mask)
    best = None
    for k in range(8):
        mat = _qr_build(cw, v, ecl, k)
        p = _qr_penalty(mat)
        if best is None or p < best[0]:
            best = (p, mat)
    return best[1]


def qr_svg(data: str | bytes, scale: int = 6, border: int = 4) -> str:
    m = qr_matrix(data)
    n = len(m) + 2 * border
    path = "".join(f"M{c + border},{r + border}h1v1h-1z" for r, row in enumerate(m)
                   for c, v in enumerate(row) if v)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" width="{n * scale}" '
            f'height="{n * scale}" shape-rendering="crispEdges"><rect width="{n}" height="{n}" fill="#fff"/>'
            f'<path d="{path}" fill="#000"/></svg>')


# ==========================================================================
# helpers
# ==========================================================================
def generate_pin(digits: int = 6) -> str:
    return "".join(secrets.choice("0123456789") for _ in range(digits))


def local_ipv4_addresses() -> list[str]:
    """This PC's LAN IPv4 addresses, the default-route one first (no packets sent)."""
    found: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.254.254.254", 1))    # UDP connect: just picks the outgoing interface
            found.append(s.getsockname()[0])
        finally:
            s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    out = []
    for a in found:
        if a not in out and not a.startswith(("127.", "169.254.", "0.")):
            out.append(a)
    return out


def _num(x, lo, hi) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            and lo <= x <= hi)


def validate_command(msg: Any, modes=DEFAULT_MODES, receivers=(), macros=()) -> dict | None:
    """A clean copy of an app command from a phone, or None if anything is off.

    tune {freq}                 Hz, FREQ_MIN..FREQ_MAX
    mode {mode}                 one of `modes`
    bw {bw}                     Hz, BW_MIN..BW_MAX
    gain {lna?, vga?, amp?}     lna 0..40 (snapped to 8 dB), vga 0..62 (snapped to 2 dB), amp bool
    radio {on}                  start/stop the radio
    receiver {name, on}         name must be a key of the latest state's "receivers"
    preset {freq, mode?, bw?, name?}
    snap {} / mystery {}        nearest signal / go to the strongest and identify it
    macro {index, name}         one of the latest state's "macros"
    night {on}                  overnight log, with the settings last used on the PC
    """
    if not isinstance(msg, dict) or not isinstance(msg.get("cmd"), str):
        return None
    cmd = msg["cmd"]
    if cmd == "tune":
        f = msg.get("freq")
        return {"cmd": "tune", "freq": float(f)} if _num(f, FREQ_MIN, FREQ_MAX) else None
    if cmd == "mode":
        m = msg.get("mode")
        return {"cmd": "mode", "mode": m} if isinstance(m, str) and m in modes else None
    if cmd == "bw":
        b = msg.get("bw")
        return {"cmd": "bw", "bw": float(b)} if _num(b, BW_MIN, BW_MAX) else None
    if cmd == "gain":
        out: dict = {"cmd": "gain"}
        if "lna" in msg:
            if not _num(msg["lna"], 0, 40):
                return None
            out["lna"] = int(msg["lna"] / 8.0 + 0.5) * 8
        if "vga" in msg:
            if not _num(msg["vga"], 0, 62):
                return None
            out["vga"] = int(msg["vga"] / 2.0 + 0.5) * 2
        if "amp" in msg:
            if not isinstance(msg["amp"], bool):
                return None
            out["amp"] = msg["amp"]
        return out if len(out) > 1 else None
    if cmd in ("snap", "mystery"):
        return {"cmd": cmd}
    if cmd == "macro":
        i, name = msg.get("index"), msg.get("name")
        if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(macros) and macros[i] == name:
            return {"cmd": "macro", "index": i, "name": name}
        return None
    if cmd in ("radio", "night"):
        on = msg.get("on")
        return {"cmd": cmd, "on": on} if isinstance(on, bool) else None
    if cmd == "receiver":
        name, on = msg.get("name"), msg.get("on")
        if isinstance(name, str) and name in receivers and isinstance(on, bool):
            return {"cmd": "receiver", "name": name, "on": on}
        return None
    if cmd == "preset":
        f = msg.get("freq")
        if not _num(f, FREQ_MIN, FREQ_MAX):
            return None
        out = {"cmd": "preset", "freq": float(f)}
        if msg.get("mode") is not None:
            if not (isinstance(msg["mode"], str) and msg["mode"] in modes):
                return None
            out["mode"] = msg["mode"]
        if msg.get("bw") is not None:
            if not _num(msg["bw"], BW_MIN, BW_MAX):
                return None
            out["bw"] = float(msg["bw"])
        if msg.get("name") is not None:
            if not isinstance(msg["name"], str):
                return None
            out["name"] = msg["name"][:120]
        return out
    return None


def _jsonable(x, depth=0):
    if depth > 6:
        return None
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in list(x.items())[:2000]}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_jsonable(v, depth + 1) for v in list(x)[:5000]]
    return str(x)


def encode_spectrum(psd_db: np.ndarray, center: float, fs: float, bins: int = 1024) -> bytes:
    """Peak-hold downsample to <= `bins`, quantize to uint8 (0.5 dB steps, wider if needed)."""
    p = np.asarray(psd_db, dtype=np.float32).ravel()
    p = np.where(np.isfinite(p), p, np.nan)
    if p.size == 0 or np.all(np.isnan(p)):
        p = np.full(max(1, min(bins, p.size or 1)), -150.0, np.float32)
    p = np.nan_to_num(p, nan=float(np.nanmin(p)))
    if p.size > bins:
        k = int(math.ceil(p.size / bins))
        pad = (-p.size) % k
        if pad:
            p = np.concatenate([p, np.full(pad, p[-1], np.float32)])
        p = p.reshape(-1, k).max(axis=1)
    lo = float(np.floor(p.min()))
    span = float(p.max()) - lo
    step = 0.5 if span <= 127.5 else span / 255.0
    q = np.clip(np.round((p - lo) / step), 0, 255).astype(np.uint8)
    return struct.pack("<BBHddff", 1, 1, q.size, float(center), float(fs), lo, step) + q.tobytes()


class _AudioResampler:
    """Integer-factor decimator to <= ~16 kHz with a stateful FIR (no clicks between chunks)."""

    TARGET = 16000

    def __init__(self):
        self.rate_in = None

    def process(self, x: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
        from scipy import signal
        if rate != self.rate_in:
            self.rate_in = rate
            self.d = max(1, int(round(rate / self.TARGET)))
            if self.d > 1:
                self.taps = signal.firwin(8 * self.d + 1, 0.9 / self.d)
                self.zi = np.zeros(len(self.taps) - 1)
            self.phase = 0
        if self.d == 1:
            return x, rate
        y = signal.lfilter(self.taps, 1.0, x, zi=self.zi)
        y, self.zi = y
        out = y[self.phase::self.d]
        self.phase = (self.phase - len(x)) % self.d
        return out, int(round(rate / self.d))


# ==========================================================================
# WebSocket client
# ==========================================================================
class _WsClosed(Exception):
    pass


class _WsClient:
    MAX_MESSAGE = 16 * 1024
    IDLE_TIMEOUT = 60.0

    def __init__(self, server: RemoteServer, sock: socket.socket, ip: str, token: str):
        self.srv, self.sock, self.ip, self.token = server, sock, ip, token
        self.send_lock = threading.Lock()
        self.cond = threading.Condition()
        self.text: deque = deque(maxlen=256)
        self.audio: deque = deque(maxlen=50)
        self.spectrum: bytes | None = None
        self.closed = False
        self.audio_on = False
        self.last_rx = time.monotonic()
        self.tokens, self.tok_t = 30.0, time.monotonic()
        self.writer = threading.Thread(target=self._write_loop, daemon=True, name="remote-ws-writer")

    # ---- outgoing
    def _frame(self, opcode: int, payload: bytes) -> bytes:
        n = len(payload)
        if n < 126:
            hdr = struct.pack("!BB", 0x80 | opcode, n)
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x80 | opcode, 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x80 | opcode, 127, n)
        return hdr + payload

    def send_frame(self, opcode: int, payload: bytes):
        data = self._frame(opcode, payload)
        with self.send_lock:
            self.sock.sendall(data)

    def enqueue_text(self, s: str):
        with self.cond:
            self.text.append(s)
            self.cond.notify()

    def enqueue_audio(self, b: bytes):
        with self.cond:
            self.audio.append(b)
            self.cond.notify()

    def set_spectrum(self, b: bytes):
        with self.cond:
            self.spectrum = b
            self.cond.notify()

    def _write_loop(self):
        try:
            while True:
                with self.cond:
                    while not (self.closed or self.text or self.audio or self.spectrum):
                        self.cond.wait(1.0)
                    if self.closed:
                        return
                    if self.text:
                        op, data = 1, self.text.popleft().encode("utf-8")
                    elif self.audio:
                        op, data = 2, self.audio.popleft()
                    else:
                        op, data, self.spectrum = 2, self.spectrum, None
                self.send_frame(op, data)
        except OSError:
            self.close(None)

    def close(self, code: int | None = 1000, reason: str = ""):
        with self.cond:
            if self.closed:
                return
            self.closed = True
            self.cond.notify_all()
        if code is not None:
            try:
                self.sock.settimeout(1.0)
                self.send_frame(8, struct.pack("!H", code) + reason.encode()[:120])
            except OSError:
                pass
        # Close gracefully: stop sending, then read what the phone still sends until it hangs up.
        # Shutting down both ways with unread data makes Windows send a reset, and the phone may
        # then lose the close frame.
        try:
            self.sock.shutdown(socket.SHUT_WR)
            self.sock.settimeout(0.3)
            end = time.monotonic() + 1.0
            while time.monotonic() < end and self.sock.recv(65536):
                pass
        except OSError:
            pass
        try:
            self.sock.shutdown(socket.SHUT_RD)
        except OSError:
            pass

    # ---- incoming
    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            if self.closed:
                raise _WsClosed()
            try:
                chunk = self.sock.recv(n - len(buf))
            except TimeoutError:
                if time.monotonic() - self.last_rx > self.IDLE_TIMEOUT:
                    raise _WsClosed()
                continue
            except OSError:
                raise _WsClosed()
            if not chunk:
                raise _WsClosed()
            buf += chunk
        return bytes(buf)

    def _read_frame(self):
        b0, b1 = self._recv_exact(2)
        fin, rsv, opcode = b0 & 0x80, b0 & 0x70, b0 & 0x0F
        masked, n = b1 & 0x80, b1 & 0x7F
        if rsv or not masked:
            raise ValueError(1002)
        if n == 126:
            n = struct.unpack("!H", self._recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self._recv_exact(8))[0]
        if opcode >= 8 and (n > 125 or not fin):
            raise ValueError(1002)
        if n > self.MAX_MESSAGE:
            raise ValueError(1009)
        key = self._recv_exact(4)
        payload = self._recv_exact(n) if n else b""
        if n:
            arr = np.frombuffer(payload, np.uint8) ^ np.resize(np.frombuffer(key, np.uint8), n)
            payload = arr.tobytes()
        self.last_rx = time.monotonic()
        return bool(fin), opcode, payload

    def run(self):
        self.sock.settimeout(1.0)
        self.writer.start()
        frag_op, frag = None, bytearray()
        try:
            while not self.closed:
                try:
                    fin, op, payload = self._read_frame()
                except ValueError as e:
                    self.close(int(e.args[0]))
                    return
                if op == 8:
                    code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1000
                    self.close(code if 1000 <= code < 5000 and code not in (1005, 1006, 1015) else 1000)
                    return
                if op == 9:
                    self.send_frame(10, payload)
                    continue
                if op == 10:
                    continue
                if op == 0:
                    if frag_op is None:
                        self.close(1002)
                        return
                    frag += payload
                elif op in (1, 2):
                    if frag_op is not None:
                        self.close(1002)
                        return
                    frag_op, frag = op, bytearray(payload)
                else:
                    self.close(1002)
                    return
                if len(frag) > self.MAX_MESSAGE:
                    self.close(1009)
                    return
                if fin:
                    op_done, data = frag_op, bytes(frag)
                    frag_op, frag = None, bytearray()
                    if op_done == 1:
                        try:
                            text = data.decode("utf-8")
                        except UnicodeDecodeError:
                            self.close(1007)
                            return
                        self.srv._on_message(self, text)
        except (_WsClosed, OSError):
            pass
        finally:
            self.close(None)
            self.srv._drop_client(self)

    def take_token(self) -> bool:
        now = time.monotonic()
        self.tokens = min(30.0, self.tokens + (now - self.tok_t) * 20.0)
        self.tok_t = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


# ==========================================================================
# HTTP
# ==========================================================================
_STATIC = {   # url -> (file under web/, content type, needs login)
    "/": ("remote.html", "text/html; charset=utf-8", False),
    "/remote.js": ("remote.js", "text/javascript; charset=utf-8", False),
    "/remote.css": ("remote.css", "text/css; charset=utf-8", False),
    "/favicon.ico": ("app_icon.png", "image/png", False),
    "/app_icon.png": ("app_icon.png", "image/png", False),
    "/map": ("remote_map.html", "text/html; charset=utf-8", True),
    "/remote_map.js": ("remote_map.js", "text/javascript; charset=utf-8", True),
    "/leaflet/leaflet.js": ("leaflet/leaflet.js", "text/javascript; charset=utf-8", True),
    "/leaflet/leaflet.css": ("leaflet/leaflet.css", "text/css; charset=utf-8", True),
}
for _img in ("layers.png", "layers-2x.png", "marker-icon.png", "marker-icon-2x.png", "marker-shadow.png"):
    _STATIC["/leaflet/images/" + _img] = ("leaflet/images/" + _img, "image/png", True)


class _HttpServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # POSIX: rebind right after a restart despite TIME_WAIT. Windows: SO_REUSEADDR would let another
    # program bind the same port, so use SO_EXCLUSIVEADDRUSE there instead (TIME_WAIT doesn't block it).
    allow_reuse_address = os.name != "nt"
    request_queue_size = 16
    MAX_HTTP = 32

    def __init__(self, addr, handler, remote: RemoteServer, family=socket.AF_INET):
        self.address_family = family
        self.remote = remote
        self._slots = threading.BoundedSemaphore(self.MAX_HTTP)
        super().__init__(addr, handler)

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        pass


class _Handler(http.server.BaseHTTPRequestHandler):
    server_version = "HackRFStudioRemote"
    sys_version = ""
    timeout = 15
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    @property
    def remote(self) -> RemoteServer:
        return self.server.remote

    # ---- helpers
    def _host(self) -> str:
        return (self.headers.get("Host") or "").strip()

    def _send(self, code: int, body: bytes = b"", ctype: str = "text/plain; charset=utf-8",
              headers: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        host = self._host()
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; connect-src 'self' ws://" + host +
                         "; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.send_header("Connection", "close")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    def _json(self, code: int, obj, headers=None):
        self._send(code, json.dumps(obj).encode(), "application/json", headers)

    def _token(self) -> str | None:
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == COOKIE and v:
                return v
        return None

    def _session_ok(self) -> bool:
        return self.remote._session_valid(self._token())

    def _origin_ok(self, required: bool) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return not required
        try:
            u = urlsplit(origin)
        except ValueError:
            return False
        return u.scheme == "http" and u.netloc.lower() == self._host().lower()

    # ---- routing
    def do_HEAD(self):
        self._send(405)

    def do_GET(self):
        if not self.remote._host_ok(self._host()):
            return self._send(421, b"Unknown host name")
        path = self.path.split("?", 1)[0]
        if path == "/ws":
            return self._websocket()
        if path == "/api/session":
            if self._session_ok():
                return self._json(200, {"ok": True, "control": self.remote.allow_control})
            return self._json(401, {"ok": False})
        if path == "/api/presets":
            if not self._session_ok():
                return self._json(401, {"ok": False})
            return self._json(200, self.remote._presets_snapshot())
        if path == "/api/trackers":
            if not self._session_ok():
                return self._json(401, {"ok": False})
            return self._json(200, self.remote._trackers_snapshot())
        entry = _STATIC.get(path)
        if entry is None:
            return self._send(404, b"Not found")
        fname, ctype, needs_login = entry
        if needs_login and not self._session_ok():
            if ctype.startswith("text/html"):
                return self._send(303, b"", headers={"Location": "/"})
            return self._send(401, b"Log in first")
        body = self.remote._static(fname)
        if body is None:
            return self._send(404, b"Not found")
        self._send(200, body, ctype)

    def do_POST(self):
        if not self.remote._host_ok(self._host()):
            return self._send(421, b"Unknown host name")
        if not self._origin_ok(required=False):
            return self._send(403, b"Bad origin")
        path = self.path.split("?", 1)[0]
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > 1024:
            return self._send(413, b"Too large")
        body = self.rfile.read(n) if n else b""
        if path == "/api/login":
            try:
                pin = json.loads(body.decode("utf-8")).get("pin")
            except (ValueError, AttributeError, UnicodeDecodeError):
                pin = None
            if not isinstance(pin, str):
                return self._json(400, {"ok": False, "error": "bad request"})
            ok, wait, token = self.remote._login(self.client_address[0], pin)
            if wait:
                return self._json(429, {"ok": False, "error": "too many attempts", "retry": wait},
                                  {"Retry-After": str(int(math.ceil(wait)))})
            if not ok:
                return self._json(403, {"ok": False, "error": "wrong PIN"})
            cookie = (f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; "
                      f"Max-Age={int(self.remote.SESSION_TTL)}")
            return self._json(200, {"ok": True, "control": self.remote.allow_control},
                              {"Set-Cookie": cookie})
        if path == "/api/pair":
            try:
                code = json.loads(body.decode("utf-8")).get("pair")
            except (ValueError, AttributeError, UnicodeDecodeError):
                code = None
            if not isinstance(code, str):
                return self._json(400, {"ok": False, "error": "bad request"})
            ok, wait, token = self.remote._pair(self.client_address[0], code)
            if wait:
                return self._json(429, {"ok": False, "error": "too many attempts", "retry": wait},
                                  {"Retry-After": str(int(math.ceil(wait)))})
            if not ok:
                return self._json(403, {"ok": False, "error": "pairing code used or expired"})
            cookie = (f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; "
                      f"Max-Age={int(self.remote.SESSION_TTL)}")
            return self._json(200, {"ok": True, "control": self.remote.allow_control},
                              {"Set-Cookie": cookie})
        if path == "/api/logout":
            self.remote._logout(self._token())
            return self._json(200, {"ok": True},
                              {"Set-Cookie": f"{COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"})
        self._send(404, b"Not found")

    def _websocket(self):
        h = self.headers
        if (h.get("Upgrade") or "").lower() != "websocket" or "upgrade" not in (h.get("Connection") or "").lower():
            return self._send(400, b"WebSocket only")
        if not self._origin_ok(required=True):
            return self._send(403, b"Bad origin")
        token = self._token()
        if not self.remote._session_valid(token):
            return self._send(401, b"Log in first")
        key = h.get("Sec-WebSocket-Key") or ""
        try:
            ok_key = len(base64.b64decode(key, validate=True)) == 16
        except ValueError:
            ok_key = False
        if h.get("Sec-WebSocket-Version") != "13" or not ok_key:
            return self._send(400, b"Bad handshake", headers={"Sec-WebSocket-Version": "13"})
        client = _WsClient(self.remote, self.connection, self.client_address[0], token)
        if not self.remote._add_client(client):
            return self._send(503, b"Too many clients")
        accept = base64.b64encode(hashlib.sha1(key.encode() + WS_GUID).digest()).decode()
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        self.remote._greet(client)
        client.run()
        self.close_connection = True


# ==========================================================================
# the server
# ==========================================================================
class RemoteServer:
    """HTTP + WebSocket server for the phone page. See the module docstring."""

    SESSION_TTL = 12 * 3600.0
    MAX_SESSIONS = 64
    LOGIN_MAX_FAILS = 5            # per IP within LOGIN_WINDOW before lock-out
    LOGIN_WINDOW = 600.0
    LOGIN_LOCK_BASE = 15.0         # seconds, doubles with each further failure, capped at LOGIN_LOCK_MAX
    LOGIN_LOCK_MAX = 600.0
    GLOBAL_MAX_FAILS = 30          # all IPs together per minute
    STATE_MIN_INTERVAL = 0.2
    PING_INTERVAL = 20.0

    def __init__(self, controller=None, port: int = DEFAULT_PORT, host: str = "0.0.0.0",
                 pin: str = "123456", allow_control: bool = True, max_clients: int = 8,
                 fps: float = 12.0, bins: int = 1024, extra_hosts=()):
        self.controller = controller
        self.port, self.host = int(port), host or "0.0.0.0"
        self.pin = str(pin)
        self.allow_control = bool(allow_control)
        self.max_clients, self.fps, self.bins = int(max_clients), float(fps), int(bins)
        self.extra_hosts = {h.lower() for h in extra_hosts}
        self._lock = threading.RLock()
        self._clients: list[_WsClient] = []
        self._sessions: dict[str, float] = {}
        self._fails: dict[str, list[float]] = {}
        self._lock_until: dict[str, float] = {}
        self._global_fails: deque = deque()
        self._global_lock_until = 0.0
        self._commands: deque = deque(maxlen=256)
        self._state: dict = {}
        self._state_json = ""
        self._state_dirty = False
        self._state_sent = 0.0
        self._presets: list | None = None
        self._trackers: dict | None = None
        self._last_spec = 0.0
        self._resampler = _AudioResampler()
        self._static_cache: dict[str, bytes] = {}
        self._pair_code: tuple[str, float] | None = None
        self._httpd: _HttpServer | None = None
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        hn = socket.gethostname().lower()
        self._hostname = hn.split(".")[0]
        self._names = {"localhost", hn, self._hostname}

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Bind and serve in background threads. Raises OSError if the port is taken."""
        if self._httpd:
            return
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        self._httpd = _HttpServer((self.host, self.port), _Handler, self, family)
        self.port = self._httpd.server_address[1]
        self._stop.clear()
        t1 = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.25},
                              daemon=True, name="remote-http")
        t2 = threading.Thread(target=self._housekeeping, daemon=True, name="remote-housekeeping")
        self._threads = [t1, t2]
        t1.start()
        t2.start()

    def stop(self) -> None:
        self._stop.set()
        httpd, self._httpd = self._httpd, None
        with self._lock:
            clients = list(self._clients)
        for c in clients:
            c.close(1001, "server stopped")
        if httpd:
            httpd.shutdown()
            httpd.server_close()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    @property
    def running(self) -> bool:
        return self._httpd is not None

    def urls(self) -> list[str]:
        if self.host in ("0.0.0.0", "", "::"):
            addrs = local_ipv4_addresses() or ["127.0.0.1"]
        else:
            addrs = [self.host]
        return [f"http://{'[' + a + ']' if ':' in a else a}:{self.port}" for a in addrs]

    def clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def audio_listeners(self) -> int:
        with self._lock:
            return sum(1 for c in self._clients if c.audio_on)

    def set_pin(self, pin: str) -> None:
        """Change the PIN; everybody is logged out."""
        with self._lock:
            self.pin = str(pin)
            self._sessions.clear()
            clients = list(self._clients)
        for c in clients:
            c.enqueue_text(json.dumps({"type": "bye", "reason": "PIN changed"}))
            c.close(4001, "PIN changed")

    def set_allow_control(self, on: bool) -> None:
        self.allow_control = bool(on)
        with self._lock:
            clients = list(self._clients)
        for c in clients:
            self._greet(c)

    # ---------------------------------------------------------------- app -> phones
    def push_spectrum(self, psd_db: np.ndarray, center: float, fs: float) -> None:
        """Call from the GUI timer with the current PSD (dB, DC in the middle).
        Throttled to `fps`; cheap when nobody is connected."""
        now = time.monotonic()
        if now - self._last_spec < 1.0 / self.fps:
            return
        with self._lock:
            clients = [c for c in self._clients if not c.closed]
        if not clients:
            return
        self._last_spec = now
        frame = encode_spectrum(psd_db, center, fs, self.bins)
        for c in clients:
            c.set_spectrum(frame)

    def push_audio(self, samples: np.ndarray, rate: int) -> None:
        """float32 mono audio (-1..1) at `rate` Hz; dropped unless a phone listens."""
        with self._lock:
            clients = [c for c in self._clients if c.audio_on and not c.closed]
        if not clients:
            self._resampler.rate_in = None
            return
        x = np.asarray(samples, dtype=np.float64).ravel()
        if x.size == 0:
            return
        y, out_rate = self._resampler.process(x, int(rate))
        pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
        frame = struct.pack("<BBHI", 2, 1, 0, out_rate) + pcm.tobytes()
        for c in clients:
            c.enqueue_audio(frame)

    def push_state(self, state: dict) -> None:
        """freq, center, mode, bw, lna, vga, amp, running, receivers {name: bool},
        receiver_labels {name: label}, status, modes [...], bws [...] (any subset; merged).
        Sent to phones on change, at most every STATE_MIN_INTERVAL s."""
        clean = _jsonable(dict(state))
        with self._lock:
            self._state.update(clean)
            s = json.dumps({"type": "state", "state": self._state}, sort_keys=True)
            if s != self._state_json:
                self._state_json = s
                self._state_dirty = True
        self._flush_state()

    def push_presets(self, presets: list[dict]) -> None:
        """[{"name", "freq" (Hz), "mode", "group"}] - call from the GUI thread when they change."""
        self._presets = self._clean_presets(presets)

    def push_trackers(self, trackers: dict) -> None:
        """{"aircraft": [...], "ships": [...], "drones": [...], "aprs": [...], "mesh": [...],
        "home": {"lat", "lon"}} - the tracker snapshot() lists as the map tab uses them."""
        self._trackers = _jsonable(trackers)

    def take_commands(self) -> list[dict]:
        """Validated commands from phones since the last call (thread-safe; call on the GUI thread)."""
        with self._lock:
            out = list(self._commands)
            self._commands.clear()
        return out

    # ---------------------------------------------------------------- internals
    def _modes(self):
        m = self._state.get("modes")
        return tuple(m) if isinstance(m, list) and m else DEFAULT_MODES

    def _flush_state(self, force=False):
        now = time.monotonic()
        with self._lock:
            if not self._state_dirty or (not force and now - self._state_sent < self.STATE_MIN_INTERVAL):
                return
            self._state_dirty = False
            self._state_sent = now
            s = self._state_json
            clients = list(self._clients)
        for c in clients:
            c.enqueue_text(s)

    def _greet(self, c: _WsClient):
        c.enqueue_text(json.dumps({"type": "hello", "control": self.allow_control,
                                   "modes": list(self._modes()), "clients": self.clients()}))
        with self._lock:
            s = self._state_json
        if s:
            c.enqueue_text(s)

    def _housekeeping(self):
        last_ping = time.monotonic()
        while not self._stop.wait(0.1):
            self._flush_state()
            now = time.monotonic()
            with self._lock:
                for tok, exp in list(self._sessions.items()):
                    if exp < now:
                        del self._sessions[tok]
                clients = list(self._clients)
            for c in clients:
                if c.token not in self._sessions:
                    c.close(4001, "session expired")
            if now - last_ping > self.PING_INTERVAL:
                last_ping = now
                for c in clients:
                    try:
                        c.send_frame(9, b"hb")
                    except OSError:
                        c.close(None)

    def _add_client(self, c: _WsClient) -> bool:
        with self._lock:
            self._clients = [x for x in self._clients if not x.closed]
            if len(self._clients) >= self.max_clients or self._stop.is_set():
                return False
            self._clients.append(c)
            return True

    def _drop_client(self, c: _WsClient):
        with self._lock:
            if c in self._clients:
                self._clients.remove(c)

    def _on_message(self, c: _WsClient, text: str):
        try:
            msg = json.loads(text)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return
        cmd = msg.get("cmd")
        if cmd == "ping":
            c.enqueue_text(json.dumps({"type": "pong", "t": msg.get("t") if _num(msg.get("t"), 0, 1e15) else None}))
            return
        if cmd == "audio":
            if isinstance(msg.get("on"), bool):
                c.audio_on = msg["on"]
            return
        if not self.allow_control:
            c.enqueue_text(json.dumps({"type": "error", "msg": "View only: control is turned off on the PC"}))
            return
        if not c.take_token():
            return
        recv = self._state.get("receivers")
        macros = self._state.get("macros")
        clean = validate_command(msg, self._modes(), tuple(recv) if isinstance(recv, dict) else (),
                                 macros if isinstance(macros, list) else ())
        if clean is None:
            c.enqueue_text(json.dumps({"type": "error", "msg": "Command not accepted"}))
            return
        with self._lock:
            self._commands.append(clean)

    def _host_ok(self, host: str) -> bool:
        """DNS-rebinding guard: IP literals, localhost, this PC's name, or extra_hosts."""
        h = host.lower()
        if h.startswith("["):
            h = h[1:].split("]", 1)[0]
        elif h.count(":") == 1:
            h = h.split(":", 1)[0]
        if not h:
            return False
        try:
            ipaddress.ip_address(h)
            return True
        except ValueError:
            pass
        if h in self._names or h in self.extra_hosts:
            return True
        first, _, rest = h.partition(".")
        return first == self._hostname and rest in ("local", "lan", "home", "home.arpa", "internal", "localdomain")

    def _session_valid(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            exp = self._sessions.get(token)
            return exp is not None and exp > time.monotonic()

    PAIR_TTL = 600.0

    def new_pair_code(self) -> str:
        """A one-time code for the setup QR (scan = open + log in). Valid 10 minutes, works once;
        a new code replaces the old one."""
        with self._lock:
            self._pair_code = (secrets.token_urlsafe(18), time.monotonic() + self.PAIR_TTL)
            return self._pair_code[0]

    def _pair(self, ip: str, code: str) -> tuple[bool, float, str | None]:
        with self._lock:
            cur = self._pair_code
        now = time.monotonic()
        if cur and now < cur[1] and hmac.compare_digest(code.encode("utf-8"), cur[0].encode("utf-8")):
            with self._lock:
                self._pair_code = None                   # single use
            return self._login(ip, self.pin)
        # a wrong or stale code counts as a failed login (same lockout rules)
        return self._login(ip, "\x00" + secrets.token_hex(8))

    def _login(self, ip: str, pin: str) -> tuple[bool, float, str | None]:
        """(ok, seconds to wait if locked out, session token)."""
        now = time.monotonic()
        with self._lock:
            wait = max(self._lock_until.get(ip, 0.0), self._global_lock_until) - now
            if wait > 0:
                return False, wait, None
            ok = hmac.compare_digest(pin.encode("utf-8"), self.pin.encode("utf-8"))
            if ok:
                self._fails.pop(ip, None)
                tok = secrets.token_hex(16)
                if len(self._sessions) >= self.MAX_SESSIONS:
                    oldest = min(self._sessions, key=self._sessions.get)
                    del self._sessions[oldest]
                self._sessions[tok] = now + self.SESSION_TTL
                return True, 0.0, tok
            fails = [t for t in self._fails.get(ip, []) if now - t < self.LOGIN_WINDOW] + [now]
            self._fails[ip] = fails
            if len(fails) >= self.LOGIN_MAX_FAILS:
                extra = len(fails) - self.LOGIN_MAX_FAILS
                self._lock_until[ip] = now + min(self.LOGIN_LOCK_MAX, self.LOGIN_LOCK_BASE * 2 ** extra)
            self._global_fails.append(now)
            while self._global_fails and now - self._global_fails[0] > 60.0:
                self._global_fails.popleft()
            if len(self._global_fails) >= self.GLOBAL_MAX_FAILS:
                self._global_lock_until = now + 60.0
            return False, 0.0, None

    def _logout(self, token: str | None):
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def _static(self, fname: str) -> bytes | None:
        body = self._static_cache.get(fname)
        if body is None:
            try:
                with open(os.path.join(WEB_DIR, *fname.split("/")), "rb") as f:
                    body = f.read()
            except OSError:
                return None
            self._static_cache[fname] = body
        return body

    @staticmethod
    def _clean_presets(presets) -> list[dict]:
        out = []
        for p in list(presets or [])[:5000]:
            if not isinstance(p, dict):
                continue
            f = p.get("freq")
            if not _num(f, FREQ_MIN, FREQ_MAX):
                continue
            out.append({"name": str(p.get("name") or "")[:160], "freq": float(f),
                        "mode": str(p.get("mode") or "")[:16], "group": str(p.get("group") or "")[:80]})
        return out

    def _presets_snapshot(self) -> list[dict]:
        if self._presets is None and self.controller is not None and hasattr(self.controller, "presets"):
            try:
                self._presets = self._clean_presets(self.controller.presets())
            except Exception:
                return []
        return self._presets or []

    def _trackers_snapshot(self) -> dict:
        if self._trackers is not None:
            return self._trackers
        if self.controller is not None and hasattr(self.controller, "trackers"):
            try:
                return _jsonable(self.controller.trackers()) or {}
            except Exception:
                return {}
        return {}
