"""US railroad End-of-Train (EOT) and Head-of-Train (HOT) telemetry.  Receive only.

The EOT device on the last car reports brake-pipe pressure, motion, the marker
light and its battery on 457.9375 MHz; the HOT unit in the locomotive talks to
it on 452.9375 MHz (status requests, emergency brake commands).

Over the air (as described by the open-source decoders pyEOT and softEOT and
the AAR S-9152 summaries they cite; see UNVERIFIED below):

* narrowband FM carrying Bell 202-style AFSK: 1200 baud, mark 1200 Hz = 1,
  space 1800 Hz = 0, plain NRZ;
* bit sync: 69 bits of alternating 0/1;
* frame sync: the 11-bit Barker code 11100010010;
* a 63-bit BCH(63,45) code word (45 data bits, 18 check bits, generator
  octal 1701317, corrects up to 3 bit errors) and one dummy bit.

EOT data block (bit 0 sent first; every field is sent least significant bit first):

    0-1   chaining bits            2-3   battery condition (0 n/a, 1 very low, 2 low, 3 OK)
    4-6   message type             7-23  unit address (17 bits)
    24-30 brake pipe pressure psig 31-37 battery charge (0-127 -> 0-100 %)
    38    spare                    39    valve circuit status (1 = OK)
    40    confirmation indicator   41    turbine status
    42    motion detected          43    marker light battery weak
    44    marker light on

Arm status: message type 7 is the arming sequence ("Arming" until the
confirmation bit is set, then "Armed"); anything else is "Normal".

HOT data block: 0-1 chaining, 2-4 message type, 5-21 unit address, 22-29
command (EMERGENCY or STATUS_REQUEST), 30-44 spare.

UNVERIFIED (no real capture was available while writing this):
* the bit order inside the BCH code word (first bit sent = highest power of x
  here) and whether the dummy bit comes after it;
* the HOT block layout and the two command codes (they are each other's bit
  reversal, so a bit-order mistake swaps them);
* the meaning of EOT message types other than 7.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .acars import Channelizer
from .acars import plan_tuning as _plan
from .afsk import AfskDemod, afsk_modulate
from .rxqueue import QueuedReceiver, fm_discriminate

__all__ = ["EotReceiver", "EotTracker", "eot_modulate", "plan_tuning", "encode_frame", "decode_codeword",
           "data_bits", "parse_data", "bch_encode", "bch_correct", "EOT_FREQ", "HOT_FREQ", "sim_burst",
           "example_fields"]

EOT_FREQ = 457.9375e6           # rear (EOT) -> front
HOT_FREQ = 452.9375e6           # front (HOT) -> rear
FREQS = {"EOT": EOT_FREQ, "HOT": HOT_FREQ}

BAUD = 1200.0
MARK = 1200.0                   # bit 1
SPACE = 1800.0                  # bit 0
PREAMBLE_BITS = 69
BARKER = "11100010010"
SYNC = "10101010" + BARKER       # the last 8 bit-sync bits + frame sync, matched exactly
DATA_BITS = 45
CHECK_BITS = 18
CW_BITS = DATA_BITS + CHECK_BITS  # 63
BCH_GEN = 0o1701317              # BCH(63,45), t = 3
DEVIATION_HZ = 2500.0
DEDUPE_S = 1.0

BATTERY_CONDITION = {0: "N/A", 1: "Very low", 2: "Low", 3: "OK"}
HOT_EMERGENCY = 0b01010101
HOT_STATUS_REQUEST = 0b10101010
HOT_COMMANDS = {HOT_EMERGENCY: "Emergency brake", HOT_STATUS_REQUEST: "Status request"}

EOT_LAYOUT = [("chaining", 0, 2), ("battery_condition", 2, 2), ("message_type", 4, 3), ("unit_address", 7, 17),
              ("pressure_psi", 24, 7), ("battery_charge", 31, 7), ("spare", 38, 1), ("valve_circuit_ok", 39, 1),
              ("confirm", 40, 1), ("turbine", 41, 1), ("motion", 42, 1), ("marker_battery_weak", 43, 1),
              ("marker_light", 44, 1)]
HOT_LAYOUT = [("chaining", 0, 2), ("message_type", 2, 3), ("unit_address", 5, 17), ("command", 22, 8),
              ("spare", 30, 15)]


def plan_tuning(kinds=("EOT", "HOT"), rates=(2e6, 4e6, 8e6, 10e6)) -> tuple[float, float, list[dict]]:
    """(centre, sample rate, channels) for the chosen links.  One link fits 2 Msps;
    EOT and HOT together (5 MHz apart) need 8 Msps.  Channels are dicts with kind,
    freq and freq_offset (from the centre)."""
    chans = [{"kind": k, "freq": FREQS[k]} for k in kinds]
    return _plan(chans, rates, dc_guard=100e3)


# ---------------------------------------------------------------------------
# BCH(63,45)
# ---------------------------------------------------------------------------
def _polymod(v: int, g: int = BCH_GEN) -> int:
    gl = g.bit_length()
    while v.bit_length() >= gl:
        v ^= g << (v.bit_length() - gl)
    return v


def _bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | (int(b) & 1)
    return v


def _int_to_bits(v: int, n: int) -> list[int]:
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def bch_encode(data45) -> list[int]:
    """45 data bits -> 63-bit systematic code word (data, then 18 check bits)."""
    if len(data45) != DATA_BITS:
        raise ValueError("need 45 data bits")
    d = _bits_to_int(data45)
    return list(data45) + _int_to_bits(_polymod(d << CHECK_BITS), CHECK_BITS)


_SYN_TABLE: dict[int, int] | None = None


def _syndrome_table(max_w: int = 3) -> dict[int, int]:
    global _SYN_TABLE
    if _SYN_TABLE is None:
        single = [_polymod(1 << i) for i in range(CW_BITS)]
        t: dict[int, int] = {}
        for i in range(CW_BITS):
            t[single[i]] = 1 << i
            for j in range(i + 1, CW_BITS):
                s2 = single[i] ^ single[j]
                t.setdefault(s2, (1 << i) | (1 << j))
                if max_w >= 3:
                    for k in range(j + 1, CW_BITS):
                        t.setdefault(s2 ^ single[k], (1 << i) | (1 << j) | (1 << k))
        _SYN_TABLE = t
    return _SYN_TABLE


def bch_correct(cw63, max_errors: int = 2) -> tuple[list[int] | None, int]:
    """Check and correct a 63-bit code word.  Returns (corrected bits, bits fixed) or
    (None, -1) when it has more errors than max_errors (0..3)."""
    v = _bits_to_int(cw63)
    s = _polymod(v)
    if s == 0:
        return list(cw63), 0
    if max_errors <= 0:
        return None, -1
    e = _syndrome_table().get(s)
    if e is None:
        return None, -1
    w = bin(e).count("1")
    if w > max_errors:
        return None, -1
    return _int_to_bits(v ^ e, CW_BITS), w


# ---------------------------------------------------------------------------
# fields
# ---------------------------------------------------------------------------
def _get(bits, start, n) -> int:
    return sum(int(bits[start + k]) << k for k in range(n))           # LSB first


def _put(bits, start, n, value) -> None:
    value = int(value)
    if value < 0 or value >= (1 << n):
        raise ValueError(f"value {value} doesn't fit in {n} bits")
    for k in range(n):
        bits[start + k] = (value >> k) & 1


def example_fields(kind: str = "EOT", k: int = 0) -> dict:
    if kind == "HOT":
        return {"unit_address": 12345 + k, "command": HOT_STATUS_REQUEST if k % 3 else HOT_EMERGENCY,
                "message_type": 1, "chaining": 3}
    return {"unit_address": 12345 + (k % 3), "pressure_psi": 88 - (k % 5), "battery_condition": 3,
            "battery_charge": 120 - k % 7, "message_type": 7 if k % 4 == 0 else 0, "confirm": int(k % 8 == 4),
            "motion": int(k % 2 == 1), "marker_light": 1, "marker_battery_weak": 0, "turbine": 1,
            "valve_circuit_ok": 1, "chaining": 3}


def data_bits(fields: dict, kind: str = "EOT") -> list[int]:
    """Field values (raw integers, names as in EOT_LAYOUT / HOT_LAYOUT) -> 45 data bits."""
    bits = [0] * DATA_BITS
    layout = HOT_LAYOUT if kind == "HOT" else EOT_LAYOUT
    for name, start, n in layout:
        v = fields.get(name, 0)
        if name == "pressure_psi":
            v = int(round(float(v)))
        _put(bits, start, n, int(v))
    return bits


def parse_data(bits, kind: str = "EOT") -> dict:
    """45 data bits -> a field dict with readable values."""
    if kind == "HOT":
        f = {name: _get(bits, s, n) for name, s, n in HOT_LAYOUT}
        f["command_name"] = HOT_COMMANDS.get(f["command"], f"Unknown (0x{f['command']:02X})")
        f["emergency"] = f["command"] == HOT_EMERGENCY
        return f
    f = {name: _get(bits, s, n) for name, s, n in EOT_LAYOUT}
    f["battery_charge_pct"] = round(100.0 * f["battery_charge"] / 127.0, 1)
    f["battery"] = BATTERY_CONDITION[f["battery_condition"]]
    f["arm_status"] = ("Armed" if f["confirm"] else "Arming") if f["message_type"] == 7 else "Normal"
    for b in ("valve_circuit_ok", "confirm", "turbine", "motion", "marker_battery_weak", "marker_light"):
        f[b] = bool(f[b])
    f["emergency"] = False
    return f


def encode_frame(fields: dict, kind: str = "EOT") -> list[int]:
    """Whole over-the-air bit sequence: bit sync, frame sync, code word, dummy bit."""
    pre = [(i + 0) % 2 for i in range(PREAMBLE_BITS)]                 # 0101...0 (69 bits)
    return pre + [int(c) for c in BARKER] + bch_encode(data_bits(fields, kind)) + [0]


def decode_codeword(cw63, kind: str = "EOT", max_errors: int = 2) -> dict | None:
    bits, nfix = bch_correct(cw63, max_errors)
    if bits is None:
        return None
    f = parse_data(bits[:DATA_BITS], kind)
    f["corrected_bits"] = nfix
    f["raw"] = f"{_bits_to_int(bits):016x}"
    return f


# ---------------------------------------------------------------------------
# modulator (tests, simulator)
# ---------------------------------------------------------------------------
def eot_modulate(fields: dict | None = None, fs: float = 2e6, offset_hz: float = 0.0, kind: str = "EOT",
                 bits=None, deviation_hz: float = DEVIATION_HZ, amplitude: float = 1.0, lead_s: float = 0.02,
                 tail_s: float = 0.02, phase: float = 0.0, noise_rms: float = 0.0, rng=None,
                 baud: float = BAUD) -> np.ndarray:
    """Complex IQ at fs of one EOT/HOT transmission (narrowband FM of 1200-baud AFSK)
    at offset_hz, with lead_s/tail_s of unmodulated carrier around it (the radio keys
    up a little before the data).  bits overrides the frame (e.g. a corrupted one)."""
    fs = float(fs)
    frame = list(bits) if bits is not None else encode_frame(fields or example_fields(kind), kind)
    audio = afsk_modulate(frame, fs, baud, MARK, SPACE)
    lead = int(round(lead_s * fs))
    tail = int(round(tail_s * fs))
    a = np.concatenate([np.zeros(lead), audio, np.zeros(tail)])
    inst = offset_hz + deviation_hz * a
    ph = phase + 2 * math.pi * np.cumsum(inst) / fs
    out = (amplitude * np.exp(1j * ph)).astype(np.complex64)
    if noise_rms > 0:
        rng = rng or np.random.default_rng()
        out += ((noise_rms / math.sqrt(2)) * (rng.standard_normal(out.size)
                                              + 1j * rng.standard_normal(out.size))).astype(np.complex64)
    return out


def sim_burst(fs: float, k: int = 0, kind: str | None = None) -> np.ndarray:
    """Simulator: a decodable EOT (even k) or HOT (odd k) burst at 0 Hz."""
    kind = kind or ("EOT" if k % 2 == 0 else "HOT")
    return eot_modulate(example_fields(kind, k // 2), fs, 0.0, kind)


# ---------------------------------------------------------------------------
# receiver
# ---------------------------------------------------------------------------
class _EotChannel:
    def __init__(self, fs: float, cfg: dict, max_errors: int):
        self.fs = fs
        self.cfg = dict(cfg)
        self.kind = cfg.get("kind", "EOT")
        self.freq = float(cfg.get("freq", FREQS.get(self.kind, 0.0)))
        self.max_errors = max_errors
        self.reset()
        self.floor: float | None = None
        self.counts = {"frames": 0, "bch_errors": 0, "corrected": 0}

    def reset(self):
        self.demod = AfskDemod(self.fs, BAUD, MARK, SPACE)
        self.buf = ""
        self.recent: list[float] = []            # block powers around the frame

    def feed(self, z: np.ndarray, d: np.ndarray, wall: float, recent: dict) -> list[dict]:
        p = float(np.mean(z.real.astype(np.float64) ** 2 + z.imag.astype(np.float64) ** 2)) + 1e-20
        if self.floor is None:
            self.floor = p
        elif p < self.floor:
            self.floor = 0.5 * self.floor + 0.5 * p
        else:
            self.floor *= 1.002                   # rises slowly while a carrier is up
        self.recent = (self.recent + [p])[-8:]
        bits = self.demod.process(d * (self.fs / (2 * math.pi)))
        if not bits:
            return []
        self.buf += "".join("1" if b else "0" for b in bits)
        out = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                self.buf = self.buf[-(len(SYNC) - 1):]
                break
            s = i + len(SYNC)
            if len(self.buf) < s + CW_BITS:
                self.buf = self.buf[i:]
                break
            cw = [int(c) for c in self.buf[s:s + CW_BITS]]
            f = decode_codeword(cw, self.kind, self.max_errors)
            sig = max(self.recent)
            snr = 10 * math.log10(sig / self.floor) if self.floor else None
            if f is not None and f["corrected_bits"] and (snr is None or snr < 6.0):
                f = None                          # corrections on a noise-level signal: don't trust
            if f is None:
                self.counts["bch_errors"] += 1
                self.buf = self.buf[i + 1:]
                continue
            self.buf = self.buf[s + CW_BITS:]
            self.counts["frames"] += 1
            if f["corrected_bits"]:
                self.counts["corrected"] += 1
            key = (self.kind, f["raw"])
            if wall - recent.get(key, -1e9) < DEDUPE_S:
                continue
            recent[key] = wall
            ev = {"time": wall, "kind": self.kind, "freq": self.freq,
                  "rssi_db": round(10 * math.log10(sig), 1), "snr_db": None if snr is None else round(snr, 1)}
            ev.update(f)
            out.append(ev)
        return out


class EotReceiver(QueuedReceiver):
    """EOT/HOT receiver for one or both links inside the IQ stream.

    channels: [{"kind": "EOT"|"HOT", "freq": Hz, "freq_offset": Hz from the IQ centre}]
    (plan_tuning makes them).  take_events() returns one dict per decoded frame:
    time, kind, freq, unit_address, pressure_psi, motion, marker_light, battery,
    battery_charge_pct, arm_status, emergency, message_type, corrected_bits, raw,
    rssi_db, snr_db (HOT frames: command, command_name, emergency)."""

    THREAD_NAME = "eot"

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True, max_errors: int = 2):
        super().__init__(fs, threaded)
        if not channels:
            raise ValueError("no channels")
        for c in channels:
            if abs(float(c.get("freq_offset", 0.0))) > 0.48 * self.fs:
                raise ValueError(f"channel {c.get('freq')} is outside the tuned band")
        self.chz = Channelizer(self.fs, [float(c.get("freq_offset", 0.0)) for c in channels])
        self.fs_ch = self.chz.fs_out
        self.channels = [_EotChannel(self.fs_ch, c, max_errors) for c in channels]
        self._prev = np.zeros(len(channels), np.complex64)
        self._recent: dict = {}
        self._start_thread()

    def _reset(self) -> None:
        self.chz.reset()
        self._prev[:] = 0
        for ch in self.channels:
            ch.reset()

    def _work(self, x: np.ndarray, wall: float) -> None:
        y = self.chz.process(x)
        if not y.shape[1]:
            return
        d, self._prev = fm_discriminate(y, self._prev)
        out = []
        for i, ch in enumerate(self.channels):
            out += ch.feed(y[i], d[i], wall, self._recent)
        if len(self._recent) > 200:
            self._recent = {k: t for k, t in self._recent.items() if wall - t < DEDUPE_S}
        self._emit(out)

    def stats(self) -> dict:
        st = self.base_stats()
        st["channels"] = [dict(ch.counts, kind=ch.kind, freq=ch.freq,
                               noise_floor_dbfs=None if ch.floor is None else round(10 * math.log10(ch.floor), 1))
                          for ch in self.channels]
        for k in ("frames", "bch_errors", "corrected"):
            st[k] = sum(ch.counts[k] for ch in self.channels)
        return st


# ---------------------------------------------------------------------------
# tracker (GUI side)
# ---------------------------------------------------------------------------
class EotTracker:
    """Units heard (keyed by EOT/HOT + unit address) and a frame log."""

    MAX_LOG = 5000

    def __init__(self):
        import threading
        from collections import deque
        self.lock = threading.RLock()
        self.units: dict[tuple, dict] = {}
        self.log = deque(maxlen=self.MAX_LOG)
        self.version = 0
        self.seq = 0
        self.counts = {"frames": 0, "EOT": 0, "HOT": 0, "emergency": 0}

    def handle(self, ev: dict) -> None:
        with self.lock:
            self.seq += 1
            e = dict(ev)
            e["seq"] = self.seq
            e.setdefault("time", time.time())
            kind = e.get("kind", "EOT")
            self.counts["frames"] += 1
            self.counts[kind] = self.counts.get(kind, 0) + 1
            if e.get("emergency"):
                self.counts["emergency"] += 1
            self.log.append(e)
            k = (kind, e.get("unit_address"))
            u = self.units.get(k)
            if u is None:
                u = {"key": k, "kind": kind, "unit_address": e.get("unit_address"), "first_seen": e["time"],
                     "count": 0}
                self.units[k] = u
            u.update({f: v for f, v in e.items() if f not in ("seq", "time", "key")})
            u["last_seen"] = e["time"]
            u["count"] += 1
            self.version += 1

    def snapshot(self) -> dict:
        with self.lock:
            units = sorted((dict(u) for u in self.units.values()), key=lambda u: -u.get("last_seen", 0))
            return {"units": units, "log": list(self.log), "counts": dict(self.counts), "version": self.version}

    def clear(self) -> None:
        with self.lock:
            self.units.clear()
            self.log.clear()
            self.counts = dict.fromkeys(self.counts, 0)
            self.version += 1
