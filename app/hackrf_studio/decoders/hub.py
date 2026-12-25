"""Runs the decoders on the radio thread and hands their output to the GUI.

The GUI picks which decoders are on (`set_enabled`); the radio thread feeds
them after each block (`process`) and the GUI collects new lines with
`take_events()` from its timer.
"""
from __future__ import annotations

import collections
import threading
import time
import traceback
from dataclasses import dataclass, field

from ..dsp import AUDIO_RATE, CW_PITCH
from .ais import AisTracker
from .aprs import SYMBOLS, AprsDecoder
from .ft8 import Ft8Decoder
from .morse import MorseDecoder
from .rds import RdsDecoder
from .rtty import RttyDecoder
from .same import SameDecoder
from .sstv import SstvDecoder
from .tones import DtmfDecoder, ToneDecoder
from .vor import NEED_HZ, VorDecoder
from .wefax import WefaxDecoder

ALL = ["RDS", "TONES", "DTMF", "APRS", "SAME", "CW", "FT8", "RTTY", "SSTV", "FAX", "VOR"]

LABELS = {
    "RDS": "RDS (FM station name, song)",
    "TONES": "CTCSS / DCS tone codes",
    "DTMF": "DTMF keypad digits",
    "APRS": "APRS packets (to the map)",
    "SAME": "SAME weather alerts",
    "CW": "Morse code",
    "FT8": "FT8 ham messages",
    "RTTY": "Radioteletype (RTTY)",
    "SSTV": "Slow-scan TV pictures",
    "FAX": "Weather fax charts",
    "VOR": "VOR beacon direction",
}

# listening modes each decoder works in
MODES_FOR = {
    "RDS": {"WFM"},
    "TONES": {"NFM"},
    "APRS": {"NFM"},
    "SAME": {"NFM"},
    "DTMF": {"NFM", "AM", "USB", "LSB"},
    "CW": {"CW", "AM", "USB", "LSB", "NFM"},
    "FT8": {"USB"},
    "RTTY": {"USB", "LSB"},
    "SSTV": {"USB", "LSB", "NFM"},
    "FAX": {"USB"},
    "VOR": {"AM"},
}

# what is switched on when you pick a mode (a preset can add its own decoder)
AUTO = {"WFM": {"RDS"}, "NFM": {"TONES", "DTMF"}, "CW": {"CW"}}


def auto_decoders(mode: str, extra: str | None = None) -> set[str]:
    out = set(AUTO.get(mode, set()))
    if extra in ALL and mode in MODES_FOR[extra]:
        out.add(extra)
    return out


@dataclass
class Station:
    call: str
    lat: float
    lon: float
    symbol: str = ""
    kind: str = ""
    text: str = ""
    speed_mph: float | None = None
    course: int | None = None
    via: str = ""
    packets: int = 0
    last_seen: float = 0.0
    trail: list = field(default_factory=list)


class AprsTracker:
    """APRS stations and objects that sent a position (for the map)."""

    def __init__(self):
        self.stations: dict[str, Station] = {}
        self.lock = threading.Lock()
        self.expire_s = 60 * 60.0

    def handle(self, pkt: dict, now: float | None = None) -> None:
        a = pkt.get("aprs") or {}
        if "lat" not in a:
            return
        now = time.time() if now is None else now
        call = a.get("name") or pkt["src"]
        with self.lock:
            s = self.stations.get(call)
            if s is None:
                s = self.stations[call] = Station(call, a["lat"], a["lon"])
            s.lat, s.lon = a["lat"], a["lon"]
            s.symbol = a.get("table", "/") + a.get("symbol", "")
            s.kind = SYMBOLS.get(a.get("symbol", ""), "")
            if a.get("weather"):
                s.kind = "Weather station"
            s.text = a.get("text", "") or s.text
            s.speed_mph = round(a["speed_kt"] * 1.15078) if a.get("speed_kt") else None
            s.course = a.get("course")
            s.via = ",".join(pkt.get("path", []))
            s.packets += 1
            s.last_seen = now
            p = (round(s.lat, 5), round(s.lon, 5))
            if not s.trail or s.trail[-1] != p:
                s.trail.append(p)
                del s.trail[:-200]

    def snapshot(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        with self.lock:
            for k in [k for k, s in self.stations.items() if now - s.last_seen > self.expire_s]:
                del self.stations[k]
            out = [{"call": s.call, "lat": s.lat, "lon": s.lon, "symbol": s.symbol, "kind": s.kind,
                    "text": s.text, "speed": s.speed_mph, "course": s.course, "via": s.via,
                    "packets": s.packets, "age": round(now - s.last_seen), "trail": list(s.trail)}
                   for s in self.stations.values()]
        out.sort(key=lambda d: d["age"])
        return out

    def clear(self):
        with self.lock:
            self.stations.clear()


class DecoderHub:
    def __init__(self):
        self.enabled: frozenset[str] = frozenset()
        self.active: dict[str, object] = {}
        self._built_for = None
        self._events: collections.deque = collections.deque(maxlen=2000)
        self._lock = threading.Lock()
        self.aprs = AprsTracker()
        self.ais = AisTracker()
        self.state: dict[str, str] = {}      # latest RDS name/text, tone code, ... for the GUI
        self._failed: set[str] = set()
        self.plugins: dict[str, object] = {}  # key -> plugins.Plugin that is switched on
        self._cost: dict[str, list] = {}      # plugin key -> [seconds of radio, seconds it took]

    # ---- GUI thread ---------------------------------------------------------
    def set_enabled(self, names) -> None:
        self.enabled = frozenset(n for n in names if n in ALL or n in self.plugins)

    def add_plugin(self, p) -> None:
        self.plugins = {**self.plugins, p.key: p}       # replaced, not changed: the radio thread reads it
        self._failed.discard(p.key)

    def remove_plugin(self, key: str) -> None:
        self.enabled = self.enabled - {key}
        self.plugins = {k: p for k, p in self.plugins.items() if k != key}

    def take_events(self) -> list[tuple]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out

    # ---- radio thread -------------------------------------------------------
    def emit(self, kind: str, text: str, /, **kw) -> None:
        now = time.time()
        if kind == "RDS":
            if "ps" in kw:
                self.state["rds_ps"] = kw["ps"]
            if "rt" in kw:
                self.state["rds_rt"] = kw["rt"]
            if "pi" in kw:
                self.state["rds_pi"] = text
        elif kind == "Tones":
            self.state["tone"] = text
        elif kind == "APRS" and "packet" in kw:
            self.aprs.handle(kw["packet"], now)
        elif kind == "AIS" and "message" in kw:
            pass                              # the AIS receiver fills its tracker itself
        with self._lock:
            self._events.append((now, kind, text, kw))

    def reset(self) -> None:
        """Forget decoder state (after a retune)."""
        self._built_for = None
        self.state.clear()

    def start_fax(self) -> None:
        """Draw a weather fax from here on, without waiting for the next start signal."""
        dec = self.active.get("FAX")
        if dec is not None:
            dec.start_now = True

    def _drop_all(self) -> None:
        for dec in self.active.values():
            if hasattr(dec, "finish"):          # hands over the text or picture it was working on
                dec.finish()
        self.active = {}

    def _build(self, demod) -> None:
        self._drop_all()
        self.state.clear()
        mode, rate = demod.mode, demod.if_rate
        plugins = self.plugins
        for name in self.enabled:
            if name in plugins:
                self._build_plugin(plugins[name], mode, rate)
                continue
            if mode not in MODES_FOR.get(name, ()):
                continue
            if name == "RDS":
                self.active[name] = RdsDecoder(rate, self.emit)
            elif name == "TONES":
                self.active[name] = ToneDecoder(rate, self.emit)
            elif name == "APRS":
                self.active[name] = AprsDecoder(rate, self.emit)
            elif name == "SAME":
                self.active[name] = SameDecoder(rate, self.emit)
            elif name == "DTMF":
                self.active[name] = DtmfDecoder(AUDIO_RATE, self.emit)
            elif name == "CW":
                self.active[name] = MorseDecoder(AUDIO_RATE, self.emit, tone=CW_PITCH if mode == "CW" else None)
            elif name == "VOR":
                if demod.bandwidth < NEED_HZ:
                    self.emit("VOR", "Set the bandwidth to 25 kHz to read the direction from this beacon")
                else:
                    self.active[name] = VorDecoder(rate, AUDIO_RATE, self.emit)
            else:
                self.active[name] = {"FT8": Ft8Decoder, "RTTY": RttyDecoder, "SSTV": SstvDecoder,
                                     "FAX": WefaxDecoder}[name](AUDIO_RATE, self.emit)
        self._built_for = (id(demod), mode, demod.bandwidth, self.enabled)

    def _build_plugin(self, p, mode: str, rate: float) -> None:
        if mode not in p.modes or p.key in self._failed:
            return
        try:
            dec = p.decoder(AUDIO_RATE if p.input == "audio" else rate,
                            lambda text, *_: self.emit(p.name, " ".join(str(text).split())[:500]))
        except Exception as e:  # noqa: BLE001 - someone else's code
            self._plugin_failed(p, f"{type(e).__name__}: {e}")
            return
        self._cost[p.key] = [0.0, 0.0]
        self.active[p.key] = dec

    def _plugin_failed(self, p, why: str) -> None:
        self.active.pop(p.key, None)
        self._failed.add(p.key)
        self.emit("Error", f"Plugin {p.name} stopped: {why}")

    def _run_plugin(self, p, dec, demod, audio) -> None:
        x = {"audio": audio, "fm": demod.mpx, "iq": demod.channel}[p.input]
        if x is None or not x.size:
            return
        t = time.perf_counter()
        try:
            dec.process(x.copy())               # its own copy, so it can't change what others hear
        except Exception as e:  # noqa: BLE001
            self._plugin_failed(p, f"{type(e).__name__}: {e}")
            return
        c = self._cost[p.key]
        c[0] += x.size / (AUDIO_RATE if p.input == "audio" else demod.if_rate)
        c[1] += time.perf_counter() - t
        if c[0] >= 5.0:
            if c[1] > 0.5 * c[0]:
                self._plugin_failed(p, "it is too slow and would hold up the radio")
            self._cost[p.key] = [0.0, 0.0]

    def process(self, demod, audio) -> None:
        if not self.enabled:
            if self.active:
                self._drop_all()
                self._built_for = None
            return
        key = (id(demod), demod.mode, demod.bandwidth, self.enabled)
        if key != self._built_for:
            self._build(demod)
        mpx = demod.mpx
        plugins = self.plugins
        for name, dec in list(self.active.items()):
            if name.startswith("plugin:"):
                if name in plugins:
                    self._run_plugin(plugins[name], dec, demod, audio)
                continue
            try:
                if name in ("RDS", "TONES", "APRS", "SAME"):
                    if mpx is not None:
                        dec.process(mpx)
                elif name == "VOR":
                    dec.process(demod.envelope)
                    dec.ident(audio, demod.audio_gain)
                elif name in ("CW", "FT8"):
                    dec.process(audio, demod.audio_gain)
                else:
                    dec.process(audio)
            except Exception as e:      # a decoder bug must not stop the radio
                del self.active[name]
                if name not in self._failed:
                    self._failed.add(name)
                    traceback.print_exc()
                    self.emit("Error", f"{name} decoder stopped: {type(e).__name__}: {e}")
