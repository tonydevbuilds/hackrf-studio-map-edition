"""Trunk scanner engine: scans the favorites the way a digital scanner does.  Receive only.

Given the scanner database (scanlib) and a location, it

1. picks the systems/sites/conventional channels to watch (enabled favorites lists, location
   control, lockouts, service types),
2. groups their frequencies into "stops" (one radio tuning each, at the lowest sample rate that
   needs no more stops than the radio's top rate) and rotates between stops with a dwell when
   there is more than one,
3. on the first visit to a trunked site, works out which protocol each control channel speaks
   by running every available decoder's detect() on ~1 s of that channel (the system's declared
   type is tried first and kept if nothing scores well),
4. runs the matching control-channel receivers (decoders/<protocol>.py) and tracks calls
   (grants) from their messages,
5. chooses the call to follow: priority channels first (they also take over a non-priority
   call), then emergencies, then calls it can play, then the oldest; Hold keeps it on one
   talkgroup/channel or one system; lockouts (for the session or permanent) and "avoid
   encrypted" leave calls out; talkgroups that aren't listed are followed only when the
   system's ID search is on,
6. follows the voice: analog grants (SmartNet/EDACS/LTR/MPT1327 analog, conventional FM/AM)
   are channelized out of the current tuning and demodulated to 48 kHz audio with a noise
   squelch; P25 Phase 1 voice goes to decoders/p25_voice.P25VoiceReceiver when that module
   exists; DMR, NXDN, TETRA and encrypted calls are shown with the reason there is no audio.
   A voice channel outside the current tuning makes the scanner retune to it for the call
   (control channel paused) and come back afterwards,
7. records followed calls to WAV (per channel, or everything), logs every call to a daily CSV
   and raises alerts for channels marked "alert" and for emergencies.

Threads: process(iq)/gap() run on the radio thread (the app sets the engine as engine.extra);
tick(), take_audio(), now_playing(), snapshot() and the buttons (hold, lockout, ...) on the GUI
thread.  Nothing here decrypts anything.

The control-channel finder (ControlChannelFinder) is another engine.extra object: it sweeps the
usual trunking bands, finds steady narrow carriers and runs detect() on each.
"""
from __future__ import annotations

import csv
import datetime as _dt
import importlib
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import scanlib as L
from .decoders.acars import Channelizer as _AcarsChannelizer
from .decoders.acars import plan_tuning as _plan_tuning
from .dsp import AUDIO_RATE, Demodulator, psd_db

DEFAULT_RATES = (2e6, 2.4e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)
DC_GUARD = 150e3
GAINS = (32, 30, False)            # LNA, VGA, amp: what the app's P25 receiver uses

MODULES = {"P25": "p25", "SmartNet": "smartnet", "EDACS": "edacs", "LTR": "ltr", "MPT1327": "mpt1327",
           "DMR": "dmr", "NXDN": "nxdn", "TETRA": "tetra"}
_CANON = {k.lower(): k for k in MODULES}


def canon_protocol(p) -> str:
    """'smartnet' / 'SmartNet' / 'p25' -> our names ('' for none)."""
    if not p:
        return ""
    return _CANON.get(str(p).replace(" ", "").replace("-", "").lower(), str(p))
ANALOG_PROTOCOLS = {"SmartNet", "EDACS", "LTR", "MPT1327"}
NO_AUDIO = {
    "DMR": "DMR voice (AMBE+2) can't be decoded here, so the call is shown without audio",
    "NXDN": "NXDN voice (AMBE+2) can't be decoded here, so the call is shown without audio",
    "TETRA": "TETRA voice isn't decoded here, so the call is shown without audio",
    "P25": "the P25 voice decoder isn't installed, so the call is shown without audio",
    "EDACS": "digital (ProVoice) EDACS voice isn't decoded, so the call is shown without audio",
    "encrypted": "encrypted: the app never decrypts, so there's no audio",
    "nofreq": "the voice frequency isn't known yet (the site's band plan hasn't been heard)",
    "outside": "the voice channel is outside the radio's current tuning",
}


# --------------------------------------------------------------------------
# Protocol modules
# --------------------------------------------------------------------------
_registry: dict[str, object] = {}       # protocol -> module (imported, or injected by tests)
_missing: set[str] = set()


def register_protocol(name: str, module) -> None:
    """Use `module` for a protocol (tests inject fakes; None forgets it)."""
    if module is None:
        _registry.pop(name, None)
    else:
        _registry[name] = module
    _missing.discard(name)


def protocol_module(name: str):
    """decoders/<protocol>.py, imported on first use; None if it isn't there or doesn't import."""
    if name in _registry:
        return _registry[name]
    if name in _missing or name not in MODULES:
        return None
    try:
        mod = importlib.import_module(f"hackrf_studio.decoders.{MODULES[name]}")
    except Exception:  # noqa: BLE001 - missing module or a broken one: that protocol is unavailable
        _missing.add(name)
        return None
    _registry[name] = mod
    return mod


def receiver_class(name: str):
    """The module's control-channel receiver class (<Proto>Receiver with process/take_messages)."""
    mod = protocol_module(name)
    if mod is None:
        return None
    want = f"{MODULES.get(name, name)}receiver".lower()
    best = None
    for attr in dir(mod):
        if not attr.endswith("Receiver") or "voice" in attr.lower():
            continue
        obj = getattr(mod, attr)
        if isinstance(obj, type) and hasattr(obj, "process") and hasattr(obj, "take_messages"):
            if attr.lower() == want:
                return obj
            best = best or obj
    return best


def available_protocols() -> list[str]:
    return [p for p in MODULES if receiver_class(p) is not None]


def _p25_detect(iq, fs, offset_hz=0.0) -> float:
    """Fallback detect() for P25: decode the snippet and score by CRC-good TSBKs."""
    from .decoders import p25
    try:
        rx = p25.P25Receiver(fs, [{"freq": 0.0, "freq_offset": float(offset_hz), "label": "detect"}],
                             threaded=False)
    except ValueError:
        return 0.0
    x = np.asarray(iq, np.complex64)
    n = max(4096, int(fs * 0.02))
    for i in range(0, x.size, n):
        rx.process(x[i:i + n])
    rx.flush()
    rx.take_messages()
    st = rx.stats()
    rx.close()
    if st["tsbks"]:
        return min(1.0, 0.6 + 0.1 * st["tsbks"])
    if st["frames"]:
        return min(0.5, 0.2 + 0.05 * st["frames"])
    return 0.0


def detect_fn(name: str):
    mod = protocol_module(name)
    fn = getattr(mod, "detect", None) if mod is not None else None
    if fn is None and name == "P25" and mod is not None:
        fn = _p25_detect
    return fn


def detect_protocols(iq, fs, offset_hz=0.0, protocols=None) -> list[tuple[str, float]]:
    """[(protocol, score 0..1)] best first, for every protocol with a detect()."""
    out = []
    for name in protocols or list(MODULES):
        fn = detect_fn(name)
        if fn is None:
            continue
        try:
            s = float(fn(iq, fs, offset_hz))
        except Exception:  # noqa: BLE001 - a broken detector just scores 0
            s = 0.0
        if not math.isfinite(s):
            s = 0.0
        out.append((name, max(0.0, min(1.0, s))))
    out.sort(key=lambda t: -t[1])
    return out


class _WideChannelizer(_AcarsChannelizer):
    """Filter bank for detection snippets: +-12.5 kHz around each channel at 40-80 kHz."""
    CUTOFF = 12.5e3


def _make_channelizer(fs, offsets):
    return _WideChannelizer(fs, offsets, target=40e3)


def _residuals(chz, offsets) -> list[float]:
    """Where each channel ends up in its narrowband output: the filter bank mixes by whole FFT
    bins, so up to half a bin (fs/N/2) of the offset is left over."""
    return [float(o) - k * chz.fs / chz.N for o, k in zip(offsets, chz.k)]


def _lcn_list(lcns: dict) -> list:
    """{"1": Hz, "3": Hz} -> [Hz of LCN 1, None, Hz of LCN 3] (index = LCN - 1)."""
    nums = {int(k): float(v) for k, v in lcns.items() if str(k).isdigit() and int(k) > 0}
    if not nums:
        return []
    return [nums.get(i) for i in range(1, max(nums) + 1)]


def receiver_options(proto: str, sites: list, chans: list) -> dict:
    """Keyword arguments for a protocol's receiver from the site data (LCN tables, band plans).
    Also tags LTR repeaters with their LCN.  Unknown to a receiver -> it's built without them."""
    site = sites[0] if sites else None
    if site is None:
        return {}
    lcns = dict(site.lcns)
    if proto == "SmartNet":
        mot = [bp for bp in site.band_plan if "lower" in bp]
        if mot:
            bp = mot[0]
            high = int(bp.get("offset", 0)) + int(round((float(bp.get("upper") or bp["lower"]) - float(bp["lower"]))
                                                        / float(bp["spacing"])))
            return {"bandplan": {"base": float(bp["lower"]), "spacing": float(bp["spacing"]),
                                 "offset": int(bp.get("offset", 0)), "high": high}}
        if any(935e6 <= f <= 941e6 for f in site.control_channels):
            return {"bandplan": "900"}
        if "splinter" in site.band_type.lower():
            return {"bandplan": "800_splinter"}
        return {}
    if not lcns:
        return {}
    if proto == "EDACS":
        return {"lcns": _lcn_list(lcns)}
    if proto == "LTR":
        inv = {round(v): int(k) for k, v in lcns.items() if str(k).isdigit()}
        for c in chans:
            if round(c["freq"]) in inv:
                c["repeater"] = inv[round(c["freq"])]
        return {"repeaters": _lcn_list(lcns)}
    if proto == "MPT1327":
        return {"channel_plan": {int(k): float(v) for k, v in lcns.items() if str(k).isdigit()}}
    if proto in ("DMR", "NXDN"):
        cmap = {int(k): float(v) for k, v in lcns.items() if str(k).isdigit()}
        for c in chans:
            c["channel_map"] = cmap
        return {}
    return {}


# --------------------------------------------------------------------------
# Tuning plan
# --------------------------------------------------------------------------
def plan_stops(freqs, fs: float, dc_guard: float = DC_GUARD, edge: float = 0.4) -> list[tuple[float, list]]:
    """Group frequencies (Hz) into tunings of width fs: [(centre, [freqs])], lowest first."""
    fl = sorted(set(float(round(f)) for f in freqs if f and f > 0))
    groups, cur = [], []
    for f in fl:
        try:
            _plan_tuning(cur + [f], (fs,), dc_guard=dc_guard, edge=edge)
            cur = cur + [f]
        except ValueError:
            groups.append(cur)
            cur = [f]
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        ctr, _fs, _ch = _plan_tuning(g, (fs,), dc_guard=dc_guard, edge=edge)
        out.append((ctr, g))
    return out


def choose_rate(freqs, rates=DEFAULT_RATES, max_rate: float = 20e6) -> tuple[float, list]:
    """The lowest rate (<= max_rate) that needs no more stops than max_rate does, and its plan."""
    rs = sorted(float(r) for r in rates if r <= max_rate * 1.001) or [float(max_rate)]
    best = len(plan_stops(freqs, rs[-1]))
    for r in rs:
        plan = plan_stops(freqs, r)
        if len(plan) <= best:
            return r, plan
    return rs[-1], plan_stops(freqs, rs[-1])


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@dataclass(eq=False)
class Watch:
    """A frequency the scanner keeps an eye on: a control channel or a conventional channel."""
    freq: float
    system: L.System
    fav: L.FavoritesList | None = None
    site: L.Site | None = None
    channel: L.Channel | None = None        # conventional channels
    dept: L.Department | None = None
    protocol: str | None = None
    offset: float = 0.0
    state: str = ""
    score: float | None = None
    tries: int = 0
    info: dict = field(default_factory=dict)
    last_msg: float | None = None
    snr_db: float | None = None
    messages: int = 0
    alts: list = field(default_factory=list)    # other systems listing the same control channel

    def find_talkgroup(self, tgid):
        """(system, department, channel) for a talkgroup: this watch's system first, then the
        other favorites lists' copies of it."""
        for s in [self.system] + self.alts:
            d, c = s.find_talkgroup(tgid)
            if c is not None:
                return s, d, c
        return self.system, None, None

    @property
    def conventional(self) -> bool:
        return self.channel is not None

    @property
    def label(self) -> str:
        if self.channel is not None:
            return self.channel.name or f"{self.freq / 1e6:.4f}"
        return f"{self.system.name} {self.site.name if self.site else ''} {self.freq / 1e6:.5f}".strip()


@dataclass(eq=False)
class Stop:
    center: float
    watches: list
    receivers: dict = field(default_factory=dict)     # protocol -> receiver
    detector: object = None
    visits: int = 0

    @property
    def ccs(self) -> list:
        return [w for w in self.watches if not w.conventional]

    @property
    def convs(self) -> list:
        return [w for w in self.watches if w.conventional]


@dataclass(eq=False)
class Call:
    seq: int
    key: tuple
    system: L.System
    watch: Watch | None = None
    fav: L.FavoritesList | None = None
    tgid: str = ""
    channel: L.Channel | None = None
    dept: L.Department | None = None
    freq: float | None = None
    tg_label: str = ""               # the talkgroup as the protocol writes it (EDACS AFS, LTR area-home-id)
    source: str = ""
    encrypted: bool = False
    emergency: bool = False
    analog: bool | None = None
    protocol: str = ""
    t0: float = 0.0                  # signal clock
    last: float = 0.0
    wall: float = 0.0                # wall clock at the start
    followed: bool = False           # being followed now
    was_followed: bool = False       # was followed (heard) at some point
    recorded: str = ""
    heard_s: float = 0.0
    signal_db: float | None = None
    ended: bool = False

    @property
    def conventional(self) -> bool:
        return self.key[0] == "conv"

    @property
    def name(self) -> str:
        if self.channel is not None and self.channel.name:
            return self.channel.name
        if self.tgid:
            return f"TG {self.tg_label or self.tgid}"
        return f"{self.freq / 1e6:.4f} MHz" if self.freq else ""

    @property
    def priority(self) -> bool:
        return bool(self.channel is not None and self.channel.priority)

    @property
    def unit_name(self) -> str:
        return self.system.unit_names.get(L.norm_tgid(self.source), "") if self.source else ""


def _safe(s: str, n: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9 _.\-+#()]", "_", str(s or "")).strip(" ._")
    return s[:n] or "x"


# --------------------------------------------------------------------------
# Voice
# --------------------------------------------------------------------------
class VoiceFollower:
    """One voice channel inside the current tuning: carrier/noise squelch + audio.

    Analog (mode NFM/FM/AM): audio only while the squelch is open.  With `decoder` (a P25 voice
    receiver) the audio comes from it.  With want_audio False the channel is only watched for
    activity (DMR, NXDN, encrypted...) and `reason` says why there is no sound."""

    # noise squelch: half the mean square of the change of the per-sample phase step (rad^2) at
    # the ~50 kHz IF.  Noise alone measures 0.1-0.27 (depending on the IF rate); an FM carrier
    # 3 dB over the noise in 12.5 kHz about 0.04-0.06, 6 dB about 0.01, 10 dB 0.003.
    # Opens below NOISE_OPEN, closes above 1.5 x NOISE_OPEN.
    NOISE_OPEN = 0.04

    def __init__(self, fs: float, offset: float, mode: str = "NFM", bw: float = 12.5e3, decoder=None,
                 want_audio: bool = True, reason: str = "", squelch: float | None = None):
        self.fs = float(fs)
        self.offset = float(offset)
        self.mode = "AM" if mode == "AM" else "NFM"
        self.demod = Demodulator(fs, self.mode, offset, bandwidth=bw)
        self.decoder = decoder
        self.want_audio = want_audio
        self.reason = reason
        self.noise_open = float(squelch) if squelch is not None else self.NOISE_OPEN
        self.open = False
        self.metric = None
        self.level_db = None
        self._floor = None
        self.last_open = None
        self.open_s = 0.0
        self.encrypted = False
        self.source = ""

    def _noise_metric(self) -> float | None:
        m = self.demod.mpx
        if m is None or len(m) < 8:
            return None
        dev = max(self.demod.bandwidth / 4.0, 2_500.0)
        rad = np.asarray(m, np.float64) * (2 * math.pi * dev / self.demod.if_rate)
        d = np.diff(rad)
        return float(np.mean(d * d) / 2.0)

    def process(self, iq: np.ndarray, now: float) -> np.ndarray:
        a = self.demod.process(iq)
        self.level_db = self.demod.level_db
        if self.mode == "NFM":
            self.metric = self._noise_metric()
            thr = self.noise_open * (1.5 if self.open else 1.0)
            is_open = self.metric is not None and self.metric < thr
        else:
            lv = self.level_db
            self._floor = lv if self._floor is None else (min(lv, self._floor + 0.02))
            is_open = lv > self._floor + 8.0
        self.open = bool(is_open)
        if self.open:
            self.last_open = now
            self.open_s += iq.size / self.fs
        out = np.zeros(0, np.float32)
        if self.decoder is not None:
            try:
                self.decoder.process(iq)
                out = _take_audio(self.decoder)
                take = getattr(self.decoder, "take_events", None) or getattr(self.decoder, "take_messages", None)
                for m in (take() if take else []) or []:
                    if m.get("encrypted"):
                        self.encrypted = True
                    if m.get("source"):
                        self.source = str(m["source"])
            except Exception as e:  # noqa: BLE001 - voice decoder trouble: keep the call, drop the sound
                self.reason = f"voice decoder stopped: {type(e).__name__}: {e}"
                self.decoder = None
                out = np.zeros(0, np.float32)
            if self.encrypted:
                out = np.zeros(0, np.float32)
                self.reason = NO_AUDIO["encrypted"]
            elif out.size:
                self.last_open = now
        elif self.want_audio and self.open:
            out = a
        return out if self.want_audio else np.zeros(0, np.float32)

    def close(self) -> None:
        if self.decoder is not None:
            try:
                self.decoder.close()
            except Exception:  # noqa: BLE001
                pass
            self.decoder = None


def _take_audio(dec) -> np.ndarray:
    """48 kHz audio from a voice decoder: take_audio_48k() if it has one, else take_audio() at
    its `audio_rate` (or 8 kHz for P25VoiceReceiver, 48 kHz otherwise), resampled."""
    take = getattr(dec, "take_audio_48k", None)
    rate = AUDIO_RATE
    if take is None:
        take = getattr(dec, "take_audio", None)
        rate = getattr(dec, "audio_rate", 8000 if type(dec).__name__ == "P25VoiceReceiver" else AUDIO_RATE)
    if take is None:
        return np.zeros(0, np.float32)
    a = take()
    if isinstance(a, tuple) and len(a) == 2 and not isinstance(a[0], (int, float)):
        a, rate = a
    if a is None:
        return np.zeros(0, np.float32)
    if isinstance(a, list):
        a = np.concatenate([np.asarray(x, np.float32) for x in a]) if a else np.zeros(0, np.float32)
    a = np.asarray(a, np.float32).ravel()
    if rate and abs(float(rate) - AUDIO_RATE) > 1 and a.size:
        n = int(round(a.size * AUDIO_RATE / float(rate)))
        a = np.interp(np.linspace(0, a.size - 1, n), np.arange(a.size), a).astype(np.float32)
    return a


def make_p25_voice(fs: float, offset: float, freq: float, threaded: bool):
    """decoders/p25_voice.P25VoiceReceiver for one voice channel, or None if it isn't available."""
    try:
        mod = importlib.import_module("hackrf_studio.decoders.p25_voice")
    except Exception:  # noqa: BLE001
        return None
    cls = getattr(mod, "P25VoiceReceiver", None)
    if cls is None:
        return None
    chans = [{"freq": float(freq), "freq_offset": float(offset), "label": "voice"}]
    for make in (lambda: cls(fs, float(offset), threaded=threaded, freq=float(freq)),
                 lambda: cls(fs, float(offset), threaded=threaded),
                 lambda: cls(fs, chans, threaded=threaded), lambda: cls(fs, float(offset))):
        try:
            return make()
        except TypeError:
            continue
        except Exception:  # noqa: BLE001
            return None
    return None


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class ScanEngine:
    """See the module docstring.  Construct, tune the radio to `center` at `fs`, then set as
    engine.extra.  `retune(hz)` is called (from the radio thread) when the scanner wants another
    tuning; `center_getter()` returns the radio's current centre so blocks from before a retune
    are skipped.  Without `retune` (file playback) the scanner stays on the first stop."""

    CALL_GAP_S = 3.0          # a trunked call with no grant/update for this long has ended
    LOG_MAX = 2000

    def __init__(self, db: L.ScanDatabase, location=None, rates=DEFAULT_RATES, max_rate: float = 20e6,
                 threaded: bool = True, retune=None, center_getter=None, fixed_center: float | None = None,
                 fixed_fs: float | None = None, record_dir: str | None = None, log_dir: str | None = None,
                 on_alert=None, dwell_s: float = 2.0, conv_dwell_s: float = 0.3, detect_s: float = 1.0,
                 hang_s: float = 2.0, conv_threshold_db: float = 10.0, avoid_encrypted: bool = False,
                 record_all: bool = False, follow_retune: bool = True, auto_detect: bool = True,
                 emergency_priority: bool = True, alert_emergency: bool = True, settle_blocks: int = 2,
                 squelch: float | None = None, on_db_changed=None, wide: bool = True):
        self.db = db
        self.lock = threading.RLock()
        self.threaded = threaded
        self.retune_cb = retune
        self.center_getter = center_getter
        self.record_dir = record_dir
        self.log_dir = log_dir
        self.on_alert = on_alert
        self.on_db_changed = on_db_changed
        self.dwell_s, self.conv_dwell_s, self.detect_s = dwell_s, conv_dwell_s, detect_s
        self.hang_s = hang_s
        self.conv_threshold_db = conv_threshold_db
        self.avoid_encrypted = avoid_encrypted
        self.record_all = record_all
        self.follow_retune = follow_retune and retune is not None
        self.auto_detect = auto_detect
        self.emergency_priority = emergency_priority
        self.alert_emergency = alert_emergency
        self.settle_blocks = settle_blocks
        self.squelch = squelch
        self.location = location

        self.selection = db.selection(location)
        self.allowed_depts = {d.id for sel in self.selection for d in sel.departments}
        watches = []
        for sel in self.selection:
            s = sel.system
            if s.trunked:
                for st in sel.sites:
                    for f in st.control_channels:
                        watches.append(Watch(f, s, sel.favorites, site=st,
                                             protocol=None if s.type == "Auto" else s.type))
            else:
                for d in sel.departments:
                    for c in d.channels:
                        if c.freq > 0 and not c.lockout and db.service_enabled(c.tag):
                            watches.append(Watch(c.freq, s, sel.favorites, channel=c, dept=d))
        # the same frequency in several lists/systems: watched once
        seen: dict = {}
        uniq = []
        for w in watches:
            k = (round(w.freq), w.conventional)
            if k in seen:
                if not w.conventional and w.system is not seen[k].system and w.system not in seen[k].alts:
                    seen[k].alts.append(w.system)
                continue
            seen[k] = w
            uniq.append(w)
        watches = uniq
        if not watches:
            raise ValueError("Nothing to scan: no enabled favorites list has a site or channel here "
                             "(check the lists are switched on, the location, and lockouts).")
        if fixed_center is not None:
            self.fs = float(fixed_fs or max_rate)
            inside = [w for w in watches if abs(w.freq - fixed_center) <= 0.45 * self.fs]
            if not inside:
                raise ValueError("None of the scanned frequencies is inside the recording.")
            plan = [(float(fixed_center), sorted(set(w.freq for w in inside)))]
            watches = inside
        elif wide:
            # the radio's top rate: the voice channels of a site (unknown until the grants come) are
            # then most likely inside the tuning, so the control channel stays monitored during calls
            rs = sorted(float(r) for r in rates if r <= max_rate * 1.001) or [float(max_rate)]
            self.fs = rs[-1]
            plan = plan_stops([w.freq for w in watches], self.fs)
        else:
            self.fs, plan = choose_rate([w.freq for w in watches], rates, max_rate)
        self.stops: list[Stop] = []
        for ctr, freqs in plan:
            fset = set(freqs)
            ws = [w for w in watches if float(round(w.freq)) in fset or w.freq in fset]
            for w in ws:
                w.offset = w.freq - ctr
            self.stops.append(Stop(ctr, ws))
        self.watches = watches
        self.si = 0
        self.center = self.stops[0].center
        self._want_center = None
        self._settle = 0
        self._t = 0.0                      # signal clock (s of IQ seen)
        self._stop_t0 = 0.0
        self._away = None                  # centre while away on a voice channel
        self.active: dict[tuple, Call] = {}
        self._recent_end: dict[tuple, float] = {}
        self._seq = 0
        self.follow: Call | None = None
        self.follower: VoiceFollower | None = None
        self.no_audio_reason = ""
        self._rec = None
        self.hold_target: tuple | None = None     # ("tg", key) | ("system", system id)
        self.temp_lockouts: set = set()
        self._skipped: set = set()
        self._audio: deque = deque()
        self._audio_n = 0
        self._events: deque = deque()
        self._ended: deque = deque()
        self.log: deque = deque(maxlen=self.LOG_MAX)
        self.logged = 0
        self.version = 0
        self.closed = False
        self.error = ""
        self._detect_threads: list = []
        self._follow_t0 = 0.0
        self._det_end = -1e9
        self._enter_stop(0, first=True)

    # ---- helpers --------------------------------------------------------------------------
    @property
    def stop(self) -> Stop:
        return self.stops[self.si]

    def _now(self) -> float:
        return self._t

    def _bump(self):
        self.version += 1

    # ---- radio thread --------------------------------------------------------------------
    def gap(self) -> None:
        with self.lock:
            for rx in self.stop.receivers.values():
                try:
                    rx.gap()
                except Exception:  # noqa: BLE001
                    pass

    def process(self, iq) -> None:
        if self.closed or iq is None or len(iq) == 0:
            return
        x = np.asarray(iq, np.complex64)
        with self.lock:
            want = self._want_center
            if want is not None:
                c = self.center_getter() if self.center_getter is not None else want
                if c is None or abs(float(c) - want) > 1.0:
                    return                          # the retune hasn't happened yet
                self._want_center = None
                self._settle = self.settle_blocks
            if self._settle > 0:
                self._settle -= 1
                return
            self._t += x.size / self.fs
            now = self._t
            if self._away is None:
                self._feed_stop(x, now)
            self._poll(now)
            self._expire(now)
            self._choose(now)
            if self.follower is not None:
                self._feed_voice(x, now)
            elif self.follow is not None and now - self.follow.last > self.CALL_GAP_S:
                self._end_call(self.follow, now)  # followed without a voice channel: grants stopped
            self._rotate(now)

    def _feed_stop(self, x: np.ndarray, now: float) -> None:
        st = self.stop
        for proto, rx in list(st.receivers.items()):
            try:
                rx.process(x)
            except Exception as e:  # noqa: BLE001
                self.error = f"{proto} receiver stopped: {type(e).__name__}: {e}"
                st.receivers.pop(proto, None)
        if st.detector is not None:
            st.detector.feed(x)
            if st.detector.ready() and not st.detector.started:
                self._run_detection(st)
        if st.detector is not None and st.detector.done:
            self._apply_detection(st)
            self._det_end = now
        elif st.detector is None and len(self.stops) == 1:
            self._maybe_detect(st)
        convs = st.convs
        if convs:
            self._conv_levels(x, convs, now)

    # conventional channels: level over the noise floor from one spectrum per block
    def _conv_levels(self, x, convs, now) -> None:
        fs = self.fs
        nfft = int(min(8192, max(512, 2 ** math.ceil(math.log2(fs / 3000.0)))))
        p = psd_db(x, nfft)
        if p is None:
            return
        floor = float(np.median(p))
        lin = 10 ** (p / 10)
        df = fs / nfft
        for w in convs:
            k = w.offset / df + nfft / 2
            half = max(0.5, 0.3 * 12.5e3 / df)
            lo, hi = int(max(0, math.floor(k - half))), int(min(nfft, math.floor(k + half) + 1))
            if hi <= lo:
                continue
            snr = 10 * math.log10(float(np.mean(lin[lo:hi])) + 1e-30) - floor
            w.snr_db = snr
            key = ("conv", w.channel.id)
            c = self.active.get(key)
            busy = snr > self.conv_threshold_db or (c is not None and snr > self.conv_threshold_db - 4)
            if busy:
                if c is None:
                    mode = w.channel.mode
                    proto = {"P25": "P25", "DMR": "DMR", "NXDN": "NXDN"}.get(mode, "")
                    c = self._new_call(key, w.system, w, now, tgid="", channel=w.channel, dept=w.dept,
                                       freq=w.freq, analog=proto == "", protocol=proto or mode)
                c.last = now
                c.signal_db = round(snr, 1)

    # ---- messages -> calls ----------------------------------------------------------------
    def _poll(self, now: float) -> None:
        st = self.stop
        for proto, rx in list(st.receivers.items()):
            try:
                msgs = rx.take_messages()
            except Exception:  # noqa: BLE001
                msgs = []
            if not msgs:
                continue
            by_freq = {round(w.freq, -2): w for w in st.ccs if w.protocol == proto}
            for m in msgs:
                w = by_freq.get(round(float(m.get("freq") or 0.0), -2))
                if w is None:
                    w = min((w2 for w2 in st.ccs if w2.protocol == proto),
                            key=lambda w2: abs(w2.offset - float(m.get("freq_offset", w2.offset))), default=None)
                if w is not None:
                    self.handle_message(m, w, now)

    def handle_message(self, m: dict, w: Watch, now: float | None = None) -> None:
        """One control-channel message from the receiver watching `w` (also usable directly)."""
        now = self._now() if now is None else now
        w.messages += 1
        w.last_msg = now
        w.state = "decoding"
        if m.get("snr_db") is not None:
            w.snr_db = m.get("snr_db")
        kind = m.get("kind")
        if kind not in ("adjacent",):           # neighbour-site broadcasts describe another site
            for k in ("nac", "wacn", "system_id", "rfss", "site", "area", "color_code", "ran"):
                if m.get(k) is not None:
                    w.info[k] = m[k]
        if kind not in ("grant", "grant_update", "call", "voice_grant", "call_update", "call_end", "release"):
            return
        pairs = [(m.get("talkgroup"), m.get("channel"), m.get("voice_freq"))]
        if m.get("talkgroup_b") is not None:
            pairs.append((m.get("talkgroup_b"), m.get("channel_b"), m.get("voice_freq_b")))
        for tg, ch, vf in pairs:
            if tg is None:
                continue
            tgid = L.norm_tgid(tg)
            key = (w.system.id, tgid)
            if kind in ("call_end", "release"):
                c = self.active.get(key)
                if c is not None and not c.followed:
                    self._end_call(c, now)
                continue
            if vf is None and w.site is not None:
                vf = w.site.channel_freq(ch)
            c = self.active.get(key)
            if c is not None and vf and c.freq and abs(float(vf) - c.freq) > 100 and not c.followed:
                self._end_call(c, now)          # moved to another channel: a new call
                c = None
            new_grant = kind in ("grant", "voice_grant", "call")
            if c is None:
                last_end = self._recent_end.get(key)
                if not new_grant and last_end is not None and now - last_end < self.CALL_GAP_S:
                    self._recent_end[key] = now     # the tail of a call we already closed
                    continue
                _s, dept, chan = w.find_talkgroup(tgid)
                alt = m.get("talkgroup_str") if pairs[0][0] == tg else None
                if chan is None and alt:
                    _s, dept, chan = w.find_talkgroup(alt)
                analog = m.get("analog")
                proto = canon_protocol(m.get("protocol")) or w.protocol or w.system.type
                c = self._new_call(key, w.system, w, now, tgid=tgid, channel=chan, dept=dept,
                                   freq=float(vf) if vf else None, analog=analog, protocol=proto,
                                   tg_label=str(alt or ""))
            c.last = now
            if vf and not c.freq:
                c.freq = float(vf)
            if m.get("source"):
                c.source = L.norm_tgid(m["source"])
            if m.get("encrypted"):
                c.encrypted = True
            elif m.get("encrypted") is not None and new_grant:
                c.encrypted = False             # only a grant can say "clear"; updates may omit it
            if m.get("emergency") and not c.emergency:
                c.emergency = True
                self._maybe_alert(c, emergency=True)
            if m.get("analog") is not None:
                c.analog = bool(m["analog"])

    def _new_call(self, key, system, w, now, **kw) -> Call:
        self._seq += 1
        c = Call(self._seq, key, system, watch=w, fav=w.fav if w else None, t0=now, last=now,
                 wall=time.time(), **kw)
        self.active[key] = c
        self._recent_end.pop(key, None)
        if not self._blocked(c):
            self._maybe_alert(c)
        self._bump()
        return c

    def _maybe_alert(self, c: Call, emergency: bool = False) -> None:
        if emergency and self.alert_emergency:
            kind = "emergency"
        elif c.channel is not None and c.channel.alert and not emergency:
            kind = "channel"
        else:
            return
        self._events.append({"kind": kind, "time": time.time(), "system": c.system.name, "tgid": c.tgid,
                             "name": c.name, "freq": c.freq, "source": c.source,
                             "text": ("EMERGENCY on " if kind == "emergency" else "") +
                                     f"{c.name} ({c.system.name})"})

    def _expire(self, now: float) -> None:
        for key, c in list(self.active.items()):
            if c.followed:
                continue
            gap = (c.channel.delay_s if c.conventional and c.channel is not None else self.CALL_GAP_S)
            if now - c.last > max(gap, 0.2):
                self._end_call(c, now)
        if len(self._recent_end) > 500:
            self._recent_end = {k: v for k, v in self._recent_end.items() if now - v < self.CALL_GAP_S}

    def _end_call(self, c: Call, now: float) -> None:
        if c.ended:
            return
        c.ended = True
        self.active.pop(c.key, None)
        self._recent_end[c.key] = c.last
        self._skipped.discard(c.seq)
        if self.follow is c:
            self._stop_follow()
        self._ended.append(c)
        self._bump()

    # ---- choosing --------------------------------------------------------------------------
    def _blocked(self, c: Call) -> bool:
        """Locked out / filtered: never followed (still logged)."""
        s = c.system
        if c.channel is not None:
            if c.channel.lockout or (c.dept is not None and c.dept.lockout):
                return True
            if not self.db.service_enabled(c.channel.tag):
                return True
            if c.dept is not None and c.dept.id not in self.allowed_depts:
                return True
        elif not c.conventional:
            if not s.id_search or c.tgid in s.avoid_tgids:
                return True
        if c.key in self.temp_lockouts:
            return True
        return False

    def _eligible(self, c: Call) -> bool:
        if c.ended or self._blocked(c) or c.seq in self._skipped:
            return False
        if c.encrypted and (self.avoid_encrypted or c.system.avoid_encrypted):
            return False
        h = self.hold_target
        if h is not None:
            if h[0] == "tg" and c.key != h[1]:
                return False
            if h[0] == "system" and c.system.id != h[1]:
                return False
        return True

    def _audible(self, c: Call) -> bool:
        return self._audio_plan(c)[0]

    def _audio_plan(self, c: Call) -> tuple[bool, str, str]:
        """(can play, why not, how: 'analog' | 'p25' | '')"""
        if c.encrypted:
            return False, NO_AUDIO["encrypted"], ""
        if not c.freq:
            return False, NO_AUDIO["nofreq"], ""
        proto = c.protocol or ""
        if c.conventional:
            if proto in ("", "AUTO", "NFM", "FM", "AM"):
                return True, "", "analog"
            if proto == "P25":
                return (True, "", "p25") if self._p25_voice_ok() else (False, NO_AUDIO["P25"], "")
            return False, NO_AUDIO.get(proto, "no audio for this mode"), ""
        if c.analog or (c.analog is None and proto in ANALOG_PROTOCOLS):
            return True, "", "analog"
        if proto == "P25":
            return (True, "", "p25") if self._p25_voice_ok() else (False, NO_AUDIO["P25"], "")
        return False, NO_AUDIO.get(proto, "this kind of voice isn't decoded, so the call is shown without audio"), ""

    _p25v = None

    def _p25_voice_ok(self) -> bool:
        if ScanEngine._p25v is None:
            try:
                mod = importlib.import_module("hackrf_studio.decoders.p25_voice")
                ScanEngine._p25v = hasattr(mod, "P25VoiceReceiver")
            except Exception:  # noqa: BLE001
                ScanEngine._p25v = False
        return bool(ScanEngine._p25v)

    def _rank(self, c: Call) -> tuple:
        pri = c.priority or (self.emergency_priority and c.emergency)
        return (0 if pri else 1, 0 if c.priority else 1, 0 if self._audible(c) else 1, c.t0, c.seq)

    def _choose(self, now: float) -> None:
        cur = self.follow
        if cur is not None and not self._eligible(cur):
            self._stop_follow()
            cur = None
        cands = [c for c in self.active.values() if self._eligible(c) and c is not cur]
        if cur is not None:
            cur_pri = cur.priority or (self.emergency_priority and cur.emergency)
            better = [c for c in cands if
                      ((c.priority or (self.emergency_priority and c.emergency)) and not cur_pri) or
                      (self._audible(c) and not self._audible(cur) and not cur_pri)]
            if better:
                self._start_follow(min(better, key=self._rank), now)
            return
        if cands:
            self._start_follow(min(cands, key=self._rank), now)

    # ---- following ---------------------------------------------------------------------------
    def _start_follow(self, c: Call, now: float) -> None:
        if self.follow is not None:
            self._stop_follow()
        ok, why, how = self._audio_plan(c)
        self.follow = c
        c.followed = c.was_followed = True
        self._follow_t0 = now
        self.no_audio_reason = why
        center = self.center
        off = (c.freq - center) if c.freq else None
        if off is not None and abs(off) > 0.45 * self.fs - 8e3:
            if self.follow_retune:
                away = c.freq - DC_GUARD - 50e3
                self._away = away
                self._retune(away)
                off = c.freq - away
            else:
                ok, why, off = False, NO_AUDIO["outside"], None
                self.no_audio_reason = why
        if off is None:
            self.follower = None
        else:
            mode = "NFM"
            if c.channel is not None and c.channel.mode == "AM":
                mode = "AM"
            dec = None
            if ok and how == "p25":
                dec = make_p25_voice(self.fs, off, c.freq, self.threaded)
                if dec is None:
                    ok, why = False, NO_AUDIO["P25"]
                    self.no_audio_reason = why
            self.follower = VoiceFollower(self.fs, off, mode=mode, decoder=dec, want_audio=ok, reason=why,
                                          squelch=self.squelch)
        want_rec = self.record_all or (c.channel is not None and c.channel.record)
        if want_rec and ok:
            self._start_recording(c)
        self._bump()

    def _stop_follow(self) -> None:
        c = self.follow
        self.follow = None
        if self.follower is not None:
            self.follower.close()
        self.follower = None
        self.no_audio_reason = ""
        self._stop_recording()
        if c is not None:
            c.followed = False
        if self._away is not None:
            self._away = None
            self._retune(self.stop.center)
            for rx in self.stop.receivers.values():
                try:
                    rx.gap()
                except Exception:  # noqa: BLE001
                    pass
        self._bump()

    def _feed_voice(self, x: np.ndarray, now: float) -> None:
        f, c = self.follower, self.follow
        a = f.process(x, now)
        if f.encrypted and not c.encrypted:
            c.encrypted = True
        if f.source and not c.source:
            c.source = f.source
        if f.open:
            c.last = max(c.last, now)
            c.heard_s += x.size / self.fs
            if not c.conventional:              # conventional calls show dB over the noise instead
                c.signal_db = None if f.level_db is None else round(f.level_db, 1)
        if a.size:
            self._push_audio(a)
            if self._rec is not None:
                self._rec.push(a.copy())
        last = f.last_open if f.last_open is not None else self._follow_t0
        hang = self.hang_s
        if c.conventional and c.channel is not None:
            hang = max(0.5, c.channel.delay_s)
        if now - last > hang:                  # the voice channel went quiet: the call is over
            self._end_call(c, now)

    def _push_audio(self, a: np.ndarray) -> None:
        self._audio.append(a.astype(np.float32, copy=False))
        self._audio_n += a.size
        while self._audio_n > 2 * AUDIO_RATE and self._audio:
            self._audio_n -= self._audio.popleft().size

    def _start_recording(self, c: Call) -> None:
        if self._rec is not None or not self.record_dir:
            return
        from .recorder import WavRecorder
        try:
            os.makedirs(self.record_dir, exist_ok=True)
            stamp = _dt.datetime.fromtimestamp(c.wall).strftime("%Y-%m-%d_%H-%M-%S")
            ident = f"TG{c.tgid}" if c.tgid else (f"{c.freq / 1e6:.4f}MHz" if c.freq else "")
            base = f"{stamp}_{_safe(c.system.name, 24)}_{ident}_{_safe(c.name, 32)}"
            path = os.path.join(self.record_dir, base + ".wav")
            k = 2
            while os.path.exists(path):
                path = os.path.join(self.record_dir, f"{base}_{k}.wav")
                k += 1
            self._rec = WavRecorder(path, AUDIO_RATE)
            c.recorded = path
        except OSError as e:
            self.error = f"Couldn't record: {e}"
            self._rec = None

    def _stop_recording(self) -> None:
        r, self._rec = self._rec, None
        if r is None:
            return
        if self.threaded:                       # closing waits for the writer thread: not on the radio thread
            threading.Thread(target=r.close, daemon=True).start()
        else:
            r.close()

    # ---- stops ---------------------------------------------------------------------------------
    def _retune(self, center: float) -> None:
        self.center = center
        if self.retune_cb is None:
            return
        self._want_center = center
        try:
            self.retune_cb(center)
        except Exception as e:  # noqa: BLE001
            self.error = f"Retune failed: {e}"
            self._want_center = None

    def _enter_stop(self, i: int, first: bool = False) -> None:
        self.si = i
        st = self.stops[i]
        st.visits += 1
        self._stop_t0 = self._t
        if not first:
            self._retune(st.center)
            for c in list(self.active.values()):      # calls heard at the last stop can't be followed from here
                if c.watch is not None and c.watch not in st.watches and not c.followed:
                    self._end_call(c, self._t)
        self._build_receivers(st)
        for rx in st.receivers.values():
            try:
                rx.gap()
            except Exception:  # noqa: BLE001
                pass
        self._maybe_detect(st, force=True)
        self._bump()

    def _maybe_detect(self, st: Stop, force: bool = False) -> None:
        if st.detector is not None or (not force and self._t - self._det_end < 5.0):
            return
        need = [w for w in st.ccs if w.score is None and w.tries < 3 and
                (w.protocol is None or (self.auto_detect and len(available_protocols()) > 1))]
        if need:
            st.detector = _Detection(self.fs, need, self.detect_s)
            for w in need:
                w.state = "detecting"

    def _build_receivers(self, st: Stop) -> None:
        by = {}
        for w in st.ccs:
            if w.protocol is None or w.state == "detecting":
                continue
            by.setdefault(w.protocol, []).append(w)
        for proto, ws in by.items():
            if proto in st.receivers:
                continue
            cls = receiver_class(proto)
            if cls is None:
                for w in ws:
                    w.state = f"no {proto} decoder installed"
                continue
            chans = [{"freq": w.freq, "freq_offset": w.offset, "label": w.label} for w in ws]
            extra = receiver_options(proto, [w.site for w in ws if w.site is not None], chans)
            try:
                rx = None
                for kw in (extra, {}):
                    try:
                        rx = cls(self.fs, chans, threaded=self.threaded, **kw)
                        break
                    except TypeError:
                        continue
                if rx is None:
                    rx = cls(self.fs, chans)
            except Exception as e:  # noqa: BLE001
                for w in ws:
                    w.state = f"{proto} receiver failed: {e}"
                continue
            st.receivers[proto] = rx
            for w in ws:
                if w.state in ("", "detecting") or w.state.startswith("no "):
                    w.state = "listening"

    def _run_detection(self, st: Stop) -> None:
        det = st.detector
        det.started = True
        if self.threaded:
            t = threading.Thread(target=det.run, name="scan-detect", daemon=True)
            self._detect_threads.append(t)
            t.start()
        else:
            det.run()

    def _apply_detection(self, st: Stop) -> None:
        det, st.detector = st.detector, None
        for w, scores in det.results.items():
            w.tries += 1
            best = scores[0] if scores else (None, 0.0)
            declared = None if w.system.type == "Auto" else w.system.type
            dec_score = dict(scores).get(declared, 0.0) if declared else 0.0
            if declared and dec_score >= 0.5:
                w.protocol, w.score = declared, dec_score
            elif best[0] and best[1] >= 0.5:
                w.protocol, w.score = best[0], best[1]
            else:
                w.protocol = declared or w.protocol
                w.score = None if w.tries < 3 else best[1]
            w.state = "" if w.protocol else "no control channel found yet"
            w.info["detect"] = [(p, round(s, 2)) for p, s in scores[:4]]
        # receivers for a protocol that changed are rebuilt
        for proto in list(st.receivers):
            st.receivers.pop(proto).close()
        self._build_receivers(st)
        self._bump()

    def _rotate(self, now: float) -> None:
        if len(self.stops) < 2 or self.retune_cb is None or self.follow is not None or self._away is not None:
            return
        st = self.stop
        if st.detector is not None:
            if now - self._stop_t0 < self.detect_s + 3.0:
                return
        dwell = self.dwell_s if st.ccs else self.conv_dwell_s
        if now - self._stop_t0 < dwell:
            return
        if any(self._eligible(c) and c.watch in st.watches for c in self.active.values()):
            return
        order = list(range(len(self.stops)))
        h = self.hold_target
        if h is not None:
            want = self._held_system_id()
            order = [i for i in order if any(w.system.id == want for w in self.stops[i].watches)] or order
        nxt = [i for i in order if i > self.si] + [i for i in order if i <= self.si]
        i = nxt[0]
        if i != self.si:
            self._enter_stop(i)
        else:
            self._stop_t0 = now

    def _held_system_id(self):
        h = self.hold_target
        if h is None:
            return None
        if h[0] == "system":
            return h[1]
        k = h[1]
        if k[0] == "conv":
            for w in self.watches:
                if w.channel is not None and w.channel.id == k[1]:
                    return w.system.id
            return None
        return k[0]

    # ---- GUI thread ---------------------------------------------------------------------------
    def tick(self) -> list[dict]:
        """Housekeeping (call log, CSV, alerts).  Returns the alerts raised since the last call
        (and passes each to on_alert)."""
        with self.lock:
            ended = list(self._ended)
            self._ended.clear()
            events = list(self._events)
            self._events.clear()
        for c in ended:
            row = self._log_row(c)
            self.log.appendleft(row)
            self._write_csv(row)
        if ended:
            self._bump()
        for ev in events:
            if self.on_alert is not None:
                try:
                    self.on_alert(ev)
                except Exception:  # noqa: BLE001
                    pass
        return events

    def take_audio(self) -> np.ndarray | None:
        with self.lock:
            if not self._audio:
                return None
            a = np.concatenate(list(self._audio))
            self._audio.clear()
            self._audio_n = 0
        return a

    def _call_dict(self, c: Call, now: float) -> dict:
        return {"seq": c.seq, "system": c.system.name, "system_type": c.system.type,
                "favorites": c.fav.name if c.fav else "",
                "site": c.watch.site.name if c.watch is not None and c.watch.site is not None else "",
                "department": c.dept.name if c.dept is not None else "", "name": c.name, "tgid": c.tgid,
                "tag": c.channel.tag if c.channel is not None else "", "unit": c.source, "unit_name": c.unit_name,
                "freq": c.freq, "encrypted": c.encrypted, "emergency": c.emergency, "priority": c.priority,
                "protocol": c.protocol, "conventional": c.conventional, "time": c.wall,
                "duration": round(max(0.0, c.last - c.t0), 1), "followed": c.followed,
                "recorded": c.recorded, "signal_db": c.signal_db, "listed": c.channel is not None,
                "locked_out": self._blocked(c), "age": round(now - c.last, 1)}

    def _log_row(self, c: Call) -> dict:
        d = self._call_dict(c, c.last)
        d["heard_s"] = round(c.heard_s, 1)
        d["followed"] = c.was_followed
        return d

    LOG_HEADER = ["date", "time", "system", "site", "department", "talkgroup", "name", "unit", "unit_name",
                  "frequency_mhz", "length_s", "encrypted", "emergency", "followed", "recording"]

    def _write_csv(self, d: dict) -> None:
        if not self.log_dir:
            return
        lt = time.localtime(d["time"])
        path = os.path.join(self.log_dir, f"scanner_calls_{time.strftime('%Y-%m-%d', lt)}.csv")
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                if new:
                    wr.writerow(self.LOG_HEADER)
                wr.writerow([time.strftime("%Y-%m-%d", lt), time.strftime("%H:%M:%S", lt), d["system"], d["site"],
                             d["department"], d["tgid"], d["name"], d["unit"], d["unit_name"],
                             f"{d['freq'] / 1e6:.5f}" if d["freq"] else "", f"{d['duration']:.0f}",
                             "yes" if d["encrypted"] else "", "yes" if d["emergency"] else "",
                             "yes" if d["followed"] else "", os.path.basename(d["recorded"]) if d["recorded"] else ""])
            self.logged += 1
        except OSError as e:
            self.error = f"Couldn't write the call log: {e}"

    def now_playing(self) -> dict:
        with self.lock:
            c = self.follow
            now = self._t
            base = {"hold": self.hold_desc(), "avoid_encrypted": self.avoid_encrypted,
                    "record_all": self.record_all, "stop": self.si, "stops": len(self.stops),
                    "center": self.center, "fs": self.fs, "error": self.error}
            if c is None:
                st = self.stop
                state = "detecting" if st.detector is not None else "scanning"
                systems = sorted({w.system.name for w in st.watches})
                base.update(state=state, systems=systems, recording=False, audio=False, reason="")
                return base
            d = self._call_dict(c, now)
            f = self.follower
            d.update(base)
            d.update(state="receiving", audio=bool(f is not None and f.want_audio and not c.encrypted),
                     reason=self.no_audio_reason or (f.reason if f is not None else ""),
                     squelch_open=bool(f is not None and f.open), recording=self._rec is not None,
                     away=self._away is not None)
            return d

    def snapshot(self) -> dict:
        with self.lock:
            now = self._t
            ccs = []
            for i, st in enumerate(self.stops):
                for w in st.watches:
                    ccs.append({"stop": i, "freq": w.freq, "system": w.system.name,
                                "site": w.site.name if w.site else "", "conventional": w.conventional,
                                "name": w.channel.name if w.channel is not None else "",
                                "protocol": w.protocol or "", "state": w.state, "score": w.score,
                                "snr_db": None if w.snr_db is None else round(float(w.snr_db), 1),
                                "messages": w.messages,
                                "locked": w.last_msg is not None and now - w.last_msg < 3.0,
                                "info": dict(w.info)})
            calls = [self._call_dict(c, now) for c in sorted(self.active.values(), key=lambda c: -c.t0)]
            return {"stops": [{"center": s.center, "watches": len(s.watches)} for s in self.stops],
                    "stop": self.si, "fs": self.fs, "center": self.center, "watches": ccs, "calls": calls,
                    "log": list(self.log), "version": self.version, "logged": self.logged,
                    "now_playing": self.now_playing()}

    # ---- buttons ---------------------------------------------------------------------------------
    def hold_desc(self) -> str:
        h = self.hold_target
        if h is None:
            return ""
        if h[0] == "system":
            s = next((w.system for w in self.watches if w.system.id == h[1]), None)
            return f"Holding on system {s.name if s else ''}"
        return f"Holding on {self._hold_name}"

    _hold_name = ""

    def hold(self, on: bool | None = None, what: str = "auto") -> bool:
        """Hold (what='auto': the channel being heard, else the current system; 'system': the
        system).  on=None toggles.  Returns the new state."""
        with self.lock:
            if on is None:
                on = self.hold_target is None
            if not on:
                self.hold_target = None
                self._bump()
                return False
            c = self.follow
            if c is not None and what != "system":
                self.hold_target = ("tg", c.key)
                self._hold_name = f"{c.name} ({c.system.name})"
            else:
                sysobj = c.system if c is not None else (self.stop.watches[0].system if self.stop.watches else None)
                if sysobj is None:
                    return False
                self.hold_target = ("system", sysobj.id)
            self._bump()
            return True

    def skip(self) -> None:
        """Leave the current call (comes back on the next one)."""
        with self.lock:
            c = self.follow
            if c is not None:
                self._skipped.add(c.seq)
                self._stop_follow()

    def lockout(self, permanent: bool = False) -> str:
        """Lock out what is being heard.  Temporary: until the scanner is restarted.  Permanent:
        saved in the database (unlisted talkgroups go to the system's avoid list).  Returns what
        was locked out ('' if nothing)."""
        with self.lock:
            c = self.follow
            if c is None:
                return ""
            if permanent:
                if c.channel is not None:
                    c.channel.lockout = True
                elif c.tgid and c.tgid not in c.system.avoid_tgids:
                    c.system.avoid_tgids.append(c.tgid)
                self._db_changed()
            else:
                self.temp_lockouts.add(c.key)
            name = c.name
            self._stop_follow()
            return name

    def unlock_all_temporary(self) -> None:
        with self.lock:
            self.temp_lockouts.clear()
            self._bump()

    def priority(self) -> bool | None:
        """Toggle priority of the talkgroup/channel being heard (unlisted talkgroups are added to
        the system under 'Found while scanning').  Returns the new state, None if nothing."""
        with self.lock:
            c = self.follow
            if c is None:
                return None
            if c.channel is None:
                if c.conventional:
                    return None
                dep = c.system.department("Found while scanning")
                c.channel = L.Channel(name=f"TG {c.tgid}", tgid=c.tgid)
                dep.channels.append(c.channel)
                c.dept = dep
                self.allowed_depts.add(dep.id)
            c.channel.priority = not c.channel.priority
            self._db_changed()
            return c.channel.priority

    def record(self, on: bool | None = None) -> bool:
        """Record the call being heard (on=None toggles).  Returns whether it is recording."""
        with self.lock:
            if on is None:
                on = self._rec is None
            if on and self.follow is not None:
                self._start_recording(self.follow)
            elif not on:
                self._stop_recording()
            return self._rec is not None

    def set_avoid_encrypted(self, on: bool) -> None:
        with self.lock:
            self.avoid_encrypted = bool(on)
            self._bump()

    def set_record_all(self, on: bool) -> None:
        with self.lock:
            self.record_all = bool(on)

    def _db_changed(self) -> None:
        self._bump()
        if self.on_db_changed is not None:
            try:
                self.on_db_changed()
            except Exception:  # noqa: BLE001
                pass

    def selection_changed(self, location) -> bool:
        """True if scanning at `location` would watch different sites/channels (restart then)."""
        def ids(sel):
            return sorted((s.system.id, tuple(sorted(x.id for x in s.sites)), tuple(sorted(d.id for d in s.departments)))
                          for s in sel)
        return ids(self.db.selection(location)) != ids(self.selection)

    def stats(self) -> dict:
        snap = self.snapshot()
        return {"locked": any(w["locked"] for w in snap["watches"]), "calls": len(snap["calls"]),
                "logged": self.logged, "stops": len(self.stops)}

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            for c in list(self.active.values()):
                self._end_call(c, self._t)
            self._stop_follow()
            self.closed = True
            for st in self.stops:
                for rx in st.receivers.values():
                    try:
                        rx.close()
                    except Exception:  # noqa: BLE001
                        pass
                st.receivers = {}
        self.tick()


class _Detection:
    """Collects ~detect_s of each control channel (filter bank) then scores every protocol."""

    def __init__(self, fs: float, watches: list, detect_s: float):
        self.fs = fs
        self.watches = list(watches)
        self.chz = _make_channelizer(fs, [w.offset for w in self.watches])
        self.resid = _residuals(self.chz, [w.offset for w in self.watches])
        self.need = int(detect_s * self.chz.fs_out)
        self.bufs = [[] for _ in self.watches]
        self.n = 0
        self.started = False
        self.done = False
        self.results: dict = {}

    def feed(self, x: np.ndarray) -> None:
        if self.started or self.n >= self.need:
            return
        y = self.chz.process(x)
        if y.shape[1]:
            for i in range(len(self.watches)):
                self.bufs[i].append(y[i].copy())
            self.n += y.shape[1]

    def ready(self) -> bool:
        return self.n >= self.need

    def run(self) -> None:
        try:
            for w, b, r in zip(self.watches, self.bufs, self.resid):
                z = np.concatenate(b) if b else np.zeros(0, np.complex64)
                declared = None if w.system.type in ("Auto", "Conventional") else w.system.type
                order = ([declared] if declared else []) + [p for p in MODULES if p != declared]
                self.results[w] = detect_protocols(z, self.chz.fs_out, r, order)
        finally:
            self.bufs = []
            self.done = True


# --------------------------------------------------------------------------
# Control-channel finder
# --------------------------------------------------------------------------
BANDS = [("VHF 150-174 MHz", 150e6, 174e6), ("UHF 450-470 MHz", 450e6, 470e6),
         ("700 MHz 763-776 MHz", 763e6, 776e6), ("800 MHz 851-869 MHz", 851e6, 869e6),
         ("900 MHz 935-940 MHz", 935e6, 940e6)]


def finder_steps(bands, fs: float, dc_guard: float = 60e3) -> list[tuple[float, float, float, str]]:
    """Tunings that cover each band: [(centre, lo, hi, band label)].  A tuning sees
    centre +-0.4 fs except +-dc_guard around the DC spike, so neighbouring tunings are
    0.4 fs - dc_guard apart (each one's hole falls in the next one's view); a band narrower
    than that gets one tuning with the hole just below it."""
    out = []
    step = 0.4 * fs - dc_guard
    for label, lo, hi in bands:
        if hi - lo <= step:
            ctrs = [lo - dc_guard]
        else:
            ctrs = [lo + 0.4 * fs]
            while ctrs[-1] + 0.4 * fs < hi:
                ctrs.append(ctrs[-1] + step)
            if len(ctrs) == 1:
                ctrs.append(ctrs[0] + step)
        for c in ctrs:
            out.append((c, max(lo, c - 0.4 * fs), min(hi, c + 0.4 * fs), label))
    return out


def find_carriers(frames_db: np.ndarray, fs: float, center: float, min_snr_db: float = 10.0,
                  max_width_hz: float = 30e3, occupancy: float = 0.9, dc_guard: float = 50e3,
                  lo: float | None = None, hi: float | None = None) -> list[dict]:
    """Steady narrow carriers in a stack of spectra (rows: time, columns: fft-shifted bins, dB).
    Returns [{"freq", "level_db", "snr_db", "width_hz", "occupancy"}] strongest first."""
    P = np.asarray(frames_db, np.float64)
    if P.ndim != 2 or P.shape[0] == 0:
        return []
    nfr, nfft = P.shape
    df = fs / nfft
    avg = 10 * np.log10(np.mean(10 ** (P / 10), axis=0))
    floor = float(np.median(avg))
    freqs = center + (np.arange(nfft) - nfft / 2) * df
    mask = (np.abs(freqs - center) > dc_guard) & (np.abs(freqs - center) < 0.42 * fs)
    if lo is not None:
        mask &= freqs >= lo
    if hi is not None:
        mask &= freqs <= hi
    above = (avg > floor + min_snr_db) & mask
    out = []
    i = 0
    while i < nfft:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < nfft and above[j + 1]:
            j += 1
        seg = slice(i, j + 1)
        if (j - i + 1) * df > 2 * max_width_hz:        # part of something wide (TV, LTE, Wi-Fi...)
            i = j + 1
            continue
        k = i + int(np.argmax(avg[seg]))
        peak = avg[k]
        # width at -10 dB from the peak (but above floor + 3 dB)
        a, b = k, k
        while a - 1 >= 0 and avg[a - 1] > max(peak - 10, floor + 3):
            a -= 1
        while b + 1 < nfft and avg[b + 1] > max(peak - 10, floor + 3):
            b += 1
        width = (b - a + 1) * df
        occ = float(np.mean(P[:, k] > floor + min_snr_db - 3))
        if width <= max_width_hz and occ >= occupancy:
            # power-weighted centre of the carrier
            w = 10 ** (avg[a:b + 1] / 10)
            fc = float(np.sum(freqs[a:b + 1] * w) / np.sum(w))
            out.append({"freq": fc, "level_db": round(float(peak), 1), "snr_db": round(float(peak - floor), 1),
                        "width_hz": round(width), "occupancy": round(occ, 2)})
        i = j + 1
    out.sort(key=lambda d: -d["snr_db"])
    return out


class ControlChannelFinder:
    """engine.extra object: sweeps `bands` at `fs`, listens `psd_s` at each step for steady
    narrow carriers, then `detect_s` more to run detect() on the strongest `max_per_step`.
    results() lists what was found; `done` turns True after one pass."""

    def __init__(self, bands=BANDS, fs: float = 20e6, retune=None, center_getter=None, threaded: bool = True,
                 psd_s: float = 1.0, detect_s: float = 1.0, min_snr_db: float = 10.0,
                 max_width_hz: float = 30e3, occupancy: float = 0.9, max_per_step: int = 12,
                 settle_blocks: int = 3, only=None):
        """only: frequencies in Hz; carriers anywhere else are ignored."""
        self.only = None if only is None else sorted(float(f) for f in only)
        self.fs = float(fs)
        self.steps = finder_steps(bands, self.fs)
        if not self.steps:
            raise ValueError("no bands to search")
        self.retune_cb = retune
        self.center_getter = center_getter
        self.threaded = threaded
        self.psd_s, self.detect_s = psd_s, detect_s
        self.min_snr_db, self.max_width_hz, self.occupancy = min_snr_db, max_width_hz, occupancy
        self.max_per_step = max_per_step
        self.settle_blocks = settle_blocks
        self.nfft = int(min(16384, 2 ** math.ceil(math.log2(self.fs / 2500.0))))
        self.lock = threading.RLock()
        self._results: list[dict] = []
        self.version = 0
        self.done = False
        self.closed = False
        self.si = -1
        self.center = self.steps[0][0]
        self._next_step()

    def _next_step(self) -> None:
        self.si += 1
        if self.si >= len(self.steps):
            self.done = True
            self.phase = "done"
            return
        ctr = self.steps[self.si][0]
        self.center = ctr
        self.phase = "psd"
        self._frames = []
        self._t = 0.0
        self._want = ctr if (self.retune_cb is not None and self.si > 0) else None
        self._settle = self.settle_blocks if self.si > 0 else 0
        self._det = None
        self._cands = []
        if self._want is not None:
            try:
                self.retune_cb(ctr)
            except Exception:  # noqa: BLE001
                self._want = None

    @property
    def first_center(self) -> float:
        return self.steps[0][0]

    def progress(self) -> tuple[int, int, str]:
        i = min(self.si, len(self.steps) - 1)
        return min(self.si, len(self.steps)), len(self.steps), self.steps[i][3]

    def gap(self) -> None:
        pass

    def process(self, iq) -> None:
        if self.done or self.closed or iq is None or len(iq) == 0:
            return
        x = np.asarray(iq, np.complex64)
        with self.lock:
            if self._want is not None:
                c = self.center_getter() if self.center_getter is not None else self._want
                if c is None or abs(float(c) - self._want) > 1.0:
                    return
                self._want = None
            if self._settle > 0:
                self._settle -= 1
                return
            self._t += x.size / self.fs
            if self.phase == "psd":
                p = psd_db(x, self.nfft)
                if p is not None:
                    self._frames.append(p)
                if self._t >= self.psd_s:
                    _ctr, lo, hi, label = self.steps[self.si]
                    cands = find_carriers(np.array(self._frames), self.fs, self.center, self.min_snr_db,
                                          self.max_width_hz, self.occupancy, lo=lo, hi=hi)
                    if self.only is not None:
                        cands = [c for c in cands if any(abs(c["freq"] - f) < 4e3 for f in self.only)]
                    cands = cands[:self.max_per_step]
                    for c in cands:
                        c.update(band=label, protocol="", score=None, state="checking")
                    self._cands = cands
                    self._results += cands
                    self.version += 1
                    if not cands or not available_protocols():
                        for c in cands:
                            c["state"] = "carrier (no decoder to check it)" if not available_protocols() else ""
                        self._next_step()
                        return
                    self.phase = "detect"
                    self._det = _FinderDetection(self.fs, [c["freq"] - self.center for c in cands], self.detect_s)
            elif self.phase == "detect":
                det = self._det
                det.feed(x)
                if det.ready() and not det.started:
                    det.started = True
                    if self.threaded:
                        threading.Thread(target=det.run, name="find-detect", daemon=True).start()
                    else:
                        det.run()
                if det.done:
                    for c, scores in zip(self._cands, det.results):
                        best = scores[0] if scores else ("", 0.0)
                        c["scores"] = [(p, round(s, 2)) for p, s in scores[:4]]
                        if best[1] >= 0.5:
                            c.update(protocol=best[0], score=round(best[1], 2), state="control channel")
                        else:
                            c.update(score=round(best[1], 2) if scores else None, state="steady carrier")
                    self.version += 1
                    self._next_step()

    def results(self) -> list[dict]:
        """Everything found so far: likely control channels first, then by signal."""
        with self.lock:
            out = [dict(r) for r in self._results]
        out.sort(key=lambda r: (0 if r.get("protocol") else 1, -(r.get("score") or 0), -r["snr_db"]))
        return out

    def stats(self) -> dict:
        i, n, label = self.progress()
        return {"step": i, "steps": n, "band": label, "found": len(self._results), "done": self.done}

    def close(self) -> None:
        self.closed = True


class _FinderDetection:
    def __init__(self, fs, offsets, detect_s):
        self.chz = _make_channelizer(fs, offsets)
        self.resid = _residuals(self.chz, offsets)
        self.need = int(detect_s * self.chz.fs_out)
        self.bufs = [[] for _ in offsets]
        self.n = 0
        self.started = self.done = False
        self.results: list = []

    def feed(self, x):
        if self.started or self.n >= self.need:
            return
        y = self.chz.process(x)
        if y.shape[1]:
            for i in range(y.shape[0]):
                self.bufs[i].append(y[i].copy())
            self.n += y.shape[1]

    def ready(self):
        return self.n >= self.need

    def run(self):
        try:
            for b, r in zip(self.bufs, self.resid):
                z = np.concatenate(b) if b else np.zeros(0, np.complex64)
                self.results.append(detect_protocols(z, self.chz.fs_out, r))
        finally:
            self.bufs = []
            self.done = True


def snap_channel(f: float) -> float:
    """The 6.25 kHz / 5 kHz raster frequency a measured carrier most likely sits on."""
    best = min((round(f / r) * r for r in (6.25e3, 5e3, 12.5e3)), key=lambda g: abs(g - f))
    return best if abs(best - f) < 1.5e3 else round(f, -2)


def system_from_finds(found: list[dict], name: str = "") -> L.System:
    """'Add to a new system': a System with one site holding the chosen control channels; its type
    is the most common detected protocol ('Auto' when none was detected)."""
    protos = [f.get("protocol") for f in found if f.get("protocol")]
    typ = max(set(protos), key=protos.count) if protos else "Auto"
    freqs = sorted(float(f["freq"]) for f in found)
    site = L.Site(name="Site 1", control_channels=[snap_channel(f) for f in freqs])
    label = name or f"Found {time.strftime('%Y-%m-%d')} {typ}"
    return L.System(name=label, type=typ, sites=[site], id_search=True)
