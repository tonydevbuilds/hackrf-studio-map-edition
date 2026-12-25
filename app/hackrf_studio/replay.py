"""Decode a recording: run a saved IQ file through the app's receivers offline,
as fast as the CPU allows.  Receive only.

`replay(path, make_receiver)` reads a SigMF recording (or a raw hackrf_transfer
.cs8 / .cs16 / .cf32 file, given its rate and centre) in blocks and feeds them to
a receiver; it returns the receiver's events, each stamped with the time into
the recording.  `replay_many()` reads the file once for several receivers.

`DECODERS` lists the receivers the "Decode a recording" dialog offers.  Each
entry says whether it fits a recording's centre and rate (the same channel
plans the live tabs use: plan_tuning() of acars, ism, sonde, lora, p25, eot, and
supported() of ADS-B / AIS), builds the receiver with threaded=False (decoding
happens inside process(), so event times are exact to a block) and turns its
events into table rows.

`ReplayDialog` is the dialog: pick a file, tick the receivers that fit, Run;
the results go into a table that can be saved as CSV.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Recording", "open_recording", "iter_blocks", "replay", "replay_many", "DECODERS", "Decoder",
           "fitting_decoders", "find_narrow_carriers", "events_to_csv", "ReplayDialog", "CSV_COLUMNS"]

RAW_DTYPES = {"ci8": (np.int8, 128.0), "ci16": (np.int16, 32768.0), "cf32": (np.float32, 1.0)}
BLOCK_S = 0.05


# ======================================================================================
# reading
# ======================================================================================
@dataclass
class Recording:
    path: str
    data_path: str
    dtype: str
    fs: float
    center: float
    samples: int
    start_time: float | None = None          # epoch of the first sample (SigMF core:datetime)
    description: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return self.samples / self.fs if self.fs else 0.0

    @property
    def lo(self) -> float:
        return self.center - self.fs / 2

    @property
    def hi(self) -> float:
        return self.center + self.fs / 2


_FREQ_RX = re.compile(r"(\d+(?:\.\d+)?)\s*([kKmMgG])[hH][zZ]")
_RATE_RX = re.compile(r"(\d+(?:\.\d+)?)\s*([kKmM])sps", re.I)


def _from_name(path: str) -> tuple[float | None, float | None]:
    """(centre, rate) written in a file name like 'iq_20261220_101530_100.1000MHz' or
    'capture_433.92MHz_2Msps.cs8'."""
    base = os.path.basename(path)
    f = None
    for m in _FREQ_RX.finditer(base):
        f = float(m.group(1)) * {"k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()]
    r = None
    m = _RATE_RX.search(base)
    if m:
        r = float(m.group(1)) * {"k": 1e3, "m": 1e6}[m.group(2).lower()]
    return f, r


def open_recording(path: str, fs: float | None = None, center: float | None = None,
                   dtype: str | None = None) -> Recording:
    """SigMF (.sigmf-meta or .sigmf-data next to its meta) or a raw IQ file.  For raw files
    fs and centre come from the arguments, else from the file name; dtype from the
    argument or the extension (.cs8 = ci8...)."""
    base, ext = os.path.splitext(path)
    meta_path = base + ".sigmf-meta"
    if ext.lower() in (".sigmf-meta", ".sigmf-data") and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8-sig") as f:
            m = json.load(f)
        g = m.get("global", {})
        cap = (m.get("captures") or [{}])[0]
        dt = str(g.get("core:datatype", "cf32_le")).split("_")[0]
        if dt not in RAW_DTYPES:
            raise ValueError(f"unsupported SigMF datatype {g.get('core:datatype')}")
        data = base + ".sigmf-data"
        t0 = None
        s = cap.get("core:datetime")
        if isinstance(s, str) and s:
            try:
                t0 = _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
            except ValueError:
                t0 = None
        n = os.path.getsize(data) // (2 * np.dtype(RAW_DTYPES[dt][0]).itemsize)
        return Recording(path, data, dt, float(fs or g.get("core:sample_rate", 2e6)),
                         float(center if center is not None else cap.get("core:frequency", 0.0)), int(n), t0,
                         str(g.get("core:description", "")), m)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if dtype is None:
        from .sources import guess_dtype
        dtype = guess_dtype(path)
    if dtype not in RAW_DTYPES:
        raise ValueError(f"unsupported sample format {dtype}")
    nf, nr = _from_name(path)
    fs = fs or nr
    center = center if center is not None else nf
    if not fs or center is None:
        raise ValueError("a raw IQ file needs its sample rate and centre frequency")
    n = os.path.getsize(path) // (2 * np.dtype(RAW_DTYPES[dtype][0]).itemsize)
    return Recording(path, path, dtype, float(fs), float(center), int(n), os.path.getmtime(path) - n / float(fs))


def iter_blocks(rec: Recording, block_s: float = BLOCK_S, start_s: float = 0.0, stop_s: float | None = None):
    """Yield (seconds into the recording at the block's start, complex64 block)."""
    np_t, scale = RAW_DTYPES[rec.dtype]
    if os.path.getsize(rec.data_path) < 2 * np.dtype(np_t).itemsize:
        return                                       # empty file: numpy can't map it
    raw = np.memmap(rec.data_path, dtype=np_t, mode="r")
    try:
        total = raw.size // 2
        n = max(1024, int(rec.fs * block_s))
        pos = int(max(0.0, start_s) * rec.fs)
        end = total if stop_s is None else min(total, int(stop_s * rec.fs))
        while pos < end:
            k = min(n, end - pos)
            # always a copy: a view would keep the file mapped (and locked on Windows) after we stop
            a = np.array(raw[2 * pos:2 * (pos + k)], np.float32)
            if scale != 1.0:
                a /= scale
            yield pos / rec.fs, a.view(np.complex64)
            pos += k
    finally:
        # also when the reader stops early (Stop pressed): Windows won't let the
        # Recordings tab rename or delete a file that is still mapped
        del raw


# ======================================================================================
# running receivers
# ======================================================================================
def _take(rx) -> list:
    for name in ("take_events", "take_messages", "take_frames"):
        fn = getattr(rx, name, None)
        if fn is not None:
            return list(fn() or [])
    return []


def _finish(rx) -> None:
    for name in ("finish", "flush"):
        fn = getattr(rx, name, None)
        if fn is not None:
            fn()
            return


def replay(path_or_rec, make_receiver, block_s: float = BLOCK_S, progress=None, cancel=None,
           **open_kw) -> list[dict]:
    """Feed a recording to the receiver `make_receiver(fs, center)` builds (an object with
    process(iq) and take_events() / take_messages() / take_frames(); finish() or flush() is
    called at the end, close() if it has one).  Returns its events as dicts with
    "rec_time_s" (seconds into the recording, to a block) added, and "time" set to
    the recording's clock when known.  progress(fraction) is called now and then;
    cancel() returning True stops early."""
    rec = path_or_rec if isinstance(path_or_rec, Recording) else open_recording(path_or_rec, **open_kw)
    out = replay_many(rec, [("rx", make_receiver)], block_s, progress, cancel)
    return [e for _k, e in out]


def replay_many(rec: Recording, makers, block_s: float = BLOCK_S, progress=None, cancel=None,
                stats: dict | None = None) -> list[tuple[str, dict]]:
    """Several receivers over one read of the file.  makers: [(key, make_receiver)].
    Returns [(key, event)] in recording order.  stats (if given) gets per-key CPU seconds,
    the recording length and the wall time."""
    rxs = []
    for key, mk in makers:
        rxs.append((key, mk(rec.fs, rec.center)))
    cpu = {k: 0.0 for k, _ in rxs}
    out: list[tuple[str, dict]] = []
    t_wall = time.perf_counter()
    last_p = 0.0

    def collect(key, rx, t_rec):
        for e in _take(rx):
            e = dict(e) if isinstance(e, dict) else {"value": e}
            e["rec_time_s"] = round(float(t_rec), 3)
            if rec.start_time is not None:
                e["time"] = rec.start_time + float(t_rec)
            out.append((key, e))

    t_end = 0.0
    try:
        for t0, iq in iter_blocks(rec, block_s):
            t_end = t0 + iq.size / rec.fs
            for key, rx in rxs:
                c0 = time.thread_time()
                rx.process(iq)
                collect(key, rx, t_end)
                cpu[key] += time.thread_time() - c0
            if progress is not None and (t_end - last_p >= 0.5 or t_end >= rec.seconds):
                last_p = t_end
                progress(min(1.0, t_end / max(rec.seconds, 1e-9)))
            if cancel is not None and cancel():
                break
        for key, rx in rxs:
            _finish(rx)
            collect(key, rx, t_end)
    finally:
        for _key, rx in rxs:
            close = getattr(rx, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
    if stats is not None:
        wall = time.perf_counter() - t_wall
        stats.update(cpu_s=cpu, seconds=t_end, wall_s=wall, speed=(t_end / wall) if wall > 0 else 0.0)
    out.sort(key=lambda ke: ke[1]["rec_time_s"])
    return out


# ======================================================================================
# the receivers the dialog offers
# ======================================================================================
@dataclass
class Fit:
    ok: bool
    why: str
    cfg: dict = field(default_factory=dict)


@dataclass
class Decoder:
    key: str
    label: str
    fit: object                    # fn(rec: Recording, options: dict) -> Fit
    make: object                   # fn(fs, center, cfg) -> receiver
    row: object                    # fn(event) -> (freq Hz or None, summary text)


def _inside(rec: Recording, f: float, edge: float = 0.45, dc_guard: float = 0.0) -> bool:
    d = f - rec.center
    return abs(d) <= edge * rec.fs and abs(d) >= dc_guard


def _mhz(f) -> str:
    return f"{float(f) / 1e6:.4f}"


# ---- ADS-B ------------------------------------------------------------------------------
class _AdsbAdapter:
    def __init__(self, fs: float, center: float):
        from . import adsb
        self.adsb = adsb
        self.fs, self.center = fs, center
        self.tracker = adsb.AdsbTracker()
        self.demod = adsb.ModeSDemod(fs)
        self.ev: list[dict] = []

    def process(self, iq):
        for msg in self.demod.process(iq):
            self.tracker.handle(msg)
            icao = msg[1:4].hex().upper()
            ac = self.tracker.aircraft.get(icao)
            e = {"icao": icao, "df": msg[0] >> 3, "raw": msg.hex(), "freq": self.adsb.ADSB_FREQ}
            if ac is not None:
                for k in ("callsign", "altitude", "lat", "lon", "speed", "track", "squawk"):
                    v = getattr(ac, k, None)
                    if v not in (None, ""):
                        e[k] = v
            self.ev.append(e)

    def take_events(self):
        out, self.ev = self.ev, []
        return out


def _fit_adsb(rec, _opt):
    from . import adsb
    if adsb.AdsbReceiver.supported(rec.fs, rec.center):
        return Fit(True, "1090 MHz at the centre")
    if _inside(rec, adsb.ADSB_FREQ, 0.5):
        return Fit(False, "needs 1090 MHz at the centre and 2, 4 or 8 Msps")
    return Fit(False, "1090 MHz not in the recording")


def _row_adsb(e):
    parts = [e.get("icao", "")]
    for k, fmt in (("callsign", "{}"), ("altitude", "{} ft"), ("lat", "{:.4f}"), ("lon", "{:.4f}")):
        if e.get(k) not in (None, ""):
            parts.append(fmt.format(e[k]))
    return e.get("freq"), f"DF{e.get('df')} " + " ".join(str(p) for p in parts)


# ---- AIS --------------------------------------------------------------------------------
class _AisAdapter:
    def __init__(self, fs, center):
        from .decoders import ais
        self.fs, self.center = fs, center
        self.ev: list[dict] = []
        self.rx = ais.AisReceiver(ais.AisTracker(), emit=self._emit)

    def _emit(self, _kind, text, message=None, **_kw):
        e = dict(message or {})
        e["summary"] = text
        from .decoders import ais
        e["freq"] = ais.CHANNELS.get(e.get("channel"), None)
        self.ev.append(e)

    def process(self, iq):
        self.rx.process(iq, self.fs, self.center)

    def take_events(self):
        out, self.ev = self.ev, []
        return out


def _fit_ais(rec, _opt):
    from .decoders import ais
    if ais.AisReceiver.supported(rec.fs, rec.center):
        return Fit(True, "both AIS channels inside")
    return Fit(False, "AIS channels 161.975 / 162.025 MHz not both inside")


# ---- ACARS ------------------------------------------------------------------------------
def _fit_acars(rec, _opt):
    from .decoders import acars
    chans = [dict(c) for c in acars.US_CHANNELS if _inside(rec, c["freq"], 0.45, 20e3)]
    if not chans:
        return Fit(False, "no ACARS channel inside")
    try:
        acars.plan_tuning([c["freq"] for c in chans])     # same span limits as the live tab
    except ValueError as e:
        return Fit(False, str(e))
    for c in chans:
        c["freq_offset"] = c["freq"] - rec.center
    return Fit(True, f"{len(chans)} channel(s): " + ", ".join(_mhz(c["freq"]) for c in chans), {"channels": chans})


def _make_acars(fs, center, cfg):
    from .decoders import acars
    return acars.AcarsReceiver(fs, cfg["channels"], threaded=False)


def _row_acars(e):
    t = " ".join(str(e.get(k, "")) for k in ("flight", "registration", "label")).strip()
    txt = str(e.get("text", ""))
    return e.get("freq"), f"{t}: {txt[:120]}"


# ---- ISM sensors --------------------------------------------------------------------------
def _fit_ism(rec, _opt):
    from .decoders import ism
    if rec.fs < 250e3:
        return Fit(False, "needs at least 250 ksps")
    best = None
    for label, f in ism.BANDS.items():
        _c, _fs, _off = ism.plan_tuning(f, rec.fs)
        if _inside(rec, f, 0.45) and (best is None or abs(f - rec.center) < abs(best[1] - rec.center)):
            best = (label, f)
    if best is None:
        return Fit(False, "no ISM sensor band (315 / 433.92 / 915 MHz) inside")
    return Fit(True, f"{best[0]} inside", {"freq": best[1], "offset": best[1] - rec.center})


def _make_ism(fs, center, cfg):
    from .decoders import ism
    return ism.IsmReceiver(fs, cfg["offset"], threaded=False)


def _row_ism(e):
    fields = e.get("fields") or {}
    parts = [str(e.get("model", "")), f"id {e.get('id')}" if e.get("id") is not None else ""]
    for k, v in fields.items():
        if k in ("mic",):
            continue
        parts.append(f"{k}={v}")
    return None, " ".join(p for p in parts if p)


# ---- radiosondes -------------------------------------------------------------------------------
def _fit_sonde(rec, _opt):
    from .decoders import sonde
    for key, band in sonde.BANDS.items():
        lo = max(band["lo"], rec.center - 0.45 * rec.fs)
        hi = min(band["hi"], rec.center + 0.45 * rec.fs)
        if hi - lo >= 20e3:
            sonde.plan_tuning([{"type": "search", "band": key}])        # validates the band key
            chans = [{"type": "search", "kind": key, "band": key, "center": rec.center, "lo": lo, "hi": hi}]
            # the live receiver searches every 2 s; a recording is short, so look for the
            # carriers in its first 2 s first and decode those from the start
            first = next(iter_blocks(rec, 2.0), (0.0, np.zeros(0, np.complex64)))[1]
            found = sonde.find_carriers(first, rec.fs, rec.center, key, lo, hi) if first.size else []
            for f in found:
                chans.append({"freq": f, "freq_offset": f - rec.center, "type": "MK2A" if key == "1680" else "auto"})
            txt = f"searches {_mhz(lo)}–{_mhz(hi)} MHz"
            if found:
                txt += "; found " + ", ".join(_mhz(f) for f in found)
            return Fit(True, txt, {"channels": chans})
    return Fit(False, "not in 400–406 or 1676–1682 MHz")


def _make_sonde(fs, center, cfg):
    from .decoders import sonde
    return sonde.SondeReceiver(fs, cfg["channels"], threaded=False)


def _row_sonde(e):
    parts = [str(e.get("type", "")), str(e.get("serial", "") or "")]
    if e.get("alt_m") is not None:
        parts.append(f"{e['alt_m']:.0f} m")
    if e.get("lat") is not None:
        parts.append(f"{e['lat']:.4f}, {e['lon']:.4f}")
    if e.get("temp_C") is not None:
        parts.append(f"{e['temp_C']:.1f} °C")
    parts.append("CRC ok" if e.get("crc_ok") else "CRC bad")
    return e.get("freq"), " ".join(p for p in parts if p)


# ---- LoRa / Meshtastic ---------------------------------------------------------------------------
def _fit_lora(rec, opt):
    from .decoders import lora, meshtastic
    chans = opt.get("lora_channels")
    if not chans:
        chans = meshtastic.preset_channels(list(meshtastic.PRESETS))
    keep = []
    for c in chans:
        if abs(c["freq"] - rec.center) + c["bw"] / 2 <= 0.45 * rec.fs and rec.fs >= 2 * c["bw"]:
            keep.append(dict(c, freq_offset=c["freq"] - rec.center))
    if not keep:
        return Fit(False, "no Meshtastic preset channel inside")
    try:
        lora.plan_tuning([{"freq": c["freq"], "bw": c["bw"]} for c in keep], dc_guard=0.0)
    except ValueError as e:
        return Fit(False, str(e))
    return Fit(True, f"{len(keep)} channel(s): " + ", ".join(c.get("label", _mhz(c["freq"])) for c in keep[:4]) +
               ("…" if len(keep) > 4 else ""), {"channels": keep})


def _make_lora(fs, center, cfg):
    from .decoders import lora
    return lora.LoraReceiver(fs, cfg["channels"], threaded=False)


def _row_lora(e):
    p = e.get("payload")
    ln = e.get("length", len(p) if isinstance(p, (bytes, bytearray)) else 0)
    return e.get("freq"), (f"{e.get('label', '')}: {ln} bytes, CRC {'ok' if e.get('crc_ok') else 'bad'}, "
                           f"SNR {e.get('snr_db', 0):.1f} dB")


# ---- P25 control channel ----------------------------------------------------------------------------
P25_BANDS = [(136e6, 174e6), (380e6, 512e6), (764e6, 870e6), (896e6, 941e6)]


def find_narrow_carriers(rec: Recording, count: int = 6, seconds: float = 2.0, min_above_db: float = 12.0,
                         width=(5e3, 16e3)) -> list[float]:
    """Steady narrow carriers (a P25 control channel never stops) in the first seconds:
    centre frequencies (Hz) of the strongest, at most `count`."""
    nfft = 1 << int(round(math.log2(max(256.0, rec.fs / 1e3))))     # ~1 kHz bins
    acc = None
    nb = 0
    for _t, iq in iter_blocks(rec, 0.1, 0.0, seconds):
        m = iq.size // nfft
        if m < 1:
            continue
        seg = iq[:m * nfft].reshape(m, nfft) * np.hanning(nfft).astype(np.float32)
        p = (np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2).mean(axis=0)
        acc = p if acc is None else acc + p
        nb += 1
    if acc is None:
        return []
    db = 10 * np.log10(acc / nb + 1e-20)
    floor = float(np.median(db))
    f = rec.center + (np.arange(nfft) - nfft / 2) * rec.fs / nfft
    df = rec.fs / nfft
    above = db > floor + min_above_db
    above &= np.abs(f - rec.center) > 30e3
    above &= np.abs(f - rec.center) < 0.45 * rec.fs
    out = []
    d = np.diff(np.concatenate(([0], above.astype(np.int8), [0])))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        w = (e - s) * df
        if width[0] * 0.5 <= w <= width[1] * 1.5:
            lin = 10 ** (db[s:e] / 10)
            out.append((float(db[s:e].max()), float(np.sum(f[s:e] * lin) / np.sum(lin))))
    out.sort(reverse=True)
    return [round(fc / 125.0) * 125.0 for _lv, fc in out[:count]]


def _fit_p25(rec, opt):
    from .decoders import p25
    if not any(lo <= rec.center <= hi or lo <= rec.lo <= hi or lo <= rec.hi <= hi for lo, hi in P25_BANDS):
        return Fit(False, "not in a P25 band")
    freqs = [float(f) for f in (opt.get("p25_freqs") or [])]
    how = "given"
    if not freqs:
        freqs = find_narrow_carriers(rec)
        how = "found"
    freqs = [f for f in freqs if _inside(rec, f, 0.45, 10e3)]
    if not freqs:
        return Fit(False, "no control channel given or found (type its frequency)")
    try:
        p25.plan_tuning(freqs, dc_guard=0.0)
    except ValueError as e:
        return Fit(False, str(e))
    chans = [{"freq": f, "freq_offset": f - rec.center, "label": f"P25 {_mhz(f)} MHz"} for f in freqs]
    return Fit(True, f"control channel(s) {how}: " + ", ".join(_mhz(f) for f in freqs), {"channels": chans})


def _make_p25(fs, center, cfg):
    from .decoders import p25
    return p25.P25Receiver(fs, cfg["channels"], threaded=False)


def _row_p25(e):
    parts = [str(e.get("name", ""))]
    for k in ("talkgroup", "source", "channel", "channel_freq", "wacn", "system_id", "site"):
        if e.get(k) is not None:
            v = e[k]
            parts.append(f"{k}={_mhz(v) + ' MHz' if k == 'channel_freq' else v}")
    if e.get("encrypted"):
        parts.append("(encrypted)")
    if e.get("protected"):
        parts.append("(protected)")
    return e.get("freq"), " ".join(parts)


# ---- EOT / HOT ------------------------------------------------------------------------------------
def _fit_eot(rec, _opt):
    from .decoders import eot
    kinds = [k for k, f in eot.FREQS.items() if _inside(rec, f, 0.45, 10e3)]
    if not kinds:
        return Fit(False, "457.9375 / 452.9375 MHz not inside")
    _c, _fs, chans = eot.plan_tuning(tuple(kinds))
    chans = [dict(c, freq_offset=c["freq"] - rec.center) for c in chans]
    return Fit(True, ", ".join(f"{c['kind']} {_mhz(c['freq'])}" for c in chans), {"channels": chans})


def _make_eot(fs, center, cfg):
    from .decoders import eot
    return eot.EotReceiver(fs, cfg["channels"], threaded=False)


def _row_eot(e):
    if e.get("kind") == "HOT":
        return e.get("freq"), f"HOT unit {e.get('unit_address')}: {e.get('command_name', e.get('command'))}"
    return e.get("freq"), (f"EOT unit {e.get('unit_address')}: {e.get('pressure_psi')} psi, "
                           f"{'moving' if e.get('motion') else 'stopped'}, battery {e.get('battery', '')}"
                           + (" EMERGENCY" if e.get("emergency") else ""))


DECODERS: list[Decoder] = [
    Decoder("adsb", "ADS-B aircraft (1090 MHz)", _fit_adsb, lambda fs, c, cfg: _AdsbAdapter(fs, c), _row_adsb),
    Decoder("ais", "AIS ships (162 MHz)", _fit_ais, lambda fs, c, cfg: _AisAdapter(fs, c),
            lambda e: (e.get("freq"), e.get("summary", ""))),
    Decoder("acars", "ACARS (129–137 MHz)", _fit_acars, _make_acars, _row_acars),
    Decoder("ism", "ISM sensors (315 / 433.92 / 915 MHz)", _fit_ism, _make_ism, _row_ism),
    Decoder("sonde", "Weather balloons (radiosondes)", _fit_sonde, _make_sonde, _row_sonde),
    Decoder("lora", "LoRa / Meshtastic (US presets)", _fit_lora, _make_lora, _row_lora),
    Decoder("p25", "P25 control channel", _fit_p25, _make_p25, _row_p25),
    Decoder("eot", "Railroad EOT / HOT", _fit_eot, _make_eot, _row_eot),
]
DECODER_BY_KEY = {d.key: d for d in DECODERS}


def fitting_decoders(rec: Recording, options: dict | None = None) -> list[tuple[Decoder, Fit]]:
    """Every decoder with whether (and why) it fits this recording."""
    out = []
    for d in DECODERS:
        try:
            fit = d.fit(rec, options or {})
        except Exception as e:                       # a decoder module failing to import, etc.
            fit = Fit(False, f"unavailable: {type(e).__name__}: {e}")
        out.append((d, fit))
    return out


def run_decoders(rec: Recording, chosen: list[tuple[Decoder, Fit]], progress=None, cancel=None,
                 stats: dict | None = None) -> list[dict]:
    """Run the chosen (decoder, fit) pairs over one read of the file.  Returns table rows:
    {"rec_time_s", "time", "decoder", "freq", "summary", "event"}."""
    makers = [(d.key, (lambda fs, c, d=d, f=f: d.make(fs, c, f.cfg))) for d, f in chosen]
    rows = []
    for key, e in replay_many(rec, makers, progress=progress, cancel=cancel, stats=stats):
        d = DECODER_BY_KEY[key]
        try:
            freq, summary = d.row(e)
        except Exception as ex:
            freq, summary = e.get("freq"), f"({type(ex).__name__} formatting the event)"
        rows.append({"rec_time_s": e["rec_time_s"], "time": e.get("time"), "decoder": d.label,
                     "decoder_key": key, "freq": freq if freq is not None else e.get("freq"),
                     "summary": summary, "event": e})
    return rows


CSV_COLUMNS = ["rec_time_s", "utc", "decoder", "freq_mhz", "summary", "details"]


def _jsonable(v):
    if isinstance(v, (bytes, bytearray)):
        return v.hex()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def events_to_csv(rows: list[dict], path: str) -> int:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for r in rows:
            utc = ""
            if r.get("time"):
                utc = _dt.datetime.fromtimestamp(r["time"], _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            ev = {k: v for k, v in (r.get("event") or {}).items() if k not in ("rec_time_s", "time")}
            w.writerow([f"{r['rec_time_s']:.3f}", utc, r["decoder"],
                        "" if r.get("freq") is None else f"{float(r['freq']) / 1e6:.6f}", r["summary"],
                        json.dumps(_jsonable(ev), ensure_ascii=False, default=str)])
    return len(rows)


# ======================================================================================
# dialog
# ======================================================================================
try:
    from PySide6 import QtCore, QtWidgets
except ImportError:                                  # pragma: no cover
    QtCore = QtWidgets = None


if QtWidgets is not None:
    class ReplayDialog(QtWidgets.QDialog):
        """Tools → Decode a recording…  Lists the receivers that fit the file and runs them
        offline.  open_file(path) preselects a file (from the Recordings tab)."""

        COLS = ["Time in rec.", "Receiver", "MHz", "What"]

        def __init__(self, parent=None, folder: str | None = None, settings=None):
            super().__init__(parent)
            self.setWindowTitle("Decode a recording")
            self.resize(900, 600)
            self.folder = folder or os.path.join(os.path.expanduser("~"), "HackRF Recordings")
            self.settings = settings
            self.rec: Recording | None = None
            self.rows: list[dict] = []
            self._thread: threading.Thread | None = None
            self._worker = None
            self.last_stats: dict = {}
            lay = QtWidgets.QVBoxLayout(self)
            row = QtWidgets.QHBoxLayout()
            self.path = QtWidgets.QLineEdit()
            self.path.setPlaceholderText("SigMF (.sigmf-meta / .sigmf-data) or raw .cs8 / .cs16 / .cf32")
            b = QtWidgets.QPushButton("Browse…")
            b.clicked.connect(self._browse)
            row.addWidget(QtWidgets.QLabel("File"))
            row.addWidget(self.path, 1)
            row.addWidget(b)
            lay.addLayout(row)
            raw = QtWidgets.QHBoxLayout()
            self.center = QtWidgets.QDoubleSpinBox()
            self.center.setRange(0.0, 7000.0)
            self.center.setDecimals(4)
            self.center.setSuffix(" MHz")
            self.rate = QtWidgets.QDoubleSpinBox()
            self.rate.setRange(0.0, 40.0)
            self.rate.setDecimals(3)
            self.rate.setSuffix(" Msps")
            self.p25 = QtWidgets.QLineEdit()
            self.p25.setPlaceholderText("P25 control channel MHz (optional, comma separated)")
            raw.addWidget(QtWidgets.QLabel("Raw files: centre"))
            raw.addWidget(self.center)
            raw.addWidget(QtWidgets.QLabel("rate"))
            raw.addWidget(self.rate)
            raw.addWidget(self.p25, 1)
            self.btn_check = QtWidgets.QPushButton("Check")
            self.btn_check.clicked.connect(self.inspect)
            raw.addWidget(self.btn_check)
            lay.addLayout(raw)
            self.info = QtWidgets.QLabel("")
            self.info.setWordWrap(True)
            lay.addWidget(self.info)
            self.list = QtWidgets.QListWidget()
            self.list.setMaximumHeight(170)
            lay.addWidget(self.list)
            act = QtWidgets.QHBoxLayout()
            self.btn_run = QtWidgets.QPushButton("▶ Decode")
            self.btn_run.setEnabled(False)
            self.btn_run.clicked.connect(self.start)
            self.btn_cancel = QtWidgets.QPushButton("Stop")
            self.btn_cancel.setEnabled(False)
            self.btn_cancel.clicked.connect(self.cancel)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setRange(0, 1000)
            self.btn_csv = QtWidgets.QPushButton("Save CSV…")
            self.btn_csv.setEnabled(False)
            self.btn_csv.clicked.connect(self._save_csv)
            act.addWidget(self.btn_run)
            act.addWidget(self.btn_cancel)
            act.addWidget(self.bar, 1)
            act.addWidget(self.btn_csv)
            lay.addLayout(act)
            self.table = QtWidgets.QTableWidget(0, len(self.COLS))
            self.table.setHorizontalHeaderLabels(self.COLS)
            self.table.horizontalHeader().setStretchLastSection(True)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.setSortingEnabled(False)
            lay.addWidget(self.table, 1)
            self.status = QtWidgets.QLabel("")
            lay.addWidget(self.status)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self._poll)
            self._progress = 0.0
            self._result = None
            self._cancel = False
            self.path.editingFinished.connect(self.inspect)

        # ---- file ------------------------------------------------------------------------
        def _browse(self):
            p, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Recording to decode", self.folder,
                "IQ recordings (*.sigmf-meta *.sigmf-data *.cs8 *.cs16 *.cf32 *.cfile *.iq *.raw *.bin);;All files (*)")
            if p:
                self.open_file(p)

        def open_file(self, path: str) -> None:
            self.path.setText(path)
            nf, nr = _from_name(path)
            if nf:
                self.center.setValue(nf / 1e6)
            if nr:
                self.rate.setValue(nr / 1e6)
            self.inspect()

        def _options(self) -> dict:
            freqs = []
            for part in re.split(r"[,\s;]+", self.p25.text().strip()):
                if part:
                    try:
                        freqs.append(float(part) * 1e6)
                    except ValueError:
                        pass
            return {"p25_freqs": freqs}

        def inspect(self) -> None:
            path = self.path.text().strip()
            self.list.clear()
            self.btn_run.setEnabled(False)
            self.rec = None
            if not path:
                return
            try:
                fs = self.rate.value() * 1e6 or None
                c = self.center.value() * 1e6 if self.center.value() > 0 else None
                is_sigmf = path.lower().endswith((".sigmf-meta", ".sigmf-data"))
                self.rec = open_recording(path, None if is_sigmf else fs, None if is_sigmf else c)
            except Exception as e:
                self.info.setText(f"<span style='color:#c33'>Can't open it: {e}</span>")
                return
            r = self.rec
            when = ""
            if r.start_time:
                when = ", recorded " + _dt.datetime.fromtimestamp(r.start_time).strftime("%Y-%m-%d %H:%M:%S")
            self.info.setText(f"{os.path.basename(r.path)}: {r.center / 1e6:.4f} MHz, {r.fs / 1e6:g} Msps, "
                              f"{r.dtype}, {r.seconds:.1f} s ({r.lo / 1e6:.3f}–{r.hi / 1e6:.3f} MHz){when}")
            any_ok = False
            for d, fit in fitting_decoders(r, self._options()):
                it = QtWidgets.QListWidgetItem(f"{d.label} — {fit.why}")
                it.setData(QtCore.Qt.UserRole, (d.key, fit))
                if fit.ok:
                    it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
                    it.setCheckState(QtCore.Qt.Checked)
                    any_ok = True
                else:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEnabled)
                self.list.addItem(it)
            self.btn_run.setEnabled(any_ok)
            if not any_ok:
                self.status.setText("No receiver fits this recording's frequency and rate.")

        def chosen(self) -> list[tuple[Decoder, Fit]]:
            out = []
            for i in range(self.list.count()):
                it = self.list.item(i)
                key, fit = it.data(QtCore.Qt.UserRole)
                if fit.ok and it.checkState() == QtCore.Qt.Checked:
                    out.append((DECODER_BY_KEY[key], fit))
            return out

        # ---- running -------------------------------------------------------------------------
        def start(self) -> None:
            if self.rec is None or self._thread is not None:
                return
            ch = self.chosen()
            if not ch:
                return
            self.rows = []
            self.table.setRowCount(0)
            self.btn_run.setEnabled(False)
            self.btn_cancel.setEnabled(True)
            self.btn_csv.setEnabled(False)
            self.status.setText("Decoding…")
            self._progress = 0.0
            self._result = None
            self._cancel = False
            rec = self.rec

            def work():
                stats: dict = {}
                try:
                    rows = run_decoders(rec, ch, progress=lambda p: setattr(self, "_progress", p),
                                        cancel=lambda: self._cancel, stats=stats)
                    self._result = (rows, stats, "")
                except Exception as e:
                    self._result = ([], stats, f"{type(e).__name__}: {e}")
            self._thread = threading.Thread(target=work, name="replay", daemon=True)
            self._thread.start()
            self.timer.start(100)

        def cancel(self) -> None:
            self._cancel = True

        def wait(self, timeout: float = 600.0) -> None:
            """Block until a run finishes (tests, scripts)."""
            if self._thread is not None:
                self._thread.join(timeout)
            self._poll()

        def _poll(self) -> None:
            self.bar.setValue(int(1000 * self._progress))
            if self._thread is None or self._thread.is_alive() or self._result is None:
                return
            self._thread = None
            self.timer.stop()
            rows, stats, err = self._result
            self.show_rows(rows)
            self.last_stats = stats
            self.btn_run.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            if err:
                self.status.setText(f"<span style='color:#c33'>Stopped: {err}</span>")
                return
            speed = stats.get("speed", 0.0)
            per = ", ".join(f"{DECODER_BY_KEY[k].label.split(' (')[0]}: "
                            f"{sum(1 for r in rows if r['decoder_key'] == k)}"
                            for k in stats.get("cpu_s", {}))
            self.status.setText(f"{len(rows)} decoded in {stats.get('wall_s', 0):.1f} s "
                                f"({speed:.1f}× real time) — {per}")

        def show_rows(self, rows: list[dict]) -> None:
            self.rows = list(rows)
            self.table.setRowCount(len(rows))
            for i, r in enumerate(rows):
                vals = [f"{r['rec_time_s']:.2f} s", r["decoder"],
                        "" if r.get("freq") is None else f"{float(r['freq']) / 1e6:.4f}", r["summary"]]
                for j, v in enumerate(vals):
                    self.table.setItem(i, j, QtWidgets.QTableWidgetItem(v))
            self.table.resizeColumnsToContents()
            self.btn_csv.setEnabled(bool(rows))

        def _save_csv(self) -> None:
            base = os.path.splitext(os.path.basename(self.rec.path if self.rec else "decoded"))[0]
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save results", os.path.join(
                self.folder, base + "_decoded.csv"), "CSV (*.csv)")
            if p:
                self.save_csv(p)

        def save_csv(self, path: str) -> int:
            n = events_to_csv(self.rows, path)
            self.status.setText(f"Saved {n} rows to {path}")
            return n

        def closeEvent(self, e):
            self._cancel = True
            if self._thread is not None:
                self._thread.join(5.0)
            super().closeEvent(e)
else:                                                  # pragma: no cover
    ReplayDialog = None
