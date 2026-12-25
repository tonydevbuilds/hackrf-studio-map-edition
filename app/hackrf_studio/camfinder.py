"""Camera finder: look for hidden wireless cameras.  Detection only, receive only.

Two kinds of camera radio are looked for:

1. Analog video transmitters ("wireless spy cameras", FPV cameras) on 900 MHz,
   1.2-1.3 GHz, 2.4 GHz and 5.8 GHz.  The HackRF steps across each band
   (20 Msps, 7.5 MHz steps so the centre spike of one tuning is covered by its
   neighbours), every block's spectrum goes into the same SweepAccumulator the
   drone signal finder uses, and dronefinder.analyze() / classify() pick out
   wide, steady, FM-shaped carriers: analog video.  For those the finder never
   shows a picture itself: the view emits watchVideoRequested(freq) and the app
   opens its FPV video tab on that frequency.

2. Wi-Fi cameras on 2.4 GHz.  The finder dwells on Wi-Fi channels (1, 6, 11 by
   default; 20 Msps, centred on the channel) and decodes the 802.11 MAC header
   of every frame it can (decoders/wifi.py: DSSS 1-2 Mb/s and legacy OFDM 6-54
   Mb/s; HT/VHT frames are not decoded).  Only addresses, frame type and length
   are used: payloads are encrypted (WPA2/3) and are never looked at.  A device
   is listed as a likely camera when
     * its MAC address (OUI, the first three bytes) belongs to a camera or
       smart-home vendor in CAMERA_OUIS (a small built-in table), and/or
     * it sends a steady high rate of data frames to an access point
       (to-DS, >= 20 frames/s with >= 300 bytes on average over 5 s): what a
       video stream uploading to the cloud looks like.
   Randomised (locally administered) addresses are marked: phones use them,
   cameras rarely do.

3. A strength meter for walking to one: track_freq() holds the HackRF on an
   analog video carrier (rfmeter.PowerTrack, optional tone); track_mac() stays
   on a Wi-Fi device's channel and shows the signal level of its frames.

`CameraFinder` runs on the radio thread as engine.tool (step(engine, src, iq)
every block); the GUI reads snapshot() and calls track_*() / resume() (they
only set a flag the radio thread picks up).
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np

__all__ = ["CameraFinder", "WifiDeviceTracker", "CAMERA_OUIS", "oui_lookup", "is_random_mac", "parse_mac_header",
           "VIDEO_BANDS", "WIFI_CHANNELS", "RATE", "wifi_channel_freq"]

RATE = 20e6                        # one tuning covers 20 MHz; Wi-Fi needs exactly this
STEP = 7.5e6                       # tuning step across a video band (0.375 fs)
BIN_HZ = 100e3                     # resolution of the band spectrum
SETTLE_BLOCKS = 2                  # blocks ignored after a retune
MEASURE_BLOCKS = 3
WIFI_DWELL_S = 3.0
VIDEO_FPS = 20.0                   # uplink data frames per second that look like a video stream
VIDEO_MIN_BYTES = 300
VIDEO_WINDOW_S = 5.0
MAX_DEVICES = 3000                 # forget the longest-unheard devices past this (phones change addresses)

# key -> (label, from Hz, to Hz); keys are dronefinder's band keys so its analysis applies
VIDEO_BANDS = {
    "900": ("900 MHz", 860e6, 1000e6),
    "1200": ("1.2–1.3 GHz", 1000e6, 1400e6),
    "2400": ("2.4 GHz", 2350e6, 2530e6),
    "5800": ("5.8 GHz", 5300e6, 5960e6),
}
try:                                   # same ranges as the FPV tab when it is available
    from . import fpv as _fpv
    for _k, _name in (("900", "900 MHz"), ("1200", "1.2–1.3 GHz"), ("2400", "2.4 GHz"), ("5800", "5.8 GHz")):
        if _name in _fpv.BAND_RANGES:
            VIDEO_BANDS[_k] = (VIDEO_BANDS[_k][0],) + tuple(_fpv.BAND_RANGES[_name])
except Exception:                      # pragma: no cover
    pass

WIFI_CHANNELS = [1, 6, 11]


def wifi_channel_freq(ch: int) -> float:
    if ch == 14:
        return 2484e6
    return (2407 + 5 * ch) * 1e6 if ch <= 14 else (5000 + 5 * ch) * 1e6


# ---------------------------------------------------------------------------
# vendors
# ---------------------------------------------------------------------------
# OUI -> (vendor, weight).  weight 1.0: the vendor makes mostly cameras / doorbells;
# 0.5: smart-home or Wi-Fi module makers whose chips are in many cameras (and in plugs,
# bulbs, phones...).  A small best-effort table from public IEEE registrations; extend it
# with add_ouis() / load_oui_file().
_CAM = 1.0
_IOT = 0.5
_RAW_OUIS = {
    "Hikvision": (_CAM, "44:19:B6 4C:BD:8F 54:C4:15 BC:AD:28 C0:56:E3 28:57:BE C4:2F:90 A4:14:37 18:68:CB "
                        "8C:E7:48 E0:BA:AD 24:28:FD 98:DF:82"),
    "Dahua": (_CAM, "3C:EF:8C 90:02:A9 4C:11:BF E0:50:8B 14:A7:8B 38:AF:29 A0:BD:1D BC:32:5F 9C:14:63"),
    "Wyze": (_CAM, "2C:AA:8E D0:3F:27 7C:78:B2 80:48:2C"),
    "Ring (Amazon)": (_CAM, "34:3E:A4 90:48:6C 54:E0:19 18:7F:88 5C:47:5E 64:9A:63 9C:76:13"),
    "Arlo": (_CAM, "A4:11:62 48:62:64"),
    "Blink (Amazon)": (_CAM, "F4:B8:5E 74:AB:93"),
    "Reolink": (_CAM, "EC:71:DB"),
    "Eufy / Anker": (_CAM, "8C:85:80 98:FA:9B 2C:AC:44 A4:77:58"),
    "TP-Link (Tapo)": (_IOT, "50:C7:BF 60:32:B1 98:DA:C4 B0:BE:76 1C:61:B4 54:AF:97 5C:62:8B 6C:5A:B0 30:DE:4B "
                             "3C:52:A1 78:8C:B5 AC:84:C6 14:EB:B6 9C:A2:F4 E8:48:B8 F4:F2:6D 34:60:F9 A8:42:A1"),
    "Xiaomi": (_IOT, "28:6C:07 34:CE:00 64:09:80 78:11:DC 7C:49:EB 50:EC:50 04:CF:8C 5C:E5:0C 44:23:7C 0C:1D:AF "
                     "58:44:98 98:FA:E3 F0:B4:29 9C:9D:7E 64:90:C1 B0:E2:35"),
    "Tuya": (_IOT, "10:D5:61 38:1F:8D 50:8A:06 1C:90:FF 84:E3:42 D8:1F:12 68:57:2D"),
    "Espressif (ESP32/ESP8266 module)": (
        _IOT, "24:0A:C4 24:6F:28 30:AE:A4 3C:71:BF 84:CC:A8 84:F3:EB A4:CF:12 AC:67:B2 BC:DD:C2 C4:4F:33 CC:50:E3 "
              "DC:4F:22 EC:FA:BC 5C:CF:7F 60:01:94 18:FE:34 7C:9E:BD 08:3A:F2 94:B9:7E 40:22:D8 48:3F:DA E8:DB:84 "
              "C8:C9:A3 10:52:1C 34:94:54 58:BF:25 98:F4:AB A8:48:FA 3C:61:05 8C:AA:B5 30:83:98 24:62:AB B4:E6:2D "
              "2C:F4:32 80:7D:3A 68:C6:3A 84:0D:8E 30:C6:F7 EC:62:60 24:A1:60 70:03:9F 78:21:84 9C:9C:1F E0:98:06 "
              "C4:5B:BE 10:97:BD 7C:DF:A1 34:85:18 48:E7:29 54:32:04 40:91:51 64:B7:08 C0:49:EF 3C:E9:0E E8:68:E7 "
              "F4:CF:A2 50:02:91 B8:D6:1A D8:BF:C0 34:AB:95 44:17:93 CC:DB:A7"),
}
CAMERA_OUIS: dict[str, tuple[str, float]] = {}


def add_ouis(vendor: str, ouis, weight: float = _CAM) -> None:
    """Add OUIs ("AA:BB:CC" strings) for a vendor."""
    for o in ouis:
        o = o.strip().upper().replace("-", ":").replace(".", "")
        if len(o) == 6 and ":" not in o:                 # AABBCC
            o = ":".join(o[i:i + 2] for i in range(0, 6, 2))
        if len(o) == 8:
            CAMERA_OUIS[o] = (vendor, float(weight))


for _v, (_w, _s) in _RAW_OUIS.items():
    add_ouis(_v, _s.split(), _w)


def load_oui_file(path: str) -> int:
    """Extra OUIs from a CSV/text file: 'AA:BB:CC,Vendor[,weight]' per line.  Returns how many."""
    n = 0
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            parts = [p.strip().strip('"') for p in line.replace(";", ",").replace("\t", ",").split(",")]
            if len(parts) < 2 or line.startswith("#"):
                continue
            try:
                w = float(parts[2]) if len(parts) > 2 and parts[2] else _CAM
            except ValueError:
                w = _CAM
            before = len(CAMERA_OUIS)
            add_ouis(parts[1], [parts[0]], w)
            n += len(CAMERA_OUIS) - before or 1
    return n


def oui_lookup(mac: str) -> tuple[str, float] | None:
    """(vendor, weight) for a MAC address 'aa:bb:cc:dd:ee:ff', or None."""
    return CAMERA_OUIS.get(mac.upper()[:8].replace("-", ":"))


def is_random_mac(mac: str) -> bool:
    """Locally administered address (bit 1 of the first byte): randomised, phones mostly."""
    try:
        return bool(int(mac[:2], 16) & 0x02)
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# 802.11 MAC header (addresses and type only)
# ---------------------------------------------------------------------------
def _mac(b: bytes) -> str:
    return ":".join(f"{x:02x}" for x in b)


def parse_mac_header(frame: bytes) -> dict | None:
    """Frame control, addresses and length of an 802.11 frame (FCS removed).  The body is
    not looked at.  Returns None for frames too short to carry a transmitter address."""
    if len(frame) < 10:
        return None
    fc0, fc1 = frame[0], frame[1]
    if fc0 & 0x03:
        return None                                  # protocol version must be 0
    ftype = (fc0 >> 2) & 0x03                        # 0 mgmt, 1 control, 2 data
    sub = fc0 >> 4
    to_ds, from_ds = bool(fc1 & 0x01), bool(fc1 & 0x02)
    out = {"type": ("mgmt", "ctrl", "data", "ext")[ftype], "subtype": sub, "to_ds": to_ds, "from_ds": from_ds,
           "protected": bool(fc1 & 0x40), "length": len(frame), "ra": _mac(frame[4:10]), "ta": None,
           "bssid": None}
    if ftype == 1:                                   # control: only RTS / BlockAck(Req) / PS-Poll carry a TA
        if sub in (8, 9, 10, 11) and len(frame) >= 16:
            out["ta"] = _mac(frame[10:16])
        return out
    if len(frame) < 24:
        return None
    a1, a2, a3 = _mac(frame[4:10]), _mac(frame[10:16]), _mac(frame[16:22])
    out["ta"] = a2
    if ftype == 0:
        out["bssid"] = a3
    elif ftype == 2:
        if to_ds and not from_ds:
            out["bssid"] = a1
        elif from_ds and not to_ds:
            out["bssid"] = a2
        elif not to_ds and not from_ds:
            out["bssid"] = a3
    if ftype == 0 and sub in (5, 8):                 # beacon / probe response: the SSID is public
        try:
            from .decoders.wifi import parse_mgmt
            m = parse_mgmt(frame)
            if m:
                out["ssid"] = m.get("ssid", "")
        except Exception:
            pass
    return out


class WifiDeviceTracker:
    """Per-transmitter statistics from decoded 802.11 frames (addresses only)."""

    def __init__(self, window_s: float = VIDEO_WINDOW_S):
        self.window_s = float(window_s)
        self.devices: dict[str, dict] = {}
        self.aps: dict[str, str] = {}                # BSSID -> SSID (from beacons)
        self.frames = 0
        self.lock = threading.Lock()

    def handle(self, frame: dict, channel: int | None, t: float | None = None) -> dict | None:
        """frame: a WifiReceiver on_frame dict ({"frame": bytes, "rssi_db", ...})."""
        t = time.time() if t is None else float(t)
        h = parse_mac_header(bytes(frame.get("frame", b"")))
        if h is None or not h["ta"]:
            return None
        ta = h["ta"]
        if int(ta[:2], 16) & 0x01:
            return None                              # group address: not a transmitter
        with self.lock:
            self.frames += 1
            d = self.devices.get(ta)
            if d is None:
                if len(self.devices) >= MAX_DEVICES:
                    self._forget_oldest()
                d = self.devices[ta] = {"mac": ta, "first": t, "last": t, "frames": 0, "data": 0, "uplink": 0,
                                        "beacons": 0, "bytes_up": 0, "rssi": None, "rssi_max": -200.0,
                                        "channel": channel, "bssid": None, "ssid": "", "is_ap": False,
                                        "_up": deque(), "rssi_hist": deque(maxlen=300)}
            d["last"] = t
            d["frames"] += 1
            if channel is not None:
                d["channel"] = channel
            r = frame.get("rssi_db")
            if r is not None:
                r = float(r)
                d["rssi"] = r if d["rssi"] is None else 0.7 * d["rssi"] + 0.3 * r
                d["rssi_max"] = max(d["rssi_max"], r)
                d["rssi_hist"].append((t, r))
            if h["type"] == "mgmt" and h["subtype"] in (5, 8):
                d["beacons"] += 1
                d["is_ap"] = True
                if h.get("ssid") is not None:
                    d["ssid"] = h["ssid"]
                    self.aps[ta] = h["ssid"]
            if h["type"] == "data":
                d["data"] += 1
                if h["bssid"] and h["bssid"] != ta:
                    d["bssid"] = h["bssid"]
                if h["to_ds"] and not h["from_ds"]:
                    d["uplink"] += 1
                    d["bytes_up"] += h["length"]
                    d["_up"].append((t, h["length"]))
            up = d["_up"]
            while up and up[0][0] < t - self.window_s:
                up.popleft()
            return d

    def _forget_oldest(self) -> None:
        """Drop the quarter of the devices heard longest ago, so hours in a busy place
        (phones rotate their random addresses) don't grow the table without end."""
        old = sorted(self.devices, key=lambda m: self.devices[m]["last"])[:max(1, len(self.devices) // 4)]
        for m in old:
            del self.devices[m]

    @staticmethod
    def _rates(d: dict, now: float, window: float) -> tuple[float, float]:
        up = [(t, n) for t, n in d["_up"] if t >= now - window]
        if len(up) < 2:
            return 0.0, 0.0
        span = max(up[-1][0] - up[0][0], 1e-3)
        span = max(span, min(window, now - d["first"]))
        fps = (len(up) - 1) / span if span > 0 else 0.0
        kbps = sum(n for _t, n in up) * 8 / 1e3 / max(span, 1e-3)
        return fps, kbps

    def snapshot(self, now: float | None = None, max_age_s: float = 600.0) -> list[dict]:
        """Devices, most camera-like first: mac, vendor, score 0..1, reasons, uplink_fps, kbps,
        rssi, channel, last, random_mac, ssid (of its AP)."""
        now = time.time() if now is None else float(now)
        out = []
        with self.lock:
            for d in self.devices.values():
                if now - d["last"] > max_age_s:
                    continue
                fps, kbps = self._rates(d, min(now, d["last"] + 1.0), self.window_s)
                avg_len = (sum(n for _t, n in d["_up"]) / len(d["_up"])) if d["_up"] else 0.0
                vend = oui_lookup(d["mac"])
                rnd = is_random_mac(d["mac"])
                score, why = 0.0, []
                if vend:
                    score += 0.55 * vend[1]
                    why.append(f"{vend[0]} address" + ("" if vend[1] >= 1 else " (cameras and other smart devices)"))
                video = fps >= VIDEO_FPS and avg_len >= VIDEO_MIN_BYTES
                if video:
                    score += 0.45
                    why.append(f"steady upload {fps:.0f} frames/s, {kbps:.0f} kbit/s: looks like a video stream")
                elif fps >= 5:
                    score += 0.1
                    why.append(f"uploading {fps:.0f} frames/s")
                if rnd:
                    score *= 0.5
                    why.append("randomised address (usually a phone or laptop)")
                if d["is_ap"]:
                    score *= 0.3
                    why.append("access point")
                ap_ssid = self.aps.get(d["bssid"] or "", "") if d["bssid"] else ""
                out.append({"mac": d["mac"], "vendor": vend[0] if vend else "", "score": round(min(1.0, score), 2),
                            "reasons": "; ".join(why), "video_like": video, "uplink_fps": round(fps, 1),
                            "kbps": round(kbps, 1), "frames": d["frames"], "uplink": d["uplink"],
                            "rssi": None if d["rssi"] is None else round(d["rssi"], 1),
                            "rssi_max": round(d["rssi_max"], 1), "channel": d["channel"], "first": d["first"],
                            "last": d["last"], "random_mac": rnd, "is_ap": d["is_ap"],
                            "ssid": d["ssid"] or ap_ssid, "bssid": d["bssid"]})
        out.sort(key=lambda r: (-r["score"], -(r["rssi"] if r["rssi"] is not None else -200)))
        return out

    def device(self, mac: str) -> dict | None:
        with self.lock:
            return self.devices.get(mac.lower())

    def clear(self) -> None:
        with self.lock:
            self.devices.clear()
            self.aps.clear()
            self.frames = 0


# ---------------------------------------------------------------------------
# the radio-thread tool
# ---------------------------------------------------------------------------
def _psd_db(iq: np.ndarray, nfft: int) -> np.ndarray | None:
    try:
        from .dsp import psd_db
        # 64 FFTs per block (the waterfall uses 16): a steadier average, so a wideband FM
        # signal's max-hold stays close to its average and it reads as "steady"
        return psd_db(iq, nfft, max_frames=64)
    except Exception:                                # pragma: no cover
        return None


class CameraFinder:
    """engine.tool for the camera finder.  bands: VIDEO_BANDS keys; wifi_channels: 2.4 GHz
    channel numbers ([] = no Wi-Fi).  Expects 20 Msps (RATE); at other rates the video sweep
    still works (smaller steps) and the Wi-Fi part is skipped."""

    def __init__(self, bands=("900", "1200", "2400", "5800"), wifi_channels=WIFI_CHANNELS,
                 wifi_dwell_s: float = WIFI_DWELL_S, tunable: bool = True):
        from .survey import SweepAccumulator
        self.bands = [b for b in bands if b in VIDEO_BANDS]
        self.wifi_channels = list(wifi_channels or [])
        self.wifi_dwell_s = float(wifi_dwell_s)
        self.tunable = tunable
        self.acc = {k: SweepAccumulator(VIDEO_BANDS[k][1], VIDEO_BANDS[k][2], BIN_HZ) for k in self.bands}
        self.passes = dict.fromkeys(self.bands, 0)
        self.wifi = WifiDeviceTracker()
        self._wifi_rx = None
        self.lock = threading.Lock()
        self.mode = "sweep"                  # sweep | track_freq | track_mac
        self.target: dict | None = None
        self._pending: tuple | None = None   # command from the GUI thread
        self._plan: list[tuple] = []
        self._i = -1
        self._settle = 0
        self._measured = 0
        self._dwell_until = 0.0
        self._cur: tuple | None = None
        self._fs = None
        self.sweeps = 0
        self.status = "Starting…"
        self.notes: list[str] = []
        self._track = None
        self._mac_level = -200.0
        self._mac_peak = -200.0
        self._mac_hist: deque = deque(maxlen=600)
        self._mac_last = 0.0
        self._cache_key = None
        self._cache_video: list[dict] = []
        self.video_hits: dict[float, dict] = {}
        self.blocks = 0
        self.clock: float | None = None      # stream time (wall clock at the first block + samples seen)

    # ---- GUI thread -----------------------------------------------------------------------
    def track_freq(self, freq: float, bw: float = 8e6, tone: bool = False) -> None:
        self._pending = ("track_freq", float(freq), float(bw), bool(tone))

    def track_mac(self, mac: str, channel: int | None = None, tone: bool = False) -> None:
        d = self.wifi.device(mac)
        ch = channel or (d or {}).get("channel") or (self.wifi_channels[0] if self.wifi_channels else 6)
        self._pending = ("track_mac", mac.lower(), int(ch), bool(tone))

    def resume(self) -> None:
        """Back to sweeping."""
        self._pending = ("sweep",)

    def reset_peak(self) -> None:
        with self.lock:
            if self._track is not None:
                self._track.reset_peak()
            self._mac_peak = self._mac_level

    # ---- plan --------------------------------------------------------------------------------
    def _build_plan(self, fs: float) -> list[tuple]:
        plan = []
        step = min(STEP, 0.375 * fs)
        for k in self.bands:
            _lab, lo, hi = VIDEO_BANDS[k]
            c = lo + 0.4 * fs - step / 2
            while True:
                plan.append(("video", k, float(c)))
                if c + 0.4 * fs >= hi:
                    break
                c += step
            plan.append(("band_done", k, 0.0))
        if abs(fs - RATE) < 1.0:
            for ch in self.wifi_channels:
                plan.append(("wifi", ch, wifi_channel_freq(ch)))
        elif self.wifi_channels:
            self.notes = [f"Wi-Fi needs {RATE / 1e6:g} Msps (now {fs / 1e6:g}): only the video bands are swept"]
        return plan

    def _tune(self, engine, src, f: float) -> None:
        if self.tunable and getattr(src, "can_tune", True) and src.center_freq != f:
            src.set_center_freq(f)
            retune = getattr(engine, "_retune_demod", None)
            if retune is not None:
                retune()
        self._settle = SETTLE_BLOCKS

    def _next(self, engine, src) -> None:
        while True:
            self._i += 1
            if self._i >= len(self._plan):
                self._i = 0
                self.sweeps += 1
            step = self._plan[self._i]
            if step[0] == "band_done":
                with self.lock:
                    self.passes[step[1]] += 1
                continue
            break
        self._cur = step
        self._measured = 0
        if step[0] == "wifi":
            self._dwell_until = (self.clock or 0.0) + self.wifi_dwell_s
            if self._wifi_rx is not None:
                self._wifi_rx.reset()
            self.status = f"Listening to Wi-Fi channel {step[1]} ({step[2] / 1e6:.0f} MHz)"
        else:
            self.status = f"Sweeping {VIDEO_BANDS[step[1]][0]} for analog video: {step[2] / 1e6:.1f} MHz"
        self._tune(engine, src, step[2])

    def _wifi(self):
        if self._wifi_rx is None:
            from .decoders.wifi import WifiReceiver
            self._wifi_rx = WifiReceiver(self._on_frame, management_only=False)
        return self._wifi_rx

    def _on_frame(self, fr: dict) -> None:
        ch = self._cur[1] if self._cur and self._cur[0] in ("wifi", "track_mac") else None
        d = self.wifi.handle(fr, ch, self.clock)
        if d is not None and self.mode == "track_mac" and self.target and d["mac"] == self.target["mac"]:
            r = fr.get("rssi_db")
            if r is not None:
                with self.lock:
                    r = float(r)
                    self._mac_level = r if self._mac_level <= -199 else 0.6 * self._mac_level + 0.4 * r
                    self._mac_peak = max(self._mac_peak, self._mac_level)
                    self._mac_last = self.clock or time.time()

    # ---- radio thread ---------------------------------------------------------------------------
    def step(self, engine, src, iq) -> None:
        fs = float(src.sample_rate)
        self.blocks += 1
        if self.clock is None:
            self.clock = time.time()
        self.clock += iq.size / fs
        if self._pending is not None:
            cmd, self._pending = self._pending, None
            self._apply(cmd, engine, src)
        if self._fs != fs:
            self._fs = fs
            self._plan = self._build_plan(fs)
            self._i = -1
            if self.mode == "sweep":
                self._next(engine, src)
                return
        if self.mode == "track_freq":
            self._track.step(engine, src, iq)
            return
        if self.mode == "track_mac":
            if self._settle > 0:
                self._settle -= 1
                return
            self._wifi().process(iq, fs, src.center_freq)
            with self.lock:
                if self.clock - self._mac_last > 1.0 and self._mac_level > -199:
                    self._mac_level -= 0.5                   # not heard: let the meter sink slowly
                self._mac_hist.append(self._mac_level)
            return
        if not self._plan:
            return
        if self._settle > 0:
            self._settle -= 1
            return
        kind = self._cur[0]
        if kind == "video":
            self._measure(iq, fs, src.center_freq, self._cur[1])
            self._measured += 1
            if self._measured >= MEASURE_BLOCKS:
                self._next(engine, src)
        elif kind == "wifi":
            self._wifi().process(iq, fs, src.center_freq)
            if self.clock >= self._dwell_until:
                self._next(engine, src)

    def _apply(self, cmd: tuple, engine, src) -> None:
        if cmd[0] == "sweep":
            self.mode, self.target, self._track = "sweep", None, None
            self._fs = None                                  # rebuild the plan, start over
            return
        if cmd[0] == "track_freq":
            from .rfmeter import PowerTrack
            _c, f, bw, tone = cmd
            self.mode, self.target = "track_freq", {"freq": f, "bw": bw}
            self._track = PowerTrack(f, bw, tone=tone)
            self.status = f"Measuring {f / 1e6:.1f} MHz: walk or turn the antenna until it peaks"
            return
        if cmd[0] == "track_mac":
            _c, mac, ch, _tone = cmd
            self.mode, self.target = "track_mac", {"mac": mac, "channel": ch}
            self._cur = ("track_mac", ch, wifi_channel_freq(ch))
            with self.lock:
                self._mac_level = self._mac_peak = -200.0
                self._mac_hist.clear()
            if self._wifi_rx is not None:
                self._wifi_rx.reset()
            self._tune(engine, src, wifi_channel_freq(ch))
            self.status = f"Following {mac} on channel {ch}: walk or turn the antenna until it peaks"

    def _measure(self, iq: np.ndarray, fs: float, center: float, band: str) -> None:
        nfft = 1 << int(round(math.log2(max(64.0, fs / 20e3))))
        p = _psd_db(iq, nfft)
        if p is None:
            return
        df = fs / nfft
        f = center + (np.arange(nfft) - nfft / 2) * df
        keep = np.abs(f - center) <= 0.4 * fs
        keep &= np.abs(f - center) > 250e3                   # the HackRF's centre spike
        acc = self.acc[band]
        # power-average the fine bins into the accumulator's bins
        idx = np.floor((f - acc.f_lo) / acc.bin).astype(np.int64)
        keep &= (idx >= 0) & (idx < acc.n)
        if not keep.any():
            return
        idx_k = idx[keep]
        lin = 10 ** (p[keep].astype(np.float64) / 10)
        lo_i = int(idx_k.min())
        sums = np.bincount(idx_k - lo_i, weights=lin)
        cnt = np.bincount(idx_k - lo_i)
        ok = cnt > 0
        db = np.full(sums.size, np.nan)
        db[ok] = 10 * np.log10(sums[ok] / cnt[ok]) + 10 * math.log10(acc.bin / df)   # dB per acc bin
        lo_hz = acc.f_lo + lo_i * acc.bin
        line = "0,0,%.0f,%.0f,%.3f,%d," % (lo_hz, lo_hz + db.size * acc.bin, acc.bin, nfft) + \
               ",".join("nan" if not np.isfinite(v) else f"{v:.2f}" for v in db)
        with self.lock:
            acc.feed_line(line)

    # ---- results (GUI thread) ----------------------------------------------------------------------
    def video_signals(self) -> list[dict]:
        """Wide signals in the swept bands with the drone finder's guess (analog first)."""
        from . import dronefinder
        key = tuple(sorted(self.passes.items()))
        if key == self._cache_key:
            return list(self._cache_video)
        rows = []
        with self.lock:
            accs = {k: a for k, a in self.acc.items() if self.passes.get(k, 0) > 0}
            snap = {}
            for k, a in accs.items():
                c = type(a)(a.f_lo, a.f_hi, a.bin)
                c.avg, c.peak, c.live, c.hits = a.avg.copy(), a.peak.copy(), a.live.copy(), a.hits.copy()
                snap[k] = c
        for k, a in snap.items():
            r, _summary = dronefinder.analyze(a, [k], min_above_db=8.0, count=40)
            rows += [x for x in r if x["width"] >= 1.5e6]
        now = time.time()
        for r in rows:
            r["channel"] = dronefinder.fpv_channel(r["freq"]) or ""
            r["analog"] = r["kind"] == "analog"
            hk = round(r["freq"] / 2e6) * 2e6
            h = self.video_hits.get(hk)
            if h is None:
                h = self.video_hits[hk] = {"first": now, "count": 0}
            h["count"] += 1
            h["last"] = now
            r["first"], r["seen"] = h["first"], h["count"]
        rows.sort(key=lambda r: (not r["analog"], -r["above"]))
        self._cache_key, self._cache_video = key, rows
        return list(rows)

    def meter(self) -> dict | None:
        """The strength meter while tracking: level, peak, floor, above, history, target."""
        if self.mode == "track_freq" and self._track is not None:
            s = self._track.snapshot()
            s["target"] = dict(self.target or {})
            s["kind"] = "freq"
            return s
        if self.mode == "track_mac":
            with self.lock:
                return {"kind": "mac", "target": dict(self.target or {}), "level": self._mac_level,
                        "peak": self._mac_peak, "floor": -90.0, "above": self._mac_level + 90.0,
                        "history": list(self._mac_hist), "ref": "absolute",
                        "heard_s_ago": (self.clock - self._mac_last) if self._mac_last and self.clock else None}
        return None

    def snapshot(self) -> dict:
        return {"mode": self.mode, "status": self.status, "notes": list(self.notes), "sweeps": self.sweeps,
                "passes": dict(self.passes), "video": self.video_signals(),
                "wifi": self.wifi.snapshot(self.clock),
                "wifi_frames": self.wifi.frames, "meter": self.meter(),
                "progress": (max(0, self._i), len(self._plan))}
