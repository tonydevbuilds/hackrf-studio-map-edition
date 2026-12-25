"""Wi-Fi hotspot locator: list nearby Wi-Fi networks from their beacons and help walk to one.

Receive only, detection only.  Everything shown comes from the public beacons an access
point broadcasts about itself every ~0.1 s: network name, address (BSSID), channel and
the security it advertises (open, WEP, WPA, WPA2, WPA3, Enhanced Open, Enterprise).
Nothing connects, nothing is sent, and no traffic or password is looked at.

HotspotFinder is an engine.tool built on the camera finder's Wi-Fi channel hopper:
it hops the chosen channels (2.4 GHz and/or 5 GHz) at 20 Msps, and track() follows one
access point on its channel with a signal meter for walking toward it.
"""
from __future__ import annotations

import csv
import threading
import time

from .camfinder import CameraFinder, oui_lookup, is_random_mac, wifi_channel_freq

CH_24 = list(range(1, 12))                                 # US channels 1-11
CH_5 = [36, 40, 44, 48, 149, 153, 157, 161, 165]           # UNII-1 and UNII-3 (no radar channels)
DWELL_S = 0.6                                              # beacons come every ~102 ms

_AKM = {1: "802.1X", 2: "PSK", 3: "FT-802.1X", 4: "FT-PSK", 5: "802.1X", 6: "PSK", 8: "SAE", 9: "FT-SAE",
        11: "802.1X", 12: "802.1X", 18: "OWE", 24: "SAE", 25: "FT-SAE"}


channel_freq = wifi_channel_freq


def _akms(body: bytes, offset: int) -> set[str]:
    """AKM suite names from an RSN / WPA element body, reading from the pairwise count at offset."""
    out: set[str] = set()
    try:
        i = offset
        n = int.from_bytes(body[i:i + 2], "little")
        i += 2 + 4 * n
        n = int.from_bytes(body[i:i + 2], "little")
        i += 2
        for _ in range(n):
            out.add(_AKM.get(body[i + 3], f"AKM {body[i + 3]}"))
            i += 4
    except IndexError:
        pass
    return out


def security(ies: bytes, capability: int | None) -> dict:
    """What a beacon says about its security.

    Returns {"label": "Open" | "WEP" | "WPA" | "WPA2" | "WPA2/WPA3" | "WPA3" | "Enhanced Open" |
    "WPA2-Enterprise" | ..., "open": bool (no encryption at all), "enterprise": bool}."""
    from .decoders.wifi import iter_ies
    rsn, wpa = None, None
    for eid, val in iter_ies(ies):
        if eid == 48 and len(val) >= 8:
            rsn = _akms(val, 6) or {"PSK"}                # version(2) + group cipher(4)
        elif eid == 221 and val[:4] == b"\x00\x50\xf2\x01":
            wpa = _akms(val, 10) or {"PSK"}                # OUI+type(4) + version(2) + group(4)
    privacy = bool((capability or 0) & 0x0010)
    ent = False
    if rsn:
        ent = any("802.1X" in a for a in rsn)
        if rsn == {"OWE"}:
            label = "Enhanced Open"
        elif ent:
            label = "WPA3-Enterprise" if any("SAE" in a for a in rsn) else "WPA2-Enterprise"
        elif any("SAE" in a for a in rsn):
            label = "WPA2/WPA3" if any("PSK" in a for a in rsn) else "WPA3"
        else:
            label = "WPA2" if not wpa else "WPA/WPA2"
    elif wpa:
        ent = any("802.1X" in a for a in wpa)
        label = "WPA-Enterprise" if ent else "WPA"
    elif privacy:
        label = "WEP"
    else:
        label = "Open"
    return {"label": label, "open": label == "Open", "enterprise": ent}


def ds_channel(ies: bytes) -> int | None:
    from .decoders.wifi import iter_ies
    for eid, val in iter_ies(ies):
        if eid == 3 and len(val) == 1:
            return val[0]
    return None


class HotspotTracker:
    """Access points heard in beacons / probe responses, keyed by BSSID."""

    def __init__(self):
        self.aps: dict[str, dict] = {}
        self.beacons = 0
        self.lock = threading.Lock()

    def handle(self, fr: dict, channel: int | None, t: float | None = None) -> dict | None:
        from .decoders.wifi import parse_mgmt
        t = time.time() if t is None else float(t)
        frame = bytes(fr.get("frame", b""))
        m = parse_mgmt(frame)
        if not m or m["subtype"] not in (5, 8):
            return None
        bssid = m["bssid"]
        sec = security(m["ies"], m.get("capability"))
        ch = ds_channel(m["ies"]) or channel
        r = fr.get("rssi_db")
        with self.lock:
            self.beacons += 1
            a = self.aps.get(bssid)
            if a is None:
                a = self.aps[bssid] = {"bssid": bssid, "first": t, "rssi": None, "rssi_max": -200.0, "beacons": 0}
            a.update(last=t, ssid=m["ssid"], hidden=not m["ssid"].strip("\x00 "), channel=ch,
                     band="5 GHz" if (ch or 0) > 14 else "2.4 GHz", security=sec["label"], open=sec["open"],
                     enterprise=sec["enterprise"])
            a["beacons"] += 1
            if r is not None:
                r = float(r)
                a["rssi"] = r if a["rssi"] is None else 0.7 * a["rssi"] + 0.3 * r
                a["rssi_max"] = max(a["rssi_max"], r)
            return dict(a)

    def snapshot(self, now: float | None = None, max_age_s: float = 300.0) -> list[dict]:
        """Strongest first."""
        now = time.time() if now is None else float(now)
        out = []
        with self.lock:
            for a in self.aps.values():
                if now - a["last"] > max_age_s:
                    continue
                v = oui_lookup(a["bssid"])
                out.append(dict(a, vendor=v[0] if v else "", random_mac=is_random_mac(a["bssid"]),
                                rssi=None if a["rssi"] is None else round(a["rssi"], 1),
                                rssi_max=round(a["rssi_max"], 1)))
        out.sort(key=lambda r: -(r["rssi"] if r["rssi"] is not None else -200))
        return out

    def clear(self) -> None:
        with self.lock:
            self.aps.clear()
            self.beacons = 0


def save_csv(rows: list[dict], path: str) -> int:
    cols = ["ssid", "bssid", "security", "open", "channel", "band", "rssi", "rssi_max", "vendor", "beacons",
            "first", "last"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # BOM: Excel reads names as UTF-8
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[c])) if c in ("first", "last")
                        else r.get(c, "") for c in cols])
    return len(rows)


class HotspotFinder(CameraFinder):
    """engine.tool: hop Wi-Fi channels and list access points; track(bssid) follows one."""

    def __init__(self, channels=CH_24, dwell_s: float = DWELL_S, tunable: bool = True):
        super().__init__(bands=(), wifi_channels=list(channels), wifi_dwell_s=dwell_s, tunable=tunable)
        self.hotspots = HotspotTracker()

    def _wifi(self):
        if self._wifi_rx is None:
            from .decoders.wifi import WifiReceiver
            self._wifi_rx = WifiReceiver(self._on_frame, management_only=True)
        return self._wifi_rx

    def _on_frame(self, fr: dict) -> None:
        ch = self._cur[1] if self._cur and self._cur[0] in ("wifi", "track_mac") else None
        self.hotspots.handle(fr, ch, self.clock)
        super()._on_frame(fr)

    def _next(self, engine, src) -> None:
        super()._next(engine, src)
        if self._cur and self._cur[0] == "wifi":
            ch = self._cur[1]
            self.status = f"Listening for hotspots on channel {ch} ({channel_freq(ch) / 1e6:.0f} MHz)"

    def _build_plan(self, fs: float) -> list[tuple]:
        plan = super()._build_plan(fs)
        if self.notes:
            self.notes = [f"Wi-Fi needs 20 Msps (now {fs / 1e6:g}): nothing to listen to"]
        return plan

    def track(self, bssid: str, channel: int | None, tone: bool = False) -> None:
        self.track_mac(bssid, channel, tone)

    def _apply(self, cmd: tuple, engine, src) -> None:
        super()._apply(cmd, engine, src)
        if cmd[0] == "track_mac":
            a = self.hotspots.aps.get(cmd[1]) or {}
            name = a.get("ssid") or cmd[1]
            self.status = f"Following “{name}” on channel {cmd[2]}: walk or turn the antenna until the meter peaks"

    def snapshot(self) -> dict:
        s = super().snapshot()
        s["hotspots"] = self.hotspots.snapshot(self.clock)
        s["beacons"] = self.hotspots.beacons
        return s
