"""Drone Remote ID receiver: Bluetooth advertising and Wi-Fi beacons/NAN -> DroneTracker.

The PHY receivers live in decoders/ble.py and decoders/wifi.py; the 25-byte
ASTM F3411 messages are decoded by decoders/remoteid.py. This module picks
where to listen (one Bluetooth advertising channel, Wi-Fi 2.4 GHz channel 6 or
Wi-Fi 5.8 GHz channel 149, or all of them in turn), routes what the receivers
hear into the tracker and keeps counters and a log for the Drones tab.

Wi-Fi needs 20 Msps; Bluetooth runs at 8 Msps, which halves the USB traffic and
CPU load while listening there (switching costs a quick stream restart). Receive only.
"""
from __future__ import annotations

import collections
import threading
import time

from .decoders import remoteid

RATE = 20e6             # Wi-Fi plans (and the rate the drone modes start at)
BLE_RATE = 8e6          # Bluetooth plans: one 2 MHz channel needs far less

# BLE advertising channels (MHz) and the two Wi-Fi channels Remote ID beacons use
BLE_ADV = {37: 2402e6, 38: 2426e6, 39: 2480e6}
WIFI_24 = 2437e6        # 2.4 GHz channel 6
WIFI_58 = 5745e6        # 5.8 GHz channel 149
BLE_OFFSET = 2e6        # tune this far above the BLE channel to keep it off the centre (DC) spike

# plan key -> (label, kind, RF frequency of the channel)
PLANS = {
    "ble37": ("Bluetooth channel 37 (2402 MHz)", "ble", BLE_ADV[37]),
    "ble38": ("Bluetooth channel 38 (2426 MHz)", "ble", BLE_ADV[38]),
    "ble39": ("Bluetooth channel 39 (2480 MHz)", "ble", BLE_ADV[39]),
    "wifi24": ("Wi-Fi 2.4 GHz channel 6 (2437 MHz)", "wifi", WIFI_24),
    "wifi58": ("Wi-Fi 5.8 GHz channel 149 (5745 MHz)", "wifi", WIFI_58),
}
AUTO = "auto"
AUTO_LABEL = "Auto: Bluetooth and both Wi-Fi channels in turn"
# (plan, dwell seconds) for the automatic cycle; the BLE slot rotates through 37/38/39
AUTO_CYCLE = [("ble", 3.0), ("wifi24", 4.0), ("wifi58", 3.0)]

NAN_OUI = bytes([0x50, 0x6F, 0x9A])
NAN_OUI_TYPE = 0x13


def plan_center(plan: str) -> float:
    _label, kind, f = PLANS[plan]
    return f + BLE_OFFSET if kind == "ble" else f


def plan_for_freq(hz: float) -> str:
    """The plan that listens on (or nearest to) `hz`, for presets."""
    return min(PLANS, key=lambda k: abs(PLANS[k][2] - hz))


def from_nan_action(body: bytes) -> list[dict]:
    """Remote ID messages in a Wi-Fi NAN service discovery frame (public action frame body).

    body: category (4 = public), action (9 = vendor specific), OUI 50:6F:9A, type 0x13,
    then NAN attributes; the Service Descriptor attribute (0x03) carries the service
    info = message counter + ODID message pack.
    """
    if len(body) < 6 or body[0] != 0x04 or body[1] != 0x09 or body[2:5] != NAN_OUI or body[5] != NAN_OUI_TYPE:
        return []
    out, i = [], 6
    while i + 3 <= len(body):
        aid, ln = body[i], body[i + 1] | (body[i + 2] << 8)
        a = body[i + 3:i + 3 + ln]
        i += 3 + ln
        if aid != 0x03 or len(a) < 9:
            continue
        ctrl, j = a[8], 9
        if ctrl & 0x40:                       # binding bitmap
            j += 2
        if ctrl & 0x04 and j < len(a):        # matching filter
            j += 1 + a[j]
        if ctrl & 0x08 and j < len(a):        # service response filter
            j += 1 + a[j]
        if ctrl & 0x10 and j < len(a):        # service info: counter + message pack
            sl = a[j]
            info = a[j + 1:j + 1 + sl]
            if len(info) > 1:
                msg = remoteid.parse_message(info[1:])
                if msg:
                    out += remoteid.flatten(msg)
    return out


class RemoteIdReceiver:
    """Runs on the radio thread: the engine calls process() then step() for every block."""

    SETTLE_BLOCKS = 2          # blocks ignored after a retune

    def __init__(self, tracker: remoteid.DroneTracker | None = None, plan: str = AUTO,
                 tunable: bool = True):
        self.tracker = tracker or remoteid.DroneTracker()
        self.plan = plan
        self.tunable = tunable
        self.ble = None
        self.wifi = None
        self.missing: list[str] = []
        try:
            from .decoders import ble
            self.ble = ble.BleAdvReceiver(self._on_ble)
            self._ble_mod = ble
        except ImportError:
            self.missing.append("Bluetooth")
            self._ble_mod = None
        try:
            from .decoders import wifi
            self.wifi = wifi.WifiReceiver(self._on_wifi, management_only=True)
            self._wifi_mod = wifi
        except ImportError:
            self.missing.append("Wi-Fi")
            self._wifi_mod = None
        self.counts = collections.Counter()      # ble_packets, ble_rid, wifi_frames, wifi_rid, nan_rid ...
        self.current = None                      # active plan key
        self._center = None
        self._settle = 0
        self._dwell_until = 0.0
        self._auto_i = -1
        self._ble_rot = 0
        self._events: collections.deque = collections.deque(maxlen=1000)
        self._lock = threading.Lock()
        self.last_heard: dict[str, float] = {}
        self._last_log: dict[str, float] = {}

    # ---- GUI thread ----------------------------------------------------------------
    def set_plan(self, plan: str) -> None:
        self.plan = plan
        self.current = None          # picked up on the next block

    def take_events(self) -> list[tuple]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out

    def status(self) -> dict:
        label = PLANS[self.current][0] if self.current in PLANS else ""
        if not self.tunable and self.current is None:
            label = "this recording"
        return {"plan": self.plan, "listening": label, "center": self._center,
                "ble_packets": self.counts["ble_packets"], "ble_rid": self.counts["ble_rid"],
                "wifi_frames": self.counts["wifi_frames"], "wifi_rid": self.counts["wifi_rid"] + self.counts["nan_rid"],
                "missing": list(self.missing)}

    # ---- radio thread -----------------------------------------------------------
    def _emit(self, kind: str, text: str, **kw) -> None:
        with self._lock:
            self._events.append((time.time(), kind, text, kw))

    def _on_ble(self, pkt: dict) -> None:
        self.counts["ble_packets"] += 1
        msgs = remoteid.from_ble_adv_data(pkt.get("adv_data", b""))
        if not msgs:
            return
        self.counts["ble_rid"] += 1
        addr = "BT " + str(pkt.get("adv_addr", "?"))
        d = self.tracker.handle(msgs, addr, f"Bluetooth ch {pkt.get('channel', '?')}", pkt.get("rssi_db"))
        self._log(d, msgs, f"Bluetooth ch {pkt.get('channel', '?')}", pkt.get("rssi_db"))

    def _on_wifi(self, fr: dict) -> None:
        self.counts["wifi_frames"] += 1
        mod = self._wifi_mod
        m = mod.parse_mgmt(fr.get("frame", b"")) if mod else None
        if not m:
            return
        if m.get("subtype") in (8, 5):
            msgs = remoteid.from_wifi_ies(m.get("ies", b""))
            key = "wifi_rid"
        elif m.get("subtype") == 13:
            msgs = from_nan_action(m.get("ies", b""))
            key = "nan_rid"
        else:
            return
        if not msgs:
            return
        self.counts[key] += 1
        via = "Wi-Fi NAN" if key == "nan_rid" else "Wi-Fi beacon"
        rate = fr.get("rate_mbps")
        via_full = f"{via} ({fr.get('phy', '')} {rate:g} Mbps)" if rate else via
        addr = "WiFi " + str(m.get("sa") or m.get("bssid") or "?")
        d = self.tracker.handle(msgs, addr, via, fr.get("rssi_db"))
        self._log(d, msgs, via_full, fr.get("rssi_db"))

    def _log(self, d, msgs, via, rssi):
        if d is None:
            return
        kinds = {0: "ID", 1: "position", 2: "auth", 3: "self-ID", 4: "pilot", 5: "operator"}
        what = ", ".join(sorted({kinds.get(m["kind"], str(m["kind"])) for m in msgs}))
        lvl = f", {rssi:.0f} dBFS" if rssi is not None else ""
        now = time.time()
        first = d.key not in self.last_heard
        self.last_heard[d.key] = now
        # one line when a drone first shows up, then at most one every 5 s per drone
        if not first and now - self._last_log.get(d.key, 0.0) < 5.0:
            return
        self._last_log[d.key] = now
        head = "New drone " if first else ""
        self._emit("RID", f"{head}{d.uas_id or d.key}: {what} via {via}{lvl} | {remoteid.describe(d)}", drone=d.key)

    def gap(self) -> None:
        for rx in (self.ble, self.wifi):
            if rx is not None:
                rx.reset()

    def _kind(self) -> str | None:
        if self.current in PLANS:
            return PLANS[self.current][1]
        return None

    def process(self, iq, fs: float, center: float) -> None:
        if self._settle > 0:
            return
        if not self.tunable:
            # a recording: run whatever fits it
            if self.ble is not None and self._ble_mod.channels_in_band(fs, center):
                self.ble.process(iq, fs, center)
            if self.wifi is not None and fs == RATE and min(abs(center - WIFI_24), abs(center - WIFI_58)) < 1e3:
                self.wifi.process(iq, fs, center)
            return
        kind = self._kind()
        if kind == "ble" and self.ble is not None:
            self.ble.process(iq, fs, center)
        elif kind == "wifi" and self.wifi is not None:
            self.wifi.process(iq, fs, center)

    def _next_auto(self) -> tuple[str, float]:
        self._auto_i = (self._auto_i + 1) % len(AUTO_CYCLE)
        slot, dwell = AUTO_CYCLE[self._auto_i]
        if slot == "ble":
            slot = ("ble37", "ble38", "ble39")[self._ble_rot % 3]
            self._ble_rot += 1
        return slot, dwell

    def _go(self, engine, src, plan: str, dwell: float) -> None:
        self.current = plan
        center = plan_center(plan)
        if getattr(src, "can_set_rate", False):
            rate, bb = (BLE_RATE, None) if PLANS[plan][1] == "ble" else (RATE, RATE)
            if src.sample_rate != rate:
                src.set_bandwidth(bb)           # automatic (~6 MHz) for Bluetooth, 20 MHz for Wi-Fi
                src.set_sample_rate(rate)       # restarts the stream on a HackRF
                engine._new_demod()
                self._settle = self.SETTLE_BLOCKS
                self.gap()
        if src.center_freq != center:
            src.set_center_freq(center)
            engine._retune_demod()
            self._settle = self.SETTLE_BLOCKS
            self.gap()
        self._center = center
        self._dwell_until = time.monotonic() + dwell

    def step(self, engine, src, iq) -> None:
        if self._settle > 0:
            self._settle -= 1
            return
        if not self.tunable or not getattr(src, "can_tune", True):
            self._center = src.center_freq
            return
        now = time.monotonic()
        if self.plan == AUTO:
            if self.current is None or now >= self._dwell_until:
                self._go(engine, src, *self._next_auto())
        elif self.current != self.plan:
            self._go(engine, src, self.plan, 1e9)
