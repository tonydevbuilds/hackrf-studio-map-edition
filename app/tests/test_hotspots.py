"""Wi-Fi hotspot locator: beacon security parsing, tracker, and the channel hopper end to end."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import hotspots as H  # noqa: E402
from hackrf_studio.decoders import wifi  # noqa: E402

RSN_PSK = bytes([48, 20, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 2, 0, 0])
RSN_SAE = bytes([48, 20, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 8, 0xc0, 0])
RSN_MIX = bytes([48, 24, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4, 2, 0, 0, 0x0f, 0xac, 2,
                 0, 0x0f, 0xac, 8, 0x80, 0])
RSN_ENT = bytes([48, 20, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 1, 0, 0])
RSN_OWE = bytes([48, 20, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 18, 0xc0, 0])
WPA1 = bytes([221, 22, 0, 0x50, 0xf2, 1, 1, 0, 0, 0x50, 0xf2, 2, 1, 0, 0, 0x50, 0xf2, 2, 1, 0, 0, 0x50, 0xf2, 2])


def _beacon(ssid, ies=b"", privacy=False, ch=6, bssid="02:11:22:33:44:55"):
    fr = bytearray(wifi.build_beacon(bssid, ssid, ies, channel=ch)[:-4])
    if privacy:
        fr[24 + 10] |= 0x10
    fr = bytes(fr)
    return fr + wifi.fcs(fr)


def _sec(ies, privacy):
    m = wifi.parse_mgmt(_beacon("x", ies, privacy)[:-4])
    return H.security(m["ies"], m["capability"])


def test_security_labels():
    assert _sec(b"", False) == {"label": "Open", "open": True, "enterprise": False}
    assert _sec(b"", True)["label"] == "WEP"
    assert _sec(WPA1, True)["label"] == "WPA"
    assert _sec(RSN_PSK, True)["label"] == "WPA2"
    assert _sec(RSN_PSK + WPA1, True)["label"] == "WPA/WPA2"
    assert _sec(RSN_SAE, True)["label"] == "WPA3"
    assert _sec(RSN_MIX, True)["label"] == "WPA2/WPA3"
    e = _sec(RSN_ENT, True)
    assert e["label"] == "WPA2-Enterprise" and e["enterprise"] and not e["open"]
    o = _sec(RSN_OWE, True)
    assert o["label"] == "Enhanced Open" and not o["open"]


def test_channel_freqs():
    assert H.channel_freq(1) == 2412e6 and H.channel_freq(11) == 2462e6
    assert H.channel_freq(36) == 5180e6 and H.channel_freq(165) == 5825e6


def test_tracker_lists_networks():
    t = H.HotspotTracker()
    t.handle({"frame": _beacon("Cafe Free", ch=1, bssid="02:00:00:00:00:01")[:-4], "rssi_db": -40}, 1, 100.0)
    t.handle({"frame": _beacon("Home", RSN_PSK, True, ch=6, bssid="02:00:00:00:00:02")[:-4], "rssi_db": -60}, 6, 100.0)
    t.handle({"frame": _beacon("", RSN_SAE, True, ch=44, bssid="02:00:00:00:00:03")[:-4], "rssi_db": -70}, 44, 100.0)
    s = t.snapshot(101.0)
    assert [r["ssid"] for r in s] == ["Cafe Free", "Home", ""]
    assert s[0]["open"] and s[0]["security"] == "Open" and s[0]["channel"] == 1
    assert s[1]["security"] == "WPA2" and not s[1]["open"]
    assert s[2]["hidden"] and s[2]["band"] == "5 GHz" and s[2]["security"] == "WPA3"


class _Src:
    sample_rate = 20e6
    can_tune = True

    def __init__(self):
        self.center_freq = 2412e6
        self.tunes = []

    def set_center_freq(self, f):
        self.center_freq = f
        self.tunes.append(f)


def test_finder_end_to_end_and_track(tmp_path):
    fs = 20e6
    frames = {1: _beacon("Cafe Free", ch=1, bssid="02:00:00:00:00:01"),
              6: _beacon("Home", RSN_PSK, True, ch=6, bssid="02:00:00:00:00:02")}
    waves = {ch: wifi.modulate_ofdm(fr, 6, fs) for ch, fr in frames.items()}
    f = H.HotspotFinder(channels=[1, 6], dwell_s=0.05)
    src = _Src()
    rng = np.random.default_rng(1)
    for _ in range(120):
        n = 262144
        iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.003
        ch = {2412e6: 1, 2437e6: 6}.get(src.center_freq)
        if ch:
            w = waves[ch] * 0.3
            iq[10000:10000 + w.size] += w
        f.step(None, src, iq)
    snap = f.snapshot()
    names = {r["ssid"]: r for r in snap["hotspots"]}
    assert set(names) == {"Cafe Free", "Home"}
    assert names["Cafe Free"]["open"] and names["Home"]["security"] == "WPA2"
    assert 2412e6 in src.tunes and 2437e6 in src.tunes
    f.track("02:00:00:00:00:02", 6)
    for _ in range(10):
        iq = (rng.standard_normal(262144) + 1j * rng.standard_normal(262144)).astype(np.complex64) * 0.003
        w = waves[6] * 0.3
        iq[5000:5000 + w.size] += w
        f.step(None, src, iq)
    m = f.snapshot()["meter"]
    assert src.center_freq == 2437e6 and m["kind"] == "mac" and m["level"] > -199
    assert H.save_csv(snap["hotspots"], str(tmp_path / "h.csv")) == 2


if __name__ == "__main__":
    import pathlib
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    fn(pathlib.Path(d))
            else:
                fn()
            print("ok ", name)
