import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import autotune as T  # noqa: E402
from hackrf_studio import lockout as L  # noqa: E402
from hackrf_studio.catalog import Preset  # noqa: E402


def _spec(center=100e6, rate=2e6, n=4096,
          sigs=((100.3e6, 40e3, 30), (99.6e6, 12e3, 45), (100.32e6 + 300e3, 20e3, 20))):
    f = center + (np.arange(n) - n / 2) * rate / n
    p = np.full(n, -100.0) + np.random.default_rng(0).normal(0, 1, n)
    for fc, bw, snr in sigs:
        p[np.abs(f - fc) <= bw / 2] = -100 + snr
    return p


def test_strongest_skips_lockout():
    s = _spec()
    assert abs(T.strongest(s, 100e6, 2e6) - 99.6e6) < 2e3
    lock = [L.Lockout(99.6e6, 25e3, "Birdie")]
    f = T.strongest(s, 100e6, 2e6, lockouts=L.ranges(lock))
    assert abs(f - 100.3e6) < 2e3


def test_strongest_repeated_press_still_skips_lockout():
    s = _spec()
    lock = L.ranges([L.Lockout(99.6e6, 25e3, "Birdie")])
    first = T.strongest(s, 100e6, 2e6, lockouts=lock)
    second = T.strongest(s, 100e6, 2e6, avoid=first, avoid_hz=50e3, lockouts=lock)
    assert abs(second - 99.6e6) > 20e3            # never the locked-out one
    assert abs(second - 100.62e6) < 3e3


def test_disabled_lockout_is_ignored():
    s = _spec()
    lock = [L.Lockout(99.6e6, 25e3, "Birdie", enabled=False)]
    assert L.ranges(lock) == []
    assert abs(T.strongest(s, 100e6, 2e6, lockouts=L.ranges(lock)) - 99.6e6) < 2e3


def test_snap_skips_lockout():
    s = _spec()
    assert abs(T.snap(s, 100e6, 2e6, 100.29e6, 60e3) - 100.3e6) < 2e3
    lock = L.ranges([L.Lockout(100.3e6, 60e3)])
    assert T.snap(s, 100e6, 2e6, 100.29e6, 60e3, lockouts=lock) is None


def test_everything_locked_out_returns_none():
    s = _spec()
    assert T.strongest(s, 100e6, 2e6, lockouts=[(98e6, 102e6)]) is None


def test_add_merges_same_frequency():
    items = []
    L.add(items, 100.3e6, 12.5e3, "A")
    L.add(items, 99.0e6, 25e3, "B")
    x = L.add(items, 100.3e6, 50e3, "")
    assert len(items) == 2 and items[0].freq == 99.0e6
    assert x.width == 50e3 and x.tag == "A"
    assert L.find(items, 100.32e6) is x and L.find(items, 100.4e6) is None


def test_suggest_tag():
    presets = [Preset(162.55e6, "NFM", "NOAA WX7"),
               Preset(144.0e6, "NFM", "2 m band", to=148e6)]
    assert L.suggest_tag(162.551e6, presets) == "NOAA WX7"
    assert L.suggest_tag(145e6, presets) == "145.0000 MHz"            # ranges don't count
    res = {"modulation": "FSK", "candidates": [{"name": "POCSAG pager", "confidence": 0.8}]}
    assert L.suggest_tag(152.0e6, presets, sigid=(152.005e6, res)) == "POCSAG pager"
    assert L.suggest_tag(152.0e6, presets, sigid=(153e6, res)) == "152.0000 MHz"
    assert L.suggest_tag(152.0e6, [], sigid=(152e6, {"modulation": "AM"})) == "AM"


def test_save_load_roundtrip_and_bad_files():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", L.FILE_NAME)
        assert L.load(path) == []
        items = [L.Lockout(100e6, 25e3, "Birdie ★"), L.Lockout(90e6, 200e3, "FM", False)]
        L.save(path, items)
        assert not os.path.exists(path + ".tmp")
        back = L.load(path)
        assert [x.freq for x in back] == [90e6, 100e6]
        assert back[1].tag == "Birdie ★" and back[0].enabled is False
        with open(path, "w", encoding="utf-8") as f:
            json.dump([{"freq": 1e6}, {"nope": 1}, "junk", {"freq": 2e6, "width": 0}], f)
        back = L.load(path)
        assert [x.freq for x in back] == [1e6, 2e6] and back[1].width == L.MIN_WIDTH_HZ
        with open(path, "w") as f:
            f.write("{broken")
        assert L.load(path) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
