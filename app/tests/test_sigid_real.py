"""Signal identifier under real-world conditions: DC spike, strong neighbours, weak and clipped signals."""
import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hackrf_studio import sigid  # noqa: E402
from test_v07tools import fm, noise, tone, voice_like  # noqa: E402

FS = 2e6
N = 1 << 19


def _nfm(f0, amp=0.1):
    return fm(voice_like(N, FS), FS, 2.5e3, f0=f0, amp=amp)


def test_dc_spike_is_not_a_signal():
    # tuned 200 kHz from the hardware centre, nothing there but the HackRF's centre spike
    x = noise(N, -60) + tone(N, FS, 0.0, amp=0.05)
    r = sigid.identify(x, FS, center=100e6, freq=100.2e6, notch_hz=100e6, presets=[])
    assert r["modulation"] == "Noise-like" or r["candidates"][0]["name"] == "Nothing / noise", r
    r2 = sigid.identify(x, FS, center=100e6, freq=100e6, notch_hz=100e6, presets=[])
    assert r2["snr_db"] > 20                         # asked for the centre itself: still measured


def test_prefers_tuned_signal_over_stronger_neighbour():
    x = noise(N, -60) + _nfm(-300e3 + 12.5e3 * 0, amp=0.05) + tone(N, FS, -150e3, amp=0.5)
    r = sigid.identify(x, FS, center=162e6, freq=162e6 - 300e3, presets=[])
    assert abs(r["freq"] - (162e6 - 300e3)) < 5e3, r["freq"]
    assert r["modulation"] == "NFM", (r["modulation"], r["scores"])


def test_weak_and_overloaded_notes():
    x = noise(N, -40) + _nfm(50e3, amp=0.03)
    r = sigid.identify(x, FS, center=0, freq=50e3, presets=[], overloaded=True)
    text = " ".join(r["notes"])
    assert "overloaded" in text and r["candidates"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
