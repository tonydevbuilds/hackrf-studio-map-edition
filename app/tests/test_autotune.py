import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import autotune as T  # noqa: E402


def _spec(center=100e6, rate=2e6, n=4096, sigs=((100.3e6, 40e3, 30), (99.6e6, 12e3, 45))):
    f = center + (np.arange(n) - n / 2) * rate / n
    p = np.full(n, -100.0) + np.random.default_rng(0).normal(0, 1, n)
    p[n // 2] = -40                                         # DC spike must be ignored
    for fc, bw, snr in sigs:
        p[np.abs(f - fc) <= bw / 2] = -100 + snr
    return p


def test_snap_centres_on_nearby_signal():
    f = T.snap(_spec(), 100e6, 2e6, 100.285e6, 50e3)
    assert abs(f - 100.3e6) < 2e3


def test_snap_nothing_nearby():
    assert T.snap(_spec(), 100e6, 2e6, 100.7e6, 50e3) is None


def test_strongest_and_skip_current():
    s = _spec()
    assert abs(T.strongest(s, 100e6, 2e6) - 99.6e6) < 2e3
    assert abs(T.strongest(s, 100e6, 2e6, avoid=99.6e6, avoid_hz=30e3) - 100.3e6) < 2e3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
