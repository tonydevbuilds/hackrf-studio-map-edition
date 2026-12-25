"""Self-tests for the 0.5 glue: GPS (NMEA), the signal heat map and the engine's narrowband
receiver hook (no hardware needed).

    python -m pytest tests/test_v05.py      or      python tests/test_v05.py
"""
import os
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import gps as G  # noqa: E402
from hackrf_studio.heatmap import HeatLogger, band_power  # noqa: E402


def _cs(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}"


def test_nmea_gga_rmc():
    p = G.NmeaParser()
    f = p.feed("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47")
    assert f is not None and abs(f.lat - 48.1173) < 1e-4 and abs(f.lon - 11.516667) < 1e-4
    assert f.sats == 8 and abs(f.alt - 545.4) < 1e-6 and f.acc_m is not None
    f = p.feed(_cs("GPRMC,123519,A,4807.038,N,01131.000,W,022.4,084.4,230394,003.1,W"))
    assert f is not None and f.lon < 0 and abs(f.speed_ms - 22.4 * 0.514444) < 1e-6 and f.course == 84.4
    assert p.feed("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*00") is None   # bad checksum
    assert p.feed("$GPRMC,123519,V,,,,,,,230394,,*00") is None
    assert p.feed("$GPGGA,123519,,,,,0,00,,,M,,M,,*66") is None                                  # no fix
    assert p.feed("garbage") is None and p.feed("") is None
    s = "$GNGGA,000000,3346.000,S,15100.000,E,1,10,1.0,10.0,M,0,M,,"
    f = p.feed(s)                                                                               # no checksum
    assert f is not None and f.lat < 0 and abs(f.lat + 33.7667) < 1e-3
    assert abs(G.distance_m(41.0, -87.0, 41.001, -87.0) - 111.2) < 1.0


def test_band_power():
    n, fs, center = 2048, 2e6, 100e6
    psd = np.full(n, -100.0)
    k = int(n / 2 + (100.3e6 - center) / fs * n)
    psd[k - 2:k + 3] = -40.0
    level, noise = band_power(psd, center, fs, 100.3e6, 25e3)
    assert -40 < level < -30 and level - noise > 40
    assert band_power(psd, center, fs, 102e6, 25e3) is None


def test_heat_logger_cells_and_files():
    h = HeatLogger(462.5625e6, 12.5e3, cell_m=10)
    lat, lon = 41.9, -87.9
    for i in range(20):
        h.add(lat + i * 0.00005, lon, -60 + i, 10 + i, t=1_700_000_000 + i)   # ~5.6 m steps north
    cells = h.cells()
    assert 9 <= len(cells) <= 13 and sum(c["n"] for c in cells) == 20
    la0, lo0, la1, lo1 = cells[0]["b"]
    assert abs((la1 - la0) * 111_320 - 10) < 0.1 and la1 > la0 and lo1 > lo0
    sm = h.summary()
    assert sm["samples"] == 20 and sm["max"] == -41
    h.set_cell_size(50)
    assert len(h.cells()) <= 3 and len(h.samples) == 20
    d = tempfile.mkdtemp()
    p = os.path.join(d, "heat.csv")
    h.save_csv(p)
    h2 = HeatLogger.load_csv(p, 10)
    assert len(h2.samples) == 20 and abs(h2.freq - 462.5625e6) < 1 and abs(h2.samples[3][0] - h.samples[3][0]) < 2
    g = os.path.join(d, "heat.geojson")
    h.save_geojson(g)
    import json
    fc = json.load(open(g))
    assert fc["type"] == "FeatureCollection" and fc["features"][0]["geometry"]["type"] == "Polygon"
    h.add(float("nan"), 0, -50)
    assert len(h.samples) == 20


def test_engine_extra_hook():
    """engine.extra gets every block and a gap on retune; a failing one is switched off."""
    from hackrf_studio.engine import RadioEngine

    class Rx:
        def __init__(self):
            self.n, self.gaps = 0, 0

        def process(self, iq):
            self.n += iq.size

        def gap(self):
            self.gaps += 1

    class Src:
        center_freq = 137e6
        sample_rate = 2e6

    e = RadioEngine(None)
    rx = Rx()
    e.extra = rx
    iq = np.zeros(1000, np.complex64)
    e._run_hooks(Src, iq, 2e6, 137e6, False)
    e._run_hooks(Src, iq, 2e6, 136e6, False)
    assert rx.n == 2000 and rx.gaps == 1

    class Bad(Rx):
        def process(self, iq):
            raise RuntimeError("boom")

    e.extra = Bad()
    e._run_hooks(Src, iq, 2e6, 137e6, False)
    assert e.extra is None and "boom" in e.hook_error


def test_gps_manager_network_source():
    """NMEA over TCP end to end through GpsManager (local server)."""
    import socket
    import threading
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def serve():
        c, _ = srv.accept()
        for _ in range(30):
            try:
                c.sendall(b"$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47\r\n")
            except OSError:
                break
            time.sleep(0.1)
        c.close()

    threading.Thread(target=serve, daemon=True).start()
    m = G.GpsManager()
    fixes = []
    m.fixChanged.connect(fixes.append)
    m.start("network", f"127.0.0.1:{port}")
    end = time.time() + 5
    while time.time() < end and not fixes:
        app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        time.sleep(0.02)
    m.stop()
    srv.close()
    assert fixes and abs(fixes[0].lat - 48.1173) < 1e-4 and fixes[0].source == "network"


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print(f"ok  ({time.time() - t0:.1f} s)")
