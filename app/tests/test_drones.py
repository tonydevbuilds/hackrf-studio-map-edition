"""Self-tests for the drone features: Remote ID routing, the 20 Msps listen plans,
the signal finder's guesses, the strength meters and the AVI writer (no hardware needed).

    python -m pytest tests      or      python tests/test_drones.py
"""
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import dronefinder, drones, rfmeter  # noqa: E402
from hackrf_studio.avi import MjpegAviWriter  # noqa: E402
from hackrf_studio.decoders import remoteid as R  # noqa: E402
from hackrf_studio.sources import SimulatedSource  # noqa: E402


class FakeSrc:
    can_tune = True

    def __init__(self, fs=20e6, center=2437e6):
        self.sample_rate, self.center_freq = fs, center
        self.tunes = []

    def set_center_freq(self, hz):
        self.center_freq = hz
        self.tunes.append(hz)


class FakeEngine:
    audio = None

    def _retune_demod(self):
        pass


def _msgs():
    return [R.encode_basic_id("1581F5TESTDRONE0001"), R.encode_location(41.9, -87.6, 250, 55, 6.5, 270),
            R.encode_system(41.901, -87.602, 200), R.encode_operator_id("FA3TESTOP")]


def test_ble_routing_to_tracker():
    rx = drones.RemoteIdReceiver(plan="ble38")
    for k, m in enumerate(_msgs()):
        rx._on_ble({"channel": 38, "pdu_type": 2, "adv_addr": "C0:11:22:33:44:55", "tx_add": 1,
                    "adv_data": R.ble_adv_data(m, k), "rssi_db": -50.0})
    rx._on_ble({"channel": 38, "pdu_type": 0, "adv_addr": "AA:AA:AA:AA:AA:AA", "adv_data": b"\x02\x01\x06",
                "rssi_db": -60.0})          # an ordinary advert: counted, not a drone
    snap = rx.tracker.snapshot()
    assert len(snap) == 1, snap
    d = snap[0]
    assert d["uas_id"] == "1581F5TESTDRONE0001" and d["operator_id"] == "FA3TESTOP"
    assert abs(d["lat"] - 41.9) < 1e-6 and d["pilot_dist"] is not None and 150 < d["pilot_dist"] < 250
    st = rx.status()
    assert st["ble_packets"] == 5 and st["ble_rid"] == 4, st
    ev = rx.take_events()
    # the log gets one line when a drone first shows up, then at most one per drone every 5 s
    assert len(ev) == 1 and ev[0][2].startswith("New drone 1581F5TESTDRONE0001"), ev


def test_wifi_beacon_and_nan_routing():
    from hackrf_studio.decoders import wifi
    rx = drones.RemoteIdReceiver(plan="wifi24")
    pack = R.encode_pack(_msgs())
    frame = wifi.build_beacon("60:60:1f:aa:bb:cc", "DRONE-TEST", R.wifi_vendor_ie(pack, 1))[:-4]
    rx._on_wifi({"phy": "OFDM", "rate_mbps": 6.0, "frame": frame, "rssi_db": -40.0, "cfo_hz": 0.0})
    snap = rx.tracker.snapshot()
    assert len(snap) == 1 and snap[0]["uas_id"] == "1581F5TESTDRONE0001", snap
    assert snap[0]["via"] == "Wi-Fi beacon"
    # Wi-Fi NAN service discovery frame (public action, NAN OUI, service descriptor attribute)
    sinfo = bytes([7]) + R.encode_pack([R.encode_basic_id("NANDRONE0000000002")])
    sda = bytes(6) + bytes([1, 0, 0x10, len(sinfo)]) + sinfo
    body = bytes([4, 9]) + drones.NAN_OUI + bytes([drones.NAN_OUI_TYPE, 0x03]) + struct.pack("<H", len(sda)) + sda
    got = drones.from_nan_action(body)
    assert len(got) == 1 and got[0]["uas_id"] == "NANDRONE0000000002", got
    assert drones.from_nan_action(b"\x04\x09\x00\x00\x00\x00") == []


def test_listen_plans_retune():
    assert drones.plan_center("ble37") == 2402e6 + drones.BLE_OFFSET
    assert drones.plan_center("wifi58") == 5745e6
    assert drones.plan_for_freq(2426e6) == "ble38" and drones.plan_for_freq(5745e6) == "wifi58"
    rx = drones.RemoteIdReceiver(plan="wifi58")
    src, eng = FakeSrc(), FakeEngine()
    iq = np.zeros(1024, np.complex64)
    rx.step(eng, src, iq)
    assert src.center_freq == 5745e6 and rx.current == "wifi58"
    rx.set_plan(drones.AUTO)
    seen = set()
    for _ in range(4):
        rx._dwell_until = 0.0                     # pretend the dwell time ran out
        rx._settle = 0
        rx.step(eng, src, iq)
        seen.add(rx.current)
    assert {"wifi24", "wifi58"} <= seen and any(k.startswith("ble") for k in seen), seen
    for k in seen:
        assert drones.plan_center(k) in src.tunes


class FakeHackRF(FakeSrc):
    can_set_rate = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rates, self.bws = [], []

    def set_sample_rate(self, sps):
        self.sample_rate = sps
        self.rates.append(sps)

    def set_bandwidth(self, hz):
        self.bws.append(hz)


class FakeEngine2(FakeEngine):
    def __init__(self):
        self.new_demods = 0

    def _new_demod(self):
        self.new_demods += 1


def test_bluetooth_plans_use_lower_rate():
    rx = drones.RemoteIdReceiver(plan="ble38")
    src, eng = FakeHackRF(), FakeEngine2()
    iq = np.zeros(1024, np.complex64)
    rx.step(eng, src, iq)
    assert src.sample_rate == drones.BLE_RATE and src.bws[-1] is None and eng.new_demods == 1
    assert src.center_freq == 2426e6 + drones.BLE_OFFSET
    # the channel must be decodable at that rate and offset
    from hackrf_studio.decoders import ble
    assert 38 in ble.channels_in_band(src.sample_rate, src.center_freq)
    rx.set_plan("wifi24")
    rx._settle = 0
    rx.step(eng, src, iq)
    assert src.sample_rate == drones.RATE and src.bws[-1] == drones.RATE and src.center_freq == 2437e6


def test_engine_overload_check():
    from hackrf_studio.engine import RadioEngine
    e = RadioEngine(None)
    src = FakeSrc(fs=2e6, center=100e6)
    rng = np.random.default_rng(3)
    quiet = ((rng.standard_normal(40960) + 1j * rng.standard_normal(40960)) * 0.05).astype(np.complex64)
    e._check_overload(src, quiet, 0.0)            # first block after a start: ignored
    e._check_overload(src, quiet, 1.0)
    assert not e.overload
    one = quiet.copy()
    one[100] = 1.0                                 # one full-scale sample (DC/transient): not an overload
    e._check_overload(src, one, 1.1)
    assert not e.overload
    clip = np.clip((quiet * 40).view(np.float32), -1, 1).view(np.complex64)   # really clipping
    e._check_overload(src, clip, 1.2)
    assert e.overload and e.clip_fraction > 0.01
    e._check_overload(src, quiet, 1.3)             # held for a moment so the warning doesn't flicker
    assert e.overload
    e._check_overload(src, quiet, 2.0)
    assert not e.overload
    src.center_freq = 101e6                        # a retune: transients ignored for a moment
    e._check_overload(src, clip, 2.1)
    assert not e.overload


def test_finder_guesses():
    keys = [k for k, *_ in dronefinder.FINDER_BANDS]
    args = dronefinder.finder_args(keys, 250_000, 32, 20, False)
    assert args.count("-f") == 5 and "-p" not in args and args[1] == "860:1000"
    acc = dronefinder.accumulator_for(keys, 250e3)
    sim = dronefinder.SimFinderSweep(keys, 250e3)
    while acc.sweeps < 10:
        for ln in sim.lines(400):
            acc.feed_line(ln)
    rows, summary = dronefinder.analyze(acc, keys)
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r["freq"] / 1e6)
    assert any(abs(f - 5800) < 3 for f in kinds.get("analog", [])), kinds
    assert any(abs(f - 1280) < 3 for f in kinds.get("analog", [])), kinds
    assert any(abs(f - 5745) < 3 for f in kinds.get("digital", [])), kinds
    assert any(902 <= f <= 928 for f in kinds.get("control", [])), kinds
    assert summary["5800"]["kind"] == "analog" and summary["900"]["kind"] == "control", summary
    # classification rules on their own
    assert dronefinder.classify(5800e6, 10e6, 30, 1.0, 4.0)[0] == "analog"
    assert dronefinder.classify(5760e6, 20e6, 25, 1.0, 0.5)[0] == "digital"
    assert dronefinder.classify(915e6, 0.3e6, 20, 18.0, 1.0)[0] == "control"
    assert dronefinder.classify(881e6, 10e6, 25, 1.0, 0.5)[0] == "other"      # cellular, not a drone
    assert dronefinder.fpv_channel(5658e6) is not None and dronefinder.fpv_channel(5600e6 + 41e6) is None


def _tone(fs, f_off, n, amp=0.1, noise=1e-3, seed=1):
    r = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = amp * np.exp(2j * np.pi * f_off * t) + noise * (r.standard_normal(n) + 1j * r.standard_normal(n))
    return x.astype(np.complex64)


def test_channel_scan_and_power_track():
    fs = 20e6
    chans = [("F2", 5760e6), ("F4", 5800e6), ("F6", 5840e6)]
    sc = rfmeter.ChannelPowerScan(chans, bw=8e6)
    src, eng = FakeSrc(fs, 5000e6), FakeEngine()
    for _ in range(40):
        if sc.done:
            break
        # a carrier 1 MHz above 5800 MHz, nothing elsewhere
        iq = _tone(fs, 5801e6 - src.center_freq, 40960) if abs(src.center_freq - 5800e6) < 1 else \
            _tone(fs, 0, 40960, amp=0.0)
        sc.step(eng, src, iq)
    assert sc.done
    res = sc.results()
    assert res[0][0] == "F4" and res[0][3] > 20 and res[-1][3] < 6, res
    tr = rfmeter.PowerTrack(5801e6, 2e6)
    src = FakeSrc(fs, 5000e6)
    tr.step(eng, src, np.zeros(4096, np.complex64))          # tunes (beside a narrow signal: no DC spike)
    assert src.center_freq == tr.center_for(fs) and abs(src.center_freq - 5801e6) < fs / 2
    off = 5801.1e6 - src.center_freq
    for k in range(10):
        tr.step(eng, src, _tone(fs, off, 40960, seed=k))
    s = tr.snapshot()
    assert s["above"] > 20, s
    weak = rfmeter.PowerTrack(5801e6, 2e6)
    weak.centered = True
    for k in range(10):
        weak.step(eng, src, _tone(fs, off, 40960, amp=0.003, seed=k))
    assert weak.snapshot()["level"] < s["level"] - 20


def test_avi_writer():
    path = os.path.join(tempfile.mkdtemp(), "t.avi")
    jpeg = bytes.fromhex("ffd8ffe000104a46494600010100000100010000ffd9")   # tiny (not decoded here)
    with MjpegAviWriter(path, 320, 240, 15) as w:
        for _ in range(5):
            w.add_jpeg(jpeg)
    data = open(path, "rb").read()
    assert data[:4] == b"RIFF" and data[8:12] == b"AVI "
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    assert data.count(b"00dc") == 10                      # 5 chunks + 5 index entries
    i = data.index(b"avih") + 8
    assert struct.unpack("<I", data[i + 16:i + 20])[0] == 5
    assert data.index(b"idx1") > data.index(b"movi")


def test_simulated_drone_path():
    s = SimulatedSource(20e6, 2437e6)
    pts = []
    for k in range(4):
        s.t = k * 20.0
        lat, lon, h, v, trk = s.drone_state()
        pts.append((lat, lon))
        assert 40 <= h <= 80 and 0 <= trk < 360
    assert len(set(pts)) == 4
    msgs = [R.parse_message(m) for m in s._rid_messages()]
    assert msgs[0]["uas_id"] == s.DRONE_SERIAL and msgs[1]["lat"] is not None
    x = s.read(1 << 16)                                    # cheap 20 Msps path works
    assert x.dtype == np.complex64 and x.size == 1 << 16


def test_engine_call_without_radio():
    """Settings changed before the radio starts are ignored, not an error popup (v0.4.2)."""
    from hackrf_studio.engine import RadioEngine
    e = RadioEngine(None)
    assert e.source is None
    e.set_gain("LNA", 16)                 # used to fail: 'NoneType' object has no attribute 'set_gain'
    e.call(lambda: 1 / 0)
    assert not getattr(e, "error", None)


def test_frequency_database_import_reads_every_row():
    """Tools > Import: the shipped database reads back whole, special modes included."""
    try:
        from hackrf_studio import presets_view as P
    except ImportError:          # no Qt here
        return
    path = P.shipped_database()
    if path is None:
        return
    items = P.read_table(path)
    assert len(items) >= 600
    modes = {p.mode for p in items}
    assert {"ADSB", "FPV", "RID"} <= modes
    assert all(p.freq > 0 for p in items)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
