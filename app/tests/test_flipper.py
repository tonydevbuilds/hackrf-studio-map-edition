"""Flipper features: more sensors, naming remotes, .sub files, the remote finder and the sensor map."""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hackrf_studio import subfile  # noqa: E402
from hackrf_studio.decoders import ism, ism_more, ism_proto, remotes  # noqa: E402
from hackrf_studio.decoders import ism_tx as T  # noqa: E402
from hackrf_studio.remotefinder import LEARN_SWEEPS, PressDetector, likely_use  # noqa: E402
from hackrf_studio.sensormap import SensorMap  # noqa: E402
from hackrf_studio.survey import SimSweep  # noqa: E402


# ---- signals -----------------------------------------------------------------------
def ppm(bits, pulse, short, long, gap, repeats):
    one = [(pulse, long if b == "1" else short) for b in bits] + [(pulse, gap)]
    return one * repeats


def pwm(bits, short, long, gap, repeats, tail=None):
    """1 = long pulse + short gap, 0 = short pulse + long gap."""
    one = [(long, short) if b == "1" else (short, long) for b in bits]
    one.append((tail or short, gap))
    return one * repeats


def manchester(bits):
    return "".join("01" if b == "1" else "10" for b in bits)


def pcm(bits, us):
    """On/off levels to pulse and gap lists (as the FSK slicer gives them)."""
    p, g, i = [], [], 0
    if bits[0] == "0":
        p.append(0.0)
        n = len(bits) - len(bits.lstrip("0"))
        g.append(n * us)
        i = n
    while i < len(bits):
        n = 0
        while i < len(bits) and bits[i] == "1":
            n, i = n + 1, i + 1
        p.append(n * us)
        n = 0
        while i < len(bits) and bits[i] == "0":
            n, i = n + 1, i + 1
        g.append(n * us)
    g[-1] += 5000.0
    return p, g


def lists(pairs):
    return [float(a) for a, _ in pairs], [float(b) for _, b in pairs]


def hexbits(h):
    return ism_proto.hex_bits(h)


def decode(pairs, fsk=False):
    p, g = pairs if isinstance(pairs, tuple) else lists(pairs)
    return ism_proto.decode_pulses(p, g, fsk)


# ---- decoders ----------------------------------------------------------------------
def test_more_weather_sensors():
    b = bytes([0xCA, 0x01, 0x06, 76])                              # 26.2 C, 76 %
    ev = decode(ppm(hexbits((b + bytes([sum(b) & 255])).hex()), 500, 1000, 2000, 10000, 3))
    assert [e["model"] for e in ev][:1] == ["Acurite-609TXC"], ev
    assert ev[0]["fields"]["temperature_C"] == 26.2 and ev[0]["fields"]["humidity"] == 76

    body = bytes([0x2D, 0x80, 0xF6, 0xF0])                         # Rubicson: 24.6 C
    crc = next(c for c in range(256) if ism_proto.crc8(body + bytes([c]), 0x31, 0x6C) == 0)
    ev = decode(ppm(hexbits((body[:3]).hex()) + "1111" + f"{crc:08b}", 500, 1000, 2000, 4000, 5))
    assert any(e["model"] == "Rubicson-Temperature" and e["fields"]["temperature_C"] == 24.6 for e in ev), ev


def test_more_tyre_sensors():
    ids = bytes([0x8A, 0xDD, 0x48, 0xD4])
    body = bytes([0xD2]) + ids + bytes([0x00, 212, 73, 0x00])      # Citroen: 289 kPa, 23 C
    x = 0
    for v in body[1:]:
        x ^= v
    frame = manchester(hexbits((body + bytes([x])).hex()))
    bits = "10" * 20 + hexbits("aaa9")[:] + frame + "0" * 8
    inv = "".join("1" if c == "0" else "0" for c in bits)
    ev = decode(pcm(inv, 52), fsk=True)
    assert ev and ev[0]["model"] == "Citroen" and ev[0]["id"] == "8add48d4", ev
    assert abs(ev[0]["fields"]["pressure_kPa"] - 289.2) < 0.1 and ev[0]["fields"]["temperature_C"] == 23.0

    pay = bytes([165, 70, 0x8D, 0x3F, 0x6D, 0x67, 0x00])           # Honda: 33 psi, 20 C
    pay += bytes([ism_proto.crc8(pay, 0x07, 0)])
    ev = decode(pcm(hexbits("dae354")[:23] + manchester(hexbits(pay.hex())) + "01", 50), fsk=True)
    assert ev and ev[0]["model"] == "Honda-TRW" and abs(ev[0]["fields"]["pressure_kPa"] - 227.5) < 0.1, ev


def test_noise_makes_no_sensors():
    """Random pulse trains at every sensible clock: no decoder may invent a sensor often."""
    rng = np.random.default_rng(3)
    false = 0
    for k in range(400):
        te = float(rng.choice([50, 52, 100, 120, 250, 500, 1000]))
        n = int(rng.integers(40, 200))
        p = (te * rng.integers(1, 3, n)).tolist()
        g = (te * rng.integers(1, 3, n)).tolist()
        g[-1] = 20000.0
        false += len(ism_proto.decode_pulses(p, g, bool(k % 2)))
    assert false <= 4, false


def test_weak_decoder_gives_way():
    names = {d.name for d in ism_more.DEVICES if d.weak}
    assert any("Nissan" in n for n in names) and not any("Honda" in n for n in names)


# ---- remotes -----------------------------------------------------------------------
CODE24 = "010110100011110000010100"


def test_name_that_remote():
    cases = [
        (pwm(CODE24, 390, 1170, 12000, 6), "Princeton/EV1527/PT2262", "fixed"),
        (pwm(CODE24, 250, 750, 7800, 6), "Princeton/EV1527/PT2262", "fixed"),
        (pwm("1011001110", 500, 1500, 21500, 5)[:0] + [x for _ in range(5) for x in
         [(1500, 500) if c == "1" else (500, 1500) for c in "101100111"] + [(500, 21500)]],
         "Linear/Multi-Code 10-switch", "fixed"),
        ([(400, 400)] * 11 + [(400, 4000)] + pwm((CODE24 * 3)[:66], 400, 800, 16000, 1), "KeeLoq", "rolling"),
    ]
    for pairs, name, code in cases:
        r = remotes.identify(*lists(pairs))
        assert r and r["name"].startswith(name) and r["code"] == code, (name, r)
        assert set(r) == {"name", "code", "bits", "repeats"}       # nothing that gives the code away


def test_random_pulses_are_not_a_remote():
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(30, 400))
        r = remotes.identify(rng.exponential(400, n) + 30, rng.exponential(500, n) + 30)
        assert r is None, r
    assert remotes.identify([], []) is None and remotes.identify([500] * 200, [500] * 200) is None


def test_receiver_names_a_remote_without_its_code():
    fs = 2e6
    x = ism.ism_modulate(T.ev1527(code=0x5A3C1, cmd=4)[0], fs, 70e3, "OOK", amplitude=0.3, noise_rms=0.01,
                         rng=np.random.default_rng(4), lead_s=0.02, tail_s=0.04)
    rx = ism.IsmReceiver(fs, 0.0, threaded=False)
    for i in range(0, x.size, 65536):
        rx.process(x[i:i + 65536])
    rx.finish()
    ev = rx.take_events()
    assert [e["kind"] for e in ev] == ["remote"], ev
    assert ev[0]["id"] is None and ev[0]["raw"] == "" and ev[0]["fields"] == {"code": "fixed", "bits": 24}
    assert "5a3c" not in repr(ev).lower()


# ---- .sub files -------------------------------------------------------------------
def write(text):
    fd, path = tempfile.mkstemp(suffix=".sub")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return path


HEAD = "Filetype: Flipper SubGhz {}\nVersion: 1\nFrequency: 433920000\nPreset: FuriHalSubGhzPresetOok650Async\n"


def raw_sub(pairs):
    t = [v for a, b in pairs for v in (a, -b)]
    rows = "".join("RAW_Data: " + " ".join(map(str, t[i:i + 512])) + "\n" for i in range(0, len(t), 512))
    return HEAD.format("RAW File") + "Protocol: RAW\n" + rows


def test_sub_files():
    from hackrf_studio import sub_view
    path = write(raw_sub(pwm(CODE24, 390, 1170, 12000, 6)))
    s = subfile.load(path)
    assert s.frequency == 433.92e6 and s.is_raw and not s.fsk and len(s.timings) == 300
    info = sub_view.describe(s)
    assert "Princeton" in info["what"]
    x, y = sub_view.waveform(s.timings)
    assert x.size == y.size == 600 and abs(x[-1] - s.seconds * 1e3) < 1e-6

    key = write(HEAD.format("Key File") + "Protocol: Princeton\nBit: 24\nKey: 00 00 00 00 00 5A 3C 14\nTE: 390\n")
    k = subfile.load(key)
    text = sub_view.details_html(k, sub_view.describe(k))
    assert "Princeton" in text and "24-bit" in text and "5A" not in text and "5A" not in repr(k)

    bin_raw = write(HEAD.format("Key File") + "Protocol: BinRAW\nBit: 16\nTE: 400\nBit_RAW: 16\nData_RAW: E8 8E\n")
    assert subfile.load(bin_raw).timings == [1200, -400, 400, -1200, 400, -1200, 1200, -400]

    b = bytes([0xCA, 0x01, 0x06, 76])
    sensor = write(raw_sub(ppm(hexbits((b + bytes([sum(b) & 255])).hex()), 500, 1000, 2000, 10000, 3)))
    assert "Acurite-609TXC" in sub_view.describe(subfile.load(sensor))["what"]

    bad = write("hello\n")
    try:
        subfile.load(bad)
        raise AssertionError("not a .sub file")
    except subfile.SubFileError:
        pass
    for f in (path, key, bin_raw, sensor, bad):
        os.unlink(f)


# ---- remote finder and sensor map -----------------------------------------------------
def test_press_detector():
    sim, d = SimSweep(300, 930, 100_000), PressDetector()
    sim.rng = np.random.default_rng(5)
    per = int(np.ceil(630 / 5))
    for _ in range(LEARN_SWEEPS + 8):
        for ln in sim.lines(per):
            d.feed_line(ln)
    assert not d.learning
    assert not [h for h in d.hits if h["above"] > 24], d.hits           # nothing pressed yet
    sim.SIGNALS = sim.SIGNALS + [(315.0, 0.2, 45)]                      # now the button is held
    for _ in range(6):
        for ln in sim.lines(per):
            d.feed_line(ln)
    assert abs(d.hits[0]["freq"] - 315e6) < 0.15e6 and d.hits[0]["seen"] >= 4, d.hits
    assert "car keys" in likely_use(d.hits[0]["freq"]) and likely_use(500e6) == ""


def test_sensor_map_leaves_people_out():
    m = SensorMap()
    ev = {"model": "Acurite-Tower", "id": 1, "channel": "A", "kind": "weather", "rssi_db": -40.0,
          "fields": {"temperature_C": 20.0, "humidity": 40}}
    assert m.add(ev, 41.0, -87.0) and m.add(dict(ev, rssi_db=-20.0), 41.1, -87.1)
    assert m.add(dict(ev, rssi_db=-50.0), 41.2, -87.2)
    for kind in ("tpms", "remote", "security", "unknown", "meter"):
        assert not m.add(dict(ev, kind=kind, model="X"), 41.0, -87.0)
    pts = m.snapshot()
    assert len(pts) == 1 and (pts[0]["lat"], pts[0]["lon"], pts[0]["count"]) == (41.1, -87.1, 3)
    path = tempfile.mktemp(suffix=".csv")
    assert m.save_csv(path) == 1 and "Acurite-Tower,41.1" in open(path).read()
    os.unlink(path)


def test_views():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.recordings_view import SUB, RecordingsView
    from hackrf_studio.remotefinder import RemoteFinderView
    from hackrf_studio.sensors_view import SensorsView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    st = QtCore.QSettings(os.path.join(tmp, "s.ini"), QtCore.QSettings.IniFormat)

    f = RemoteFinderView(st)
    f.simulate = True
    asked = []
    f.nameRequested.connect(asked.append)
    f.start()
    t0 = time.time()
    while f.det.learning and time.time() - t0 < 20:
        f._tick()
    f.sim.SIGNALS = f.sim.SIGNALS + [(390.0, 0.2, 45)]
    for _ in range(8):
        f._tick()
    assert abs(float(f.big.text().split()[0]) - 390.0) < 0.1, f.big.text()     # the sweep's step is 0.1 MHz
    f._name()
    assert not f.is_running() and abs(asked[0] - 390e6) < 0.2e6

    tr = ism.SensorTracker()
    v = SensorsView(tr, st)
    tr.handle({"model": "Princeton/EV1527/PT2262", "id": None, "channel": None, "kind": "remote", "rssi_db": -30.0,
               "fields": {"code": "fixed", "bits": 24}})
    v.refresh()
    assert v.rem_table.rowCount() == 1 and v.dev_table.rowCount() == 0
    v.unknown_cb.setChecked(False)
    assert not v.tabs.isTabVisible(v.tabs.indexOf(v.unk_table)) and v.tabs.isTabVisible(v.tabs.indexOf(v.rem_table))

    with open(os.path.join(tmp, "gate.sub"), "w") as fh:
        fh.write(raw_sub(pwm(CODE24, 390, 1170, 12000, 6)))
    r = RecordingsView(st, lambda: tmp)
    r.refresh(force=True)
    assert [e.kind for e in r.entries if e.name == "gate.sub"] == [SUB]
    assert r.select_path(os.path.join(tmp, "gate.sub")) and "Princeton" in r.preview_text.text()
    r.open_selected()
    app.processEvents()
    dlg = r.findChildren(QtWidgets.QDialog)
    assert dlg and "Princeton" in dlg[0].info["what"]
    dlg[0].close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print("ok ", name, f"({time.time() - t:.1f} s)")
