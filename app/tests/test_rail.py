"""Self-tests for the railroad & vehicles receivers (no hardware needed).

    python -m pytest -q tests/test_rail.py      or      python tests/test_rail.py

* EOT/HOT: BCH(63,45) properties (the generator divides x^63 + 1, every 1-3 bit
  error is corrected, 3 errors are refused when only 2 may be fixed), field round
  trips, and modulate -> receive round trips with noise, frequency error, bit
  errors, duplicates and both links at once at 8 Msps.
* Railroad channels: the AAR plan and tuning plans; the defect detector recorder
  makes one WAV clip (+ CSV log line) per synthetic FM transmission, on the right
  channel only, and skips short kerchunks.
* Activity monitors: PTC, toll and fob bursts are found on the right frequency,
  noise alone is silent, and no event (or the monitor itself) holds any payload.
* The tab, offscreen.
"""
import csv
import os
import re
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # before any PySide6 import

from hackrf_studio import railroad as R  # noqa: E402
from hackrf_studio.decoders import activity as A  # noqa: E402
from hackrf_studio.decoders import eot as E  # noqa: E402


def noise(n, rms, rng):
    return ((rms / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def feed(rx, x, fs, block=None):
    blk = int(block or fs / 30)
    for i in range(0, x.size, blk):
        rx.process(x[i:i + blk])
    rx.finish()
    return rx.take_events()


# --------------------------------------------------------------------------
# EOT / HOT
# --------------------------------------------------------------------------
def test_bch_code():
    # a cyclic (63, k) code's generator divides x^63 + 1; degree 18 -> k = 45
    assert E._polymod((1 << 63) | 1) == 0
    assert E.BCH_GEN.bit_length() == 19
    rng = np.random.default_rng(1)
    for trial in range(40):
        data = rng.integers(0, 2, 45).tolist()
        cw = E.bch_encode(data)
        assert len(cw) == 63 and cw[:45] == data
        assert E._polymod(E._bits_to_int(cw)) == 0
        fixed, n = E.bch_correct(cw)
        assert fixed == cw and n == 0
        for nerr in (1, 2, 3):
            pos = rng.choice(63, nerr, replace=False)
            bad = list(cw)
            for p in pos:
                bad[p] ^= 1
            fixed, n = E.bch_correct(bad, max_errors=3)
            assert fixed == cw and n == nerr, (trial, nerr)
            fixed, n = E.bch_correct(bad, max_errors=2)
            if nerr <= 2:
                assert fixed == cw and n == nerr
            else:
                assert fixed is None and n == -1         # never "fixed" into another code word
            assert E.bch_correct(bad, max_errors=0)[0] is None
    # linearity: the sum of two code words is a code word
    a = E.bch_encode([1] + [0] * 44)
    b = E.bch_encode([0] * 44 + [1])
    assert E._polymod(E._bits_to_int([x ^ y for x, y in zip(a, b)])) == 0


def test_eot_fields_round_trip():
    f = E.example_fields("EOT", 0)
    out = E.parse_data(E.data_bits(f, "EOT"), "EOT")
    for k in ("unit_address", "pressure_psi", "battery_condition", "battery_charge", "message_type", "chaining"):
        assert out[k] == f[k], k
    assert out["arm_status"] == "Arming" and out["battery"] == "OK" and out["marker_light"] is True
    assert out["emergency"] is False and abs(out["battery_charge_pct"] - 100 * 120 / 127) < 0.1
    # extremes and the bit order of a field (LSB first)
    big = dict(f, unit_address=(1 << 17) - 1, pressure_psi=127, battery_charge=0, message_type=7, confirm=1)
    out = E.parse_data(E.data_bits(big, "EOT"), "EOT")
    assert out["unit_address"] == 131071 and out["pressure_psi"] == 127 and out["arm_status"] == "Armed"
    bits = E.data_bits({"unit_address": 1}, "EOT")
    assert bits[7] == 1 and sum(bits) == 1
    try:
        E.data_bits({"pressure_psi": 128}, "EOT")
        raise AssertionError("128 psi should not fit")
    except ValueError:
        pass
    h = E.parse_data(E.data_bits(E.example_fields("HOT", 0), "HOT"), "HOT")
    assert h["command_name"] == "Emergency brake" and h["emergency"] is True and h["unit_address"] == 12345
    h = E.parse_data(E.data_bits(E.example_fields("HOT", 1), "HOT"), "HOT")
    assert h["command_name"] == "Status request" and h["emergency"] is False
    # whole frame layout
    fr = E.encode_frame(f)
    assert len(fr) == 69 + 11 + 63 + 1
    s = "".join(map(str, fr))
    assert s.index(E.SYNC) == 69 - 8 and s[69:80] == E.BARKER


def test_eot_round_trip_2msps():
    rng = np.random.default_rng(2)
    centre, fs, ch = E.plan_tuning(("EOT",))
    assert fs == 2e6 and abs(ch[0]["freq_offset"]) >= 100e3
    parts = [noise(int(0.3 * fs), 0.01, rng)]
    sent = []
    for k in range(3):
        f = E.example_fields("EOT", k)
        sent.append(f)
        x = E.eot_modulate(f, fs, ch[0]["freq_offset"] + 700 * (k - 1), amplitude=0.05, phase=k)
        parts += [x + noise(x.size, 0.01, rng), noise(int(0.2 * fs), 0.01, rng)]
    evs = feed(E.EotReceiver(fs, ch, threaded=False), np.concatenate(parts), fs)
    assert [e["unit_address"] for e in evs] == [f["unit_address"] for f in sent], evs
    for e, f in zip(evs, sent):
        assert e["kind"] == "EOT" and e["freq"] == E.EOT_FREQ and e["corrected_bits"] == 0
        assert e["pressure_psi"] == f["pressure_psi"] and e["motion"] == bool(f["motion"])
        assert e["snr_db"] is not None and e["snr_db"] > 10
        for key in ("time", "marker_light", "battery", "battery_charge_pct", "arm_status", "emergency", "raw",
                    "rssi_db"):
            assert key in e, key


def test_eot_bit_errors_and_noise():
    rng = np.random.default_rng(3)
    centre, fs, ch = E.plan_tuning(("EOT",))
    off = ch[0]["freq_offset"]
    good = E.encode_frame(E.example_fields("EOT", 1))
    two = list(good)
    for p in (80 + 5, 80 + 50):                  # inside the code word
        two[p] ^= 1
    four = list(good)
    for p in (80 + 1, 80 + 20, 80 + 40, 80 + 60):
        four[p] ^= 1
    q = noise(int(0.5 * fs), 0.01, rng)          # some quiet first: the receiver learns the noise floor
    xs = [q]
    for bits in (two, four):
        x = E.eot_modulate(bits=bits, fs=fs, offset_hz=off, amplitude=0.05)
        xs += [x + noise(x.size, 0.01, rng), noise(int(0.2 * fs), 0.01, rng)]
    rx = E.EotReceiver(fs, ch, threaded=False)
    evs = feed(rx, np.concatenate(xs), fs)
    assert len(evs) == 1 and evs[0]["corrected_bits"] == 2 and evs[0]["unit_address"] == 12346, evs
    assert rx.stats()["bch_errors"] >= 1
    # noise alone (and a DC spike): nothing
    x = noise(int(3 * fs), 0.02, rng) + 0.05
    rx = E.EotReceiver(fs, ch, threaded=False)
    assert feed(rx, x, fs) == []
    # an identical repeat 0.3 s later is one event; a different frame is another
    f = E.example_fields("EOT", 2)
    one = E.eot_modulate(f, fs, off, amplitude=0.05)
    other = E.eot_modulate(dict(f, pressure_psi=60), fs, off, amplitude=0.05)
    gapq = noise(int(0.15 * fs), 0.01, rng)
    x = np.concatenate([gapq, one, gapq, one, gapq, other, gapq])
    evs = feed(E.EotReceiver(fs, ch, threaded=False), x, fs)
    assert [e["pressure_psi"] for e in evs] == [f["pressure_psi"], 60], evs


def test_eot_and_hot_at_8msps_threaded():
    rng = np.random.default_rng(4)
    centre, fs, ch = E.plan_tuning()
    assert fs == 8e6 and {c["kind"] for c in ch} == {"EOT", "HOT"}
    off = {c["kind"]: c["freq_offset"] for c in ch}
    a = E.eot_modulate(E.example_fields("EOT", 0), fs, off["EOT"], "EOT", amplitude=0.05)
    b = E.eot_modulate(E.example_fields("HOT", 0), fs, off["HOT"], "HOT", amplitude=0.05)
    n = int(0.05 * fs) + max(a.size, b.size) + int(0.1 * fs)
    x = noise(n, 0.01, rng)
    x[int(0.05 * fs):int(0.05 * fs) + a.size] += a
    x[int(0.08 * fs):int(0.08 * fs) + b.size] += b
    rx = E.EotReceiver(fs, ch, threaded=True)
    evs = feed(rx, x, fs)
    st = rx.stats()
    rx.close()
    kinds = sorted(e["kind"] for e in evs)
    assert kinds == ["EOT", "HOT"], evs
    hot = [e for e in evs if e["kind"] == "HOT"][0]
    assert hot["emergency"] is True and hot["command_name"] == "Emergency brake" and hot["freq"] == E.HOT_FREQ
    assert st["dropped_blocks"] == 0 and st["frames"] == 2
    print(f"   CPU {st['cpu_s_per_s']:.3f} s per s at 8 Msps")


def test_eot_tracker_and_sim():
    tr = E.EotTracker()
    tr.handle({"time": 100.0, "kind": "EOT", "unit_address": 5, "pressure_psi": 90, "emergency": False})
    tr.handle({"time": 110.0, "kind": "EOT", "unit_address": 5, "pressure_psi": 85, "emergency": False})
    tr.handle({"time": 105.0, "kind": "HOT", "unit_address": 5, "emergency": True, "command_name": "Emergency brake"})
    s = tr.snapshot()
    assert len(s["units"]) == 2 and s["units"][0]["pressure_psi"] == 85 and s["units"][0]["count"] == 2
    assert s["counts"] == {"frames": 3, "EOT": 2, "HOT": 1, "emergency": 1}
    tr.clear()
    assert tr.snapshot()["units"] == []
    # the simulator burst decodes
    fs = 2e6
    b = E.sim_burst(fs, 1) * 0.05
    x = np.concatenate([np.zeros(int(0.05 * fs), np.complex64), b, np.zeros(int(0.05 * fs), np.complex64)])
    x += noise(x.size, 0.005, np.random.default_rng(5))
    evs = feed(E.EotReceiver(fs, [{"kind": "HOT", "freq": E.HOT_FREQ, "freq_offset": 0.0}], threaded=False), x, fs)
    assert [e["kind"] for e in evs] == ["HOT"]


# --------------------------------------------------------------------------
# railroad channels and the recorder
# --------------------------------------------------------------------------
def test_channel_plan():
    assert len(R.AAR_CHANNELS) == 91
    assert R.aar_freq(7) == 160.215e6 and R.aar_freq(8) == 160.230e6 and R.aar_freq(97) == 161.565e6
    assert R.aar_of(160.905e6) == 53 and R.aar_of(160.9e6) is None and R.aar_of(162.0e6) is None
    assert R.channel_name(7) == "AAR 07"
    assert len([p for p in R.PRESETS if "aar" in p]) == 91 and len(R.PRESETS) == 93
    centre, fs, ch = R.plan_tuning(range(7, 98))
    assert fs == 4e6 and len(ch) == 91
    for c in ch:
        assert abs(c["freq_offset"]) >= 20e3 and abs(c["freq_offset"]) <= 0.4 * fs
        assert c["freq"] - c["freq_offset"] == centre
    centre, fs, ch = R.plan_tuning([52, 53, 54])
    assert fs == 2e6 and [c["aar"] for c in ch] == [52, 53, 54] and ch[0]["name"] == "AAR 52"
    centre, fs, ch = R.plan_tuning([160.905e6])
    assert ch[0]["aar"] == 53
    try:
        R.plan_tuning([])
        raise AssertionError("empty plan")
    except ValueError:
        pass
    try:
        R.aar_freq(6)
        raise AssertionError("AAR 06 doesn't exist")
    except ValueError:
        pass


def _tx(fs, off, seconds, rng, amp=0.05, tone=1000.0):
    afs = 8000
    a = 0.8 * np.sin(2 * np.pi * tone * np.arange(int(seconds * afs)) / afs)
    return R.nfm_modulate(a, afs, fs, off, amplitude=amp, phase=float(rng.uniform(0, 6)))


def test_recorder_makes_clips():
    rng = np.random.default_rng(6)
    centre, fs, ch = R.plan_tuning([52, 53, 54])
    off = {c["aar"]: c["freq_offset"] for c in ch}
    x = noise(int(7.0 * fs), 0.01, rng)
    for start, aar, secs, tone in ((0.5, 53, 1.5, 1000.0), (3.0, 54, 0.15, 700.0), (4.0, 52, 1.0, 600.0)):
        s = _tx(fs, off[aar], secs, rng, tone=tone)
        i = int(start * fs)
        x[i:i + s.size] += s
    folder = tempfile.mkdtemp()
    rx = R.DefectDetectorRecorder(fs, ch, folder, squelch_db=10.0, threaded=True, monitor=True)
    blk = int(fs / 30)
    audio = 0
    for i in range(0, x.size, blk):
        rx.process(x[i:i + blk])
        if i % (10 * blk) == 0:
            rx.flush()
            a = rx.take_audio()
            audio += 0 if a is None else a.size
    rx.finish()
    evs = rx.take_events()
    st = rx.stats()
    rx.close()
    assert [e["aar"] for e in evs] == [53, 52], evs           # the 0.15 s kerchunk on AAR 54 is skipped
    assert st["clips"] == 2 and st["too_short"] == 1 and st["dropped_blocks"] == 0
    assert audio > 0                                          # monitor audio while a channel was open
    for e, secs, tone in zip(evs, (1.5, 1.0), (1000.0, 600.0)):
        assert os.path.exists(e["path"]) and e["path"].endswith(".wav")
        assert f"AAR{e['aar']:02d}" in os.path.basename(e["path"])
        a, rate = R.read_wav(e["path"])
        assert rate == 8000
        assert secs + 0.2 < a.size / rate < secs + 1.0, (a.size / rate, secs)
        spec = np.abs(np.fft.rfft(a))
        assert abs(np.argmax(spec) * rate / a.size - tone) < 20
        assert 0.2 < np.sqrt(np.mean(a ** 2)) < 0.9
        assert e["snr_db"] > 20 and e["duration_s"] == round(a.size / rate, 2)
    with open(os.path.join(folder, R.LOG_NAME), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["aar_channel"] for r in rows] == ["53", "52"] and rows[0]["freq_mhz"] == "160.9050"
    assert sorted(f for f in os.listdir(folder) if f.endswith(".wav")) == sorted(os.path.basename(e["path"])
                                                                                for e in evs)


def test_recorder_all_channels_4msps():
    rng = np.random.default_rng(7)
    centre, fs, ch = R.plan_tuning(range(7, 98))
    off = {c["aar"]: c["freq_offset"] for c in ch}
    x = noise(int(3.0 * fs), 0.01, rng)
    for aar, start in ((7, 0.3), (97, 0.6)):
        s = _tx(fs, off[aar], 1.0, rng)
        x[int(start * fs):int(start * fs) + s.size] += s
    x += 0.05                                                 # DC spike
    folder = tempfile.mkdtemp()
    rx = R.DefectDetectorRecorder(fs, ch, folder, threaded=False)
    t0 = time.process_time()
    evs = feed(rx, x, fs)
    cpu = (time.process_time() - t0) / 3.0
    print(f"   CPU {cpu:.3f} s per s with 91 channels at 4 Msps")
    assert sorted(e["aar"] for e in evs) == [7, 97], evs
    assert cpu < 0.5


def test_clip_tracker_and_sim_call():
    tr = R.ClipTracker()
    tr.handle({"time": 1.0, "aar": 53, "freq": 160.905e6, "duration_s": 2.0, "path": "/x/a.wav"})
    tr.handle({"time": 2.0, "aar": 53, "freq": 160.905e6, "duration_s": 3.0, "path": "/x/b.wav"})
    s = tr.snapshot()
    assert len(s["clips"]) == 2 and s["channels"][0]["count"] == 2 and s["channels"][0]["seconds"] == 5.0
    tr.remove_path("/x/a.wav")
    assert [c["path"] for c in tr.snapshot()["clips"]] == ["/x/b.wav"]
    fs = 2e6
    b = R.sim_defect_call(fs, 0, seconds=1.0) * 0.05
    x = np.concatenate([np.zeros(int(0.3 * fs), np.complex64), b, np.zeros(int(2.0 * fs), np.complex64)])
    x += noise(x.size, 0.005, np.random.default_rng(8))
    folder = tempfile.mkdtemp()
    rx = R.DefectDetectorRecorder(fs, [{"aar": 53, "freq": R.aar_freq(53), "name": "AAR 53", "freq_offset": 0.0}],
                                  folder, threaded=False)
    evs = feed(rx, x, fs)
    assert len(evs) == 1 and evs[0]["aar"] == 53


# --------------------------------------------------------------------------
# activity monitors
# --------------------------------------------------------------------------
BITLIKE = re.compile(r"^[01]{8,}$|^[0-9a-fA-F]{12,}$")


def _no_payload(rx, evs):
    for e in evs:
        assert set(e) == A.EVENT_KEYS, set(e) ^ A.EVENT_KEYS
        for k, v in e.items():
            assert not isinstance(v, (list, tuple, dict, bytes, np.ndarray)), (k, v)
            if isinstance(v, str):
                assert not BITLIKE.match(v), (k, v)
    # the monitor keeps no IQ beyond the less-than-a-frame remainder
    for name, v in vars(rx).items():
        if isinstance(v, np.ndarray) and np.iscomplexobj(v):
            assert v.size < rx.N, (name, v.size)


def test_activity_monitors_detect_bursts():
    rng = np.random.default_rng(9)
    cases = [("ptc", False, 220.5125e6, 220.5125e6), ("toll", False, 915.75e6, 915.75e6),
             ("fob433", False, 433.95e6, None), ("fob315", False, 314.98e6, None), ("toll", True, 921.0e6, 921.0e6)]
    for kind, wide, f, want in cases:
        centre, fs, _ = A.plan_tuning(kind, wide)
        dur = 2.4
        x = noise(int(dur * fs), 0.01, rng)
        b = A.sim_burst(fs, kind, 0, 0.05)
        t = np.arange(b.size) / fs
        for st in (0.3, 1.7):                         # more than coalesce_s apart: two events
            i = int(st * fs)
            x[i:i + b.size] += b * np.exp(2j * np.pi * (f - centre) * t).astype(np.complex64)
        x += 0.05
        rx = A.ActivityMonitor(fs, kind, centre, threaded=False)   # threaded mode can drop blocks on a busy PC
        evs = feed(rx, x, fs)
        st = rx.stats()
        rx.close()
        assert len(evs) == 2, (kind, wide, evs)
        for e in evs:
            assert e["kind"] == kind and e["snr_db"] > 15 and e["rssi_db"] < 0
            if want is not None:
                assert e["freq"] == want, (kind, e)
            else:
                assert abs(e["freq"] - f) < 20e3 and e["label"] == "fob pressed"
        if kind == "toll":
            assert evs[0]["bursts"] == 30 and abs(evs[0]["duration_ms"] - 15.0) < 2.0, evs[0]
        if kind == "ptc":
            assert abs(evs[0]["duration_ms"] - 40) < 3
        _no_payload(rx, evs)
        print(f"   {kind}{' wide' if wide else ''}: CPU {st['cpu_s_per_s']:.3f} s per s at {fs / 1e6:g} Msps")


def test_activity_noise_and_carrier():
    rng = np.random.default_rng(10)
    for kind in ("ptc", "toll", "fob433"):
        centre, fs, _ = A.plan_tuning(kind)
        rx = A.ActivityMonitor(fs, kind, centre, threaded=False)
        evs = feed(rx, noise(int(2.0 * fs), 0.02, rng) + 0.05, fs)
        assert evs == [], (kind, evs)
    # a carrier that stays on (5 s) is not a fob press
    centre, fs, _ = A.plan_tuning("fob433")
    x = noise(int(5.5 * fs), 0.01, rng)
    i = int(0.3 * fs)
    x[i:] += 0.05 * np.exp(2j * np.pi * 50e3 * np.arange(x.size - i) / fs).astype(np.complex64)
    rx = A.ActivityMonitor(fs, "fob433", centre, threaded=False)
    assert feed(rx, x, fs) == []
    assert rx.stats()["too_long"] >= 1


def test_activity_tracker_keeps_no_payload():
    tr = A.ActivityTracker()
    ev = {"time": 1.0, "end_time": 1.1, "kind": "fob433", "label": "fob pressed", "channel": "433.92 MHz",
          "freq": 433.93e6, "duration_ms": 90.0, "bursts": 1, "rssi_db": -30.0, "snr_db": 25.0, "continuous": False,
          "bits": "1011001110001111", "code": 0x5A3C1}         # never kept even if a caller passes them
    tr.handle(ev)
    tr.handle(dict(ev, time=2.0, rssi_db=-20.0))
    tr.handle({"time": 3.0, "kind": "ptc", "channel": "220.5125 MHz", "freq": 220.5125e6, "bursts": 1,
               "duration_ms": 40.0, "rssi_db": -40.0})
    s = tr.snapshot()
    assert all("bits" not in e and "code" not in e for e in s["log"])
    assert s["counts"] == {"fob433": 2, "ptc": 1}
    f = tr.snapshot("fob433")
    assert len(f["log"]) == 2 and f["channels"][0]["events"] == 2 and f["channels"][0]["peak_rssi_db"] == -20.0
    assert f["channels"][0]["airtime_ms"] == 180.0


# --------------------------------------------------------------------------
# the tab
# --------------------------------------------------------------------------
def test_rail_view_qt():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio import rail_view as V
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    settings = QtCore.QSettings(os.path.join(tmp, "s.ini"), QtCore.QSettings.IniFormat)
    clips_dir = os.path.join(tmp, "clips")
    settings.setValue("rail_folder", clips_dir)
    # a clip already in the folder (written by the recorder) is listed at start
    rng = np.random.default_rng(11)
    fs = 2e6
    s = _tx(fs, 0.0, 1.0, rng)
    x = np.concatenate([noise(int(0.3 * fs), 0.01, rng), s + noise(s.size, 0.01, rng),
                        noise(int(2.0 * fs), 0.01, rng)])
    rx = R.DefectDetectorRecorder(fs, [{"aar": 53, "freq": R.aar_freq(53), "name": "AAR 53", "freq_offset": 0.0}],
                                  clips_dir, threaded=False)
    assert len(feed(rx, x, fs)) == 1

    et, ct, at = E.EotTracker(), R.ClipTracker(), A.ActivityTracker()
    v = V.RailView(et, ct, at, settings)
    assert v.channels.clip_table.rowCount() == 1
    assert v.channels.clip_table.item(0, 1).text() == "AAR 53"
    v.channels.clip_table.selectRow(0)
    assert v.channels.selected_clip().endswith(".wav")
    got = []
    v.eot.startRequested.connect(lambda k: got.append(("eot", list(k))))
    v.eot.stopRequested.connect(lambda: got.append(("eot-stop",)))
    v.channels.startRequested.connect(lambda r: got.append(("rail", r)))
    v.channels.squelchChanged.connect(lambda d: got.append(("sq", d)))
    v.activity.startRequested.connect(lambda r: got.append(("act", r)))
    # EOT
    v.eot.hot_cb.setChecked(True)
    assert "8 Msps" in v.eot.plan_lbl.text()
    v.eot.run_btn.click()
    assert got[-1] == ("eot", ["EOT", "HOT"])
    v.eot.set_running(True)
    assert not v.eot.eot_cb.isEnabled()
    et.handle({"time": time.time(), "kind": "EOT", "unit_address": 12345, "pressure_psi": 88, "motion": True,
               "marker_light": True, "battery": "OK", "battery_charge_pct": 94.5, "arm_status": "Normal",
               "emergency": False, "corrected_bits": 0, "snr_db": 30.0, "raw": "abc"})
    et.handle({"time": time.time(), "kind": "HOT", "unit_address": 12345, "command_name": "Emergency brake",
               "emergency": True, "corrected_bits": 1, "snr_db": 25.0, "raw": "def"})
    v.refresh({"bch_errors": 1, "cpu_s_per_s": 0.05}, "eot")
    assert v.eot.unit_table.rowCount() == 2 and v.eot.log_table.rowCount() == 2
    texts = [v.eot.unit_table.item(r, c).text() for r in range(2) for c in range(len(V.EOT_UNIT_COLS))]
    assert "88" in texts and "Moving" in texts and "EMERGENCY" in texts and "Emergency brake" in texts
    assert "1 emergency" in v.eot.counts_lbl.text()
    v.eot.run_btn.click()
    assert got[-1] == ("eot-stop",)
    v.eot.set_running(False)
    p = os.path.join(tmp, "eot.csv")
    assert v.eot.save_log_csv(p) == 2 and open(p, encoding="utf-8").readline().startswith("time,kind,freq")
    # channels
    v.channels.set_selected_channels([52, 53, 54])
    assert "2 Msps" in v.channels.plan_lbl.text()
    v.channels._check_all(True)
    assert len(v.channels.selected_channels()) == 91 and "4 Msps" in v.channels.plan_lbl.text()
    v.channels.run_btn.click()
    kind, req = got[-1]
    assert kind == "rail" and len(req["channels"]) == 91 and req["folder"] == clips_dir and req["squelch_db"] == 10.0
    v.channels.set_running(True)
    v.channels.squelch.setValue(14.0)
    assert got[-1] == ("sq", 14.0)
    ct.handle({"time": time.time(), "aar": 7, "name": "AAR 07", "freq": R.aar_freq(7), "duration_s": 4.2,
               "level_dbfs": -30.0, "snr_db": 25.0, "path": os.path.join(clips_dir, "x.wav")})
    v.refresh({"recording": [7], "clips": 1, "cpu_s_per_s": 0.1}, "rail")
    assert v.channels.clip_table.rowCount() == 2 and v.channels.clip_table.item(0, 1).text() == "AAR 07"
    assert "Recording now: AAR 07" in v.channels.counts_lbl.text()
    v.channels.set_running(False)
    v2 = V.RailView(et, R.ClipTracker(), at, settings)                  # settings persist
    assert len(v2.channels.selected_channels()) == 91 and v2.eot.hot_cb.isChecked()
    assert v2.channels.squelch.value() == 14.0
    # activity
    v.activity.kind.setCurrentIndex(v.activity.kind.findText(V.ACT_CHOICES[4][0]))
    v.activity.run_btn.click()
    assert got[-1] == ("act", {"kind": "fob433", "wide": False})
    v.activity.set_running(True)
    at.handle({"time": time.time(), "end_time": time.time(), "kind": "fob433", "label": "fob pressed",
               "channel": "433.92 MHz", "freq": 433.93e6, "duration_ms": 90.0, "bursts": 1, "rssi_db": -30.0,
               "snr_db": 25.0, "continuous": False})
    at.handle({"time": time.time(), "kind": "ptc", "label": "PTC burst", "channel": "220.5125 MHz",
               "freq": 220.5125e6, "duration_ms": 40.0, "bursts": 1, "rssi_db": -40.0, "snr_db": 20.0})
    v.refresh({"bursts": 1, "cpu_s_per_s": 0.02}, "activity")
    assert v.activity.log_table.rowCount() == 1 and v.activity.ch_table.rowCount() == 1   # fobs only
    assert v.activity.log_table.item(0, 1).text() == "fob pressed"
    assert "1 presses" in v.activity.counts_lbl.text()
    v.activity.set_running(False)
    v.activity.kind.setCurrentIndex(0)
    assert v.activity.log_table.rowCount() == 1 and v.activity.log_table.item(0, 1).text() == "PTC burst"
    v.set_running(False)
    assert v.panel("rail") is v.channels
    v.close()
    v2.close()
    app.processEvents()


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
