"""Self-tests for the utility meter receiver (ERT SCM / SCM+ / IDM, Neptune R900; no hardware needed).

    python -m pytest -q tests/test_meters.py      or      python tests/test_meters.py

Checks:
* CRCs: CRC-16/CCITT-FALSE "123456789" = 0x29B1 and the inverted-CRC residue 0x1D0F
  used by SCM+ and IDM; the SCM BCH check (poly 0x6F63) leaves a zero remainder;
  the R900 Reed-Solomon code (GF(32), x^5+x^2+1, roots a^29..a^33) has zero
  syndromes for every codeword and catches single-symbol errors.
* An SCM packet from this module's encoder also decodes with the Sensors tab's
  rtl_433-style ERT-SCM decoder (ism_proto, checked against a real capture there),
  so the bit order and Manchester polarity agree with real meters.
* Round trips: encode -> OOK modulate (noise, frequency offset, clock error) ->
  MeterReceiver at 2.4 and 12.5 Msps for every format; corrupted packets rejected;
  noise alone is silent; plan_tuning; the simulator; the tracker's CSV log; the tab.
"""
import csv
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import meters as M  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # before any PySide6 import

PACKETS = {
    "SCM": (lambda: M.encode_scm(48_211_533, 7, 1_402_211, tamper_phy=1), 48_211_533, 1_402_211),
    "SCM+": (lambda: M.encode_scmplus(1_550_912_004, 0x9C, 88_120), 1_550_912_004, 88_120),
    "IDM": (lambda: M.encode_idm(31_640_872, 8, 2_211_340, intervals=list(range(47))), 31_640_872, 2_211_340),
    "R900": (lambda: M.encode_r900(1_524_662_813, 3_211_905, leak=2, backflow=1), 1_524_662_813, 3_211_905),
}


def noise(n, rms, rng):
    return ((rms / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def burst(proto, fs, offset, amp=0.05, rng=None, nrms=0.01, chip_rate=M.CHIP_RATE, payload=None):
    pl = payload if payload is not None else PACKETS[proto][0]()
    return M.meter_modulate(M.packet_chips(proto, pl), fs, offset, amplitude=amp, noise_rms=nrms,
                            rng=rng or np.random.default_rng(1), lead_s=0.01, tail_s=0.01, chip_rate=chip_rate,
                            phase=0.7)


def run(x, fs, center=915e6, block=None, threaded=False, **kw):
    rx = M.MeterReceiver(fs, center, threaded=threaded, **kw)
    blk = int(block or fs / 25)
    for i in range(0, x.size, blk):
        rx.process(x[i:i + blk])
    rx.finish()
    ev = rx.take_events()
    st = rx.stats()
    rx.close()
    return [e for e in ev if e["kind"] == "meter"], [e for e in ev if e["kind"] == "other"], st


# --------------------------------------------------------------------------
# bit level
# --------------------------------------------------------------------------
def test_crcs():
    s = b"123456789"
    assert M.crc16(s, 0x1021, 0xFFFF) == 0x29B1                 # CRC-16/CCITT-FALSE
    assert M.crc16(s, 0x1021, 0x0000) == 0x31C3                 # CRC-16/XMODEM
    assert M.ccitt_ok(s + M.ccitt_sent(s).to_bytes(2, "big"))
    assert M.crc16(s + M.ccitt_sent(s).to_bytes(2, "big"), 0x1021, 0xFFFF) == 0x1D0F
    b = M.bits_to_bytes(M.encode_scm(12345, 4, 999))
    assert (b[0], b[1], b[2] & 0xF8) == (0xF9, 0x53, 0x00)          # the 21-bit preamble 0x1F2A60
    assert M.crc16(b[2:12], 0x6F63, 0) == 0
    p = M.bits_to_bytes(M.encode_scmplus(1, 2, 3))
    assert p[:3] == bytes([0x16, 0xA3, 0x1E]) and M.ccitt_ok(p[2:16])
    d = M.bits_to_bytes(M.encode_idm(7, 8, 9))
    assert d[:4] == bytes([0x55, 0x55, 0x16, 0xA3]) and M.ccitt_ok(d[4:92]) and M.ccitt_ok(d[9:13] + d[88:90])


def test_reed_solomon_r900():
    rng = np.random.default_rng(3)
    for _ in range(50):
        data = [int(v) for v in rng.integers(0, 32, 16)]
        cw = data + M.r900_parity(data)
        assert M.r900_syndromes_ok(cw)
        bad = list(cw)
        i = int(rng.integers(0, 21))
        bad[i] ^= int(rng.integers(1, 32))
        assert not M.r900_syndromes_ok(bad)
    # every digit pair is a valid base-6 symbol and maps back
    dig = M.encode_r900(1_524_662_813, 3_211_905, leak=2, leak_now=1, backflow=1, no_use=5, unkn1=0x12)
    assert len(dig) == 42 and all(0 <= d < 6 for d in dig)
    msg = M.parse_r900_digits(dig)
    assert msg["id"] == 1_524_662_813 and msg["consumption"] == 3_211_905
    assert msg["fields"] == {"unkn1": 0x12, "no_use": 5, "backflow": 1, "unkn3": 0, "leak": 2, "leak_now": 1}
    # BCD option
    bcd = M.parse_r900_digits(M.encode_r900(42, 0x123456), bcd=True)
    assert bcd["protocol"] == "R900BCD" and bcd["consumption"] == 123456
    # chips: preamble is Manchester, payload digits four chips with two on
    ch = M.packet_chips("R900", dig)
    assert ch.size == 64 + 168 and all(ch[64 + 4 * k:68 + 4 * k].sum() == 2 for k in range(42))


def test_parsers_and_wrong_crc():
    for proto, (enc, mid, cons) in PACKETS.items():
        pl = enc()
        msg = (M.parse_r900_digits(pl) if proto == "R900" else
               {"SCM": M.parse_scm, "SCM+": M.parse_scmplus, "IDM": M.parse_idm}[proto](pl))
        assert msg and msg["protocol"] == proto and msg["id"] == mid and msg["consumption"] == cons, (proto, msg)
    scm = M.parse_scm(PACKETS["SCM"][0]())
    assert scm["ert_type"] == 7 and scm["fields"]["tamper_phy"] == 1
    assert M.parse_idm(PACKETS["IDM"][0]())["fields"]["intervals"] == list(range(47))
    # one flipped bit anywhere after the preamble fails the check
    rng = np.random.default_rng(4)
    for proto, start, parser in (("SCM", 21, M.parse_scm), ("SCM+", 16, M.parse_scmplus), ("IDM", 32, M.parse_idm)):
        pl = PACKETS[proto][0]()
        for _ in range(20):
            bad = pl.copy()
            i = int(rng.integers(start, pl.size))
            bad[i] ^= 1
            assert parser(bad) is None, (proto, i)
    dig = PACKETS["R900"][0]()
    for i in range(42):
        bad = list(dig)
        bad[i] = (bad[i] + 1) % 6
        assert M.parse_r900_digits(bad) is None, i
    # a meter ID of 0 isn't a meter
    assert M.parse_scm(M.encode_scm(0, 7, 5)) is None


def test_scm_matches_rtl433_style_decoder():
    """The Sensors tab's ERT-SCM decoder (rtl_433 conventions, tested on a real capture) reads our packet."""
    from hackrf_studio.decoders import ism
    fs = 2.4e6
    x = burst("SCM", fs, 120e3, amp=0.3)
    rx = ism.IsmReceiver(fs, 0.0, threaded=False)
    for i in range(0, x.size, 60000):
        rx.process(x[i:i + 60000])
    rx.finish()
    ev = [e for e in rx.take_events() if e["model"] == "ERT-SCM"]
    rx.close()
    assert ev and ev[0]["id"] == 48_211_533 and ev[0]["fields"]["consumption_data"] == 1_402_211, ev
    assert ev[0]["fields"]["ert_type"] == 7 and ev[0]["fields"]["physical_tamper"] == 1


# --------------------------------------------------------------------------
# receiver
# --------------------------------------------------------------------------
def test_round_trip_every_format():
    rng = np.random.default_rng(5)
    for fs, offsets in ((2.4e6, (-400e3, 300e3)), (12.5e6, (-4.6e6, 1.234e6, 4.9e6))):
        for proto, (_enc, mid, cons) in PACKETS.items():
            for off in offsets:
                got, other, st = run(burst(proto, fs, off, rng=rng), fs)
                assert len(got) == 1, (fs, proto, off, got, other)
                e = got[0]
                assert e["protocol"] == proto and e["id"] == mid and e["consumption"] == cons
                assert abs(e["freq_hz"] - (915e6 + off)) < 30e3, (e["freq_hz"], off)
                assert e["snr_db"] > 15 and e["level_db"] < 0
                assert e["commodity"] == {"SCM": "electric", "SCM+": "gas or electric", "IDM": "electric",
                                         "R900": "water"}[proto]
                assert not other and st["decoded"] == 1


def test_noise_robustness():
    """Moderate SNR (12 dB in 100 kHz) at 12.5 Msps, random offsets and phases, +-150 ppm clock error."""
    rng = np.random.default_rng(6)
    fs, nrms = 12.5e6, 0.01
    amp = nrms * np.sqrt(1e5 / fs) * 10 ** (12 / 20)
    for proto, (_enc, mid, _c) in PACKETS.items():
        ok = 0
        for k in range(5):
            x = burst(proto, fs, rng.uniform(-5e6, 5e6), amp=amp, nrms=nrms, rng=rng,
                      chip_rate=M.CHIP_RATE * (1 + (k - 2) * 75e-6))
            got, _o, _s = run(x, fs)
            ok += any(e["id"] == mid for e in got)
        assert ok == 5, (proto, ok)


def test_corrupted_on_air_rejected():
    """A packet with a wrong CRC is never reported as a meter; it's only counted as other traffic."""
    fs = 2.4e6
    pl = PACKETS["SCM"][0]().copy()
    pl[60] ^= 1
    got, other, st = run(burst("SCM", fs, 200e3, payload=pl), fs)
    assert got == [] and len(other) == 1 and st["other"] == 1
    assert set(other[0]) == {"kind", "time", "freq_hz", "duration_ms", "level_db"}      # no content kept
    dig = list(PACKETS["R900"][0]())
    dig[10] = (dig[10] + 2) % 6
    got, other, _ = run(burst("R900", fs, -200e3, payload=dig), fs)
    assert got == [] and len(other) == 1


def test_noise_only_and_cpu():
    rng = np.random.default_rng(7)
    fs = 12.5e6
    x = noise(int(fs * 1.0), 0.01, rng)
    t0 = time.process_time()
    got, other, st = run(x, fs, block=262144)
    cpu = time.process_time() - t0
    assert got == [] and other == [] and st["bursts"] == 0
    assert cpu < 1.0, cpu                     # ~0.15 CPU-s per second of 12.5 Msps here


def test_two_meters_at_once_and_threaded():
    fs = 12.5e6
    rng = np.random.default_rng(8)
    a = M.meter_modulate(M.packet_chips("SCM", M.encode_scm(111, 4, 5)), fs, -3e6, amplitude=0.03, lead_s=0.003,
                         tail_s=0.01)
    b = M.meter_modulate(M.packet_chips("IDM", M.encode_idm(222, 2, 9)), fs, 1e6, amplitude=0.03, lead_s=0.001,
                         tail_s=0.001)
    n = max(a.size, b.size) + int(0.02 * fs)
    x = noise(n, 0.01, rng)
    x[int(0.01 * fs):int(0.01 * fs) + a.size] += a
    x[int(0.01 * fs):int(0.01 * fs) + b.size] += b
    got, _o, _s = run(x, fs, threaded=True)
    assert sorted((e["protocol"], e["id"]) for e in got) == [("IDM", 222), ("SCM", 111)], got
    assert {e["id"]: e["commodity"] for e in got} == {111: "electric", 222: "gas"}


def test_plan_tuning():
    hackrf = [2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6]
    c, fs, ch = M.plan_tuning(hackrf)
    assert (c, fs) == (915e6, 12.5e6) and ch[0]["mode"] == "wide"
    assert ch[0]["lo"] <= 910e6 and ch[0]["hi"] >= 920e6
    c, fs, ch = M.plan_tuning([2.5e6, 10e6])                 # Airspy R2: 910.5-919.5 MHz
    assert (c, fs) == (915e6, 10e6)
    c, fs, ch = M.plan_tuning([1.024e6, 2.048e6, 2.4e6])     # RTL-SDR: around 912.6 MHz, DC spike off it
    assert fs == 2.4e6 and ch[0]["mode"] == "narrow"
    assert ch[0]["lo"] < M.R900_FREQ < 912.6e6 < ch[0]["hi"] and abs(c - 912.6e6) > 300e3
    assert M.plan_tuning(None)[1] == 2e6


def test_simulator_meters():
    from hackrf_studio import sources
    c, fs, ch = M.plan_tuning([2e6, 12.5e6])
    src = sources.SimulatedSource(fs, c)
    rx = M.MeterReceiver(fs, ch, threaded=False)
    n = int(fs * 0.05)
    real_sleep = sources.time.sleep
    sources.time.sleep = lambda s: None                      # no real-time pacing
    try:
        for _ in range(int(8.0 / 0.05)):
            rx.process(src.read(n))
    finally:
        sources.time.sleep = real_sleep
    rx.finish()
    got = [e for e in rx.take_events() if e["kind"] == "meter"]
    rx.close()
    protos = {e["protocol"] for e in got}
    assert protos == {"SCM", "SCM+", "IDM", "R900"}, protos
    for proto, mid, _t, start, f in M.SIM_METERS:
        es = [e for e in got if e["protocol"] == proto]
        assert all(e["id"] == mid and abs(e["freq_hz"] - f) < 30e3 and e["consumption"] >= start for e in es)


# --------------------------------------------------------------------------
# tracker and tab
# --------------------------------------------------------------------------
def _msg(proto="SCM", mid=1, cons=100, t=None, ert_type=7, **fields):
    return {"kind": "meter", "protocol": proto, "id": mid, "consumption": cons, "ert_type": ert_type,
            "commodity": M.commodity(proto, ert_type), "time": t or time.time(), "freq_hz": 912.6e6,
            "level_db": -40.0, "snr_db": 20.0, "fields": fields}


def test_meter_tracker_and_csv():
    tmp = tempfile.mkdtemp()
    tr = M.MeterTracker(os.path.join(tmp, "Meters"))
    t0 = time.mktime((2026, 12, 22, 10, 0, 0, 0, 0, -1))
    tr.handle(_msg(t=t0, cons=100))
    tr.handle(_msg(t=t0 + 30, cons=104))
    tr.handle(_msg("IDM", 1, 105, t0 + 40, ert_type=7))        # same ERT meter, another message type
    tr.handle(_msg("R900", 1, 5000, t0 + 50, ert_type=None, leak_now=1))   # an R900 with the same number is another
    tr.handle({"kind": "other", "time": t0 + 60, "freq_hz": 914.2e6, "duration_ms": 12.0, "level_db": -60.0})
    s = tr.snapshot()
    assert len(s["meters"]) == 2 and s["counts"] == {"messages": 4, "other": 1}
    ert = next(d for d in s["meters"] if d["key"][0] == "ERT")
    assert ert["reading"] == 105 and ert["change"] == 5 and ert["count"] == 3 and ert["protocols"] == ["SCM", "IDM"]
    assert ert["commodity"] == "electric" and ert["first_seen"] == t0 and ert["last_seen"] == t0 + 40
    wat = next(d for d in s["meters"] if d["key"][0] == "R900")
    assert wat["commodity"] == "water" and wat["flags"] == "leak now"
    assert s["other_by_mhz"] == {914: 1}
    path = os.path.join(tmp, "Meters", "meters_2026-12-22.csv")
    rows = list(csv.reader(open(path, encoding="utf-8")))
    assert rows[0] == M.LOG_HEADER and len(rows) == 5
    assert rows[2][2:8] == ["SCM", "1", "electric", "7", "104", "4"] and rows[2][8] == "912.600"
    tr.clear()
    assert tr.snapshot()["meters"] == [] and tr.counts["messages"] == 0


def test_meters_view_qt():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio import meters_view as MV
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    settings = QtCore.QSettings(os.path.join(tmp, "s.ini"), QtCore.QSettings.IniFormat)
    tr = M.MeterTracker(os.path.join(tmp, "Meters"))
    v = MV.MetersView(tr, settings)
    got = []
    v.startRequested.connect(lambda: got.append("start"))
    v.stopRequested.connect(lambda: got.append("stop"))
    v.bcdChanged.connect(lambda on: got.append(("bcd", on)))
    v.run_btn.click()
    assert got == ["start"]
    v.set_running(True)
    assert "Stop" in v.run_btn.text()
    v.set_coverage(909.375e6, 920.625e6, 12.5e6)
    assert "909.38-920.62 MHz" in v.cover_lbl.text()
    v.bcd_cb.setChecked(True)
    assert got[-1] == ("bcd", True) and settings.value("meters_r900_bcd") in (True, "true")
    assert MV.MetersView(tr, settings).r900_bcd()
    now = time.time()
    tr.handle(_msg("SCM", 48_211_533, 1_402_211, now - 30))
    tr.handle(_msg("SCM", 48_211_533, 1_402_215, now - 5))
    tr.handle(_msg("SCM+", 1_550_912_004, 88_120, now - 3, ert_type=0x9C, tamper="0000"))
    tr.handle(_msg("R900", 1_524_662_813, 3_211_905, now - 1, ert_type=None, leak=3))
    tr.handle({"kind": "other", "time": now, "freq_hz": 915.75e6, "duration_ms": 2.0, "level_db": -70.0})
    v.refresh({"bursts": 9, "scm": 2, "scm+": 1, "idm": 0, "r900": 1, "cpu_s_per_s": 0.12,
               "noise_floor_dbfs": -70.0, "dropped_blocks": 0})
    t = v.meter_table
    assert t.rowCount() == 3 and v.log_table.rowCount() == 4
    rows = {t.item(r, 0).text(): [t.item(r, c).text() for c in range(t.columnCount())] for r in range(3)}
    scm = rows["48211533"]
    assert scm[1].startswith("⚡ electric") and scm[2] == "SCM" and scm[3] == "1402215" and scm[4] == "+4"
    assert scm[6] == "2" and scm[8] == "912.600"
    assert rows["1524662813"][1] == "💧 water" and rows["1524662813"][9] == "leak (3)"
    assert rows["1550912004"][1] == "gas or electric (ERT 156)"
    assert "3 meters" in v.counts_lbl.text() and "R900 1" in v.counts_lbl.text()
    assert "not decodable" in v.other_lbl.text() and "<b>1</b>" in v.other_lbl.text()
    v.refresh()
    assert v.log_table.rowCount() == 4                      # no duplicates
    p = os.path.join(tmp, "m.csv")
    assert v.save_meters_csv(p) == 3
    assert open(p, encoding="utf-8").readline().startswith("meter_id,commodity")
    v.run_btn.click()
    assert got[-1] == "stop"
    v._clear()
    assert t.rowCount() == 0 and tr.snapshot()["meters"] == []
    v.close()
    app.processEvents()


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
