"""Self-tests for the ISM sensor receiver (rtl_433-style decoders; no hardware needed).

    python -m pytest -q tests/test_ism.py      or      python tests/test_ism.py

Reference checks (independent of this project's own modulator):
* CRCs: the standard "123456789" check values (CRC-8 0xF4, CRC-16/UMTS 0xFEE8,
  CRC-16/XMODEM 0x31C3);
* example codes from rtl_433's source comments: Fine Offset WH24 and WH65
  (fineoffset.c), nine Ambient Weather WH31E payloads (ambientweather_wh31e.c),
  inFactory 40- and 42-bit rows (infactory.c);
* real captures from the rtl_433_tests repository (tests/data/ism/*.cu8, 8-bit IQ,
  rate in the file name) with the values rtl_433 reports for them: Acurite 592TXR,
  Fine Offset WH24, Ambient Weather WH31E, Schrader and Toyota TPMS, Itron ERT SCM.
  The captures run at their own rate and again resampled to 2 Msps with noise and
  a 400 kHz offset, as the app sees them.
The round-trip tests then build valid messages for every protocol (ism_tx), modulate
them (ism_modulate) at +-100 kHz with noise and decode them.
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import ism as I  # noqa: E402
from hackrf_studio.decoders import ism_proto as P  # noqa: E402
from hackrf_studio.decoders import ism_tx as T  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # before any PySide6 import
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ism")
FS = 2e6


def _nib(h: str) -> str:
    return "".join(f"{int(c, 16):04b}" for c in h)


def run(x, fs, offset=0.0, threaded=False, block=None, **kw):
    rx = I.IsmReceiver(fs, offset, threaded=threaded, **kw)
    blk = int(block or fs / 30)
    for i in range(0, x.size, blk):
        rx.process(x[i:i + blk])
    rx.finish()
    ev = rx.take_events()
    st = rx.stats()
    rx.close()
    return ev, st


def noise(n, rms, rng):
    return ((rms / np.sqrt(2)) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def decoded(evs):
    return [e for e in evs if e["model"] != "Unknown"]


def check_fields(got: dict, want: dict, what=""):
    for k, v in want.items():
        assert k in got, f"{what}: {k} missing in {got}"
        if isinstance(v, float):
            assert abs(got[k] - v) <= max(0.051, abs(v) * 0.002), f"{what}: {k} {got[k]} != {v}"
        else:
            assert got[k] == v, f"{what}: {k} {got[k]!r} != {v!r}"


# --------------------------------------------------------------------------
# bit level
# --------------------------------------------------------------------------
def test_crc_and_bit_helpers():
    s = b"123456789"
    assert P.crc8(s, 0x07, 0x00) == 0xF4
    assert P.crc16(s, 0x8005, 0x0000) == 0xFEE8
    assert P.crc16(s, 0x1021, 0x0000) == 0x31C3
    bits, _ = P.manchester(T.manchester("1011001", one="01"), 0)        # rtl_433: 01 -> 1, 10 -> 0
    assert bits == "1011001"
    assert P.hex_bits("a5") == "10100101"
    assert P.to_bytes("1010010111", 2) == bytes([0b10010111])
    assert P.reflect_nibbles(bytes([0x12, 0xF8])) == bytes([0x84, 0xF1])


def test_rtl433_example_codes():
    # fineoffset.c: WH24 {196} -> id 191, 11.8 C, 78 %, 266 deg, 1.12 m/s, gust 2.24 m/s, 22.2 mm
    ev = P.decode_fineoffset_wh25([_nib("d55555555516ea125f857103270401002500008000004783" + "9")])
    assert len(ev) == 1 and ev[0]["model"] == "Fineoffset-WH24" and ev[0]["id"] == 191
    check_fields(ev[0]["fields"], {"temperature_C": 11.8, "humidity": 78, "wind_dir_deg": 266,
                                   "wind_avg_km_h": 4.0, "wind_max_km_h": 8.1, "rain_mm": 22.2, "battery_ok": 1})
    # fineoffset.c: WH65 {209} (longer preamble and postamble)
    ev = P.decode_fineoffset_wh25([_nib("5555555555516ea122833f143a0800000008001000000460a1008")[:209]])
    assert len(ev) == 1 and ev[0]["model"] == "Fineoffset-WH65B" and ev[0]["id"] == 0x50
    check_fields(ev[0]["fields"], {"temperature_C": 24.7, "humidity": 65, "wind_dir_deg": 359})
    # ambientweather_wh31e.c "Some payloads": all must pass CRC and sum
    want = [(195, 1, 6.9, 92), (53, 5, 15.9, 60), (53, 5, 15.8, 60), (201, 3, 14.2, 64), (43, 4, 13.2, 61),
            (201, 3, 14.3, 64), (68, 2, 13.1, 62), (68, 2, 13.3, 61), (195, 1, 7.0, 91)]
    pls = ["30c381d55c2acf", "3035c22f3c0fa1", "3035c22e3cfb8c", "30c9a21e400c05", "302bb2143d94f2",
           "30c9a21f40f8f2", "304492133e0e65", "304492153d075f", "30c381d65b9035"]
    for pl, (sid, ch, tc, hum) in zip(pls, want):
        ev = P.decode_wh31e([_nib("aaaaaaaaaa2dd4" + pl + "0835442c") + "0" * 16])
        assert len(ev) == 1 and ev[0]["id"] == sid and ev[0]["channel"] == ch, (pl, ev)
        check_fields(ev[0]["fields"], {"temperature_C": tc, "humidity": hum})
        # one flipped bit must fail the check
        bad = _nib("aaaaaaaaaa2dd4" + pl[:4] + f"{int(pl[4:6], 16) ^ 0x08:02x}" + pl[6:] + "0835442c")
        assert P.decode_wh31e([bad + "0" * 16]) == []
    # infactory.c: {40} 0f 30 5c e7 61 and a 42-bit NC-3982 row
    ev = P.decode_infactory([_nib("0f305ce761")] * 3)
    assert len(ev) == 1 and ev[0]["id"] == 0x0F and ev[0]["channel"] == 1
    check_fields(ev[0]["fields"], {"temperature_C": 14.78, "humidity": 76})
    ev = P.decode_infactory([_nib("741068f4210")[:42]] * 3)
    assert len(ev) == 1 and ev[0]["id"] == 0x74


# --------------------------------------------------------------------------
# real captures (rtl_433_tests)
# --------------------------------------------------------------------------
CAPTURES = [
    # file, model, id, channel, fields (as rtl_433 reports them, in this app's units)
    ("acurite_592txr_003_433.92M_250k.cu8", "Acurite-Tower", 12053, "C",
     {"temperature_C": 26.7, "humidity": 74, "battery_ok": 1}),
    ("fineoffset_wh24_g001_433.92M_250k.cu8", "Fineoffset-WH24", 191, None,
     {"temperature_C": 11.8, "humidity": 78, "wind_dir_deg": 266, "wind_avg_km_h": 4.0, "wind_max_km_h": 8.1,
      "rain_mm": 22.2, "uv": 1, "light_lux": 0.0, "battery_ok": 1}),
    ("ambientweather_wh31e_g001_915M_250k.cu8", "AmbientWeather-WH31E", 195, 1,
     {"temperature_C": 12.2, "humidity": 94, "battery_ok": 1}),
    ("schrader_gfile007_433.92M_250k.cu8", "Schrader", "03A38B2", None,
     {"pressure_kPa": 400.0, "temperature_C": 23, "flags": "03"}),
    ("toyota_tpms_0b9f6d5_idle_250k.cu8", "Toyota", "f0b9f6d5", None,
     {"pressure_kPa": 1.7, "temperature_C": 16, "status": 128}),
    ("ert_scm_g001_912.6M_2400k.cu8", "ERT-SCM", 54585868, None,
     {"consumption_data": 562456, "ert_type": 12, "physical_tamper": 3, "encoder_tamper": 0}),
]


def _load_cu8(path):
    raw = np.fromfile(path, np.uint8).astype(np.float32)
    x = ((raw[0::2] - 127.4) + 1j * (raw[1::2] - 127.4)) / 128.0
    fs = 2400e3 if "_2400k" in path else 250e3
    return x.astype(np.complex64), fs


def _check_capture(evs, name, model, sid, ch, fields):
    hits = [e for e in decoded(evs) if e["model"] == model and e["id"] == sid and e["channel"] == ch]
    assert hits, f"{name}: no {model} {sid} in {[(e['model'], e['id']) for e in evs]}"
    check_fields(hits[0]["fields"], fields, name)


def test_real_captures_native_rate():
    if not os.path.isdir(DATA):
        print("   (skipped: tests/data/ism missing)")
        return
    for name, model, sid, ch, fields in CAPTURES:
        x, fs = _load_cu8(os.path.join(DATA, name))
        # some captures end right after the transmission: add 50 ms of the capture's own noise level
        nz = float(np.sqrt(np.median(np.abs(x) ** 2) / np.log(2)))
        x = np.concatenate([x, noise(int(0.05 * fs), nz, np.random.default_rng(0))])
        evs, _ = run(x, fs)
        _check_capture(evs, name, model, sid, ch, fields)


def test_real_captures_at_2msps_with_offset():
    """The same captures as the app sees them: 2 Msps, 400 kHz off centre, wideband noise."""
    if not os.path.isdir(DATA):
        print("   (skipped: tests/data/ism missing)")
        return
    from scipy import signal as ss
    rng = np.random.default_rng(7)
    for name, model, sid, ch, fields in CAPTURES:
        x, fs = _load_cu8(os.path.join(DATA, name))
        if fs != 250e3:
            continue
        up = 8
        y = ss.resample_poly(x, up, 1).astype(np.complex64)
        nz = float(np.median(np.abs(x) ** 2) / np.log(2))       # the capture's own noise level
        y += noise(y.size, np.sqrt(nz * up * 0.25), rng)
        off = -0.2 * FS
        y *= np.exp(2j * np.pi * off * np.arange(y.size) / FS).astype(np.complex64)
        evs, _ = run(y, FS, off)
        _check_capture(evs, name + " @2M", model, sid, ch, fields)
        hit = [e for e in decoded(evs) if e["model"] == model][0]
        ref = [e for e in decoded(run(x, fs)[0]) if e["model"] == model][0]
        assert abs(hit["freq_offset_hz"] - ref["freq_offset_hz"]) < 10e3, (name, hit["freq_offset_hz"],
                                                                          ref["freq_offset_hz"])


# --------------------------------------------------------------------------
# round trips through ism_modulate
# --------------------------------------------------------------------------
ROUND_TRIPS = [
    (T.acurite_tower, {"sid": 0x1234, "channel": "A", "temp_c": -7.5, "humidity": 33},
     "Acurite-Tower", 0x1234, "A", {"temperature_C": -7.5, "humidity": 33, "battery_ok": 1}),
    (T.acurite_606, {"sid": 0x5A, "temp_c": -3.4}, "Acurite-606TX", 0x5A, 1, {"temperature_C": -3.4}),
    (T.tx141th, {"sid": 0x6B, "temp_c": 22.4, "humidity": 48}, "LaCrosse-TX141THBv2", 0x6B, 0,
     {"temperature_C": 22.4, "humidity": 48, "battery_ok": 1}),
    (T.f007th, {"sid": 0xA9, "channel": 3, "temp_f": 71.6, "humidity": 45}, "Ambientweather-F007TH", 0xA9, 3,
     {"temperature_C": 22.0, "humidity": 45}),
    (T.nexus, {"sid": 0xC7, "channel": 2, "temp_c": 18.3, "humidity": 55}, "Nexus-TH", 0xC7, 2,
     {"temperature_C": 18.3, "humidity": 55}),
    (T.prologue, {"sid": 0x4E, "temp_c": 5.6}, "Prologue-TH", 0x4E, 1, {"temperature_C": 5.6}),
    (T.infactory, {"sid": 0xBE, "temp_f": 68.0, "humidity": 45}, "inFactory-TH", 0xBE, 1,
     {"temperature_C": 20.0, "humidity": 45}),
    (T.oregon_thgr810, {"channel": 1, "dev_id": 0x9C, "temp_c": -4.3, "humidity": 62}, "Oregon-THGR810", 0x9C, 1,
     {"temperature_C": -4.3, "humidity": 62}),
    (T.fineoffset_wh24, {}, "Fineoffset-WH24", 0xBF, None,
     {"temperature_C": 11.8, "humidity": 78, "wind_dir_deg": 266, "rain_mm": 22.2}),
    (T.wh31e, {"sid": 0x35, "channel": 5, "temp_c": 15.9, "humidity": 60}, "AmbientWeather-WH31E", 0x35, 5,
     {"temperature_C": 15.9, "humidity": 60}),
    (T.breezepro, {}, "LaCrosse-BreezePro", 0x2C1F0A, None,
     {"temperature_C": 8.5, "humidity": 71, "wind_avg_km_h": 12.3, "wind_dir_deg": 225}),
    (T.schrader, {"sid": 0x03A38B2, "pressure_kpa": 240.0, "temp_c": 22}, "Schrader", "03A38B2", None,
     {"pressure_kPa": 240.0, "temperature_C": 22}),
    (T.toyota, {}, "Toyota", "f0b9f6d5", None, {"pressure_kPa": 220.6, "temperature_C": 17}),
    (T.pmv107j, {}, "PMV-107J", "079e15a0", None, {"pressure_kPa": 223.2, "temperature_C": 24}),
    (T.ford, {}, "Ford", "45bb320f", None, {"pressure_kPa": 182.7, "temperature_C": 15}),
    (T.hyundai_vdo, {}, "Hyundai-VDO", "1d2e3f40", None, {"pressure_kPa": 233.8, "temperature_C": 24}),
    (T.elantra2012, {}, "Elantra2012", "12345678", None, {"pressure_kPa": 230, "temperature_C": 21}),
    (T.gm_aftermarket, {}, "GM-Aftermarket", "0078491766", None, {"pressure_kPa": 225.5, "temperature_C": 23}),
    (T.ev1527, {"code": 0x5A3C1, "cmd": 4}, "Princeton/EV1527/PT2262", None, None, {"code": "fixed", "bits": 24}),
    (T.honeywell, {"channel": 8, "sid": 0xAA99B, "event": 0x80}, "Honeywell-Security", 0xAA99B, 8,
     {"contact_open": 1, "battery_ok": 1}),
]


def test_round_trip_every_protocol():
    rng = np.random.default_rng(1)
    for k, (fn, kw, model, sid, ch, fields) in enumerate(ROUND_TRIPS):
        pulses, mod, dev = fn(**kw)
        for off in (+100e3, -100e3):
            x = I.ism_modulate(pulses, FS, off, mod, dev or 30e3, amplitude=0.2, noise_rms=0.01, rng=rng,
                               phase=k, lead_s=0.01, tail_s=0.03)
            evs, _ = run(x, FS)
            hits = [e for e in evs if e["model"] == model]
            assert hits, f"{fn.__name__} at {off / 1e3:+.0f} kHz: {[(e['model'], e.get('bits')) for e in evs]}"
            e = hits[0]
            assert e["id"] == sid and e["channel"] == ch, (fn.__name__, e["id"], e["channel"])
            check_fields(e["fields"], fields, fn.__name__)
            assert abs(e["freq_offset_hz"] - off) < 25e3, (fn.__name__, e["freq_offset_hz"], off)
            assert e["modulation"] == mod and e["protocol"]
            assert bool(e["raw"]) == (e["kind"] != "remote")        # a remote's code is never kept
            assert -60 < e["rssi_db"] < 10 and e["snr_db"] > 10
            assert len(decoded(evs)) == 1, [(x["model"], x["id"]) for x in evs]


def test_round_trip_tuned_off_centre_plan():
    """315 MHz TPMS as the app tunes it: plan_tuning puts 315 MHz 400 kHz below the centre."""
    centre, fs, off = I.plan_tuning(315e6)
    assert (centre, fs, off) == (315.4e6, 2e6, -400e3)
    pulses, mod, dev = T.toyota()
    x = I.ism_modulate(pulses, fs, off + 12e3, mod, dev, amplitude=0.1, noise_rms=0.005,
                       rng=np.random.default_rng(3), lead_s=0.01, tail_s=0.03)
    evs, _ = run(x, fs, off)
    assert [e["model"] for e in evs] == ["Toyota"]
    assert abs(evs[0]["freq_offset_hz"] - 12e3) < 15e3


def test_back_to_back_bursts():
    """Different sensors 40 ms apart and repeated transmissions of one sensor."""
    rng = np.random.default_rng(5)
    parts = []
    want = []
    for k, (fn, kw, model, sid, ch, _f) in enumerate(ROUND_TRIPS[:12]):
        pulses, mod, dev = fn(**kw)
        off = (-1) ** k * (50e3 + 10e3 * k)
        parts.append(I.ism_modulate(pulses, FS, off, mod, dev or 30e3, amplitude=0.3, lead_s=0.04, tail_s=0.0,
                                    phase=k))
        want.append((model, sid))
    x = np.concatenate(parts + [np.zeros(int(0.05 * FS), np.complex64)])
    x += noise(x.size, 0.01, rng)
    evs, st = run(x, FS)
    got = [(e["model"], e["id"]) for e in decoded(evs)]
    assert got == want, got
    assert st["unknown"] == 0
    assert all(e["time"] <= f["time"] for e, f in zip(evs, evs[1:]))
    # the same sensor twice, 1 s apart: the second copy is a repeat within DEDUPE_S
    p, m, d = T.nexus()
    one = I.ism_modulate(p, FS, 0, m, amplitude=0.3, lead_s=0.01, tail_s=0.0)
    x = np.concatenate([one, np.zeros(int(1.0 * FS), np.complex64), one, np.zeros(int(0.05 * FS), np.complex64)])
    x += noise(x.size, 0.01, rng)
    evs, _ = run(x, FS)
    assert [e["model"] for e in evs] == ["Nexus-TH"], evs


def test_weak_signal_and_two_at_once():
    rng = np.random.default_rng(11)
    # 12 dB SNR in a 2 MHz noise bandwidth is ~ 30 dB in the burst's own bandwidth
    p, m, d = T.acurite_tower()
    x = I.ism_modulate(p, FS, 150e3, m, amplitude=0.04, lead_s=0.01, tail_s=0.03) + 0
    x += noise(x.size, 0.01, rng)
    evs, _ = run(x, FS)
    assert [e["model"] for e in decoded(evs)] == ["Acurite-Tower"]
    # two sensors overlapping in time 300 kHz apart: the stronger one at least must decode
    p1, m1, _ = T.nexus()
    p2, m2, _ = T.f007th()
    a = I.ism_modulate(p1, FS, -200e3, m1, amplitude=0.3, lead_s=0.01, tail_s=0.03)
    b = I.ism_modulate(p2, FS, 100e3, m2, amplitude=0.1, lead_s=0.02, tail_s=0.03)
    n = max(a.size, b.size)
    x = np.zeros(n, np.complex64)
    x[:a.size] += a
    x[:b.size] += b
    x += noise(n, 0.005, rng)
    evs, _ = run(x, FS)
    assert "Nexus-TH" in [e["model"] for e in decoded(evs)], [(e["model"], e.get("guess")) for e in evs]


def test_noise_only_is_silent():
    rng = np.random.default_rng(2)
    x = noise(int(3 * FS), 0.02, rng)
    x += 0.05                                       # HackRF DC spike
    x[int(FS):int(FS) + 40] += 0.3                  # a 20 us click
    evs, st = run(x, FS)
    assert evs == [] and st["decoded"] == 0 and st["unknown"] == 0, (evs, st)


def test_unknown_fallback():
    """A burst no decoder knows (a 12-bit PWM code at made-up timings) is reported like rtl_433 -A."""
    bits = "101100111000" * 1
    pulses = []
    for r in range(5):
        pulses += [(700, 300) if c == "1" else (300, 700) for c in bits]
        pulses.append((300, 10000))
    x = I.ism_modulate(pulses, FS, 70e3, "OOK", amplitude=0.3, noise_rms=0.01, rng=np.random.default_rng(4),
                       lead_s=0.01, tail_s=0.03)
    evs, st = run(x, FS)
    assert len(evs) == 1 and evs[0]["model"] == "Unknown", evs
    e = evs[0]
    assert e["modulation"] == "OOK" and e["guess"] == "PWM" and e["kind"] == "unknown"
    assert e["pulses"] == 65
    assert any(abs(w - 300) < 30 for w in e["pulse_us"]) and any(abs(w - 700) < 30 for w in e["pulse_us"])
    assert e["bits"].split()[0] == "{13}4c78", e["bits"]   # rtl_433 PWM: short = 1; + the end pulse
    assert abs(e["freq_offset_hz"] - 70e3) < 20e3
    assert st["unknown"] == 1
    # FSK too
    chips = "10" * 40 + "1100101011110000110011"
    p = T.chips_to_pulses(chips, 80.0, 0.0)
    x = I.ism_modulate(p, FS, -60e3, "FSK", 25e3, amplitude=0.3, noise_rms=0.01, rng=np.random.default_rng(6),
                       lead_s=0.01, tail_s=0.03)
    evs, _ = run(x, FS)
    assert len(evs) == 1 and evs[0]["model"] == "Unknown" and evs[0]["modulation"] == "FSK", evs
    # and nothing when unknowns are switched off
    evs, _ = run(x, FS, show_unknown=False)
    assert evs == []


def test_threaded_smoke():
    rng = np.random.default_rng(8)
    rx = I.IsmReceiver(FS, -400e3, threaded=True)
    blk = int(FS / 30)
    sent = 0
    for k in range(4):
        b = I.demo_burst(FS, k).astype(np.complex64) * 0.3
        b *= np.exp(2j * np.pi * -400e3 * np.arange(b.size) / FS).astype(np.complex64)
        x = np.concatenate([noise(int(0.1 * FS), 0.01, rng), b + noise(b.size, 0.01, rng)])
        for i in range(0, x.size, blk):
            rx.process(x[i:i + blk])
        sent += 1
    rx.gap()
    for i in range(0, int(0.2 * FS), blk):
        rx.process(noise(blk, 0.01, rng))
    t0 = time.time()
    evs = []
    while time.time() - t0 < 10 and len(evs) < sent:
        time.sleep(0.05)
        evs += rx.take_events()
    st = rx.stats()
    rx.close()
    names = [e["model"] for e in evs]
    assert names == [T.DEMO[k][0] for k in range(sent)], names
    assert st["dropped_blocks"] == 0 and st["backlog_s"] < 1.0
    for e in evs:
        for key in ("time", "model", "id", "channel", "fields", "rssi_db", "freq_offset_hz", "raw", "protocol"):
            assert key in e, key


def test_demo_bursts_decode():
    for k in range(len(T.DEMO)):
        b = I.demo_burst(FS, k) * 0.3
        x = np.concatenate([np.zeros(int(0.01 * FS), np.complex64), b, np.zeros(int(0.03 * FS), np.complex64)])
        x += noise(x.size, 0.01, np.random.default_rng(k))
        evs, _ = run(x, FS)
        assert [e["model"] for e in evs] == [T.DEMO[k][0]], (k, evs)


def test_cpu_budget():
    """<= 0.3 CPU-s per second of signal at 2 Msps, with a sensor burst every 0.6 s."""
    rng = np.random.default_rng(9)
    secs = 4.8
    x = noise(int(secs * FS), 0.01, rng)
    nb = int(secs / 0.6) - 1
    for k in range(nb):
        b = I.demo_burst(FS, k) * 0.2
        i = int((0.2 + 0.6 * k) * FS)
        x[i:i + b.size] += b[:x.size - i]
    rx = I.IsmReceiver(FS, 0, threaded=False)
    blk = int(FS / 30)
    t0 = time.process_time()
    for i in range(0, x.size, blk):
        rx.process(x[i:i + blk])
    rx.finish()
    cpu = time.process_time() - t0
    evs = rx.take_events()
    print(f"   CPU {cpu / secs:.3f} s per s of 2 Msps signal, {len(evs)} events, "
          f"receiver says {rx.stats()['cpu_s_per_s']:.3f}")
    assert cpu / secs < 0.3, cpu / secs
    assert [e["model"] for e in decoded(evs)] == [T.DEMO[k][0] for k in range(nb)]


# --------------------------------------------------------------------------
# tracker and tab
# --------------------------------------------------------------------------
def _ev(model="Nexus-TH", sid=1, ch=1, t=None, **fields):
    return {"time": t or time.time(), "model": model, "id": sid, "channel": ch, "fields": fields, "rssi_db": -20.0,
            "freq_offset_hz": 1000, "raw": "abcd", "protocol": "x", "modulation": "OOK", "kind": "weather"}


def test_sensor_tracker():
    tr = I.SensorTracker()
    tr.handle(_ev(t=100.0, temperature_C=20.0, humidity=50, battery_ok=1))
    tr.handle(_ev(t=130.0, temperature_C=21.0, humidity=51, battery_ok=1))
    tr.handle(_ev(sid=2, t=110.0, temperature_C=5.0))
    tr.handle(_ev("Schrader", "03A38B2", None, t=120.0, pressure_kPa=240.0))
    tr.handle({"time": 125.0, "model": "Unknown", "id": None, "channel": None, "fields": {}, "bits": "{12}b38"})
    s = tr.snapshot()
    assert [d["id"] for d in s["devices"]] == [1, "03A38B2", 2]
    d = s["devices"][0]
    assert d["count"] == 2 and d["first_seen"] == 100.0 and d["last_seen"] == 130.0
    assert d["fields"]["temperature_C"] == 21.0 and d["rssi_db"] == -20.0
    assert len(s["log"]) == 4 and len(s["unknown"]) == 1
    assert s["counts"] == {"events": 5, "decoded": 4, "unknown": 1}
    tr.clear()
    s = tr.snapshot()
    assert s["devices"] == [] and s["log"] == [] and s["counts"]["events"] == 0


def test_sensors_view_qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio import sensors_view as SV
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    settings = QtCore.QSettings(os.path.join(tmp, "s.ini"), QtCore.QSettings.IniFormat)
    tr = I.SensorTracker()
    v = SV.SensorsView(tr, settings)
    got = []
    v.startRequested.connect(lambda f: got.append(("start", f)))
    v.stopRequested.connect(lambda: got.append(("stop",)))
    v.band.setCurrentIndex(v.band.findText("315 MHz (TPMS, remotes)"))
    v.run_btn.click()
    assert got == [("start", 315e6)]
    v.set_running(True)
    assert not v.band.isEnabled()
    v.run_btn.click()
    assert got[-1] == ("stop",)
    v.set_running(False)
    v.band.setCurrentIndex(v.band.findText(SV.CUSTOM))
    v.custom_mhz.setValue(868.3)
    assert v.selected_frequency() == 868.3e6
    assert settings.value("sensors_band") == SV.CUSTOM
    v2 = SV.SensorsView(tr, settings)
    assert v2.selected_frequency() == 868.3e6
    # events from the decoder
    tr.handle(_ev("Acurite-Tower", 12053, "C", temperature_C=26.7, humidity=74, battery_ok=1))
    tr.handle(_ev("Fineoffset-WH24", 191, None, temperature_C=11.8, humidity=78, wind_avg_km_h=4.0,
                  wind_max_km_h=8.1, wind_dir_deg=266, rain_mm=22.2, battery_ok=0))
    tr.handle(_ev("Schrader", "03A38B2", None, pressure_kPa=240.0, temperature_C=22))
    tr.handle({"time": time.time(), "model": "Unknown", "id": None, "channel": None, "fields": {},
               "modulation": "OOK", "pulses": 65, "pulse_us": [300, 700], "gap_us": [300, 700], "guess": "PWM",
               "bits": "{12}b38", "freq_offset_hz": 70000, "rssi_db": -30.0, "duration_ms": 50.0})
    v.set_running(True)
    v.refresh({"bursts": 4, "cpu_s_per_s": 0.03, "noise_floor_dbfs": -80.0, "dropped_blocks": 0})
    assert v.dev_table.rowCount() == 3 and v.log_table.rowCount() == 3 and v.unk_table.rowCount() == 1
    texts = [v.dev_table.item(r, c).text() for r in range(3) for c in range(v.dev_table.columnCount())]
    assert "80.1 °F / 26.7 °C" in texts
    assert any("2.5 mph" in t and "gust 5.0 mph" in t for t in texts), texts
    assert any("tyre 34.8 psi" in t for t in texts)
    assert "LOW" in texts
    assert v.log_table.item(0, 1).text() == "Schrader"          # newest on top
    assert "3 devices" in v.counts_lbl.text()
    v.refresh()
    assert v.log_table.rowCount() == 3                          # no duplicates
    p1 = os.path.join(tmp, "dev.csv")
    p2 = os.path.join(tmp, "log.csv")
    assert v.save_devices_csv(p1) == 3 and v.save_log_csv(p2) == 3
    head = open(p1, encoding="utf-8").readline()
    assert head.startswith("model,id,channel") and "temperature_C" in head and "pressure_kPa" in head
    v.unknown_cb.setChecked(False)
    assert settings.value("sensors_show_unknown") in (False, "false")
    v._clear()
    assert v.dev_table.rowCount() == 0 and tr.snapshot()["devices"] == []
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
