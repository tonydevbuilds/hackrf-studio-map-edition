"""Self-tests for the decoders, scanner and band survey (no hardware needed).

    python -m pytest tests      or      python tests/test_decoders.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import catalog, dsp  # noqa: E402
from hackrf_studio.decoders import ais, aprs, morse, rds, same, tones  # noqa: E402
from hackrf_studio.decoders.afsk import afsk_modulate  # noqa: E402
from hackrf_studio.decoders.common import fm_modulate, hdlc_encode  # noqa: E402
from hackrf_studio.decoders.hub import DecoderHub, auto_decoders  # noqa: E402
from hackrf_studio.scanner import Channel, Scanner, plan_windows  # noqa: E402
from hackrf_studio.survey import SimSweep, SweepAccumulator, guess_listen, sweep_args  # noqa: E402

FS = 2e6
RNG = np.random.default_rng(11)


def collect():
    out = []
    return out, (lambda kind, line, /, **kw: out.append((kind, line, kw)))


def noise(n, level):
    return ((RNG.standard_normal(n) + 1j * RNG.standard_normal(n)) * level).astype(np.complex64)


def run_nfm(iq, decoder_cls, mode="NFM", off=10e3, **kw):
    dem = dsp.Demodulator(FS, mode, off)
    out, emit = collect()
    dec = decoder_cls(dem.if_rate if mode in ("NFM", "WFM") else dsp.AUDIO_RATE, emit, **kw)
    for k in range(0, iq.size, 40960):
        a = dem.process(iq[k:k + 40960])
        dec.process(dem.mpx if mode in ("NFM", "WFM") else a)
    return out


def test_rds_roundtrip():
    t = np.arange(int(FS * 4)) / FS
    mpx = 0.9 * np.sin(2 * np.pi * 1000 * t) * 0.5 + 0.09 * np.sin(2 * np.pi * 19e3 * t)
    mpx += 0.05 * rds.RdsModulator(rds.encode_groups(0x54A8, "TEST FM", "Hello from the test"), FS).block(t.size)
    iq = fm_modulate(mpx, FS, 75e3, 10e3) + noise(t.size, 0.01)
    out = run_nfm(iq, rds.RdsDecoder, mode="WFM")
    texts = [o[1] for o in out]
    assert "Station: TEST FM" in texts, texts
    assert any("Hello from the test" in x for x in texts), texts
    assert rds.callsign(0x54A8) == "WAAA"


def test_aprs_packet_on_nfm():
    info = "!4153.00N/08738.00W>090/036 test"
    lv = hdlc_encode(aprs.encode_ax25("N0CALL-9", "APRS", ["WIDE1-1"], info), preamble_flags=25)
    audio = afsk_modulate(lv, 48_000.0, 1200.0, 1200.0, 2200.0)
    a = np.interp(np.arange(int(audio.size / 48e3 * FS)) / FS, np.arange(audio.size) / 48e3, audio)
    iq = fm_modulate(np.concatenate((np.zeros(int(FS * 0.2)), a, np.zeros(int(FS * 0.3)))), FS, 3e3, 10e3)
    iq = iq + noise(iq.size, 0.02)
    out = run_nfm(iq, aprs.AprsDecoder)
    assert out, "no APRS packet"
    pkt = out[0][2]["packet"]
    assert pkt["src"] == "N0CALL-9" and abs(pkt["aprs"]["lat"] - 41.8833) < 1e-3, pkt
    assert abs(pkt["aprs"]["lon"] + 87.6333) < 1e-3


def test_aprs_parsers():
    p = aprs.parse_aprs("N0CALL", "APRS", "!/5L!!<*e7>7P[")       # compressed example from the spec
    assert abs(p["lat"] - 49.5) < 0.01 and abs(p["lon"] + 72.75) < 0.01, p
    m = aprs.parse_aprs("N0CALL", "APRS", ":KB1ABC   :hello there{1")
    assert m["type"] == "message" and m["to"] == "KB1ABC", m


def test_same_header():
    hdr = "ZCZC-WXR-TOR-017031+0030-3541800-KLOT/NWS-"
    bits = same.encode_header(hdr)
    audio = np.concatenate([afsk_modulate(bits, 48e3, 520.83, 2083.3, 1562.5)] * 3)
    a = np.interp(np.arange(int(audio.size / 48e3 * FS)) / FS, np.arange(audio.size) / 48e3, audio)
    iq = fm_modulate(np.concatenate((np.zeros(int(FS * 0.2)), a, np.zeros(int(FS * 0.5)))), FS, 3e3, 10e3)
    out = run_nfm(iq + noise(iq.size, 0.01), same.SameDecoder)
    alerts = [o[1] for o in out if o[1].startswith("ALERT")]
    assert alerts and "Tornado Warning" in alerts[0], out


def test_ctcss_and_dcs():
    t = np.arange(int(FS * 3)) / FS
    base = 0.6 * np.sin(2 * np.pi * 800 * t)
    iq = fm_modulate(base + 0.15 * np.sin(2 * np.pi * 100.0 * t), FS, 2.5e3, 10e3)
    out = run_nfm(iq + noise(t.size, 0.01), tones.ToneDecoder)
    assert any("CTCSS 100.0" in o[1] for o in out), out
    lv = np.array(tones.dcs_levels(0o23, 30), float) * 2 - 1
    sig = np.repeat(lv, int(FS / 134.4))[:t.size]
    sig = np.concatenate((sig, np.zeros(t.size - sig.size)))
    iq = fm_modulate(base + 0.15 * sig, FS, 2.5e3, 10e3)
    out = run_nfm(iq + noise(t.size, 0.01), tones.ToneDecoder)
    assert any("DCS 023" in o[1] for o in out), out


def test_dtmf():
    out, emit = collect()
    d = tones.DtmfDecoder(48_000.0, emit)
    audio = np.concatenate((tones.dtmf_tones("5551234#", 48_000.0), np.zeros(96_000)))
    for k in range(0, audio.size, 960):
        d.process(audio[k:k + 960])
    assert out and out[-1][2]["digits"] == "5551234#", out


def _cw_iq(text, wpm, mode="CW"):
    dot = 1.2 / wpm
    env = []
    for word in text.split():
        for ch in word:
            for s in morse.ENCODE[ch]:
                env += [1] * int(1000 * (dot if s == "." else 3 * dot)) + [0] * int(1000 * dot)
            env += [0] * int(2000 * dot)
        env += [0] * int(4000 * dot)
    env = np.repeat(np.array(env, float), int(FS / 1000))
    env = np.concatenate((np.zeros(int(FS * 0.5)), env, np.zeros(int(FS * 3))))
    t = np.arange(env.size) / FS
    if mode == "CW":
        x = 0.01 * env * np.exp(2j * np.pi * 15e3 * t)
    else:  # AM carrier with a keyed 1020 Hz tone (VOR/ILS idents)
        x = 0.01 * (1 + 0.5 * env * np.sin(2 * np.pi * 1020 * t)) * np.exp(2j * np.pi * 15e3 * t)
    return (x + noise(env.size, 0.01)).astype(np.complex64)


def test_morse_speeds():
    for wpm, mode in ((10, "CW"), (25, "CW"), (12, "AM")):
        iq = _cw_iq("CQ CQ DE W1AW K", wpm, mode)
        dem = dsp.Demodulator(FS, mode, 15e3)
        out, emit = collect()
        m = morse.MorseDecoder(48_000.0, emit, tone=dsp.CW_PITCH if mode == "CW" else None)
        for k in range(0, iq.size, 40960):
            m.process(dem.process(iq[k:k + 40960]), dem.audio_gain)
        assert out and out[-1][2]["decoded"] == "CQ CQ DE W1AW K", (wpm, mode, out)


def test_morse_quiet_on_noise():
    out, emit = collect()
    m = morse.MorseDecoder(48_000.0, emit)
    a = RNG.standard_normal(48_000 * 8) * 0.1
    for k in range(0, a.size, 960):
        m.process(a[k:k + 960])
    assert not out, out


def test_ais_roundtrip_with_frequency_error():
    msgs = [ais.encode_position(366123456, 41.9, -87.6, 12.3, 45.0, heading=44),
            ais.encode_static(366123456, "TEST VESSEL", "WDA1234", 70, "CHICAGO"),
            ais.encode_position(338765432, 41.95, -87.55, 3.1, 270.0, msg_type=18)]
    n = int(FS * 0.5)
    x = noise(n, 0.05)
    for k, p in enumerate(msgs):
        f = ais.CHANNELS["A" if k % 2 == 0 else "B"] - ais.AIS_CENTER + 2500.0   # 15 ppm error
        b = ais.gmsk_modulate(p, FS, f) * 0.1
        s = int(FS * (0.05 + 0.15 * k))
        x[s:s + b.size] += b
    tracker = ais.AisTracker()
    rx = ais.AisReceiver(tracker)
    for k in range(0, n, 65536):
        rx.process(x[k:k + 65536], FS, ais.AIS_CENTER)
    ships = {s["mmsi"]: s for s in tracker.snapshot()}
    assert set(ships) == {"366123456", "338765432"}, ships
    s = ships["366123456"]
    assert s["name"] == "TEST VESSEL" and s["flag"] == "USA" and s["type"] == "Cargo", s
    assert abs(s["lat"] - 41.9) < 1e-4 and abs(s["speed"] - 12.3) < 0.05 and s["course"] == 45.0, s


def test_hub_routes_decoders():
    assert auto_decoders("WFM") == {"RDS"}
    assert auto_decoders("NFM", "APRS") == {"TONES", "DTMF", "APRS"}
    assert auto_decoders("WFM", "APRS") == {"RDS"}
    hub = DecoderHub()
    hub.set_enabled({"TONES"})
    t = np.arange(int(FS * 2.5)) / FS
    iq = fm_modulate(0.6 * np.sin(2 * np.pi * 800 * t) + 0.15 * np.sin(2 * np.pi * 67.0 * t), FS, 2.5e3, 10e3)
    dem = dsp.Demodulator(FS, "NFM", 10e3)
    for k in range(0, iq.size, 40960):
        hub.process(dem, dem.process(iq[k:k + 40960]))
    ev = hub.take_events()
    assert any("CTCSS 67.0" in e[2] for e in ev), ev
    assert "CTCSS 67.0" in hub.state.get("tone", "")


def test_scanner_finds_busy_channel():
    chans = [Channel(146.52e6, "NFM", 12.5e3, "Simplex"), Channel(146.55e6, "NFM", 12.5e3, "Quiet"),
             Channel(162.55e6, "NFM", 12.5e3, "Far away")]
    wins = plan_windows(chans, FS)
    assert len(wins) == 2 and sum(len(w.channels) for w in wins) == 3

    class Src:
        sample_rate, center_freq = FS, 146e6

        def set_center_freq(self, hz):
            self.center_freq = hz

    class Eng:
        listen_freq, mode, bandwidth = 0.0, "NFM", 12.5e3

        def _retune_demod(self):
            pass

        def _new_demod(self):
            pass

    src, eng = Src(), Eng()
    sc = Scanner(chans, "test", threshold_db=10)
    t = np.arange(81920) / FS
    for _ in range(12):
        x = noise(t.size, 0.001)
        off = 146.52e6 - src.center_freq
        if abs(off) < FS / 2:
            x = x + (0.05 * np.exp(2j * np.pi * off * t)).astype(np.complex64)
        sc.step(eng, src, x)
        if sc.state == "listening":
            break
    assert sc.state == "listening" and sc.current.name == "Simplex", sc.status()
    assert eng.listen_freq == 146.52e6 and sc.hits[0]["name"] == "Simplex"


def test_survey_accumulator_and_args():
    acc = SweepAccumulator(80e6, 120e6, 250e3)
    sim = SimSweep(80, 120, 250_000)
    while acc.sweeps < 2:
        for ln in sim.lines(20):
            acc.feed_line(ln)
    peaks = acc.peaks(10)
    assert peaks and abs(peaks[0]["freq"] - 100.1e6) < 300e3 and peaks[0]["band"] == "FM broadcast", peaks[:3]
    args = sweep_args(1, 6000, 250_000, 33, 21, False, True)
    assert "-p" not in args and args[:2] == ["-f", "1:6000"] and "-1" in args, args
    assert guess_listen(100.125e6) == (100.1e6, "WFM")


def test_frequency_list():
    groups = catalog.load_builtin()
    allp = [p for _n, _t, items in groups for p in items]
    assert len(allp) >= 500, len(allp)
    for p in allp:
        assert p.mode in catalog.MODE_TEXT, p
        assert 1e6 <= p.freq <= 6e9, p
        if p.is_range:
            assert p.to > p.freq and len(p.channels()) >= 2, p
        if p.mode in dsp.MODES and p.dec:
            assert p.dec in catalog.DECODER_TEXT, p
    near = catalog.find_nearest(allp, 162.552e6, 5e3)
    assert near is not None and "NOAA" in near.name, near


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
