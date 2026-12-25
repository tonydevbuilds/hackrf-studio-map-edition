"""Self-tests that need no hardware:  python -m pytest tests  (or  python tests/test_core.py)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import adsb, dsp  # noqa: E402
from hackrf_studio.recorder import IQRecorder  # noqa: E402
from hackrf_studio.sources import FileSource, SimulatedSource, inspect_file  # noqa: E402


def dominant_hz(audio, rate=dsp.AUDIO_RATE):
    a = audio[len(audio) // 4:]
    spec = np.abs(np.fft.rfft(a * np.hanning(a.size)))
    spec[:5] = 0
    return np.argmax(spec) * rate / a.size


def run_demod(fs, center, listen, mode, secs=1.0, chunk=40960):
    src = SimulatedSource(fs, center)
    src._t_next = None
    src.start()
    src._t_next = -1e18  # disable real-time pacing for the test
    d = dsp.Demodulator(fs, mode, listen - center)
    out = []
    for _ in range(int(fs * secs / chunk)):
        src._t_next = -1e18
        out.append(d.process(src.read(chunk)))
    return np.concatenate(out)


def test_fir_decimator_matches_reference():
    rng = np.random.default_rng(1)
    h = dsp.lowpass_taps(0.05, 0.03)
    x = (rng.standard_normal(10007) + 1j * rng.standard_normal(10007)).astype(np.complex64)
    for D in (1, 3, 8):
        ref = np.convolve(x, h)[: x.size][::D]
        f = dsp.FirDecimator(h, D)
        parts, i = [], 0
        for n in (1, 5, 999, 37, 4000, 2000, 2965):
            parts.append(f.process(x[i:i + n]))
            i += n
        y = np.concatenate(parts)
        assert np.max(np.abs(y - ref[: y.size])) < 1e-5


def test_am_tone():
    audio = run_demod(2.4e6, 100.0e6, 100.6e6, "AM")
    assert abs(dominant_hz(audio) - 1000) < 20


def test_nfm_tone():
    audio = run_demod(2.4e6, 100.0e6, 99.7e6, "NFM", secs=1.5)
    assert abs(dominant_hz(audio) - 600) < 20


def test_wfm_audio_present():
    audio = run_demod(2.4e6, 100.0e6, 100.1e6, "WFM")
    f = dominant_hz(audio)
    assert min(abs(f - n) for n in (440.0, 554.4, 659.3, 880.0)) < 20
    assert 0.05 < np.std(audio) < 1.0


def test_adsb_known_vectors():
    t = adsb.AdsbTracker()
    t.handle(bytes.fromhex("8D4840D6202CC371C32CE0576098"), 0)
    t.handle(bytes.fromhex("8D40621D58C382D690C8AC2863A7"), 1)   # odd/even pair
    t.handle(bytes.fromhex("8D40621D58C386435CC412692AD6"), 2)
    t.handle(bytes.fromhex("8D485020994409940838175B284F"), 2)
    s = {a["icao"]: a for a in t.snapshot(now=3)}
    assert s["4840D6"]["callsign"] == "KLM1023"
    assert abs(s["40621D"]["lat"] - 52.26578) < 1e-3 and abs(s["40621D"]["lon"] - 3.93891) < 1e-3
    assert s["40621D"]["altitude"] == 38000
    assert s["485020"]["speed"] == 159 and s["485020"]["vrate"] == -832


def test_adsb_demod_roundtrip():
    icao = 0xABC123
    msgs = [adsb.encode_ident(icao, "TEST123"),
            adsb.encode_position(icao, 41.9786, -87.9048, 12350, False),
            adsb.encode_position(icao, 41.9790, -87.9040, 12375, True),
            adsb.encode_velocity(icao, 250, 135, -1216)]
    fs = 4e6
    rng = np.random.default_rng(0)
    iq = ((rng.standard_normal(800_000) + 1j * rng.standard_normal(800_000)) * 0.01).astype(np.complex64)
    for i, m in enumerate(msgs * 5):
        env = adsb.modulate(m, fs)
        s = 5000 + i * 30000
        iq[s:s + env.size] += 0.2 * env * np.exp(1j * rng.uniform(0, 6.28))
    iq += 0.05  # HackRF-style DC offset
    t = adsb.AdsbTracker()
    r = adsb.AdsbReceiver(t)
    for k in range(0, iq.size, 12345):
        r.process(iq[k:k + 12345], fs, 1090e6)
    assert r.demod.messages == 20
    a = t.snapshot()[0]
    assert a["callsign"] == "TEST123" and a["altitude"] == 12375
    assert abs(a["lat"] - 41.979) < 1e-3 and abs(a["lon"] + 87.904) < 1e-3
    assert a["speed"] == 250 and a["track"] == 135


def test_record_and_playback_roundtrip():
    fs = 2e6
    rng = np.random.default_rng(2)
    iq = ((rng.standard_normal(50_000) + 1j * rng.standard_normal(50_000)) * 0.2).astype(np.complex64)
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "cap")
        rec = IQRecorder(base, fs, 433.92e6, "ci8")
        rec.push(iq[:20_000])
        rec.push(iq[20_000:])
        rec.close()
        info = inspect_file(base + ".sigmf-meta")
        assert info.sample_rate == fs and info.center_freq == 433.92e6 and info.dtype == "ci8"
        src = FileSource(info, loop=False)
        src.start()
        src._t_next = -1e18
        back = src.read(50_000)
        del src
        assert np.max(np.abs(back - iq)) < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
