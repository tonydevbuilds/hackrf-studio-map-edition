"""Self-tests for the v0.7 tools: camera finder, recording replay, scrub-back history
and the signal identifier (no hardware needed).

    python tests/test_v07tools.py        or        python -m pytest -q tests/test_v07tools.py
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # before any PySide6 import

from hackrf_studio import sigid  # noqa: E402

RNG = np.random.default_rng(1234)


# ---------------------------------------------------------------------------
# synthetic signals
# ---------------------------------------------------------------------------
def noise(n, db=-60.0, rng=RNG):
    a = 10 ** (db / 20) / np.sqrt(2)
    return (a * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def tone(n, fs, f, amp=0.3):
    return (amp * np.exp(2j * np.pi * f / fs * np.arange(n))).astype(np.complex64)


def fm(msg, fs, dev, f0=0.0, amp=0.3):
    ph = 2 * np.pi * np.cumsum(f0 + dev * msg) / fs
    return (amp * np.exp(1j * ph)).astype(np.complex64)


def symbols_to_rect(sym, sps):
    return np.repeat(sym, sps)


def gauss_filter(x, sps, bt=0.5):
    t = np.arange(-2 * sps, 2 * sps + 1) / sps
    s = np.sqrt(np.log(2)) / (2 * np.pi * bt)
    h = np.exp(-t ** 2 / (2 * s ** 2))
    return np.convolve(x, h / h.sum(), mode="same")


def fsk(nsym, fs, baud, dev, levels=2, f0=0.0, rng=RNG, bt=None):
    sps = int(round(fs / baud))
    if levels == 2:
        s = rng.integers(0, 2, nsym) * 2 - 1.0
    else:
        s = rng.choice([-3.0, -1.0, 1.0, 3.0], nsym) / 3.0
    m = symbols_to_rect(s, sps)
    if bt:
        m = gauss_filter(m, sps, bt)
    return fm(m, fs, dev, f0)


def psk(nsym, fs, baud, order=2, f0=0.0, rng=RNG, amp=0.3):
    sps = int(round(fs / baud))
    s = np.exp(1j * (2 * np.pi * rng.integers(0, order, nsym) / order + (np.pi / 4 if order == 4 else 0)))
    up = np.zeros(nsym * sps, complex)
    up[::sps] = s
    # root-raised-cosine-ish: a raised cosine pulse spanning +-4 symbols
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    beta = 0.35
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.sinc(t) * np.cos(np.pi * beta * t) / (1 - (2 * beta * t) ** 2)
    h[~np.isfinite(h)] = np.pi / 4 * np.sinc(1 / (2 * beta))
    y = np.convolve(up, h, mode="same")
    y *= np.exp(2j * np.pi * f0 / fs * np.arange(y.size))
    return (amp * y / np.sqrt(np.mean(np.abs(y) ** 2))).astype(np.complex64)


def ofdm(nsym, fs, nfft=64, cp=16, used=52, rng=RNG, amp=0.3):
    out = []
    k = np.r_[1:used // 2 + 1, nfft - used // 2:nfft]
    for _ in range(nsym):
        X = np.zeros(nfft, complex)
        X[k] = (rng.integers(0, 2, k.size) * 2 - 1 + 1j * (rng.integers(0, 2, k.size) * 2 - 1)) / np.sqrt(2)
        s = np.fft.ifft(X)
        out.append(np.concatenate((s[-cp:], s)))
    y = np.concatenate(out)
    return (amp * y / np.sqrt(np.mean(np.abs(y) ** 2))).astype(np.complex64)


def ook(bits, fs, baud, f0=0.0, amp=0.3):
    sps = int(round(fs / baud))
    env = np.repeat(np.asarray(bits, float), sps)
    return (amp * env * np.exp(2j * np.pi * f0 / fs * np.arange(env.size))).astype(np.complex64)


def pwm_burst(fs, f0=0.0, n_bits=40, short_us=250, long_us=750, gap_us=500, rng=RNG, amp=0.3):
    parts = []
    for b in rng.integers(0, 2, n_bits):
        parts.append(np.ones(int(fs * (long_us if b else short_us) * 1e-6)))
        parts.append(np.zeros(int(fs * gap_us * 1e-6)))
    env = np.concatenate(parts)
    return (amp * env * np.exp(2j * np.pi * f0 / fs * np.arange(env.size))).astype(np.complex64)


def am(msg, fs, m=0.6, f0=0.0, amp=0.3):
    return (amp * (1 + m * msg) * np.exp(2j * np.pi * f0 / fs * np.arange(msg.size))).astype(np.complex64)


def voice_like(n, fs, rng=RNG):
    """Band-limited random 'speech' (300-3000 Hz) normalised to +-1."""
    w = rng.standard_normal(n)
    from scipy import signal
    sos = signal.butter(4, [300, 3000], btype="band", fs=fs, output="sos")
    v = signal.sosfilt(sos, w)
    return v / np.max(np.abs(v))


def lora_chirps(fs, sf=8, bw=125e3, n=12, rng=RNG, amp=0.3):
    from hackrf_studio.decoders import lora
    sy = rng.integers(0, 2 ** sf, n).tolist()
    return (amp * lora.modulate_symbols(sy, fs, sf, bw)).astype(np.complex64)


# ---------------------------------------------------------------------------
# signal identifier
# ---------------------------------------------------------------------------
def _ident(x, fs, center=0.0, freq=None, **kw):
    r = sigid.identify(x, fs, center, freq, **kw)
    return r


def test_sigid_classes():
    fs = 1e6
    n = 1 << 18
    cases = []
    cases.append(("Carrier", tone(n, fs, 50e3) + noise(n)))
    msg = np.sin(2 * np.pi * 1000 * np.arange(n) / fs)
    cases.append(("AM", am(voice_like(n, fs), fs, 0.7, 50e3) + noise(n)))
    cases.append(("NFM", fm(voice_like(n, fs), fs, 3e3, 50e3) + noise(n)))
    cases.append(("2-FSK", fsk(n // 104 + 1, fs, 9600, 4.8e3, 2, 50e3)[:n] + noise(n)))
    cases.append(("4-FSK", fsk(n // 208 + 1, fs, 4800, 1.8e3, 4, 50e3)[:n] + noise(n)))
    cases.append(("PSK", psk(n // 20 + 1, fs, 50e3, 2, 100e3)[:n] + noise(n)))
    cases.append(("PSK", psk(n // 20 + 1, fs, 50e3, 4, 100e3)[:n] + noise(n)))
    bits = RNG.integers(0, 2, 400)
    x = np.zeros(n, np.complex64)
    b = ook(np.r_[1, 0, 1, 0, bits], fs, 2000, 50e3)
    x[50000:50000 + b.size] = b[:n - 50000]
    cases.append(("OOK", x + noise(n)))
    cases.append(("Noise-like", noise(n, -60) + 0.05 * noise(n, 0)))
    del msg
    out = []
    for want, x in cases:
        r = _ident(x, fs)
        out.append((want, r["modulation"], r["detail"], r["bandwidth_hz"], r["baud"], r["features"]))
    for o in out:
        print("  ", o[:5])
    for want, got, *_ in out:
        assert want == got, (want, got)



def _names(r, k=3):
    return [c["name"] for c in r["candidates"][:k]]


def test_sigid_known_signals():
    """The app's own test modulators (independent code paths) through the identifier:
    modulation class, symbol rate and the ranked guess with frequency cross-check."""
    from hackrf_studio import adsb
    from hackrf_studio.decoders import acars, ais, p25, sonde
    fs = 2e6
    x = p25.p25_modulate(p25.example_frames(0) * 3, fs, 100e3)
    r = sigid.identify(x + noise(x.size), fs, 851e6, 851.1e6)
    assert r["modulation"] == "4-FSK" and r["baud"] == 4800, sigid.summary_line(r)
    assert _names(r)[0].startswith("P25"), _names(r)
    assert abs(r["freq"] - 851.1e6) < 1e3

    x = ais.gmsk_modulate(bytes(range(21)), fs, 100e3)
    x = np.concatenate([noise(5000), x, noise(5000)])
    r = sigid.identify(x + noise(x.size), fs, 161.875e6, 161.975e6)
    assert r["modulation"] == "2-FSK" and r["baud"] == 9600 and r["bursty"], sigid.summary_line(r)
    assert _names(r)[0] == "AIS (ships)", _names(r)

    x = sonde.simulate_rs41(fs, 1.0, 100e3)
    r = sigid.identify(x, fs, 403e6, 403.1e6)
    assert r["modulation"] == "2-FSK", sigid.summary_line(r)
    assert "Radiosonde (RS41 / LMS6)" in _names(r, 2), _names(r)

    m = adsb.modulate(adsb.encode_ident(0xABCDEF, "TEST1234"), 4e6)
    x = np.zeros(400000, np.complex64)
    for k in range(5):
        x[20000 + k * 70000:20000 + k * 70000 + m.size] = 0.3 * m
    r = sigid.identify(x + noise(x.size), 4e6, 1090e6, 1090e6)
    assert r["modulation"] == "OOK" and r["bursty"], sigid.summary_line(r)
    assert _names(r)[0] == "ADS-B / Mode S", _names(r)

    x = acars.acars_modulate(acars.example_messages()[:2], fs, 100e3)
    r = sigid.identify(x + noise(x.size), fs, 131.45e6, 131.55e6)
    assert r["modulation"] == "AM", sigid.summary_line(r)
    assert any("ACARS" in n for n in _names(r, 3)), _names(r)

    fs = 2.4e6
    n = 1 << 19
    audio = voice_like(n, fs)
    r = sigid.identify(fm(audio, fs, 60e3, 300e3) + noise(n), fs, 100e6, 100.3e6)
    assert r["modulation"] == "FM" and _names(r)[0] == "Broadcast FM radio", sigid.summary_line(r)

    fs = 20e6
    x = ofdm(n // 80 + 1, fs)[:n]
    r = sigid.identify(x + noise(n), fs, 2437e6)
    assert r["modulation"] == "OFDM" and r["features"]["cp_lag"] == 64, sigid.summary_line(r)
    assert "Wi-Fi (OFDM)" in _names(r, 3)

    fs = 1e6
    x = np.concatenate([noise(20000), lora_chirps(fs, 8, 125e3, 20)])
    r = sigid.identify(x + noise(x.size), fs, 915e6)
    assert r["modulation"] == "LoRa chirp" and r["features"]["lora_sf"] == 8, sigid.summary_line(r)
    assert _names(r)[0].startswith("LoRa")

    fs = 2e6
    x = np.concatenate([noise(50000), pwm_burst(fs, 100e3), noise(50000), pwm_burst(fs, 100e3)])
    r = sigid.identify(x + noise(x.size), fs, 433.82e6, 433.92e6)
    assert r["modulation"] == "OOK" and r["bursty"], sigid.summary_line(r)
    assert _names(r)[0].startswith("ISM sensor"), _names(r)
    # nothing there
    r = sigid.identify(noise(1 << 16), fs, 433.82e6, 433.92e6)
    assert r["candidates"][0]["name"] == "Nothing / noise"
    # never more than the shape: no payload fields in the result
    assert not ({"bits", "payload", "data", "text"} & set(r))



# ---------------------------------------------------------------------------
# scrub-back
# ---------------------------------------------------------------------------
def test_scrub_rows_and_trim():
    from hackrf_studio import scrubback as S
    b = S.ScrubBuffer(minutes=1.0, iq_seconds=0)
    t0 = 1000.0
    for i in range(2400):                         # 80 s at 30 rows/s, retune half way
        row = np.full(256, -100.0, np.float32)
        row[100 + (i // 300)] = -30.0
        b.push(row, 100e6 if i < 1200 else 101e6, 2e6, t0 + i / 30)
    lo, hi = b.time_range()
    assert abs(hi - (t0 + 2399 / 30)) < 1e-6 and hi - lo <= 60.0 + 1e-6
    rows = b.rows_between(hi - 1.0, hi)
    assert 29 <= len(rows) <= 31 and rows[-1][1] == 101e6
    assert abs(rows[-1][3][100 + 7] - (-30.0)) < 0.7 and abs(rows[-1][3][5] + 100) < 0.7   # 0.6 dB steps
    img, (flo, fhi) = b.render(hi, 60.0, 120, 400)
    assert img.shape == (120, 400) and flo == 99e6 and fhi == 102e6   # both tunings in the window
    assert img[0, :].max() > 150 and img[0, :133].max() == 0           # newest row: 101 MHz tuning only
    # several rows at once (2-D push)
    b2 = S.ScrubBuffer()
    b2.push(np.full((5, 64), -80.0), 1e6, 1e6, 50.0, dt=0.1)
    assert [round(r[0], 1) for r in b2.rows_between(0, 100)] == [49.6, 49.7, 49.8, 49.9, 50.0]


def test_scrub_iq_ring_and_sigmf():
    from hackrf_studio import scrubback as S
    from hackrf_studio import sources
    fs = 1e6
    b = S.ScrubBuffer(minutes=1, iq_seconds=2.0, iq_max_mb=64)
    t0 = 5000.0
    blk = 20000
    for k in range(150):                           # 3 s of IQ: a tone at +100 kHz from 1.0 s to 1.5 s
        n0 = k * blk
        x = noise(blk, -50)
        if 1.0 <= n0 / fs < 1.5:
            x = x + tone(blk, fs, 100e3, 0.5) * np.exp(2j * np.pi * 100e3 * n0 / fs).astype(np.complex64)
        b.push_iq(x, 433.9e6, fs, t0 + n0 / fs)
    lo, hi = b.iq_range()
    assert abs(hi - (t0 + 3.0)) < 1e-6 and abs((hi - lo) - 2.0) < 0.03     # only the last 2 s kept
    assert b.iq_bytes <= 2.1 * fs * 2
    assert b.extract_iq(t0, t0 + 0.5) is None                               # older than the ring
    iq, c, f2, ts = b.extract_iq(t0 + 1.1, t0 + 1.4)
    assert c == 433.9e6 and f2 == fs and abs(ts - (t0 + 1.1)) < 2e-6 and abs(iq.size - 300000) <= 2
    # a 50 kHz slice around the tone: mixed to 0 Hz and decimated
    iq, c, f2, ts = b.extract_iq(t0 + 1.1, t0 + 1.4, 434.0e6 - 25e3, 434.0e6 + 25e3)
    assert c == 434.0e6 and f2 == fs / 16
    spec = np.abs(np.fft.fftshift(np.fft.fft(iq[1000:5096])))
    assert abs(np.argmax(spec) - 2048) <= 2                                 # tone now at DC
    tmp = tempfile.mkdtemp()
    info = b.save_sigmf(os.path.join(tmp, "slice"), t0 + 1.1, t0 + 1.4, 434.0e6 - 25e3, 434.0e6 + 25e3)
    meta = json.load(open(info["meta"]))
    assert meta["global"]["core:sample_rate"] == fs / 16 and meta["captures"][0]["core:frequency"] == 434.0e6
    fi = sources.inspect_file(info["data"])                                 # the app can play it back
    assert fi.dtype == "ci8" and fi.sample_rate == fs / 16
    assert os.path.getsize(info["data"]) == 2 * info["samples"]
    # RAM cap: 20 Msps would need 1.2 GB for 30 s; capped at 64 MB -> ~1.6 s
    assert abs(S.ScrubBuffer(iq_max_mb=64).iq_seconds_possible(20e6) - 64 * 2 ** 20 / 40e6) < 1e-9
    # engine tap passes blocks on to the receiver it wraps

    class Inner:
        n = 0

        def process(self, iq):
            Inner.n += iq.size

        def gap(self):
            pass

        def take_frames(self):
            return ["x"]

    class Src:
        center_freq, sample_rate = 100e6, 2e6

    class Eng:
        source = Src()
    b3 = S.ScrubBuffer(iq_seconds=1)
    tap = S.EngineTap(b3, Eng(), Inner())
    tap.process(noise(4000))
    tap.gap()
    assert Inner.n == 4000 and tap.take_frames() == ["x"] and b3.iq_range() is not None


def test_scrub_view_qt():
    from PySide6 import QtWidgets
    from hackrf_studio import scrubback as S
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    b = S.ScrubBuffer(minutes=2, iq_seconds=5)
    now = time.time()
    fs = 2e6
    for i in range(90):
        row = np.full(512, -95.0, np.float32)
        row[300:310] = -40.0
        b.push(row, 433.92e6, fs, now - 3 + i / 30)
    x = noise(int(fs * 3), -60) + ook(np.tile([1, 0, 1, 1, 0, 0, 1, 0], 800), fs, 2000, 200e3)[:int(fs * 3)]
    b.push_iq(x, 433.92e6, fs, now - 3)
    tmp = tempfile.mkdtemp()
    v = S.ScrubBackView(b, None, folder=tmp)
    v.resize(800, 400)
    v.show()
    app.processEvents()
    v.refresh()
    assert v.pic.img is not None and "MHz" in v.axis.text()
    v.live.setChecked(False)
    v.slider.setValue(500)
    app.processEvents()
    v.set_pick(now - 1.5, 433.92e6 + 200e3)
    assert v.btn_save.isEnabled()
    v.dur.setValue(1.0)
    v.bw.setValue(100.0)
    got = []
    v.saved.connect(got.append)
    path = v.save_pick()
    assert path and os.path.exists(path) and got == [path]
    res = v.identify_pick()
    assert res["modulation"] == "OOK", res["modulation"]
    v._on_click(0.5, 0.5)
    v.close()



# ---------------------------------------------------------------------------
# replay ("Decode a recording")
# ---------------------------------------------------------------------------
def _write(tmp, name, iq, center, fs):
    from hackrf_studio import scrubback as S
    return S.write_sigmf(os.path.join(tmp, name), iq, center, fs, 1.7e9, "test")["meta"]


def _adsb_recording(fs=4e6, seconds=0.5):
    from hackrf_studio import adsb
    n = int(fs * seconds)
    x = noise(n, -40)
    msgs = [adsb.encode_ident(0xA1B2C3, "TEST123"),
            adsb.encode_position(0xA1B2C3, 41.9, -87.6, 35000, False),
            adsb.encode_position(0xA1B2C3, 41.9, -87.6, 35000, True)]
    for k, m in enumerate(msgs * 3):
        env = adsb.modulate(m, fs)
        i = int((0.02 + 0.05 * k) * fs)
        x[i:i + env.size] += (0.5 * env).astype(np.complex64)
    return x


def test_replay_core_and_raw_cs8():
    from hackrf_studio import adsb, replay as R
    tmp = tempfile.mkdtemp()
    fs = 4e6
    x = _adsb_recording(fs)
    meta = _write(tmp, "iq_adsb_1090.0000MHz", x, 1090e6, fs)
    rec = R.open_recording(meta)
    assert rec.fs == fs and rec.center == 1090e6 and rec.dtype == "ci8" and abs(rec.seconds - 0.5) < 1e-6
    assert rec.start_time == 1.7e9

    def make(fs_, c):
        return R._AdsbAdapter(fs_, c)
    prog = []
    ev = R.replay(meta, make, progress=prog.append)
    assert len(ev) >= 8, len(ev)                          # 9 messages sent
    assert all(e["icao"] == "A1B2C3" for e in ev)
    assert any(e.get("callsign") == "TEST123" for e in ev) and any(e.get("lat") for e in ev)
    ts = [e["rec_time_s"] for e in ev]
    assert ts == sorted(ts) and 0.0 < ts[0] <= 0.1 and abs(ev[0]["time"] - (1.7e9 + ts[0])) < 1e-6
    assert prog and prog[-1] == 1.0
    # the same samples as a raw hackrf_transfer file: rate and centre from the name
    raw = os.path.join(tmp, "capture_1090MHz_4Msps.cs8")
    np.clip(np.rint(x.view(np.float32) * 128), -128, 127).astype(np.int8).tofile(raw)
    rec2 = R.open_recording(raw)
    assert rec2.fs == 4e6 and rec2.center == 1090e6 and rec2.dtype == "ci8"
    assert len(R.replay(rec2, make)) == len(ev)
    try:
        R.open_recording(os.path.join(tmp, "x.cs8") if not open(os.path.join(tmp, "x.cs8"), "wb").close() else "")
        raise AssertionError("a raw file without rate/centre must be refused")
    except ValueError:
        pass
    # cancel stops early
    n = [0]

    def make2(fs_, c):
        class Rx:
            def process(self, iq):
                n[0] += 1

            def take_events(self):
                return []
        return Rx()
    R.replay(rec, make2, block_s=0.01, cancel=lambda: n[0] >= 3)
    assert n[0] == 3
    assert adsb.AdsbReceiver.supported(fs, 1090e6)


def test_replay_decoders_fit_and_run():
    from hackrf_studio import replay as R
    from hackrf_studio.decoders import acars, eot, ism, lora, meshtastic, p25, sonde
    tmp = tempfile.mkdtemp()
    fs = 2e6
    files = {}
    # ACARS at 131.45 MHz centre
    x = acars.acars_modulate(acars.example_messages()[:2], fs, 131.55e6 - 131.45e6)
    files["acars"] = _write(tmp, "acars", x + noise(x.size, -40), 131.45e6, fs)
    # ISM: a demo sensor burst 400 kHz below the centre (plan_tuning's layout)
    c, _fs, off = ism.plan_tuning(433.92e6, fs)
    b = ism.demo_burst(fs, 0) * np.exp(2j * np.pi * off / fs * np.arange(ism.demo_burst(fs, 0).size))
    x = np.concatenate([noise(20000, -40), b.astype(np.complex64), noise(200000, -40)])
    files["ism"] = _write(tmp, "ism", x + noise(x.size, -40), c, fs)
    # radiosonde RS41, 2 s, 100 kHz above the centre
    x = sonde.simulate_rs41(fs, 2.0, 100e3)
    files["sonde"] = _write(tmp, "sonde", x, 403.0e6, fs)
    # P25 control channel at 851.1 MHz (found automatically)
    x = p25.p25_modulate(p25.example_frames(0) * 4, fs, 100e3)
    files["p25"] = _write(tmp, "p25", x + noise(x.size, -40), 851.0e6, fs)
    # EOT at 457.9375 MHz
    x = np.concatenate([eot.eot_modulate(None, fs, 100e3), noise(100000, -40)])
    files["eot"] = _write(tmp, "eot", x + noise(x.size, -40), 457.8375e6, fs)
    # LoRa: Meshtastic LongFast frame
    f_lf = meshtastic.preset_frequency("LongFast")
    x = lora.lora_modulate(b"replay test frame", fs, 11, 250e3, offset_hz=300e3)
    x = np.concatenate([x, noise(300000, -40)])
    files["lora"] = _write(tmp, "lora", x + noise(x.size, -40), f_lf - 300e3, fs)
    want = {"acars": 2, "ism": 1, "sonde": 1, "p25": 3, "eot": 1, "lora": 1}
    for key, path in files.items():
        rec = R.open_recording(path)
        fits = {d.key: f for d, f in R.fitting_decoders(rec)}
        assert fits[key].ok, (key, fits[key].why)
        assert not fits["adsb"].ok and not fits["ais"].ok
        st = {}
        rows = R.run_decoders(rec, [(R.DECODER_BY_KEY[key], fits[key])], stats=st)
        assert len(rows) >= want[key], (key, len(rows), fits[key].why)
        assert all(r["decoder_key"] == key and r["summary"] for r in rows)
        print(f"   {key}: {len(rows)} rows, {st['speed']:.1f}x real time; {rows[0]['summary'][:70]}")
    # ISM fit: nominal frequency where plan_tuning puts it
    rec = R.open_recording(files["ism"])
    f = R.DECODER_BY_KEY["ism"].fit(rec, {})
    assert f.cfg["freq"] == 433.92e6 and abs(f.cfg["offset"] - off) < 1
    # P25 typed control channel wins over the automatic search
    rec = R.open_recording(files["p25"])
    f = R.DECODER_BY_KEY["p25"].fit(rec, {"p25_freqs": [851.1e6]})
    assert f.ok and "given" in f.why
    assert abs(R.find_narrow_carriers(rec)[0] - 851.1e6) < 1e3
    # CSV export
    rows = R.run_decoders(R.open_recording(files["eot"]),
                          [(R.DECODER_BY_KEY["eot"], R.DECODER_BY_KEY["eot"].fit(R.open_recording(files["eot"]), {}))])
    out = os.path.join(tmp, "eot.csv")
    assert R.events_to_csv(rows, out) == len(rows)
    import csv
    lines = list(csv.reader(open(out, encoding="utf-8")))
    assert lines[0] == R.CSV_COLUMNS and json.loads(lines[1][5])["unit_address"] == 12345
    assert lines[1][1].startswith("2023-11-14")                             # 1.7e9 = 2023-11-14 UTC


def test_replay_dialog_qt():
    from PySide6 import QtWidgets
    from hackrf_studio import replay as R
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    meta = _write(tmp, "iq_adsb", _adsb_recording(), 1090e6, 4e6)
    d = R.ReplayDialog(folder=tmp)
    d.open_file(meta)
    assert d.rec is not None and d.btn_run.isEnabled()
    ch = d.chosen()
    assert [c[0].key for c in ch] == ["adsb"]
    d.start()
    d.wait(60)
    app.processEvents()
    assert d.table.rowCount() >= 8 and "real time" in d.status.text(), d.status.text()
    assert d.save_csv(os.path.join(tmp, "out.csv")) == d.table.rowCount()
    d.open_file(os.path.join(tmp, "missing.sigmf-meta"))
    assert d.rec is None and "Can't open" in d.info.text()
    d.close()



# ---------------------------------------------------------------------------
# camera finder
# ---------------------------------------------------------------------------
def _data_frame(ta: str, bssid: str, seq: int, nbody: int = 600, to_ds: bool = True) -> bytes:
    from hackrf_studio.decoders import wifi
    a = wifi._mac_bytes
    fc = bytes([0x08, 0x01 if to_ds else 0x02])
    hdr = fc + b"\x00\x00" + (a(bssid) + a(ta) + a("ff:ff:ff:ff:ff:ff") if to_ds
                               else a("ff:ff:ff:ff:ff:ff") + a(bssid) + a(ta))
    hdr += ((seq & 0xFFF) << 4).to_bytes(2, "little")
    body = bytes(RNG.integers(0, 256, nbody, dtype=np.uint8))      # stands in for encrypted payload
    f = hdr + body
    return f + wifi.fcs(f)


class _CamWorld:
    """A fake HackRF for the camera finder: noise everywhere, an analog video transmitter at
    5805 MHz, a narrow carrier at 915 MHz, and on Wi-Fi channel 6 an access point (beacons)
    plus a Hikvision camera uploading 25 data frames/s and a phone sending a few."""

    can_tune = True

    def __init__(self, fs=20e6, block=131072):
        from hackrf_studio import fpv
        from hackrf_studio.decoders import wifi
        self.fs, self.block, self.center_freq, self.sample_rate = fs, block, 2437e6, fs
        rng = np.random.default_rng(5)
        self.noise = (0.003 * (rng.standard_normal(1 << 20) + 1j * rng.standard_normal(1 << 20))).astype(np.complex64)
        self.video = 0.2 * fpv.fm_video_modulate([fpv.test_pattern(0.3)], fs, "NTSC")
        self.video_f = 5805e6
        self.cam, self.ap, self.phone = "44:19:b6:12:34:56", "f0:9f:c2:00:00:01", "da:a1:19:00:00:99"
        self.beacon = 1.5 * wifi.modulate_ofdm(wifi.build_beacon(self.ap, "HomeNet", channel=6), 6, fs)
        self.cam_frames = [1.5 * wifi.modulate_ofdm(_data_frame(self.cam, self.ap, k), 24, fs) for k in range(4)]
        self.phone_frame = 1.5 * wifi.modulate_ofdm(_data_frame(self.phone, self.ap, 1, 100), 12, fs)
        self.n = 0
        self.k = 0

    def set_center_freq(self, f):
        self.center_freq = float(f)

    def read(self):
        n = self.block
        i = (self.k * 7919) % (self.noise.size - n)
        self.k += 1
        x = self.noise[i:i + n].copy()
        t = self.n + np.arange(n)
        off = self.video_f - self.center_freq
        if abs(off) < 0.5 * self.fs + 6e6:
            # shift the video's spectrum by `off` without wrapping round, then keep |f| < 0.45 fs
            # (the HackRF's anti-alias filter)
            V = np.fft.fftshift(np.fft.fft(self.video[t % self.video.size]))
            k = int(round(off / self.fs * n))
            S = np.zeros_like(V)
            if k >= 0:
                S[k:] = V[:n - k]
            else:
                S[:n + k] = V[-k:]
            S[np.abs(np.arange(n) - n // 2) > 0.45 * n] = 0
            x += np.fft.ifft(np.fft.ifftshift(S)).astype(np.complex64)
        off = 915e6 - self.center_freq
        if abs(off) < 0.5 * self.fs:
            x += (0.05 * np.exp(2j * np.pi * off / self.fs * t)).astype(np.complex64)
        if self.center_freq == 2437e6:
            for period, start, wave in ((int(0.1 * self.fs), 1000, self.beacon),
                                        (int(0.04 * self.fs), 30000, None),
                                        (int(0.25 * self.fs), 60000, self.phone_frame)):
                first = self.n - ((self.n - start) % period) if self.n >= start else start
                for s0 in range(first, self.n + n, period):
                    w = wave if wave is not None else self.cam_frames[(s0 // period) % 4]
                    a, b = max(s0, self.n), min(s0 + w.size, self.n + n)
                    if b > a:
                        x[a - self.n:b - self.n] += w[a - s0:b - s0]
        self.n += n
        return x


class _Eng:
    audio = None

    def _retune_demod(self):
        pass


def test_camfinder_oui_and_headers():
    from hackrf_studio import camfinder as C
    assert C.oui_lookup("44:19:B6:aa:bb:cc")[0] == "Hikvision"
    assert C.oui_lookup("24:0a:c4:00:00:01")[1] == 0.5               # Espressif: generic module
    for v in ("Hikvision", "Dahua", "Wyze", "Tuya", "Espressif", "Ring", "Arlo", "Blink", "Reolink", "Eufy",
              "TP-Link", "Xiaomi"):
        assert any(v in name for name, _w in C.CAMERA_OUIS.values()), v
    assert C.oui_lookup("00:11:22:33:44:55") is None
    assert C.is_random_mac("da:a1:19:00:00:99") and not C.is_random_mac("44:19:b6:12:34:56")
    h = C.parse_mac_header(_data_frame("44:19:b6:12:34:56", "f0:9f:c2:00:00:01", 3)[:-4])
    assert h["type"] == "data" and h["to_ds"] and h["ta"] == "44:19:b6:12:34:56"
    assert h["bssid"] == "f0:9f:c2:00:00:01" and h["length"] == 624
    assert C.parse_mac_header(bytes([0xD4, 0, 0, 0]) + b"\x11" * 6)["ta"] is None   # ACK: no transmitter
    tr = C.WifiDeviceTracker()
    for k in range(150):                                             # 30 frames/s for 5 s
        tr.handle({"frame": _data_frame("44:19:b6:12:34:56", "f0:9f:c2:00:00:01", k)[:-4], "rssi_db": -40},
                  6, 100.0 + k / 30)
    for k in range(10):
        tr.handle({"frame": _data_frame("3c:22:fb:00:00:01", "f0:9f:c2:00:00:01", k, 80)[:-4], "rssi_db": -60},
                  6, 100.0 + k / 2)
    snap = tr.snapshot(105.0)
    assert snap[0]["mac"] == "44:19:b6:12:34:56" and snap[0]["video_like"] and snap[0]["score"] >= 0.9
    assert 25 <= snap[0]["uplink_fps"] <= 35 and snap[0]["vendor"] == "Hikvision"
    assert snap[1]["score"] < 0.3 and not snap[1]["video_like"]


def test_camfinder_sweep_wifi_and_meters():
    from hackrf_studio import camfinder as C
    world = _CamWorld()
    eng = _Eng()
    f = C.CameraFinder(bands=("900", "5800"), wifi_channels=[6], wifi_dwell_s=1.2)
    t0 = time.time()
    blocks = 0
    while f.sweeps < 1 and blocks < 4000:
        f.step(eng, world, world.read())
        blocks += 1
    assert f.sweeps >= 1 and f.passes == {"900": 1, "5800": 1}, (f.sweeps, f.passes)
    snap = f.snapshot()
    vids = snap["video"]
    assert vids and vids[0]["analog"] and abs(vids[0]["freq"] - 5805e6) < 3e6, vids[:2]
    assert vids[0]["channel"], vids[0]
    assert not any(v["analog"] and abs(v["freq"] - 915e6) < 2e6 for v in vids)   # narrow carrier isn't video
    devs = {d["mac"]: d for d in snap["wifi"]}
    cam = devs[world.cam]
    assert cam["vendor"] == "Hikvision" and cam["video_like"] and cam["score"] >= 0.9, cam
    assert devs[world.ap]["is_ap"] and devs[world.ap]["ssid"] == "HomeNet"
    assert devs[world.phone]["random_mac"] and devs[world.phone]["score"] < 0.3
    assert snap["wifi"][0]["mac"] == world.cam
    print(f"   sweep: {blocks} blocks in {time.time() - t0:.1f} s; video {vids[0]['freq'] / 1e6:.1f} MHz "
          f"{vids[0]['channel']} +{vids[0]['above']:.0f} dB; camera {cam['uplink_fps']} fps")
    # strength meter on the video carrier
    f.track_freq(vids[0]["freq"], 8e6)
    for _ in range(30):
        f.step(eng, world, world.read())
    m = f.snapshot()["meter"]
    assert m["kind"] == "freq" and world.center_freq == vids[0]["freq"] and m["level"] > -60, m["level"]
    # ... and on the camera's frames
    f.track_mac(world.cam)
    for _ in range(200):
        f.step(eng, world, world.read())
    m = f.snapshot()["meter"]
    assert m["kind"] == "mac" and world.center_freq == 2437e6 and m["level"] > -40, m
    f.resume()
    f.step(eng, world, world.read())
    assert f.mode == "sweep" and f.snapshot()["meter"] is None
    # at 10 Msps: video only, with a note
    g = C.CameraFinder(bands=("900",), wifi_channels=[6])
    world.sample_rate = world.fs = 10e6
    g.step(eng, world, world.read())
    assert g.notes and "Wi-Fi needs" in g.notes[0] and all(p[0] != "wifi" for p in g._plan)



def test_camfinder_view_qt():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio import camfinder as C
    from hackrf_studio import camfinder_view as V
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    settings = QtCore.QSettings(os.path.join(tmp, "s.ini"), QtCore.QSettings.IniFormat)
    v = V.CameraFinderView(settings)
    started, watched = [], []
    v.startRequested.connect(started.append)
    v.watchVideoRequested.connect(watched.append)
    v.band_boxes["900"].setChecked(False)
    v.btn_start.click()
    assert started and started[0]["bands"] == ["1200", "2400", "5800"] and started[0]["wifi_channels"] == [1, 6, 11]
    # run the finder against the fake world for one pass, the way the app would
    world = _CamWorld()
    f = C.CameraFinder(bands=("5800",), wifi_channels=[6], wifi_dwell_s=1.2)
    v.attach(f)
    assert v.btn_stop.isEnabled() and not v.btn_start.isEnabled()
    eng = _Eng()
    while f.sweeps < 1:
        f.step(eng, world, world.read())
    v.poll()
    app.processEvents()
    assert v.vtable.rowCount() >= 1 and v.wtable.rowCount() >= 3
    assert v.wtable.item(0, 1).text() == "Hikvision" and "Likely" in v.wtable.item(0, 2).text()
    v.vtable.selectRow(0)
    v.btn_watch.click()
    assert watched and abs(watched[0] - 5805e6) < 3e6
    v.wtable.selectRow(0)
    v.btn_track_w.click()
    for _ in range(150):
        f.step(eng, world, world.read())
    v.poll()
    assert f.mode == "track_mac" and "dB" in v.meter_lbl.text() and v.meter.value() > 0
    v.only_cams.setChecked(True)
    assert v.wtable.rowCount() == 1
    assert v.save_csv(os.path.join(tmp, "cams.csv")) >= 2
    v.btn_resume.click()
    f.step(eng, world, world.read())
    v.poll()
    assert f.mode == "sweep" and not v.btn_peak.isEnabled()
    v.attach(None)
    assert v.btn_start.isEnabled()
    assert str(settings.value("camfinder/band_900")).lower() == "false"
    v.close()


def test_replay_ais_and_scrub_to_replay():
    """A scrub-back slice saved as SigMF decodes in the replay tool (AIS at 161.975 MHz)."""
    from hackrf_studio import replay as R
    from hackrf_studio import scrubback as S
    from hackrf_studio.decoders import ais
    fs = 2e6
    pay = ais.encode_position(366123456, 37.8, -122.4, 12.3, 270.0)
    x = ais.gmsk_modulate(pay, fs, ais.CHANNELS["A"] - ais.AIS_CENTER)
    x = np.concatenate([noise(40000, -40), 0.5 * x, noise(40000, -40)])
    b = S.ScrubBuffer(iq_seconds=5)
    t0 = 2000.0
    b.push_iq(x + noise(x.size, -40), ais.AIS_CENTER, fs, t0)
    tmp = tempfile.mkdtemp()
    info = b.save_sigmf(os.path.join(tmp, "ais_slice"), t0, t0 + x.size / fs)
    rec = R.open_recording(info["meta"])
    fit = R.DECODER_BY_KEY["ais"].fit(rec, {})
    assert fit.ok
    rows = R.run_decoders(rec, [(R.DECODER_BY_KEY["ais"], fit)])
    assert len(rows) == 1 and rows[0]["event"].get("mmsi") == 366123456, rows
    assert rows[0]["freq"] == ais.CHANNELS["A"]


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
