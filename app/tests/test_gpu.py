"""Self-tests for GPU acceleration (no graphics card needed).

numpy stands in for CuPy ("fake GPU"), so every GPU code path runs here and must give
the processor's answer: the listening filter, the multi-channel filter bank, the
waterfall and FPV video, including switching between the two mid-stream. Also the
tuner's choices and the separate GPU edition's names.

    python -m pytest -q tests/test_gpu.py      or      python tests/test_gpu.py
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("APPDATA", tempfile.mkdtemp())

from hackrf_studio import accel, dsp  # noqa: E402
from hackrf_studio.decoders.acars import Channelizer  # noqa: E402


def _blocks(n, k=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    out = []
    for _ in range(k):
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.05
        for f in (0.013, 0.1, -0.21, 0.33):
            x += (0.3 * np.exp(2j * np.pi * f * t)).astype(np.complex64)
        out.append(x)
    return out


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b))) / (float(np.max(np.abs(b))) + 1e-12)


def setup_module(_m=None):
    accel.use_fake_gpu(True)


def teardown_module(_m=None):
    accel.use_fake_gpu(False)


def test_listening_filter_matches():
    setup_module()
    for fs in (2e6, 20e6):
        n = max(16384, int(fs * 0.02)) // 1024 * 1024
        xs = _blocks(n)
        for mode in ("WFM", "NFM", "AM", "USB", "CW"):
            a = dsp.Demodulator(fs, mode, 0.17 * fs, force="cpu")
            b = dsp.Demodulator(fs, mode, 0.17 * fs, force="gpu")
            for x in xs:
                ya, yb = a.process(x), b.process(x)
            assert _rel(yb, ya) < 1e-4, (fs, mode, _rel(yb, ya))
            assert abs(a.level_db - b.level_db) < 0.01


def test_switching_mid_stream_is_seamless():
    setup_module()
    fs = 10e6
    n = int(fs * 0.02) // 1024 * 1024
    xs = _blocks(n, 6)
    a = dsp.Demodulator(fs, "NFM", 1.3e6, force="cpu")
    b = dsp.Demodulator(fs, "NFM", 1.3e6, force="cpu")
    c1 = Channelizer(fs, [1e6, -2e6, 3.3e6], force="cpu")
    c2 = Channelizer(fs, [1e6, -2e6, 3.3e6], force="cpu")
    for i, x in enumerate(xs):
        b.force = c2.force = "gpu" if i % 2 else "cpu"
        ya, yb = a.process(x), b.process(x)
        za, zb = c1.process(x), c2.process(x)
        assert _rel(yb, ya) < 1e-4 and _rel(zb, za) < 1e-4, i


def test_filter_bank_matches():
    setup_module()
    for fs, chans in ((2e6, 1), (8e6, 12), (20e6, 40)):
        n = max(16384, int(fs * 0.02)) // 1024 * 1024
        offs = list(np.linspace(-0.4 * fs, 0.4 * fs, chans)) if chans > 1 else [0.2 * fs]
        a, b = Channelizer(fs, offs, force="cpu"), Channelizer(fs, offs, force="gpu")
        for x in _blocks(n, 3):
            ya, yb = a.process(x), b.process(x)
        assert ya.shape == (chans, ya.shape[1]) and ya.shape[1] > 0
        assert _rel(yb, ya) < 1e-4
        # short blocks (smaller than one FFT frame) too
        for x in _blocks(100, 3):
            ya, yb = a.process(x), b.process(x)
            assert ya.shape == yb.shape


def test_waterfall_uses_every_sample():
    setup_module()
    fs = 20e6
    n = int(fs * 0.02) // 1024 * 1024
    x = _blocks(n, 1)[0]
    for nfft in (2048, 65536):
        g = dsp.PsdComputer(nfft, "gpu").compute(x)
        r = dsp.PsdComputer(nfft, "ref").compute(x)
        c = dsp.PsdComputer(nfft, "cpu").compute(x)
        assert g.shape == (nfft,) and g.dtype == np.float32
        assert _rel(g, r) < 1e-4
        # same levels as the processor's 16-frame average
        assert abs(float(np.median(g - c))) < 0.3
        # the tones are in the same bins
        assert set(np.argsort(g)[-4:]) == set(np.argsort(c)[-4:])
    # and a smoother noise floor: the spread of noise bins is smaller
    noise = _blocks(n, 1, seed=5)[0] * 0 + (np.random.default_rng(3).standard_normal(n)
                                              + 1j * np.random.default_rng(4).standard_normal(n)).astype(np.complex64)
    g = dsp.PsdComputer(4096, "gpu").compute(noise)
    c = dsp.PsdComputer(4096, "cpu").compute(noise)
    assert np.std(g[100:-100]) < 0.5 * np.std(c[100:-100])


def test_fpv_video_front_matches():
    setup_module()
    from hackrf_studio import fpv
    x = _blocks(int(20e6 * 0.04), 1)[0]
    a = fpv.video_front(x, 20e6, 0.0, "cpu")
    b = fpv.video_front(x, 20e6, 0.0, "gpu")
    for aa, bb in zip(a, b):
        assert _rel(bb, aa) < 1e-4
    # the whole decoder on a real test picture, both ways
    frames = [fpv.test_pattern(t / 30.0) for t in range(4)]
    iq = fpv.fm_video_modulate(frames, 20e6, "NTSC")
    outs = []
    for force in ("cpu", "gpu"):
        dec = fpv.VideoDecoder(20e6, "NTSC", threaded=False)
        dec.force = force
        img = dec.decode(iq)
        outs.append(img)
    assert outs[0] is not None and outs[1] is not None
    assert outs[0].shape == outs[1].shape
    assert float(np.mean(np.abs(outs[0].astype(float) - outs[1].astype(float)))) < 1.0


def test_tuner_decides_and_saves():
    setup_module()
    jobs = [accel.Job("chz", accel.key("chz", 2e6, 4), "bank",
                      make=lambda f: Channelizer(2e6, [1e5, 2e5, 3e5, 4e5], force=f),
                      run=lambda o, x: o.process(x), n=39936, reps=3),
            accel.Job("demod", accel.key("demod", 2e6, "NFM"), "nfm",
                      make=lambda f: dsp.Demodulator(2e6, "NFM", 3e5, force=f),
                      run=lambda o, x: o.process(x), n=39936, reps=3, rtol=2e-2),
            accel.Job("chz", accel.key("chz", 2e6, 64), "broken",
                      make=lambda f: _Broken(f), run=lambda o, x: o.process(x), n=4096, reps=3)]
    seen = []
    t = accel.Tuner(jobs, progress=lambda i, n, label: seen.append(label), use_cache=False)
    t.run()
    assert accel.tuning_done() and seen == ["bank", "nfm", "broken"]
    d = accel.decisions()
    assert d[accel.key("chz", 2e6, 4)]["ok"] and d[accel.key("demod", 2e6, "NFM")]["ok"]
    # a GPU path that gives a different answer is never used
    assert d[accel.key("chz", 2e6, 64)]["ok"] is False and not d[accel.key("chz", 2e6, 64)]["gpu"]
    assert not accel.use_gpu("chz", accel.key("chz", 2e6, 64))
    # force a decision and check lookups (nearest channel count, on/off switch, other rates)
    accel._decisions[accel.key("chz", 2e6, 4)]["gpu"] = True
    assert accel.use_gpu("chz", accel.key("chz", 2e6, 4))
    assert accel.use_gpu("chz", accel.key("chz", 2.4e6, 5))          # same rate group, near size
    assert not accel.use_gpu("chz", accel.key("chz", 20e6, 4))       # never measured there
    accel.set_enabled(False)
    assert not accel.use_gpu("chz", accel.key("chz", 2e6, 4))
    accel.set_enabled(True)
    assert "Fake GPU" in accel.summary() and len(t.log) == 3


class _Broken:
    def __init__(self, force):
        self.force = force

    def process(self, x):
        return x * (2.0 if self.force == "gpu" else 1.0)


def test_waterfall_follows_the_decision():
    setup_module()
    x = _blocks(int(10e6 * 0.02) // 1024 * 1024, 1)[0]
    k = accel.key("psd", x.size / 0.02, 2048)
    accel._decisions[k] = {"gpu": True, "ok": True}
    g = dsp.psd_db(x, 2048)
    accel._decisions[k] = {"gpu": False, "ok": True}
    c = dsp.psd_db(x, 2048)
    assert _rel(g, dsp.PsdComputer(2048, "ref").compute(x)) < 1e-4
    assert _rel(c, dsp.PsdComputer(2048, "cpu").compute(x)) < 1e-6


def test_no_gpu_means_processor_only():
    accel.use_fake_gpu(False)
    os.environ["HACKRF_STUDIO_NO_GPU"] = "1"
    try:
        accel._info = None
        assert not accel.available() and not accel.enabled()
        assert not accel.use_gpu("psd", accel.key("psd", 2e6, 2048))
        t = accel.Tuner(use_cache=False)
        t.run()
        assert accel.tuning_done() and t.log and "No GPU" in t.log[0]
        assert accel.summary().startswith("Processor only")
        d = dsp.Demodulator(2e6, "NFM", 2e5)
        assert d.process(_blocks(39936, 1)[0]).size > 0
    finally:
        os.environ.pop("HACKRF_STUDIO_NO_GPU", None)
        accel._info = None
        setup_module()


def test_edition_names():
    from hackrf_studio import edition, updater
    assert edition.EDITION in ("standard", "gpu")
    if edition.IS_GPU:
        assert edition.ASSET_NAME == "HackRF-Studio-2-GPU-Windows.zip" and edition.EXE_NAME == "HackRF Studio 2 GPU.exe"
    else:
        assert edition.ASSET_NAME == "HackRF-Studio-2-Windows.zip" and edition.EXE_NAME == "HackRF Studio 2.exe"
    assert updater.ASSET_NAME == edition.ASSET_NAME
    import subprocess
    code = ("from hackrf_studio import edition as e; "
            "print(e.APP_NAME, e.ASSET_NAME, e.SETTINGS_APP, sep='|')")
    env = dict(os.environ, HACKRF_STUDIO_EDITION="gpu")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout.strip()
    assert out == "HackRF Studio 2 GPU|HackRF-Studio-2-GPU-Windows.zip|HackRFStudio2GPU", out


if __name__ == "__main__":
    t0 = time.time()
    names = [k for k in sorted(globals()) if k.startswith("test_")]
    for k in names:
        t = time.time()
        globals()[k]()
        print(f"ok  {k}  ({time.time() - t:.1f} s)")
    print(f"all {len(names)} passed in {time.time() - t0:.1f} s")
