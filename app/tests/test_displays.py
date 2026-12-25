import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import displays as D  # noqa: E402


class FakeSettings:
    def __init__(self):
        self.d = {}

    def value(self, k, default=None, type=None):  # noqa: A002 - QSettings' name
        return self.d.get(k, default)

    def setValue(self, k, v):
        self.d[k] = v


def test_settings_round_trip_and_bad_values():
    s = FakeSettings()
    o = D.DisplaySettings(palette="turbo", gamma=1.7, wf_rate=12, peak=True, scope1="constellation", fft=8192)
    D.save(s, o)
    # QSettings on Windows hands everything back as text
    s.d = {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in s.d.items()}
    back = D.load(s)
    assert back.palette == "turbo" and abs(back.gamma - 1.7) < 1e-9 and back.wf_rate == 12.0
    assert back.peak is True and back.scope1 == "constellation" and back.fft == 8192
    s.d = {"display/palette": "nope", "display/gamma": "x", "display/fft": "3000", "display/scope2": "??",
           "display/wf_rate": "999", "display/trace_color": "red", "display/ceiling": "-150"}
    bad = D.load(s)
    assert bad.palette == "skin" and bad.gamma == 1.0 and bad.fft == 2048 and bad.scope2 == "off"
    assert bad.wf_rate == 60.0 and bad.trace_color == "" and bad.ceiling > bad.floor
    assert D.load(FakeSettings()) == D.DisplaySettings()            # first run: defaults
    assert D.DisplaySettings().start_fm is True


def test_parse_sizes():
    assert D.parse_sizes("300,500", 2) == [300, 500]
    assert D.parse_sizes("", 2) is None and D.parse_sizes("1,2,3", 2) is None and D.parse_sizes("a,b", 2) is None


def test_palettes_and_gamma():
    for key in D.PALETTES:
        rgb = D.stops_to_rgb(D.palette_stops(key, ("#000000", "#ffffff")))
        assert rgb.shape == (256, 3) and rgb.dtype == np.uint8
    grey = D.stops_to_rgb(("#000000", "#ffffff"))
    assert tuple(grey[0]) == (0, 0, 0) and tuple(grey[-1]) == (255, 255, 255)
    same = D.gamma_lut(grey, 1.0)
    assert np.array_equal(same, grey)
    bright = D.gamma_lut(grey, 0.5)
    dark = D.gamma_lut(grey, 2.0)
    assert bright[64, 0] > grey[64, 0] > dark[64, 0]
    assert tuple(bright[-1]) == (255, 255, 255) and tuple(dark[0]) == (0, 0, 0)


def test_row_decimator_rates():
    rows = [np.full(8, float(i)) for i in range(30)]
    fast = D.RowDecimator(rate=30)
    assert len(fast.feed(rows[:1], 0.0)) == 1
    out = fast.feed(rows[1:30], 1.0)
    assert len(out) == 29                                           # as fast as the input: everything
    slow = D.RowDecimator(rate=5, merge="mean")
    slow.feed(rows[:1], 0.0)
    got = []
    t = 0.0
    for i in range(1, 30):                                          # 30 rows a second for one second
        t += 1 / 30
        got += slow.feed([rows[i]], t)
    assert 4 <= len(got) <= 6
    mx = D.RowDecimator(rate=1, merge="max")
    mx.feed([np.zeros(4)], 0.0)
    spike = [np.zeros(4)] * 10 + [np.full(4, 50.0)] + [np.zeros(4)] * 10
    r = []
    for i, p in enumerate(spike):
        r += mx.feed([p], (i + 1) / 21)
    assert r and max(float(x.max()) for x in r) == 50.0             # a short burst survives "max"


def test_traces_peak_min_average_and_decay():
    t = D.Traces()
    t.alpha = 1.0
    t.fps = 10
    t.peak_decay = 10.0                                             # dB/s
    t.push(np.array([-50.0, -80.0]), want_peak=True, want_min=True, want_long=True)
    t.push(np.array([-90.0, -60.0]), want_peak=True, want_min=True, want_long=True)
    assert np.allclose(t.min, [-90, -80])
    assert abs(t.peak[0] - (-51.0)) < 1e-4 and t.peak[1] == -60     # fell 1 dB in 0.1 s
    assert -90 < t.long[0] < -50
    t.push(np.zeros(5))                                             # FFT size change: start over
    assert t.peak is None and t.live.shape == (5,)


def test_pool_bins_keeps_peaks():
    p = np.full(65536, -100.0)
    p[12345] = -20
    q = D.pool_bins(p, 4096)
    assert q.size == 4096 and q.max() == -20
    rows = np.full((3, 65536), -100.0)
    assert D.pool_bins(rows, 4096).shape == (3, 4096)
    assert D.pool_bins(np.zeros(100), 4096).size == 100


def test_fft_limits():
    assert D.effective_fft(65536, 20e6) == 65536                    # 400k samples a block
    assert D.effective_fft(65536, 2e6) == 32768                     # 40k-sample blocks
    assert D.effective_fft(2048, 2e6) == 2048
    assert 65536 in D.fft_sizes(True) and 65536 not in D.fft_sizes(False)
    assert D.history_rows(30, 15, False) == 450
    assert D.history_rows(60, 600, True) == D.GPU_LIMITS["wf_rows"]


def test_persistence_density():
    pe = D.Persistence(rows=50, cols=64, lo=-120, hi=-20)
    spec = np.full(256, -100.0)
    spec[100:110] = -40
    for _ in range(20):
        pe.add(spec)
    img = pe.image()
    assert img.shape == (50, 64) and abs(img.max() - 1.0) < 1e-6
    noise_row = int(round((-100 + 120) / 100 * 49))
    assert img[noise_row, 0] > 0.9 and img[0, 0] == 0
    sig_row = int(round((-40 + 120) / 100 * 49))
    assert img[sig_row, 26] > 0.5
    assert pe.image(smooth=True).shape == (50, 64)
    pe.clear()
    assert pe.image().max() == 0


def test_persistence_on_fake_gpu():
    from hackrf_studio import accel
    accel.use_fake_gpu(True)
    try:
        pe = D.Persistence(rows=20, cols=32, xp=accel.xp())
        pe.add(np.full((3, 32), -70.0))
        assert pe.image(smooth=True).max() > 0
    finally:
        accel.use_fake_gpu(False)


def test_channel_iq_mixes_to_dc_and_decimates():
    fs, off = 2e6, 300e3
    n = np.arange(200000)
    iq = np.exp(2j * np.pi * off / fs * n).astype(np.complex64)
    z, rate = D.channel_iq(iq, fs, off, 25e3, max_out=1000)
    assert rate == fs / 40 and z.size == 1000
    assert np.allclose(np.abs(z), 1, atol=1e-3) and np.std(np.angle(z)) < 1e-2   # a still point: at DC


def test_latest_iq_from_history_buffer():
    from hackrf_studio.scrubback import ScrubBuffer
    sb = ScrubBuffer(iq_seconds=5)
    assert D.latest_iq(sb, 10) is None
    for k in range(3):
        sb.push_iq(np.full(1000, 0.5 + 0.25j * k, np.complex64), 100e6, 1e6)
    iq, c, fs = D.latest_iq(sb, 1500)
    assert iq.size == 1500 and c == 100e6 and fs == 1e6
    assert abs(iq[-1] - (0.5 + 0.5j)) < 0.01 and abs(iq[0] - (0.5 + 0.25j)) < 0.01
    sb.keep_iq = False
    assert D.latest_iq(sb, 10) is None
    assert D.latest_iq(None, 10) is None


def test_trigger_and_audio_spectrum():
    rate = 48000
    t = np.arange(4800) / rate
    a = np.sin(2 * np.pi * 1000 * t + 1.0).astype(np.float32)
    i = D.rising_trigger(a, 480)
    assert a[i - 1] < 0 <= a[i]
    f, db = D.audio_spectrum(a, rate, 2048)
    assert abs(f[np.argmax(db)] - 1000) < 30
    assert D.rising_trigger(np.ones(100, np.float32), 10) == 0


def test_constellation_density():
    z = np.exp(1j * np.linspace(0, 2 * np.pi, 5000)).astype(np.complex64)
    h = D.constellation_density(z, 64)
    assert h.shape == (64, 64) and h.max() == 1.0 and h[32, 32] == 0       # a ring: empty middle


def test_strongest_fm():
    n, center, rate = 4096, 98e6, 10e6
    f = center + (np.arange(n) - n / 2) * rate / n
    p = np.full(n, -100.0)
    p[np.abs(f - 101.1e6) < 80e3] = -50
    p[np.abs(f - 95.5e6) < 80e3] = -60
    p[np.abs(f - center) < 5e3] = -30                                 # DC spike is ignored
    assert D.strongest_fm(p, center, rate) == 101.1e6
    assert D.strongest_fm(np.full(n, -100.0), center, rate) is None
    assert D.strongest_fm(p, 400e6, rate) is None                     # not the FM band


def test_audio_tap_keeps_recent_audio_and_passes_on():
    class Out:
        rate = 48000

        def __init__(self):
            self.got = 0

        def write(self, a):
            self.got += a.size
    out = Out()
    tap = D.AudioTap(out, seconds=0.1)
    for k in range(10):
        out.write(np.full(1000, k, np.float32))
    assert out.got == 10000
    last = tap.latest(2000)
    assert last.size == 2000 and last[-1] == 9 and last[0] == 8
    assert tap.latest(10 ** 6).size <= 4800 + 1000
    tap.remove()
    out.write(np.zeros(5, np.float32))
    assert out.got == 10005 and tap.latest(10).size == 10           # removed: no longer recording


def test_start_on_fm_quiet_without_a_hackrf():
    from hackrf_studio import display_panel as P

    class Btn:
        def __init__(self):
            self.on = False

        def isChecked(self):
            return self.on

    class Combo:
        def currentData(self):
            return "hackrf"

    class Ctl:
        opts = D.DisplaySettings()

    class Win:
        display = Ctl()
        start_btn = Btn()
        src_combo = Combo()
        file_info = None
        msgs = []

        def status(self, m, ms=0):
            self.msgs.append(m)
    w = Win()
    assert P.maybe_start_fm(w, present=lambda: False) == "absent"
    assert "No HackRF found" in w.msgs[-1]
    w.start_btn.on = True
    assert P.maybe_start_fm(w, present=lambda: True) == "busy"
    w.display.opts = D.DisplaySettings(start_fm=False)
    assert P.maybe_start_fm(w, present=lambda: True) == "off"


_KEEP = []


def test_spectrum_view_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    _KEEP.append(QtWidgets.QApplication.instance() or QtWidgets.QApplication([]))
    from hackrf_studio import skins
    from hackrf_studio.views import SpectrumView
    v = SpectrumView()
    skins.apply_spectrum(v, skins.get("lcd"))
    o = D.DisplaySettings(palette="turbo", gamma=0.6, peak=True, minhold=True, average=True,
                          scope1="persistence", scope2="audio", wf_rate=10, fill=False, line_width=2)
    v.apply_options(o, gpu=False)
    v.set_band(100e6, 2e6)
    rng = np.random.default_rng(1)
    for _ in range(5):
        v.push([rng.normal(-100, 2, 4096).astype(np.float32) for _ in range(3)])
    assert v.nbins == 4096 and v.traces.peak is not None and v.traces.min is not None
    assert v.wf.shape[1] <= D.STD_LIMITS["wf_cols"]
    o.scope1 = "3d"
    v.apply_options(o, gpu=False)                                    # GPU-only scope is refused
    assert o.scope1 == "off"
    big = rng.normal(-100, 2, 65536).astype(np.float32)
    v.apply_options(o, gpu=True)
    v.push([big])
    assert v.wf.shape[1] <= D.GPU_LIMITS["wf_cols"]
    v.reset_zoom()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all display tests passed")
