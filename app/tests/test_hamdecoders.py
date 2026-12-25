"""FT8, RTTY, slow-scan TV, weather fax and VOR, each through the radio's own demodulator."""
import math
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hackrf_studio.decoders import ft8, rtty, sstv, vor, wefax  # noqa: E402
from hackrf_studio.decoders.hub import ALL, LABELS, MODES_FOR, DecoderHub  # noqa: E402
from hackrf_studio.decoders.morse import ENCODE  # noqa: E402
from hackrf_studio.dsp import AUDIO_RATE, Demodulator  # noqa: E402

RNG = np.random.default_rng(7)


def picture(w, h):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack((x * 255 / w, y * 255 / h, (x // 40 + y // 40) % 2 * 200 + 20), -1).astype(np.uint8)


def through_radio(mode, name, audio, fs=96_000, bandwidth=None, noise=0.02):
    """Audio at 48 kHz -> USB / FM radio signal -> demodulator -> decoder hub."""
    from scipy.signal import hilbert, resample_poly
    x = resample_poly(np.concatenate((np.zeros(24_000), audio, np.zeros(24_000))), 2, 1)
    if mode == "NFM":
        iq = np.exp(2j * math.pi * np.cumsum(x * 3000.0) / fs)
    elif mode == "AM":
        iq = x.astype(complex)
    else:
        n = 1 << int(math.ceil(math.log2(x.size)))
        iq = hilbert(x, n)[:x.size]
    iq = 0.3 * iq + RNG.normal(0, noise, (x.size, 2)) @ [1, 1j]
    d = Demodulator(fs, mode, 0.0, bandwidth)
    hub = DecoderHub()
    hub.set_enabled({name})
    ev = []
    for i in range(0, iq.size, 4800):
        hub.process(d, d.process(iq[i:i + 4800].astype(np.complex64)))
        worker = getattr(hub.active.get(name), "worker", None)
        if worker is not None:
            worker.join()
        ev += hub.take_events()
    hub.set_enabled(set())
    hub.process(d, np.zeros(0))
    ev += hub.take_events()
    assert not [e for e in ev if e[1] == "Error"], ev
    return ev


def test_ft8_messages_round_trip():
    c = ft8.Codec()
    for t in ("CQ K1ABC FN42", "CQ DX K1ABC FN42", "K1ABC W9XYZ -11", "W9XYZ K1ABC R-09", "K1ABC W9XYZ RR73",
              "TNX BOB 73 GL", "CQ PJ4/K1ABC", "K1ABC/P G4ABC/P IO91", "W9XYZ K1ABC R FN42", "K1ABC W9XYZ"):
        assert c.unpack(c.pack(t)) == t
    # the tones other FT8 programs send for this message
    assert "".join(map(str, ft8.ft8_tones(c.pack("CQ K1ABC FN42")))).startswith("3140652000000001005476704606021")
    try:
        c.pack("THIS IS FAR TOO LONG FOR FREE TEXT")
        raise AssertionError("too long")
    except ft8.MessageError:
        pass


def test_ft8_weak_and_crowded():
    fs, n = ft8.FS, 20 * ft8.FS
    x = np.zeros(n)
    want = {"CQ K1ABC FN42": (500, 0), "K1ABC W9XYZ -11": (1200, -10), "G4ABC K1ABC 73": (1260, -8),
            "CQ N0CAL EM10": (2400, -15)}
    for k, (text, (hz, snr)) in enumerate(want.items()):
        s = ft8.ft8_encode(text, fs, hz + k)
        a = 20_000 + 9_000 * k
        x[a:a + s.size] += s * 10 ** (snr / 20)
    x += RNG.normal(0, math.sqrt(0.5 * fs / 2 / 2500), n)
    got = {m["text"]: m for m in ft8.find_messages(x, ft8.Codec())}
    assert set(got) == set(want), got
    for text, (hz, snr) in want.items():
        assert abs(got[text]["freq"] - hz) < 6 and abs(got[text]["snr"] - snr) <= 3, (text, got[text])
    assert ft8.find_messages(RNG.normal(0, 1, n), ft8.Codec()) == []


def test_ft8_through_radio():
    a = np.concatenate((ft8.ft8_encode("CQ K1ABC FN42"), np.zeros(8 * AUDIO_RATE)))
    ev = through_radio("USB", "FT8", a)
    assert len(ev) == 1 and ev[0][2].endswith("CQ K1ABC FN42"), ev


def test_rtty():
    text = "QST DE W1AW 73 599 (TEST) 14.095 MHZ\nTHE QUICK BROWN FOX JUMPS OVER 1234567890 DOGS\n"
    for baud, shift, mark in ((45.45, 170, 2125), (50, -450, 1500), (75, 170, 1000)):
        ev = through_radio("USB", "RTTY", rtty.rtty_encode("RYRYRYRYRYRYRYRYRYRY\n" + text, 48_000, baud, shift, mark))
        lines = [e[2] for e in ev]
        assert f"{baud:g} baud" in lines[0] and lines[-2:] == text.strip().split("\n"), lines
    d = rtty.RttyDecoder(48_000, lambda *a, **k: ev.append(a))
    ev = []
    for _ in range(400):
        d.process(RNG.normal(0, 0.3, 2400))
    assert not ev, ev


def test_slow_scan_tv():
    for mode, radio in (("Martin M2", "USB"), ("Robot 36", "NFM"), ("PD50", "NFM")):
        m = sstv.BY_NAME[mode]
        want = picture(m.width, m.height)
        ev = through_radio(radio, "SSTV", sstv.sstv_encode(want, m), bandwidth=12_500 if radio == "NFM" else None)
        done = [e[3] for e in ev if e[3].get("done")]
        assert len(done) == 1 and done[0]["name"] == mode, [e[2] for e in ev]
        assert np.abs(done[0]["picture"].astype(int) - want).mean() < 12, mode


def test_slow_scan_tv_every_format_has_its_length():
    seconds = {"Martin M1": 114.3, "Scottie S1": 109.6, "Scottie DX": 268.9, "Robot 36": 36.0, "Robot 72": 72.0,
               "PD90": 89.99, "PD120": 126.1, "PD180": 187.1, "PD240": 248.0}
    for name, s in seconds.items():
        m = sstv.BY_NAME[name]
        assert abs(m.groups * m.period - s) < 0.1, (name, m.groups * m.period)


def test_slow_scan_tv_straightens_a_slanted_picture():
    want = picture(320, 256)
    a = sstv.sstv_encode(want, "Martin M2")
    a = np.interp(np.arange(0, a.size, 1.0002), np.arange(a.size), a)          # sender's clock 200 ppm off
    ev = []
    d = sstv.SstvDecoder(48_000, lambda k, t, **kw: ev.append(kw))
    for i in range(0, a.size, 4800):
        d.process(a[i:i + 4800])
    d.process(np.zeros(9600))
    assert np.abs(ev[-1]["picture"].astype(int) - want).mean() < 12


def test_weather_fax():
    want = picture(wefax.WIDTH, 60)[..., 0].copy()
    want[:, 200:260] = 0
    ev = through_radio("USB", "FAX", wefax.wefax_encode(want))
    done = [e[3] for e in ev if e[3].get("done")]
    assert len(done) == 1, [e[2] for e in ev]
    px = done[0]["picture"].astype(int)
    best = min(np.abs(px[k:k + 50] - want[:50]).mean() for k in range(px.shape[0] - 50))
    assert best < 12, best


def test_vor_direction_and_name():
    fs = 96_000
    dit = 0.12
    key = []
    for c in "ORD":
        for s in ENCODE[c]:
            key += [1] * (1 if s == "." else 3) + [0]
        key += [0, 0]
    key += [0] * 25
    t = np.arange(int(24 * AUDIO_RATE)) / AUDIO_RATE
    ident = np.array(key * 9, float)[(t / dit).astype(int) % (len(key) * 9)] * np.sin(2 * math.pi * 1020 * t)
    for radial in (45.0, 281.0):
        a = vor.vor_envelope(radial, 24, AUDIO_RATE, ident)
        ev = [e for e in through_radio("AM", "VOR", a, fs, 25_000, noise=0.005) if e[3].get("radial") is not None]
        assert len(ev) >= 5, ev
        assert all(abs(e[3]["radial"] - radial) < 2 for e in ev), ev
        assert ev[-1][3]["ident"] == "ORD", ev[-1]
    ev = through_radio("AM", "VOR", vor.vor_envelope(10, 2, AUDIO_RATE), fs, 10_000)
    assert "25 kHz" in ev[0][2]


def test_antenna_lengths():
    from hackrf_studio import antenna
    got = dict(antenna.lengths(146e6))
    assert abs(got["Half-wave dipole, end to end"] - 143 / 146) < 0.01
    assert abs(got["Full-wave loop, all the way around"] - 306.3 / 146) < 0.01
    assert "49 cm" in antenna.telescopic_tip(146e6) and "all the way out" in antenna.telescopic_tip(50e6)
    assert antenna.text(2.0) == ("2.00 m", "6 ft 6.7 in") and antenna.text(0.05)[0] == "50.0 mm"


def test_every_decoder_is_listed():
    from hackrf_studio.decoders_view import FILTERS, KIND_COLORS
    assert set(ALL) == set(LABELS) == set(MODES_FOR)
    assert {"FT8", "RTTY", "SSTV", "FAX", "VOR"} <= set(FILTERS) & set(KIND_COLORS)


def test_decoders_tab_shows_pictures():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.antenna import AntennaDialog
    from hackrf_studio.decoders_view import DecodersView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    st = QtCore.QSettings(os.path.join(tempfile.mkdtemp(), "s.ini"), QtCore.QSettings.IniFormat)
    v = DecodersView(st)
    v.resize(900, 700)
    v.show()
    assert not v.picture.isVisible()
    v.set_mode("USB")
    v.set_selection({"FAX"}, force=True)
    assert v.picture.isVisible() and v.picture.fax_btn.isVisible()
    asked = []
    v.picture.faxNow.connect(lambda: asked.append(1))
    v.picture.fax_btn.click()
    assert asked
    v.add_events([(time.time(), "FAX", "", {"picture": np.zeros((30, 1810), np.uint8), "name": "Weather fax", "done": False})])
    assert "30 lines" in v.picture.info.text() and v.log.toPlainText() == ""
    v.set_mode("NFM")
    v.set_selection({"SSTV"}, force=True)
    v.add_events([(time.time(), "SSTV", "PD50 picture finished", {"picture": picture(320, 256), "name": "PD50", "done": True})])
    app.processEvents()
    assert not v.picture.image.pixmap().isNull() and "PD50" in v.log.toPlainText()
    assert not v.picture.fax_btn.isVisible()
    a = AntennaDialog(146e6)
    assert a.table.item(0, 1).text().endswith("cm")
    v.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print("ok ", name, f"({time.time() - t:.1f} s)")
