"""Transmit: every limit, and every signal read back by the app's own receivers.  Nothing is sent."""
import os
import sys
import tempfile
import threading
import time
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_flipper as F  # noqa: E402
from hackrf_studio import transmit as T  # noqa: E402
from hackrf_studio.decoders import ism, sstv  # noqa: E402
from hackrf_studio.decoders.hub import DecoderHub  # noqa: E402
from hackrf_studio.dsp import Demodulator  # noqa: E402

CALL = "K1ABC"


def refused(fn, *words):
    try:
        fn()
    except T.TransmitError as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError("this should have been refused")


def on_radio(sig):
    """The samples the HackRF would get."""
    up, n = T.Upsampler(sig.fs), int(sig.fs * 0.05)
    x = np.concatenate((sig.iq, np.zeros(2 * n - sig.iq.size % n, np.complex64)))
    return np.concatenate([up.process(x[i:i + n]) for i in range(0, x.size, n)])


def receive(sig, mode, name):
    x = on_radio(sig)
    d, hub, ev = Demodulator(T.RADIO_FS, mode, 0.0), DecoderHub(), []
    hub.set_enabled({name})
    rng = np.random.default_rng(1)
    pad = np.zeros(T.RADIO_FS // 2, np.complex64)
    for part in (pad, x, *[pad] * 6):
        for i in range(0, part.size, 120_000):
            b = 0.1 * part[i:i + 120_000]
            b = b + 0.001 * rng.standard_normal((b.size, 2)).astype(np.float32).view(np.float32) @ np.array([1, 1j], np.complex64)
            hub.process(d, d.process(b))
            ev += hub.take_events()
    worker = getattr(hub.active.get(name), "worker", None)
    if worker is not None:
        worker.join()
    hub.set_enabled(set())
    hub.process(d, np.zeros(0))
    return ev + hub.take_events()


# ---- limits ------------------------------------------------------------------------
def test_ham_bands_only():
    cw = T.morse("CQ", CALL)
    fm = T.voice(np.random.default_rng(0).normal(0, 0.1, 48_000), CALL, "FM")
    usb = T.voice(np.random.default_rng(0).normal(0, 0.1, 48_000), CALL, "USB")

    def ok(sig, mhz):
        T.check(sig, mhz * 1e6, 10, False, 60)
    for mhz in (7.04, 14.01, 14.2, 50.05, 144.05, 146.52, 446.0, 1294.5, 5760.1):
        ok(cw, mhz)
    ok(fm, 146.52)
    ok(usb, 14.2)
    ok(usb, 7.2)
    # aircraft, GPS, marine, cell, broadcast, CB, police
    for mhz in (118.1, 121.5, 1090.0, 978.0, 1575.42, 1227.6, 156.8, 162.4, 881.0, 1960.0, 98.1, 27.185, 155.0, 460.0,
                2475.0, 406.0, 5.0):
        for sig in (cw, fm, usb):
            refused(lambda: ok(sig, mhz), "not in a US ham band")
    refused(lambda: ok(usb, 14.05), "voice")                     # the Morse and data part of 20 m
    refused(lambda: ok(fm, 144.05), "voice")
    refused(lambda: ok(usb, 14.348), "band edge")
    refused(lambda: ok(fm, 147.998), "band edge")
    refused(lambda: ok(fm, 28.5), "FM")
    refused(lambda: T.check(cw, 7.04e6, 48, False, 60), "Power")
    refused(lambda: T.check(cw, 7.04e6, 0, False, 3), "time limit")


def test_call_sign_is_always_sent():
    for bad in ("", "HELLO", "K1", "AZ1ABC", "12"):
        refused(lambda: T.morse("CQ", bad), "call sign")
        refused(lambda: T.teletype("CQ", bad), "call sign")
        refused(lambda: T.aprs_status("CQ", bad), "call sign")
        refused(lambda: T.picture(F.np.zeros((240, 320, 3), np.uint8), "Robot 36", bad, "FM"), "call sign")
        refused(lambda: T.voice(np.ones(48_000), bad, "FM"), "call sign")
    refused(lambda: T.ft8_message("CQ W9XYZ EM10", CALL), "your call sign")
    assert T.clean_call(" k1abc ") == CALL
    assert T._signed("test", CALL) == "TEST DE K1ABC" and T._signed("cq de k1abc", CALL) == "CQ DE K1ABC"


def test_own_remote_limits():
    one = F.write(F.raw_sub(F.pwm(F.CODE24, 390, 1170, 12000, 8)))
    sig, hz = T.own_remote(one)
    assert hz == 433.92e6 and sig.use == "remote" and sig.seconds < 1.6
    T.check(sig, hz, 20, False, 30)
    refused(lambda: T.check(sig, hz, 21, False, 30), "low power")
    refused(lambda: T.check(sig, hz, 0, True, 30), "low power")
    for mhz in (146.52, 390.0, 121.5, 1575.42, 868.0):
        refused(lambda: T.check(sig, mhz * 1e6, 0, False, 30), "outside the bands")

    codes = [f"{i * 977 % 4096:012b}" * 2 for i in range(40)]     # a code-guessing file
    many = F.write(F.raw_sub([x for c in codes for x in F.pwm(c, 390, 1170, 12000, 1)]))
    two = F.write(F.raw_sub(F.pwm(codes[1], 390, 1170, 12000, 5) + F.pwm(codes[2], 390, 1170, 12000, 5)))
    guess = F.write(F.raw_sub([x for c in codes for x in F.pwm(c, 390, 1170, 12000, 3)]))
    for path in (many, two, guess):
        refused(lambda: T.own_remote(path), "more than one code")
    rolling = F.write(F.raw_sub([(400, 400)] * 11 + [(400, 4000)] + F.pwm((F.CODE24 * 3)[:66], 400, 800, 16000, 1)))
    refused(lambda: T.own_remote(rolling), "rolling")
    rng = np.random.default_rng(2)
    noise = F.write(F.raw_sub([(int(a) + 60, int(b) + 60) for a, b in rng.exponential(400, (400, 2))]))
    refused(lambda: T.own_remote(noise), "isn't a remote")
    key = F.write(F.HEAD.format("Key File") + "Protocol: Princeton\nBit: 24\nKey: 00 00 00 00 00 5A 3C 14\nTE: 390\n")
    refused(lambda: T.own_remote(key), "RAW")
    for f in (one, many, two, guess, rolling, noise, key):
        os.unlink(f)


# ---- signals -----------------------------------------------------------------------
def test_signals_stay_in_their_width():
    pic = np.random.default_rng(3).integers(0, 255, (240, 320, 3)).astype(np.uint8)
    sigs = [T.morse("PARIS", CALL), T.teletype("TEST", CALL), T.ft8_message(f"CQ {CALL} FN42", CALL),
            T.aprs_status("Hi", CALL), T.voice(np.random.default_rng(0).normal(0, 0.1, 96_000), CALL, "LSB"),
            T.voice(np.random.default_rng(0).normal(0, 0.1, 96_000), CALL, "FM"),
            T.picture(pic, "Robot 36", CALL, "FM"), T.picture(pic, "Robot 36", CALL, "USB")]
    for s in sigs:
        assert np.max(np.abs(s.iq)) <= 1.0 and s.iq.dtype == np.complex64
        part = T.Signal(s.what, s.iq[:int(2 * s.fs)], s.fs, s.low, s.high, s.use)
        x = on_radio(part)
        p = np.abs(np.fft.fft(x * np.hanning(x.size))) ** 2
        f = np.fft.fftfreq(x.size, 1 / T.RADIO_FS)
        outside = p[(f < s.low) | (f > s.high)].sum() / p.sum()
        assert outside < 0.005, (s.what, s.low, outside)


def test_receivers_read_what_is_sent():
    ev = receive(T.morse("CQ CQ CQ TEST", CALL), "CW", "CW")
    assert CALL in " ".join(e[2] for e in ev), ev
    ev = receive(T.teletype("HELLO WORLD 599", CALL), "LSB", "RTTY")
    assert f"HELLO WORLD 599 DE {CALL}" in [e[2] for e in ev], ev
    ev = receive(T.ft8_message(f"CQ {CALL} FN42", CALL), "USB", "FT8")
    assert any(e[2].endswith(f"CQ {CALL} FN42") for e in ev), ev
    ev = receive(T.aprs_status("Hello from Studio 2", CALL), "NFM", "APRS")
    assert any("Hello from Studio 2" in e[2] and CALL in e[2] for e in ev), ev


def test_picture_is_read_back():
    m = sstv.BY_NAME["Robot 36"]
    y, x = np.mgrid[0:m.height, 0:m.width]
    want = np.stack((x * 255 / m.width, y * 255 / m.height, 0 * x + 90), -1).astype(np.uint8)
    ev = receive(T.picture(want, "Robot 36", CALL, "FM"), "NFM", "SSTV")
    done = [e[3] for e in ev if e[3].get("done")]
    assert len(done) == 1 and np.abs(done[0]["picture"].astype(int) - want).mean() < 10


def test_own_remote_is_read_back():
    path = F.write(F.raw_sub(F.pwm(F.CODE24, 390, 1170, 12000, 8)))
    sig, _hz = T.own_remote(path)
    rx = ism.IsmReceiver(T.RADIO_FS, 0.0, threaded=False)
    x = np.concatenate((np.zeros(100_000, np.complex64), 0.3 * on_radio(sig), np.zeros(200_000, np.complex64)))
    x = x + np.random.default_rng(4).normal(0, 0.004, (x.size, 2)) @ [1, 1j]
    for i in range(0, x.size, 65_536):
        rx.process(x[i:i + 65_536].astype(np.complex64))
    rx.finish()
    ev = rx.take_events()
    assert ev and all(e["model"] == "Princeton/EV1527/PT2262" for e in ev), ev
    os.unlink(path)


# ---- the sending thread ----------------------------------------------------------------
class FakeRadio:
    made = []

    def __init__(self, freq, gain, amp):
        self.args, self.got, self.closed = (freq, gain, amp), 0, False
        FakeRadio.made.append(self)

    def write(self, x, stop):
        self.got += x.size
        stop.wait(0.002)

    def close(self):
        self.closed = True


def finish(job, seconds=10):
    t0 = time.time()
    while not job.done and time.time() - t0 < seconds:
        time.sleep(0.01)
    assert job.done and not job.on_air


def test_transmission_ends_and_releases_the_radio():
    FakeRadio.made.clear()
    sig = T.morse("E", CALL)
    job = T.Transmission(sig, 7.04e6, 5, False, 30, sender=FakeRadio).start()
    finish(job)
    r = FakeRadio.made[0]
    assert r.closed and r.args == (7.04e6, 5, False) and not job.error
    assert r.got >= sig.seconds * T.RADIO_FS + 0.2 * T.RADIO_FS          # with silence to push it out

    job = T.Transmission(T.morse("CQ " * 20, CALL), 7.04e6, 0, False, 300, sender=FakeRadio).start()
    while not job.on_air:
        time.sleep(0.005)
    job.stop()
    assert job.done and FakeRadio.made[1].closed and job.stopped_early

    class Broken(FakeRadio):
        def write(self, x, stop):
            raise OSError("unplugged")
    job = T.Transmission(sig, 7.04e6, sender=Broken).start()
    finish(job)
    assert job.error == "unplugged" and FakeRadio.made[2].closed

    job = T.Transmission(sig, 7.04e6, sender=FakeRadio, start_at=time.time() + 60).start()     # stopped while waiting
    job.stop()
    assert job.done and len(FakeRadio.made) == 3
    refused(lambda: T.Transmission(sig, 121.5e6, sender=FakeRadio), "ham band")
    slot = T.next_ft8_slot(1_000_000.0)
    assert slot % 15 == 0.5 and 0 < slot - 1_000_000 <= 15.5


def test_stalled_radio_stops_at_the_time_limit():
    old = T.LONGEST_S
    T.LONGEST_S = -1.8                   # with its 2 s of grace: 0.2 s
    try:
        class Slow(FakeRadio):
            def write(self, x, stop):
                stop.wait(0.15)
        job = T.Transmission.__new__(T.Transmission)
        sig = T.morse("CQ CQ CQ", CALL)
        T.LONGEST_S = old
        job.__init__(sig, 7.04e6, sender=Slow)
        T.LONGEST_S = -1.8
        job.start()
        finish(job)
        assert "time limit" in job.error
    finally:
        T.LONGEST_S = old


class _Dev:
    calls: list = []

    def __init__(self, _args=None):
        self.closed = False

    def __getattr__(self, name):
        def call(*a, **_k):
            _Dev.calls.append((name, a[2:] if name.startswith("set") and name != "setupStream" else a))
            return 0
        return call

    def setupStream(self, direction, fmt):
        _Dev.calls.append(("setupStream", (direction, fmt)))
        return "tx"

    def writeStream(self, _stream, bufs, n, timeoutUs=0):
        _Dev.calls.append(("write", n))
        return types.SimpleNamespace(ret=min(n, 65_536))

    def close(self):
        _Dev.calls.append(("close", ()))


def test_hackrf_sender_with_stand_in_driver():
    fake = types.ModuleType("SoapySDR")
    fake.SOAPY_SDR_TX, fake.SOAPY_SDR_RX, fake.SOAPY_SDR_CF32 = 0, 1, "CF32"
    fake.SOAPY_SDR_TIMEOUT, fake.SOAPY_SDR_UNDERFLOW = -1, -7
    fake.Device = _Dev
    fake.Device.enumerate = staticmethod(lambda args: [dict(args)])
    old = sys.modules.get("SoapySDR")
    sys.modules["SoapySDR"] = fake
    _Dev.calls.clear()
    try:
        r = T.HackRFSender(146.52e6, 7, False)
        r.write(np.zeros(120_000, np.complex64), threading.Event())
        r.close()
        r.close()
        c = _Dev.calls
        assert ("setGain", ("VGA", 7.0)) in c and ("setGain", ("AMP", 0.0)) in c and ("setFrequency", (146.52e6,)) in c
        assert [n for k, n in c if k == "write"] == [120_000, 120_000 - 65_536]
        names = [k for k, _ in c]
        assert names.index("activateStream") > names.index("setupStream")
        assert names[-3:] == ["deactivateStream", "closeStream", "close"] and names.count("close") == 1
        _Dev.enumerate = staticmethod(lambda args: [])
        try:
            T.HackRFSender(146.52e6, 0, False)
            raise AssertionError("no radio")
        except Exception as e:
            assert "No HackRF" in str(e)
    finally:
        if old is not None:
            sys.modules["SoapySDR"] = old
        else:
            sys.modules.pop("SoapySDR", None)


# ---- the tab -------------------------------------------------------------------------
def _view():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.transmit_view import TransmitView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    st = QtCore.QSettings(os.path.join(tempfile.mkdtemp(), "s.ini"), QtCore.QSettings.IniFormat)
    return app, st, TransmitView(st)


def test_tab_starts_off_and_sends_nothing_in_practice():
    from hackrf_studio import transmit_view as V
    app, st, v = _view()
    v._confirm = lambda *_: (_ for _ in ()).throw(AssertionError("no question in practice"))
    v._confirm = types.MethodType(V.TransmitView._confirm, v)
    assert not v.arm_chk.isChecked() and not v.send_btn.isEnabled() and not v.panel.isEnabled()
    v.text.setText("E")
    v.send()
    assert not v.is_running()                                            # still switched off
    v.arm_chk.setChecked(True)
    v.send()
    assert not v.is_running() and "call sign" in v.msg.text()
    v.call.setText("k1abc")
    v.call.editingFinished.emit()
    assert st.value("tx_call") == CALL
    states = []
    v.stateChanged.connect(states.append)
    v.freq.setValue(121.5)
    v.send()
    assert not v.is_running() and "ham band" in v.msg.text()
    v.freq.setValue(7.04)
    assert v.gain.value() == 0 and not v.amp.isChecked() and v.limit.currentData() == 30
    v.send()
    assert v.is_running() and not v.send_btn.isEnabled() and states == [True]
    t0 = time.time()
    while v.is_running() and time.time() - t0 < 15:
        app.processEvents()
        if v.job is not None and v.job.on_air:
            assert "PRACTICE" in v.on_air_text()
        time.sleep(0.02)
    assert states == [True, False] and "nothing went out" in v.msg.text(), v.msg.text()
    # switching transmit off stops at once
    v.text.setText("CQ CQ CQ CQ")
    v.send()
    assert v.is_running()
    v.arm_chk.setChecked(False)
    assert not v.is_running() and not v.send_btn.isEnabled()


def test_tab_asks_before_sending_for_real():
    app, _st, v = _view()
    v.practice = False
    v.arm_chk.setChecked(True)
    v.call.setText(CALL)
    v.text.setText("E")
    asked = []
    v._confirm = lambda sig, hz: asked.append(hz) or False
    v.send()
    assert len(asked) == 1 and not v.is_running()
    # the real question: Cancel is the default, and remotes ask every time
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.transmit_view import REMOTE, TransmitView
    v._confirm = types.MethodType(TransmitView._confirm, v)
    seen = []

    def press(accept):
        def go():
            box = app.activeModalWidget()
            seen.append((box.text(), box.defaultButton().text()))
            [b for b in box.buttons() if (box.buttonRole(b) == QtWidgets.QMessageBox.AcceptRole) == accept][0].click()
        QtCore.QTimer.singleShot(50, go)
    ham = T.morse("E", CALL)
    press(False)
    assert not v._confirm(ham, 7.04e6)
    press(True)
    assert v._confirm(ham, 7.04e6)
    assert v._confirm(ham, 7.04e6) and len(seen) == 2                    # asked once a session
    path = F.write(F.raw_sub(F.pwm(F.CODE24, 390, 1170, 12000, 8)))
    v.kind.setCurrentIndex(REMOTE)
    v.set_remote(path)
    assert "Princeton" in v.remote_lbl.text() and v.gain.maximum() == T.REMOTE_MAX_GAIN and not v.amp.isEnabled()
    sig = v._signal()
    for _ in range(2):
        press(True)
        assert v._confirm(sig, 433.92e6)
    assert len(seen) == 4 and "yours" in seen[-1][0] and all("ancel" in d for _, d in seen), seen
    os.unlink(path)


def test_picture_is_fitted():
    from PySide6 import QtGui
    from hackrf_studio.transmit_view import fit_picture
    _view()
    path = os.path.join(tempfile.mkdtemp(), "p.png")
    im = QtGui.QImage(1000, 300, QtGui.QImage.Format_RGB888)
    im.fill(QtGui.QColor(200, 100, 50))
    im.save(path)
    px = fit_picture(path, "PD50")
    assert px.shape == (256, 320, 3) and tuple(px[100, 100]) == (200, 100, 50)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print("ok ", name, f"({time.time() - t:.1f} s)")
