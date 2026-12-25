"""Self-tests for the weather satellite tab: TLE handling, pass prediction, Doppler and the
WeatherView widget with a fake receiver and a fake clock (no hardware, no network).

    python -m pytest tests/test_satpass.py      or      python tests/test_satpass.py
"""
import datetime as dt
import io
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import satpass as S  # noqa: E402

UTC = dt.timezone.utc
# A fixed TLE (Meteor-M2-4, epoch 2026-12-20) so the reference values below never change.
L1 = "1 59051U 24039A   26354.58855470 -.00000021  00000-0  10277-4 0  9995"
L2 = "2 59051  98.7297 311.7878 0007085 359.8387   0.2788 14.22446628145769"
CHICAGO = (41.88, -87.63, 180.0)
START = dt.datetime(2026, 12, 21, 0, 0, tzinfo=UTC)


def _tle_with_epoch(day: float) -> str:
    """The test TLE with another epoch (day of 2026), checksum fixed."""
    l1 = L1[:18] + f"26{day:012.8f}" + L1[32:68]
    l1 += str(S.tle_checksum(l1))
    return f"METEOR-M2 4\n{l1}\n{L2}\n"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeNet:
    """Stands in for urllib.request.urlopen."""

    def __init__(self, answer=None, error=None):
        self.answer, self.error = answer, error
        self.calls = []

    def __call__(self, req, timeout=None):
        self.calls.append((req.full_url, req.get_header("User-agent"), timeout))
        if self.error is not None:
            raise self.error
        return FakeResponse(self.answer.encode())


def _with_net(net, fn):
    old = urllib.request.urlopen
    urllib.request.urlopen = net
    try:
        return fn()
    finally:
        urllib.request.urlopen = old


# ---- TLEs ---------------------------------------------------------------------------------
def test_tle_parse_checksum_and_epoch():
    t = S.parse_tle("0 METEOR-M2 4\r\n" + L1 + "\r\n" + L2 + "\r\n", 59051)
    assert t.name == "METEOR-M2 4" and t.norad == 59051
    assert abs((t.epoch - dt.datetime(2026, 12, 20, 14, 7, 31, tzinfo=UTC)).total_seconds()) < 1
    for bad in (L1[:68] + "0\n" + L2, "No GP data found", ""):
        try:
            S.parse_tle(bad)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    try:
        S.parse_tle(L1 + "\n" + L2, 57166)
        raise AssertionError("accepted the wrong satellite")
    except ValueError:
        pass
    for s in S.SATELLITES:                    # the built-in fallbacks are valid
        b = S.builtin_tle(s["norad"])
        assert b is not None and b.norad == s["norad"] and b.source == "built-in"
    assert S.satellite(59051)["freq_hz"] == 137.1e6 and S.satellite(57166)["possibly_off"]


def test_tle_download_and_cache():
    d = tempfile.mkdtemp()
    net = FakeNet(answer=_tle_with_epoch(354.58855470))
    t = _with_net(net, lambda: S.load_tle(59051, d))
    assert t.source == "downloaded" and not t.error
    url, agent, timeout = net.calls[0]
    assert url == "https://celestrak.org/NORAD/elements/gp.php?CATNR=59051&FORMAT=TLE"
    assert agent == "HackRF-Studio" and timeout and timeout <= 30
    assert os.path.exists(S.cache_path(d, 59051))
    # fresh cache: no second download
    t = _with_net(net, lambda: S.load_tle(59051, d))
    assert t.source == "cache" and len(net.calls) == 1
    # Refresh soon after a download doesn't hammer CelesTrak either
    t = _with_net(net, lambda: S.load_tle(59051, d, force=True))
    assert t.source == "cache" and len(net.calls) == 1
    # older than 24 h: downloads again
    old = time.time() - 25 * 3600
    os.utime(S.cache_path(d, 59051), (old, old))
    t = _with_net(net, lambda: S.load_tle(59051, d))
    assert t.source == "downloaded" and len(net.calls) == 2


def test_tle_fallback_without_network():
    offline = urllib.error.URLError("getaddrinfo failed")
    # no cache: the built-in copy, with the reason
    d = tempfile.mkdtemp()
    net = FakeNet(error=offline)
    t = _with_net(net, lambda: S.load_tle(59051, d))
    assert t.source == "built-in" and "getaddrinfo" in t.error and len(net.calls) == 1
    # failed recently: no new attempt until RETRY_AFTER_S, unless forced
    t = _with_net(net, lambda: S.load_tle(59051, d))
    assert t.source == "built-in" and len(net.calls) == 1
    _with_net(net, lambda: S.load_tle(59051, d, force=True))
    assert len(net.calls) == 2
    # a stale cache newer than the built-in copy wins over it
    d = tempfile.mkdtemp()
    with open(S.cache_path(d, 59051), "w") as f:
        f.write(_tle_with_epoch(360.5))
    old = time.time() - 30 * 3600
    os.utime(S.cache_path(d, 59051), (old, old))
    t = _with_net(FakeNet(error=offline), lambda: S.load_tle(59051, d))
    assert t.source == "cache" and t.error and t.epoch.day == 26
    assert 29 < t.fetched_hours() < 31
    # ...but an older cache loses to a newer built-in copy (app updated, cache from long ago)
    d = tempfile.mkdtemp()
    with open(S.cache_path(d, 59051), "w") as f:
        f.write(_tle_with_epoch(300.0))
    os.utime(S.cache_path(d, 59051), (old, old))
    t = _with_net(FakeNet(error=offline), lambda: S.load_tle(59051, d))
    assert t.source == "built-in"
    # CelesTrak answering garbage counts as a failure; a corrupt cache is ignored
    d = tempfile.mkdtemp()
    with open(S.cache_path(d, 59051), "w") as f:
        f.write("garbage")
    t = _with_net(FakeNet(answer="No GP data found"), lambda: S.load_tle(59051, d))
    assert t.source == "built-in" and t.error
    # network=False never touches the network
    net = FakeNet(error=AssertionError("network used"))
    t = _with_net(net, lambda: S.load_tle(59051, tempfile.mkdtemp(), network=False))
    assert t.source == "built-in" and not net.calls
    # the age text
    now = t.epoch + dt.timedelta(days=10)
    text, old_flag = S.describe_age(t, now)
    assert "10.0 days old" in text and "built-in" in text and old_flag
    text, old_flag = S.describe_age(t, t.epoch + dt.timedelta(hours=5))
    assert "5 h old" in text and not old_flag


# ---- passes ---------------------------------------------------------------------------------
def test_passes_sanity():
    ps = S.passes((L1, L2), *CHICAGO, start=START, hours=36, min_elev=0)
    assert 8 <= len(ps) <= 14, len(ps)
    period_min = 1440 / 14.22446628
    for p in ps:
        assert p.aos < p.tmax < p.los
        assert 0 <= p.max_el <= 90 and p.duration_s < 17 * 60
        assert p.aos.tzinfo is not None
        assert " to " in p.direction
    for a, b in zip(ps, ps[1:]):
        assert (b.aos - a.aos).total_seconds() / 60 > period_min * 0.75   # never two in one orbit
    good = S.passes((L1, L2), *CHICAGO, start=START, hours=24, min_elev=10)
    assert 3 <= len(good) <= 8, len(good)                                 # several a day
    assert all(p.max_el >= 10 for p in good)
    # a polar orbiter passes in the morning and the evening, ~12 h apart
    hours = sorted({p.aos.hour for p in good})
    assert hours[-1] - hours[0] > 8, hours


def test_pass_matches_independent_calculation():
    """Reference values from skyfield 1.55 (TEME->ITRS with its own sidereal time and
    Earth model) for the same TLE and place."""
    ps = S.passes((L1, L2), *CHICAGO, start=dt.datetime(2026, 12, 21, 9, 0, tzinfo=UTC), hours=1)
    p = ps[0]
    ref_aos = dt.datetime(2026, 12, 21, 9, 12, 34, 235110, tzinfo=UTC)
    ref_max = dt.datetime(2026, 12, 21, 9, 20, 17, 15260, tzinfo=UTC)
    ref_los = dt.datetime(2026, 12, 21, 9, 27, 57, 448047, tzinfo=UTC)
    assert abs((p.aos - ref_aos).total_seconds()) < 1.0, p.aos
    assert abs((p.los - ref_los).total_seconds()) < 1.0, p.los
    assert abs((p.tmax - ref_max).total_seconds()) < 3.0, p.tmax
    assert abs(p.max_el - 77.752) < 0.05, p.max_el
    assert abs(p.aos_az - 11.7) < 0.5 and abs(p.los_az - 199.7) < 0.5
    assert p.direction == "N to S"
    for lat, lon, alt, t, az, el, rng, rr in [
            (41.88, -87.63, 180.0, "2026-12-21T09:20:00", 321.500, 75.035, 852.67, -1.0120),
            (51.48, 0.0, 50.0, "2026-12-21T02:30:57", 57.105, 24.450, 1630.84, -3.5781),
            (-33.87, 151.21, 30.0, "2026-12-21T05:07:31", 167.064, 40.348, 1191.16, -5.0969)]:
        got = S.look((L1, L2), lat, lon, alt, dt.datetime.fromisoformat(t).replace(tzinfo=UTC))
        assert abs(got[0] - az) < 0.05 and abs(got[1] - el) < 0.05, (got, az, el)
        assert abs(got[2] - rng) < 0.5 and abs(got[3] - rr) < 0.002, (got, rng, rr)


def test_pass_in_progress_and_naive_times():
    ps = S.passes((L1, L2), *CHICAGO, start=dt.datetime(2026, 12, 21, 9, 18, tzinfo=UTC), hours=2)
    p = ps[0]
    assert p.aos < dt.datetime(2026, 12, 21, 9, 18, tzinfo=UTC) < p.los and p.max_el > 70
    assert S.next_pass(ps, dt.datetime(2026, 12, 21, 9, 18, tzinfo=UTC)) is p
    assert S.next_pass(ps, dt.datetime(2026, 12, 21, 9, 18, tzinfo=UTC), min_elev=85) is None
    naive = S.look((L1, L2), *CHICAGO, dt.datetime(2026, 12, 21, 9, 20))
    aware = S.look((L1, L2), *CHICAGO, dt.datetime(2026, 12, 21, 9, 20, tzinfo=UTC))
    assert naive == aware


def test_range_rate_is_the_derivative_of_range():
    t = dt.datetime(2026, 12, 21, 9, 16, tzinfo=UTC)
    _, _, r0, _ = S.look((L1, L2), *CHICAGO, t - dt.timedelta(seconds=0.5))
    _, _, r1, _ = S.look((L1, L2), *CHICAGO, t + dt.timedelta(seconds=0.5))
    _, _, _, rr = S.look((L1, L2), *CHICAGO, t)
    assert abs((r1 - r0) - rr) < 0.002, (r1 - r0, rr)


def test_doppler():
    assert S.doppler_hz(137.1e6, -7.0) > 0 > S.doppler_hz(137.1e6, 7.0)     # approaching: higher
    assert abs(S.doppler_hz(137.1e6, 7.0) + 137.1e6 * 7.0 / 299792.458) < 1e-6
    p = S.passes((L1, L2), *CHICAGO, start=dt.datetime(2026, 12, 21, 9, 0, tzinfo=UTC), hours=1)[0]
    secs = np.arange(0, p.duration_s, 5.0)
    dop = np.array([S.doppler_hz(137.1e6, S.look((L1, L2), *CHICAGO, p.aos + dt.timedelta(seconds=float(s)))[3])
                    for s in secs])
    assert dop[0] > 2500 and dop[-1] < -2500, (dop[0], dop[-1])       # +-3 kHz at the horizon
    assert np.abs(dop).max() < 3500
    assert np.all(np.diff(dop) < 0)                                    # falls through the pass
    _, _, _, rr = S.look((L1, L2), *CHICAGO, p.tmax)
    assert abs(S.doppler_hz(137.1e6, rr)) < 400                        # ~0 overhead


def test_parse_home():
    assert S.parse_home("41.88", "-87.63") == (41.88, -87.63)
    assert S.parse_home("41,88", " -87,63 ") == (41.88, -87.63)
    assert S.parse_home(51.5, 0) == (51.5, 0.0)
    for bad in (("", ""), (None, None), ("91", "0"), ("0", "181"), ("abc", "1"), ("nan", "0")):
        assert S.parse_home(*bad) is None, bad


# ---- the tab ------------------------------------------------------------------------------------
class FakeRx:
    def __init__(self):
        self.lines = 0
        self.saves = []
        self.calls = {"composite": 0, "channels": 0}
        self.rng = np.random.default_rng(1)

    def stats(self):
        return {"locked": self.lines > 0, "signal_db": 9.5, "freq_error_hz": 120.0, "mode": "72k QPSK",
                "frames": 10 * self.lines, "frames_ok": 9 * self.lines, "rs_corrected": 3, "apids": [64, 65, 66],
                "lines": self.lines, "onboard_time": 33302.0, "cpu_s_per_s": 0.25}

    def constellation(self, n=1000):
        sym = (self.rng.choice([1, -1], n) + 1j * self.rng.choice([1, -1], n)) / np.sqrt(2)
        return (sym + 0.05 * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))).astype(np.complex64)

    def channels(self):
        self.calls["channels"] += 1
        return {a: np.full((self.lines, 1568), a, np.uint8) for a in (64, 65, 66)}

    def composite(self):
        self.calls["composite"] += 1
        if self.lines == 0:
            return None
        return np.zeros((self.lines, 1568, 3), np.uint8)

    def save(self, folder, stem):
        path = os.path.join(folder, stem + "_rgb.png")
        with open(path, "wb") as f:
            f.write(b"png")
        self.saves.append(path)
        return [path]


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _qt():
    try:
        from PySide6 import QtCore, QtWidgets
    except ImportError:
        return None
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return app, QtCore


def _view(home=CHICAGO[:2], clock=None, network=False, cache_dir=None, settings_file=None):
    from hackrf_studio.weather_view import WeatherView
    _app, QtCore = _qt()
    d = tempfile.mkdtemp()
    settings = QtCore.QSettings(settings_file or os.path.join(d, "s.ini"), QtCore.QSettings.IniFormat)
    rec = os.path.join(d, "recordings")
    v = WeatherView(settings, lambda: home, lambda: rec, cache_dir or os.path.join(d, "cache"),
                    clock=clock, network=network)
    v.resize(1200, 800)
    return v, settings, rec


def test_weather_view_needs_location():
    if _qt() is None:
        return
    v, settings, _ = _view(home=None, clock=Clock(START))
    v.show()
    assert v.table.rowCount() == 0
    assert "location" in v.countdown.text().lower() and v.home_hint.isVisible()
    assert v.doppler_for(S.satellite(59051)) == 0.0
    # typing a location saves it as text settings and predicts the passes
    got = []
    v.homeChanged.connect(got.append)
    v.lat_edit.setText("41.88")
    v.lon_edit.setText("-87.63")
    v._home_edited()
    assert settings.value("home_lat") == "41.88000" and settings.value("home_lon") == "-87.63000"
    assert got == [(41.88, -87.63)] and v.table.rowCount() > 0 and not v.home_hint.isVisible()
    v.close()


def test_weather_view_passes_and_auto_receive():
    if _qt() is None:
        return
    app, _QtCore = _qt()
    clock = Clock(START)
    v, settings, rec = _view(clock=clock)
    v.show()
    app.processEvents()
    assert v.table.rowCount() >= 5
    aos = [v.pass_list[i].aos for i in range(len(v.pass_list))]
    assert aos == sorted(aos)
    # rows below the minimum elevation are greyed but listed
    low = [i for i, p in enumerate(v.pass_list) if p.max_el < 20]
    assert low and v.table.item(low[0], 0).foreground().color().red() == 120
    assert v.countdown.text().startswith("Next good pass in"), v.countdown.text()
    assert "Orbit data" in v.tle_lbl.text()

    starts, stops = [], []
    v.startRequested.connect(starts.append)
    v.stopRequested.connect(lambda: stops.append(1))
    v.auto.setChecked(True)
    assert str(settings.value("wx_auto")).lower() == "true"
    good = next(p for p in v.pass_list if p.max_el >= 20)
    clock.t = good.aos - dt.timedelta(minutes=5)
    v._tick()
    assert not starts and v.auto_lbl.text().startswith("Waiting for the "), v.auto_lbl.text()
    clock.t = good.aos + dt.timedelta(seconds=2)
    v._tick()
    v._tick()
    assert len(starts) == 1 and starts[0]["norad"] == 59051 and starts[0]["auto"]
    assert abs(starts[0]["doppler_hz"]) > 2000          # just risen: large Doppler
    v.set_running(starts[0])
    assert v.run_btn.text() == "■ Stop" and "Receiving the" in v.auto_lbl.text()

    rx = FakeRx()
    v.update_from(rx)                                     # no lines yet: no picture
    assert v.area.pic.img is None
    rx.lines = 100
    v.update_from(rx)
    assert v.area.pic.img is not None and v.area.pic.img.height() == 100
    assert v.channel.count() == 4 and "Locked" in v.status.text() and "100 lines" in v.status.text()
    assert "09:15:02" in v.status.text() and "Doppler" in v.status.text()
    n = rx.calls["composite"]
    v.update_from(rx)                                     # nothing new: no redraw
    rx.lines = 150
    v.update_from(rx)                                     # new lines, but less than a second later
    assert rx.calls["composite"] == n and v.area.pic.img.height() == 100
    v._img_t -= 2
    v.update_from(rx)
    assert v.area.pic.img.height() == 150
    v.channel.setCurrentIndex(v.channel.findData(65))     # one channel on its own
    assert v.area.pic.img.format() == v.area.pic.img.Format.Format_Grayscale8
    v.fill.setChecked(True)
    app.processEvents()
    v.area.pic.repaint()

    d1 = v.doppler_for(starts[0], good.aos + dt.timedelta(seconds=30))
    d2 = v.doppler_for(starts[0], good.los - dt.timedelta(seconds=30))
    assert d1 > 1500 and d2 < -1500

    # LOS: saves the pictures, then asks the app to stop
    clock.t = good.los + dt.timedelta(seconds=1)
    v._tick()
    assert stops == [1] and len(rx.saves) == 1 and rx.saves[0].startswith(rec)
    assert os.path.basename(rx.saves[0]).startswith("meteor_m2_4_")
    assert "Saved 1 image" in v.stat.text()
    v.set_running(None)
    assert v.run_btn.text() == "▶ Receive now"
    assert v.finish(rx) == []                             # already saved: not again
    v._tick()
    assert len(starts) == 1                               # not restarted

    # next good pass: stopped by hand halfway -> not restarted
    nxt = next(p for p in v.pass_list if p.max_el >= 20 and p.aos > good.los)
    clock.t = nxt.aos + dt.timedelta(seconds=5)
    v._tick()
    assert len(starts) == 2
    v.set_running(starts[1])
    rx2 = FakeRx()
    rx2.lines = 10
    v.update_from(rx2)
    v._run_clicked()                                      # ■ Stop
    assert len(stops) == 2 and len(rx2.saves) == 1
    v.set_running(None)
    clock.t += dt.timedelta(seconds=30)
    v._tick()
    assert len(starts) == 2

    # a pass whose last minute has come doesn't start
    v.auto.setChecked(False)
    v.auto.setChecked(True)
    later = next(p for p in v.pass_list if p.max_el >= 20 and p.aos > nxt.los)
    clock.t = later.los - dt.timedelta(seconds=30)
    v._tick()
    assert len(starts) == 2
    v.close()


def test_weather_view_tle_refresh_in_background_without_network():
    if _qt() is None:
        return
    app, _QtCore = _qt()
    net = FakeNet(error=urllib.error.URLError("no internet"))
    old = urllib.request.urlopen
    urllib.request.urlopen = net
    try:
        v, _settings, _rec = _view(clock=Clock(START), network=True)
        v.show()                                          # first show checks for new orbit data
        deadline = time.monotonic() + 10
        while v._fetching and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert not v._fetching and net.calls
        assert v.tles[59051].source == "built-in" and "no internet" in v.tles[59051].error
        assert "couldn't update" in v.tle_lbl.text()
        assert v.table.rowCount() > 0
        v.close()
    finally:
        urllib.request.urlopen = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
