"""Self-tests for the 0.6 glue: other radios (profiles, gain mapping, a SoapySDR radio driven
through a stand-in driver), the simulator's new test signals and the phone remote's audio tap.

    python -m pytest tests/test_v06.py      or      python tests/test_v06.py
"""
import os
import sys
import time
import types

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import radios as R  # noqa: E402
from hackrf_studio.sources import SimulatedSource  # noqa: E402


def test_profiles():
    rtl = R.BY_DRIVER["rtlsdr"]
    assert rtl.can(1090e6, 2e6) is None                  # ADS-B fits an RTL-SDR
    assert "Msps" in rtl.can(2.44e9, 8e6)                 # Remote ID does not
    assert "tunes" in R.BY_DRIVER["plutosdr"].can(137.1e6, 2e6)
    assert "only runs at" in R.BY_DRIVER["airspy"].can(1090e6, 2e6)
    assert R.BY_DRIVER["airspy"].can(1090e6, 10e6) is None
    assert R.HACKRF.can(5.8e9, 20e6) is None
    assert R.tab_reason(rtl, "fpv") and R.tab_reason(rtl, "drones")
    assert R.tab_reason(rtl, "sensors") is None and R.tab_reason(rtl, "acars") is None
    assert R.tab_reason(None, "fpv") is None             # simulator: everything on
    assert all(R.tab_reason(R.HACKRF, t) is None for t in R.TAB_NEEDS)
    assert R.BY_DRIVER["sdrplay"].sample_rates([2e6, 20e6]) == [2e6, 4e6, 6e6, 8e6, 10e6]
    assert R.BY_DRIVER["lime"].sample_rates([2e6, 10e6, 20e6]) == [2e6, 10e6, 20e6]
    assert R.gain_fraction(40, 62, 14) == 1.0 and R.gain_fraction(0, 0, 0) == 0.0


class _FakeDev:
    def __init__(self, _args):
        self.gain, self.rate, self.freq, self.mode = None, None, None, True

    def setGainMode(self, _d, _c, on): self.mode = on
    def getGainRange(self, _d, _c): return types.SimpleNamespace(minimum=lambda: 0.0, maximum=lambda: 49.6)
    def setSampleRate(self, _d, _c, r): self.rate = r
    def listBandwidths(self, _d, _c): return []
    def setFrequency(self, _d, _c, f): self.freq = f
    def setGain(self, _d, _c, *a): self.gain = a[-1]


def test_soapy_radio_with_stand_in_driver():
    fake = types.ModuleType("SoapySDR")
    fake.SOAPY_SDR_RX = 1
    fake.Device = _FakeDev
    fake.Device.enumerate = staticmethod(lambda args: [dict(args)] if args.get("driver") == "rtlsdr" else [])
    fake.registerLogHandler = lambda h: None
    fake.SOAPY_SDR_INFO = 6
    old = sys.modules.get("SoapySDR")
    sys.modules["SoapySDR"] = fake
    try:
        from hackrf_studio.sources import SoapySource, SourceError
        src = SoapySource(2.4e6, 433.92e6, driver="rtlsdr")
        assert src.name == "RTL-SDR" and src.dev.mode is False      # AGC off
        assert src.dev.rate == 2.4e6 and src.dev.freq == 433.92e6
        src.set_gain("LNA", 40)
        src.set_gain("VGA", 62)
        src.set_gain("AMP", 14)
        assert abs(src.dev.gain - 49.6) < 1e-6                        # full scale
        try:
            SoapySource(2e6, 100e6, driver="airspy")
            raise AssertionError("expected SourceError")
        except SourceError as e:
            assert "No Airspy" in str(e) and "SDR#" in str(e)
    finally:
        if old is not None:
            sys.modules["SoapySDR"] = old
        else:
            sys.modules.pop("SoapySDR", None)


def _sim(center, fs):
    s = SimulatedSource(fs, center)
    s.center_freq, s.sample_rate = center, fs
    return s


def test_simulator_sensors_and_acars():
    from hackrf_studio.decoders import acars, ism
    c, fs, off = ism.plan_tuning(433.92e6)
    s = _sim(c, fs)
    rx = ism.IsmReceiver(fs, off, threaded=False)
    for _ in range(16):
        rx.process(s.read(int(fs / 4)))
    ev = rx.take_events()
    assert any(e.get("model") for e in ev), rx.stats()
    chans = [{"freq": 131.55e6, "label": "Primary"}]
    c, fs, planned = acars.plan_tuning(chans, [2e6, 4e6])
    s = _sim(c, fs)
    rx = acars.AcarsReceiver(fs, planned, threaded=False)
    for _ in range(28):
        rx.process(s.read(int(fs / 4)))
    msgs = rx.take_messages()
    assert msgs and msgs[0].get("registration"), rx.stats()


def test_simulator_balloon_narrow_search():
    from hackrf_studio.decoders import sonde
    fs, c = 2.4e6, 403e6
    s = _sim(c, fs)
    s.SONDE_FREQ = 403.62e6
    rx = sonde.SondeReceiver(fs, [{"type": "search", "kind": "400", "center": c, "lo": c - 0.96e6,
                                   "hi": c + 0.96e6}], threaded=False)
    frames = []
    for _ in range(24):
        rx.process(s.read(int(fs / 4)))
        frames += rx.take_frames()
        if frames:
            break
    assert frames and frames[0]["serial"] == "S3120456", rx.stats()


def test_audio_tap():
    from hackrf_studio.audio import AudioOutput
    a = AudioOutput.__new__(AudioOutput)
    a.rate, a.tap = 48000, None
    a._stream = None
    got = []
    a.tap = lambda x, r: got.append((x.size, r))
    a.write(np.zeros(480, np.float32))
    assert got == [(480, 48000)]


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print(f"ok  ({time.time() - t0:.1f} s)")


def test_frequency_list_groups_open_receivers():
    """0.8.1: Railroad/Vehicles/Sensors/Video groups whose entries open the right receiver tab."""
    from hackrf_studio import catalog
    groups = {name: items for name, _note, items in catalog.load_builtin()}
    for g in ("Railroad", "Vehicles", "Sensors", "Video transmitters and hidden cameras", "Trunked radio bands"):
        assert g in groups, g
    rail = groups["Railroad"]
    aar = [p for p in rail if p.mode == "RAIL"]
    assert len(aar) == 91 and abs(aar[0].freq - 160.215e6) < 1 and abs(aar[-1].freq - 161.565e6) < 1
    modes = {p.mode for items in groups.values() for p in items}
    for m in ("SENSOR", "SONDE", "ACARS", "LORA", "WXSAT", "EOT", "RAIL", "PTC", "TOLL", "FOB", "CAM", "GPS"):
        assert m in modes, m
        assert m in catalog.MODE_TEXT and m in catalog.TAB_MODES
    veh = {p.mode for p in groups["Vehicles"]}
    assert {"SENSOR", "FOB", "TOLL"} <= veh
    p = next(p for p in groups["Sensors"] if p.mode == "SENSOR")
    assert "SENSOR" in p.decoders() and p.tool_text()
