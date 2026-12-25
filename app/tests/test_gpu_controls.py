"""Self-tests for the manual GPU controls, the CPU/GPU monitors, the desktop-icon setup and
frequency correction (no graphics card, Windows or radio needed).

    python -m pytest -q tests/test_gpu_controls.py      or      python tests/test_gpu_controls.py
"""
import base64
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("APPDATA", tempfile.mkdtemp())
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # before any PySide6 import

from hackrf_studio import accel, edition, sysmon  # noqa: E402


def _measured(**kw):
    """Fake GPU with a hand-made decision table."""
    accel.use_fake_gpu(True)
    accel._tuning_done.set()
    d = {
        accel.key("psd", 10e6, 8192): {"gpu": True, "ok": True, "cpu_ms": 10.0, "gpu_ms": 2.0, "label": "psd"},
        accel.key("demod", 10e6, "WFM"): {"gpu": False, "ok": True, "cpu_ms": 10.0, "gpu_ms": 9.5, "label": "d"},
        accel.key("chz", 10e6, 8): {"gpu": False, "ok": False, "cpu_ms": 5.0, "gpu_ms": 1.0, "label": "chz"},
        accel.key("fpv", 20e6, ""): {"gpu": False, "ok": False, "error": "boom", "label": "fpv"},
    }
    d.update(kw)
    accel._decisions.update(d)
    return d


def test_overrides_win_over_the_tuner():
    _measured()
    try:
        kp, kd = accel.key("psd", 10e6, 8192), accel.key("demod", 10e6, "WFM")
        assert accel.use_gpu("psd", kp) and not accel.use_gpu("demod", kd)
        accel.set_override("psd", "cpu")
        accel.set_override("demod", "gpu")
        assert not accel.use_gpu("psd", kp) and accel.use_gpu("demod", kd)
        assert accel.where("psd", kp) == (False, "set to processor")
        # a size the tuner never measured follows the op's choice too
        assert accel.use_gpu("demod", accel.key("demod", 20e6, "NFM"))
        # a full key beats the op
        accel.set_override(kp, "gpu")
        assert accel.use_gpu("psd", kp)
        assert not accel.use_gpu("psd", accel.key("psd", 10e6, 2048))
        # forcing onto the GPU never runs a job that failed or mismatched there
        accel.set_override("chz", "gpu")
        accel.set_override("fpv", "gpu")
        assert not accel.use_gpu("chz", accel.key("chz", 10e6, 8))
        assert not accel.use_gpu("fpv", accel.key("fpv", 20e6, ""))
        # master switch off: nothing on the GPU
        accel.set_enabled(False)
        assert not accel.use_gpu("demod", kd)
        accel.set_enabled(True)
        accel.set_override("demod", "auto")
        assert not accel.use_gpu("demod", kd)
        assert "demod" not in accel.manual().overrides
    finally:
        accel.use_fake_gpu(False)


def test_forced_gpu_before_measuring():
    accel.use_fake_gpu(True)
    try:
        k = accel.key("demod", 10e6, "WFM")
        assert not accel.use_gpu("demod", k)                 # not measured yet
        accel.set_override("demod", "gpu")
        assert accel.use_gpu("demod", k)
    finally:
        accel.use_fake_gpu(False)


def test_balance_moves_the_split():
    _measured()
    try:
        kd = accel.key("demod", 10e6, "WFM")          # GPU 9.5 ms vs processor 10 ms
        kp = accel.key("psd", 10e6, 8192)             # GPU 5x faster
        assert accel.balance() == accel.DEFAULT_BALANCE
        assert not accel.use_gpu("demod", kd)
        accel.set_balance(3)                          # lean to the GPU
        assert accel.use_gpu("demod", kd)
        accel.set_balance(0)                          # processor first: GPU must be 2x faster
        assert not accel.use_gpu("demod", kd) and accel.use_gpu("psd", kp)
        accel.set_balance(99)
        assert accel.balance() == len(accel.BALANCE) - 1
        assert accel.gpu_job_count() == (2, 4)
        accel.reset_manual()
        assert accel.manual() == accel.Manual() and accel.gpu_job_count() == (1, 4)
    finally:
        accel.use_fake_gpu(False)


def test_manual_state_round_trip():
    import json
    accel.use_fake_gpu(True)
    try:
        accel.set_override("psd", "gpu")
        accel.set_balance(1)
        accel.set_memory_limit(40)
        saved = json.dumps(accel.manual_state())
        accel.reset_manual()
        assert accel.memory_limit_pct() == 0
        accel.load_manual_state(saved)
        assert accel.override("psd") == "gpu" and accel.balance() == 1 and accel.memory_limit_pct() == 40
        for junk in ("", "not json", "[1,2]", '{"overrides": {"psd": "maybe"}, "balance": "x", '
                                              '"mem_limit_pct": 500}', None, 7):
            accel.load_manual_state(junk)
            m = accel.manual()
            assert m.overrides == {} and m.balance == accel.DEFAULT_BALANCE and 0 <= m.mem_limit_pct <= 100
        assert "GPU on" in accel.summary()
    finally:
        accel.use_fake_gpu(False)


def test_reader_and_writers_in_threads():
    """The radio thread asks use_gpu() every block while the tuner fills the table and the
    dialog changes the manual settings: no errors, and answers stay booleans."""
    accel.use_fake_gpu(True)
    stop = threading.Event()
    errors = []

    def radio():
        n = 0
        while not stop.is_set():
            try:
                for op in accel.TASKS:
                    r = accel.use_gpu(op, accel.key(op, 10e6, 8192 if op == "psd" else ""))
                    assert isinstance(r, bool)
                n += 1
            except Exception as e:  # noqa: BLE001
                errors.append(e)
                return

    def tuner():
        i = 0
        while not stop.is_set():
            accel._decisions[accel.key("psd", 10e6, 1 << (i % 16))] = {"gpu": i % 2 == 0, "ok": True,
                                                                         "cpu_ms": 1.0, "gpu_ms": 0.5 + i % 2}
            if i % 50 == 0:
                accel._decisions.clear()
            i += 1

    def dialog():
        i = 0
        while not stop.is_set():
            accel.set_override(list(accel.TASKS)[i % 4], accel.CHOICES[i % 3])
            accel.set_balance(i % 5)
            i += 1
    ts = [threading.Thread(target=f) for f in (radio, radio, tuner, dialog)]
    try:
        for t in ts:
            t.start()
        time.sleep(0.6)
    finally:
        stop.set()
        for t in ts:
            t.join()
        accel.use_fake_gpu(False)
    assert not errors, errors


def test_cpu_monitor():
    m = sysmon.CpuMonitor()
    t_end = time.monotonic() + 0.3
    x = 0
    while time.monotonic() < t_end:
        x += 1
    app, pc = m.sample()
    assert app is not None and 0.0 <= app <= 100.0, app
    assert app > 1.0 / m.ncpu, app          # it was busy
    if sys.platform.startswith("linux"):
        assert pc is not None and 0.0 <= pc <= 100.0


def test_nvidia_smi_parsing_and_gpu_monitor():
    r = sysmon.parse_nvidia_smi("37, 1234, 8192, NVIDIA GeForce RTX 3060\n")
    assert (r.util_pct, r.mem_used_mb, r.mem_total_mb, r.name) == (37.0, 1234.0, 8192.0, "NVIDIA GeForce RTX 3060")
    assert sysmon.parse_nvidia_smi("[N/A], 10, 20").util_pct is None
    assert sysmon.parse_nvidia_smi("garbage") is None
    assert sysmon.fmt_mb(1536) == "1.5 GB" and sysmon.fmt_mb(300) == "300 MB"

    mon = sysmon.GpuMonitor(interval=0.01, reader=lambda: sysmon.GpuReading(50.0, 100.0, 1000.0, "fake", "test"))
    mon.start()
    t_end = time.monotonic() + 2
    while mon.latest is None and time.monotonic() < t_end:
        time.sleep(0.01)
    mon.stop()
    assert mon.latest is not None and mon.latest.util_pct == 50.0

    def broken():
        raise RuntimeError("driver busy")
    bad = sysmon.GpuMonitor(interval=0.001, reader=broken)
    bad.start()
    bad._thread.join(2)
    assert not bad.available and "driver busy" in bad.error


def test_desktop_icon_script():
    exe = "C:\\Users\\Zoë O'Brien-Łukasz 山田\\Apps\\HackRF Studio\\" + edition.EXE_NAME
    s = edition.shortcut_script(desktop=True, start_menu=True, exe=exe)
    assert "[Environment]::GetFolderPath('Desktop')" in s           # OneDrive-moved Desktop too
    assert "[Environment]::GetFolderPath('Programs')" in s          # Start menu
    assert "'C:\\Users\\Zoë O''Brien-Łukasz 山田\\Apps\\HackRF Studio\\" + edition.EXE_NAME + "'" in s
    assert "$l.IconLocation='C:\\Users\\Zoë O''Brien" in s and ",0'" in s
    assert f"'{edition.APP_NAME}.lnk'" in s
    s2 = edition.shortcut_script(desktop=False, start_menu=True, exe=exe)
    assert "Desktop" not in s2 and "Programs" in s2
    assert edition.shortcut_script(desktop=False, start_menu=False, exe=exe) == ""
    # the script reaches PowerShell as UTF-16, so any user name survives
    enc = base64.b64encode(s.encode("utf-16-le")).decode("ascii")
    assert base64.b64decode(enc).decode("utf-16-le") == s
    # a source run points at run_windows.bat with the app icon
    t = edition.shortcut_target()
    if not edition.is_frozen():
        assert t["target"].endswith("run_windows.bat") and t["icon"].endswith("hackrf_studio.ico,0")


def test_desktop_icon_asked_once():
    class FakeSettings(dict):
        def value(self, k, default=None, type=None):  # noqa: A002 - QSettings' name
            return self.get(k, default)

        def setValue(self, k, v):  # noqa: N802
            self[k] = v
    s = FakeSettings()
    real = os.name
    try:
        os.name = "nt"           # the decision logic only; nothing is run
        assert edition.should_offer_shortcuts(s) is True
        edition.remember_answer(s, False)
        assert edition.should_offer_shortcuts(s) is False and s[edition.DESKTOP_KEY] is False
        s2 = FakeSettings(gpu_shortcuts_asked=True)
        assert edition.should_offer_shortcuts(s2) is (not edition.IS_GPU)
    finally:
        os.name = real
    if os.name != "nt":
        assert edition.should_offer_shortcuts(FakeSettings()) is False
        assert "only made on Windows" in edition.create_shortcuts(desktop=True)
    tmp = os.environ.get("TEMP") or os.environ.get("TMP")
    if tmp:
        assert not edition.unzipped_ok(os.path.join(tmp, "Temp1_x.zip", "HackRF Studio", "HackRF Studio.exe"))
    assert not edition.unzipped_ok(os.path.join(os.sep, "dl", "HackRF-Studio.zip", "HackRF Studio.exe"))
    assert edition.unzipped_ok(os.path.join(os.sep, "apps", "HackRF Studio", "HackRF Studio.exe"))


def test_edition_seed_skips_shortcut_answer():
    assert "shortcuts_asked".startswith(edition.SHORTCUT_KEYS)
    assert "gpu_shortcuts_asked".startswith(edition.SHORTCUT_KEYS)
    assert not "gpu_enabled".startswith(edition.SHORTCUT_KEYS)


class _FakeDev:
    def __init__(self, hw=False):
        self.hw = hw
        self.freq = None
        self.corr = None

    def hasFrequencyCorrection(self, d, c):  # noqa: N802 - SoapySDR names
        return self.hw

    def setFrequencyCorrection(self, d, c, v):  # noqa: N802
        self.corr = v

    def setFrequency(self, d, c, f):  # noqa: N802
        self.freq = f


class _FakeSoapy:
    SOAPY_SDR_RX = 0


def _fake_source(hw=False):
    from hackrf_studio.sources import SoapySource
    s = object.__new__(SoapySource)
    s.dev, s._soapy, s.stream = _FakeDev(hw), _FakeSoapy, None
    s.center_freq, s.ppm, s._hw_ppm = 450e6, 0.0, False
    return s


def test_ppm_correction_in_software():
    s = _fake_source()
    s.set_ppm(10.0)
    # a clock 10 ppm fast: ask for 450 MHz / (1 + 10e-6) so it really tunes to 450 MHz
    assert abs(s.dev.freq - 450e6 / (1 + 10e-6)) < 1e-3 and abs(450e6 - s.dev.freq - 4499.955) < 0.01
    assert s.center_freq == 450e6                         # the true frequency is kept
    s.set_center_freq(100e6)
    assert abs(s.dev.freq - 100e6 / (1 + 10e-6)) < 1e-3
    s.set_ppm(0)
    assert s.dev.freq == 100e6
    s.set_ppm("junk")
    assert s.ppm == 0.0


def test_ppm_correction_by_the_driver():
    s = _fake_source(hw=True)
    s.set_ppm(-3.5)
    assert s.dev.corr == -3.5 and s.dev.freq == 450e6     # the driver corrects; no double correction


def test_ppm_through_the_engine():
    from hackrf_studio.engine import RadioEngine
    from hackrf_studio.sources import IQSource
    e = RadioEngine(None)
    e.set_ppm(5)                                          # no radio open: nothing happens
    e.source = _fake_source()
    e.set_ppm(5)
    assert e.source.ppm == 5.0
    e.source = IQSource()                                 # simulator/file sources ignore it
    e.set_ppm(5)
    assert e.error is None


def test_load_meter_widget():
    from PySide6 import QtWidgets
    from hackrf_studio.monitor_view import LoadMeter
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = LoadMeter("CPU")
    for i in range(70):
        m.push(i % 100, f"CPU {i}%", 50.0 if i % 3 else None)
    m.push(None, "CPU –")
    assert len(m.hist) == 60 and m.text.text() == "CPU –"
    m.resize(m.sizeHint())
    assert not m.grab().isNull()
    app.processEvents()


def test_first_run_starts_from_the_older_app():
    """Studio 2 copies the settings and scanner favorites of 0.x, and leaves both as they were."""
    import subprocess
    from hackrf_studio import scanlib
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmp:
        code = ("from PySide6 import QtCore as C; "
                "o=C.QSettings('HackRFStudio','HackRFStudio'); o.setValue('volume',33); o.setValue('geometry','x'); "
                "o.setValue('shortcuts_asked',True); o.sync(); "
                "from hackrf_studio import edition; s=edition.settings(); "
                "print(s.fileName()!=o.fileName(), s.value('volume'), s.value('geometry'), s.value('shortcuts_asked')); "
                "s.setValue('volume',5); print(edition.settings().value('volume'), o.value('volume'))")
        if sys.platform.startswith("linux"):    # elsewhere this would write to the user's real settings
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root,
                               env=dict(os.environ, XDG_CONFIG_HOME=tmp, HOME=tmp))
            assert r.stdout.split("\n")[:2] == ["True 33 None None", "5 33"], r.stdout + r.stderr
        old, mine = (os.path.join(tmp, a, "scanner_db.json") for a in ("HackRF Studio", "HackRF Studio 2"))
        db = scanlib.ScanDatabase()
        db.ready_lists = 7
        db.save(old)
        d2 = scanlib.ScanDatabase.load(mine)
        assert d2.ready_lists == 7 and d2.path == mine and not os.path.exists(mine)
        d2.ready_lists = 8
        d2.save()
        assert scanlib.ScanDatabase.load(mine).ready_lists == 8 and scanlib.ScanDatabase.load(old).ready_lists == 7


if __name__ == "__main__":
    t0 = time.time()
    names = [k for k in sorted(globals()) if k.startswith("test_")]
    for k in names:
        t = time.time()
        globals()[k]()
        print(f"ok  {k}  ({time.time() - t:.1f} s)")
    print(f"all {len(names)} passed in {time.time() - t0:.1f} s")
