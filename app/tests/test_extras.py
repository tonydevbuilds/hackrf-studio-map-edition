"""Self-tests for macros, plugins, the overnight log, the mystery signal and the phone's part of them
(no radio needed).

    python -m pytest -q tests/test_extras.py      or      python tests/test_extras.py
"""
import csv
import datetime as dt
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["APPDATA"] = os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp()
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from hackrf_studio import macros as M  # noqa: E402
from hackrf_studio import nightlog as N  # noqa: E402
from hackrf_studio import plugins as P  # noqa: E402
from hackrf_studio.decoders.hub import DecoderHub  # noqa: E402
from hackrf_studio.dsp import AUDIO_RATE, Demodulator  # noqa: E402
from hackrf_studio.webremote import validate_command  # noqa: E402


# ---- macros -----------------------------------------------------------------------------
def test_macro_file():
    path = os.path.join(tempfile.mkdtemp(), "macros.json")
    assert M.load(path) == []
    a = M.Macro("Weather", "Ctrl+1", 162.55e6, "NFM", 12500.0, 2e6, 24, 30, False, -60, 40, ["SAME"])
    b = M.Macro("Planes", receiver="adsb")
    M.save(path, [a, b])
    assert M.load(path) == [a, b]
    with open(path, "w") as f:
        f.write('[{"name":"x","freq":"abc"}, 5, {"name":"ok","freq":100000000,"lna":true,"key":7}, {"freq":1e8}]')
    got = M.load(path)
    assert [m.name for m in got] == ["ok"] and got[0].lna == 16 and got[0].key == ""
    with open(path, "w") as f:
        f.write("{broken")
    assert M.load(path) == []
    assert M.free_key([a]) == "Ctrl+2" and M.free_key([a], {"Ctrl+2"}) == "Ctrl+3"


# ---- plugins ----------------------------------------------------------------------------
def _plugin(text, name="p.py"):
    d = tempfile.mkdtemp()
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        f.write(text)
    return P.find(d)[0]


def _run(hub, blocks, tone=1750.0):
    dem = Demodulator(2e6, "NFM", 0.0)
    n = 40000
    t = np.arange(n * blocks) / 2e6
    iq = 0.5 * np.exp(1j * (3000.0 / tone) * np.sin(2 * np.pi * tone * t)).astype(np.complex64)
    for i in range(blocks):
        audio = dem.process(iq[i * n:(i + 1) * n])
        hub.process(dem, audio)
    return [(k, text) for _t, k, text, _kw in hub.take_events()]


def test_plugin_example_decodes():
    d = tempfile.mkdtemp()
    P.write_example(d)
    f, = P.find(d)
    hub = DecoderHub()
    p = P.load(f.path, f.sha)
    hub.add_plugin(p)
    hub.set_enabled({p.key})
    assert _run(hub, 50) == [("Tone 1750", "Tone heard")]
    hub.remove_plugin(p.key)
    assert _run(hub, 5) == [] and not hub.active


def test_plugin_inputs():
    seen = {}
    for kind in P.INPUTS:
        f = _plugin(f"INPUT='{kind}'\nMODES='NFM'\nclass Decoder:\n    def __init__(s,rate,emit): s.r,s.e=rate,emit\n"
                    "    def process(s,x):\n        s.e(f'{s.r:.0f} {x.dtype.kind}')\n        x[:]=0\n")
        hub = DecoderHub()
        p = P.load(f.path, f.sha)
        hub.add_plugin(p)
        hub.set_enabled({p.key})
        seen[kind] = _run(hub, 2)[-1][1]
    assert seen["audio"] == f"{AUDIO_RATE:.0f} f" and seen["iq"].endswith(" c") and seen["fm"].endswith(" f"), seen


def test_bad_plugins_are_stopped():
    for text, why in (("class Decoder: pass", "process"), ("1/0", "ZeroDivisionError"), ("def (", "SyntaxError"),
                      ("MODES={'XX'}\nclass Decoder:\n    def process(s,x): pass", "MODES")):
        f = _plugin(text)
        try:
            P.load(f.path, f.sha)
            raise AssertionError(text)
        except P.PluginError as e:
            assert why in str(e), (text, e)
    body = "class Decoder:\n    def __init__(s,r,e): pass\n    def process(s,x): "
    for do, why in (("raise ValueError('boom')", "boom"), ("import time; time.sleep(0.03)", "too slow")):
        f = _plugin(body + do)
        hub = DecoderHub()
        p = P.load(f.path, f.sha)
        hub.add_plugin(p)
        hub.set_enabled({p.key})
        if "slow" in why:
            hub._build(Demodulator(2e6, "NFM", 0.0))
            hub._built_for = None
        ev = _run(hub, 260 if "slow" in why else 5)
        assert len(ev) == 1 and ev[0][0] == "Error" and why in ev[0][1], ev


def test_a_changed_plugin_needs_a_new_yes():
    st = QtCore.QSettings(os.path.join(tempfile.mkdtemp(), "s.ini"), QtCore.QSettings.IniFormat)
    f = _plugin("class Decoder:\n    def process(s,x): pass")
    P.allow(st, f, True)
    assert P.allowed(st) == {f.file: f.sha}
    with open(f.path, "a") as fh:
        fh.write("\nX = 1\n")
    try:
        P.load(f.path, P.allowed(st)[f.file])
        raise AssertionError("loaded a changed file")
    except P.PluginError as e:
        assert "changed" in str(e)
    P.allow(st, f, False)
    assert P.allowed(st) == {}


def test_guide_shows_the_real_example():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "PLUGINS.md"), encoding="utf-8") as f:
        assert P.EXAMPLE in f.read()


# ---- overnight log -------------------------------------------------------------------------
def test_night_times():
    now = dt.datetime(2026, 12, 24, 22, 30).timestamp()
    assert dt.datetime.fromtimestamp(N.next_time(7, 0, now)) == dt.datetime(2026, 12, 25, 7, 0)
    assert dt.datetime.fromtimestamp(N.next_time(23, 0, now)) == dt.datetime(2026, 12, 24, 23, 0)
    r = N.Rotation(["a", "b"], 10, now)
    assert [r.current(now + m * 60) for m in (0, 9, 10, 19, 20)] == ["a", "a", "b", "b", "a"]
    assert N.Rotation([], 10, now).current(now) is None


def test_night_log_and_summary():
    now = dt.datetime(2026, 12, 24, 22, 0).timestamp()
    log = N.NightLog(tempfile.mkdtemp(), now + 9 * 3600, now)
    log.seen("aircraft", "A1", "UAL1", "30,000 ft", now - 100)           # from before the log
    assert log.headline() == "Nothing was heard."
    for i in range(6):
        log.seen("aircraft", f"A{i}", f"UAL{i}", "", now + 3600 + i)
    log.seen("aircraft", "A1", "UAL1", "31,000 ft", now + 5000)
    log.seen("alert", "x", "<b>Plane</b> squawks 7700", "", now + 60)
    log.seen("decoded", "f", "=HYPERLINK(1)", "two\nlines", now + 70, again=True)
    assert log.headline() == "Heard 1 alert, 6 aircraft and 1 decoded message."
    title, lines = log.sections()[1]
    assert title == "Aircraft: 6 (busiest hour from 11 PM, 6 new)", title
    assert lines[0].startswith("UAL1: 31,000 ft (11:00 PM to 11:23 PM)"), lines
    assert "<b>Plane" not in log.html() and "&lt;b&gt;Plane" in log.html()
    assert not log.tick(now + 100) and log.tick(now + 9 * 3600)
    log.close()
    assert "6 aircraft" in open(os.path.join(log.folder, "summary.html"), encoding="utf-8").read()
    with open(os.path.join(log.folder, "log.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1 + 6 + 1 + 1 and rows[-1][2:] == ["'=HYPERLINK(1)", "two lines"], rows


def test_strong_signals_are_found_once():
    now = time.time()
    log = N.NightLog(tempfile.mkdtemp(), now + 3600, now)
    rng = np.random.default_rng(1)
    for k in range(20):
        p = -90 + rng.normal(0, 1.0, 4096)
        p[2048] = -20                                      # the radio's own spike
        p[1000:1010] = -40                                 # a station, all the time
        if k == 5:
            p[3000] = -30                                  # one crackle
        log.spectrum(p, 100e6, 2e6, now + k)
    got = list(log.heard["signal"].values())
    assert len(got) == 1 and got[0].name.startswith("99.4") or got[0].name.startswith("99.5"), got
    assert len(got) == 1 and got[0].count >= 15
    log.close()


# ---- the phone ------------------------------------------------------------------------------
def test_phone_commands():
    macros = ["A", "B"]
    v = lambda **m: validate_command(m, macros=macros)  # noqa: E731
    assert v(cmd="mystery", junk=1) == {"cmd": "mystery"} and v(cmd="snap") == {"cmd": "snap"}
    assert v(cmd="macro", index=1, name="B") == {"cmd": "macro", "index": 1, "name": "B"}
    for bad in (dict(index=0, name="B"), dict(index=5, name="B"), dict(index=-1, name="B"), dict(index=True, name="B"),
                dict(name="A")):
        assert v(cmd="macro", **bad) is None, bad
    assert v(cmd="night", on=True) == {"cmd": "night", "on": True} and v(cmd="night", on=1) is None
    assert v(cmd="transmit", on=True) is None             # the phone can never send


# ---- all of it in the app ------------------------------------------------------------------
def test_in_the_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    docs = tempfile.mkdtemp()
    P.folder = lambda: docs
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No)
    from hackrf_studio.app import MainWindow
    before = os.environ.get("HACKRF_STUDIO_NO_SHORTCUTS")
    os.environ["HACKRF_STUDIO_NO_SHORTCUTS"] = "1"
    try:
        _use_the_app(MainWindow(), app, docs)
    finally:                                                # other test files in the same run look at it
        os.environ.pop("HACKRF_STUDIO_NO_SHORTCUTS")
        if before is not None:
            os.environ["HACKRF_STUDIO_NO_SHORTCUTS"] = before


def _use_the_app(w, app, docs):
    w.dir_edit.setText(tempfile.mkdtemp())
    w.macros.clear()
    w._macros_path = os.path.join(tempfile.mkdtemp(), "macros.json")

    def spin(s, until=lambda: False):
        end = time.time() + s
        while time.time() < end and not until():
            app.processEvents()
            time.sleep(0.01)

    w.src_combo.setCurrentIndex(w.src_combo.findData("sim"))
    w.start_btn.setChecked(True)
    # macro there and back
    w.freq_box.setValue(162.55)
    w.mode_combo.setCurrentText("NFM")
    w._set_gains(24, 30, False)
    w.sq[1].setValue(-70)
    w.decoders.set_selection({"SAME"}, force=True)
    m = w.add_macro("Weather")
    assert m.key == "Ctrl+1" and m.squelch == -70 and m.decoders == ["SAME"], m
    w.mode_combo.setCurrentText("WFM")
    w.freq_box.setValue(100.1)
    w._set_gains(16, 20, False)
    w.sq[1].setValue(-120)
    act, = [a for a in w.macro_menu.actions() if a.text() == "Weather"]
    assert act.shortcut().toString() == "Ctrl+1"
    act.trigger()
    assert abs(w.freq_box.value() - 162.55) < 1e-6 and w.mode_combo.currentText() == "NFM"
    assert w._gains()[:2] == (24, 30) and w.sq[1].value() == -70 and w.decoders.enabled() == {"SAME"}
    assert M.load(w._macros_path) == [m]
    from hackrf_studio.macros_view import MacrosDialog
    d = MacrosDialog(w, w.macros, w.REMOTE_RECEIVERS, w._keys_in_use)
    d.set_key(m, "S")                                       # the app's own Snap key
    assert m.key == "Ctrl+1" and "already used" in d.msg.text()
    d.set_key(m, "Ctrl+5")
    assert m.key == "Ctrl+5"

    # plugin on, listed in the Decoders tab, off again
    P.write_example(docs)
    f, = P.find(docs)
    assert w._switch_plugin(f, True) == "" and "plugin:example_tone.py" in w.decoders.checks
    w.decoders.checks["plugin:example_tone.py"].setChecked(True)
    assert "plugin:example_tone.py" in w.engine.decoders.enabled
    from hackrf_studio.plugins_view import PluginsDialog
    pd = PluginsDialog(w, w.settings, lambda: w.engine.decoders.plugins, w._switch_plugin, docs)
    assert pd.list.item(0).checkState() == QtCore.Qt.Checked
    assert w._switch_plugin(f, False) == "" and "plugin:example_tone.py" not in w.decoders.checks
    assert not w.engine.decoders.plugins

    # mystery signal
    w.freq_box.setValue(100.1)
    spin(1.0)
    w.on_mystery(quiet=True)
    spin(8.0, lambda: "MHz: " in w._mystery_text or "Nothing" in w._mystery_text)
    assert "% sure)" in w._mystery_text and "Find FM" not in w._mystery_text, w._mystery_text
    first = w._mystery_text
    w.on_mystery()
    spin(8.0, lambda: "MHz: " in w._mystery_text and w._mystery_text != first or "Nothing" in w._mystery_text)
    assert w._mystery_text != first
    if getattr(w, "_mystery_box", None) is not None:
        w._mystery_box.close()

    # overnight: two jobs taking turns, problems logged instead of shown, summary at the end
    assert w.start_night(time.time() + 3600, ["adsb", "sensors"], 1)
    log = w.night
    assert w._remote_running()["adsb"] and w.engine.source is not None
    w._tell("Something", "went wrong")                      # would block all night as a message box
    w._apply_remote({"cmd": "macro", "index": 0, "name": "Weather"})
    assert w._remote_running()["adsb"]                      # a macro doesn't break into the log
    w._night_turns.start -= 60
    w._tick_night()
    assert w._remote_running()["sensors"] and not w._remote_running()["adsb"]
    w.start_btn.setChecked(False)                           # the radio dropped out
    w._night_retry = 0
    w._tick_night()
    assert w.engine.source is not None and w._remote_running()["sensors"]
    st = w._extras_state()
    assert st["night"]["on"] and st["macros"] == ["Weather"]
    log.until = time.time()
    w._tick_night()
    assert w.night is None and "2 problems" in log.headline(), log.headline()
    assert os.path.isfile(os.path.join(log.folder, "summary.html")) and not w._remote_running()["sensors"]
    assert "Something" in w._night_dialog.text.toPlainText()
    w._night_dialog.close()
    from hackrf_studio.night_view import NightDialog
    nd = NightDialog(w, w.night_jobs(), w.settings)
    nd.list.item(0).setCheckState(QtCore.Qt.Checked)
    nd._start()
    assert w.start_night() and w._night_job == "adsb"      # as the phone starts it
    w.close()
    assert w.night is None


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t:.1f} s)", flush=True)
    print(f"all passed in {time.time() - t0:.1f} s", flush=True)
    os._exit(0)
