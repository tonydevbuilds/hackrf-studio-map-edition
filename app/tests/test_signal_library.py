"""My signals (Tony): save an identified signal under a name, and the identifier recognises it next time,
learning from every example saved. Only the shape is kept, never codes or anything decoded."""
import csv
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

from hackrf_studio import sigid, siglib  # noqa: E402
from hackrf_studio.siglib import Library, Signal  # noqa: E402

FS = 2e6


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# synthetic signals (like tests/test_v07tools.py)
# --------------------------------------------------------------------------
def _noise(n, rng, db=-60.0):
    a = 10 ** (db / 20) / np.sqrt(2)
    return (a * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def _remote_burst(rng, f0, short_us=250, long_us=750, gap_us=500, n_bits=40):
    """A key-fob-like burst: pulse-width coded on/off keying (random bits each time)."""
    parts = []
    for b in rng.integers(0, 2, n_bits):
        parts.append(np.ones(int(FS * (long_us if b else short_us) * 1e-6)))
        parts.append(np.zeros(int(FS * gap_us * 1e-6)))
    env = np.concatenate(parts)
    return (0.3 * env * np.exp(2j * np.pi * f0 / FS * np.arange(env.size))).astype(np.complex64)


def remote(seed, center=433.82e6, f0=100e3, **kw):
    rng = np.random.default_rng(seed)
    x = np.concatenate([_noise(50000, rng), _remote_burst(rng, f0, **kw), _noise(50000, rng),
                        _remote_burst(rng, f0, **kw)])
    return x + _noise(x.size, rng), center, center + f0


def fsk_sensor(seed, center=433.82e6, f0=100e3, baud=4800, dev=20e3):
    rng = np.random.default_rng(seed)
    sps = int(round(FS / baud))
    m = np.repeat(rng.integers(0, 2, 400) * 2 - 1.0, sps)
    x = (0.3 * np.exp(1j * 2 * np.pi * np.cumsum(f0 + dev * m) / FS)).astype(np.complex64)
    x = np.concatenate([_noise(40000, rng), x, _noise(40000, rng)])
    return x + _noise(x.size, rng), center, center + f0


def ident(sig, lib=None):
    x, center, f = sig
    return sigid.identify(x, FS, center, f, presets=[], library=lib)


# --------------------------------------------------------------------------
# the library (no Qt)
# --------------------------------------------------------------------------
def test_fingerprint_is_shape_only():
    res = ident(remote(1))
    fp = siglib.fingerprint(res)
    allowed = set(siglib.SHAPE_KEYS) | set(siglib.FEATURE_KEYS) | {"subtype", "deviation_hz", "levels",
                                                                     "cp_symbol_us"}
    assert set(fp) <= allowed and fp["modulation"] == "OOK" and fp["bursty"] is True
    assert abs(fp["freq"] - 433.92e6) < 2e3 and fp["bandwidth_hz"] > 0 and fp["baud"]
    # whatever else a result carries never gets in: guesses, notes, and anything payload-like
    bad = dict(res, payload="A1B2C3", bits="0101", code=0x5A5A, tag_id="12345678", text="hello",
               candidates=[{"name": "Key fob 0x5A5A"}], notes=["code 5A5A"], presets=["My car"],
               detail="key 0x5A5A", features=dict(res["features"], key_code=1234, payload=7))
    fp2 = siglib.fingerprint(bad)
    assert set(fp2) <= allowed
    assert "5A5A" not in json.dumps(fp2).upper() and "DEADBEEF" not in json.dumps(fp2)
    assert not ({"payload", "bits", "code", "tag_id", "text", "candidates", "notes", "presets", "detail",
                 "key_code"} & set(fp2))
    f = siglib.fingerprint(ident(fsk_sensor(1)))
    assert f["modulation"] == "2-FSK" and abs(f["deviation_hz"] - 20e3) < 2e3 and f["levels"] == 2


def test_saved_signal_goes_to_the_top_and_learns():
    with tempfile.TemporaryDirectory() as d:
        lib = Library(os.path.join(d, "my_signals.json"))
        before = ident(remote(1), lib)
        assert not before["candidates"][0]["name"].startswith("Looks like")
        lib.add("Garage door", before)
        assert len(lib.get("garage  DOOR").examples) == 1            # names: any case or spacing
        lib.add("Garage door", ident(remote(2), lib))               # same name: one more example
        lib.add("Weather sensor", ident(fsk_sensor(11), lib))
        assert lib.names() == ["Garage door", "Weather sensor"] and len(lib.get("Garage door").examples) == 2
        r = ident(remote(3), lib)
        top = r["candidates"][0]
        assert top["name"] == "Looks like your saved signal 'Garage door'", r["candidates"]
        assert top["closeness"] >= siglib.MATCH_MIN and top["confidence"] >= r["candidates"][1]["confidence"]
        assert "close to your 2 examples" in top["reason"] and "OOK" in top["reason"]
        assert r["my_signal"]["name"] == "Garage door" and r["my_signal"]["examples"] == 2
        assert "Looks like your saved signal 'Garage door'" in sigid.summary_line(r) and "close)" in \
            sigid.summary_line(r)
        assert len(r["candidates"]) <= 8 and len({c["name"] for c in r["candidates"]}) == len(r["candidates"])
        # the FSK sensor at the same frequency is told apart, and so is the remote's twin on 315 MHz
        r = ident(fsk_sensor(12), lib)
        assert r["candidates"][0]["name"] == "Looks like your saved signal 'Weather sensor'"
        assert not any("Garage door" in c["name"] for c in r["candidates"])
        r = ident(remote(4, center=314.9e6), lib)
        assert not any(c["name"].startswith("Looks like") for c in r["candidates"]) and "my_signal" not in r
        # a different signal shape at the same frequency doesn't match well
        assert lib.get("Weather sensor").compare(siglib.fingerprint(ident(fsk_sensor(13, baud=9600))))[0] < \
            lib.get("Weather sensor").compare(siglib.fingerprint(ident(fsk_sensor(14))))[0]
        # the file holds the examples; reading it back matches the same way
        again = Library(lib.path)
        assert again.names() == lib.names() and ident(remote(5), again)["candidates"][0]["name"].endswith(
            "'Garage door'")


def test_matching_uses_average_and_spread():
    def fp(bw, f=433.92e6):
        return {"freq": f, "bandwidth_hz": bw, "modulation": "OOK", "bursty": True, "baud": 2000.0}
    one = Signal("A", [fp(20e3)])
    many = Signal("B", [fp(12e3), fp(20e3), fp(33e3)])          # this one varies: it has learnt that
    assert one.compare(fp(20e3))[0] > 0.95
    assert one.compare(fp(45e3))[0] < siglib.MATCH_MIN <= many.compare(fp(45e3))[0]
    tight = Signal("C", [fp(20e3), fp(20.2e3), fp(19.9e3)])
    assert tight.compare(fp(20e3))[0] > 0.95 and tight.compare(fp(40e3))[0] < 0.6
    assert one.compare(fp(20e3, f=433.92e6 + 2e6))[0] < 0.2         # another channel: no
    near = one.compare(fp(20e3, f=433.92e6 + 8e3))[0]
    assert 0.6 < near < one.compare(fp(20e3))[0]
    other_mod = dict(fp(20e3), modulation="2-FSK")
    assert one.compare(other_mod)[0] < one.compare(fp(20e3))[0] - 0.2


def test_rename_merge_delete_export_and_file():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "my_signals.json")
        lib = Library(path)
        r1, r2 = ident(remote(1)), ident(fsk_sensor(2))
        lib.add("Gate", r1)
        lib.add("Sensor", r2)
        lib.add("Sensor 2", r2)
        lib.rename("Gate", "Front gate")
        assert lib.names() == ["Front gate", "Sensor", "Sensor 2"]
        lib.rename("sensor 2", "SENSOR")                            # onto a saved name: put together
        assert lib.names() == ["Front gate", "Sensor"] and len(lib.get("Sensor").examples) == 2
        assert lib.delete("front gate") and not lib.delete("nope") and lib.names() == ["Sensor"]
        data = _read_json(path)
        assert data["version"] == 1 and [s["name"] for s in data["signals"]] == ["Sensor"]
        lib.export(os.path.join(d, "x.json"))
        assert _read_json(os.path.join(d, "x.json"))["signals"][0]["name"] == "Sensor"
        lib.export(os.path.join(d, "x.csv"))
        with open(os.path.join(d, "x.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0][:5] == ["name", "saved", "freq_mhz", "bandwidth_khz", "modulation"]
        assert len(rows) == 3 and rows[1][0] == "Sensor" and rows[1][4] == "2-FSK"
        # a hand-edited file can't smuggle decoded data in, and a broken one doesn't stop anything
        data["signals"][0]["examples"][0]["payload"] = "DEADBEEF"
        data["signals"][0]["examples"][0]["modulation"] = "2-FSK"
        data["signals"].append({"name": "", "examples": []})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        back = Library(path)
        assert back.names() == ["Sensor"] and "payload" not in back.signals[0].examples[0]
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        assert Library(path).signals == []
        for n in range(siglib.MAX_EXAMPLES + 5):
            lib.add("Lots", r1)
        assert len(lib.get("Lots").examples) == siglib.MAX_EXAMPLES


def test_nothing_to_save():
    rng = np.random.default_rng(3)
    r = sigid.identify(_noise(1 << 16, rng), FS, 433.82e6, 433.92e6, presets=[])
    assert siglib.can_save(r)
    lib = Library()
    try:
        lib.add("Noise", r)
        raise AssertionError("noise was saved")
    except ValueError:
        pass
    try:
        lib.add("   ", ident(remote(1)))
        raise AssertionError("a blank name was saved")
    except ValueError:
        pass
    assert lib.match(r) == [] and lib.promote(r, [{"name": "x", "confidence": 0.5}])[0]["name"] == "x"


# --------------------------------------------------------------------------
# the identify result, the My signals list and the History tab (Qt)
# --------------------------------------------------------------------------
_APP = None


def _app():
    from PySide6 import QtWidgets
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])     # outlives the widgets
    return _APP


def test_result_dialog_save_and_my_signals():
    from PySide6 import QtWidgets
    from hackrf_studio import siglib_view as V
    _app()
    real_choose, real_item = V._choose, QtWidgets.QInputDialog.getItem
    real_exec = V.LibraryDialog.exec
    try:
        with tempfile.TemporaryDirectory() as d:
            lib = Library(os.path.join(d, "my_signals.json"))
            res = ident(remote(1), lib)
            pressed = {}

            def choose(label):
                def pick(box):
                    pressed["text"] = box.text()
                    b = next(b for b in box.buttons() if b.text() == label)
                    pressed["enabled"] = b.isEnabled()
                    return b if b.isEnabled() else None        # a greyed-out button can't be pressed
                return pick
            asked = []

            def get_item(_parent, _title, _label, items, _cur, editable):
                asked.append(list(items))
                assert editable
                return "Garage door", True
            QtWidgets.QInputDialog.getItem = staticmethod(get_item)
            V._choose = choose("Save to My signals…")
            said = []
            V.show_result(None, res, lib, notify=said.append)
            assert pressed["enabled"] and "ISM sensor" in pressed["text"]
            assert lib.names() == ["Garage door"] and said == ["Saved to My signals as 'Garage door'."]
            # next time: it says so, with a star and how close, and offers that name to add an example
            res2 = ident(remote(2), lib)
            V.show_result(None, res2, lib, notify=said.append)
            assert "★  Looks like your saved signal 'Garage door':" in pressed["text"]
            assert asked[-1][0] == "Garage door"
            assert said[-1] == "Added another example of 'Garage door' to My signals (2 examples)."
            # noise can't be saved
            rng = np.random.default_rng(5)
            V.show_result(None, sigid.identify(_noise(1 << 16, rng), FS, 433.82e6, 433.92e6, presets=[]), lib)
            assert not pressed["enabled"]
            # My signals… opens the list
            opened = []
            V.LibraryDialog.exec = lambda self: opened.append(self) or 0
            V._choose = choose("My signals…")
            V.show_result(None, res2, lib)
            assert opened and opened[0].table.rowCount() == 1
    finally:
        V._choose, QtWidgets.QInputDialog.getItem = real_choose, real_item
        V.LibraryDialog.exec = real_exec


def test_library_dialog():
    from hackrf_studio import siglib_view as V
    _app()
    with tempfile.TemporaryDirectory() as d:
        lib = Library(os.path.join(d, "my_signals.json"))
        dlg = V.LibraryDialog(None, lib)
        assert dlg.table.rowCount() == 0 and not dlg.del_btn.isEnabled() and "Nothing saved" in dlg.note.text()
        lib.add("Gate", ident(remote(1)))
        lib.add("Gate", ident(remote(2)))
        lib.add("Sensor", ident(fsk_sensor(3)))
        dlg.fill()
        assert dlg.note.text() == "" and dlg.del_btn.isEnabled()
        cells = [dlg.table.item(0, c).text() for c in range(dlg.table.columnCount())]
        assert cells[:2] == ["Gate", "2"] and cells[2].startswith("433.92") and cells[4] == "OOK"
        assert cells[5].endswith("Bd") and cells[6] == "bursts"
        dlg.table.selectRow(1)
        assert dlg.selected_name() == "Sensor"
        dlg.rename("Sensor", "Weather station")
        assert lib.names() == ["Gate", "Weather station"] and dlg.selected_name() == "Weather station"
        dlg.rename("Weather station", "gate")
        assert lib.names() == ["Gate"] and "Put together" in dlg.note.text()
        dlg.export(os.path.join(d, "out.csv"))
        assert os.path.exists(os.path.join(d, "out.csv")) and "Exported 1" in dlg.note.text()
        dlg.delete("Gate")
        assert lib.names() == [] and dlg.table.rowCount() == 0
        assert V.library_file().endswith(siglib.FILE_NAME)


def test_history_tab_button_and_identify_use_my_signals():
    from hackrf_studio import scrubback as S, siglib_view as V
    _app()
    real_lib, real_exec = V._LIB, V.LibraryDialog.exec
    try:
        with tempfile.TemporaryDirectory() as d:
            V._LIB = Library(os.path.join(d, "my_signals.json"))
            x, center, f = remote(1, center=433.92e6, f0=200e3)
            V._LIB.add("Doorbell", ident((x, center, f)))
            import time
            b = S.ScrubBuffer(minutes=2, iq_seconds=5)
            now = time.time()
            for i in range(90):
                b.push(np.full(512, -95.0, np.float32), center, FS, now - 3 + i / 30)
            b.push_iq(x[:int(FS * 3)], center, FS, now - x.size / FS)
            v = S.ScrubBackView(b, None, folder=d)
            assert v.btn_lib.text() == "📚 My signals…"
            v.set_pick(now - x.size / FS / 2, f)
            v.dur.setValue(x.size / FS * 0.9)
            v.bw.setValue(200.0)
            got = []
            v.identified.connect(got.append)
            res = v.identify_pick()
            assert res and res["candidates"][0]["name"] == "Looks like your saved signal 'Doorbell'", \
                res["candidates"][:2]
            assert "Doorbell" in v.status.text() and got
            V.LibraryDialog.exec = lambda self: 0
            dlg = v.open_library()
            assert dlg.table.item(0, 0).text() == "Doorbell"
            v.close()
    finally:
        V._LIB, V.LibraryDialog.exec = real_lib, real_exec


def test_main_window_identify_result():
    from PySide6 import QtWidgets
    from hackrf_studio import siglib_view as V
    _app()
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No)
    from hackrf_studio.app import MainWindow
    real_lib, real_choose = V._LIB, V._choose
    try:
        with tempfile.TemporaryDirectory() as d:
            V._LIB = Library(os.path.join(d, "my_signals.json"))
            w = MainWindow()
            shown = []
            V._choose = lambda box: shown.append(box.text()) or None
            res = ident(remote(1), V._LIB)
            w._show_identified(res)
            assert shown and sigid.summary_line(res) in shown[0]
            w.close()
    finally:
        V._LIB, V._choose = real_lib, real_choose


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
    print("all passed")
