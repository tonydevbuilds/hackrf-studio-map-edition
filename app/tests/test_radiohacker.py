"""Handing a recording to Universal Radio Hacker: finding it, the copy it gets, and the buttons."""
import json
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from hackrf_studio import radiohacker as R  # noqa: E402
from hackrf_studio.recordings_view import RecordingsView, scan_folder  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402


def recording(folder, name="iq_20261225_120000_433.9200MHz", dtype="ci8", rate=2e6, data=b"\x01\x02\x03\x04" * 100):
    base = os.path.join(str(folder), name)
    with open(base + ".sigmf-data", "wb") as f:
        f.write(data)
    with open(base + ".sigmf-meta", "w") as f:
        json.dump({"global": {"core:datatype": dtype, "core:sample_rate": rate, "core:version": "1.0.0"},
                   "captures": [{"core:sample_start": 0, "core:frequency": 433.92e6}]}, f)
    return base + ".sigmf-data"


def entry(folder):
    return [e for e in scan_folder(str(folder)) if e.playable_iq][0]


def test_the_copy_has_a_name_the_analyzer_knows_and_the_same_bytes(tmp_path):
    src = recording(tmp_path)
    out = R.prepare(entry(tmp_path), str(tmp_path / "out"))
    assert out.endswith("433.9200MHz.complex16s") and open(out, "rb").read() == open(src, "rb").read()
    assert not os.path.samefile(out, src)                       # saving in the analyzer can't change the original


@pytest.mark.parametrize("dtype,ext", [("cf32_le", ".complex"), ("ci16_le", ".complex32s"), ("cu8", ".complex16u")])
def test_other_sample_formats(tmp_path, dtype, ext):
    recording(tmp_path, dtype=dtype)
    assert R.prepare(entry(tmp_path), str(tmp_path / "out")).endswith(ext)


def test_work_already_done_on_a_copy_is_not_written_over(tmp_path):
    recording(tmp_path)
    out = R.prepare(entry(tmp_path), str(tmp_path / "out"))
    with open(out, "r+b") as f:
        f.write(b"\x7f")                                        # edited and saved in the analyzer
    assert R.prepare(entry(tmp_path), str(tmp_path / "out")) == out and open(out, "rb").read(1) == b"\x7f"
    time.sleep(0.02)
    recording(tmp_path, data=b"\x05" * 800)                     # a different recording under the same name
    again = R.prepare(entry(tmp_path), str(tmp_path / "out"))
    assert again != out and open(again, "rb").read() == b"\x05" * 800 and open(out, "rb").read(1) == b"\x7f"


def test_finding_it(tmp_path, monkeypatch):
    monkeypatch.delenv("HACKRF_STUDIO_URH", raising=False)
    monkeypatch.setattr(R, "_has_urh", lambda: False)
    monkeypatch.setattr(R.shutil, "which", lambda name: None)
    monkeypatch.setattr(R, "_installed", lambda: None)
    assert R.find() is None
    py = tmp_path / "python.exe"
    py.write_bytes(b"")
    monkeypatch.setenv("HACKRF_STUDIO_URH", str(py))
    assert R.find() == R.Hacker(str(py), True)
    monkeypatch.delenv("HACKRF_STUDIO_URH")
    monkeypatch.setattr(R.shutil, "which", lambda name: "/opt/urh" if name == "urh" else None)
    assert R.find() == R.Hacker("/opt/urh", False)


def test_the_command_and_its_own_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_PLUGIN_PATH", "ours")
    monkeypatch.setenv("PYTHONPATH", "ours")
    cmd = R.command(R.Hacker("/x/env-urh/python.exe", True), "/r/a.complex16s", 2e6, 433.92e6)
    assert cmd[0] == "/x/env-urh/python.exe" and cmd[1] == "-I" and cmd[2].endswith("radiohacker_open.py")
    assert cmd[3:] == ["/r/a.complex16s", "2000000.0", "433920000.0"]
    env = R.environment(R.Hacker("/x/env-urh/python.exe", True))
    assert "QT_PLUGIN_PATH" not in env and "PYTHONPATH" not in env
    assert env["PATH"].split(os.pathsep)[0] == os.path.dirname("/x/env-urh/python.exe")
    assert R.command(R.Hacker("/opt/urh", False), "/r/a.complex16s", 2e6, None) == ["/opt/urh"]


def test_the_recordings_tab_offers_it_for_one_recording_only(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    recording(tmp_path)
    (tmp_path / "notes.log").write_text("x")
    v = RecordingsView(QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat), lambda: str(tmp_path))
    v.refresh(force=True)
    got = []
    v.radioHackerRequested.connect(got.append)
    assert not v.hack_act.isEnabled()
    v.select_path(str(tmp_path / "notes.log"))
    app.processEvents()
    assert not v.hack_act.isEnabled()
    v.select_path(str(tmp_path / "iq_20261225_120000_433.9200MHz.sigmf-data"))
    app.processEvents()
    assert v.hack_act.isEnabled()
    v.hack_act.trigger()
    assert got and got[0].rate == 2e6


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")
def test_the_app_hands_it_the_recording_and_lets_go_of_the_radio(tmp_path, monkeypatch):
    from test_assistant import _win
    app, w = _win()
    out = tmp_path / "argv.txt"
    fake = tmp_path / "python"                       # stands in for the analyzer's Python
    fake.write_text(f'#!/bin/sh\necho "$@" > "{out}.part"; mv "{out}.part" "{out}"; echo RADIOHACKER-READY\n')
    fake.chmod(0o755)
    monkeypatch.setenv("HACKRF_STUDIO_URH", str(fake))
    monkeypatch.setattr(R, "folder", lambda: str(tmp_path / "copies"))
    recording(tmp_path)
    w.start_btn.setChecked(True)
    w.recordings.radioHackerRequested.emit(entry(tmp_path))
    end = time.time() + 10
    while time.time() < end and not out.exists():
        app.processEvents()
        time.sleep(0.02)
    args = out.read_text().split()
    assert args[-3].endswith(".complex16s") and args[-2:] == ["2000000.0", "433920000.0"]
    assert not w.start_btn.isChecked()


def test_it_is_in_the_tools_menu_and_says_so_when_it_is_missing(monkeypatch):
    from test_assistant import _win
    _app, w = _win()
    said = []
    monkeypatch.setattr(R, "find", lambda: None)
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *a: said.append(a[2])))
    tools = [m for m in w.menuBar().actions() if m.text() == "&Tools"][0].menu()
    [a for a in tools.actions() if "Universal Radio Hacker" in a.text()][0].trigger()
    assert said and "START HERE" in said[0]


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")
@pytest.mark.parametrize("script,complains", [("echo RADIOHACKER-READY; sleep 3", False), ("echo no window; exit 3", True)])
def test_a_box_shows_while_it_opens_and_a_failure_is_shown(tmp_path, monkeypatch, script, complains):
    from test_assistant import _win
    app, w = _win()
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\nsleep 0.6; {script}\n")
    fake.chmod(0o755)
    monkeypatch.setenv("HACKRF_STUDIO_URH", str(fake))
    monkeypatch.setattr(R, "folder", lambda: str(tmp_path / "copies"))
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a: said.append(a[2])))
    w.open_radio_hacker()
    box = w._hacker_box
    assert box.isVisible() and "Universal Radio Hacker" in box.labelText()
    end = time.time() + 10
    while time.time() < end and box.isVisible():
        app.processEvents()
        time.sleep(0.02)
    assert not box.isVisible()
    assert (said and "no window" in said[0]) if complains else not said


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")
def test_clicking_again_while_it_opens_does_not_start_a_second_one(tmp_path, monkeypatch):
    from test_assistant import _win
    app, w = _win()
    fake, count = tmp_path / "python", tmp_path / "count"
    fake.write_text(f'#!/bin/sh\necho x >> "{count}"; sleep 0.5; echo RADIOHACKER-READY; sleep 1\n')
    fake.chmod(0o755)
    monkeypatch.setenv("HACKRF_STUDIO_URH", str(fake))
    monkeypatch.setattr(R, "folder", lambda: str(tmp_path / "copies"))
    w.open_radio_hacker()
    w.open_radio_hacker()
    end = time.time() + 10
    while time.time() < end and w._hacker_box.isVisible():
        app.processEvents()
        time.sleep(0.02)
    assert count.read_text().split() == ["x"] and not w._hacker_box.isVisible()
