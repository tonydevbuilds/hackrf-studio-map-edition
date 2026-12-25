"""Starting from a desktop icon: the environment it sets, the icons themselves, and what you see if it fails."""
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from hackrf_studio import edition, launch as L  # noqa: E402

posix = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")


def home(tmp_path, urh=True):
    (tmp_path / "env-gpu").mkdir()
    (tmp_path / "env-urh").mkdir()
    (tmp_path / "app" / "packaging" / "icons").mkdir(parents=True)
    if urh:
        (tmp_path / "ready-urh.txt").write_text("ready")
    return str(tmp_path)


def test_the_environment_is_the_one_start_here_made(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "rest")
    h = home(tmp_path)
    env = L.environment(os.path.join(h, "env-gpu"))
    first = env["PATH"].split(os.pathsep)
    assert first[0] == os.path.join(h, "env-gpu") and first[-1] == "rest"
    assert os.path.join(h, "env-gpu", "Library", "bin") in first
    assert env["CONDA_PREFIX"] == os.path.join(h, "env-gpu") and env["HACKRF_STUDIO_EDITION"] == "gpu"
    assert env["HACKRF_STUDIO_URH"] == os.path.join(h, "env-urh", "python.exe")


def test_radio_hacker_is_only_named_when_it_is_installed(tmp_path, monkeypatch):
    monkeypatch.delenv("HACKRF_STUDIO_URH", raising=False)
    assert "HACKRF_STUDIO_URH" not in L.environment(os.path.join(home(tmp_path, urh=False), "env-gpu"))


def test_the_icons(tmp_path):
    h = home(tmp_path)
    one, two = L.shortcuts(h)
    assert one["name"] == "HackRF Studio Map Edition" and two["name"] == "Radio Hacker"
    for s in (one, two):
        assert s["target"] == os.path.join(h, "env-gpu", "pythonw.exe") and s["workdir"] == os.path.join(h, "app")
        assert s["args"].startswith(f'"{os.path.join(h, "app", "start_app.pyw")}"')
    assert two["args"].endswith(" --radio-hacker") and one["icon"] != two["icon"]


def test_no_radio_hacker_icon_without_radio_hacker(tmp_path):
    assert [s["name"] for s in L.shortcuts(home(tmp_path, urh=False))] == ["HackRF Studio Map Edition"]


@posix
@pytest.mark.parametrize("script,code,words", [
    ('touch "$HACKRF_STUDIO_READY"; exit 0', 0, None),
    ('echo it broke here; exit 3', 3, "it broke here"),
    ('touch "$HACKRF_STUDIO_READY"; echo later crash; exit 1', 1, "later crash")])
def test_starting_and_failing(tmp_path, script, code, words):
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\n{script}\n")
    fake.chmod(0o755)
    said, splash = [], []
    got = L.start([str(fake)], dict(os.environ), str(tmp_path), str(tmp_path / "run.log"), ready_file=str(tmp_path / "up"),
                  wait=lambda ready, proc: splash.append(ready), tell=said.append)
    assert got == code and splash
    assert (said and words in said[0]) if words else not said


@posix
def test_the_box_stays_until_the_program_is_up(tmp_path):
    fake = tmp_path / "python"
    fake.write_text('#!/bin/sh\nsleep 0.5; echo RADIOHACKER-READY; sleep 0.3\n')
    fake.chmod(0o755)
    seen = []

    def wait(ready, proc):
        while not ready() and proc.poll() is None:
            seen.append(False)
        seen.append(ready())
    L.start([str(fake)], dict(os.environ), str(tmp_path), str(tmp_path / "run.log"),
            ready_text="RADIOHACKER-READY", wait=wait, tell=pytest.fail)
    assert seen[0] is False and seen[-1] is True


def test_tools_create_desktop_icon_points_at_the_same_launcher(monkeypatch, tmp_path):
    start = tmp_path / "app" / "start_app.pyw"
    monkeypatch.setenv("HACKRF_STUDIO_LAUNCHER", str(start))
    t = edition.shortcut_target()
    assert t["target"].endswith("pythonw.exe") and t["args"] == f'"{start}"' and t["workdir"] == str(start.parent)
