"""GNU Radio menu: bundled flowgraph library, finding GNU Radio Companion, launching a copy."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import grc  # noqa: E402


def test_library_titles():
    lib = grc.library()
    assert len(lib) >= 2 and all(d["bundled"] for d in lib[:2])
    titles = {d["title"] for d in lib}
    assert "FM broadcast radio" in titles


def test_find_and_launch_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(grc, "user_folder", lambda: str(tmp_path / "mine"))
    fake = tmp_path / "gnuradio-companion"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    assert grc.find_companion(str(fake)) == str(fake)
    fg = grc.library()[0]["path"]
    p = grc.launch(str(fake), fg)
    p.wait(10)
    assert (tmp_path / "mine" / os.path.relpath(fg, grc.BUNDLED)).exists()


def test_clean_env_activates_gnuradio_env(tmp_path, monkeypatch):
    root = tmp_path / "radioconda"
    (root / "conda-meta").mkdir(parents=True)
    (root / "Scripts").mkdir()
    comp = root / "Scripts" / "gnuradio-companion.exe"
    comp.write_text("")
    monkeypatch.setenv("PYTHONHOME", "/somewhere/else")
    monkeypatch.setenv("QT_PLUGIN_PATH", "/our/qt")
    monkeypatch.setenv("CONDA_PREFIX", "/home/tony/miniforge3/envs/hackrf-studio")
    assert grc.env_root(str(comp)) == str(root)
    env = grc.clean_env(str(comp))
    assert "PYTHONHOME" not in env and "QT_PLUGIN_PATH" not in env
    assert env["CONDA_PREFIX"] == str(root)
    assert str(root) in env["PATH"].split(os.pathsep)[:6] or os.path.join(str(root), "bin") in env["PATH"]


def test_outdated_copies_are_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(grc, "user_folder", lambda: str(tmp_path / "mine"))
    fg = grc.library()[0]["path"]
    rel = os.path.relpath(fg, grc.BUNDLED)
    dst = tmp_path / "mine" / rel
    dst.parent.mkdir(parents=True)
    dst.write_text("old version from 0.9.1")              # copy made before the manifest existed
    assert grc.working_copy(fg) == str(dst)
    assert dst.read_bytes() == open(fg, "rb").read()
    assert (dst.parent / (dst.stem + " (old copy).grc")).exists()
    dst.write_text(dst.read_text() + "\n# my edit\n")      # edited copy survives a later call
    grc.working_copy(fg)
    assert dst.read_text().endswith("# my edit\n")
