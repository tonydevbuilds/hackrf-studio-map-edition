"""Map packs: checking, installing, listing and removing them (no GUI)."""
import json
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hackrf_studio import mappacks as M  # noqa: E402

INFO = {"format": 1, "id": "testland", "name": "Testland", "version": "2026-12-25", "bounds": [[42.0, -93.0], [47.0, -86.0]],
        "groups": [["Utilities", [{"id": "gas", "n": "Gas", "c": "#d99700", "cls": [{"l": "Pipe", "w": 2}]}]]],
        "order": ["gas"], "on": ["gas"], "packs": [], "credit": "Test data"}


def make_zip(path, info=INFO, files=None, extra=None):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        if info is not None:
            z.writestr("pack.json", json.dumps(info))
        for name, text in (files if files is not None else {"data/gas.json": "[]"}).items():
            z.writestr(name, text)
        for name, text in (extra or {}).items():
            z.writestr(name, text)
    return str(path)


def test_install_makes_the_pack_available(tmp_path):
    root = str(tmp_path / "Maps")
    info = M.install(make_zip(tmp_path / "t.zip"), root)
    assert info["name"] == "Testland"
    assert [p["id"] for p in M.installed(root)] == ["testland"]
    assert os.path.isfile(os.path.join(M.folder(root, "testland"), "data", "gas.json"))


def test_installing_again_replaces_the_old_data(tmp_path):
    root = str(tmp_path / "Maps")
    M.install(make_zip(tmp_path / "a.zip", files={"data/gas.json": "[]", "data/old.json": "[]"}), root)
    M.install(make_zip(tmp_path / "b.zip", dict(INFO, version="2027-01-01")), root)
    assert [p["version"] for p in M.installed(root)] == ["2027-01-01"]
    assert os.listdir(os.path.join(M.folder(root, "testland"), "data")) == ["gas.json"]


@pytest.mark.parametrize("name", ["../evil.json", "data/../../evil.json", "/etc/evil.json", "data/run.js", "data/a/b.json",
                                  "C:\\evil.json", "data/page.html"])
def test_a_pack_may_only_hold_its_own_json_files(tmp_path, name):
    root = str(tmp_path / "Maps")
    with pytest.raises(M.PackError):
        M.install(make_zip(tmp_path / "t.zip", extra={name: "x"}), root)
    assert M.installed(root) == []
    assert not (tmp_path / "evil.json").exists()


@pytest.mark.parametrize("bad", [None, dict(INFO, format=99), dict(INFO, id="../up"), dict(INFO, id=""), dict(INFO, name=""),
                                 {k: v for k, v in INFO.items() if k != "groups"}, dict(INFO, bounds=[1, 2])])
def test_a_wrong_pack_file_is_refused_with_a_reason(tmp_path, bad):
    with pytest.raises(M.PackError) as e:
        M.install(make_zip(tmp_path / "t.zip", bad), str(tmp_path / "Maps"))
    assert str(e.value)


def test_something_that_is_not_a_zip_is_refused(tmp_path):
    f = tmp_path / "t.zip"
    f.write_text("hello")
    with pytest.raises(M.PackError):
        M.install(str(f), str(tmp_path / "Maps"))


def test_a_pack_that_unpacks_too_large_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MAX_BYTES", 1000)
    with pytest.raises(M.PackError):
        M.install(make_zip(tmp_path / "t.zip", files={"data/gas.json": " " * 5000}), str(tmp_path / "Maps"))


def test_a_failed_update_keeps_the_pack_that_was_there(tmp_path):
    root = str(tmp_path / "Maps")
    M.install(make_zip(tmp_path / "a.zip"), root)
    with pytest.raises(M.PackError):
        M.install(make_zip(tmp_path / "b.zip", files={"data/gas.json": "{not json"}), root)
    assert [p["version"] for p in M.installed(root)] == ["2026-12-25"]


def test_remove_deletes_only_that_pack(tmp_path):
    root = str(tmp_path / "Maps")
    M.install(make_zip(tmp_path / "a.zip"), root)
    M.install(make_zip(tmp_path / "b.zip", dict(INFO, id="other", name="Other")), root)
    M.remove(root, "testland")
    assert [p["id"] for p in M.installed(root)] == ["other"]


def test_remove_ignores_a_name_that_is_not_a_pack(tmp_path):
    root = tmp_path / "Maps"
    (tmp_path / "keep").mkdir()
    M.install(make_zip(tmp_path / "a.zip"), str(root))
    M.remove(str(root), "../keep")
    assert (tmp_path / "keep").is_dir()


def test_a_damaged_folder_is_left_out_of_the_list(tmp_path):
    root = tmp_path / "Maps"
    M.install(make_zip(tmp_path / "a.zip"), str(root))
    (root / "broken").mkdir()
    (root / "broken" / "pack.json").write_text("{")
    assert [p["id"] for p in M.installed(str(root))] == ["testland"]


def test_no_folder_yet_means_no_packs(tmp_path):
    assert M.installed(str(tmp_path / "nothing")) == []


def test_the_old_pack_comes_back_if_the_new_one_cant_be_moved_in(tmp_path, monkeypatch):
    root, real, calls = str(tmp_path / "Maps"), os.replace, []
    M.install(make_zip(tmp_path / "a.zip"), root)

    def replace(a, b):
        calls.append(b)
        if len(calls) == 2:
            raise OSError("in use")
        real(a, b)
    monkeypatch.setattr(M.os, "replace", replace)
    with pytest.raises(M.PackError):
        M.install(make_zip(tmp_path / "b.zip", dict(INFO, version="2027-01-01")), root)
    assert [p["version"] for p in M.installed(root)] == ["2026-12-25"]
