"""Map packs: extra map layers for one area (pipes, power lines, zoning, radio sites and so on), made elsewhere and
added to the Map tab from a .zip file.

A pack is a zip with pack.json (what the layers are and how to draw them) and data/*.json (the shapes).  It is data
only: nothing in it is ever run, and a zip that holds anything else is refused.  Packs live in
Documents\\HackRF Studio\\Maps, one folder each, so app updates leave them alone.  web/mappack.js draws them.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import zipfile

FORMAT = 1
MAX_BYTES = 800_000_000             # unpacked; a whole state is about 170 MB
MAX_FILES = 5000
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
_MEMBER = re.compile(r"pack\.json|data/[A-Za-z0-9_-]{1,60}\.json")


class PackError(Exception):
    """The file can't be used as a map pack; the text says why, for the user."""


def default_root() -> str:
    return os.path.join(os.path.expanduser("~"), "Documents", "HackRF Studio", "Maps")


def folder(root: str, pack_id: str) -> str:
    return os.path.join(root, pack_id)


def _check_info(info) -> dict:
    if not isinstance(info, dict) or info.get("format") != FORMAT:
        raise PackError("This map pack needs a different version of HackRF Studio.")
    if not isinstance(info.get("id"), str) or not _ID.fullmatch(info["id"]):
        raise PackError("This map pack has no valid name inside it.")
    if not isinstance(info.get("name"), str) or not info["name"].strip():
        raise PackError("This map pack doesn't say what it is a map of.")
    b = info.get("bounds")
    if not (isinstance(b, list) and len(b) == 2 and all(isinstance(c, list) and len(c) == 2 and
            all(isinstance(v, (int, float)) for v in c) for c in b)):
        raise PackError("This map pack doesn't say what area it covers.")
    if not isinstance(info.get("groups"), list) or not isinstance(info.get("order"), list):
        raise PackError("This map pack has no layers in it.")
    return info


def _read_info(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return _check_info(json.load(f))


def install(zip_path: str, root: str) -> dict:
    """Check a pack and put it in place, replacing an older copy.  Raises PackError and changes nothing if it's bad."""
    try:
        z = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile):
        raise PackError("This isn't a map pack: it's not a .zip file, or the download is incomplete.") from None
    with z:
        members = [m for m in z.infolist() if not m.is_dir()]
        names = [m.filename for m in members]
        if "pack.json" not in names:
            raise PackError("This isn't a map pack: there is no pack.json in it.")
        odd = [n for n in names if not _MEMBER.fullmatch(n)]
        if odd:
            raise PackError(f"This map pack holds a file that doesn't belong in one: {odd[0][:80]}")
        if len(members) > MAX_FILES or sum(m.file_size for m in members) > MAX_BYTES:
            raise PackError("This map pack is too large.")
        try:
            info = _check_info(json.loads(z.read("pack.json")))
            os.makedirs(root, exist_ok=True)
            tmp = tempfile.mkdtemp(prefix=".new-", dir=root)
        except (ValueError, OSError, zipfile.BadZipFile) as e:
            raise PackError(f"The map pack couldn't be read: {e}") from None
        dest, old = folder(root, info["id"]), tmp + "-old"
        try:
            os.mkdir(os.path.join(tmp, "data"))
            for m in members:
                raw = z.read(m)
                json.loads(raw)                      # every file has to be whole before the old pack goes
                with open(os.path.join(tmp, *m.filename.split("/")), "wb") as f:
                    f.write(raw)
            if os.path.isdir(dest):
                os.replace(dest, old)
            os.replace(tmp, dest)
            shutil.rmtree(old, ignore_errors=True)
        except (ValueError, OSError, zipfile.BadZipFile) as e:
            if os.path.isdir(old) and not os.path.isdir(dest):
                os.replace(old, dest)
            shutil.rmtree(tmp, ignore_errors=True)
            raise PackError(f"The map pack is damaged or couldn't be saved: {e}") from None
    return info


def installed(root: str) -> list[dict]:
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    for n in names:
        if not _ID.fullmatch(n):
            continue
        try:
            info = _read_info(os.path.join(root, n, "pack.json"))
        except (OSError, ValueError, PackError):
            continue
        if info["id"] == n:
            out.append(info)
    return out


def remove(root: str, pack_id: str) -> None:
    if _ID.fullmatch(pack_id):
        shutil.rmtree(folder(root, pack_id), ignore_errors=True)
