"""Self-update from GitHub Releases.

Each release on https://github.com/tonydevbuilds/hackrf-studio-2 carries a
HackRF-Studio-2-Windows.zip built by GitHub Actions. The standalone .exe build
downloads it, unpacks it next to itself and restarts. A source install (run
with run_windows.bat) just gets a link to the release page.

The copy happens after the app has closed, so the app can't see it fail. Each update
therefore leaves a note of what was installed where, the script adds robocopy's result,
and check_last_update() compares both with the running version on the next start.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass

from . import __version__
from .edition import ASSET_NAME, EDITION, EXE_NAME

REPO = "tonydevbuilds/hackrf-studio-2"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases"
USER_AGENT = f"HackRFStudio2/{__version__} (+https://github.com/{REPO})"


@dataclass
class Release:
    version: str
    page_url: str
    asset_url: str | None
    asset_size: int
    notes: str


def parse_version(v: str) -> tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", v)[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def is_newer(remote: str, local: str = __version__) -> bool:
    return parse_version(remote) > parse_version(local)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_dir() -> str:
    return os.path.dirname(os.path.abspath(sys.executable))


def latest_release(timeout: float = 10.0) -> Release:
    req = urllib.request.Request(API_LATEST, headers={
        "Accept": "application/vnd.github+json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    asset = next((a for a in d.get("assets", []) if a.get("name") == ASSET_NAME), None)
    return Release(
        version=str(d.get("tag_name", "0")).lstrip("vV"),
        page_url=d.get("html_url", RELEASES_PAGE),
        asset_url=asset.get("browser_download_url") if asset else None,
        asset_size=int(asset.get("size", 0)) if asset else 0,
        notes=(d.get("body") or "").strip(),
    )


def download(url: str, dest: str, progress=None, cancelled=lambda: False) -> None:
    """Stream `url` to `dest`. progress(done_bytes, total_bytes) is called as it goes."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if cancelled():
                raise InterruptedError("Download cancelled")
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if total and done != total:
        raise OSError(f"The download stopped early ({done:,} of {total:,} bytes). Please try again.")


def prepare_update(zip_path: str) -> str:
    """Unpack a downloaded release; returns the folder holding the new app."""
    work = tempfile.mkdtemp(prefix="hackrf_studio_update_")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(work)
    for root, _dirs, files in os.walk(work):
        if EXE_NAME in files:
            return root
    raise RuntimeError(f"The downloaded update doesn't contain {EXE_NAME}.")


# --------------------------------------------------------------------------
# Did the last update work?
# --------------------------------------------------------------------------
def _state_path(name: str) -> str:
    """A file in %APPDATA%\\HackRF Studio; each edition has its own, apart from 0.x."""
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "HackRF Studio", f"{name}-2-{EDITION}")


def _pending_path() -> str:
    return _state_path("update-pending") + ".json"


def _result_path() -> str:
    return _state_path("update-result") + ".txt"


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def record_pending_update(expected: str, folder: str, new_dir: str) -> None:
    """Note what is about to be installed. Raises OSError if it can't be written: better no
    update than one that can fail unnoticed."""
    os.makedirs(os.path.dirname(_pending_path()), exist_ok=True)
    _remove(_result_path())                      # an earlier update's
    tmp = _pending_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"expected": expected, "folder": folder, "new_dir": new_dir}, f)
    os.replace(tmp, _pending_path())


def clear_pending_update() -> None:
    for p in (_pending_path(), _result_path()):
        try:
            _remove(p)
        except OSError:
            pass


@dataclass
class UpdateResult:
    status: str             # "ok", or why not: "failed", "incomplete", "unfinished", "other_copy", "mismatch"
    expected: str
    folder: str             # where the update was installed
    new_dir: str            # the unpacked update (kept after a failure)
    code: int | None        # robocopy's exit code; None = the script never got that far

    def can_retry_from_disk(self) -> bool:
        return bool(self.new_dir) and os.path.isfile(os.path.join(self.new_dir, EXE_NAME))


def same_path(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)            # sees through short names and junctions
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def check_last_update(running: str = __version__, folder: str | None = None) -> UpdateResult | None:
    """How the last update went, or None if there is nothing to say. The note stays until
    clear_pending_update()."""
    try:
        with open(_pending_path(), encoding="utf-8") as f:
            d = json.load(f)
        expected, target, new_dir = str(d["expected"]), str(d["folder"]), str(d["new_dir"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        with open(_result_path(), encoding="ascii") as f:
            code = int(f.read().strip())
    except (OSError, ValueError):
        code = None
    copied = code is not None and 0 <= code < 8          # robocopy: 8 and up = some files failed
    here = same_path(target, folder or app_dir())
    if parse_version(running) > parse_version(expected) or (
            parse_version(running) == parse_version(expected) and (copied or not here)):
        status = "ok"
    elif code is None:
        status = "unfinished"
    elif not copied:
        # the .exe carries the version: it can be new while files beside it are still old
        status = "incomplete" if parse_version(running) == parse_version(expected) else "failed"
    else:
        status = "mismatch" if here else "other_copy"
    return UpdateResult(status, expected, target, new_dir, code)


def describe_problem(r: UpdateResult, running: str = __version__) -> str:
    """What to tell the user about an update that didn't work."""
    tips = ("Close any other HackRF Studio windows before trying again. If it keeps failing, your antivirus "
            "or the folder's permissions may be blocking it: download the zip from the releases page and "
            "unzip it into a new folder.")
    if r.status == "failed":
        what = (f"The update to {r.expected} failed: Windows couldn't copy the new files (robocopy code {r.code}). "
                f"You are still running {running}.")
    elif r.status == "incomplete":
        what = (f"The update to {r.expected} was only partly installed: some files couldn't be copied "
                f"(robocopy code {r.code}). The app may not work properly until it's installed again.")
    elif r.status == "unfinished":
        what = (f"The update to {r.expected} hasn't finished. You are running {running}.\n\n"
                "If you opened the app while it was still updating, close it, wait a minute and open it again.")
    elif r.status == "other_copy":
        return (f"The update to {r.expected} was installed in\n{r.folder}\n\n"
                f"but you opened a different copy, version {running}, in\n{app_dir()}\n\n"
                "Open the app from the first folder, or choose Try again to update this copy too.")
    else:
        what = (f"The update to {r.expected} was copied, but the app that started is still {running}.")
    return f"{what}\n\nFolder: {r.folder}\n\n{tips}"


def launch_installer_and_quit(new_dir: str, expected: str) -> None:
    """Windows .exe build only: copy `new_dir` (version `expected`) over this app once it exits,
    then restart it. check_last_update() tells the restarted app how it went."""
    dst = app_dir()
    exe = os.path.join(dst, EXE_NAME)
    bat = os.path.join(os.path.dirname(new_dir), "apply_update.bat")
    # The paths reach the script through the environment, not its text: cmd reads a .bat in the
    # console code page, which can't spell every user name (accents, Cyrillic, Chinese...) in
    # %TEMP%, while environment variables are Unicode. The script itself stays plain ASCII.
    script = (
        "@echo off\r\n"
        ":wait\r\n"
        # `timeout` refuses to run without a console; ping waits about a second anywhere
        'tasklist /FI "PID eq %HRS_PID%" 2>nul | find "%HRS_PID%" >nul && (ping -n 2 127.0.0.1 >nul & goto wait)\r\n'
        # /E copies everything (no deletes in the app folder); retries cover AV scanners
        'robocopy "%HRS_NEW%" "%HRS_DST%" /E /IS /IT /R:10 /W:1 /NFL /NDL /NJH /NJS /NP >nul\r\n'
        # robocopy: 0-7 = copied, 8+ = failed (then the unpacked update is kept)
        'set RC=%ERRORLEVEL%\r\n'
        # the redirection comes first: "echo 8>file" would mean file handle 8
        '>"%HRS_RESULT%" echo %RC%\r\n'
        'start "" "%HRS_EXE%"\r\n'
        # last: the unpacked update can be the folder this script is in
        'if %RC% LSS 8 rmdir /S /Q "%HRS_NEW%"\r\n'
    )
    with open(bat, "w", encoding="ascii", newline="") as f:
        f.write(script)
    env = dict(os.environ, HRS_PID=str(os.getpid()), HRS_NEW=new_dir, HRS_DST=dst, HRS_EXE=exe,
               HRS_RESULT=_result_path(),
               # the restarted .exe must not inherit this process's PyInstaller state
               PYINSTALLER_RESET_ENVIRONMENT="1")
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    record_pending_update(expected, dst, new_dir)
    try:
        subprocess.Popen(["cmd", "/c", bat], env=env, creationflags=flags, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        clear_pending_update()                   # nothing was started; the caller shows the error
        raise
