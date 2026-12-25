"""Which edition of HackRF Studio 2 is running: the standard one, or the GPU edition that
installs beside it. Both install beside the original HackRF Studio (0.x, receive only) too.

The GPU edition is the same app with NVIDIA CUDA (CuPy) bundled. It has its own
folder, .exe name, shortcuts, settings and update download, so both can be
installed side by side and compared. Your frequency list, recordings and logs are
shared between them.

The edition is set by `edition.txt` next to the bundled app (written by the GPU
build), or by the environment variable HACKRF_STUDIO_EDITION=gpu for a source run.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass


def _detect() -> str:
    env = os.environ.get("HACKRF_STUDIO_EDITION", "").strip().lower()
    if env:
        return "gpu" if env == "gpu" else "standard"
    for base in (getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.abspath(sys.executable))):
        if base:
            try:
                with open(os.path.join(base, "edition.txt"), encoding="utf-8") as f:
                    return "gpu" if f.read().strip().lower() == "gpu" else "standard"
            except OSError:
                pass
    return "standard"


EDITION = _detect()
IS_GPU = EDITION == "gpu"

APP_NAME = "HackRF Studio 2 GPU" if IS_GPU else "HackRF Studio 2"
EXE_NAME = APP_NAME + ".exe"
ASSET_NAME = "HackRF-Studio-2-GPU-Windows.zip" if IS_GPU else "HackRF-Studio-2-Windows.zip"
SETTINGS_APP = "HackRFStudio2GPU" if IS_GPU else "HackRFStudio2"
# whose settings a first run starts from: the first of these that has any
SEED_APPS = ("HackRFStudio2", "HackRFStudioGPU", "HackRFStudio") if IS_GPU else ("HackRFStudio", "HackRFStudioGPU")

# Settings: "shortcuts_asked" = the desktop-icon question was answered (never asked again),
# "shortcuts_desktop" = the answer. "gpu_shortcuts_asked" is 0.9's name for the same thing.
ASKED_KEY = "shortcuts_asked"
DESKTOP_KEY = "shortcuts_desktop"
SHORTCUT_KEYS = ("shortcuts_", "gpu_shortcuts_")


def settings():
    """QSettings for this edition. The first time it runs it starts from a copy of the settings
    of an edition that was already there (see SEED_APPS), so it opens set up the same way."""
    from PySide6 import QtCore
    s = QtCore.QSettings("HackRFStudio", SETTINGS_APP)
    if not s.value("edition_seeded", False, type=bool):
        olds = (QtCore.QSettings("HackRFStudio", name) for name in SEED_APPS)
        old = next((o for o in olds if o.allKeys()), None)
        for k in old.allKeys() if old is not None else ():
            # each edition asks about its own desktop icon
            if k not in ("window_state", "geometry") and not k.startswith(SHORTCUT_KEYS):
                s.setValue(k, old.value(k))
        s.setValue("edition_seeded", True)
        s.sync()
    return s


# --------------------------------------------------------------------------
# Desktop and Start menu shortcuts (Windows)
# --------------------------------------------------------------------------
def _root() -> str:
    """The source checkout (for a run from run_windows.bat)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def shortcut_target(exe: str | None = None) -> dict:
    """What the shortcut runs: the .exe of the portable build, or run_windows.bat (minimised
    console) for a copy run from source in the conda environment."""
    if exe or is_frozen():
        import ntpath          # Windows paths (os.path there; also for the tests elsewhere)
        exe = exe or sys.executable
        if os.name == "nt":
            exe = os.path.abspath(exe)
        return {"target": exe, "args": "", "workdir": ntpath.dirname(exe), "icon": f"{exe},0",
                "window": 1}
    start = os.environ.get("HACKRF_STUDIO_LAUNCHER", "")       # set up by START HERE (launch.py)
    if start:
        folder = os.path.dirname(start)
        icon = os.path.join(folder, "packaging", "hackrf_studio.ico")
        return {"target": os.path.join(os.path.dirname(sys.executable), "pythonw.exe"), "args": f'"{start}"',
                "workdir": folder, "icon": f"{icon},0" if os.path.isfile(icon) else "", "window": 1}
    root = _root()
    bat = os.path.join(root, "run_windows.bat")
    icon = os.path.join(root, "packaging", "hackrf_studio.ico")
    env = {"HACKRF_STUDIO_EDITION": "gpu"} if IS_GPU else {}
    # a source run of the GPU edition: the .bat passes --gpu on to say which edition
    return {"target": bat, "args": "--gpu" if env else "", "workdir": root,
            "icon": f"{icon},0" if os.path.isfile(icon) else "", "window": 7}


def unzipped_ok(exe: str | None = None) -> bool:
    """False when the .exe runs from inside the zip (Explorer's temporary copy): a shortcut
    there would point to a folder Windows deletes."""
    if not is_frozen() and not exe:
        return True
    d = os.path.normcase(os.path.abspath(os.path.dirname(exe or sys.executable)))
    tmp = os.environ.get("TEMP") or os.environ.get("TMP")
    if tmp and d.startswith(os.path.normcase(os.path.abspath(tmp)) + os.sep):
        return False
    return ".zip" + os.sep not in d.lower() + os.sep


def _ps(s: str) -> str:
    """A PowerShell single-quoted string."""
    return "'" + str(s).replace("'", "''") + "'"


def shortcut_script(desktop: bool, start_menu: bool = True, exe: str | None = None) -> str:
    """The PowerShell that makes the shortcuts. Folders come from Windows itself, so a Desktop
    moved to OneDrive or a renamed one is found; it prints each shortcut it made."""
    t = shortcut_target(exe)
    places = []
    if desktop:
        places.append("[Environment]::GetFolderPath('Desktop')")
    if start_menu:
        places.append("[Environment]::GetFolderPath('Programs')")
    if not places:
        return ""
    return (
        "$ErrorActionPreference='Stop';"
        "$s=New-Object -ComObject WScript.Shell;"
        f"foreach($d in @({','.join(places)})){{"
        "if(-not $d){continue};"
        "if(-not (Test-Path -LiteralPath $d)){New-Item -ItemType Directory -Path $d -Force|Out-Null};"
        f"$p=Join-Path $d {_ps(APP_NAME + '.lnk')};"
        "$l=$s.CreateShortcut($p);"
        f"$l.TargetPath={_ps(t['target'])};$l.Arguments={_ps(t['args'])};"
        f"$l.WorkingDirectory={_ps(t['workdir'])};"
        + (f"$l.IconLocation={_ps(t['icon'])};" if t["icon"] else "")
        + f"$l.WindowStyle={int(t['window'])};"
        f"$l.Description={_ps(APP_NAME + ' (receives and transmits)')};$l.Save();"
        "Write-Output $p}"
    )


def _run_powershell(script: str, timeout: float = 30):
    """Runs a script through -EncodedCommand (UTF-16), so user names in any language survive
    the trip (a plain command line goes through the console code page)."""
    import base64
    import subprocess
    try:
        raw = script.encode("utf-16-le")
    except LookupError:            # 0.11/0.12 bundles lacked the utf_16_le codec
        raw = b"".join(min(ord(ch), 0xFFFD).to_bytes(2, "little") for ch in script)
    enc = base64.b64encode(raw).decode("ascii")
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-EncodedCommand", enc], capture_output=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _decode(b: bytes) -> str:
    for enc in ("utf-8", "mbcs", "cp1252"):
        try:
            return b.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return b.decode("utf-8", errors="replace")


def _error_text(r) -> str:
    """Why a script failed. With -EncodedCommand, PowerShell writes its errors as XML."""
    import html
    import re
    text = _decode(r.stderr) or _decode(r.stdout)
    if "<Objs" in text:
        text = html.unescape("".join(re.findall(r'<S S="Error">(.*?)</S>', text, re.S)))
        text = re.sub(r"_x([0-9A-Fa-f]{4})_", lambda m: chr(int(m[1], 16)), text)
        text = re.split(r"\r?\nAt line:", text)[0]           # the rest quotes the script
    return text.strip()[:300]


def create_shortcuts(desktop: bool = True, start_menu: bool = True, exe: str | None = None) -> str:
    """Windows: a Start menu entry and (if desktop) a Desktop icon named after this edition,
    with the app's icon. Returns a message for the user; never raises."""
    if os.name != "nt":
        return "Shortcuts are only made on Windows."
    if not unzipped_ok(exe):
        return ("It looks like this is running from inside the zip file. Unzip the whole folder first "
                "(right-click the zip > Extract All), then run it from there and try again.")
    script = shortcut_script(desktop, start_menu, exe)
    if not script:
        return "Nothing to do."
    try:
        r = _run_powershell(script)
    except Exception as e:  # noqa: BLE001 - no PowerShell, timed out...
        return f"Couldn't make the shortcuts: {type(e).__name__}: {e}"[:300]
    if r.returncode != 0:
        return f"Couldn't make the shortcuts: {_error_text(r)}"
    where = " and ".join(w for w, on in (("the Desktop", desktop), ("the Start menu", start_menu)) if on)
    return f"Added \"{APP_NAME}\" to {where}."


# --------------------------------------------------------------------------
# Shortcuts that open a different copy (a new zip unpacked beside the old folder)
# --------------------------------------------------------------------------
COPIES_KEY = "shortcuts_copies"          # JSON {exe path: version}: the copies that have run
CHECKED_KEY = "shortcuts_checked"        # the copy and version whose shortcuts were found right
DECLINED_KEY = "shortcuts_declined"      # JSON [exe, targets]: "leave them" was the answer


@dataclass
class Shortcut:
    path: str
    target: str


def find_shortcuts_script() -> str:
    """The PowerShell that lists this app's shortcuts on the Desktop and in the Start menu: ours,
    and any the user made to a copy's .exe. Paths are printed as base64, because PowerShell's
    output goes through the console code page."""
    return (
        "$ErrorActionPreference='Stop';"
        "function b($t){[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes([string]$t))};"
        "$s=New-Object -ComObject WScript.Shell;"
        "foreach($d in @([Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs'))){"
        "if(-not $d -or -not (Test-Path -LiteralPath $d)){continue};"
        "foreach($f in @(Get-ChildItem -LiteralPath $d -Filter '*.lnk' -File)){"
        "try{$t=$s.CreateShortcut($f.FullName).TargetPath}catch{continue};"
        f"if($t -and ($f.Name -eq {_ps(APP_NAME + '.lnk')} -or ($t -split '\\\\')[-1] -eq {_ps(EXE_NAME)}))"
        "{Write-Output ((b $f.FullName)+' '+(b $t))}}}"
    )


def parse_shortcuts(out: str) -> list[Shortcut]:
    import base64
    found = []
    for line in out.split("\n"):
        parts = line.split()
        if len(parts) == 2:
            found.append(Shortcut(*(base64.b64decode(p).decode("utf-8") for p in parts)))
    return found


def shortcuts_elsewhere(shortcuts: list[Shortcut], exe: str) -> list[Shortcut]:
    """The shortcuts that open something other than `exe`. One that can't be read for sure is
    left out: WScript.Shell puts ? for letters outside the PC's code page."""
    def same(a: str, b: str) -> bool:
        try:
            return os.path.samefile(a, b)        # sees through short names and junctions
        except OSError:
            import ntpath
            return ntpath.normcase(ntpath.normpath(a)) == ntpath.normcase(ntpath.normpath(b))
    return [s for s in shortcuts if "?" not in s.target and "?" not in s.path and not same(s.target, exe)]


def repoint_script(paths: list[str], exe: str | None = None) -> str:
    t = shortcut_target(exe)
    return (
        "$ErrorActionPreference='Stop';"
        "$s=New-Object -ComObject WScript.Shell;"
        f"foreach($p in @({','.join(_ps(p) for p in paths)})){{"
        "$l=$s.CreateShortcut($p);"
        "$was=@($l.TargetPath,$l.Arguments,$l.WorkingDirectory,$l.IconLocation);"
        f"$l.TargetPath={_ps(t['target'])};$l.Arguments={_ps(t['args'])};"
        f"$l.WorkingDirectory={_ps(t['workdir'])};$l.IconLocation={_ps(t['icon'])};$l.Save();"
        # Letters outside the PC's code page don't survive, and the shortcut would open nothing:
        # put it back as it was. (The path itself can differ: Windows spells out short names.)
        "$now=$s.CreateShortcut($p).TargetPath;"
        "if(-not $now -or -not (Test-Path -LiteralPath $now)){"
        "if($was[0]){$l.TargetPath=$was[0];$l.Arguments=$was[1];$l.WorkingDirectory=$was[2];"
        "$l.IconLocation=$was[3];$l.Save()};"
        "throw 'Windows did not keep the new path'}}"
    )


def find_shortcuts_elsewhere() -> list[Shortcut]:
    """This app's shortcuts that open a different copy. Raises if PowerShell can't tell."""
    r = _run_powershell(find_shortcuts_script())
    if r.returncode != 0:
        raise RuntimeError(_error_text(r))
    return shortcuts_elsewhere(parse_shortcuts(_decode(r.stdout)), os.path.abspath(sys.executable))


def repoint_shortcuts(paths: list[str]) -> str:
    """Make these shortcuts open this copy. Returns a message for the user; never raises."""
    try:
        r = _run_powershell(repoint_script(paths))
    except Exception as e:  # noqa: BLE001 - no PowerShell, timed out...
        return f"Couldn't change the shortcuts: {type(e).__name__}: {e}"[:300]
    if r.returncode != 0:
        return f"Couldn't change the shortcuts: {_error_text(r)}"
    return f"{APP_NAME}'s shortcuts now open this copy."


def _json_setting(settings, key: str, default):
    import json
    try:
        v = json.loads(settings.value(key, "") or "null")
    except (TypeError, ValueError):
        return default
    return v if isinstance(v, type(default)) else default


def remember_copy(settings, exe: str, version: str) -> None:
    """Note that this copy has run, so another copy can say which version a shortcut opens."""
    import json
    copies = _json_setting(settings, COPIES_KEY, {})
    copies[exe] = version
    settings.setValue(COPIES_KEY, json.dumps({k: v for k, v in copies.items() if k == exe or os.path.isfile(k)}))


def copy_version(settings, exe: str) -> str:
    """The version of another copy, or "" if it never ran (or is older than this check)."""
    import ntpath
    for k, v in _json_setting(settings, COPIES_KEY, {}).items():
        if ntpath.normcase(k) == ntpath.normcase(exe):
            return str(v)
    return ""


def should_check_shortcuts(settings, version: str) -> bool:
    """Only the .exe build has copies to mix up. Starting PowerShell takes a second or two, so a
    copy whose shortcuts were right isn't checked again until it's updated."""
    if os.name != "nt" or not is_frozen() or os.environ.get("HACKRF_STUDIO_NO_SHORTCUTS"):
        return False
    return unzipped_ok() and settings.value(CHECKED_KEY, "") != f"{sys.executable}|{version}"


def shortcuts_right(settings, version: str) -> None:
    settings.setValue(CHECKED_KEY, f"{sys.executable}|{version}")


def _choice(found: list[Shortcut]) -> list:
    return [sys.executable, sorted({s.target for s in found})]


def was_declined(settings, found: list[Shortcut]) -> bool:
    return _json_setting(settings, DECLINED_KEY, []) == _choice(found)


def decline(settings, found: list[Shortcut]) -> None:
    import json
    settings.setValue(DECLINED_KEY, json.dumps(_choice(found)))


def should_offer_shortcuts(settings) -> bool:
    """Ask about the desktop icon on the first start of a Windows install (portable .exe or
    run_windows.bat), once: never again after an answer."""
    if os.name != "nt" or os.environ.get("HACKRF_STUDIO_NO_SHORTCUTS"):
        return False
    try:
        if settings.value(ASKED_KEY, False, type=bool):
            return False
        if IS_GPU and settings.value("gpu_shortcuts_asked", False, type=bool):
            return False
    except Exception:  # noqa: BLE001
        return False
    return unzipped_ok()


def remember_answer(settings, desktop: bool) -> None:
    settings.setValue(ASKED_KEY, True)
    settings.setValue(DESKTOP_KEY, bool(desktop))
    if IS_GPU:
        settings.setValue("gpu_shortcuts_asked", True)
    try:
        settings.sync()
    except Exception:  # noqa: BLE001
        pass


def main(argv=None) -> int:
    """`python -m hackrf_studio.edition --shortcuts [--desktop | --no-desktop | --ask]`
    (setup_windows.bat): make the shortcuts and remember the answer, so the app doesn't ask."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--shortcuts" not in argv:
        print(__doc__)
        return 2
    if "--desktop" in argv:
        desktop = True
    elif "--no-desktop" in argv:
        desktop = False
    else:
        try:
            a = input(f"Create a desktop icon for {APP_NAME}? [Y/N] ").strip().lower()
        except EOFError:
            a = "n"
        desktop = a.startswith("y")
    print(create_shortcuts(desktop=desktop))
    try:
        remember_answer(settings(), desktop)
    except Exception as e:  # noqa: BLE001 - no PySide6: the app asks on first start instead
        print(f"(couldn't save the answer: {e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
