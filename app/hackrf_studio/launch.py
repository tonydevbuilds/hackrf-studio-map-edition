"""Start HackRF Studio, or Radio Hacker, from a desktop icon, with no black window.

START HERE installs everything once and makes the icons. They run start_app.pyw, which calls this: it sets what
START HERE used to set, shows a small "Starting" box until the program is up, and says why if it stops.
"""
from __future__ import annotations

import functools
import os
import subprocess
import sys
import time

from . import radiohacker

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "HackRF Studio Map Edition"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def environment(env_dir: str) -> dict:
    home = os.path.dirname(env_dir)
    env = dict(os.environ)
    own = [env_dir, *(os.path.join(env_dir, *p) for p in (("Library", "mingw-w64", "bin"), ("Library", "usr", "bin"),
                                                          ("Library", "bin"), ("Scripts",)))]
    env["PATH"] = os.pathsep.join([*own, env.get("PATH", "")])
    env.update(CONDA_PREFIX=env_dir, HACKRF_STUDIO_EDITION="gpu", CONDA_OVERRIDE_CUDA="12.9", PYTHONNOUSERSITE="1",
               PYTHONIOENCODING="utf-8:replace", HACKRF_STUDIO_LAUNCHER=os.path.join(APP, "start_app.pyw"))
    if os.path.isfile(os.path.join(home, "ready-urh.txt")):
        env[radiohacker.ENV_VAR] = os.path.join(home, "env-urh", "python.exe")
    return env


def shortcuts(home: str) -> list[dict]:
    python = os.path.join(home, "env-gpu", "pythonw.exe")
    app = os.path.join(home, "app")
    start = f'"{os.path.join(app, "start_app.pyw")}"'
    out = [{"name": NAME, "target": python, "args": start, "workdir": app,
            "icon": os.path.join(app, "packaging", "hackrf_studio.ico")}]
    if os.path.isfile(os.path.join(home, "ready-urh.txt")):
        out.append({"name": "Radio Hacker", "target": python, "args": start + " --radio-hacker", "workdir": app,
                    "icon": os.path.join(app, "packaging", "icons", "option_B.ico")})
    return out


def make_icons(home: str) -> list[str]:
    """The icons, on the Desktop and in the Start menu."""
    from . import winlink
    made = []
    for where in (winlink.DESKTOP, winlink.PROGRAMS):
        folder = winlink.folder(where)
        os.makedirs(folder, exist_ok=True)
        for s in shortcuts(home):
            path = os.path.join(folder, s["name"] + ".lnk")
            winlink.create(path, s["target"], s["args"], s["workdir"], s["icon"], s["name"])
            made.append(path)
    return made


def _tail(path: str, n: int) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - n))
            return f.read().decode("utf-8", "replace").strip()
    except OSError:
        return ""


def splash(ready, proc, text: str = f"Starting {NAME}…", limit: float = 300) -> None:
    """A small box in the middle of the screen until the program is up (or has stopped)."""
    root = None
    try:
        import tkinter
        root = tkinter.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        tkinter.Label(root, text=text + "\nThis can take a minute the first time.", font=("Segoe UI", 13),
                      bg="#14232e", fg="white", padx=36, pady=26).pack()
        root.update_idletasks()
        x = (root.winfo_screenwidth() - root.winfo_width()) // 2
        y = (root.winfo_screenheight() - root.winfo_height()) // 2
        root.geometry(f"+{x}+{y}")
    except Exception:  # noqa: BLE001 - the box is a nicety; the program starts either way
        root = None
    end = time.monotonic() + limit
    while time.monotonic() < end and proc.poll() is None and not ready():
        if root is not None:
            root.update()
        time.sleep(0.1)
    if root is not None:
        root.destroy()


def message(text: str) -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, NAME, 0x10)
    elif sys.stderr:
        print(text, file=sys.stderr)


def start(cmd: list[str], env: dict, cwd: str, log: str, ready_file: str = "", ready_text: str = "",
          wait=None, tell=None) -> int:
    """Runs a program with its words going to a log, waits with the box, and reports a failure."""
    if ready_file:
        if os.path.exists(ready_file):
            os.remove(ready_file)
        env = dict(env, HACKRF_STUDIO_READY=ready_file)          # the program makes this file once it is up
    with open(log, "wb") as out:
        proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, creationflags=NO_WINDOW)

    def ready() -> bool:
        return os.path.exists(ready_file) if ready_file else ready_text in _tail(log, 100_000)
    (wait or splash)(ready, proc)
    code = proc.wait()
    if code:
        (tell or message)(f"{NAME} stopped with an error.\n\nSend Claude a picture of this box.\n\n{_tail(log, 1200)}")
    return code


def run(argv: list[str]) -> int:
    env_dir = os.path.dirname(sys.executable)
    home = os.path.dirname(env_dir)
    env = environment(env_dir)
    os.environ["PATH"] = env["PATH"]                              # so the box itself finds its parts
    if sys.platform == "win32":
        try:
            os.add_dll_directory(os.path.join(env_dir, "Library", "bin"))
        except OSError:
            pass
    if "--radio-hacker" in argv:
        hacker = radiohacker.Hacker(os.path.join(home, "env-urh", "python.exe"), True)
        os.makedirs(radiohacker.folder(), exist_ok=True)
        return start(radiohacker.command(hacker, "", 0, 0), radiohacker.environment(hacker), os.path.expanduser("~"),
                     radiohacker.log_path(), ready_text=radiohacker.READY,
                     wait=functools.partial(splash, text="Starting Radio Hacker…"))
    return start([os.path.join(env_dir, "python.exe"), "-m", "hackrf_studio", *argv], env, APP,
                 os.path.join(home, "last-run.log"), ready_file=os.path.join(home, "up.txt"))


if __name__ == "__main__":
    if "--make-icons" in sys.argv:
        for made in make_icons(os.path.dirname(os.path.dirname(sys.executable))):
            print("  icon:", made)
    else:
        sys.exit(run(sys.argv[1:]))
