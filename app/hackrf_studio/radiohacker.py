"""Universal Radio Hacker: hand it a recording to take apart (github.com/jopohl/urh, GPL-3.0).

It is a separate program, installed beside HackRF Studio in its own Python (START HERE does that), so neither can
break the other. It gets a copy of the recording, under a name it knows, because it can save over what it opens.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

from . import grc

HERE = os.path.dirname(os.path.abspath(__file__))
OPENER = os.path.join(HERE, "radiohacker_open.py")
ENV_VAR = "HACKRF_STUDIO_URH"           # the Python that has it
BIG = 500_000_000                       # it loads a whole recording into memory: ask first above this
READY = "RADIOHACKER-READY"             # radiohacker_open.py prints this once the window is up

# its name for each kind of sample
SIGMF = {"ci8": ".complex16s", "cu8": ".complex16u", "ci16": ".complex32s", "cu16": ".complex32u",
         "cf32": ".complex"}
RAW = {".cs8": ".complex16s", ".s8": ".complex16s", ".iq8": ".complex16s", ".iq": ".complex16s",
       ".raw": ".complex16s", ".bin": ".complex16s", ".cs16": ".complex32s", ".cf32": ".complex",
       ".cfile": ".complex", ".fc32": ".complex"}


@dataclass(frozen=True)
class Hacker:
    program: str
    python: bool                        # a Python with urh in it (can be handed a file), else urh's own program


def _has_urh() -> bool:
    return not getattr(sys, "frozen", False) and importlib.util.find_spec("urh") is not None


def _installed() -> str | None:
    for base in (os.environ.get("ProgramFiles"), os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        if base and os.path.isfile(p := os.path.join(base, "Universal Radio Hacker", "urh.exe")):
            return p
    return None


def find() -> Hacker | None:
    p = os.environ.get(ENV_VAR, "")
    if p and os.path.isfile(p):
        return Hacker(p, True)
    if _has_urh():
        return Hacker(sys.executable, True)
    p = shutil.which("urh") or _installed()
    return Hacker(p, False) if p else None


def folder() -> str:
    return os.path.join(os.path.expanduser("~"), "Documents", "HackRF Studio", "Radio Hacker")


def prepare(entry, into: str) -> str:
    """A copy of the recording that the analyzer can open. One made before is reused, with any work saved in it."""
    name = os.path.basename(entry.path)
    if name.lower().endswith(".sigmf-data"):
        stem, ext = name[:-len(".sigmf-data")], SIGMF.get(entry.dtype.lower().removesuffix("_le"))
    else:
        stem, suffix = os.path.splitext(name)
        ext = RAW.get(suffix.lower())
    if ext is None:
        raise ValueError(f"Universal Radio Hacker can't read {entry.dtype or 'this kind of'} recordings.")
    st = os.stat(entry.path)
    out = os.path.join(into, f"{st.st_size:x}-{st.st_mtime_ns:x}", stem + ext)    # a new recording, a new place
    if not os.path.isfile(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(entry.path, out + ".part")
        os.replace(out + ".part", out)
    return out


def command(hacker: Hacker, path: str | None, rate: float | None, freq: float | None) -> list[str]:
    if not hacker.python:
        return [hacker.program]
    return [hacker.program, "-I", OPENER, path or "", str(float(rate or 0)), str(float(freq or 0))]


def environment(hacker: Hacker) -> dict:
    env = grc.clean_env(hacker.program)         # none of our Qt or Python settings, none of our folders on PATH
    if hacker.python:
        root = os.path.dirname(hacker.program)
        own = [root, *(os.path.join(root, *p) for p in (("Library", "mingw-w64", "bin"), ("Library", "usr", "bin"),
                                                        ("Library", "bin"), ("Scripts",)))]
        env["PATH"] = os.pathsep.join([*own, env.get("PATH", "")])
    return env


def log_path() -> str:
    return os.path.join(folder(), "radiohacker.log")


def read_log(limit: int = 3000, path: str = "") -> str:
    try:
        with open(path or log_path(), "rb") as f:
            return f.read()[-limit:].decode("utf-8", "replace").strip()
    except OSError:
        return ""


def launch(hacker: Hacker, path: str | None = None, rate: float | None = None,
           freq: float | None = None) -> subprocess.Popen:
    os.makedirs(os.path.dirname(log_path()), exist_ok=True)
    with open(log_path(), "wb") as log:
        return subprocess.Popen(command(hacker, path, rate, freq), env=environment(hacker), stdout=log,
                                stderr=subprocess.STDOUT, cwd=os.path.expanduser("~"),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
