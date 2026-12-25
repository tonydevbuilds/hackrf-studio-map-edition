"""Plugins: decoders other people wrote, dropped as .py files into Documents\\HackRF Studio\\Plugins.

A plugin is ordinary Python and can do anything this app can, so nothing in the folder runs
until the user has switched that exact file on. If the file changes, it is off again until
they look at it once more. docs/PLUGINS.md tells authors what a plugin looks like.
"""
from __future__ import annotations

import hashlib
import json
import os
import types
from dataclasses import dataclass

from .dsp import MODES

INPUTS = ("audio", "fm", "iq")
KEY = "plugins_on"                          # setting: JSON {file name: sha256 of the version that was allowed}
MAX_BYTES = 2_000_000

EXAMPLE = '''"""Example plugin: tells you when a steady 1750 Hz tone is on the channel."""
import numpy as np

NAME = "Tone 1750"                  # short name, shown in the log
LABEL = "1750 Hz tone (example)"    # next to the tick box in the Decoders tab
MODES = {"NFM"}                     # listening modes it works in: WFM NFM AM USB LSB CW
INPUT = "audio"                     # "audio": what you hear, 48000 samples a second
                                    # "fm": the FM signal before filtering (WFM and NFM only)
                                    # "iq": the tuned channel as complex samples


class Decoder:
    def __init__(self, rate, emit):
        self.rate = rate            # samples per second
        self.emit = emit            # emit("text") adds a line to the Decoders tab
        self.buf = np.zeros(0)
        self.on = False

    def process(self, samples):     # called with each new piece, on the radio's own thread
        self.buf = np.concatenate((self.buf, samples))
        n = int(self.rate // 4)
        while self.buf.size >= n:
            x, self.buf = self.buf[:n], self.buf[n:]
            tone = abs(np.dot(x, np.exp(-2j * np.pi * 1750 * np.arange(n) / self.rate))) / n
            on = tone > 0.5 * np.sqrt(np.mean(x ** 2) + 1e-12)
            if on and not self.on:
                self.emit("Tone heard")
            self.on = on
'''


class PluginError(Exception):
    """The file isn't a usable plugin; the text is for the user."""


@dataclass
class Plugin:
    file: str                               # file name in the folder
    name: str
    label: str
    modes: frozenset
    input: str
    decoder: type

    @property
    def key(self) -> str:
        return "plugin:" + self.file


@dataclass
class Found:
    """A file in the folder."""
    file: str
    path: str
    sha: str


def folder() -> str:
    from .presets_view import _documents
    return os.path.join(_documents(), "HackRF Studio", "Plugins")


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise PluginError("The file is too big to be a plugin.")
    return data


def find(where: str) -> list[Found]:
    out = []
    try:
        names = sorted(os.listdir(where), key=str.lower)
    except OSError:
        return []
    for n in names:
        path = os.path.join(where, n)
        if n.lower().endswith(".py") and not n.startswith((".", "_")) and os.path.isfile(path):
            try:
                out.append(Found(n, path, hashlib.sha256(_read(path)).hexdigest()))
            except (OSError, PluginError):
                continue
    return out


def load(path: str, sha: str) -> Plugin:
    """Run a plugin file, but only if it is still the version with this fingerprint."""
    data = _read(path)
    if hashlib.sha256(data).hexdigest() != sha:
        raise PluginError("The file has changed since you switched it on.")
    file = os.path.basename(path)
    mod = types.ModuleType("hackrf_plugin_" + os.path.splitext(file)[0])
    mod.__file__ = path
    try:
        exec(compile(data, path, "exec"), mod.__dict__)  # noqa: S102 - the user allowed this exact file
    except Exception as e:
        raise PluginError(f"It stopped with {type(e).__name__}: {e}") from e
    dec = getattr(mod, "Decoder", None)
    if not isinstance(dec, type) or not callable(getattr(dec, "process", None)):
        raise PluginError("It has no Decoder class with a process() method.")
    modes = getattr(mod, "MODES", {"NFM"})
    modes = frozenset([modes] if isinstance(modes, str) else modes)
    if not modes or not modes <= set(MODES):
        raise PluginError(f"MODES has to be some of {', '.join(MODES)}.")
    kind = getattr(mod, "INPUT", "audio")
    if kind not in INPUTS:
        raise PluginError(f"INPUT has to be one of {', '.join(INPUTS)}.")
    if kind == "fm" and not modes <= {"WFM", "NFM"}:
        raise PluginError("INPUT “fm” only works with the modes WFM and NFM.")
    name = str(getattr(mod, "NAME", os.path.splitext(file)[0])).strip()[:24] or "Plugin"
    return Plugin(file, name, str(getattr(mod, "LABEL", name)).strip()[:60] or name, modes, kind, dec)


def allowed(settings) -> dict[str, str]:
    try:
        d = json.loads(settings.value(KEY, "") or "{}")
    except (TypeError, ValueError):
        return {}
    return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}


def allow(settings, f: Found, on: bool) -> None:
    d = allowed(settings)
    d.pop(f.file, None)
    if on:
        d[f.file] = f.sha
    settings.setValue(KEY, json.dumps(d))


def write_example(where: str) -> str:
    os.makedirs(where, exist_ok=True)
    path = os.path.join(where, "example_tone.py")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(EXAMPLE)
    return path
