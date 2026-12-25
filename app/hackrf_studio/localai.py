"""The small AI on this PC: downloads it when asked, runs it, and puts questions to it. No GUI here.

Two files are downloaded once, each pinned to an exact SHA-256: llama.cpp's server program (MIT) from its GitHub
releases, and a Qwen3 4B language model (Apache 2.0) from Docker's public model catalog. After that nothing goes
online: the program is started with --offline, listens on 127.0.0.1 only, and wants a key made up for that run.

It starts with the first question and is stopped when idle, when the built-in guide is chosen and when the app
closes, so it never takes memory from the radio while it isn't used.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass

IDLE_SECONDS = 600
CONTEXT = 8192                      # shared by two slots: one sorts questions, one answers
LOG = "assistant.log"


class Cancelled(Exception):
    pass


class LocalAIError(Exception):
    """Something the person should read; the text is written for them."""


@dataclass(frozen=True)
class Part:
    name: str                       # file name on disk
    label: str
    url: str
    size: int
    sha256: str
    repo: str = ""                  # Docker Hub repository, which needs an (anonymous) token


RUNTIME = Part("llama-b13700-win.zip", "the AI program",
               "https://github.com/ggml-org/llama.cpp/releases/download/b13700/llama-b13700-bin-win-vulkan-x64.zip",
               31190404, "8004d6a1a3ae38f1ba6476d230965b4ef464e8e18d901c743ac8286d7beafde5")
_MODEL_SHA = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
MODEL = Part("qwen3-4b-instruct-q4.gguf", "the language model",
             f"https://registry-1.docker.io/v2/ai/qwen3/blobs/sha256:{_MODEL_SHA}", 2497281120, _MODEL_SHA, "ai/qwen3")
TOKEN_URL = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"


def default_root() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "HackRF Studio", "assistant")     # shared by the standard and GPU editions


# ------------------------------------------------------------------------------------ files
class Store:
    """The downloaded files. A file only gets its final name after its hash matched."""

    def __init__(self, root: str | None = None, runtime: Part = RUNTIME, model: Part = MODEL):
        self.root = root or default_root()
        self.runtime, self.model = runtime, model

    @property
    def model_path(self) -> str:
        return os.path.join(self.root, self.model.name)

    @property
    def program_dir(self) -> str:
        return os.path.join(self.root, os.path.splitext(self.runtime.name)[0])

    @property
    def program(self) -> str:
        return os.path.join(self.program_dir, "llama-server.exe" if sys.platform == "win32" else "llama-server")

    def _have_model(self) -> bool:
        try:
            return os.path.getsize(self.model_path) == self.model.size
        except OSError:
            return False

    def installed(self) -> bool:
        return self._have_model() and os.path.isfile(self.program)

    def bytes_to_get(self) -> int:
        n = 0
        for part, have in ((self.runtime, os.path.isfile(self.program)), (self.model, self._have_model())):
            if not have:
                n += max(0, part.size - self._partial(part))
        return n

    def _partial(self, part: Part) -> int:
        try:
            return os.path.getsize(os.path.join(self.root, part.name + ".part"))
        except OSError:
            return 0

    def install(self, progress=lambda done, total, label: None, cancelled=lambda: False) -> None:
        """Download whatever is missing, picking up where an earlier try stopped."""
        os.makedirs(self.root, exist_ok=True)
        need = self.bytes_to_get()
        free = shutil.disk_usage(self.root).free
        if free < need + 500e6:
            raise LocalAIError(f"Not enough disk space: it needs {(need + 500e6) / 1e9:.1f} GB free and this drive has "
                               f"{free / 1e9:.1f} GB.")
        if not os.path.isfile(self.program):
            z = self._fetch(self.runtime, progress, cancelled)
            self._unpack(z)
            os.remove(z)
        if not self._have_model():
            self._fetch(self.model, progress, cancelled)

    def _unpack(self, path: str) -> None:
        tmp = self.program_dir + ".new"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():       # only the server and what it loads, not the package's 20 other tools
                name = os.path.basename(info.filename)
                if name and (name.lower().endswith(".dll") or name.startswith(("llama-server", "LICENSE"))):
                    with z.open(info) as r, open(os.path.join(tmp, name), "wb") as f:
                        shutil.copyfileobj(r, f)
        shutil.rmtree(self.program_dir, ignore_errors=True)
        os.replace(tmp, self.program_dir)

    def _open(self, part: Part, start: int):
        req = urllib.request.Request(part.url, headers={"User-Agent": "HackRF-Studio"})
        if start:
            req.add_header("Range", f"bytes={start}-")
        if part.repo:
            with urllib.request.urlopen(urllib.request.Request(TOKEN_URL.format(repo=part.repo),
                                                               headers={"User-Agent": "HackRF-Studio"}), timeout=30) as r:
                token = json.load(r)["token"]
            # unredirected: the file itself comes from another host, which must not be sent the token
            req.add_unredirected_header("Authorization", "Bearer " + token)
        return urllib.request.urlopen(req, timeout=30)

    def _fetch(self, part: Part, progress, cancelled) -> str:
        final = os.path.join(self.root, part.name)
        tmp = final + ".part"
        tries = 0
        while True:
            start = self._partial(part)
            if start > part.size:
                os.remove(tmp)
                start = 0
            if start == part.size:
                break
            try:
                with self._open(part, start) as r:
                    if start and r.status != 206:
                        start = 0                   # the server sent the whole file again
                    with open(tmp, "ab" if start else "wb") as f:
                        done = start
                        while True:
                            if cancelled():
                                raise Cancelled
                            b = r.read(1 << 18)
                            if not b:
                                break
                            f.write(b)
                            done += len(b)
                            tries = 0
                            progress(done, part.size, part.label)
                            if done > part.size:
                                break
                if done >= part.size:
                    continue                        # the loop's size checks decide
                raise ConnectionError("the connection closed early")
            except (OSError, http.client.HTTPException, KeyError, ValueError) as e:
                if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
                    raise LocalAIError("The disk filled up during the download.") from e
                tries += 1
                if tries > 3 or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410)):
                    raise LocalAIError(f"Couldn't download {part.label}: {e}. What it got so far is kept, so you can "
                                       "try again and it will carry on from there.") from e
                for _ in range(10 * tries):
                    if cancelled():
                        raise Cancelled from None
                    time.sleep(0.1)
        progress(part.size, part.size, "checking " + part.label)
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            while b := f.read(1 << 20):
                if cancelled():
                    raise Cancelled
                h.update(b)
        if h.hexdigest() != part.sha256:
            os.remove(tmp)
            raise LocalAIError(f"The download of {part.label} didn't match its checksum, so it was thrown away. "
                               "Please try again.")
        os.replace(tmp, final)
        return final

    def remove(self) -> None:
        """Delete everything that was downloaded (the server must be stopped)."""
        shutil.rmtree(self.program_dir, ignore_errors=True)
        shutil.rmtree(self.program_dir + ".new", ignore_errors=True)
        for name in (self.runtime.name, self.model.name, self.runtime.name + ".part", self.model.name + ".part", LOG):
            p = os.path.join(self.root, name)
            if os.path.exists(p):
                os.remove(p)

    def size_on_disk(self) -> int:
        n = 0
        for d, _s, files in os.walk(self.root):
            n += sum(os.path.getsize(os.path.join(d, f)) for f in files)
        return n


# ------------------------------------------------------------------------------------ the running program
def _tie_to_this_process(proc) -> object | None:
    """Windows: end the server if the app is killed or crashes, by way of a job object. Returns its handle."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = w.HANDLE
        k.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
        k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        job = k.CreateJobObjectW(None, None)
        info = Extended()
        info.Basic.LimitFlags = 0x2000              # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if job and k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k.AssignProcessToJobObject(job, int(proc._handle))
        return job
    except Exception:  # noqa: BLE001 - only a safety net; stop() still ends it normally
        return None


class Server:
    """llama-server on this PC, for this app only."""

    def __init__(self, store: Store, log_path: str | None = None):
        self.store = store
        self.log_path = log_path or os.path.join(store.root, LOG)
        self.proc: subprocess.Popen | None = None
        self.port = 0
        self._key = ""
        self._job = None
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self.last_used = 0.0

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def command(self) -> list[str]:
        threads = max(2, min(8, (os.cpu_count() or 4) // 2))        # leave the other half to the radio
        return [self.store.program, "-m", self.store.model_path, "--host", "127.0.0.1", "--port", str(self.port),
                "--offline", "--no-ui", "--no-slots", "-c", str(CONTEXT), "-np", "2", "-t", str(threads),
                "-tb", str(threads), "--prio", "-1", "--cache-ram", "0", "--reasoning", "off"]

    def start(self, timeout: float = 180.0, cancelled=lambda: False) -> None:
        with self._lock:
            if cancelled():                                     # the app is closing, or switched to the guide
                raise Cancelled
            if self.running():
                return
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                self.port = s.getsockname()[1]
            self._key = secrets.token_hex(16)
            env = dict(os.environ, LLAMA_API_KEY=self._key)     # in the environment: command lines are visible to all
            env.pop("LLAMA_ARG_HOST", None)
            if getattr(sys, "frozen", False):                   # the Visual C++ runtime that ships with the app
                here = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
                env["PATH"] = os.pathsep.join([here, os.path.join(here, "PySide6"), env.get("PATH", "")])
            kw = {}
            if sys.platform == "win32":
                kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            try:
                with open(self.log_path, "wb") as log:
                    self.proc = subprocess.Popen(self.command(), stdin=subprocess.DEVNULL, stdout=log,
                                                 stderr=subprocess.STDOUT, env=env, cwd=self.store.program_dir, **kw)
            except OSError as e:
                raise LocalAIError(f"Windows couldn't start the small AI: {e}") from e
            self._job = _tie_to_this_process(self.proc)
            self.last_used = time.monotonic()
        t0 = time.monotonic()
        while True:
            if cancelled():
                raise Cancelled
            if not self.running():
                raise LocalAIError("The small AI stopped while starting. The details are in " + self.log_path)
            if self._healthy():
                return
            if time.monotonic() - t0 > timeout:
                self.stop()
                raise LocalAIError("The small AI took too long to start. The details are in " + self.log_path)
            time.sleep(0.2)

    def _healthy(self) -> bool:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            c.close()

    def stop(self) -> None:
        with self._lock:
            p, self.proc = self.proc, None
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(5)
            if self._job:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self._job))
                self._job = None

    def stop_if_idle(self, seconds: float = IDLE_SECONDS) -> bool:
        if self.running() and self._conn is None and time.monotonic() - self.last_used > seconds:
            self.stop()
            return True
        return False

    def chat(self, messages: list[dict], max_tokens: int = 400, schema: dict | None = None, on_text=None,
             cancelled=lambda: False) -> str:
        """The reply; with on_text it is also handed over piece by piece. Hanging up makes the server stop writing."""
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0 if schema else 0.2, "stream": True,
                "cache_prompt": True, "id_slot": 0 if schema else 1}    # each keeps its own fixed beginning ready
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
        self.last_used = time.monotonic()
        c = self._conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)   # direct: never by a proxy
        out = []
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body),
                      {"Content-Type": "application/json", "Authorization": "Bearer " + self._key})
            r = c.getresponse()
            if r.status != 200:
                raise LocalAIError(f"The small AI couldn't answer ({r.status}): {r.read(300).decode('utf-8', 'replace')}")
            for raw in r:
                if cancelled():
                    raise Cancelled
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                d = json.loads(data)
                if "error" in d:
                    raise LocalAIError(f"The small AI couldn't answer: {d['error'].get('message', d['error'])}")
                piece = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content")
                if piece:
                    out.append(piece)
                    if on_text:
                        on_text(piece)
        except (OSError, http.client.HTTPException, ValueError) as e:
            if cancelled():
                raise Cancelled from e
            raise LocalAIError(f"The small AI stopped answering: {e}") from e
        finally:
            c.close()
            self._conn = None
            self.last_used = time.monotonic()
        return "".join(out)


# ------------------------------------------------------------------------------------ asking
# These are measured or looked up, and the guide does that exactly; an AI would only make it less sure.
GUIDE_KINDS = ("scan", "identify", "transmit", "settings", "frequency")


def ask(server: Server, guide, q: str, ctx, history=(), on_text=None, cancelled=lambda: False):
    """Answer one question with the small AI. Returns an assistant.Answer whose buttons come from the guide."""
    first = guide.answer(q, ctx)
    if first.kind in GUIDE_KINDS:
        return first
    server.start(cancelled=cancelled)
    msgs, schema = guide.route_prompt(q, history)
    try:
        picked = json.loads(server.chat(msgs, 60, schema, cancelled=cancelled)).get("topics", [])
    except (ValueError, AttributeError):
        picked = []
    topics = guide.merge_topics(q, picked)
    text = server.chat(guide.answer_prompt(q, topics, ctx, history), 400, on_text=on_text, cancelled=cancelled).strip()
    if not text:
        return first
    return guide.ai_answer(text, q, topics, ctx)
