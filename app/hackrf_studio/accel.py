"""GPU acceleration (NVIDIA CUDA through CuPy), with the processor as the fallback.

Only the GPU edition bundles CuPy. Without it, or without a working NVIDIA card and
driver, `available()` is False and every caller keeps using numpy, exactly as before.

How a job decides where to run
------------------------------
Each accelerated job (the waterfall FFT, the multi-channel filter bank, the listening
filter, FPV video) asks `use_gpu(op, key)`. The answer comes from a table that
`Tuner` fills in the background when the app starts: it runs every job both ways
on test signals of the sizes the app really uses, checks that the GPU result matches
the processor's, and picks whichever is faster. Until the table is ready the job
runs on the processor, so nothing waits for the GPU to warm up. The table is saved
(per graphics card, driver and app version) so later starts skip the timing.

Everything GPU-side is written against the numpy API (`xp`), so the same code runs
on numpy in the tests (see `use_fake_gpu`).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import __version__

# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


@dataclass
class GpuInfo:
    ok: bool = False
    name: str = ""
    memory_gb: float = 0.0
    cuda: str = ""
    driver: str = ""
    sm: str = ""
    cores: int = 0
    reason: str = ""             # why there's no GPU (shown in the GPU dialog)
    fake: bool = False


_lock = threading.RLock()
_xp = None                       # cupy, or numpy when faked
_info: GpuInfo | None = None
_enabled = True                  # the user's on/off switch
_decisions: dict[str, dict] = {}  # key -> {"gpu": bool, "cpu_ms", "gpu_ms", "ok"}
_tuning_done = threading.Event()
_listeners: list = []


def _sm_cores(major: int, minor: int) -> int:
    """CUDA cores per multiprocessor for a compute capability (approximate for new ones)."""
    return {(3, 0): 192, (3, 5): 192, (3, 7): 192, (5, 0): 128, (5, 2): 128, (6, 0): 64, (6, 1): 128,
            (7, 0): 64, (7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 7): 128, (8, 9): 128, (9, 0): 128,
            (10, 0): 128, (12, 0): 128}.get((major, minor), 128)


def _nvml_driver() -> str:
    """The NVIDIA display driver version from NVML (works even when CUDA doesn't), or ''."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            v = pynvml.nvmlSystemGetDriverVersion()
            return v.decode() if isinstance(v, bytes) else str(v)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - no NVML, no card
        return ""


def probe_log_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "HackRF Studio", "gpu-check.log")


def _write_probe_log(lines: list[str]) -> None:
    try:
        p = probe_log_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass


_STEP_HELP = {
    "load CuPy": "a part of the GPU edition is missing from this download",
    "find the card": "the NVIDIA driver is missing or too old for CUDA 12.9: install the newest "
                     "NVIDIA driver (GeForce Experience / nvidia.com) and restart the PC",
    "read the card": "the NVIDIA driver didn't answer: restart the PC, then update the NVIDIA driver",
    "run a GPU kernel": "the driver couldn't run the app's GPU code: update the NVIDIA driver",
    "run a GPU FFT": "cuFFT (NVIDIA's FFT library) didn't load or run: update the NVIDIA driver; if that "
                     "doesn't help, send the details from the GPU window",
}


def _probe() -> GpuInfo:
    """Check the card one step at a time, so the GPU window can say exactly which step failed and why.
    Every step is also written to gpu-check.log (Tools > GPU acceleration > Copy details)."""
    if os.environ.get("HACKRF_STUDIO_NO_GPU"):
        return GpuInfo(reason="turned off (HACKRF_STUDIO_NO_GPU)")
    import traceback
    drv_nvml = _nvml_driver()
    log = [f"NVIDIA driver (NVML): {drv_nvml or 'not found'}",
           f"CUDA_PATH={os.environ.get('CUDA_PATH', '')}", f"CUDA_HOME={os.environ.get('CUDA_HOME', '')}"]
    step = "load CuPy"
    info = GpuInfo()
    try:
        import cupy as cp
        log.append(f"CuPy {cp.__version__}")
        step = "find the card"
        n = cp.cuda.runtime.getDeviceCount()
        if n < 1:
            raise RuntimeError("no NVIDIA graphics card found")
        step = "read the card"
        dev = cp.cuda.Device(0)
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
        major, minor = int(props["major"]), int(props["minor"])
        rt = cp.cuda.runtime.runtimeGetVersion()
        drv = cp.cuda.runtime.driverGetVersion()
        info = GpuInfo(ok=True, name=name, memory_gb=dev.mem_info[1] / 2 ** 30,
                       cuda=f"{rt // 1000}.{rt % 1000 // 10}", driver=f"{drv // 1000}.{drv % 1000 // 10}",
                       sm=f"{major}.{minor}", cores=int(props["multiProcessorCount"]) * _sm_cores(major, minor))
        log.append(f"card: {name}, compute {major}.{minor}, CUDA runtime {info.cuda}, driver supports CUDA {info.driver}")
        step = "run a GPU kernel"
        a = cp.arange(1024, dtype=cp.float32)
        if abs(float((a * 2).sum().get()) - 1047552.0) > 1.0:
            raise RuntimeError("GPU arithmetic gave a wrong answer")
        step = "run a GPU FFT"
        f = cp.fft.fft(a.astype(cp.complex64))
        if abs(float(cp.abs(f[0]).get()) - 523776.0) > 1.0:
            raise RuntimeError("GPU FFT gave a wrong answer")
        cp.cuda.Stream.null.synchronize()
        log.append("all checks passed")
        _write_probe_log(log)
        return info
    except Exception as e:  # noqa: BLE001 - old driver, no card, missing library, ...
        log += [f"FAILED at: {step}", traceback.format_exc()]
        _write_probe_log(log)
        drv_txt = f" Driver {drv_nvml}." if drv_nvml else ""
        return GpuInfo(reason=(f"couldn't {step} ({type(e).__name__}: {str(e)[:160]}). "
                               f"Likely fix: {_STEP_HELP.get(step, 'update the NVIDIA driver')}.{drv_txt}")[:500])


def parts_check() -> list[tuple[str, bool, str]]:
    """Try every GPU part on its own and report each one (the GPU window's "Test every GPU part"):
    the driver, each bundled NVIDIA library file, each Python module CuPy loads by name, then the
    card itself (kernel, FFT through CuPy and through nvmath). Nothing stops at the first failure."""
    import glob
    import importlib
    import sys
    out: list[tuple[str, bool, str]] = []

    def run(name, fn):
        try:
            out.append((name, True, str(fn() or "ok")))
        except BaseException as e:  # noqa: BLE001 - report everything, including SystemExit from a module
            out.append((name, False, f"{type(e).__name__}: {str(e)[:300]}"))

    drv = _nvml_driver()
    out.append(("NVIDIA driver", bool(drv), drv or "NVML didn't answer: driver missing or not running"))
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(sys.executable))
    cuda_bin = os.path.join(base, "cuda", "bin")
    dlls = sorted(glob.glob(os.path.join(cuda_bin, "*.dll")))
    if os.name == "nt":
        import ctypes
        for d in dlls:
            run(f"library {os.path.basename(d)}", lambda d=d: ctypes.WinDLL(d) and "loads")
    else:
        out.append(("NVIDIA library files", bool(dlls), f"{len(dlls)} in {cuda_bin}"))
    mods = ["cupy", "cupy.fft", "cupy.cuda.cufft", "cuda.bindings.runtime", "cuda.core", "nvmath",
            "nvmath.bindings.cycufft", "nvmath.fft"]
    lst = os.path.join(base, "gpu_modules.txt")
    if os.path.isfile(lst):
        with open(lst, encoding="utf-8") as f:
            mods += [m.strip() for m in f if m.strip() and m.strip() not in mods
                     and not m.startswith(("nvmath.device", "nvmath.distributed", "nvmath.sparse",
                                           "nvmath.linalg", "nvmath.tensor", "nvmath.bindings.nvpl"))]
    for m in mods:
        run(f"module {m}", lambda m=m: importlib.import_module(m) and "imports")

    def card():
        import cupy as cp
        n = cp.cuda.runtime.getDeviceCount()
        p = cp.cuda.runtime.getDeviceProperties(0)
        nm = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
        return f"{n} card(s): {nm}, compute {p['major']}.{p['minor']}"
    run("find the card", card)

    def kernel():
        import cupy as cp
        v = float((cp.arange(1024, dtype=cp.float32) * 2).sum().get())
        if abs(v - 1047552.0) > 1:
            raise RuntimeError(f"wrong answer {v}")
        return "right answer"
    run("GPU arithmetic", kernel)

    def fft_cupy():
        import cupy as cp
        f = cp.fft.fft(cp.arange(1024, dtype=cp.complex64))
        if abs(float(cp.abs(f[0]).get()) - 523776.0) > 1:
            raise RuntimeError("wrong answer")
        return "right answer"
    run("GPU FFT (CuPy)", fft_cupy)

    def fft_nvmath():
        import cupy as cp
        import nvmath
        f = nvmath.fft.fft(cp.arange(1024, dtype=cp.complex64))
        if abs(float(cp.abs(f[0]).get()) - 523776.0) > 1:
            raise RuntimeError("wrong answer")
        return "right answer"
    run("GPU FFT (nvmath)", fft_nvmath)
    lines = [f"{'OK  ' if ok else 'FAIL'} {n}: {d}" for n, ok, d in out]
    _write_probe_log(["Test every GPU part"] + lines)
    return out


def info() -> GpuInfo:
    global _info, _xp
    with _lock:
        if _info is None:
            _info = _probe()
            if _info.ok and not _info.fake:
                import cupy as cp
                _xp = cp
                _apply_memory_limit()
        return _info


def available() -> bool:
    return info().ok


def enabled() -> bool:
    return _enabled and available()


def set_enabled(on: bool) -> None:
    global _enabled
    _enabled = bool(on)
    _notify()


def xp():
    """The array module for GPU work (cupy; numpy when faked). Only call when available()."""
    info()
    return _xp


def use_fake_gpu(on: bool = True) -> None:
    """Tests: pretend numpy is the GPU, so every GPU code path runs here."""
    global _info, _xp, _enabled, _manual
    with _lock:
        _decisions.clear()
        _manual = Manual()
        _tuning_done.clear()
        _enabled = True
        if on:
            _info = GpuInfo(ok=True, name="Fake GPU (numpy)", fake=True, cuda="-", driver="-", sm="-")
            _xp = np
        else:
            _info = None
            _xp = None


def to_device(a):
    x = _xp
    if x is np or x is None:
        return np.asarray(a)
    return x.asarray(a)


def to_host(a) -> np.ndarray:
    if isinstance(a, np.ndarray):
        return a
    return a.get()


def sync() -> None:
    x = _xp
    if x is not None and x is not np:
        x.cuda.get_current_stream().synchronize()


# One upload of each radio block, shared by every job that runs on it in the radio thread.
_shared = threading.local()


def shared_upload(iq: np.ndarray):
    """Device copy of a host IQ block; the same block isn't uploaded twice (per thread)."""
    c = getattr(_shared, "c", None)
    if c is not None and c[0] is iq and c[1] == iq.size:
        return c[2]
    d = to_device(np.ascontiguousarray(iq, np.complex64))
    _shared.c = (iq, iq.size, d)
    return d


def free_memory() -> None:
    """Hand cached GPU memory back (after a mode stops)."""
    x = _xp
    if x is not None and x is not np:
        try:
            # plans first: their work areas go back to the pool, which is then emptied
            # (the plan cache is per thread, so this clears the calling thread's plans)
            x.fft.config.get_plan_cache().clear()
            x.get_default_memory_pool().free_all_blocks()
            x.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------
def rate_bucket(fs: float) -> str:
    """Sample rates are grouped so a decision covers nearby rates."""
    for r in (2.5e6, 5e6, 10.5e6, 16.5e6):
        if fs <= r:
            return f"{int(round(r / 1e6))}M"
    return "20M"


def key(op: str, fs: float, extra="") -> str:
    return f"{op}|{rate_bucket(fs)}|{extra}"


def use_gpu(op: str, k: str) -> bool:
    """Should this job run on the GPU now? The user's choice for the job (Tools > GPU
    acceleration) wins; on Auto it's the tuner's measurement, weighed by the balance setting.
    False until the tuner has measured it, unless the user put the job on the GPU."""
    return where(op, k)[0]


def where(op: str, k: str) -> tuple[bool, str]:
    """(runs on the GPU, why) for a job, for use_gpu() and the GPU dialog.
    Called from the radio thread every block, so it only reads: the manual settings are
    replaced as a whole (never changed in place) and the tuner's table is read by single
    dict lookups or a snapshot."""
    if not enabled():
        return False, "GPU off"
    m = _manual                                  # one read: a consistent snapshot
    d = _decisions.get(k)
    if d is None:
        d = _nearest(op, k)
    choice = m.overrides.get(k) or m.overrides.get(op) or "auto"
    if choice == "cpu":
        return False, "set to processor"
    if choice == "gpu":
        if d is not None and (d.get("error") or not d.get("ok", True)):
            # a job that crashed or gave a wrong answer on the card stays on the processor
            return False, "set to GPU, but it failed the GPU check"
        return True, "set to GPU"
    if d is None:
        return False, "not measured yet"
    if d.get("error"):
        return False, "GPU failed"
    if not d.get("ok", True):
        return False, "GPU result didn't match"
    return _auto_gpu(d, m.balance), "automatic"


def _auto_gpu(d: dict, balance: int) -> bool:
    """The tuner's pick for a measured job, at the given balance (see BALANCE). At the default
    balance that's the tuner's own verdict; otherwise it's weighed again from its timings."""
    balance = _clamp_balance(balance)
    if balance == DEFAULT_BALANCE:
        return bool(d.get("gpu"))
    try:
        cpu_ms, gpu_ms = float(d["cpu_ms"]), float(d["gpu_ms"])
    except (KeyError, TypeError, ValueError):
        return bool(d.get("gpu"))
    return gpu_ms < BALANCE[balance][1] * cpu_ms


# --------------------------------------------------------------------------
# Manual controls (Tools > GPU acceleration): per-task choice, balance, memory cap
# --------------------------------------------------------------------------
# The jobs the user can steer, by op (every size and sample rate of that job)
TASKS = {"psd": "Waterfall FFT", "demod": "Listening filter",
         "chz": "Multi-channel filter bank (trunking, ACARS, railroad...)", "fpv": "FPV video"}
CHOICES = ("auto", "cpu", "gpu")
# How strongly to favour the card: a measured job goes to the GPU when
# GPU time < factor x processor time. "Balanced" is the tuner's own rule.
BALANCE = (("Processor first: GPU only when it's twice as fast", 0.5),
           ("Lean to the processor", 0.7),
           ("Balanced (automatic)", 0.85),
           ("Lean to the GPU: frees the processor even if the GPU is a bit slower", 1.15),
           ("GPU first: everything the GPU can do, even if it's slower", 1.6))
DEFAULT_BALANCE = 2


@dataclass(frozen=True)
class Manual:
    overrides: dict = field(default_factory=dict)   # op or full key -> "cpu" / "gpu"
    balance: int = DEFAULT_BALANCE
    mem_limit_pct: int = 0                          # 0 = no cap on CuPy's memory pool


_manual = Manual()


def _clamp_balance(b) -> int:
    try:
        return max(0, min(len(BALANCE) - 1, int(b)))
    except (TypeError, ValueError):
        return DEFAULT_BALANCE


def manual() -> Manual:
    return _manual


def override(op_or_key: str) -> str:
    return _manual.overrides.get(op_or_key, "auto")


def set_override(op_or_key: str, choice: str) -> None:
    """Force a job onto the processor ("cpu") or the GPU ("gpu"), or give it back to the
    tuner ("auto"). An op ("psd") covers every size of it; a full key only that one."""
    global _manual
    choice = choice if choice in CHOICES else "auto"
    with _lock:
        o = dict(_manual.overrides)
        if choice == "auto":
            o.pop(op_or_key, None)
        else:
            o[op_or_key] = choice
        _manual = Manual(o, _manual.balance, _manual.mem_limit_pct)
    _notify()


def balance() -> int:
    return _manual.balance


def set_balance(level: int) -> None:
    global _manual
    with _lock:
        _manual = Manual(_manual.overrides, _clamp_balance(level), _manual.mem_limit_pct)
    _notify()


def memory_limit_pct() -> int:
    return _manual.mem_limit_pct


def set_memory_limit(pct: int) -> None:
    """Cap the GPU memory this app keeps (CuPy's pool) at pct % of the card; 0 = no cap.
    A job that needs more than the cap fails on the GPU and is run on the processor."""
    global _manual
    try:
        pct = max(0, min(100, int(pct)))
    except (TypeError, ValueError):
        pct = 0
    with _lock:
        _manual = Manual(_manual.overrides, _manual.balance, pct)
    _apply_memory_limit()
    _notify()


def _apply_memory_limit() -> None:
    x = _xp
    if x is None or x is np:
        return
    try:
        pool = x.get_default_memory_pool()
        pct = _manual.mem_limit_pct
        pool.set_limit(fraction=pct / 100.0) if pct else pool.set_limit(size=0)
    except Exception:  # noqa: BLE001 - an old CuPy without limits
        pass


def reset_manual() -> None:
    """Back to automatic: no per-job choices, balanced, no memory cap."""
    global _manual
    with _lock:
        _manual = Manual()
    _apply_memory_limit()
    _notify()


def manual_state() -> dict:
    """The manual settings as plain data (saved by the app as JSON)."""
    m = _manual
    return {"overrides": dict(m.overrides), "balance": m.balance, "mem_limit_pct": m.mem_limit_pct}


def load_manual_state(d) -> None:
    """Restore manual_state() output; anything unreadable is ignored."""
    global _manual
    if isinstance(d, str):
        try:
            d = json.loads(d) if d else {}
        except ValueError:
            d = {}
    if not isinstance(d, dict):
        d = {}
    o = d.get("overrides") if isinstance(d.get("overrides"), dict) else {}
    o = {str(k): v for k, v in o.items() if v in ("cpu", "gpu")}
    try:
        pct = max(0, min(100, int(d.get("mem_limit_pct", 0))))
    except (TypeError, ValueError):
        pct = 0
    with _lock:
        _manual = Manual(o, _clamp_balance(d.get("balance", DEFAULT_BALANCE)), pct)
    _apply_memory_limit()
    _notify()


def gpu_job_count() -> tuple[int, int]:
    """(jobs that run on the GPU now, jobs measured), with the manual settings applied."""
    d = decisions()
    return sum(1 for k in d if where(k.split("|")[0], k)[0]), len(d)


def memory_in_use() -> tuple[int, int]:
    """(bytes this app holds on the card, bytes its pool has reserved); (0, 0) without a GPU."""
    x = _xp
    if x is None or x is np:
        return 0, 0
    try:
        pool = x.get_default_memory_pool()
        return int(pool.used_bytes()), int(pool.total_bytes())
    except Exception:  # noqa: BLE001
        return 0, 0


def _nearest(op: str, k: str):
    # same op and rate bucket, any extra: use the one measured for the closest size
    parts = k.split("|")
    best = None
    # a snapshot: the tuner thread adds decisions while the radio thread asks
    for kk, d in list(_decisions.items()):
        p = kk.split("|")
        if p[0] == op and p[1] == parts[1]:
            try:
                dist = abs(math.log2(max(1, int(p[2]))) - math.log2(max(1, int(parts[2]))))
            except (ValueError, IndexError):
                dist = 0 if p[2:] == parts[2:] else 99
            if best is None or dist < best[0]:
                best = (dist, d)
    return best[1] if best else None


def decisions() -> dict[str, dict]:
    return dict(_decisions)


def tuning_done() -> bool:
    return _tuning_done.is_set()


def on_change(fn) -> None:
    _listeners.append(fn)


def _notify() -> None:
    for fn in list(_listeners):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------
# Tuner
# --------------------------------------------------------------------------
def _cache_path() -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "HackRF Studio", "gpu_tuning.json")


def _signature() -> str:
    i = info()
    return f"{i.name}|{i.driver}|{i.cuda}|{__version__}"


def _bench(fn, x, reps: int, budget_s: float = 0.4) -> float:
    """Median wall time (ms) of fn(x); the GPU queue is drained so its time is real."""
    times = []
    t_end = time.perf_counter() + budget_s
    for _ in range(reps):
        # every real block is a new upload: don't let the timing reuse the last one's copy
        _shared.c = None
        t0 = time.perf_counter()
        fn(x)
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
        if time.perf_counter() > t_end and len(times) >= 3:
            break
    times.sort()
    return times[len(times) // 2]


def _close(a, b, rtol: float) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.size == 0:
        return True
    scale = float(np.max(np.abs(b))) + 1e-12
    return float(np.max(np.abs(a - b))) <= rtol * scale


@dataclass
class Job:
    """One configuration to tune: make(force) builds a fresh object forced to "cpu" or "gpu";
    run(obj, x) returns its output (host arrays) for comparison."""
    op: str
    key: str
    label: str
    make: object
    run: object
    n: int
    rtol: float = 2e-3
    reps: int = 8
    blocks: int = 3            # blocks fed before timing (state warm-up, cuFFT plans)
    extra: dict = field(default_factory=dict)


def default_jobs() -> list[Job]:
    """The configurations the app really uses."""
    from . import dsp
    from .decoders.acars import Channelizer
    jobs: list[Job] = []
    for fs in (2e6, 4e6, 8e6, 10e6, 20e6):
        n = max(16384, int(fs * 0.02)) // 1024 * 1024
        for nfft in (2048, 8192, 65536):
            if n < 2 * nfft:
                continue
            jobs.append(Job("psd", key("psd", fs, nfft), f"Waterfall FFT {nfft} at {fs / 1e6:g} Msps",
                            make=lambda force, nfft=nfft: dsp.PsdComputer(nfft, force=force),
                            run=lambda o, x: o.compute(x), n=n, rtol=0.01, extra={"ref": True}))
        for mode in ("WFM", "NFM"):
            jobs.append(Job("demod", key("demod", fs, mode), f"Listening filter {mode} at {fs / 1e6:g} Msps",
                            make=lambda force, fs=fs, mode=mode: dsp.Demodulator(fs, mode, 0.17 * fs, force=force),
                            run=lambda o, x: o.process(x), n=n, rtol=2e-2))
        for c in (1, 8, 32):
            offs = list(np.linspace(-0.35 * fs, 0.35 * fs, c)) if c > 1 else [0.1 * fs]
            jobs.append(Job("chz", key("chz", fs, c), f"Filter bank {c} channel{'s' if c > 1 else ''} at "
                                                       f"{fs / 1e6:g} Msps",
                            make=lambda force, fs=fs, offs=offs: Channelizer(fs, offs, force=force),
                            run=lambda o, x: o.process(x), n=n, rtol=5e-3))
    for fs in (8e6, 10e6, 20e6):
        jobs.append(Job("fpv", key("fpv", fs, ""), f"FPV video at {fs / 1e6:g} Msps",
                        make=lambda force, fs=fs: _fpv_front(fs, force),
                        run=lambda o, x: o(x), n=int(fs * 0.04), rtol=2e-2, reps=5))
    return jobs


def _fpv_front(fs, force):
    from . import fpv
    return lambda x: fpv.video_front(x, fs, 0.0, force=force)


class Tuner:
    """Measures every job both ways in a background thread and fills the decision table."""

    def __init__(self, jobs=None, progress=None, use_cache: bool = True):
        self.jobs = jobs
        self.progress = progress
        self.use_cache = use_cache
        self.thread: threading.Thread | None = None
        self.log: list[str] = []

    def start(self) -> None:
        if not available():
            _tuning_done.set()
            return
        self.thread = threading.Thread(target=self.run, name="gpu-tuner", daemon=True)
        self.thread.start()

    def run(self) -> None:
        if not available():
            _tuning_done.set()
            self.log = [f"No GPU: {info().reason}"]
            return
        try:
            if self.use_cache and self._load():
                return
            jobs = self.jobs if self.jobs is not None else default_jobs()
            rng = np.random.default_rng(1)
            results = {}
            for i, j in enumerate(jobs):
                if self.progress:
                    self.progress(i, len(jobs), j.label)
                try:
                    results[j.key] = self._tune(j, rng)
                except Exception as e:  # noqa: BLE001 - a job that fails on the GPU stays on the CPU
                    results[j.key] = {"gpu": False, "ok": False, "label": j.label, "error": str(e)[:200]}
                _decisions[j.key] = results[j.key]
                self.log.append(self._line(j.key, results[j.key]))
            self._save(results)
            free_memory()
        finally:
            _tuning_done.set()
            _notify()

    @staticmethod
    def _line(k, d) -> str:
        if d.get("error"):
            return f"{d.get('label', k)}: processor (GPU failed: {d['error']})"
        if not d.get("ok", True):
            return f"{d.get('label', k)}: processor (GPU result didn't match)"
        return (f"{d.get('label', k)}: {'GPU' if d['gpu'] else 'processor'} "
                f"(processor {d['cpu_ms']:.2f} ms, GPU {d['gpu_ms']:.2f} ms)")

    def _tune(self, j: Job, rng) -> dict:
        n = j.n
        blocks = [(rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.05
                  for _ in range(j.blocks + 1)]
        # a few strong tones so filters have something real to pass
        t = np.arange(n)
        for b in blocks:
            for f in (0.013, 0.1, -0.21, 0.33):
                b += (0.3 * np.exp(2j * np.pi * f * t)).astype(np.complex64)
        cpu, gpu = j.make("cpu"), j.make("gpu")
        ref = j.make("ref") if j.extra.get("ref") else cpu   # same maths as the GPU, on the processor
        out_c = out_g = None
        for b in blocks:
            out_c = j.run(ref, b)
            out_g = j.run(gpu, b)
            if ref is not cpu:
                j.run(cpu, b)
        ok = _same(out_c, out_g, j.rtol)
        x = blocks[-1]
        cpu_ms = _bench(lambda x: j.run(cpu, x), x, j.reps)
        gpu_ms = _bench(lambda x: j.run(gpu, x), x, j.reps)
        # the GPU must win clearly: it also shares the card with the screen
        return {"gpu": bool(ok and gpu_ms < 0.85 * cpu_ms), "ok": bool(ok), "cpu_ms": round(cpu_ms, 3),
                "gpu_ms": round(gpu_ms, 3), "label": j.label}

    def _load(self) -> bool:
        try:
            with open(_cache_path(), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        if d.get("signature") != _signature() or not isinstance(d.get("decisions"), dict):
            return False
        _decisions.update(d["decisions"])
        self.log = [self._line(k, v) for k, v in d["decisions"].items()]
        return True

    def _save(self, results) -> None:
        if info().fake:
            return
        try:
            p = _cache_path()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"signature": _signature(), "saved": time.time(), "decisions": results}, f, indent=1)
        except OSError:
            pass


def _same(a, b, rtol) -> bool:
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, rtol) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    return _close(to_host(b) if not isinstance(b, np.ndarray) else b, a, rtol)


def forget_tuning() -> None:
    """Re-tune from scratch (Tools > GPU acceleration > Measure again)."""
    _decisions.clear()
    _tuning_done.clear()
    try:
        os.remove(_cache_path())
    except OSError:
        pass


def summary() -> str:
    i = info()
    if not i.ok:
        return f"Processor only: {i.reason}" if i.reason else "Processor only"
    n_gpu, n = gpu_job_count()
    state = "on" if enabled() else "off"
    tuned = (f", {n_gpu} of {n} jobs on it" if n else
             (", measuring..." if not tuning_done() else ""))
    m = _manual
    extra = []
    if m.overrides:
        extra.append(", ".join(f"{TASKS.get(k, k).split(' (')[0]}: {'GPU' if v == 'gpu' else 'processor'}"
                               for k, v in m.overrides.items()))
    if m.balance != DEFAULT_BALANCE:
        extra.append(BALANCE[m.balance][0].split(":")[0])
    if m.mem_limit_pct:
        extra.append(f"memory cap {m.mem_limit_pct}%")
    return f"GPU {state}: {i.name}{tuned}" + (f" ({'; '.join(extra)})" if extra else "")
