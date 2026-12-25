"""Processor and graphics-card load, for the little monitors on the status bar.

Processor: this app's share of the whole PC (like Task Manager's CPU column) and the whole
PC's load. psutil is used when it's installed; otherwise the app's own time comes from
os.times() and the PC's from GetSystemTimes (Windows) or /proc/stat (Linux).

Graphics card (NVIDIA): utilisation % and memory, polled every 2 s in a background thread,
through NVML (the nvidia-ml-py package, imported as pynvml) when it's installed, otherwise
by running `nvidia-smi`. Anything missing or failing just leaves the reading empty.

Nothing here needs Qt, so it can be tested on its own.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

try:  # optional
    import psutil  # type: ignore
except Exception:  # noqa: BLE001
    psutil = None


# --------------------------------------------------------------------------
# Processor
# --------------------------------------------------------------------------
def _system_times() -> tuple[float, float] | None:
    """(busy, total) processor time of the whole PC so far, in any unit; None if unknown."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel),
                                                         ctypes.byref(user)):
                return None

            def v(ft):
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime
            total = v(kernel) + v(user)             # kernel time includes idle time
            return float(total - v(idle)), float(total)
        except Exception:  # noqa: BLE001
            return None
    try:
        with open("/proc/stat", encoding="ascii") as f:
            parts = f.readline().split()
        if parts[0] != "cpu":
            return None
        vals = [float(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)     # idle + iowait
        total = sum(vals[:8])                                     # not guest (already in user)
        return total - idle, total
    except (OSError, ValueError, IndexError):
        return None


class CpuMonitor:
    """Call sample() every second or two: (app %, PC %) since the previous call.
    Both are % of the whole PC (all cores = 100 %); PC % is None when it can't be read."""

    def __init__(self):
        self.ncpu = max(1, os.cpu_count() or 1)
        self.source = "psutil" if psutil is not None else "os.times"
        self._proc = None
        if psutil is not None:
            try:
                self._proc = psutil.Process()
                self._proc.cpu_percent(None)
                psutil.cpu_percent(None)
            except Exception:  # noqa: BLE001
                self._proc = None
                self.source = "os.times"
        self._last_proc = self._proc_time()
        self._last_sys = _system_times()
        self.app_pct: float | None = None
        self.sys_pct: float | None = None

    @staticmethod
    def _proc_time() -> tuple[float, float]:
        t = os.times()
        return t.user + t.system, time.monotonic()

    def sample(self) -> tuple[float | None, float | None]:
        if self._proc is not None:
            try:
                self.app_pct = min(100.0, self._proc.cpu_percent(None) / self.ncpu)
                self.sys_pct = float(psutil.cpu_percent(None))
                return self.app_pct, self.sys_pct
            except Exception:  # noqa: BLE001 - fall back to the plain way
                self._proc = None
                self.source = "os.times"
        cpu, wall = self._proc_time()
        c0, w0 = self._last_proc
        self._last_proc = (cpu, wall)
        if wall - w0 > 0.05:
            self.app_pct = max(0.0, min(100.0, 100.0 * (cpu - c0) / (wall - w0) / self.ncpu))
        st = _system_times()
        if st is not None and self._last_sys is not None and st[1] > self._last_sys[1]:
            self.sys_pct = max(0.0, min(100.0, 100.0 * (st[0] - self._last_sys[0]) / (st[1] - self._last_sys[1])))
        self._last_sys = st
        return self.app_pct, self.sys_pct


# --------------------------------------------------------------------------
# Graphics card
# --------------------------------------------------------------------------
@dataclass
class GpuReading:
    util_pct: float | None = None
    mem_used_mb: float | None = None
    mem_total_mb: float | None = None
    name: str = ""
    source: str = ""          # "NVML" / "nvidia-smi"
    time: float = 0.0


def _nvml_reader():
    """A function returning a GpuReading for card 0 through NVML, or None if NVML can't be used."""
    try:
        import pynvml  # type: ignore  (package nvidia-ml-py)
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        name = name.decode(errors="replace") if isinstance(name, bytes) else str(name)
    except Exception:  # noqa: BLE001
        return None

    def read() -> GpuReading:
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        return GpuReading(float(u.gpu), m.used / 2 ** 20, m.total / 2 ** 20, name, "NVML", time.time())
    return read


def parse_nvidia_smi(text: str) -> GpuReading | None:
    """First line of `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,name
    --format=csv,noheader,nounits`."""
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            util = float(parts[0]) if parts[0] not in ("[N/A]", "N/A", "") else None
            used, total = float(parts[1]), float(parts[2])
        except ValueError:
            continue
        return GpuReading(util, used, total, ",".join(parts[3:]).strip(), "nvidia-smi", time.time())
    return None


def _smi_path() -> str | None:
    p = shutil.which("nvidia-smi")
    if p:
        return p
    if os.name == "nt":   # the driver puts it here; not always on PATH
        for c in (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
                  os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation",
                               "NVSMI", "nvidia-smi.exe")):
            if os.path.isfile(c):
                return c
    return None


def _smi_reader():
    exe = _smi_path()
    if not exe:
        return None

    def read() -> GpuReading | None:
        r = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total,name",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           errors="replace", timeout=5, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[:200])
        return parse_nvidia_smi(r.stdout)
    return read


class GpuMonitor:
    """Polls the card every `interval` s in a daemon thread; `latest` is the last reading
    (None until the first one, or when the card can't be read)."""

    def __init__(self, interval: float = 2.0, reader=None):
        self.interval = interval
        self._reader = reader
        self.latest: GpuReading | None = None
        self.error = ""
        self.available = True          # False once no way to read the card was found
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        reader = self._reader or _nvml_reader() or _smi_reader()
        if reader is None:
            self.available = False
            self.error = "no NVIDIA driver tools found (NVML / nvidia-smi)"
            return
        fails = 0
        while not self._stop.is_set():
            try:
                r = reader()
                if r is not None:
                    self.latest = r
                    self.error = ""
                    fails = 0
            except Exception as e:  # noqa: BLE001 - driver busy, nvidia-smi hung...
                fails += 1
                self.error = f"{type(e).__name__}: {e}"[:200]
                if fails >= 5:       # stop trying (and spawning processes) after 5 failures in a row
                    self.available = False
                    self.latest = None
                    return
            self._stop.wait(self.interval)


def fmt_mb(mb: float | None) -> str:
    if mb is None:
        return "?"
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB"
