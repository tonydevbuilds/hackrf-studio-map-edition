"""Shared plumbing for the receivers that sit on engine.extra: process() on the
radio thread only copies the block onto a queue and a worker thread does the
work (or, with threaded=False, the work happens inside process()).  Used by eot,
activity, meters, trunk_fsk and railroad; the older receivers (ism, acars, lora,
sonde, lrpt, p25, p25_voice, dmr) carry their own copy of the same pattern."""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque

import numpy as np


class QueuedReceiver:
    """Subclasses implement _work(x: complex64 array, wall: float) and _reset()
    (samples were lost or the radio retuned), and put their results on
    self._out with _emit()."""

    MAX_QUEUE_BYTES = 64 << 20
    THREAD_NAME = "rx"

    def __init__(self, fs: float, threaded: bool = True):
        self.fs = float(fs)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._out: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu = 0.0
        self._sig_s = 0.0
        self._thread = None
        self._threaded = threaded

    def _start_thread(self) -> None:
        """Call at the end of the subclass __init__."""
        if self._threaded and self._thread is None:
            self._thread = threading.Thread(target=self._run, name=self.THREAD_NAME, daemon=True)
            self._thread.start()

    # ---- radio thread ------------------------------------------------------------
    def process(self, iq) -> None:
        if iq is None or len(iq) == 0 or self._stop:
            return
        now = time.time()
        if self._thread is None:
            self._timed_work(np.asarray(iq, np.complex64), now)
            return
        t0 = time.thread_time()
        x = np.array(iq, dtype=np.complex64, copy=True)
        with self._lock:
            self._q.append((x, now))
            self._q_bytes += x.nbytes
            if self._q_bytes > self.MAX_QUEUE_BYTES:
                while self._q and self._q_bytes > self.MAX_QUEUE_BYTES // 2:
                    it = self._q.popleft()
                    if isinstance(it, tuple):
                        self._q_bytes -= it[0].nbytes
                        self.dropped += 1
                self._q.appendleft("gap")
            self._cpu += time.thread_time() - t0
            self._cv.notify()

    def gap(self) -> None:
        """Samples were lost (or the radio retuned) before the next block."""
        if self._stop:
            return
        if self._thread is None:
            self._reset()
            return
        with self._lock:
            self._q.append("gap")
            self._cv.notify()

    # ---- worker --------------------------------------------------------------------
    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    self._cv.wait(0.5)
                if self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    return
                item = self._q.popleft()
                if isinstance(item, tuple):
                    self._q_bytes -= item[0].nbytes
                self._busy = True
            try:
                if isinstance(item, str):
                    self._reset()
                else:
                    self._timed_work(*item)
            except Exception:                     # never let one bad block kill the receiver
                traceback.print_exc()
                try:
                    self._reset()
                except Exception:                 # noqa: BLE001
                    traceback.print_exc()

    def _timed_work(self, x: np.ndarray, wall: float) -> None:
        t0 = time.thread_time()
        self._sig_s += x.size / self.fs
        self._work(x, wall)
        self._cpu += time.thread_time() - t0

    def _work(self, x: np.ndarray, wall: float) -> None:      # pragma: no cover - abstract
        raise NotImplementedError

    def _reset(self) -> None:                                  # pragma: no cover - abstract
        raise NotImplementedError

    def _emit(self, events: list[dict]) -> None:
        if events:
            with self._lock:
                self._out += events

    # ---- GUI side ------------------------------------------------------------------
    def take_events(self) -> list[dict]:
        with self._lock:
            out, self._out = self._out, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued has been processed (threaded mode)."""
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)

    def finish(self) -> None:
        """Treat the stream as ended (tests, end of a recording): process what is queued
        and close anything still open."""
        self.flush()
        self._reset()

    def base_stats(self) -> dict:
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        return {"cpu_s_per_s": round(self._cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                "signal_s": round(self._sig_s, 2), "backlog_s": round(backlog, 3), "dropped_blocks": self.dropped,
                "fs": self.fs}

    def stats(self) -> dict:
        return self.base_stats()

    def close(self) -> None:
        """Stops the worker; process() and gap() do nothing afterwards."""
        self._stop = True
        if self._thread is not None:
            with self._cv:
                self._q.clear()
                self._q_bytes = 0
                self._cv.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None


def fm_discriminate(z: np.ndarray, prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phase difference per sample (radians) of a (C, n) complex array, with the last
    sample of the previous block per row in `prev` (shape (C,)).  Returns (d, new prev)."""
    zz = np.concatenate([prev[:, None], z], axis=1)
    d = np.angle(zz[:, 1:] * np.conj(zz[:, :-1])).astype(np.float32)
    return d, z[:, -1].copy() if z.shape[1] else prev
