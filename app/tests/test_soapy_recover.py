"""SoapySDR source: one in-place stream restart on a stall, and a close that never double-frees."""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import sources  # noqa: E402

TIMEOUT, OVERFLOW = -1, -4


class _SR:
    def __init__(self, ret):
        self.ret = ret


class _Dev:
    def __init__(self, stall_reads):
        self.stall = stall_reads
        self.activations = 0
        self.closed = 0

    def setupStream(self, *a):
        return object()

    def activateStream(self, st):
        self.activations += 1
        self.stall = 0 if self.activations > 1 else self.stall

    def deactivateStream(self, st):
        pass

    def closeStream(self, st):
        pass

    def readStream(self, st, bufs, n, timeoutUs=0):
        if self.stall:
            import time
            time.sleep(0.25)
            return _SR(TIMEOUT)
        bufs[0][:n] = 1
        return _SR(n)

    def close(self):
        self.closed += 1


def _src(stall):
    s = object.__new__(sources.SoapySource)
    s._soapy = types.SimpleNamespace(SOAPY_SDR_RX=0, SOAPY_SDR_CF32="CF32", SOAPY_SDR_TIMEOUT=TIMEOUT,
                                     SOAPY_SDR_OVERFLOW=OVERFLOW, Device=None)
    s.profile = types.SimpleNamespace(driver="other")
    s.dev = _Dev(stall)
    s.stream = None
    s._buf = np.zeros(0, np.complex64)
    s.overflows = 0
    s.name = "HackRF One"
    s.start()
    return s


def test_stall_restarts_stream_once():
    s = _src(stall=True)
    x = s.read(4096)
    assert x.size == 4096 and s.dev.activations == 2 and s.restarts == 1


def test_close_is_idempotent():
    s = _src(stall=False)
    dev = s.dev
    s.close()
    s.close()
    assert dev.closed == 1 and s.dev is None


if __name__ == "__main__":
    test_stall_restarts_stream_once()
    test_close_is_idempotent()
    print("ok  soapy recover")
