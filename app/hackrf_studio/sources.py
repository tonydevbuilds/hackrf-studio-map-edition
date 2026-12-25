"""IQ sources: a real HackRF One (via SoapySDR), a recorded file, or a simulator.

All sources deliver complex64 samples scaled to roughly +-1.0 full scale.
This app only ever opens the HackRF for *receive*.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np


class SourceError(RuntimeError):
    pass


class IQSource:
    """Common interface. Methods are only called from the radio thread."""

    name = "source"
    can_tune = True
    can_set_rate = True
    sample_rate: float = 2.4e6
    center_freq: float = 100e6

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def read(self, n: int) -> np.ndarray: raise NotImplementedError
    def set_center_freq(self, hz: float) -> None: self.center_freq = float(hz)
    def set_sample_rate(self, sps: float) -> None: self.sample_rate = float(sps)
    def set_gain(self, name: str, value: float) -> None: ...
    def set_bandwidth(self, hz: float | None) -> None: ...   # analog baseband filter (None = automatic)
    def set_ppm(self, ppm: float) -> None: ...   # frequency correction (only real radios have one)

    overflows = 0   # times the device dropped samples (the engine tells decoders about the gap)

    # Playback-only helpers (no-ops elsewhere)
    position_fraction: float | None = None
    def seek_fraction(self, f: float) -> None: ...


# --------------------------------------------------------------------------
# HackRF One through SoapySDR
# --------------------------------------------------------------------------
_SOAPY_LOG = {"installed": False, "last": ""}   # "last": the latest warning or error


def _install_soapy_log(S) -> None:
    """Route SoapySDR's log through us instead of printing to a console.

    The HackRF driver prints an "O" for every overflow (samples dropped because the
    app didn't read fast enough); the source counts those itself (readStream reports
    them) and the app shows a hint, so they are not printed. Warnings and errors go to
    stderr when there is one (the windowed .exe has none) and are kept for error messages.
    """
    if _SOAPY_LOG["installed"]:
        return
    ssi = getattr(S, "SOAPY_SDR_SSI", 9)
    warning = getattr(S, "SOAPY_SDR_WARNING", 4)

    def handler(level, message):
        try:
            if level == ssi or level > warning:
                return
            _SOAPY_LOG["last"] = str(message).strip()
            if sys.stderr is not None:
                print(f"[SoapySDR] {message}", file=sys.stderr)
        except Exception:
            pass
    try:
        S.registerLogHandler(handler)
        _SOAPY_LOG["installed"] = True
    except Exception:
        pass   # older bindings: keep SoapySDR's default console log


class SoapySource(IQSource):
    """Any SoapySDR radio (HackRF, RTL-SDR, Airspy, SDRplay, LimeSDR, Pluto...).

    The app's gain controls are the HackRF's (LNA 0-40, VGA 0-62, AMP 0/14 dB). Radios with other
    gain stages get the same overall setting as a fraction of their own gain range."""
    name = "HackRF One"
    # Driver-side buffering: 64 x 256 KB = 16 MB, about 0.4 s at 20 Msps (driver default:
    # 15 buffers, under 0.1 s), so a short hiccup on the PC doesn't drop samples.
    STREAM_BUFFERS = 64
    restarts = 0     # in-place stream restarts after a stall (read())

    # HackRF gain stages as exposed by SoapyHackRF
    GAIN_RANGES = {"LNA": (0, 40, 8), "VGA": (0, 62, 2), "AMP": (0, 14, 14)}

    # Frequency correction in ppm, for every radio opened from now on (Source > Frequency
    # correction). Same sign as rtl_sdr, SDR# and gqrx: positive = the radio's clock runs fast,
    # so without correction signals show up below their true frequency. `center_freq` stays
    # the true frequency; only the frequency sent to the radio is corrected.
    ppm_default = 0.0

    def __init__(self, sample_rate=10e6, center_freq=100e6, serial: str | None = None,
                 driver: str = "hackrf"):
        from . import radios
        self.profile = radios.BY_DRIVER.get(driver) or radios.RadioProfile(driver, driver, 1e6, 6e9, 10e6)
        self.name = self.profile.name
        try:
            import SoapySDR  # noqa: F401
        except ImportError as e:  # pragma: no cover - depends on install
            raise SourceError(
                "SoapySDR Python bindings are not installed. Install the conda "
                "environment from environment.yml (see README)."
            ) from e
        self._soapy = SoapySDR
        _install_soapy_log(SoapySDR)
        args = {"driver": driver}
        if serial:
            args["serial"] = serial
        try:
            found = SoapySDR.Device.enumerate(args)
        except Exception:  # noqa: BLE001 - a broken driver module shouldn't crash the app
            found = []
        if len(found) == 0:
            raise SourceError(f"No {self.profile.name} found. {self.profile.note}".strip())
        # Open with the enumerated kwargs: some SoapySDR builds (e.g. conda-forge
        # 0.8 on Windows) reject a plain Python dict here ("make() no match").
        try:
            self.dev = SoapySDR.Device(found[0])
        except Exception as e:  # noqa: BLE001
            raise SourceError(f"Found a {self.profile.name} but couldn't open it ({e}). "
                              "Is another program using it?") from e
        self.stream = None
        try:
            self._setup(sample_rate, center_freq)
        except Exception as e:  # noqa: BLE001 - release the radio, or a retry finds it busy
            self.close()
            raise SourceError(f"The {self.profile.name} opened but couldn't be set up ({e}).") from e

    def _setup(self, sample_rate, center_freq) -> None:
        S = self._soapy
        self.sample_rate = float(sample_rate)
        self._gain_range = None
        if not self.profile.native_gains:
            try:
                self.dev.setGainMode(S.SOAPY_SDR_RX, 0, False)   # manual gain (AGC off)
            except Exception:  # noqa: BLE001
                pass
            try:
                r = self.dev.getGainRange(S.SOAPY_SDR_RX, 0)
                self._gain_range = (float(r.minimum()), float(r.maximum()))
            except Exception:  # noqa: BLE001
                self._gain_range = (0.0, 40.0)
        self.center_freq = float(center_freq)
        self.overflows = 0
        self.bb_override: float | None = None   # forced baseband filter (Hz), e.g. 20 MHz for Wi-Fi/FPV
        self._apply_rate()
        self.ppm = 0.0
        self._hw_ppm = False          # True: the driver applies the correction itself
        self.set_ppm(self.ppm_default, retune=False)
        self.dev.setFrequency(S.SOAPY_SDR_RX, 0, self.hw_freq(self.center_freq))
        self.gains = {"LNA": 16, "VGA": 20, "AMP": 0}
        for k, v in self.gains.items():
            self.set_gain(k, v)
        self._buf = np.zeros(1 << 18, np.complex64)

    def _apply_rate(self):
        S = self._soapy
        self.dev.setSampleRate(S.SOAPY_SDR_RX, 0, self.sample_rate)
        # Some radios (RTL-SDR, Airspy, Pluto...) round the rate: demodulate at the one they really
        # run at. Tiny differences are ignored so exact rates like 20e6 stay exact.
        try:
            actual = float(self.dev.getSampleRate(S.SOAPY_SDR_RX, 0))
            if actual > 0 and abs(actual - self.sample_rate) > 1e-4 * self.sample_rate:
                self.sample_rate = actual
        except Exception:  # noqa: BLE001
            pass
        # libhackrf resets the baseband filter on every rate change, so set it again afterwards
        self._apply_bandwidth()

    def _apply_bandwidth(self):
        """Analog baseband filter: the forced one, or the closest to 0.75 x the sample rate."""
        S = self._soapy
        try:
            bw = self.dev.listBandwidths(S.SOAPY_SDR_RX, 0)
        except Exception:  # noqa: BLE001
            bw = []
        target = self.bb_override or 0.75 * self.sample_rate
        if bw:
            best = min(bw, key=lambda b: (abs(b - target), -b))
            try:
                self.dev.setBandwidth(S.SOAPY_SDR_RX, 0, best)
            except Exception:  # noqa: BLE001
                pass

    def start(self):
        S = self._soapy
        _SOAPY_LOG["last"] = ""
        stream = None
        if self.profile.driver == "hackrf":
            try:
                stream = self.dev.setupStream(S.SOAPY_SDR_RX, S.SOAPY_SDR_CF32, [0],
                                              {"buffers": str(self.STREAM_BUFFERS)})
            except Exception:  # noqa: BLE001 - an older SoapyHackRF: its default buffers
                stream = None
        if stream is None:
            stream = self.dev.setupStream(S.SOAPY_SDR_RX, S.SOAPY_SDR_CF32)
        try:
            ret = self.dev.activateStream(stream)
            if isinstance(ret, int) and ret < 0:
                raise SourceError(f"couldn't start streaming ({self._err_text(ret)})")
        except Exception:
            try:
                self.dev.closeStream(stream)
            except Exception:  # noqa: BLE001
                pass
            raise
        self.stream = stream

    def _err_text(self, code: int) -> str:
        """SoapySDR error code in words, plus the driver's last log message if there is one."""
        try:
            text = f"{self._soapy.errToStr(code)} ({code})"
        except Exception:  # noqa: BLE001
            text = f"error {code}"
        last = _SOAPY_LOG.get("last")
        return f"{text}: {last}" if last else text

    def stop(self):
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                self.dev.deactivateStream(stream)
            except Exception:
                pass  # e.g. the HackRF was unplugged
            try:
                self.dev.closeStream(stream)
            except Exception:
                pass

    def close(self):
        """Release the HackRF so other programs (or a restart) can open it."""
        try:
            self.stop()
        finally:
            dev, self.dev = self.dev, None
            if dev is not None:
                # SoapySDR's own close() marks the device closed, so its __del__ won't unmake it a
                # second time ("unmake() unknown device"); older bindings only have unmake().
                try:
                    if hasattr(dev, "close"):
                        dev.close()
                    else:
                        self._soapy.Device.unmake(dev)
                except Exception:
                    pass

    def read(self, n: int) -> np.ndarray:
        if self._buf.size < n:
            self._buf = np.zeros(n, np.complex64)
        got = 0
        out = np.empty(n, np.complex64)
        deadline = time.monotonic() + 2.0
        restarted = False
        while got < n:
            sr = self.dev.readStream(self.stream, [self._buf], n - got, timeoutUs=200_000)
            if sr.ret > 0:
                out[got: got + sr.ret] = self._buf[: sr.ret]
                got += sr.ret
            elif sr.ret == self._soapy.SOAPY_SDR_OVERFLOW:
                self.overflows += 1  # dropped samples; keep going (decoders are told about the gap)
                continue
            elif sr.ret == self._soapy.SOAPY_SDR_TIMEOUT:
                if time.monotonic() > deadline:
                    if restarted:
                        raise SourceError(f"The {self.name} stopped sending samples (timeout).")
                    # a USB hiccup: restart the stream once before giving up
                    restarted = True
                    self.restarts += 1
                    try:
                        self.stop()
                        self.start()
                    except Exception as e:  # noqa: BLE001
                        raise SourceError(f"The {self.name} stopped sending samples and couldn't restart ({e}).")
                    deadline = time.monotonic() + 2.0
            else:
                raise SourceError(f"The {self.name} stopped streaming: {self._err_text(sr.ret)}. "
                                  "Was it unplugged?")
        return out

    def set_center_freq(self, hz: float) -> None:
        self.center_freq = float(hz)
        self.dev.setFrequency(self._soapy.SOAPY_SDR_RX, 0, self.hw_freq(self.center_freq))
        self._drain()

    def hw_freq(self, hz: float) -> float:
        """The frequency to send to the radio so it really tunes to `hz`."""
        if self._hw_ppm or not self.ppm:
            return float(hz)
        return float(hz) / (1.0 + self.ppm * 1e-6)

    def set_ppm(self, ppm: float, retune: bool = True) -> None:
        """Frequency correction. Radios whose driver has its own (RTL-SDR...) use it; others
        (the HackRF) are corrected here, by tuning to a slightly different frequency."""
        try:
            ppm = max(-1000.0, min(1000.0, float(ppm)))
        except (TypeError, ValueError):
            ppm = 0.0
        if ppm == self.ppm and not retune:
            return
        self.ppm = ppm
        S = self._soapy
        self._hw_ppm = False
        try:
            if self.dev.hasFrequencyCorrection(S.SOAPY_SDR_RX, 0):
                self.dev.setFrequencyCorrection(S.SOAPY_SDR_RX, 0, ppm)
                self._hw_ppm = True
        except Exception:  # noqa: BLE001 - older bindings / driver without it: done in software
            self._hw_ppm = False
        if retune:
            self.dev.setFrequency(S.SOAPY_SDR_RX, 0, self.hw_freq(self.center_freq))
            self._drain()

    def _drain(self) -> None:
        """Throw away samples already waiting in the driver's buffers (taken before a retune),
        so scans and decoders don't see the old frequency for a moment."""
        if self.stream is None:
            return
        for _ in range(self.STREAM_BUFFERS + 4):
            sr = self.dev.readStream(self.stream, [self._buf], self._buf.size, timeoutUs=0)
            if sr.ret <= 0:
                break

    def set_sample_rate(self, sps: float) -> None:
        restart = self.stream is not None
        if restart:
            self.stop()
        self.sample_rate = float(sps)
        self._apply_rate()
        if restart:
            self.start()

    def set_bandwidth(self, hz: float | None) -> None:
        self.bb_override = None if not hz else float(hz)
        self._apply_bandwidth()

    def set_gain(self, name: str, value: float) -> None:
        self.gains[name] = value
        if self.profile.native_gains:
            self.dev.setGain(self._soapy.SOAPY_SDR_RX, 0, name, float(value))
            return
        from .radios import gain_fraction
        lo, hi = self._gain_range or (0.0, 40.0)
        g = lo + gain_fraction(self.gains.get("LNA", 0), self.gains.get("VGA", 0), self.gains.get("AMP", 0)) * (hi - lo)
        try:
            self.dev.setGain(self._soapy.SOAPY_SDR_RX, 0, float(g))
        except Exception:  # noqa: BLE001
            pass


class HackRFSource(SoapySource):
    """The HackRF One (the app's main radio)."""

    def __init__(self, sample_rate=10e6, center_freq=100e6, serial: str | None = None):
        super().__init__(sample_rate, center_freq, serial, driver="hackrf")


# --------------------------------------------------------------------------
# Recorded file playback (SigMF or raw hackrf_transfer .cs8 / .cf32)
# --------------------------------------------------------------------------
@dataclass
class FileInfo:
    data_path: str
    dtype: str          # "ci8" | "cf32" | "ci16"
    sample_rate: float
    center_freq: float


RAW_DTYPES = {"ci8": (np.int8, 2), "ci16": (np.int16, 2), "cf32": (np.float32, 2)}


def inspect_file(path: str) -> FileInfo | None:
    """Return file info if it can be fully described from SigMF metadata."""
    base, ext = os.path.splitext(path)
    meta = base + ".sigmf-meta"
    if ext in (".sigmf-meta", ".sigmf-data") and os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        g = m.get("global", {})
        dt = str(g.get("core:datatype", "cf32_le"))
        if dt.endswith("_le"):
            dt = dt[:-3]          # big-endian ("_be") stays as it is and is refused as unsupported
        cap = (m.get("captures") or [{}])[0]
        return FileInfo(base + ".sigmf-data", dt, float(g.get("core:sample_rate", 2e6)),
                        float(cap.get("core:frequency", 0.0)))
    return None


def guess_dtype(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {".cs8": "ci8", ".s8": "ci8", ".iq8": "ci8", ".cs16": "ci16",
            ".cf32": "cf32", ".cfile": "cf32", ".fc32": "cf32"}.get(ext, "ci8")


class FileSource(IQSource):
    name = "File playback"
    can_tune = False
    can_set_rate = False

    def __init__(self, info: FileInfo, loop: bool = True):
        if info.dtype not in RAW_DTYPES:
            raise SourceError(f"Unsupported sample format: {info.dtype}")
        self.info = info
        self.loop = loop
        self.sample_rate = info.sample_rate
        self.center_freq = info.center_freq
        np_type, _ = RAW_DTYPES[info.dtype]
        try:
            size = os.path.getsize(info.data_path)
        except OSError as e:
            raise SourceError(f"Can't open the recording: {e}") from e
        # whole samples only: a recording cut short (crash, full disk) can end mid-sample,
        # and np.memmap refuses empty files
        self.total = size // (2 * np.dtype(np_type).itemsize)
        if self.total == 0:
            raise SourceError("The file is empty.")
        self._raw = np.memmap(info.data_path, dtype=np_type, mode="r", shape=(2 * self.total,))
        self.pos = 0
        self.paused = False
        self.speed = 1.0
        self._t_next = None
        self._seek_to = None
        self.finished = False

    @property
    def position_fraction(self):  # type: ignore[override]
        return self.pos / self.total

    def seek_fraction(self, f: float) -> None:
        self._seek_to = int(max(0.0, min(1.0, f)) * (self.total - 1))

    def set_center_freq(self, hz: float) -> None:
        pass  # fixed by the recording

    def set_sample_rate(self, sps: float) -> None:
        pass

    def start(self):
        self._t_next = time.monotonic()

    def close(self):
        """Unmap the file: Windows can't rename or delete a file that is still mapped."""
        raw, self._raw = self._raw, None
        mm = getattr(raw, "_mmap", None)
        del raw
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):
                pass   # a view is still alive somewhere; it goes when that does

    def _convert(self, raw: np.ndarray) -> np.ndarray:
        f = raw.astype(np.float32)
        if self.info.dtype == "ci8":
            f /= 128.0
        elif self.info.dtype == "ci16":
            f /= 32768.0
        return f.view(np.complex64)

    def read(self, n: int) -> np.ndarray:
        if self._seek_to is not None:
            self.pos, self._seek_to = self._seek_to, None
        # pace playback in real time so audio and waterfall run at true speed
        dur = n / (self.sample_rate * self.speed)
        now = time.monotonic()
        if self._t_next is None or self._t_next < now - 0.5:
            self._t_next = now
        delay = self._t_next - now
        if delay > 0:
            time.sleep(delay)
        self._t_next += dur
        if self.paused:
            return np.zeros(n, np.complex64)
        out = np.zeros(n, np.complex64)
        got = 0
        while got < n:
            take = min(n - got, self.total - self.pos)
            if take > 0:
                out[got:got + take] = self._convert(np.asarray(self._raw[2 * self.pos: 2 * (self.pos + take)]))
                got += take
                self.pos += take
            if self.pos >= self.total:
                if self.loop:
                    self.pos = 0
                else:
                    self.finished = True
                    self.paused = True
                    self.pos = self.total - 1
                    break
        return out


# --------------------------------------------------------------------------
# Simulator (lets you try the app with no hardware attached)
# --------------------------------------------------------------------------
class SimulatedSource(IQSource):
    """Fake band with a broadcast FM station, an AM carrier and an NFM channel.

    The stations sit at fixed *absolute* frequencies so tuning around works:
        100.1 MHz  WFM, tone melody, with RDS ("SIM FM")
        100.6 MHz  AM,  1 kHz tone
         99.7 MHz  NFM, 600 Hz tone with a 100.0 Hz CTCSS tone, keyed on/off
       144.100 MHz Morse code ("CQ CQ DE N0CALL") on a CW carrier
       144.390 MHz APRS packets every 8 s
       161.975 / 162.025 MHz  AIS ship reports
       1090.0 MHz  ADS-B from a few made-up aircraft circling `adsb_home`
       2402/2426/2480 MHz  a drone's Remote ID over Bluetooth, 2437 MHz the same over Wi-Fi
                   beacons (it flies circles near `adsb_home`; the pilot stands still)
       5800 and 1280 MHz  analog FPV video (test pattern)
       137.1 MHz  a Meteor-M weather satellite (LRPT test picture, looping)
       906.875 MHz  Meshtastic LongFast packets (a node near `adsb_home`: position, name, text)
       911.8 / 912.38 / 913.4 / 917.2 MHz  utility meters (ERT SCM, R900, IDM, SCM+)
    The drone signals need the 20 Msps drone modes.
    """

    name = "Simulator"
    STATIONS = [(100.1e6, "WFM"), (100.6e6, "AM"), (99.7e6, "NFM")]

    def __init__(self, sample_rate=2.4e6, center_freq=100.0e6):
        self.sample_rate = float(sample_rate)
        self.center_freq = float(center_freq)
        self.t = 0.0
        self.rng = np.random.default_rng()
        self._t_next = None
        self.phases = [0.0] * len(self.STATIONS)
        self.noise_db = -70.0
        self.adsb_home = (41.978, -87.905)
        self._planes = None
        self._rds = None
        self._bursts: dict = {}
        self._cw_env = None
        self._ships = None

    def start(self):
        self._t_next = time.monotonic()

    def read(self, n: int) -> np.ndarray:
        fs = self.sample_rate
        now = time.monotonic()
        if self._t_next is None or self._t_next < now - 0.5:
            self._t_next = now
        if self._t_next > now:
            time.sleep(self._t_next - now)
        self._t_next += n / fs

        t = self.t + np.arange(n) / fs
        nf = 10 ** (self.noise_db / 20) / math.sqrt(2)
        if fs > 4.5e6:
            x = self._cheap_noise(n) * np.float32(nf)        # 20 Msps drone modes: keep the CPU cost low
        else:
            x = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) * nf
        for i, (f_abs, mode) in enumerate(self.STATIONS):
            off = f_abs - self.center_freq
            if abs(off) > fs / 2 * 0.9:
                continue
            if mode == "WFM":
                notes = np.array([440.0, 554.4, 659.3, 880.0])
                tone = notes[(np.floor(t * 2) % 4).astype(int)]
                audio = 0.8 * np.sin(2 * np.pi * tone * t)
                inst = off + 75e3 * audio
                amp = 10 ** (-30 / 20)
            elif mode == "AM":
                audio = 0.6 * np.sin(2 * np.pi * 1000.0 * t)
                inst = np.full(n, off)
                amp = 10 ** (-38 / 20) * (1 + audio)
            else:
                keyed = (np.floor(t) % 3) < 2
                audio = np.sin(2 * np.pi * 600.0 * t) + 0.15 * np.sin(2 * np.pi * 100.0 * t)
                inst = off + 2.5e3 * audio
                amp = 10 ** (-45 / 20) * keyed
            if mode == "WFM":
                if self._rds is None or self._rds.fs != fs:
                    from .decoders.rds import RdsModulator, encode_groups
                    self._rds = RdsModulator(encode_groups(0x54A8, "SIM FM", "HackRF Studio simulator - test song"), fs)
                    self._rds.n = int(self.t * fs)
                pilot = 0.09 * np.sin(2 * np.pi * 19_000.0 * t)
                inst = inst + 75e3 * (pilot + 0.05 * self._rds.block(n))
            ph = self.phases[i] + 2 * np.pi * np.cumsum(inst) / fs
            self.phases[i] = float(ph[-1] % (2 * np.pi))
            x = x + amp * np.exp(1j * ph)
        if abs(self.center_freq - 1090e6) < fs / 2 and round(fs / 1e6) in (2, 4, 8):
            x = x + self._adsb_bursts(n, fs)
        x = self._extras(x, t, n, fs)
        x = self._drones(x, t, n, fs)
        x = self._sat_and_lora(x, t, n, fs)
        self.t += n / fs
        return x.astype(np.complex64)

    _NOISE = None

    def _cheap_noise(self, n: int) -> np.ndarray:
        """Complex unit noise from a precomputed loop (random start), for high sample rates."""
        if SimulatedSource._NOISE is None:
            r = np.random.default_rng(7)
            SimulatedSource._NOISE = (r.standard_normal(1 << 21) + 1j * r.standard_normal(1 << 21)).astype(np.complex64)
        buf = SimulatedSource._NOISE
        k = int(self.rng.integers(0, buf.size))
        idx = (k + np.arange(n)) % buf.size if n > buf.size - k else slice(k, k + n)
        return buf[idx].copy()

    # ---- simulated drone: Remote ID (Bluetooth + Wi-Fi) and analog FPV video ------------
    DRONE_SERIAL = "1581F5SIMDRONE00001X"
    FPV_SIGNALS = [(5800e6, -35.0), (1280e6, -52.0)]     # Hz, dBFS
    _VIDEO: dict = {}

    def drone_state(self):
        """(lat, lon, height m, speed m/s, track deg) of the simulated drone at the current time."""
        lat0, lon0 = self.adsb_home
        clat, clon = lat0 + 0.0027, lon0 + 0.0036          # circle ~400 m NE of the receiver
        r, v = 150.0, 8.0
        a = (self.t * v / r) % (2 * math.pi)
        lat = clat + r * math.cos(a) / 111_320.0
        lon = clon + r * math.sin(a) / (111_320.0 * max(math.cos(math.radians(clat)), 0.1))
        track = (math.degrees(a) + 90.0) % 360
        return lat, lon, 60.0 + 10 * math.sin(a * 2), v, track

    def _rid_messages(self) -> list[bytes]:
        from .decoders import remoteid as R
        lat, lon, h, v, trk = self.drone_state()
        lat0, lon0 = self.adsb_home
        alt = 200.0 + h
        return [R.encode_basic_id(self.DRONE_SERIAL, ua_type=2, id_type=1),
                R.encode_location(lat, lon, alt, h, v, trk, tenths=int(self.t * 10) % 36000),
                R.encode_system(lat0 + 0.0012, lon0 + 0.0021, 200.0),
                R.encode_operator_id("FA3SIMOPERATOR01"),
                R.encode_self_id("HackRF Studio simulator")]

    def _drones(self, x, t, n, fs):
        from .drones import BLE_ADV, WIFI_24
        try:
            from .decoders import ble
        except ImportError:
            ble = None
        try:
            from .decoders import wifi
        except ImportError:
            wifi = None
        from .decoders import remoteid as R
        if ble is not None:
            for i, (ch, f) in enumerate(sorted(BLE_ADV.items())):
                def make_adv(fs_, k, ch=ch):
                    msgs = self._rid_messages()
                    adv = R.ble_adv_data(msgs[k % len(msgs)], k)
                    return ble.modulate_adv("C0:5A:11:D0:0E:01", adv, ch, fs_)
                x = self._add_bursts(x, t, n, fs, f"ble{ch}", f, 0.1, 0.013 + 0.0011 * i, make_adv, -45, cache=False)
        if wifi is not None and fs == 20e6:
            def make_beacon(fs_, k):
                m = self._rid_messages()
                pack = R.encode_pack(m[:4])
                frame = wifi.build_beacon("60:60:1f:5a:11:01", "SIM-DRONE-RID", R.wifi_vendor_ie(pack, k), seq=k & 0xFFF)
                return wifi.modulate_ofdm(frame, 6, fs_) if k % 2 == 0 else wifi.modulate_dsss(frame, 1.0, fs_)
            x = self._add_bursts(x, t, n, fs, "wifi_rid", WIFI_24, 0.2, 0.05, make_beacon, -42, cache=False)
            # a few ordinary hotspots for the Wi-Fi hotspot locator (open, WPA2, WPA3, hidden)
            rsn = lambda akm: bytes([48, 20, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, akm, 0, 0])
            for i, (bssid, ssid, ch, akm, lvl) in enumerate((
                    ("02:5e:00:00:00:01", "SIM Coffee Free WiFi", 1, None, -38),
                    ("02:5e:00:00:00:02", "SIM-Home-5521", 6, 2, -50),
                    ("02:5e:00:00:00:03", "SIM Neighbor WPA3", 11, 8, -58),
                    ("02:5e:00:00:00:04", "", 6, 2, -62),
                    ("02:5e:00:00:00:05", "SIM Library Guest", 36, None, -48))):
                f_ch = (2407 + 5 * ch) * 1e6 if ch <= 14 else (5000 + 5 * ch) * 1e6

                def make_ap(fs_, k, bssid=bssid, ssid=ssid, ch=ch, akm=akm):
                    fr = bytearray(wifi.build_beacon(bssid, ssid, b"" if akm is None else rsn(akm), seq=k & 0xFFF,
                                                     channel=ch)[:-4])
                    if akm is not None:
                        fr[34] |= 0x10                     # capability: privacy
                    fr = bytes(fr)
                    return wifi.modulate_ofdm(fr + wifi.fcs(fr), 6, fs_)
                x = self._add_bursts(x, t, n, fs, f"ap{i}", f_ch, 0.1024, 0.011 + 0.017 * i, make_ap, lvl)
        for f_v, amp_db in self.FPV_SIGNALS:
            off = f_v - self.center_freq
            if abs(off) > fs / 2 or fs < 8e6:
                continue
            loop = self._video_loop(fs)
            if loop is None:
                continue
            k = int(round(self.t * fs)) % loop.size
            idx = (k + np.arange(n)) % loop.size if n > loop.size - k else slice(k, k + n)
            seg = loop[idx] * np.float32(10 ** (amp_db / 20))
            if abs(off) > 1.0:
                seg = seg * np.exp(2j * np.pi * off * t).astype(np.complex64)
            x = x + seg
        return x

    def _video_loop(self, fs: float):
        """A few frames of FM-modulated test-pattern video at `fs` (made once)."""
        key = round(fs)
        if key not in SimulatedSource._VIDEO:
            try:
                from . import fpv
                frames = [fpv.test_pattern(i / 29.97) for i in range(4)]
                SimulatedSource._VIDEO[key] = np.asarray(fpv.fm_video_modulate(frames, fs, "NTSC"), np.complex64)
            except Exception:
                SimulatedSource._VIDEO[key] = None
        return SimulatedSource._VIDEO[key]

    # ---- weather satellite and LoRa ------------------------------------------------
    LRPT_FREQ = 137.1e6
    MESH_FREQ = 906.875e6
    ISM_FREQ = 433.92e6
    SONDE_FREQ = 404.8e6
    ACARS_FREQ = 131.55e6
    P25_FREQ = 851.0125e6
    _LRPT: dict = {}

    def _lrpt_loop(self, fs: float):
        key = round(fs)
        if key not in SimulatedSource._LRPT:
            try:
                from .decoders import lrpt
                y, xx = np.mgrid[0:64, 0:1568]
                land = (np.sin(xx / 90.0) * np.cos(y / 11.0) > 0.3)
                ch = {64: np.where(land, 150, 60).astype(np.uint8) + (xx // 40 % 2 * 20).astype(np.uint8),
                      65: np.where(land, 190, 40).astype(np.uint8),
                      66: (120 + 80 * np.sin(xx / 60.0 + y / 7.0)).astype(np.uint8)}
                SimulatedSource._LRPT[key] = lrpt.lrpt_modulate(ch, fs, mode="72k", snr_db=None, lead_s=0.5,
                                                               tail_s=0.2, amplitude=0.02)
            except Exception:
                SimulatedSource._LRPT[key] = None
        return SimulatedSource._LRPT[key]

    def _mesh_packet(self, fs_: float, k: int):
        from .decoders import lora, meshtastic as M
        lat0, lon0 = self.adsb_home
        node = 0x5A1D0E01
        kind = k % 3
        if kind == 0:
            pl = M.encode_position(lat0 - 0.004, lon0 + 0.006, alt=190)
            port = 3
        elif kind == 1:
            pl = M.encode_user(M.node_id(node), "Sim Mesh Node", "SIM", hw_model=9)
            port = 4
        else:
            pl = f"Hello from the simulator #{k}".encode()
            port = 1
        raw = M.build_packet(node, 0xFFFFFFFF, 0x1000 + k, port, pl)
        pre = M.PRESETS["LongFast"]
        return lora.lora_modulate(raw, fs_, pre["sf"], pre["bw"], pre.get("cr", 1), sync_word=0x2B)

    def _sat_and_lora(self, x, t, n, fs):
        off = self.LRPT_FREQ - self.center_freq
        if abs(off) < 0.45 * fs and fs <= 4.5e6:
            loop = self._lrpt_loop(fs)
            if loop is not None and loop.size:
                k = int(round(self.t * fs)) % loop.size
                idx = (k + np.arange(n)) % loop.size if n > loop.size - k else slice(k, k + n)
                seg = loop[idx]
                x = x + seg * np.exp(2j * np.pi * off * t).astype(np.complex64)
        if self._in_band(self.MESH_FREQ, fs):
            try:
                x = self._add_bursts(x, t, n, fs, "mesh", self.MESH_FREQ, 4.0, 1.0, self._mesh_packet, -50)
            except Exception:
                pass
        for key, f, period, phase, make, amp in (
                ("ism", self.ISM_FREQ, 3.0, 0.7, self._ism_burst, -45),
                ("sonde", self.SONDE_FREQ, 1.0, 0.1, self._sonde_burst, -65),
                ("acars", self.ACARS_FREQ, 5.0, 2.2, self._acars_burst, -40),
                ("p25", self.P25_FREQ, 0.5, 0.3, self._v07_burst("p25"), -40),
                ("p25voice", 852.00625e6, 6.0, 1.0, self._v07_burst("p25voice"), -40),
                ("eot", 457.9375e6, 4.0, 1.3, self._v07_burst("eot"), -50),
                ("hot", 452.9375e6, 9.0, 3.1, self._v07_burst("hot"), -50),
                ("rail", 160.905e6, 12.0, 2.0, self._v07_burst("rail"), -50),
                ("ptc", 220.5125e6, 2.0, 0.4, self._v07_burst("ptc"), -50),
                ("toll", 915.75e6, 1.5, 0.2, self._v07_burst("toll"), -50),
                ("fob433", 433.95e6, 7.0, 4.4, self._v07_burst("fob433"), -45),
                ("meter0", 911.80e6, 3.0, 0.4, self._meter_burst(0), -50),
                ("meter1", 917.20e6, 5.0, 1.6, self._meter_burst(1), -52),
                ("meter2", 913.40e6, 7.0, 2.5, self._meter_burst(2), -50),
                ("meter3", 912.38e6, 4.0, 3.3, self._meter_burst(3), -48)):
            if self._in_band(f, fs):
                try:
                    x = self._add_bursts(x, t, n, fs, key, f, period, phase, make, amp,
                                         cache=key not in ("sonde", "acars") and not key.startswith("meter"))
                except Exception:
                    pass
        return x

    def _v07_burst(self, kind: str):
        def make(fs_: float, k: int):
            from . import railroad
            from .decoders import activity, eot, p25
            if kind == "p25":
                return p25.sim_burst(fs_, k)
            if kind == "p25voice":
                from .decoders import p25_voice
                return p25_voice.sim_burst(fs_, k)
            if kind in ("eot", "hot"):
                return eot.sim_burst(fs_, 2 * k + (kind == "hot"))
            if kind == "rail":
                return railroad.sim_defect_call(fs_, k)
            return activity.sim_burst(fs_, kind, k)
        return make

    def _meter_burst(self, which: int):
        """Utility meter packets (SCM, SCM+, IDM, R900) whose reading grows over time."""
        def make(fs_: float, k: int):
            from .decoders import meters
            return meters.sim_burst(fs_, k, which)
        return make

    def _ism_burst(self, fs_: float, k: int):
        from .decoders import ism
        return ism.demo_burst(fs_, k)

    def _sonde_burst(self, fs_: float, k: int):
        """One RS41 frame of a balloon launched 20 minutes before the simulator started."""
        from .decoders import sonde
        from .decoders import sonde_rs41 as R41
        if not hasattr(self, "_sonde_cal"):
            self._sonde_cal = R41.sim_calibration()
        lat0, lon0 = self.adsb_home
        tf = 1200.0 + k
        st = sonde.sim_flight(tf, lat0=lat0 + 0.05, lon0=lon0 - 0.1)
        temp = 15.0 - 6.5 * min(st["alt"], 11000.0) / 1000.0
        fr = R41.build_frame("S3120456", int(tf) + 1, st["lat"], st["lon"], st["alt"], st["ve"], st["vn"],
                             st["vu"], temp=temp, rh=40.0, cal=self._sonde_cal, gps_time=time.time(),
                             descending=st["vu"] < 0)
        return sonde.rs41_modulate([fr], fs_, 0.0, start_s=0.0, total_s=0.85)

    def _acars_burst(self, fs_: float, k: int):
        from .decoders import acars
        msgs = acars.example_messages()
        return acars.acars_modulate([msgs[k % len(msgs)]], fs_, 0.0)

    # ---- decoder test signals ----------------------------------------------------
    def _in_band(self, f_abs: float, fs: float) -> bool:
        return abs(f_abs - self.center_freq) < 0.45 * fs

    def _add_bursts(self, x, t, n, fs, key, f_abs, period, phase, make, amp_db, cache=True):
        """Add a burst signal (made by `make(fs)` at 0 Hz) every `period` seconds."""
        if not self._in_band(f_abs, fs):
            return x
        t0, t1 = t[0], t[0] + n / fs
        k = math.floor((t0 - phase) / period)
        while True:
            start = phase + k * period
            if start >= t1:
                break
            ck = (key, fs, k if not cache else k % 4)
            b = self._bursts.get(ck)
            if b is None:
                b = make(fs, k)
                if not cache:
                    self._bursts = {c: v for c, v in self._bursts.items() if c[0] != key}
                self._bursts[ck] = b
            i0 = int(round((start - t0) * fs))
            a, z = max(0, i0), min(n, i0 + b.size)
            if z > a:
                seg = b[a - i0:z - i0]
                off = f_abs - self.center_freq
                x[a:z] += (10 ** (amp_db / 20) * seg * np.exp(2j * np.pi * off * t[a:z])).astype(np.complex64)
            k += 1
        return x

    def _extras(self, x, t, n, fs):
        # Morse code on 144.100 MHz (a CW carrier, 18 WPM, looping)
        f_cw = 144.100e6
        if self._in_band(f_cw, fs):
            if self._cw_env is None:
                # on/off keying at 1 ms resolution
                from .decoders.morse import ENCODE
                dot = 1.2 / 18
                seq = []
                for word in "CQ CQ DE N0CALL N0CALL K".split():
                    for ch in word:
                        for sym in ENCODE[ch]:
                            seq += [1] * int(1000 * (dot if sym == "." else 3 * dot)) + [0] * int(1000 * dot)
                        seq += [0] * int(1000 * 2 * dot)
                    seq += [0] * int(1000 * 4 * dot)
                seq += [0] * 2000
                self._cw_env = np.array(seq, float)
            e = self._cw_env[(t * 1000).astype(np.int64) % self._cw_env.size]
            off = f_cw - self.center_freq
            x = x + (10 ** (-40 / 20) * e * np.exp(2j * np.pi * off * t)).astype(np.complex64)

        def aprs(fs_, k):
            from .decoders.afsk import afsk_modulate
            from .decoders.aprs import encode_ax25
            from .decoders.common import hdlc_encode
            lat, lon = self.adsb_home
            la, lo = abs(lat + 0.02), abs(lon - 0.03)
            pos = (f"!{int(la):02d}{(la % 1) * 60:05.2f}{'N' if lat >= 0 else 'S'}/"
                   f"{int(lo):03d}{(lo % 1) * 60:05.2f}{'W' if lon < 0 else 'E'}>"
                   f"{(90 * k) % 360:03d}/035 HackRF Studio simulator")
            frame = encode_ax25("N0CALL-9", "APRS", ["WIDE1-1"], pos)
            levels = hdlc_encode(frame, preamble_flags=20, postamble_flags=3)
            audio = afsk_modulate(levels, 48_000.0, 1200.0, 1200.0, 2200.0)
            tt = np.arange(int(audio.size / 48_000.0 * fs_)) / fs_
            a = np.interp(tt, np.arange(audio.size) / 48_000.0, audio)
            return np.exp(2j * np.pi * np.cumsum(3_000.0 * a) / fs_).astype(np.complex64)
        x = self._add_bursts(x, t, n, fs, "aprs", 144.390e6, 8.0, 1.0, aprs, -45)

        def ais(fs_, k):
            from .decoders import ais as A
            if self._ships is None:
                lat, lon = self.adsb_home
                self._ships = [(366000001 + i * 1111, f"SIM SHIP {i + 1}", lat + 0.05 * i, lon + 0.08 * i,
                                4.0 + 3 * i, (60 * i) % 360) for i in range(3)]
            mmsi, name, la, lo, spd, cog = self._ships[k % len(self._ships)]
            la += spd / 60.0 * np.cos(np.radians(cog)) * self.t / 3600.0
            lo += spd / 60.0 * np.sin(np.radians(cog)) * self.t / 3600.0 / max(np.cos(np.radians(la)), 0.1)
            payload = (A.encode_static(mmsi, name, f"WSIM{k % 3}", 70, "CHICAGO") if k % 4 == 3 else
                       A.encode_position(mmsi, la, lo, spd, cog, heading=int(cog)))
            return A.gmsk_modulate(payload, fs_)
        x = self._add_bursts(x, t, n, fs, "ais_a", 161.975e6, 2.0, 0.3, ais, -50, cache=False)
        x = self._add_bursts(x, t, n, fs, "ais_b", 162.025e6, 2.0, 1.3, ais, -50, cache=False)
        return x

    # ---- fake aircraft -------------------------------------------------------
    def _adsb_bursts(self, n: int, fs: float) -> np.ndarray:
        from . import adsb
        dt = n / fs
        if self._planes is None:
            lat0, lon0 = self.adsb_home
            r = self.rng
            calls = ["SIM101", "SIM202", "SIM303", "SIM404", "SIM505", "SIM606"]
            self._planes = []
            for i, cs in enumerate(calls):
                ang = r.uniform(0, 2 * np.pi)
                dist = r.uniform(0.1, 0.8)  # degrees
                self._planes.append({
                    "icao": 0xA00000 + i * 0x1111, "cs": cs,
                    "lat": lat0 + dist * np.cos(ang), "lon": lon0 + dist * np.sin(ang) * 1.3,
                    "alt": int(r.uniform(3000, 38000) // 25 * 25), "spd": r.uniform(180, 480),
                    "trk": r.uniform(0, 360), "turn": r.uniform(-1.5, 1.5), "vr": int(r.choice([0, 0, 1280, -960])),
                    "odd": False, "next": 0.0,
                })
        out = np.zeros(n, np.complex64)
        off = 1090e6 - self.center_freq
        for p in self._planes:
            # move the plane
            p["trk"] = (p["trk"] + p["turn"] * dt) % 360
            d_nm = p["spd"] * dt / 3600.0
            p["lat"] += d_nm / 60.0 * np.cos(np.radians(p["trk"]))
            p["lon"] += d_nm / 60.0 * np.sin(np.radians(p["trk"])) / max(np.cos(np.radians(p["lat"])), 0.1)
            p["alt"] = int(min(max(p["alt"] + p["vr"] * dt / 60.0, 1000), 41000))
            # roughly 6 messages per second per aircraft, at random times
            k = self.rng.poisson(6 * dt)
            for _ in range(k):
                kind = self.rng.choice(["pos", "pos", "pos", "vel", "vel", "id"])
                if kind == "pos":
                    msg = adsb.encode_position(p["icao"], p["lat"], p["lon"], int(p["alt"] // 25 * 25), p["odd"])
                    p["odd"] = not p["odd"]
                elif kind == "vel":
                    msg = adsb.encode_velocity(p["icao"], p["spd"], p["trk"], p["vr"])
                else:
                    msg = adsb.encode_ident(p["icao"], p["cs"])
                env = adsb.modulate(msg, fs)
                if env.size >= n:
                    continue
                start = int(self.rng.integers(0, n - env.size))
                amp = 10 ** (self.rng.uniform(-45, -25) / 20)
                ph = np.exp(1j * (self.rng.uniform(0, 2 * np.pi) + 2 * np.pi * off * np.arange(env.size) / fs))
                out[start:start + env.size] += (amp * env * ph).astype(np.complex64)
        return out
