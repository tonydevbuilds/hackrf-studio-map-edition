"""Radio engine: one background thread owns the source, DSP and recorders.

The GUI never touches the source directly. It queues commands (plain
callables) that run on the radio thread between blocks, and polls
`take_spectra()` / status properties from a Qt timer.
"""
from __future__ import annotations

import collections
import queue
import threading
import time
import traceback

import numpy as np

from .audio import AudioOutput
from .decoders.hub import DecoderHub
from .dsp import AUDIO_RATE, Demodulator, psd_db
from .recorder import IQRecorder, WavRecorder
from .sources import IQSource


class RadioEngine:
    def __init__(self, audio: AudioOutput | None):
        self.audio = audio
        self.source: IQSource | None = None
        self.demod: Demodulator | None = None
        self.listen_freq = 100.1e6
        self.mode = "WFM"
        self.bandwidth: float | None = None
        self.squelch_db = -200.0
        self.listening = True
        self.fft_size = 2048
        self.fps = 30.0

        self.adsb = None   # AdsbReceiver while the aircraft map is running
        self.ais = None    # AisReceiver while the ship map is running
        self.scanner = None  # Scanner while scanning (it retunes from the radio thread)
        self.drones = None   # RemoteIdReceiver while the Remote ID receiver runs (drones.py)
        self.video = None    # fpv.VideoDecoder while the FPV video viewer runs
        self.tool = None     # another radio-thread helper with step(engine, src, iq): FPV channel
                             # scan or the signal finder's strength meter (rfmeter.py)
        self.scrub = None    # scrubback.ScrubBuffer: keeps the last seconds of IQ for the History tab
        self.extra = None    # a narrowband receiver with process(iq) and gap(): weather satellite
                             # pictures (decoders/lrpt.py) or LoRa/Meshtastic (decoders/lora.py)
        self.decoders = DecoderHub()
        self.iq_rec: IQRecorder | None = None
        self.wav_rec: WavRecorder | None = None

        self.error: str | None = None
        self.hook_error: str | None = None   # a drone/video/tool helper failed (radio keeps going)
        self.overload = False
        self.clip_fraction = 0.0
        self._ovl_cfg = None
        self._ovl_quiet_until = 0.0
        self._ovl_last = -1e9
        self._spectra: collections.deque = collections.deque(maxlen=8)
        self._lock = threading.Lock()
        self._cmds: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._run_state: dict | None = None   # the current radio thread's stop flag and hand-over state
        self._release_lock = threading.Lock()
        self._running = False

    # ------------------------------------------------------------------ control
    # A stalled HackRF read gives up after about 2 s, restarts the stream and waits 2 s more,
    # so the radio thread can take a while to notice it should stop.
    STOP_TIMEOUT_S = 8.0

    def start(self, source: IQSource) -> None:
        self.stop()
        self.source = source
        self.error = None
        self._new_demod()
        self._run_state = run = {"stop": threading.Event(), "done": False, "abandoned": False}
        self._running = True
        self._thread = threading.Thread(target=self._run, args=(source, run), name="radio", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        run, self._run_state = self._run_state, None
        t, self._thread = self._thread, None
        if run is not None:
            run["stop"].set()
        if t is not None:
            t.join(timeout=self.STOP_TIMEOUT_S)
        stuck = t is not None and t.is_alive()
        self._flush_commands(run_them=not stuck)
        self._stop_iq_rec()
        src, self.source = self.source, None
        if src is None:
            return
        if stuck:
            # The radio thread is still inside a read. Closing the device under it can crash
            # the driver, so the thread releases the device itself when the read returns.
            with self._release_lock:
                if not run["done"]:
                    run["abandoned"] = True
                    return
        _release(src)

    def _flush_commands(self, run_them: bool) -> None:
        """Commands queued just before a stop (e.g. "stop the audio recording") still run,
        here, now that the radio thread has finished; dropped if it is stuck."""
        while True:
            try:
                fn = self._cmds.get_nowait()
            except queue.Empty:
                return
            if run_them:
                try:
                    fn()
                except Exception:  # noqa: BLE001 - the source is being closed anyway
                    pass

    def call(self, fn) -> None:
        """Run `fn()` on the radio thread before the next block."""
        if self._running:
            self._cmds.put(fn)
        elif self.source is None:
            return      # nothing open: the app applies its current settings when the radio starts
        else:
            try:
                fn()
            except Exception as e:  # source gone or in a bad state
                self.error = f"{type(e).__name__}: {e}"

    # Convenience wrappers ------------------------------------------------------
    def set_center_freq(self, hz: float):
        def f():
            self.source.set_center_freq(hz)
            self._retune_demod()
        self.call(f)

    def set_ppm(self, ppm: float):
        """Frequency correction (ppm) for the open radio; new radios get SoapySource.ppm_default."""
        def f():
            self.source.set_ppm(ppm)
            self._retune_demod()
        self.call(f)

    def set_sample_rate(self, sps: float):
        def f():
            self.source.set_sample_rate(sps)
            self._new_demod()
        self.call(f)

    def set_gain(self, name: str, value: float):
        self.call(lambda: self.source.set_gain(name, value))

    def set_baseband_filter(self, hz: float | None):
        """Force the HackRF's analog filter (e.g. 20 MHz for Wi-Fi and FPV video); None = automatic."""
        self.call(lambda: self.source is not None and self.source.set_bandwidth(hz))

    def set_listen_freq(self, hz: float):
        def f():
            self.listen_freq = float(hz)
            self._retune_demod()
        self.call(f)

    def set_mode(self, mode: str, bandwidth: float | None):
        def f():
            self.mode, self.bandwidth = mode, bandwidth
            self._new_demod()
        self.call(f)

    def set_squelch(self, db: float):
        def f():
            self.squelch_db = db
            if self.demod:
                self.demod.squelch_db = db
        self.call(f)

    def set_fft_size(self, n: int):
        self.call(lambda: setattr(self, "fft_size", int(n)))

    # A recording that can't be written (folder gone, no permission, disk full) is reported
    # through `hook_error` and stops; the radio keeps going.
    def start_iq_recording(self, base_path: str, fmt: str):
        def f():
            self._stop_iq_rec()
            s = self.source
            try:
                self.iq_rec = IQRecorder(base_path, s.sample_rate, s.center_freq, fmt,
                                         description=f"Recorded while listening at {self.listen_freq / 1e6:.4f} MHz")
            except OSError as e:
                self.hook_error = f"Can't record IQ: {e}"
        self.call(f)

    def stop_iq_recording(self):
        self.call(self._stop_iq_rec)

    def start_wav_recording(self, path: str):
        def f():
            self._stop_wav_rec()
            try:
                self.wav_rec = WavRecorder(path, AUDIO_RATE)
            except OSError as e:
                self.hook_error = f"Can't record audio: {e}"
        self.call(f)

    def stop_wav_recording(self):
        self.call(self._stop_wav_rec)

    def shutdown(self):
        self.stop()            # first, so the radio thread isn't writing to the WAV file as it closes
        self._stop_wav_rec()

    # ------------------------------------------------------------------ polling
    def take_spectra(self) -> list[np.ndarray]:
        with self._lock:
            out = list(self._spectra)
            self._spectra.clear()
        return out

    @property
    def signal_level_db(self) -> float:
        return self.demod.level_db if self.demod else -200.0

    # ------------------------------------------------------------------ internals
    def _stop_iq_rec(self):
        rec, self.iq_rec = self.iq_rec, None
        if rec is not None:
            rec.close()

    def _stop_wav_rec(self):
        rec, self.wav_rec = self.wav_rec, None
        if rec is not None:
            rec.close()

    def _push_recording(self, kind: str, block) -> None:
        """Feed the IQ or WAV recorder; one that failed to write is closed and reported."""
        rec = self.iq_rec if kind == "IQ" else self.wav_rec
        if rec is None:
            return
        if rec.error:
            self.hook_error = f"{kind} recording stopped: {rec.error}"
            if kind == "IQ":
                self._stop_iq_rec()
            else:
                self._stop_wav_rec()
            return
        rec.push(block)

    def _new_demod(self):
        s = self.source
        if s is None:
            return
        self.demod = Demodulator(s.sample_rate, self.mode, self.listen_freq - s.center_freq,
                                 self.bandwidth)
        self.demod.squelch_db = self.squelch_db
        if self.audio:
            self.audio.clear()

    def _retune_demod(self):
        if self.demod and self.source:
            self.demod.set_offset(self.listen_freq - self.source.center_freq)
            self.decoders.reset()

    def _run_hooks(self, src, iq, fs, center, gap):
        """Drone receiver, video decoder and tool. A failing one is switched off (and
        reported in `hook_error`) instead of stopping the radio."""
        drones = self.drones
        if drones is not None:
            try:
                if gap and hasattr(drones, "gap"):
                    drones.gap()
                drones.process(iq, fs, center)
                step = getattr(drones, "step", None)
                if step is not None:
                    step(self, src, iq)
            except Exception as e:
                traceback.print_exc()
                self.drones = None
                self.hook_error = f"Remote ID receiver stopped: {type(e).__name__}: {e}"
        video = self.video
        if video is not None:
            try:
                if gap or src.center_freq != center:
                    video.gap()
                video.process(iq)
                if self.audio and getattr(video, "audio_subcarrier_hz", None):
                    take = getattr(video, "take_audio", None)
                    a = take() if take else None
                    if a is not None and len(a):
                        self.audio.write(np.asarray(a, np.float32))
            except Exception as e:
                traceback.print_exc()
                self.video = None
                self.hook_error = f"Video decoder stopped: {type(e).__name__}: {e}"
        extra = self.extra
        if extra is not None:
            try:
                if gap or src.center_freq != center:
                    extra.gap()
                extra.process(iq)
            except Exception as e:
                traceback.print_exc()
                self.extra = None
                self.hook_error = f"{type(extra).__name__} stopped: {type(e).__name__}: {e}"
        tool = self.tool
        if tool is not None:
            try:
                tool.step(self, src, iq)
            except Exception as e:
                traceback.print_exc()
                self.tool = None
                self.hook_error = f"{type(tool).__name__} stopped: {type(e).__name__}: {e}"

    # Overload = the 8-bit converter clips. A single full-scale sample is normal (DC
    # offset, start-up and retune transients), so it takes a small fraction of clipped
    # samples, outside the first 0.3 s after a start, retune, rate or gain change.
    CLIP_LEVEL = 0.97
    CLIP_FRACTION = 2e-4
    OVERLOAD_HOLD_S = 0.5

    def _check_overload(self, src, iq, now: float) -> None:
        cfg = (src.center_freq, src.sample_rate, tuple(sorted(getattr(src, "gains", {}).items())))
        if cfg != self._ovl_cfg:
            self._ovl_cfg = cfg
            self._ovl_quiet_until = now + 0.3
            self.overload = False
            self._ovl_last = -1e9
        if now < self._ovl_quiet_until:
            return
        v = iq.view(np.float32)
        frac = np.count_nonzero(np.abs(v) > self.CLIP_LEVEL) / max(1, v.size)
        self.clip_fraction = float(frac)
        if frac > self.CLIP_FRACTION:
            self._ovl_last = now
        self.overload = now - self._ovl_last < self.OVERLOAD_HOLD_S

    def _run(self, src: IQSource, run: dict):
        stop = run["stop"]
        self._ovl_cfg = None
        self._ovl_quiet_until = 0.0
        self._ovl_last = -1e9
        try:
            src.start()
            last_psd = 0.0
            last_ovf = getattr(src, "overflows", 0)
            while not stop.is_set():
                while not stop.is_set():
                    try:
                        self._cmds.get_nowait()()
                    except queue.Empty:
                        break
                fs = src.sample_rate
                n = max(16384, int(fs * 0.02)) // 1024 * 1024   # ~20 ms per block
                center = src.center_freq
                iq = src.read(n)
                if stop.is_set():
                    break
                ovf = getattr(src, "overflows", 0)
                gap = ovf != last_ovf
                last_ovf = ovf

                self._push_recording("IQ", iq)
                scrub = self.scrub
                if scrub is not None:
                    try:
                        scrub.push_iq(iq, src.center_freq, fs)
                    except Exception:  # noqa: BLE001 - history is optional
                        self.scrub = None

                adsb = self.adsb
                if adsb is not None:
                    adsb.process(iq, fs, src.center_freq)
                ais = self.ais
                if ais is not None:
                    ais.process(iq, fs, src.center_freq)
                scanner = self.scanner
                if scanner is not None:
                    scanner.step(self, src, iq)
                if (self.drones is not None or self.video is not None or self.tool is not None
                        or self.extra is not None):
                    self._run_hooks(src, iq, fs, center, gap)
                now = time.monotonic()
                if now - last_psd >= 1.0 / self.fps:
                    last_psd = now
                    p = psd_db(iq, self.fft_size)
                    if p is not None:
                        with self._lock:
                            self._spectra.append(p)
                    self._check_overload(src, iq, now)

                if self.listening and self.demod is not None:
                    off = self.listen_freq - src.center_freq
                    if abs(off) < fs / 2:
                        audio = self.demod.process(iq)
                        self.decoders.process(self.demod, audio)
                    else:
                        audio = np.zeros(int(n * AUDIO_RATE / fs), np.float32)
                    if self.audio:
                        self.audio.write(audio)
                    self._push_recording("WAV", audio)
        except Exception as e:
            if not stop.is_set():          # an error after a stop request is nobody's business
                self.error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
        finally:
            with self._release_lock:
                run["done"] = True
                abandoned = run["abandoned"]
            if abandoned:
                _release(src)              # stop() gave up waiting for us: release the device here
            else:
                try:
                    src.stop()
                except Exception:
                    pass
            if self._run_state is run:
                self._running = False


def _release(src: IQSource) -> None:
    """Stop the stream and close the source (always releases the device, even after an error)."""
    try:
        src.stop()
    except Exception:
        pass
    close = getattr(src, "close", None)
    if close:
        try:
            close()
        except Exception:
            pass
