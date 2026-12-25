"""Transmit: what may be sent, the signals themselves, and the thread that sends them.

Two kinds of signal, each with its own limits, checked here and not only in the window:

* ham signals, inside the US amateur bands, with the operator's call sign in every transmission;
* one press of the user's own fixed-code remote, from a .sub file, at low power, in the bands
  that such remotes use.

There is on purpose no way to send noise, plain recordings, rolling codes, lists of codes, or
anything on aircraft, GPS or other frequencies.
"""
from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps

from . import subfile
from .decoders import ft8, remotes, rtty, sstv
from .decoders.afsk import afsk_modulate
from .decoders.aprs import encode_ax25
from .decoders.common import fm_modulate, hdlc_encode
from .decoders.morse import ENCODE

RADIO_FS = 2_400_000
AUDIO_FS = 48_000
REMOTE_FS = 240_000
MAX_GAIN, REMOTE_MAX_GAIN = 47, 20          # dB of the HackRF's transmit amplifier
LONGEST_S = 300.0


class TransmitError(ValueError):
    """Not allowed, or not possible; the text is for the user."""


# ---- where ------------------------------------------------------------------------------
# US amateur bands and what may be sent in them, MHz (FCC 97.301 and 97.305, widest license class)
CW, DATA, VOICE = "Morse", "data", "voice and pictures"
_ALL = {CW, DATA, VOICE}
HAM_BANDS: list[tuple[float, float, set]] = [
    (1.8, 2.0, _ALL), (3.5, 3.6, {CW, DATA}), (3.6, 4.0, {CW, VOICE}), (7.0, 7.125, {CW, DATA}),
    (7.125, 7.3, {CW, VOICE}), (10.1, 10.15, {CW, DATA}), (14.0, 14.15, {CW, DATA}), (14.15, 14.35, {CW, VOICE}),
    (18.068, 18.11, {CW, DATA}), (18.11, 18.168, {CW, VOICE}), (21.0, 21.2, {CW, DATA}), (21.2, 21.45, {CW, VOICE}),
    (24.89, 24.93, {CW, DATA}), (24.93, 24.99, {CW, VOICE}), (28.0, 28.3, {CW, DATA}), (28.3, 29.7, {CW, VOICE}),
    (50.0, 50.1, {CW}), (50.1, 54.0, _ALL), (144.0, 144.1, {CW}), (144.1, 148.0, _ALL), (222.0, 225.0, _ALL),
    (420.0, 450.0, _ALL), (902.0, 928.0, _ALL), (1240.0, 1300.0, _ALL), (2300.0, 2310.0, _ALL),
    (2390.0, 2450.0, _ALL), (3300.0, 3450.0, _ALL), (5650.0, 5925.0, _ALL),
]
FM_FROM = 29.0e6                            # below this FM would be wider than the rules allow
# bands US remotes use; the same ones the Flipper Zero allows in the US
REMOTE_BANDS = [(304.10, 321.95), (433.05, 434.79), (915.0, 928.0)]

_CALL_RX = re.compile(r"(A[A-L]|[KNW][A-Z]?)\d[A-Z]{1,3}")


def clean_call(text: str) -> str:
    call = text.strip().upper()
    if not _CALL_RX.fullmatch(call):
        raise TransmitError("Type your US ham call sign first, for example K1ABC.")
    return call


@dataclass
class Signal:
    """Something ready to send: complex samples around 0 Hz."""
    what: str
    iq: np.ndarray = field(repr=False)
    fs: float
    low: float                              # edges of the signal, Hz from the dial frequency
    high: float
    use: str                                # CW, DATA, VOICE or "remote"
    fm: bool = False

    @property
    def seconds(self) -> float:
        return self.iq.size / self.fs


def check(sig: Signal, freq: float, gain: float, amp: bool, limit_s: float) -> None:
    """Raise TransmitError unless this signal may go out here."""
    lo, hi = (freq + sig.low) / 1e6, (freq + sig.high) / 1e6
    if sig.use == "remote":
        if not any(a <= lo and hi <= b for a, b in REMOTE_BANDS):
            raise TransmitError(f"{freq / 1e6:.3f} MHz is outside the bands remotes may use in the US "
                                "(304-322, 433-435 and 915-928 MHz).")
        if gain > REMOTE_MAX_GAIN or amp:
            raise TransmitError(f"Remotes are sent at low power: {REMOTE_MAX_GAIN} dB or less, amplifier off.")
    else:
        # neighbouring parts of a band join up when both allow this kind of signal
        edge = lo
        for a, b, uses in HAM_BANDS:
            if sig.use in uses and a <= edge < b:
                edge = b
        if edge == lo:
            near = ", ".join(f"{a:g}-{b:g}" for a, b, uses in HAM_BANDS if sig.use in uses
                             and abs(math.log(max(lo, 1e-3) / a)) < 0.3)
            raise TransmitError(f"{freq / 1e6:.4f} MHz is not in a US ham band for {sig.use}."
                                + (f" Nearby: {near} MHz." if near else ""))
        if hi > edge:
            raise TransmitError(f"{freq / 1e6:.4f} MHz is too close to the band edge for this signal.")
        if sig.fm and freq < FM_FROM:
            raise TransmitError("FM is only allowed above 29 MHz. Use USB or LSB here.")
    if not 0 <= gain <= MAX_GAIN:
        raise TransmitError(f"Power goes from 0 to {MAX_GAIN} dB.")
    if sig.seconds > min(limit_s, LONGEST_S):
        raise TransmitError(f"This would take {sig.seconds:.0f} s, longer than your {limit_s:.0f} s time limit.")


# ---- what -------------------------------------------------------------------------------
def _on_air(audio: np.ndarray, mode: str) -> tuple[np.ndarray, float, float, bool]:
    """Audio to a radio signal: (samples, low edge, high edge, is FM)."""
    audio = np.asarray(audio, np.float32)
    if mode == "FM":
        taps = sps.firwin(255, 3500, fs=AUDIO_FS)
        return 0.8 * fm_modulate(np.clip(sps.oaconvolve(audio, taps, "same"), -1, 1), AUDIO_FS, 3000.0), -7e3, 7e3, True
    if mode not in ("USB", "LSB"):
        raise TransmitError(f"Can't send this as {mode}.")
    n = np.arange(801) - 400
    taps = sps.firwin(801, 1450, fs=AUDIO_FS) * np.exp(2j * math.pi * 1650 * n / AUDIO_FS)    # 200-3100 Hz
    y = sps.oaconvolve(audio, taps.astype(np.complex64), "same").astype(np.complex64)
    y *= 0.9 / max(float(np.max(np.abs(y))), 1e-9)
    return (y, 100.0, 3200.0, False) if mode == "USB" else (np.conj(y), -3200.0, -100.0, False)


def _keying(text: str, wpm: float, fs: float) -> np.ndarray:
    """0 to 1 envelope of Morse code with soft edges (no key clicks)."""
    dot = 1.2 / wpm
    units: list[int] = []
    for word in text.upper().split():
        for c in word:
            if c not in ENCODE:
                raise TransmitError(f"Morse code has no sign for “{c}”.")
            for s in ENCODE[c]:
                units += [1] * (1 if s == "." else 3) + [0]
            units += [0, 0]
        units += [0] * 4
    if not units:
        raise TransmitError("Type a message first.")
    n = int(dot * fs)
    x = np.repeat(np.array([0, *units, 0], np.float32), n)
    edge = np.hanning(int(0.008 * fs) + 2)[1:-1]
    return sps.oaconvolve(x, edge / edge.sum(), "same").astype(np.float32)


def _with_id(audio: np.ndarray, call: str) -> np.ndarray:
    """Audio, then the call sign as a Morse tone."""
    key = _keying(f"DE {call}", 22, AUDIO_FS)
    tone = 0.5 * key * np.sin(2 * math.pi * 800 * np.arange(key.size) / AUDIO_FS)
    return np.concatenate((audio, np.zeros(AUDIO_FS // 4), tone)).astype(np.float32)


def _signed(text: str, call: str) -> str:
    text = " ".join(text.upper().split())
    if not text:
        raise TransmitError("Type a message first.")
    return text if call in re.split(r"[^A-Z0-9]+", text) else f"{text} DE {call}"


def morse(text: str, call: str, wpm: float = 18) -> Signal:
    key = _keying(_signed(text, clean_call(call)), wpm, AUDIO_FS)
    return Signal("Morse code", (0.9 * key).astype(np.complex64), AUDIO_FS, -300, 300, CW)


def voice(audio: np.ndarray, call: str, mode: str) -> Signal:
    call = clean_call(call)
    x = np.asarray(audio, np.float32)
    if x.size < AUDIO_FS // 4 or float(np.max(np.abs(x))) < 1e-4:
        raise TransmitError("Record your voice first.")
    x = sps.sosfilt(sps.butter(4, (250, 2800), "bandpass", fs=AUDIO_FS, output="sos"), x - x.mean())
    x = np.tanh(1.5 * x / np.percentile(np.abs(x), 99.5)) * 0.9
    iq, lo, hi, fm = _on_air(_with_id(x, call), mode)
    return Signal("Voice", iq, AUDIO_FS, lo, hi, VOICE, fm)


def picture(rgb: np.ndarray, fmt: str, call: str, mode: str) -> Signal:
    audio = _with_id(0.8 * sstv.sstv_encode(rgb, fmt, AUDIO_FS), clean_call(call))
    iq, lo, hi, fm = _on_air(audio, mode)
    return Signal(f"{fmt} picture", iq, AUDIO_FS, lo, hi, VOICE, fm)


def teletype(text: str, call: str) -> Signal:
    lines = _signed(text, clean_call(call))
    iq, lo, hi, _ = _on_air(0.8 * rtty.rtty_encode(f"RYRYRYRY\n{lines}\n", AUDIO_FS), "LSB")
    return Signal("Radioteletype", iq, AUDIO_FS, lo, hi, DATA)


def ft8_message(text: str, call: str, tone_hz: float = 1500.0) -> Signal:
    call = clean_call(call)
    if call not in text.upper().split():
        raise TransmitError(f"An FT8 message has to have your call sign in it, for example “CQ {call} FN42”.")
    if not 200 <= tone_hz <= 2900:
        raise TransmitError("The FT8 tone goes from 200 to 2900 Hz.")
    try:
        audio = ft8.ft8_encode(text, AUDIO_FS, tone_hz)
    except ft8.MessageError as e:
        raise TransmitError(str(e)) from e
    iq, lo, hi, _ = _on_air(audio, "USB")
    return Signal("FT8 message", iq, AUDIO_FS, lo, hi, DATA)


def aprs_status(text: str, call: str) -> Signal:
    text = text.strip()
    if not text or len(text) > 62 or not all(" " <= c <= "~" and c not in "|~" for c in text):
        raise TransmitError("An APRS status is 1 to 62 plain letters, digits and signs.")
    frame = encode_ax25(clean_call(call), "APRS", ["WIDE1-1"], ">" + text)
    audio = 0.8 * afsk_modulate(hdlc_encode(frame, preamble_flags=45, postamble_flags=5), AUDIO_FS, 1200, 1200, 2200)
    iq, lo, hi, fm = _on_air(audio, "FM")
    return Signal("APRS status", iq, AUDIO_FS, lo, hi, DATA, fm)


def own_remote(path: str) -> tuple[Signal, float]:
    """(signal, frequency) of one press of a fixed-code remote in a raw .sub file."""
    s = subfile.load(path)
    if not s.is_raw:
        raise TransmitError("This file holds only a key, not a recording. Make a RAW recording of your remote.")
    if s.fsk or not s.frequency:
        raise TransmitError("Only plain on/off (AM) remotes can be sent.")
    p, g = s.pulses()
    who = remotes.identify(p, g)
    if who is None:
        raise TransmitError("This isn't a remote the app knows, so it won't send it.")
    if who["code"] != remotes.FIXED:
        raise TransmitError(f"{who['name']} uses rolling codes. The app doesn't send those.")
    part = remotes.one_code_part(p, g)
    if part is None:
        raise TransmitError("This file holds more than one code, or no complete press, so the app won't send it.")
    a, b = part
    edges = np.cumsum(np.column_stack((p[a:b], np.minimum(g[a:b], 40_000))).ravel()) * REMOTE_FS / 1e6
    n = int(edges[-1]) + 1
    on = np.searchsorted(edges, np.arange(n), side="right") % 2 == 0
    soft = np.hanning(9)[1:-1]
    x = np.convolve(on.astype(np.float32), soft / soft.sum(), "same")
    return Signal(f"{who['name']} remote", (0.9 * x).astype(np.complex64), REMOTE_FS, -25e3, 25e3, "remote"), s.frequency


# ---- sending ----------------------------------------------------------------------------
class Upsampler:
    """Signal samples up to the radio's rate, block by block."""

    def __init__(self, fs_in: float):
        self.up = int(round(RADIO_FS / fs_in))
        if abs(self.up * fs_in - RADIO_FS) > 1:
            raise ValueError("the rates must divide evenly")
        self.taps = (sps.firwin(16 * self.up + 1, 0.8 / self.up) * self.up).astype(np.float32)
        self.hist = np.zeros(16, np.complex64)

    def process(self, x: np.ndarray) -> np.ndarray:
        y = np.concatenate((self.hist, x))
        self.hist = y[-16:]
        return sps.upfirdn(self.taps, y, self.up)[16 * self.up:16 * self.up + x.size * self.up].astype(np.complex64)


class HackRFSender:
    """The HackRF One as a transmitter, through SoapySDR."""

    def __init__(self, freq: float, gain: float, amp: bool):
        from .sources import SoapySource, SourceError
        self.error = SourceError
        try:
            import SoapySDR as S
        except ImportError as e:
            raise SourceError("SoapySDR isn't installed.") from e
        found = S.Device.enumerate({"driver": "hackrf"})
        if not len(found):
            raise SourceError("No HackRF One found. Check the USB cable.")
        try:
            self.dev = S.Device(found[0])
        except Exception as e:  # noqa: BLE001
            raise SourceError(f"Couldn't open the HackRF One ({e}). Is another program using it?") from e
        self.S, self.stream = S, None
        tx = S.SOAPY_SDR_TX
        try:
            self.dev.setSampleRate(tx, 0, float(RADIO_FS))
            self.dev.setBandwidth(tx, 0, 1.75e6)
            self.dev.setFrequency(tx, 0, freq / (1.0 + SoapySource.ppm_default * 1e-6))
            self.dev.setGain(tx, 0, "AMP", 14.0 if amp else 0.0)
            self.dev.setGain(tx, 0, "VGA", float(gain))
            self.stream = self.dev.setupStream(tx, S.SOAPY_SDR_CF32)
            code = self.dev.activateStream(self.stream)
            if code:
                raise SourceError(f"The HackRF One wouldn't start sending (code {code}).")
        except Exception:
            self.close()
            raise

    def write(self, x: np.ndarray, stop: threading.Event) -> None:
        late = time.monotonic() + 2.0
        while x.size and not stop.is_set():
            r = self.dev.writeStream(self.stream, [x], x.size, timeoutUs=200_000).ret
            if r > 0:
                x = x[r:]
                late = time.monotonic() + 2.0
            elif r not in (self.S.SOAPY_SDR_TIMEOUT, self.S.SOAPY_SDR_UNDERFLOW) or time.monotonic() > late:
                raise self.error("The HackRF One stopped taking samples. Was it unplugged?")

    def close(self) -> None:
        dev, self.dev = self.dev, None
        if dev is None:
            return
        for step in ((lambda: dev.setGain(self.S.SOAPY_SDR_TX, 0, "AMP", 0.0)),
                     (lambda: self.stream is not None and dev.deactivateStream(self.stream)),
                     (lambda: self.stream is not None and dev.closeStream(self.stream)),
                     (lambda: dev.close() if hasattr(dev, "close") else self.S.Device.unmake(dev))):
            try:
                step()
            except Exception:  # noqa: BLE001 - e.g. unplugged; go on releasing the rest
                pass


class PracticeSender:
    """Takes the samples at the radio's pace and sends nothing."""

    def __init__(self, freq: float, gain: float, amp: bool):
        self.due = time.monotonic()

    def write(self, x: np.ndarray, stop: threading.Event) -> None:
        self.due += x.size / RADIO_FS
        stop.wait(max(0.0, self.due - time.monotonic()))

    def close(self) -> None:
        pass


class Transmission:
    """One signal on its way out, on its own thread.  Stops by itself at the end or the time limit."""

    BLOCK_S = 0.05
    FLUSH_S = 0.25                          # silence that pushes the end through the radio's buffers

    def __init__(self, sig: Signal, freq: float, gain: float = 0, amp: bool = False, limit_s: float = 30.0,
                 sender=HackRFSender, start_at: float | None = None):
        check(sig, freq, gain, amp, limit_s)
        self.sig, self.freq, self.limit_s, self.start_at = sig, freq, limit_s, start_at
        self._open = lambda: sender(freq, gain, amp)
        self._stop = threading.Event()
        self.on_air = False
        self.done = False
        self.sent_s = 0.0
        self.error = ""
        self.thread = threading.Thread(target=self._run, daemon=True, name="transmit")

    def start(self) -> Transmission:
        self.thread.start()
        return self

    def stop(self, wait: float = 3.0) -> None:
        self._stop.set()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(wait)

    @property
    def stopped_early(self) -> bool:
        return self._stop.is_set()

    def _run(self) -> None:
        radio = None
        try:
            if self.start_at is not None:
                while not self._stop.is_set() and time.time() < self.start_at:
                    self._stop.wait(min(0.05, max(0.001, self.start_at - time.time())))
            if self._stop.is_set():
                return
            radio = self._open()
            up, x = Upsampler(self.sig.fs), self.sig.iq
            n = int(self.sig.fs * self.BLOCK_S)
            x = np.concatenate((x, np.zeros(-x.size % n + int(self.FLUSH_S / self.BLOCK_S + 1) * n, np.complex64)))
            end = time.monotonic() + min(self.limit_s, LONGEST_S) + 2.0
            self.on_air = True
            for i in range(0, x.size, n):
                if self._stop.is_set():
                    return
                if time.monotonic() > end:
                    self.error = "Stopped at the time limit."
                    return
                radio.write(up.process(x[i:i + n]), self._stop)
                self.sent_s = min((i + n) / self.sig.fs, self.sig.seconds)
        except Exception as e:  # noqa: BLE001 - shown to the user; the radio is released below
            self.error = str(e) or type(e).__name__
        finally:
            if radio is not None:
                radio.close()
            self.on_air = False
            self.done = True


def next_ft8_slot(now: float | None = None) -> float:
    """FT8 messages start half a second into each quarter minute."""
    now = time.time() if now is None else now
    return (math.floor((now - 0.3) / 15) + 1) * 15 + 0.5
