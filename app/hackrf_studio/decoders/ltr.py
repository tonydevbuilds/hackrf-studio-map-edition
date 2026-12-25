"""LTR (Logic Trunked Radio, E.F. Johnson "Standard" LTR) receiver: the 300 baud
sub-audible data words that ride on each repeater's voice carrier.  HackRF IQ
in, decoded words out.  Receive only; voice is not decoded.

LTR has no control channel: every repeater carries its own data under the
voice, so the "control channels" here are the repeaters to watch (one channel
each).  A repeater that is keyed up sends a word every 133 ms naming the
group that is talking (area, home repeater, group ID), the repeater to go to
and a free repeater.  Active groups are reported as grants (kind "grant" for
the first word of a call, "grant_update" for the repeats, at most one a
second), the turn-off / idle words as kind "other".

Word (40 bits, MSB first, 300 baud): sync (9) | area (1) | go-to repeater (5) |
home repeater (5) | group ID (8) | free repeater (5) | check (7).  The check is
a CRC-7 with generator x^7+x^3+1 over the 24 data bits: a shortened cyclic
Hamming code, so one bit error per word is corrected.  The receiver accepts
either data polarity (the repeater and mobile directions are inverted) and only
reports a word once it has been received twice in a row (LTR repeats every word
while the carrier is up), which keeps random noise out of the call log.

Talkgroups: decimal area*100000 + home*1000 + ID (Unitrunker style, e.g.
105123) and talkgroup_str "A-HH-GGG" ("1-05-123").

Not implemented: LTR Passport and LTR-Net (different word formats).
UNVERIFIED (from memory of public descriptions; not checked against a
recording): the sync value 0b101011000, the 7-bit check (real LTR uses 7
parity bits over subsets of the data; the generator here is a stand-in),
go-to 31 / ID 255 meaning turn-off / idle, the data deviation (~1 kHz).
"""
from __future__ import annotations

import numpy as np

from . import trunk_fsk as T

PROTOCOL = "ltr"
BAUD = 300.0
DEVIATION = 1000.0
SYNC_BITS = "101011000"
WORD_BITS = 40
DEFAULT_RATES = T.DEFAULT_RATES
CODE = T.CyclicCode(0b10001001, 24, t=1)
GOTO_IDLE = 31
ID_IDLE = 255


def word_data(area, goto, home, gid, free) -> int:
    return ((area & 1) << 23) | ((goto & 31) << 18) | ((home & 31) << 13) | ((gid & 255) << 5) | (free & 31)


def word_bits(area, goto, home, gid, free) -> np.ndarray:
    cw = CODE.encode(word_data(area, goto, home, gid, free))
    return np.concatenate([[int(c) for c in SYNC_BITS], T.bits_of(cw, 31)]).astype(np.int8)


def decode_word(soft31) -> tuple[dict | None, int]:
    data, nfix = CODE.decode(T.int_of(np.asarray(soft31) > 0))
    if data is None:
        return None, -1
    w = {"area": data >> 23, "goto": (data >> 18) & 31, "home": (data >> 13) & 31, "id": (data >> 5) & 255,
         "free": data & 31}
    if not (1 <= w["home"] <= 20) or not (1 <= w["goto"] <= 20 or w["goto"] == GOTO_IDLE) or w["free"] > 20:
        return None, -1
    return w, nfix


def talkgroup(area: int, home: int, gid: int) -> int:
    return area * 100000 + home * 1000 + gid


def talkgroup_str(area: int, home: int, gid: int) -> str:
    return f"{area}-{home:02d}-{gid:03d}"


class LtrFramer(T.Framer):
    SYNC = SYNC_BITS
    SYNC_AT = 0
    FRAME_BITS = WORD_BITS
    MAX_SYNC_ERRORS = 0
    REPORT_EVERY_S = 1.0
    CALL_GAP_S = 2.0

    BAUD = BAUD

    def __init__(self, ch, rx):
        super().__init__()
        self.ch = ch
        self.rx = rx
        self.last_word = None
        self.last_word_t = 0.0
        self.calls: dict[tuple, list] = {}       # (area, home, id, goto) -> [first, last, last_report]
        self.counts.update(words=0, confirmed=0, idle=0)

    def reset(self) -> None:
        super().reset()
        self.last_word = None

    def decode(self, fr):
        w, nfix = decode_word(fr[9:40])
        if w is None:
            return False, "check"
        if nfix:
            self.counts["corrected"] += 1
        return True, (w, nfix)

    def on_frame(self, info, wall: float) -> None:
        w, nfix = info
        now = self.sig_t              # signal time: rate limits work the same in real time and in replay
        self.counts["words"] += 1
        key = tuple(sorted(w.items()))
        confirmed = key == self.last_word and now - self.last_word_t < 1.0
        self.last_word, self.last_word_t = key, now
        if not confirmed:
            return
        self.counts["confirmed"] += 1
        tg = talkgroup(w["area"], w["home"], w["id"])
        tgs = talkgroup_str(w["area"], w["home"], w["id"])
        common = dict(area=w["area"], home=w["home"], group_id=w["id"], goto=w["goto"], free=w["free"],
                      corrected=nfix, raw=f"{word_data(w['area'], w['goto'], w['home'], w['id'], w['free']):06X}")
        if w["goto"] == GOTO_IDLE or w["id"] == ID_IDLE:
            self.counts["idle"] += 1
            ck = ("idle",)
            c = self.calls.get(ck)
            if c is None or now - c[2] >= 5.0:
                self.calls[ck] = [now, now, now]
                self.ch.emit(T.message(PROTOCOL, "other", "Idle / turn-off", subkind="idle", **common), wall)
            return
        ck = (w["area"], w["home"], w["id"], w["goto"])
        c = self.calls.get(ck)
        if c is not None and now - c[1] > self.CALL_GAP_S:
            c = None
        if c is None:
            kind = "grant"
            self.calls[ck] = c = [now, now, now]
        elif now - c[2] >= self.REPORT_EVERY_S:
            kind = "grant_update"
            c[2] = now
        else:
            kind = None
        c[1] = now
        if kind:
            self.ch.emit(T.message(PROTOCOL, kind, "Group call", talkgroup=tg, talkgroup_str=tgs, channel=w["goto"],
                                   voice_freq=self.rx.repeater_freq(w["goto"], self.ch), analog=True, **common), wall)
        if len(self.calls) > 500:
            self.calls = {k: v for k, v in self.calls.items() if now - v[1] < 60}


class LtrReceiver(T.FskTrunkReceiver):
    """LTR Standard receiver.  channels: the repeaters to watch, [{"freq", "freq_offset",
    "label", optional "repeater": its LCN 1-20}]; repeaters: downlink Hz of repeater 1, 2, ...
    (in LCN order) so that go-to numbers become frequencies."""

    PROTOCOL = PROTOCOL
    BAUD = BAUD
    DEMOD = "lowpass"
    LOWPASS_HZ = 250.0
    CUTOFF = 7e3
    TARGET = 20e3
    FRAMES_PER_S = BAUD / WORD_BITS

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True, repeaters=None):
        self.repeaters = list(repeaters) if repeaters else []
        super().__init__(fs, channels, threaded)

    def make_framer(self, ch):
        return LtrFramer(ch, self)

    def repeater_freq(self, lcn: int, ch=None) -> float | None:
        if self.repeaters and 1 <= lcn <= len(self.repeaters) and self.repeaters[lcn - 1]:
            return float(self.repeaters[lcn - 1])
        if ch is not None and int(ch.cfg.get("repeater", 0) or 0) == lcn:
            return ch.freq
        return None

    @classmethod
    def detect(cls, iq, fs: float, offset_hz: float = 0.0) -> float:
        """Confirmed words (the same word twice in a row) in ~1 s; 3 or more -> 1.0."""
        rx = cls(fs, [{"freq": 0.0, "freq_offset": float(offset_hz), "label": "detect"}], threaded=False)
        x = np.asarray(iq, np.complex64)
        for i in range(0, x.size, 1 << 16):
            rx.process(x[i:i + (1 << 16)])
        rx.flush()
        n = rx.channels[0].framer.counts["confirmed"]
        rx.close()
        return float(min(1.0, n / 3.0))


def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4):
    return T.plan_tuning(control_freqs, rates, dc_guard, edge, label="LTR")


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """0..1 confidence that the channel at offset_hz is an LTR repeater with data (~1 s of IQ)."""
    return LtrReceiver.detect(iq, fs, offset_hz)


def ltr_modulate(words, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, repeat: int = 4,
                 snr_db=None, rng=None, invert: bool = False, voice: bool = True, **kw) -> np.ndarray:
    """IQ test signal: each word (dict area/goto/home/gid/free) sent `repeat` times back to
    back, with a voice-like audio mix (tones 400-2400 Hz, +-2.5 kHz) on the same carrier."""
    rng = rng if rng is not None else np.random.default_rng()
    b = np.concatenate([np.tile(word_bits(**w), repeat) for w in words])
    if invert:
        b = 1 - b
    audio = None
    if voice:
        ph = rng.uniform(0, 2 * np.pi, 3)

        def _voice(t):
            return (1200 * np.sin(2 * np.pi * 700 * t + ph[0]) + 800 * np.sin(2 * np.pi * 1300 * t + ph[1])
                    + 500 * np.sin(2 * np.pi * 2400 * t + ph[2]))
        audio = _voice
    return T.fsk_modulate(b, BAUD, DEVIATION, fs, offset_hz, amplitude, snr_db, rng, audio=audio, **{"bt": 0.3, **kw})


SIM_REPEATERS = [451.0125e6 + 25e3 * i for i in range(10)]        # made up


def example_words(k: int = 0) -> list:
    calls = [(0, 3, 5, 123), (0, 3, 2, 17), (1, 4, 4, 200), (0, 6, 5, 9)]
    area, goto, home, gid = calls[k % len(calls)]
    return [dict(area=area, goto=goto, home=home, gid=gid, free=7)]


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.55 s of one repeater carrying a call (4 words) at 0 Hz offset, for the simulator."""
    return ltr_modulate(example_words(k), fs, 0.0, amplitude=1.0, repeat=4, rng=np.random.default_rng(abs(int(k))))
