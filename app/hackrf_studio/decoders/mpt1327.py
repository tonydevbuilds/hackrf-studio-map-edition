"""MPT 1327 trunking control channel (1200 baud FFSK) receiver: HackRF IQ in,
decoded forward control-channel codewords out.  Receive only; voice is not decoded.

Signal chain: trunk_fsk (channelizer, FM discriminator, then the FFSK audio
(1200 Hz = 1, 1800 Hz = 0) is mixed down by 1500 Hz and discriminated again,
which makes it +-300 Hz binary FSK; integrate-and-dump; timing recovery).

Forward control channel: back-to-back 128-bit slots, each a CCSC codeword
followed by an address codeword.  Every codeword is 64 bits: 48 information
bits, 15 check bits (cyclic code with generator x^15+x^14+x^13+x^11+x^4+x^2+1,
MSB first) and an even parity bit over all 64.  Up to two bit errors per
codeword are corrected (the code's syndromes for every 1- and 2-bit error over
63 bits are distinct); a 2-error correction that leaves the parity odd is
rejected.  The CCSC carries the system identity (SYS, 15 bits) and the 16-bit
frame sync SYNC 0xC4D7 (inverted, SYNT 0x3B28, is accepted too, i.e. either
data polarity).

Address codewords decoded: GTC (go to channel: IDENT1 called party, IDENT2
calling party, 10-bit channel number, data flag) -> kind "grant"; ALH (Aloha)
-> kind "other" (rate-limited); BCAST system definitions 0 (announce this
control channel) -> "rfss_status" and 2 (adjacent site control channel) ->
"adjacent"; anything else -> "other" with its CAT/TYPE/FUNC.  Channel numbers
become frequencies through channel_plan: {chan: Hz} or {"base": Hz,
"spacing": Hz, "offset": first channel number} (freq = base + spacing *
(chan - offset)); without it voice_freq is None.

Talkgroups: decimal (PFIX << 13) | IDENT, talkgroup_str "PPP-IIII" (prefix-ident).

UNVERIFIED (from memory of the public MPT 1327 / MPT 1343 descriptions; not
checked against a recording): the CCSC layout (0 | SYS | CCS | SYNC), the
placement of the parity bit, the BCAST field layout and SYSDEF numbers, the
ALH parameter split and the FFSK tone/bit mapping; the generator polynomial
and the GTC layout (1 | PFIX 7 | IDENT1 13 | 1 | D | CHAN 10 | IDENT2 13 | N 2)
are as remembered from the standard.
"""
from __future__ import annotations

import numpy as np

from . import trunk_fsk as T

PROTOCOL = "mpt1327"
BAUD = 1200.0
DEVIATION = 1500.0
SYNC = 0xC4D7
SLOT_BITS = 128
DEFAULT_RATES = T.DEFAULT_RATES
CODE = T.CyclicCode(0xE815, 48, t=2)
ALLI = 8191

CAT_NAMES = {(0, 0): "Aloha", (0, 1): "Acknowledge", (0, 2): "Ahoy", (0, 3): "Broadcast"}
FUNC_ALH = (0, 0, 0)
FUNC_BCAST = (0, 3, 0)
SYSDEF_CC, SYSDEF_ADJ = 0, 2


# --------------------------------------------------------------------------
# Codewords
# --------------------------------------------------------------------------
def codeword(info48: int) -> int:
    """64-bit codeword: info, 15 check bits, even parity."""
    cw = CODE.encode(info48)
    return (cw << 1) | (bin(cw).count("1") & 1)


def decode_codeword(bits64) -> tuple[int | None, int]:
    w = T.int_of(np.asarray(bits64) > 0)
    info, nfix = CODE.decode(w >> 1)
    if info is None:
        return None, -1
    par = (bin(CODE.encode(info)).count("1") + (w & 1)) & 1
    if par and nfix >= 2:
        return None, -1
    return info, nfix + par


def ccsc_info(sys_code: int, ccs: int = 0) -> int:
    return ((sys_code & 0x7FFF) << 32) | ((ccs & 0xFFFF) << 16) | SYNC


def _bits(v, spec) -> int:
    out = 0
    for val, n in zip(v, spec):
        out = (out << n) | (int(val) & ((1 << n) - 1))
    return out


def acw_gtc(pfix, ident1, chan, ident2, data=False, n=0) -> int:
    return _bits((1, pfix, ident1, 1, data, chan, ident2, n), (1, 7, 13, 1, 1, 10, 13, 2))


def acw_aloha(pfix=0, ident1=0, chan4=0, wt=0, m=0, n=0) -> int:
    params = _bits((chan4, wt, 0, m, n), (4, 3, 2, 5, 4))
    return _bits((1, pfix, ident1, 0, 0, 0, 0, params), (1, 7, 13, 1, 3, 2, 3, 18))


def acw_bcast(sysdef, chan, pfix=0, ident1=0) -> int:
    params = _bits((sysdef, chan, 0), (5, 10, 3))
    return _bits((1, pfix, ident1, 0, 0, 3, 0, params), (1, 7, 13, 1, 3, 2, 3, 18))


def slot_bits(sys_code: int, acw: int, ccs: int = 0) -> np.ndarray:
    return np.concatenate([T.bits_of(codeword(ccsc_info(sys_code, ccs)), 64),
                           T.bits_of(codeword(acw), 64)]).astype(np.int8)


def ident_str(pfix: int, ident: int) -> str:
    return f"{pfix:03d}-{ident:04d}"


def parse_acw(info: int, sys_code=None, channel_plan=None) -> dict:
    """48-bit address codeword -> message dict."""
    M = T.message

    def f(start, n):
        return (info >> (48 - start - n)) & ((1 << n) - 1)

    def freq(ch):
        return channel_freq(ch, channel_plan)

    pfix, ident1 = f(1, 7), f(8, 13)
    if not f(0, 1):
        return M(PROTOCOL, "other", "Data codeword", system_id=sys_code)
    if f(21, 1):                                       # GTC
        data, chan, ident2, n = f(22, 1), f(23, 10), f(33, 13), f(46, 2)
        tg = (pfix << 13) | ident1
        common = dict(system_id=sys_code, pfix=pfix, ident1=ident1, ident2=ident2, called=ident_str(pfix, ident1),
                      calling=ident_str(pfix, ident2), channel=chan, voice_freq=freq(chan), n=n, data=bool(data))
        if data:
            return M(PROTOCOL, "other", "Go to channel (data)", subkind="data_gtc", **common)
        return M(PROTOCOL, "grant", "Go to channel", talkgroup=tg, talkgroup_str=ident_str(pfix, ident1),
                 source=(pfix << 13) | ident2, analog=True, all_call=ident1 == ALLI, **common)
    cat, typ, func, params = f(22, 3), f(25, 2), f(27, 3), f(30, 18)
    if (cat, typ, func) == FUNC_ALH:
        return M(PROTOCOL, "other", "Aloha", subkind="aloha", system_id=sys_code, pfix=pfix, ident1=ident1,
                 chan4=params >> 14, wt=(params >> 11) & 7, m=(params >> 4) & 31, n_slots=params & 15)
    if (cat, typ, func) == FUNC_BCAST:
        sysdef, chan = params >> 13, (params >> 3) & 0x3FF
        if sysdef == SYSDEF_CC:
            return M(PROTOCOL, "rfss_status", "Control channel announcement", system_id=sys_code, rfss=0,
                     site=0, channel=chan, control_freq=freq(chan), lra=0, service_class=0, sysdef=sysdef)
        if sysdef == SYSDEF_ADJ:
            return M(PROTOCOL, "adjacent", "Adjacent site control channel", system_id=sys_code, rfss=0,
                     site=0, channel=chan, control_freq=freq(chan), lra=0, service_class=0, sysdef=sysdef)
        return M(PROTOCOL, "other", f"Broadcast SYSDEF {sysdef}", system_id=sys_code, sysdef=sysdef)
    nm = CAT_NAMES.get((cat, typ), f"CAT {cat} TYPE {typ}")
    return M(PROTOCOL, "other", f"{nm} FUNC {func}", system_id=sys_code, cat=cat, type=typ, func=func,
             pfix=pfix, ident1=ident1, params=params)


def channel_freq(chan, plan) -> float | None:
    if chan is None or not plan:
        return None
    if "base" in plan and "spacing" in plan:
        return float(plan["base"]) + float(plan["spacing"]) * (int(chan) - int(plan.get("offset", 0)))
    v = plan.get(int(chan), plan.get(str(int(chan))))
    return float(v) if v else None


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class MptFramer(T.Framer):
    SYNC = format(SYNC, "016b")
    SYNC_AT = 32
    FRAME_BITS = SLOT_BITS
    MAX_SYNC_ERRORS = 1
    ALOHA_EVERY_S = 10.0
    BAUD = BAUD

    def __init__(self, ch, rx):
        super().__init__()
        self.ch = ch
        self.rx = rx
        self.sys_code = None
        self._aloha = (None, 0.0)
        self.counts.update(slots=0, aloha=0)

    def decode(self, fr):
        cc, n1 = decode_codeword(fr[0:64])
        if cc is None or (cc & 0xFFFF) != SYNC or cc >> 47:
            return False, "check"
        acw, n2 = decode_codeword(fr[64:128])
        if acw is None:
            return False, "check"
        if n1 or n2:
            self.counts["corrected"] += 1
        return True, ((cc >> 32) & 0x7FFF, (cc >> 16) & 0xFFFF, acw, n1 + n2)

    def on_frame(self, info, now: float) -> None:
        sys_code, ccs, acw, nfix = info
        self.counts["slots"] += 1
        self.sys_code = sys_code
        m = parse_acw(acw, sys_code, self.rx.channel_plan)
        if m.get("subkind") == "aloha":
            self.counts["aloha"] += 1
            key = tuple(m.get(k) for k in ("pfix", "ident1", "chan4", "wt", "m", "n_slots"))
            if key == self._aloha[0] and self.sig_t - self._aloha[1] < self.ALOHA_EVERY_S:
                return
            self._aloha = (key, self.sig_t)
        m.update(corrected=nfix, raw=f"{acw:012X}", ccs=ccs)
        self.ch.emit(m, now)


class MptReceiver(T.FskTrunkReceiver):
    """MPT 1327 control-channel receiver.  channel_plan: see channel_freq()."""

    PROTOCOL = PROTOCOL
    BAUD = BAUD
    DEMOD = "ffsk"
    CUTOFF = 6e3
    TARGET = 20e3
    FRAMES_PER_S = BAUD / SLOT_BITS

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True, channel_plan=None):
        self.channel_plan = dict(channel_plan) if channel_plan else None
        super().__init__(fs, channels, threaded)

    def make_framer(self, ch):
        return MptFramer(ch, self)


Mpt1327Receiver = MptReceiver


def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4):
    return T.plan_tuning(control_freqs, rates, dc_guard, edge, label="MPT1327")


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """0..1 confidence that the channel at offset_hz is an MPT 1327 control channel (~1 s of IQ)."""
    return MptReceiver.detect(iq, fs, offset_hz)


# --------------------------------------------------------------------------
# Test signals
# --------------------------------------------------------------------------
def mpt_modulate(acws, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, sys_code: int = 0x2A3C,
                 lead: int = 2, tail: int = 2, snr_db=None, rng=None, invert: bool = False, **kw) -> np.ndarray:
    """IQ test signal: one slot (CCSC + address codeword) per acw, Aloha slots around."""
    ws = [acw_aloha()] * lead + list(acws) + [acw_aloha()] * tail
    b = np.concatenate([slot_bits(sys_code, a) for a in ws])
    if invert:
        b = 1 - b
    return T.fsk_modulate(b, BAUD, DEVIATION, fs, offset_hz, amplitude, snr_db, rng, mode="ffsk", **kw)


SIM_SYSTEM = {"sys_code": 0x2A3C}
SIM_PLAN = {"base": 165.0e6, "spacing": 12.5e3, "offset": 1}          # made up


def example_acws(k: int = 0) -> list:
    calls = [(20, 1201, 7, 1301), (20, 1202, 8, 1302), (21, 2001, 9, 1303), (20, 1203, 10, 1304)]
    p, i1, ch, i2 = calls[k % len(calls)]
    p2, j1, ch2, j2 = calls[(k + 1) % len(calls)]
    return [acw_bcast(SYSDEF_CC, 1), acw_gtc(p, i1, ch, i2), acw_bcast(SYSDEF_ADJ, 41), acw_gtc(p2, j1, ch2, j2)]


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.85 s of control channel at 0 Hz offset for the simulator."""
    return mpt_modulate(example_acws(k), fs, 0.0, amplitude=1.0, sys_code=SIM_SYSTEM["sys_code"],
                        rng=np.random.default_rng(abs(int(k))))
