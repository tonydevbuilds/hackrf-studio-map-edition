"""EDACS control channel (9600 baud) receiver, standard and Networked (Extended
Addressing), HackRF IQ in, decoded control messages out.  Receive only.

What it does and does not do
----------------------------
* Decodes the control channel only: group voice channel assignments (group as
  AFS agency-fleet-subfleet and as a decimal, caller's 14-bit unit ID, LCN ->
  voice frequency from a user-supplied LCN list), site / adjacent sites and
  logins, with the emergency, digital (ProVoice / AEGIS) and encrypted flags.
* Voice is not decoded.  Encrypted calls are only flagged; nothing here ever
  tries to decrypt anything.

Signal chain: trunk_fsk (channelizer, FM discriminator, integrate-and-dump,
timing recovery) -> frames of 288 bits: 48-bit sync 0x555557125555, then two
40-bit messages, each sent three times with the middle copy inverted
(m1, ~m1, m1, m2, ~m2, m2).  The three copies are combined soft (majority),
then each 40-bit word is checked and corrected (up to 2 bit errors) as a
BCH(40,28) code: 28 data bits + 12 check bits, generator m1(x)*m3(x) of the
(63,51) binary BCH code (x^6+x+1 times x^6+x^4+x^2+x+1).

Message fields used here (28-bit words, MSB first):
  standard:  m1 = command(8) lcn(5) status(4) group/id(11);  m2 = command(8) lcn(5) enc(1) unit(14)
             0xEE group voice (status: 8 emergency, 4 digital, 2 update), 0xEC unit-to-unit,
             0xFC site (id = site, m2 unit = system), 0xFA adjacent site, 0xF8 login, 0xFD idle
  networked: m1 = mt1(5) lcn(5) flags(4) unit(14);  m2 = mt1(5) lcn(5) 0(7) group(11)
             mt1 0x02 analog / 0x03 digital group voice (flags: 8 emergency, 4 encrypted,
             2 update), 0x04 unit-to-unit, 0x07 login, 0x1F extended: m1 = 0x1F mt2(4) lcn(5)
             site(8) 0(6), m2 = 0x1F mt2(4) 0(3) system(16); mt2 0 site, 1 adjacent, 8 idle.

UNVERIFIED (from memory of public write-ups, e.g. the EDACS-FM / Unitrunker
notes; not checked against a recording): the sync value, the BCH generator, the
inverted middle copy, every command / MT code and field position above, the
status-bit meanings and the 4/4/3 AFS split (configurable).  They are
self-consistent and round-trip with edacs_modulate.
"""
from __future__ import annotations

import numpy as np

from . import trunk_fsk as T

PROTOCOL = "edacs"
BAUD = 9600.0
DEVIATION = 3000.0
SYNC = 0x555557125555
FRAME_BITS = 48 + 6 * 40
DEFAULT_RATES = T.DEFAULT_RATES
AFS_BITS = (4, 4, 3)

BCH = T.CyclicCode(T.poly_mul(0b1000011, 0b1010111), 28, t=2)

CMD_GROUP, CMD_UNIT, CMD_SITE, CMD_ADJ, CMD_LOGIN, CMD_IDLE = 0xEE, 0xEC, 0xFC, 0xFA, 0xF8, 0xFD
MT_ANALOG, MT_DIGITAL, MT_UNIT, MT_LOGIN, MT_EXT = 0x02, 0x03, 0x04, 0x07, 0x1F
MT2_SITE, MT2_ADJ, MT2_IDLE = 0x0, 0x1, 0x8


# --------------------------------------------------------------------------
# Coding
# --------------------------------------------------------------------------
def word_bits(data28: int) -> np.ndarray:
    return T.bits_of(BCH.encode(data28), 40)


def frame_bits(m1: int, m2: int) -> np.ndarray:
    a, b = word_bits(m1), word_bits(m2)
    return np.concatenate([T.bits_of(SYNC, 48), a, 1 - a, a, b, 1 - b, b]).astype(np.int8)


def decode_word(soft120) -> tuple[int | None, int]:
    """Three soft copies (middle inverted) -> (28-bit data or None, bit errors corrected)."""
    s = np.asarray(soft120, np.float64)
    comb = s[0:40] - s[40:80] + s[80:120]
    data, nfix = BCH.decode(T.int_of(comb > 0))
    return data, nfix


def afs_str(group: int, afs_bits=AFS_BITS) -> str:
    """11-bit group -> "AA-FFS" (agency-fleet-subfleet)."""
    a_b, f_b, s_b = afs_bits
    s = group & ((1 << s_b) - 1)
    f = (group >> s_b) & ((1 << f_b) - 1)
    a = (group >> (s_b + f_b)) & ((1 << a_b) - 1)
    return f"{a:02d}-{f:02d}{s}"


def afs_value(text: str, afs_bits=AFS_BITS) -> int:
    """"02-123" -> 11-bit group."""
    a_b, f_b, s_b = afs_bits
    a, fs = text.split("-")
    return (int(a) << (f_b + s_b)) | (int(fs[:-1]) << s_b) | int(fs[-1])


def _f(v: int, start: int, n: int) -> int:
    """n bits from bit `start` (0 = MSB) of a 28-bit word."""
    return (v >> (28 - start - n)) & ((1 << n) - 1)


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------
def parse(m1: int, m2: int, mode: str = "standard", lcns=None, afs_bits=AFS_BITS) -> dict | None:
    """Two 28-bit words -> message dict (None for idle)."""
    M = T.message

    def vf(lcn):
        if lcns and 1 <= lcn <= len(lcns) and lcns[lcn - 1]:
            return float(lcns[lcn - 1])
        return None

    def grp(g):
        return {"talkgroup": g, "talkgroup_str": afs_str(g, afs_bits), "afs": afs_str(g, afs_bits)}

    if mode == "networked":
        mt = _f(m1, 0, 5)
        if mt in (MT_ANALOG, MT_DIGITAL):
            lcn, flags, unit = _f(m1, 5, 5), _f(m1, 10, 4), _f(m1, 14, 14)
            g = _f(m2, 17, 11)
            digital = mt == MT_DIGITAL
            return M(PROTOCOL, "grant_update" if flags & 2 else "grant",
                     "Group voice" + (" (digital)" if digital else ""), source=unit, channel=lcn, lcn=lcn,
                     voice_freq=vf(lcn), analog=not digital, digital=digital, encrypted=bool(flags & 4),
                     emergency=bool(flags & 8), **grp(g))
        if mt == MT_UNIT:
            lcn = _f(m1, 5, 5)
            return M(PROTOCOL, "other", "Unit-to-unit call", subkind="private", source=_f(m1, 14, 14),
                     unit=_f(m2, 14, 14), channel=lcn, lcn=lcn, voice_freq=vf(lcn))
        if mt == MT_LOGIN:
            g = _f(m2, 17, 11)
            return M(PROTOCOL, "affiliation", "Login", unit=_f(m1, 14, 14), source=_f(m1, 14, 14),
                     result="accepted", **grp(g))
        if mt == MT_EXT:
            mt2, lcn, site, sysid = _f(m1, 5, 4), _f(m1, 9, 5), _f(m1, 14, 8), _f(m2, 12, 16)
            if mt2 == MT2_IDLE:
                return None
            if mt2 == MT2_SITE:
                return M(PROTOCOL, "rfss_status", "Site", system_id=sysid, rfss=0, site=site, channel=lcn,
                         lcn=lcn, control_freq=vf(lcn), lra=0, service_class=0)
            if mt2 == MT2_ADJ:
                return M(PROTOCOL, "adjacent", "Adjacent site", system_id=sysid, rfss=0, site=site,
                         channel=lcn, lcn=lcn, control_freq=vf(lcn), lra=0, service_class=0)
            return M(PROTOCOL, "other", f"Extended MT2 0x{mt2:X}", mt1=mt, mt2=mt2)
        return M(PROTOCOL, "other", f"MT1 0x{mt:02X}", mt1=mt)
    cmd = _f(m1, 0, 8)
    lcn, status, gid = _f(m1, 8, 5), _f(m1, 13, 4), _f(m1, 17, 11)
    enc, unit = _f(m2, 13, 1), _f(m2, 14, 14)
    if cmd == CMD_IDLE:
        return None
    if cmd == CMD_GROUP:
        digital = bool(status & 4)
        return M(PROTOCOL, "grant_update" if status & 2 else "grant",
                 "Group voice" + (" (digital)" if digital else ""), source=unit, channel=lcn, lcn=lcn,
                 voice_freq=vf(lcn), analog=not digital, digital=digital, encrypted=bool(enc),
                 emergency=bool(status & 8), **grp(gid))
    if cmd == CMD_UNIT:
        return M(PROTOCOL, "other", "Unit-to-unit call", subkind="private", unit=unit, channel=lcn, lcn=lcn,
                 voice_freq=vf(lcn))
    if cmd in (CMD_SITE, CMD_ADJ):
        return M(PROTOCOL, "rfss_status" if cmd == CMD_SITE else "adjacent",
                 "Site" if cmd == CMD_SITE else "Adjacent site", system_id=unit, rfss=0, site=gid & 0xFF,
                 channel=lcn, lcn=lcn, control_freq=vf(lcn), lra=0, service_class=0)
    if cmd == CMD_LOGIN:
        return M(PROTOCOL, "affiliation", "Login", unit=unit, source=unit, result="accepted", **grp(gid))
    return M(PROTOCOL, "other", f"Command 0x{cmd:02X}", command=cmd)


def _w(*fields) -> int:
    v, n = 0, 0
    for val, bits in fields:
        v = (v << bits) | (int(val) & ((1 << bits) - 1))
        n += bits
    assert n == 28, n
    return v


def msg_group_voice(group, unit, lcn, digital=False, encrypted=False, emergency=False, update=False,
                    mode="standard") -> tuple[int, int]:
    if mode == "networked":
        flags = (8 if emergency else 0) | (4 if encrypted else 0) | (2 if update else 0)
        mt = MT_DIGITAL if digital else MT_ANALOG
        return _w((mt, 5), (lcn, 5), (flags, 4), (unit, 14)), _w((mt, 5), (lcn, 5), (0, 7), (group, 11))
    st = (8 if emergency else 0) | (4 if digital else 0) | (2 if update else 0)
    return (_w((CMD_GROUP, 8), (lcn, 5), (st, 4), (group, 11)),
            _w((CMD_GROUP, 8), (lcn, 5), (1 if encrypted else 0, 1), (unit, 14)))


def msg_site(site, lcn, system_id=0, adjacent=False, mode="standard") -> tuple[int, int]:
    if mode == "networked":
        mt2 = MT2_ADJ if adjacent else MT2_SITE
        return _w((MT_EXT, 5), (mt2, 4), (lcn, 5), (site, 8), (0, 6)), _w((MT_EXT, 5), (mt2, 4), (0, 3),
                                                                           (system_id, 16))
    cmd = CMD_ADJ if adjacent else CMD_SITE
    return _w((cmd, 8), (lcn, 5), (0, 4), (site, 11)), _w((cmd, 8), (lcn, 5), (0, 1), (system_id, 14))


def msg_login(unit, group, mode="standard") -> tuple[int, int]:
    if mode == "networked":
        return _w((MT_LOGIN, 5), (0, 9), (unit, 14)), _w((MT_LOGIN, 5), (0, 12), (group, 11))
    return _w((CMD_LOGIN, 8), (0, 9), (group, 11)), _w((CMD_LOGIN, 8), (0, 6), (unit, 14))


def msg_idle(mode="standard") -> tuple[int, int]:
    if mode == "networked":
        return _w((MT_EXT, 5), (MT2_IDLE, 4), (0, 19)), _w((MT_EXT, 5), (MT2_IDLE, 4), (0, 19))
    return _w((CMD_IDLE, 8), (0, 20)), _w((CMD_IDLE, 8), (0, 20))


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class EdacsFramer(T.Framer):
    SYNC = format(SYNC, "048b")
    SYNC_AT = 0
    FRAME_BITS = FRAME_BITS
    MAX_SYNC_ERRORS = 4

    def __init__(self, ch, rx):
        super().__init__()
        self.ch = ch
        self.rx = rx
        self.counts.update(idle=0)

    def decode(self, fr):
        m1, n1 = decode_word(fr[48:168])
        m2, n2 = decode_word(fr[168:288])
        if m1 is None or m2 is None:
            return False, "check"
        if n1 or n2:
            self.counts["corrected"] += 1
        return True, (m1, m2, n1 + n2)

    def on_frame(self, info, now: float) -> None:
        m1, m2, nfix = info
        m = parse(m1, m2, self.rx.mode, self.rx.lcns, self.rx.afs_bits)
        if m is None:
            self.counts["idle"] += 1
            return
        m.update(corrected=nfix, raw=f"{m1:07X} {m2:07X}", mode=self.rx.mode)
        self.ch.emit(m, now)


class EdacsReceiver(T.FskTrunkReceiver):
    """EDACS control-channel receiver.  mode: "standard" | "networked";
    lcns: downlink Hz of LCN 1, 2, ... (the site's channel list, in LCN order);
    afs_bits: (agency, fleet, subfleet) bit split of the 11-bit group."""

    PROTOCOL = PROTOCOL
    BAUD = BAUD
    CUTOFF = 10e3
    TARGET = 40e3
    FRAMES_PER_S = BAUD / FRAME_BITS

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True, mode: str = "standard",
                 lcns=None, afs_bits=AFS_BITS):
        if mode not in ("standard", "networked"):
            raise ValueError(f"unknown EDACS mode {mode!r}")
        if sum(afs_bits) != 11:
            raise ValueError("AFS bits must add up to 11")
        self.mode = mode
        self.lcns = list(lcns) if lcns else []
        self.afs_bits = tuple(afs_bits)
        super().__init__(fs, channels, threaded)

    def make_framer(self, ch):
        return EdacsFramer(ch, self)


def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4):
    return T.plan_tuning(control_freqs, rates, dc_guard, edge, label="EDACS")


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """0..1 confidence that the channel at offset_hz is an EDACS control channel (~1 s of IQ)."""
    return EdacsReceiver.detect(iq, fs, offset_hz)


# --------------------------------------------------------------------------
# Test signals
# --------------------------------------------------------------------------
def edacs_modulate(msgs, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, lead: int = 3, tail: int = 3,
                   snr_db=None, rng=None, invert: bool = False, mode: str = "standard", **kw) -> np.ndarray:
    """IQ test signal: (m1, m2) pairs back to back with idle frames around."""
    fr = [msg_idle(mode)] * lead + list(msgs) + [msg_idle(mode)] * tail
    b = np.concatenate([frame_bits(a, c) for a, c in fr])
    if invert:
        b = 1 - b
    return T.fsk_modulate(b, BAUD, DEVIATION, fs, offset_hz, amplitude, snr_db, rng, noise_bw=25e3, **kw)


SIM_LCNS = [866.0125e6 + 0.5e6 * i for i in range(20)]           # made up
SIM_SYSTEM = {"site": 12, "system_id": 0x2A5, "control_lcn": 1}


def example_msgs(k: int = 0, mode: str = "standard") -> list:
    s = SIM_SYSTEM
    calls = [(afs_value("02-123"), 1201, 3, False, False), (afs_value("02-124"), 1202, 4, False, False),
             (afs_value("05-061"), 3301, 5, True, True), (afs_value("01-011"), 1203, 6, False, False)]
    g, u, lcn, dig, enc = calls[k % len(calls)]
    g2, u2, lcn2, dig2, enc2 = calls[(k + 1) % len(calls)]
    return [msg_site(s["site"], s["control_lcn"], s["system_id"], mode=mode),
            msg_group_voice(g, u, lcn, dig, enc, mode=mode),
            msg_group_voice(g, u, lcn, dig, enc, update=True, mode=mode),
            msg_site(13, 2, s["system_id"], adjacent=True, mode=mode),
            msg_group_voice(g2, u2, lcn2, dig2, enc2, mode=mode),
            msg_login(1250, g, mode=mode),
            msg_group_voice(g2, u2, lcn2, dig2, enc2, update=True, mode=mode)]


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.4 s of control channel at 0 Hz offset for the simulator."""
    return edacs_modulate(example_msgs(k) * 2, fs, 0.0, amplitude=1.0, rng=np.random.default_rng(abs(int(k))))
