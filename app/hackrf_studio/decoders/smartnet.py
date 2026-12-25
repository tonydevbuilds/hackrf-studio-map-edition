"""Motorola Type II SmartNet / SmartZone control channel (3600 baud OSW stream)
receiver: HackRF IQ in, decoded outbound signalling words (OSWs) out.  Receive only.

What it does and does not do
----------------------------
* Decodes the control channel only: group voice grants and updates (talkgroup,
  source unit, channel -> voice frequency), system ID, site and adjacent sites,
  patches, affiliations, and the emergency / encrypted / digital (ASTRO) flags.
* Voice is not decoded.  Encrypted calls are flagged from the talkgroup status
  bits and nothing else; nothing here ever tries to decrypt anything.

Signal chain: trunk_fsk (channelizer, FM discriminator, integrate-and-dump,
timing recovery) -> 84-bit OSW frames: sync 0xAC (8 bits) + 76 coded bits,
block-interleaved 4 x 19, rate-1/2 systematic convolutional code (parity
p[i] = d[i] xor d[i-1]) decoded with a 2-state soft Viterbi -> 38 bits:
address (16, xor 0x33C7), group flag (1, inverted), command (10, xor 0x32A),
CRC-10 (gr-smartnet-style accumulator: init 0x393, op 0x36E, poly 0x225), pad.

Band plans (command -> downlink Hz): "800_standard", "800_splinter", "900", or a
dict {"base": Hz, "spacing": Hz, "offset": first channel command, "high": last
channel command} for VHF/UHF/OBT systems: freq = base + spacing * (cmd - offset).

UNVERIFIED (written from memory of public write-ups: gr-smartnet, OP25
tk_smartnet, Unitrunker notes; not checked against a recording): the exact
CRC-10 accumulator constants, the convolutional parity taps, the interleave
direction, the XOR masks, the dual-OSW command numbers other than 0x308 / 0x321
(system ID 0x30B, affiliation 0x310, patch 0x340, adjacent 0x360-0x39F, site
0x3C0), the talkgroup status-bit meanings and the 800/900 MHz channel tables
beyond the main 851.0125 + 25 kHz * n / 935.0125 + 12.5 kHz * n ranges.
They are self-consistent and round-trip with smartnet_modulate.
"""
from __future__ import annotations

import numpy as np

from . import trunk_fsk as T

PROTOCOL = "smartnet"
BAUD = 3600.0
DEVIATION = 2500.0
SYNC = 0xAC
OSW_BITS = 84
ADDR_XOR = 0x33C7
CMD_XOR = 0x32A
DEFAULT_RATES = T.DEFAULT_RATES

CMD_IDLE = 0x2F8
CMD_DUAL_ANALOG = 0x308           # first word of a two-OSW message (analog grant, system info...)
CMD_DUAL_DIGITAL = 0x321          # first word of a digital (ASTRO) grant
CMD_SYSID = 0x30B
CMD_AFFIL = 0x310
CMD_PATCH = 0x340
CMD_ADJ_LO, CMD_ADJ_HI = 0x360, 0x39F
CMD_SITE = 0x3C0
RESERVED = {CMD_IDLE, CMD_DUAL_ANALOG, CMD_DUAL_DIGITAL, CMD_SYSID, CMD_AFFIL, CMD_PATCH, CMD_SITE} | \
    set(range(CMD_ADJ_LO, CMD_ADJ_HI + 1))

STATUS_NAMES = {0: "normal", 1: "status 1", 2: "emergency", 3: "patch", 4: "emergency patch",
                5: "emergency multi-select", 6: "status 6", 7: "multi-select"}


# --------------------------------------------------------------------------
# Coding
# --------------------------------------------------------------------------
def _crc_ops() -> list[int]:
    ops, op = [], 0x36E
    for _ in range(27):
        op = (op >> 1) ^ 0x225 if op & 1 else op >> 1
        ops.append(op)
    return ops


_OPS = _crc_ops()


def crc10(bits27) -> int:
    acc = 0x393
    for b, op in zip(np.asarray(bits27).ravel(), _OPS):
        if b:
            acc ^= op
    return acc & 0x3FF


def osw_data_bits(addr: int, group: int, cmd: int) -> np.ndarray:
    """38 data bits as sent (masks applied), CRC and pad bit included."""
    d = np.concatenate([T.bits_of((addr ^ ADDR_XOR) & 0xFFFF, 16), [int(group) ^ 1],
                        T.bits_of((cmd ^ CMD_XOR) & 0x3FF, 10)]).astype(np.int8)
    return np.concatenate([d, T.bits_of(crc10(d), 10), [0]]).astype(np.int8)


def conv_encode(d) -> np.ndarray:
    d = np.asarray(d, np.int8)
    prev = np.concatenate([[0], d[:-1]])
    return np.stack([d, d ^ prev], axis=1).ravel()


# transmitted bit k + 19*l carries coded bit 4*k + l
INTERLEAVE = np.array([4 * (j % 19) + j // 19 for j in range(76)], np.int64)


def osw_bits(addr: int, group: int, cmd: int) -> np.ndarray:
    """84 bits on air: sync, interleaved coded data."""
    c = conv_encode(osw_data_bits(addr, group, cmd))
    return np.concatenate([T.bits_of(SYNC, 8), c[INTERLEAVE]]).astype(np.int8)


def viterbi(soft) -> np.ndarray:
    """76 soft coded bits (nominal +-1, + = bit 1), natural order -> 38 data bits."""
    r = np.asarray(soft, np.float64).reshape(38, 2)
    pm = np.array([0.0, 1e9])                      # state = previous data bit
    back = np.zeros((38, 2), np.int64)
    for i in range(38):
        rd, rp = r[i]
        # candidate (from state s, input d) -> new state d; cost = -(soft agreement)
        c = np.empty((2, 2))
        for s in (0, 1):
            for d in (0, 1):
                p = d ^ s
                c[s, d] = pm[s] - (rd if d else -rd) - (rp if p else -rp)
        back[i] = np.argmin(c, axis=0)
        pm = c[back[i], [0, 1]]
    st = int(np.argmin(pm))
    out = np.zeros(38, np.int8)
    for i in range(37, -1, -1):
        out[i] = st
        st = back[i, st]
    return out


def decode_osw(soft76) -> tuple[tuple[int, int, int] | None, int]:
    """76 received soft bits (after the sync, interleaved) -> ((addr, group, cmd) or None, errors fixed)."""
    s = np.asarray(soft76, np.float64)
    nat = np.empty(76)
    nat[INTERLEAVE] = s
    d = viterbi(nat)
    if crc10(d[:27]) != T.int_of(d[27:37]):
        return None, -1
    nfix = int(np.count_nonzero((nat > 0).astype(np.int8) != conv_encode(d)))
    addr = T.int_of(d[:16]) ^ ADDR_XOR
    group = int(d[16]) ^ 1
    cmd = T.int_of(d[17:27]) ^ CMD_XOR
    return (addr, group, cmd), nfix


# --------------------------------------------------------------------------
# Band plans
# --------------------------------------------------------------------------
BANDPLANS = ("800_standard", "800_splinter", "900")


def channel_freq(cmd: int, bandplan="800_standard") -> float | None:
    """Channel command -> downlink Hz, None if the command is not a channel in this plan."""
    c = int(cmd)
    if isinstance(bandplan, dict):
        off = int(bandplan.get("offset", 0))
        high = int(bandplan.get("high", 0x2F7))
        if off <= c <= high and c not in RESERVED:
            return float(bandplan["base"]) + float(bandplan["spacing"]) * (c - off)
        return None
    if bandplan == "800_standard":
        if 0 <= c <= 0x2CF:
            return 851.0125e6 + 25e3 * c
        if 0x2D0 <= c <= 0x2F7:
            return 866.0000e6 + 25e3 * (c - 0x2D0)
        if 0x32F <= c <= 0x33F:
            return 867.0000e6 + 25e3 * (c - 0x32F)
        if c == 0x3BE:
            return 868.9750e6
        if 0x3C1 <= c <= 0x3FE:
            return 867.4250e6 + 25e3 * (c - 0x3C1)
        return None
    if bandplan == "800_splinter":
        if 0 <= c <= 0x257:
            return 851.0000e6 + 25e3 * c
        if 0x258 <= c <= 0x2CF:
            return 866.0125e6 + 25e3 * (c - 0x258)
        return None
    if bandplan == "900":
        if 0 <= c <= 0x1DE:
            return 935.0125e6 + 12.5e3 * c
        return None
    raise ValueError(f"unknown band plan {bandplan!r}")


def is_channel(cmd: int, bandplan) -> bool:
    return int(cmd) not in RESERVED and channel_freq(cmd, bandplan) is not None


def tg_fields(addr: int) -> dict:
    """Type II group address -> talkgroup (status bits cleared) and the status flags."""
    st = addr & 0xF
    base = st & 7
    tg = addr & 0xFFF0
    return {"talkgroup": tg, "talkgroup_str": str(tg), "talkgroup_hex": f"{tg:04X}", "status": st,
            "status_name": STATUS_NAMES[base] + (" (encrypted)" if st & 8 else ""),
            "encrypted": bool(st & 8), "emergency": base in (2, 4, 5), "patch": base in (3, 4)}


# --------------------------------------------------------------------------
# OSW -> messages
# --------------------------------------------------------------------------
def parse_osws(prefix, osw, bandplan="800_standard") -> tuple[list[dict], bool]:
    """prefix: the held first word of a two-OSW message (or None), osw: (addr, group, cmd).
    Returns (messages, whether `osw` itself must be held as the next prefix)."""
    a, g, c = osw
    M = T.message
    out = []
    if prefix is not None:
        pa, pg, pc = prefix
        fr = channel_freq(c, bandplan) if is_channel(c, bandplan) else None
        if fr is not None and g:
            d = tg_fields(a)
            digital = pc == CMD_DUAL_DIGITAL
            out.append(M(PROTOCOL, "grant", "Group voice grant" + (" (digital)" if digital else ""),
                         source=pa, channel=c, voice_freq=fr, analog=not digital, digital=digital, **d))
            return out, False
        if fr is not None and not g:
            out.append(M(PROTOCOL, "other", "Unit-to-unit call", subkind="private", source=pa, unit=a, channel=c,
                         voice_freq=fr, analog=pc != CMD_DUAL_DIGITAL))
            return out, False
        if pc == CMD_DUAL_ANALOG:
            if c == CMD_SITE:
                out.append(M(PROTOCOL, "rfss_status", "Site status", system_id=pa, rfss=0, site=(a >> 10) + 1,
                             channel=a & 0x3FF, voice_freq=None, control_freq=channel_freq(a & 0x3FF, bandplan),
                             lra=0, service_class=0))
                return out, False
            if CMD_ADJ_LO <= c <= CMD_ADJ_HI:
                out.append(M(PROTOCOL, "adjacent", "Adjacent site", system_id=pa, rfss=0,
                             site=c - CMD_ADJ_LO + 1, channel=a & 0x3FF,
                             control_freq=channel_freq(a & 0x3FF, bandplan), lra=0, service_class=0))
                return out, False
            if c == CMD_AFFIL:
                d = tg_fields(a)
                out.append(M(PROTOCOL, "affiliation", "Group affiliation", unit=pa, source=pa, result="accepted",
                             talkgroup=d["talkgroup"], talkgroup_str=d["talkgroup_str"]))
                return out, False
            if c == CMD_PATCH:
                d = tg_fields(a)
                out.append(M(PROTOCOL, "other", "Patch", subkind="patch", patch_group=pa & 0xFFF0,
                             talkgroup=d["talkgroup"], talkgroup_str=d["talkgroup_str"]))
                return out, False
        out.append(M(PROTOCOL, "other", f"OSW 0x{pc:03X} (unpaired)", address=pa, command=pc))
    if c in (CMD_DUAL_ANALOG, CMD_DUAL_DIGITAL):
        return out, True
    if c == CMD_IDLE:
        return out, False
    if is_channel(c, bandplan):
        fr = channel_freq(c, bandplan)
        if g:
            d = tg_fields(a)
            out.append(M(PROTOCOL, "grant_update", "Group voice grant update", channel=c, voice_freq=fr,
                         analog=not d["encrypted"], **d))
        else:
            out.append(M(PROTOCOL, "other", "Unit-to-unit call update", subkind="private", unit=a, channel=c,
                         voice_freq=fr))
        return out, False
    if c == CMD_SYSID:
        out.append(M(PROTOCOL, "net_status", "System ID", system_id=a, wacn=None, lra=0, service_class=0))
        return out, False
    out.append(M(PROTOCOL, "other", f"OSW 0x{c:03X}", address=a, command=c, group=bool(g)))
    return out, False


class SmartNetFramer(T.Framer):
    SYNC = format(SYNC, "08b")
    SYNC_AT = 0
    FRAME_BITS = OSW_BITS
    MAX_SYNC_ERRORS = 0

    def __init__(self, ch, bandplan):
        super().__init__()
        self.ch = ch
        self.bandplan = bandplan
        self.prefix = None
        self.counts.update(idle=0, osws=0)

    def reset(self) -> None:
        super().reset()
        self.prefix = None

    def decode(self, fr):
        osw, nfix = decode_osw(fr[8:84])
        if osw is None:
            return False, "check"
        if nfix:
            self.counts["corrected"] += 1
        return True, (osw, nfix)

    def on_frame(self, info, now: float) -> None:
        osw, nfix = info
        self.counts["osws"] += 1
        if osw[2] == CMD_IDLE:
            self.counts["idle"] += 1
        msgs, hold = parse_osws(self.prefix, osw, self.bandplan)
        self.prefix = osw if hold else None
        for m in msgs:
            m.update(corrected=nfix, raw=f"{osw[0]:04X} {osw[1]} {osw[2]:03X}")
            self.ch.emit(m, now)


class SmartNetReceiver(T.FskTrunkReceiver):
    """SmartNet / SmartZone control-channel receiver.
    channels: [{"freq", "freq_offset", "label"}]; bandplan: see channel_freq()."""

    PROTOCOL = PROTOCOL
    BAUD = BAUD
    CUTOFF = 7.5e3
    TARGET = 20e3
    FRAMES_PER_S = BAUD / OSW_BITS

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True, bandplan="800_standard"):
        channel_freq(0, bandplan)            # validates
        self.bandplan = bandplan
        super().__init__(fs, channels, threaded)

    def make_framer(self, ch):
        return SmartNetFramer(ch, self.bandplan)


def plan_tuning(control_freqs, rates=DEFAULT_RATES, dc_guard: float = 150e3, edge: float = 0.4):
    return T.plan_tuning(control_freqs, rates, dc_guard, edge, label="SmartNet")


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """0..1 confidence that the channel at offset_hz is a SmartNet control channel (~1 s of IQ)."""
    return SmartNetReceiver.detect(iq, fs, offset_hz)


# --------------------------------------------------------------------------
# Test signals
# --------------------------------------------------------------------------
def osw_group_grant(talkgroup, source, cmd, status=0, digital=False) -> list:
    return [(source, 1, CMD_DUAL_DIGITAL if digital else CMD_DUAL_ANALOG), ((talkgroup & 0xFFF0) | status, 1, cmd)]


def osw_grant_update(talkgroup, cmd, status=0) -> list:
    return [((talkgroup & 0xFFF0) | status, 1, cmd)]


def osw_system_id(sysid) -> list:
    return [(sysid, 1, CMD_SYSID)]


def osw_site(sysid, site, control_cmd) -> list:
    return [(sysid, 1, CMD_DUAL_ANALOG), (((site - 1) << 10) | control_cmd, 1, CMD_SITE)]


def osw_adjacent(sysid, site, control_cmd) -> list:
    return [(sysid, 1, CMD_DUAL_ANALOG), (control_cmd, 1, CMD_ADJ_LO + site - 1)]


def osw_affiliation(unit, talkgroup) -> list:
    return [(unit, 1, CMD_DUAL_ANALOG), (talkgroup & 0xFFF0, 1, CMD_AFFIL)]


def osw_patch(patch_group, member) -> list:
    return [(patch_group & 0xFFF0, 1, CMD_DUAL_ANALOG), ((member & 0xFFF0) | 3, 1, CMD_PATCH)]


def osw_idle(sysid=0) -> list:
    return [(sysid, 1, CMD_IDLE)]


def smartnet_bits(osws) -> np.ndarray:
    return np.concatenate([osw_bits(*o) for o in osws]) if len(osws) else np.zeros(0, np.int8)


def smartnet_modulate(osws, fs: float, offset_hz: float = 0.0, amplitude: float = 0.5, lead: int = 4,
                      tail: int = 4, snr_db=None, rng=None, invert: bool = False, **kw) -> np.ndarray:
    """IQ test signal: OSWs ((addr, group, cmd) tuples) back to back with idle OSWs around."""
    ws = osw_idle(SIM_SYSTEM["sysid"]) * lead + list(osws) + osw_idle(SIM_SYSTEM["sysid"]) * tail
    b = smartnet_bits(ws)
    if invert:
        b = 1 - b
    return T.fsk_modulate(b, BAUD, DEVIATION, fs, offset_hz, amplitude, snr_db, rng, **kw)


SIM_SYSTEM = {"sysid": 0x2B1C, "site": 3, "control_cmd": 0x1F2}     # made up


def example_osws(k: int = 0) -> list:
    s = SIM_SYSTEM
    calls = [(2096, 4101, 0x0A0, 0, False), (2128, 4102, 0x0C8, 0, False), (3056, 4103, 0x0F0, 8, True),
             (2160, 4104, 0x118, 2, False)]
    tg, src, ch, st, dig = calls[k % len(calls)]
    tg2, src2, ch2, st2, dig2 = calls[(k + 1) % len(calls)]
    return (osw_system_id(s["sysid"]) + osw_site(s["sysid"], s["site"], s["control_cmd"])
            + osw_group_grant(tg, src, ch, st, dig) + osw_grant_update(tg, ch, st)
            + osw_adjacent(s["sysid"], 4, 0x1F6) + osw_group_grant(tg2, src2, ch2, st2, dig2)
            + osw_grant_update(tg2, ch2, st2) + osw_affiliation(4199, 2096))


def sim_burst(fs: float, k: int) -> np.ndarray:
    """~0.4 s of control channel at 0 Hz offset for the simulator."""
    return smartnet_modulate(example_osws(k), fs, 0.0, amplitude=1.0, rng=np.random.default_rng(abs(int(k))))
