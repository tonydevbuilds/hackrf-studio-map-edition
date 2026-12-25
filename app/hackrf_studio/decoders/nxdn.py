"""NXDN (NXDN TS 1-A) control-channel receiver, NXDN48 (4800 bit/s, 6.25 kHz) and NXDN96
(9600 bit/s, 12.5 kHz): HackRF IQ in, decoded CAC messages out.  Receive only; nothing here
ever decrypts anything.

What it does and does not do
----------------------------
* Outbound control channel (RCCH): the CAC of every frame (site and service information,
  adjacent sites, VCALL_ASSGN voice channel assignments, registrations, group registrations).
* Traffic channel frames (RTCH) carrying FACCH1 are also read, so pointing a channel at a voice
  channel reports the VCALL message (group/individual, source, destination) and its cipher type:
  any cipher type other than "none" is reported as encrypted, and that is all.
* Voice (AMBE+2) is not decoded.  SACCH superframes, long/short CAC (inbound), UDCH and
  multi-frame CAC messages are not parsed.
* A channel's "mode" may be "nxdn48", "nxdn96" or "auto" (default: both demodulators run;
  messages carry "mode").

Signal chain
------------
Channelizer and FM discriminator shared with DMR (decoders/dmr.py), RRC matched filter
(alpha 0.2) at 2400 or 4800 sym/s, frame sync on the 10-symbol FSW (0xCDF59) with a
least-squares level/offset/polarity fit, LICH (8 bits, one per symbol, parity), PN9
descrambling of the 348 payload bits, de-interleave, de-puncture, soft Viterbi (K=5,
G1 = 1+D^3+D^4, G2 = 1+D+D^2+D^4), CRC-16 (CAC) or CRC-12 (FACCH1).

Formats re-implemented from memory of NXDN TS 1-A and the open-source DSD-FME / SDRTrunk /
OP25 descriptions (nothing pasted); they round-trip with nxdn_modulate.  Not checked
against an over-the-air recording: see UNVERIFIED.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .dmr import (DIBIT_TO_SYM, Channelizer4FSK, ConvCode, Fsk4Demod, TrunkReceiverBase, bits_to_bytes,
                  bits_to_int, bytes_to_bits, crc_bits, depuncture, fm_discriminate,
                  fsk4_modulate, hex_to_dibits, int_to_bits, make_plan_tuning, periodic_score, puncture,
                  rrc_taps, soft_bits, sync_peaks)

UNVERIFIED = [
    "Deviation (NXDN48 +-1050/350 Hz, NXDN96 +-2400/800 Hz) and RRC alpha 0.2 in the test modulator",
    "LICH sent as one bit per symbol (sign), parity = XOR of the RF-channel-type and functional-channel-type bits",
    "PN9 scrambler (x^9+x^4+1, seed 0xE4) over the 348 bits after the LICH",
    "CAC: 155 info bits (SR 8 = structure 2 + RAN 6, message 144, 3 spare) + CRC-16 (0x1021, init 0xFFFF) "
    "+ 4 tail -> rate 1/2 -> punctured 350->300 (drop 2nd and 8th of every 14) -> 12x25 interleave",
    "FACCH1: 80 info + CRC-12 (0x80F, init 0xFFF) + 4 tail -> 192 -> punctured to 144 (drop 2nd of every 4) "
    "-> 9x16 interleave",
    "Message type codes (VCALL 0x01, VCALL_ASSGN 0x04, TX_REL 0x08, DCALL_ASSGN 0x0E, IDLE 0x10, SITE_INFO 0x18, "
    "SRV_INFO 0x19, CCH_INFO 0x1A, ADJ_SITE_INFO 0x1B, REG 0x20, GRP_REG 0x24) and their field layouts",
    "Location ID split by category (global 10/12, regional 14/8, local 17/5 bits of system/site)",
    "VCALL_ASSGN carries no cipher type: encryption is only known from VCALL on the traffic channel",
]

FSW = 0xCDF59
FSW_DIBITS = hex_to_dibits(FSW, 10)
FSW_SYMS = DIBIT_TO_SYM[FSW_DIBITS]
MODES = {"nxdn48": (2400.0, 350.0, 6.25e3), "nxdn96": (4800.0, 800.0, 12.5e3)}   # baud, Hz/unit, bandwidth

CONV = ConvCode([0x19, 0x17])
CAC_KEEP = np.array([i not in (1, 7) for i in range(14)])
FACCH1_KEEP = np.array([True, False, True, True])
CAC_PERM = np.arange(300).reshape(25, 12).T.ravel()         # sent bit k = coded bit CAC_PERM[k]
FACCH1_PERM = np.arange(144).reshape(16, 9).T.ravel()


def pn9(n: int, seed: int = 0xE4) -> np.ndarray:
    s = seed
    out = np.zeros(n, np.uint8)
    for i in range(n):
        out[i] = s & 1
        fb = (s ^ (s >> 4)) & 1
        s = (s >> 1) | (fb << 8)
    return out


SCRAMBLE = pn9(348)


# --------------------------------------------------------------------------
# LICH
# --------------------------------------------------------------------------
RF_TYPES = {0: "RCCH", 1: "RTCH", 2: "RDCH", 3: "RTCH (composite)"}


def lich_encode(rf: int, fct: int, option: int, outbound: bool = True) -> int:
    v = ((rf & 3) << 6) | ((fct & 3) << 4) | ((option & 3) << 2) | ((1 if outbound else 0) << 1)
    p = ((v >> 7) ^ (v >> 6) ^ (v >> 5) ^ (v >> 4)) & 1
    return v | p


def lich_decode(v: int) -> dict | None:
    p = ((v >> 7) ^ (v >> 6) ^ (v >> 5) ^ (v >> 4)) & 1
    if p != (v & 1):
        return None
    return {"rf": (v >> 6) & 3, "fct": (v >> 4) & 3, "option": (v >> 2) & 3, "outbound": bool(v & 2)}


# --------------------------------------------------------------------------
# Channel coding
# --------------------------------------------------------------------------
def cac_encode(msg18: bytes, ran: int = 1, structure: int = 0) -> np.ndarray:
    sr = ((structure & 3) << 6) | (ran & 0x3F)
    info = np.concatenate([int_to_bits(sr, 8), bytes_to_bits(bytes(msg18).ljust(18, b"\0")[:18]), np.zeros(3, np.uint8)])
    crc = crc_bits(info, 0x1021, 16, 0xFFFF)
    u = np.concatenate([info, int_to_bits(crc, 16), np.zeros(4, np.uint8)])          # 175
    coded = puncture(CONV.encode(u), CAC_KEEP)                                       # 300
    return coded[CAC_PERM]


def cac_decode(soft300) -> tuple[int, bytes, bool, int]:
    """-> (SR octet, 18-byte message, CRC ok, coded bits corrected)."""
    coded = np.zeros(300)
    coded[CAC_PERM] = np.asarray(soft300, np.float64)
    mother = depuncture(coded, CAC_KEEP, 350)
    u = CONV.decode(mother)
    info = u[:155]
    ok = crc_bits(info, 0x1021, 16, 0xFFFF) == bits_to_int(u[155:171])
    return bits_to_int(info[:8]), bits_to_bytes(info[8:152]), ok, CONV.errors(mother, u) if ok else 0


def facch1_encode(msg10: bytes) -> np.ndarray:
    info = bytes_to_bits(bytes(msg10).ljust(10, b"\0")[:10])
    crc = crc_bits(info, 0x80F, 12, 0xFFF)
    u = np.concatenate([info, int_to_bits(crc, 12), np.zeros(4, np.uint8)])          # 96
    coded = puncture(CONV.encode(u), FACCH1_KEEP)                                    # 144
    return coded[FACCH1_PERM]


def facch1_decode(soft144) -> tuple[bytes, bool, int]:
    coded = np.zeros(144)
    coded[FACCH1_PERM] = np.asarray(soft144, np.float64)
    mother = depuncture(coded, FACCH1_KEEP, 192)
    u = CONV.decode(mother)
    ok = crc_bits(u[:80], 0x80F, 12, 0xFFF) == bits_to_int(u[80:92])
    return bits_to_bytes(u[:80]), ok, CONV.errors(mother, u) if ok else 0


# --------------------------------------------------------------------------
# Layer 3 messages
# --------------------------------------------------------------------------
MSG_NAMES = {0x01: "VCALL", 0x03: "VCALL_IV", 0x04: "VCALL_ASSGN", 0x05: "VCALL_ASSGN_DUP", 0x08: "TX_REL",
             0x0E: "DCALL_ASSGN", 0x10: "IDLE", 0x11: "DISC", 0x18: "SITE_INFO", 0x19: "SRV_INFO",
             0x1A: "CCH_INFO", 0x1B: "ADJ_SITE_INFO", 0x1C: "FAIL_STAT", 0x20: "REG", 0x22: "REG_C",
             0x24: "GRP_REG"}
CALL_TYPES = {0: "broadcast", 1: "group", 2: "unspecified", 4: "individual", 6: "interconnect", 7: "speed dial"}
CIPHER_TYPES = {0: "none", 1: "scrambler", 2: "DES", 3: "AES"}
LOC_CATEGORY = {0: ("global", 10, 12), 1: ("regional", 14, 8), 2: ("local", 17, 5), 3: ("reserved", 10, 12)}


def location_encode(category: int, system: int, site: int) -> int:
    _, sb, tb = LOC_CATEGORY[category & 3]
    return ((category & 3) << 22) | ((system & ((1 << sb) - 1)) << tb) | (site & ((1 << tb) - 1))


def location_decode(v: int) -> dict:
    cat = (v >> 22) & 3
    name, sb, tb = LOC_CATEGORY[cat]
    return {"location_id": v, "category": name, "system_id": (v >> tb) & ((1 << sb) - 1), "site": v & ((1 << tb) - 1)}


def parse_message(msg: bytes) -> dict:
    b = bytes(msg)
    mt = b[0] & 0x3F
    d: dict = {"message_type": mt, "name": MSG_NAMES.get(mt, f"Message 0x{mt:02X}"), "kind": "other"}

    def u16(i):
        return int.from_bytes(b[i:i + 2], "big")

    def u24(i):
        return int.from_bytes(b[i:i + 3], "big")

    if mt in (0x01, 0x03, 0x04, 0x05, 0x08):
        ct = b[1] >> 5
        d.update(call_type=CALL_TYPES.get(ct, str(ct)), call_option=b[1] & 0x1F, source=u16(2), target=u16(4))
        if ct == 1:
            d["talkgroup"] = d["target"]
        if mt in (0x01, 0x03):
            cip = b[6] >> 6
            d.update(cipher_type=CIPHER_TYPES[cip], key_id=b[6] & 0x3F, encrypted=cip != 0,
                     kind="grant" if ct == 1 else "other")
        elif mt in (0x04, 0x05):
            d.update(timer=b[6] >> 2, channel=((b[6] & 3) << 8) | b[7], encrypted=None,
                     kind="grant" if ct == 1 else "other")
        else:
            d.update(kind="call_end" if ct == 1 else "other")
    elif mt == 0x18:
        d.update(location_decode(u24(1)))
        d.update(kind="rfss_status", channel_structure=u16(4), service_info=u16(6), restriction_info=u24(8),
                 channel_access_info=u24(11), version=b[14])
    elif mt == 0x19:
        d.update(location_decode(u24(1)))
        d.update(kind="net_status", service_info=u16(4), restriction_info=u24(6))
    elif mt == 0x1A:
        d.update(location_decode(u24(1)))
        d.update(channel=((b[4] & 3) << 8) | b[5])
    elif mt == 0x1B:
        sites = []
        for i in range(3):
            v = int.from_bytes(b[1 + 5 * i:6 + 5 * i], "big")
            loc = v >> 16
            if loc:
                e = location_decode(loc)
                e.update(option=(v >> 10) & 0x3F, channel=v & 0x3FF)
                sites.append(e)
        d.update(sites=sites)
    elif mt in (0x20, 0x22):
        d.update(location_decode(u24(1)))
        d.update(kind="registration", unit=u16(4), talkgroup=u16(6), cause=b[8])
    elif mt == 0x24:
        d.update(kind="affiliation", option=b[1], unit=u16(2), talkgroup=u16(4), cause=b[6])
    return d


def _msg(mt: int, body: bytes, n: int = 18) -> bytes:
    return (bytes([mt & 0x3F]) + bytes(body)).ljust(n, b"\0")[:n]


def msg_vcall_assgn(talkgroup: int, source: int, channel: int, call_type: int = 1, option: int = 0, timer: int = 10):
    return _msg(0x04, bytes([(call_type << 5) | (option & 0x1F)]) + source.to_bytes(2, "big")
                + talkgroup.to_bytes(2, "big") + bytes([((timer & 0x3F) << 2) | ((channel >> 8) & 3), channel & 0xFF]))


def msg_site_info(category: int, system: int, site: int, service: int = 0xB000, version: int = 1):
    return _msg(0x18, location_encode(category, system, site).to_bytes(3, "big") + (0x0101).to_bytes(2, "big")
                + service.to_bytes(2, "big") + bytes(3) + bytes(3) + bytes([version]))


def msg_srv_info(category: int, system: int, site: int, service: int = 0xB000):
    return _msg(0x19, location_encode(category, system, site).to_bytes(3, "big") + service.to_bytes(2, "big") + bytes(3))


def msg_adj_site(sites):
    body = b""
    for cat, sysid, site, ch in list(sites)[:3]:
        body += ((location_encode(cat, sysid, site) << 16) | (ch & 0x3FF)).to_bytes(5, "big")
    return _msg(0x1B, body)


def msg_grp_reg(unit: int, talkgroup: int, cause: int = 0):
    return _msg(0x24, bytes([0]) + unit.to_bytes(2, "big") + talkgroup.to_bytes(2, "big") + bytes([cause]))


def msg_idle():
    return _msg(0x10, b"")


def msg_vcall(talkgroup: int, source: int, cipher: int = 0, key_id: int = 0, call_type: int = 1):
    return _msg(0x01, bytes([call_type << 5]) + source.to_bytes(2, "big") + talkgroup.to_bytes(2, "big")
                + bytes([((cipher & 3) << 6) | (key_id & 0x3F)]), 10)


def msg_tx_rel(talkgroup: int, source: int, call_type: int = 1):
    return _msg(0x08, bytes([call_type << 5]) + source.to_bytes(2, "big") + talkgroup.to_bytes(2, "big"), 10)


# --------------------------------------------------------------------------
# Frames and modulation (test signals)
# --------------------------------------------------------------------------
def build_frame(item, ran: int = 1, rng=None) -> np.ndarray:
    """192 dibits.  item: {"type": "cac", "msg": 18 bytes} or {"type": "facch", "msg": 10 bytes} (bytes alone = CAC)."""
    rng = rng if rng is not None else np.random.default_rng()
    if not isinstance(item, dict):
        item = {"type": "cac", "msg": bytes(item)}
    if item.get("type", "cac") == "cac":
        lich = lich_encode(0, 0, 0, True)
        pay = np.concatenate([cac_encode(item["msg"], item.get("ran", ran)), np.zeros(48, np.uint8)])
    else:
        lich = lich_encode(1, 0, 3, True)
        f = facch1_encode(item["msg"])
        pay = np.concatenate([rng.integers(0, 2, 60).astype(np.uint8), f, f])
    pay = pay ^ SCRAMBLE
    lich_d = int_to_bits(lich, 8).astype(np.int64) << 1
    pd = pay.reshape(-1, 2)
    return np.concatenate([FSW_DIBITS, lich_d, pd[:, 0] * 2 + pd[:, 1]])


def nxdn_modulate(items, fs: float, offset_hz: float = 0.0, mode: str = "nxdn96", amplitude: float = 0.5,
                  ran: int = 1, lead_frames: int = 2, tail_frames: int = 2, baud_error: float = 0.0,
                  snr_db: float | None = None, rng=None) -> np.ndarray:
    """NXDN outbound test signal (complex64 at fs, carrier at offset_hz): idle CAC frames, then one
    frame per item, then idle frames.  snr_db is measured in the mode's channel bandwidth."""
    rng = rng if rng is not None else np.random.default_rng()
    baud, dev, bw = MODES[mode]
    seq = [msg_idle()] * lead_frames + list(items) + [msg_idle()] * tail_frames
    d = np.concatenate([build_frame(it, ran, rng) for it in seq])
    return fsk4_modulate(d, baud, dev, fs, offset_hz, amplitude, 0.2, snr_db, bw, baud_error, rng)


SIM_SYSTEM = {"ran": 9, "category": 0, "system_id": 0x2A5, "site": 3}


def example_items(k: int = 0) -> list:
    s = SIM_SYSTEM
    calls = [(301, 5001, 21), (302, 5002, 22), (401, 5003, 23), (303, 5004, 24)]
    tg, src, ch = calls[k % len(calls)]
    tg2, src2, ch2 = calls[(k + 1) % len(calls)]
    return [msg_site_info(s["category"], s["system_id"], s["site"]),
            msg_vcall_assgn(tg, src, ch),
            msg_srv_info(s["category"], s["system_id"], s["site"]),
            msg_adj_site([(s["category"], s["system_id"], 4, 30), (s["category"], s["system_id"], 5, 31)]),
            msg_grp_reg(src2, tg2),
            msg_vcall_assgn(tg2, src2, ch2)]


def sim_burst(fs: float, k: int, mode: str = "nxdn96") -> np.ndarray:
    """~0.4 s (NXDN96) of control channel at 0 Hz offset for the simulator."""
    return nxdn_modulate(example_items(k), fs, 0.0, mode, amplitude=1.0, ran=SIM_SYSTEM["ran"],
                         rng=np.random.default_rng(abs(int(k))))


plan_tuning = make_plan_tuning("NXDN")


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class _NXDNDemod(Fsk4Demod):
    ALPHA = 0.2
    SYNC_SYMS = FSW_SYMS
    THRESHOLD = 0.86
    LOOKBACK = 0
    LOOKAHEAD = 194
    PROTOCOL = "nxdn"
    TRY_WITHOUT_LICH_SNR = 16.0
    MIN_FIT_SNR = 6.0                     # dB, least-squares fit of the 10 sync symbols

    def __init__(self, fs, cfg, row, mode: str):
        self.mode = mode
        self.BAUD, dev, _bw = MODES[mode]
        self.DEV_RANGE = (0.55 * dev, 1.8 * dev)
        super().__init__(fs, cfg, row)
        self.counts.update(lich_errors=0, cac=0, facch=0, idle=0)
        self.ran = None
        self.site = None

    def _on_sync(self, n: int, now: float) -> int:
        t0, a, b, snr = self._fit(n)
        if not (self.DEV_RANGE[0] < abs(a) < self.DEV_RANGE[1]) or snr < self.MIN_FIT_SNR:
            return n + 1
        v = self._sample(t0, np.arange(10, 192))
        if v is None:
            return n
        s = (v - b) / a
        lich = lich_decode(bits_to_int((s[:8] < 0).astype(np.uint8)))
        if lich is None:
            self.counts["lich_errors"] += 1
            if snr < self.TRY_WITHOUT_LICH_SNR:
                return n + 1
            # a clean sync with a LICH that fails the parity: try it as an outbound CAC anyway and
            # let the CRC decide (in case the LICH parity rule differs on air)
            lich = {"rf": 0, "fct": 0, "option": 0, "outbound": True, "unverified": True}
        if not lich.get("unverified"):
            self.counts["frames"] += 1
        sb = soft_bits(s[8:182])
        sb = np.where(SCRAMBLE == 1, -sb, sb)
        level = self._level(t0, 192)
        meta = {"rf_channel": RF_TYPES[lich["rf"]], "mode": self.mode}
        if lich["rf"] == 0 and lich["outbound"]:
            sr, msg, ok, nfix = cac_decode(sb[:300])
            if ok and lich.get("unverified"):
                self.counts["frames"] += 1
            elif not ok and lich.get("unverified"):
                return n + 1
            if ok:
                self.counts["cac"] += 1
                self.counts["corrected"] += nfix > 0
                self._handle(msg, now, level, snr, dict(meta, ran=sr & 0x3F, channel_type="CAC", corrected=nfix))
            else:
                self.counts["crc_errors"] += 1
                return n + 1                 # maybe a false sync: keep looking just after it
        elif lich["rf"] in (1, 3) and lich["option"] == 3:
            for h, seg in enumerate((sb[60:204], sb[204:348])):
                msg, ok, nfix = facch1_decode(seg)
                if ok:
                    self.counts["facch"] += 1
                    self.counts["corrected"] += nfix > 0
                    self._handle(msg, now, level, snr, dict(meta, channel_type="FACCH1", voice_freq=self.freq,
                                                            corrected=nfix))
                    break
            else:
                self.counts["crc_errors"] += 1
                return n + 1
        return int(t0 + 190 * self.sps)

    def _handle(self, msg: bytes, now, level, snr, meta) -> None:
        m = parse_message(msg)
        if m["message_type"] == 0x10:
            self.counts["idle"] += 1
            if meta.get("ran") is not None:
                self.ran = meta["ran"]
            return
        if meta.get("ran") is not None:
            self.ran = meta["ran"]
        if m["kind"] == "rfss_status":
            self.site = (m["system_id"], m["site"])
        base = dict(meta, raw=bytes(msg).hex())
        if m["message_type"] == 0x1B:
            for e in m.get("sites", []):
                self._emit(dict(base, kind="adjacent", name="ADJ_SITE_INFO", message_type=0x1B, **e), now, level, snr)
            return
        m.update(base)
        if m["message_type"] in (0x04, 0x05):
            m["voice_freq"] = self.chan_map.get(m["channel"])
        self._emit(m, now, level, snr)

    def status(self, now):
        d = super().status(now)
        d.update(mode=self.mode, ran=self.ran, site=self.site)
        return d


class NXDNReceiver(TrunkReceiverBase):
    """NXDN outbound control channel (and FACCH1 on traffic channels) for one or more channels.

    channels: [{"freq", "freq_offset", "label", optional "mode": "auto"|"nxdn48"|"nxdn96",
    optional "channel_map": {channel number: Hz}}].  Messages carry "protocol": "nxdn",
    "ran" (CAC) and "mode"."""

    PROTOCOL = "nxdn"
    CHANNELIZER = Channelizer4FSK
    TARGET = 20e3

    def _make_demods(self, fs_out, cfg, row):
        mode = str(cfg.get("mode", "auto")).lower()
        modes = ["nxdn48", "nxdn96"] if mode not in MODES else [mode]
        return [_NXDNDemod(fs_out, cfg, row, m) for m in modes]

    def stats(self) -> dict:
        st = super().stats()
        # with mode "auto" each channel has two demodulators: report the one that decodes
        merged = {}
        for d in st["channels"]:
            key = (d["freq"], d["freq_offset"], d["label"])
            if key not in merged or d["messages"] + d["frames"] > merged[key]["messages"] + merged[key]["frames"]:
                merged[key] = d
        st["channels"] = list(merged.values())
        return st


def detect(iq, fs: float, offset_hz: float = 0.0) -> float:
    """Cheap 0..1 confidence that the channel at offset_hz is NXDN (48 or 96), from ~1 s of IQ:
    frame syncs followed by a valid outbound LICH, recurring every 192 symbols."""
    x = np.asarray(iq, np.complex64)[:int(1.0 * fs)]
    chz = Channelizer4FSK(fs, [float(offset_hz)], target=20e3)
    z = chz.process(x)[0]
    fo = chz.fs_out
    if z.size < fo * 0.1:
        return 0.0
    d = fm_discriminate(z, fo)
    dur = z.size / fo
    best = 0.0
    for baud, _dev, _bw in MODES.values():
        sps = fo / baud
        g = rrc_taps(sps, 0.2, 8)
        f = signal.lfilter(g / g.sum(), [1.0], d)
        pk = sync_peaks(f, sps, FSW_SYMS, 0.86)
        good = []
        for p in pk:                                 # keep syncs followed by a valid outbound LICH
            t = p + np.arange(18) * sps
            if t[-1] >= f.size - 1:
                continue
            v = np.interp(t, np.arange(f.size), f)
            a, b = np.polyfit(FSW_SYMS, v[:10], 1)
            li = lich_decode(bits_to_int(((v[10:] - b) / a < 0).astype(np.uint8)))
            if li is not None and li["outbound"]:
                good.append(p)
        exp = 0.5 * dur * baud / 192
        # the LICH check sharpens the score; without it (in case the LICH layout differs on air)
        # periodic FSWs alone still reach 0.55
        best = max(best, periodic_score(good, 192 * sps, 1.5, exp, max_k=2),
                   0.55 * periodic_score(pk, 192 * sps, 1.5, exp, max_k=2))
    return best

