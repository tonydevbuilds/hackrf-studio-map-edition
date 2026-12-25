"""Meteor LRPT data link: CADU framing, VCDU / M_PDU / CCSDS packets, MSU-MR images.

Frame structure (meteor_decode protocol/*.h, medet met_packet.pas, SatDump):

    CADU   = ASM 1A CF FC 1D + 1020 randomised bytes
    1020   = 892-byte VCDU + 128 RS check bytes (4 interleaved RS(255,223))
    VCDU   = primary header (6: version 01, spacecraft id, VCID, 24-bit counter, flags)
             + insert zone (2) + M_PDU header (2: 5 spare bits, 11-bit first header
             pointer, 0x7FF = no packet starts here) + 882 data bytes
    packet = CCSDS space packet: 6-byte header (APID 11 bits, 14-bit sequence count,
             length - 1), then an 8-byte time stamp (day 2, ms of day 4, us 2)
    image  = APID 64..69 (MSU-MR channels 1..6), MCU number (0, 14, .. 182),
             QT, DC/AC table ids, QFM 0xFFF0, QF, then the compressed 14 blocks
    APID 70 = telemetry; bytes 8..11 after the time stamp = onboard h, m, s, ms/4

The satellite sends the image in a 43-packet loop per 8-line strip: 14 packets
of each of three channels (ascending APID) and one APID 70 packet, all sharing
one sequence counter, which is what the image assembly below relies on.
"""
from __future__ import annotations

import numpy as np

from . import lrpt_fec as fec
from . import lrpt_jpeg as jpg

VCDU_LEN = 892
MPDU_DATA = 882
CADU_LEN = 1024
CADU_BITS = CADU_LEN * 8
IMAGE_APIDS = (64, 65, 66, 67, 68, 69)
WIDTH = 1568
LOOP = 43                      # packets per strip loop (3 x 14 + 1)
SCID = 0x9D                    # spacecraft id used by the test modulator (not checked by receivers)
VCID_IMAGE = 5                 # MSU-MR virtual channel (SatDump module_meteor_msumr_lrpt)
VCID_FILL = 63
FHP_NONE = 0x7FF
IDLE_APID = 2047
SEQ_MOD = 16384


# --------------------------------------------------------------------------
# Transmit side (test modulator)
# --------------------------------------------------------------------------
def _packet(apid: int, seq: int, data: bytes) -> bytes:
    hdr = bytes([0x08 | ((apid >> 8) & 0x07), apid & 0xFF,
                 0xC0 | ((seq >> 8) & 0x3F), seq & 0xFF,
                 ((len(data) - 1) >> 8) & 0xFF, (len(data) - 1) & 0xFF])
    return hdr + data


def _stamp(day: int, ms: int) -> bytes:
    return bytes([(day >> 8) & 0xFF, day & 0xFF,
                  (ms >> 24) & 0xFF, (ms >> 16) & 0xFF, (ms >> 8) & 0xFF, ms & 0xFF, 0, 0])


def image_packets(channels: dict[int, np.ndarray], quality: int = 80, seq0: int = 0,
                  start_ms: int = 12 * 3600 * 1000, day: int = 0, strip_ms: int = 1232) -> list[bytes]:
    """MSU-MR image -> CCSDS packets in the satellite's 43-packet loop order."""
    apids = sorted(int(a) for a in channels)
    imgs = {}
    lines = 0
    for a in apids:
        im = np.asarray(channels[a], np.uint8)
        if im.ndim != 2 or im.shape[1] != WIDTH:
            raise ValueError(f"APID {a}: image must be (lines, {WIDTH}) uint8")
        imgs[a] = im
        lines = max(lines, im.shape[0])
    nstrip = -(-lines // 8)
    for a in apids:          # pad to whole strips by repeating the last line
        im = imgs[a]
        if im.shape[0] < nstrip * 8:
            pad = np.repeat(im[-1:] if im.shape[0] else np.zeros((1, WIDTH), np.uint8),
                            nstrip * 8 - im.shape[0], axis=0)
            imgs[a] = np.concatenate((im, pad))
    out = []
    seq = seq0
    qf = int(quality)
    for s in range(nstrip):
        ms = (start_ms + s * strip_ms) % 86_400_000
        stamp = _stamp(day, ms)
        for a in apids:
            strip = imgs[a][s * 8:(s + 1) * 8]
            for mcu in range(0, 196, 14):
                body = jpg.encode_strip(strip, mcu, qf)
                data = stamp + bytes([mcu, 0, 0, 0xFF, 0xF0, qf]) + body
                out.append(_packet(a, seq % SEQ_MOD, data))
                seq += 1
        h, rem = divmod(ms // 1000, 3600)
        m, sec = divmod(rem, 60)
        tele = bytearray(114)
        tele[8:12] = bytes([h, m, sec, (ms % 1000) // 4])
        out.append(_packet(70, seq % SEQ_MOD, stamp + bytes(tele)))
        seq += 1
    return out


def _vcdu_header(vcid: int, counter: int, fhp: int) -> bytes:
    return bytes([0x40 | (SCID >> 2), ((SCID & 3) << 6) | (vcid & 0x3F),
                  (counter >> 16) & 0xFF, (counter >> 8) & 0xFF, counter & 0xFF, 0,
                  0, 0,
                  (fhp >> 8) & 0x07, fhp & 0xFF])


def packets_to_vcdus(packets: list[bytes], counter0: int = 0) -> list[bytes]:
    """Pack packets into 892-byte VCDUs (first header pointers, idle packet at the end)."""
    stream = bytearray()
    starts = []
    for p in packets:
        starts.append(len(stream))
        stream += p
    rem = (-len(stream)) % MPDU_DATA
    if rem and rem < 7:
        rem += MPDU_DATA
    if rem:
        starts.append(len(stream))
        stream += _packet(IDLE_APID, 0, bytes(rem - 6))
    out = []
    si = 0
    for i in range(len(stream) // MPDU_DATA):
        lo, hi = i * MPDU_DATA, (i + 1) * MPDU_DATA
        while si < len(starts) and starts[si] < lo:
            si += 1
        fhp = starts[si] - lo if si < len(starts) and starts[si] < hi else FHP_NONE
        out.append(_vcdu_header(VCID_IMAGE, (counter0 + i) & 0xFFFFFF, fhp) + bytes(stream[lo:hi]))
    return out


def fill_vcdu(counter: int, rng: np.random.Generator) -> bytes:
    return _vcdu_header(VCID_FILL, counter & 0xFFFFFF, 0x7FE) + rng.integers(0, 256, MPDU_DATA, np.uint8).tobytes()


def cadu_from_vcdu(vcdu: bytes) -> np.ndarray:
    """892-byte VCDU -> 1024-byte CADU (RS, randomiser, ASM)."""
    v = np.frombuffer(vcdu, np.uint8)
    coded = fec.rs_encode_frame(v) ^ fec.PN
    return np.concatenate((fec.ASM_BYTES, coded))


# --------------------------------------------------------------------------
# Receive side
# --------------------------------------------------------------------------
_ASM_PM = (1.0 - 2.0 * fec.ASM_BITS.astype(np.float32))


class Framer:
    """Decoded bits -> 1024-byte CADUs, by the 32-bit ASM (either polarity).

    With diff=True the bits are NRZ-M decoded first.  Once two ASMs line up the
    framer flywheels: frames keep being cut every 8192 bits while the ASM at the
    expected place has at most MAX_ERR_LOCKED bit errors (3 misses -> search).
    """

    MAX_ERR_SEARCH = 3
    MAX_ERR_LOCKED = 10

    def __init__(self, diff: bool):
        self.diff = diff
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, np.uint8)
        self.prev = 0
        self.locked = False
        self.inv = False
        self.misses = 0
        self.synced = 0          # CADUs cut at a matching ASM

    def push(self, bits: np.ndarray) -> list[np.ndarray]:
        b = np.asarray(bits, np.uint8)
        if b.size == 0:
            return []
        if self.diff:
            d = fec.nrzm_decode(b, self.prev)
            self.prev = int(b[-1])
            b = d
        buf = np.concatenate((self.buf, b))
        out = []
        pos = 0
        while True:
            if not self.locked:
                if buf.size - pos < 32:
                    break
                seg = 1.0 - 2.0 * buf[pos:].astype(np.float32)
                c = np.correlate(seg, _ASM_PM, mode="valid")
                hits = np.nonzero(np.abs(c) >= 32 - 2 * self.MAX_ERR_SEARCH)[0]
                lock_at = None
                wait_at = None
                for h in hits.tolist():
                    nxt = h + CADU_BITS
                    if abs(c[h]) >= 30 and pos + h + CADU_BITS <= buf.size:
                        lock_at = h                  # (almost) clean ASM: take it
                        break
                    if nxt >= c.size:
                        wait_at = h                  # can't check the next ASM yet
                        break
                    if abs(c[nxt]) >= 32 - 2 * self.MAX_ERR_LOCKED and np.sign(c[nxt]) == np.sign(c[h]):
                        lock_at = h
                        break
                if lock_at is not None:
                    self.inv = bool(c[lock_at] < 0)
                    pos += lock_at
                    self.locked = True
                    self.misses = 0
                    continue
                if wait_at is not None:
                    pos += wait_at
                else:
                    pos = max(pos, buf.size - 31)
                break
            if buf.size - pos < CADU_BITS:
                break
            fr = buf[pos:pos + CADU_BITS]
            if self.inv:
                fr = fr ^ 1
            err = int(np.count_nonzero(fr[:32] != fec.ASM_BITS))
            if err <= self.MAX_ERR_LOCKED:
                self.misses = 0
                self.synced += 1
                out.append(np.packbits(fr))
            else:
                self.misses += 1
                if self.misses >= 3:
                    self.locked = False
                    pos += 1
                    continue
                out.append(np.packbits(fr))          # flywheel: RS decides
            pos += CADU_BITS
        self.buf = buf[pos:].copy()
        return out


def decode_cadu(cadu: np.ndarray) -> tuple[np.ndarray | None, int]:
    """1024-byte CADU -> (892-byte VCDU or None, corrected symbols)."""
    data = np.asarray(cadu, np.uint8)[4:] ^ fec.PN
    fixed, n = fec.rs_decode_frame(data)
    if n < 0:
        return None, -1
    return fixed[:VCDU_LEN], n


class _VcState:
    __slots__ = ("buf", "sync", "counter")

    def __init__(self):
        self.buf = bytearray()
        self.sync = False
        self.counter = None


class PacketAssembler:
    """VCDUs -> complete CCSDS packets (bytes), resyncing on first-header pointers.

    Each virtual channel has its own packet stream and frame counter (MSU-MR
    is VCID 5, which is all SatDump reads; others are kept apart rather than
    dropped, in case a satellite uses another one).
    """

    MAX_PACKET = 8192

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.vc: dict[int, _VcState] = {}

    def push(self, vcdu: np.ndarray) -> list[bytes]:
        v = bytes(vcdu)
        if (v[0] >> 6) != 1:
            return []
        vcid = v[1] & 0x3F
        if vcid == VCID_FILL or vcid == 0:
            return []
        st = self.vc.get(vcid)
        if st is None:
            if len(self.vc) >= 8:                 # junk would not get this far, but stay bounded
                self.vc.clear()
            st = self.vc[vcid] = _VcState()
        counter = (v[2] << 16) | (v[3] << 8) | v[4]
        fhp = ((v[8] & 0x07) << 8) | v[9]
        data = v[10:10 + MPDU_DATA]
        if st.counter is not None and counter != (st.counter + 1) & 0xFFFFFF:
            st.sync = False                       # lost VCDUs: drop the partial packet
        st.counter = counter
        out: list[bytes] = []
        if st.sync:
            if fhp == FHP_NONE:
                st.buf += data
                return self._drain(st, out)
            st.buf += data[:fhp]
            self._drain(st, out)
            if st.buf:                            # boundary disagrees with the pointer
                st.buf = bytearray()
            st.buf += data[fhp:]
            return self._drain(st, out)
        if fhp == FHP_NONE or fhp >= MPDU_DATA:
            return out
        st.sync = True
        st.buf = bytearray(data[fhp:])
        return self._drain(st, out)

    def _drain(self, st: _VcState, out: list[bytes]) -> list[bytes]:
        b = st.buf
        pos = 0
        while len(b) - pos >= 6:
            ln = ((b[pos + 4] << 8) | b[pos + 5]) + 7
            if ln > self.MAX_PACKET:
                st.sync = False
                b = bytearray()
                pos = 0
                break
            if len(b) - pos < ln:
                break
            out.append(bytes(b[pos:pos + ln]))
            pos += ln
        st.buf = bytearray(b[pos:])
        return out


class ImageStore:
    """Decoded MSU-MR strips, placed by the 43-packet loop and the sequence counter.

    The image spans at most MAX_LOOPS strips (12800 lines, ~26 minutes; a pass
    is shorter); if packets ever spread further, only the latest are shown.
    """

    MAX_LOOPS = 1600

    def __init__(self):
        self.strips: dict[int, dict[int, np.ndarray]] = {}    # apid -> loop start S0 -> (8, 1568)
        self.seq_last = None
        self.seq_unwrapped = 0
        self.tele_ms = None          # APID 70 onboard clock
        self.image_ms = None         # image packet time stamps (ms of day)
        self.packets = 0
        self.bad_packets = 0
        self.version = 0

    def _unwrap(self, seq: int) -> int:
        if self.seq_last is None:
            self.seq_unwrapped = seq
        else:
            d = (seq - self.seq_last) % SEQ_MOD
            if d > SEQ_MOD // 2:
                d -= SEQ_MOD
            self.seq_unwrapped += d
        self.seq_last = seq
        return self.seq_unwrapped

    def add_packet(self, pkt: bytes) -> None:
        if len(pkt) < 6 + 8:
            return
        apid = ((pkt[0] & 0x07) << 8) | pkt[1]
        seq = ((pkt[2] & 0x3F) << 8) | pkt[3]
        body = pkt[6:]
        ms = (body[2] << 24) | (body[3] << 16) | (body[4] << 8) | body[5]
        if apid == 70:
            if len(body) >= 8 + 12:
                h, m, s, q = body[16], body[17], body[18], body[19]
                if h < 24 and m < 60 and s < 60:
                    self._unwrap(seq)
                    self.tele_ms = ((h * 60 + m) * 60 + s) * 1000 + q * 4
            return
        if apid not in IMAGE_APIDS or len(body) < 14 + 1:
            return
        mcu, qt, dcac, qfm, qf = body[8], body[9], body[10], (body[11] << 8) | body[12], body[13]
        if mcu % 14 or mcu > 182 or qt != 0 or dcac != 0 or qfm != 0xFFF0 or qf == 0:
            self.bad_packets += 1
            return
        pix, n = jpg.decode_strip(body[14:], qf)
        if n == 0:
            self.bad_packets += 1
            return
        # only packets that look right move the sequence tracking
        S = self._unwrap(seq)
        if ms < 86_400_000:
            self.image_ms = ms
        start = S - mcu // 14                       # sequence number of this channel's MCU 0 packet
        st = self.strips.setdefault(apid, {})
        arr = st.get(start)
        if arr is None:
            arr = st[start] = np.zeros((8, WIDTH), np.uint8)
            if len(st) > self.MAX_LOOPS:            # bounded memory: forget the oldest strip
                del st[min(st)]
        arr[:, mcu * 8:mcu * 8 + n * 8] = pix[:, :n * 8]
        self.packets += 1
        self.version += 1

    def onboard_ms(self) -> int | None:
        return self.tele_ms if self.tele_ms is not None else self.image_ms

    def _layout(self):
        """(loop phase L0, first loop index, number of loops) over all channels."""
        if not self.strips:
            return None
        lowest = min(a for a in self.strips if self.strips[a])
        l0 = min(self.strips[lowest]) % LOOP
        ks = [(s - l0) // LOOP for st in self.strips.values() for s in st]
        k1 = max(ks)
        k0 = max(min(ks), k1 - self.MAX_LOOPS + 1)
        return l0, k0, k1 - k0 + 1

    def lines(self) -> int:
        lay = self._layout()
        return 0 if lay is None else lay[2] * 8

    def channels(self) -> dict[int, np.ndarray]:
        lay = self._layout()
        if lay is None:
            return {}
        l0, kmin, nk = lay
        out = {}
        for a, st in sorted(self.strips.items()):
            img = np.zeros((nk * 8, WIDTH), np.uint8)
            for s, arr in st.items():
                k = (s - l0) // LOOP - kmin
                if 0 <= k < nk:
                    img[k * 8:(k + 1) * 8] = arr
            out[a] = img
        return out
