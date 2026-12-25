"""Bluetooth Low Energy legacy advertising receiver (LE 1M PHY) for raw HackRF IQ.

Drones broadcast FAA / ASTM F3411 Remote ID in BLE advertising packets on the
three primary advertising channels (37, 38, 39). This module finds and checks
those packets in the IQ stream; remoteid.py decodes their AdvData.

Over the air (Bluetooth Core spec Vol 6 Part B, sections 2.1 and 3):
    preamble 0xAA | access address 0x8E89BED6 | PDU header (2) | payload | CRC (3)
GFSK, BT = 0.5, modulation index 0.45-0.55, 1 Msym/s, a 1 is a positive frequency
deviation, every byte is sent least significant bit first. The CRC-24 covers the
PDU and is sent most significant bit (register position 23) first. PDU and CRC
are whitened with the 7-bit LFSR x^7 + x^4 + 1 seeded from the channel index.

Receiver chain, per call of ``process``:
  1. one FFT channelizer (overlap-save) mixes every advertising channel in the
     tuned band to 0 Hz, low-passes it, removes the HackRF DC term and decimates
     to ~4 samples per symbol;
  2. a cheap energy gate skips everything that is only noise;
  3. where there is energy: FM discriminator, phase change over one symbol
     (an integrate-and-dump of the frequency), hard bits against a local mean
     (carrier offset), access address search at every sample phase;
  4. per candidate: carrier offset and ISI fitted on the known preamble and
     access address, bits sliced, PDU length read, dewhitened, CRC checked. If
     the CRC fails, up to 3 of the 10 least reliable bits may be flipped when
     that makes the CRC check (soft-decision "Chase" repair; the CRC syndrome
     says which flips can work, so it costs microseconds). Only packets whose
     CRC checks are reported.
Each channel keeps a tail of samples so packets straddling blocks are decoded.

The modulator (``modulate_adv``) exists only for the self-tests and the app's
simulator: the app never sends these.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy import fft as sfft
from scipy import signal, special

ADV_CHANNELS = {37: 2402e6, 38: 2426e6, 39: 2480e6}

# PDU types on the primary advertising channels
ADV_IND = 0
ADV_DIRECT_IND = 1
ADV_NONCONN_IND = 2
SCAN_REQ = 3
SCAN_RSP = 4
CONNECT_IND = 5
ADV_SCAN_IND = 6
ADV_EXT_IND = 7
PDU_NAMES = {0: "ADV_IND", 1: "ADV_DIRECT_IND", 2: "ADV_NONCONN_IND", 3: "SCAN_REQ",
             4: "SCAN_RSP", 5: "CONNECT_IND", 6: "ADV_SCAN_IND", 7: "ADV_EXT_IND"}

ACCESS_ADDRESS = 0x8E89BED6
CRC_INIT_ADV = 0x555555
PREAMBLE = 0xAA                 # 01010101 in air order, because the AA's LSB is 0
SYMBOL_RATE = 1e6
BT = 0.5
MOD_INDEX = 0.5
EDGE_HZ = 1.2e6                 # a channel must sit this far inside the sampled band
MAX_PAYLOAD = 37                # legacy advertising: AdvA (6) + AdvData (0..31)
MAX_ADV_DATA = 31

# ---- receiver tuning --------------------------------------------------------------------
_CUTOFF_HZ = 0.72e6             # channel low-pass (one-sided), covers +-150 kHz offset
_GATE_DB = 7.0                  # energy gate: this far above the 2nd-percentile chunk power
_FLOOR_RISE_DB_S = 10.0         # how fast the noise-floor estimate may rise (dB per second)
_MATCH_BITS = 36                # preamble bits 4..7 + the 32 access-address bits
_MAX_ERRS = 4                   # hard-bit mismatches allowed in the first AA search
_MIN_RHO = 0.55                 # soft correlation needed to try decoding a candidate
_TRIES = 3                      # sample phases tried per candidate cluster
_PKT_BITS = 8 + 32 + 16 + 8 * MAX_PAYLOAD + 24


# ---- bits, whitening, CRC ---------------------------------------------------------------
def _bits(data: bytes) -> np.ndarray:
    """Bytes -> bits in air order (LSB of each byte first)."""
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little")


def _pack(bits) -> bytes:
    return np.packbits(np.asarray(bits, np.uint8), bitorder="little").tobytes()


_WHITE: dict[int, np.ndarray] = {}


def _white_seq(channel: int) -> np.ndarray:
    """One period (127 bits) of the whitening sequence for a channel index, in air order.

    Core spec Vol 6 Part B 3.2: position 0 of the 7-bit register is preset to 1 and
    positions 1..6 to the channel index (MSB in position 1). The output is position 6;
    it is fed back to position 0 and XORed into position 4 (x^7 + x^4 + 1).
    """
    seq = _WHITE.get(channel)
    if seq is None:
        if not 0 <= channel <= 63:
            raise ValueError(f"bad channel index {channel}")
        reg = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
        out = []
        for _ in range(127):
            o = reg[6]
            out.append(o)
            reg = [o, reg[0], reg[1], reg[2], reg[3] ^ o, reg[4], reg[5]]
        seq = _WHITE[channel] = np.array(out, np.uint8)
    return seq


def _white_bits(channel: int, n: int) -> np.ndarray:
    seq = _white_seq(channel)
    return np.tile(seq, -(-n // seq.size))[:n]


def whiten(data: bytes, channel: int) -> bytes:
    """Whiten (or dewhiten: it is its own inverse) PDU + CRC bytes sent on `channel`."""
    data = bytes(data)
    if not data:
        return b""
    w = _pack(_white_bits(channel, 8 * len(data)))
    return (np.frombuffer(data, np.uint8) ^ np.frombuffer(w, np.uint8)).tobytes()


def _crc_table() -> list[int]:
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0xDA6000 if c & 1 else c >> 1     # 0x00065B bit-reversed
        t.append(c)
    return t


_CRC_T = _crc_table()


def _rev24(v: int) -> int:
    return int(f"{v & 0xFFFFFF:024b}"[::-1], 2)


def crc24(data: bytes, init: int = CRC_INIT_ADV) -> int:
    """BLE link-layer CRC (x^24+x^10+x^9+x^6+x^4+x^3+x+1) of a PDU (header + payload).

    `init` is the spec's CRCInit (0x555555 on the advertising channels). The result
    is in air order: ``crc.to_bytes(3, "little")`` are the three bytes that follow
    the PDU, each sent LSB first like the PDU bytes (so register position 23 goes
    first, as the spec requires).
    """
    c = _rev24(init)
    t = _CRC_T
    for b in bytes(data):
        c = (c >> 8) ^ t[(c ^ b) & 0xFF]
    return c


# ---- addresses and PDUs ---------------------------------------------------------------------
def _addr_air(addr: str) -> bytes:
    """'C0:11:22:33:44:55' -> the 6 bytes in air order (least significant byte first)."""
    parts = addr.replace("-", ":").split(":")
    if len(parts) != 6:
        raise ValueError(f"bad Bluetooth address {addr!r}")
    return bytes(int(p, 16) for p in parts)[::-1]


def _addr_str(air: bytes) -> str:
    return ":".join(f"{b:02X}" for b in air[::-1])


def build_adv_pdu(adv_addr: str, adv_data: bytes, pdu_type: int = ADV_NONCONN_IND,
                  tx_add: int = 1, rx_add: int = 0, ch_sel: int = 0) -> bytes:
    """Header + AdvA + AdvData of a legacy advertising PDU (no CRC, not whitened)."""
    adv_data = bytes(adv_data)
    if len(adv_data) > MAX_ADV_DATA:
        raise ValueError("legacy advertising data is at most 31 bytes")
    payload = _addr_air(adv_addr) + adv_data
    h0 = (pdu_type & 0x0F) | ((ch_sel & 1) << 5) | ((tx_add & 1) << 6) | ((rx_add & 1) << 7)
    return bytes([h0, len(payload)]) + payload


def adv_packet_bits(pdu: bytes, channel: int) -> np.ndarray:
    """Every bit sent on air for an advertising-channel PDU: preamble .. whitened CRC."""
    crc = crc24(pdu).to_bytes(3, "little")
    head = bytes([PREAMBLE]) + ACCESS_ADDRESS.to_bytes(4, "little")
    return _bits(head + whiten(pdu + crc, channel))


# ---- modulator (self-tests and simulator only) ------------------------------------------------
def _gfsk(bits, fs: float, mod_index: float = MOD_INDEX, bt: float = BT,
          pad_s: float = 5e-6) -> np.ndarray:
    """GFSK at 1 Msym/s: complex64 at 0 Hz, |x| = 1 during the packet, zeros around it."""
    a = np.asarray(bits, np.float64) * 2.0 - 1.0
    sps = fs / SYMBOL_RATE
    n_on = int(math.ceil(a.size * sps))
    u = (np.arange(n_on) + 0.5) / sps             # mid-sample times, in symbols
    sig = math.sqrt(math.log(2.0)) / (2.0 * math.pi * bt)
    k0 = np.floor(u - 0.5).astype(np.int64)
    freq = np.zeros(n_on)
    for j in range(-3, 4):
        k = k0 + j
        ok = (k >= 0) & (k < a.size)
        du = u - k - 0.5
        q = 0.5 * (special.erf((du + 0.5) / (math.sqrt(2.0) * sig))
                   - special.erf((du - 0.5) / (math.sqrt(2.0) * sig)))
        freq += np.where(ok, a[np.clip(k, 0, a.size - 1)], 0.0) * q
    # peak deviation h * R / 2; phase advances pi*h per symbol for a run of equal bits
    phase = np.cumsum(freq) * (math.pi * mod_index / sps)
    pad = np.zeros(int(round(pad_s * fs)), np.complex64)
    return np.concatenate((pad, np.exp(1j * phase).astype(np.complex64), pad))


def modulate_adv(adv_addr: str, adv_data: bytes, channel: int, fs: float,
                 pdu_type: int = ADV_NONCONN_IND, tx_add: int = 1) -> np.ndarray:
    """One advertising packet as complex64 baseband at 0 Hz (|x| = 1), with 5 us of
    silence before and after. For self-tests and the simulator; the app never sends these."""
    pdu = build_adv_pdu(adv_addr, adv_data, pdu_type, tx_add)
    return _gfsk(adv_packet_bits(pdu, channel), fs)


# ---- receiver -------------------------------------------------------------------------------------
def channels_in_band(fs: float, center_hz: float) -> list[int]:
    """Advertising channels that a capture at (fs, center_hz) can decode."""
    half = fs / 2.0 - EDGE_HZ
    if half < 0:
        return []
    return [ch for ch, f in sorted(ADV_CHANNELS.items()) if abs(f - center_hz) <= half + 1.0]


class _Channelizer:
    """Overlap-save FFT filter bank: mix each channel to 0 Hz, low-pass, decimate by D.

    One forward FFT of the wideband block serves every channel; each channel then
    takes the M bins around its frequency, applies the filter and does a small
    inverse FFT. Bin 0 (the HackRF DC spike) is zeroed on the way.
    """

    def __init__(self, fs: float, offsets_hz: list[float]):
        self.fs = float(fs)
        self.D = D = max(1, int(math.floor(fs / 4e6 + 1e-9)))
        self.fs_out = fs / D
        sps = self.fs_out / SYMBOL_RATE
        self.M = M = 4096 if sps < 6 else 8192
        self.Q = Q = int(8 * math.ceil(sps))          # overlap, in output samples
        self.N = N = D * M
        self.L = D * (M - Q)                          # input samples consumed per FFT block
        ntap = Q - 5
        taps = signal.firwin(ntap, _CUTOFF_HZ, window=("kaiser", 6.0), fs=self.fs_out)
        hp = np.zeros(M)
        hp[2:2 + ntap] = taps                         # keep the response clear of the block edges
        H = (np.fft.fft(hp) / D).astype(np.complex64)
        self.chans = []
        for off in offsets_hz:
            kc = int(round(off / fs * N))
            # output bin j (FFT order) takes input bin kc + j (j < M/2) or kc + j - M:
            # copy as contiguous pieces (dst0, dst1, src0) of the input spectrum
            pieces = []
            for d0, d1, first in ((0, M // 2, kc), (M // 2, M, kc - M // 2)):
                while d0 < d1:
                    s0 = first % N
                    n = min(d1 - d0, N - s0)
                    pieces.append((d0, d0 + n, s0))
                    d0, first = d0 + n, first + n
            self.chans.append((pieces, H, kc, off - kc * fs / N))
        self.reset()

    def reset(self) -> None:
        self.hist = np.zeros(self.D * self.Q, np.complex64)
        self.pos = 0                                  # absolute index of hist[0], modulo N

    def residual_hz(self, i: int) -> float:
        return self.chans[i][3]

    def process(self, x: np.ndarray) -> list[np.ndarray]:
        buf = np.concatenate((self.hist, x))
        N, L, Q = self.N, self.L, self.Q
        nb = (buf.size - (N - L)) // L
        if nb <= 0:
            self.hist = buf
            return [np.zeros(0, np.complex64) for _ in self.chans]
        segs = as_strided(buf, shape=(nb, N), strides=(L * buf.itemsize, buf.itemsize))
        X = sfft.fft(segs, axis=1)
        X[:, 0] = 0                                   # DC removal
        starts = (self.pos + np.arange(nb, dtype=np.int64) * L) % N
        outs = []
        for pieces, H, kc, _res in self.chans:
            W = np.empty((nb, self.M), np.complex64)
            for d0, d1, s0 in pieces:
                np.multiply(X[:, s0:s0 + d1 - d0], H[d0:d1], out=W[:, d0:d1])
            y = sfft.ifft(W, axis=1, overwrite_x=True)
            # phase of this channel's mixer at each block start keeps blocks continuous
            ph = np.exp(-2j * np.pi * ((kc * starts) % N) / N).astype(np.complex64)
            out = np.empty((nb, self.M - Q), np.complex64)
            np.multiply(y[:, Q:], ph[:, None], out=out)
            outs.append(out.ravel())
        used = nb * L
        self.hist = buf[used:].copy()
        self.pos = (self.pos + used) % N
        return outs


class _Chan:
    """Per-channel receive state (decimated samples)."""

    def __init__(self, ch: int):
        self.ch = ch
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, np.complex64)
        self.base = 0              # absolute sample index of buf[0]
        self.search_from = 0       # first buf index not yet searched for a packet start
        self.done_until = 0        # absolute index: end of the last packet decoded
        self.floor: float | None = None


class BleAdvReceiver:
    """BLE 1M-PHY advertising receiver for every advertising channel in the tuned band.

    ``on_packet(dict)`` is called on the caller's (radio) thread for each packet whose
    CRC is good: {"channel", "pdu_type", "adv_addr", "tx_add", "adv_data", "rssi_db",
    plus "rx_add", "cfo_hz"}. ``adv_addr`` is the first address of the payload (AdvA;
    ScanA / InitA for SCAN_REQ / CONNECT_IND) in display order, MSB first.
    """

    def __init__(self, on_packet):
        self.on_packet = on_packet
        self.packets = 0
        self.crc_errors = 0
        self._fs: float | None = None
        self._center: float | None = None
        self._chz: _Channelizer | None = None
        self._chans: list[_Chan] = []

    # -- configuration -------------------------------------------------------------------
    def _configure(self, fs: float, center_hz: float) -> None:
        self._fs, self._center = fs, center_hz
        chans = channels_in_band(fs, center_hz)
        self._chans = [_Chan(c) for c in chans]
        self._chz = _Channelizer(fs, [ADV_CHANNELS[c] - center_hz for c in chans]) if chans else None
        if self._chz is None:
            return
        sps = self._chz.fs_out / SYMBOL_RATE
        self._W = W = max(2, int(round(sps)))                     # samples per symbol integration
        self._offs = np.round(np.arange(_PKT_BITS) * sps).astype(np.int64)
        self._tail_need = int(self._offs[-1]) + 4 * W + 8          # samples after a packet start
        self._hist = int(24 * sps) + 2 * W + 8                     # samples kept before search_from
        self._chunk = 8 * W                                         # energy-gate resolution (~8 us)
        self._half = 16 * W                                         # local-mean half window
        pat = _bits(bytes([PREAMBLE]) + ACCESS_ADDRESS.to_bytes(4, "little"))
        self._pat = pat[40 - _MATCH_BITS:40].astype(np.uint8)
        self._pat_offs = self._offs[40 - _MATCH_BITS:40]
        t = self._pat.astype(np.float64) * 2.0 - 1.0
        self._t0 = t - t.mean()
        self._t0 /= np.sqrt((self._t0 ** 2).sum())
        # least squares on the known bits: v_k = A0 t_k + A1 (t_k-1 + t_k+1) + c
        A = np.stack((t[1:-1], t[:-2] + t[2:], np.ones(t.size - 2)), axis=1)
        self._fit = np.linalg.pinv(A)
        self._white = {c.ch: _white_bits(c.ch, _PKT_BITS - 40) for c in self._chans}

    def reset(self) -> None:
        """Forget all signal state (after dropped samples or a retune). Counters are kept."""
        if self._chz is not None:
            self._chz.reset()
        for c in self._chans:
            c.reset()

    gap = reset

    # -- streaming ---------------------------------------------------------------------------
    def process(self, iq, fs, center_hz) -> None:
        fs, center_hz = float(fs), float(center_hz)
        if fs != self._fs or center_hz != self._center:
            self._configure(fs, center_hz)
        if self._chz is None:
            return
        x = np.asarray(iq, np.complex64).ravel()
        if x.size == 0:
            return
        for i, (st, y) in enumerate(zip(self._chans, self._chz.process(x))):
            self._run_channel(i, st, y)

    def _run_channel(self, idx: int, st: _Chan, y: np.ndarray) -> None:
        buf = np.concatenate((st.buf, y)) if st.buf.size else y
        n = buf.size
        s_end = n - self._tail_need
        if s_end > st.search_from:
            self._search(idx, st, buf, s_end, y.size)
            keep = max(0, s_end - self._hist)
            st.base += keep
            st.search_from = s_end - keep
            buf = buf[keep:].copy()
        st.buf = buf

    def _search(self, idx: int, st: _Chan, buf: np.ndarray, s_end: int, new_samples: int) -> None:
        C = self._chunk
        nck = buf.size // C
        if nck < 2:
            return
        v = buf[:nck * C].view(np.float32)
        pw = np.einsum("ij,ij->i", v.reshape(nck, 2 * C), v.reshape(nck, 2 * C)) / C
        # noise floor: 2nd percentile of the new chunks (robust to a busy channel);
        # it falls at once and rises at most _FLOOR_RISE_DB_S
        new0 = min(max(0, st.search_from // C), nck - 1)
        pn = pw[new0:].copy()
        kq = pn.size // 50
        est = float(np.partition(pn, kq)[kq])
        if st.floor is None or st.floor <= 0 or est < st.floor:
            st.floor = est
        else:
            rise = 10 ** (_FLOOR_RISE_DB_S * new_samples / self._chz.fs_out / 10)
            st.floor = min(est, st.floor * rise)
        thr = max(st.floor * 10 ** (_GATE_DB / 10), 1e-12)
        act = pw > thr
        if not act.any():
            return
        act[1:] |= act[:-1].copy()
        act[:-1] |= act[1:].copy()
        edges = np.flatnonzero(np.diff(np.concatenate(([0], act.view(np.int8), [0]))))
        for r0c, r1c in zip(edges[::2], edges[1::2]):
            r0, r1 = int(r0c) * C, int(r1c) * C
            if r1c == nck:
                r1 = buf.size
            if r1 <= st.search_from or r0 >= s_end:
                continue
            self._search_run(idx, st, buf, r0, r1, s_end)

    def _search_run(self, idx: int, st: _Chan, buf: np.ndarray, r0: int, r1: int, s_end: int) -> None:
        W, offs = self._W, self._offs
        g0 = max(0, r0 - 2 * W - self._chunk)
        z = buf[g0:r1]
        if z.size < offs[40] + 2 * W:
            return
        d = np.angle(z[1:] * np.conj(z[:-1]))
        phi = np.empty(z.size)
        phi[0] = 0.0
        np.cumsum(d, out=phi[1:])
        n = z.size
        s = np.empty(n, np.float32)
        s[W:] = phi[W:] - phi[:-W]
        s[:W] = phi[:W] - phi[0]
        hw = self._half
        hi_i = np.minimum(np.arange(n) + hw, n - 1)
        lo_i = np.maximum(np.arange(n) - hw, 0)
        m = (phi[hi_i] - phi[lo_i]) * (W / np.maximum(hi_i - lo_i, 1))
        b = (s > m).view(np.uint8)
        # candidate positions (sample of preamble bit 0), in z coordinates
        po = self._pat_offs
        lo = max(st.search_from - g0, 0, W - int(po[0]))
        lo = max(lo, st.done_until - st.base - g0)
        hi = min(s_end - g0, n - int(po[-1]) - 1)
        if hi <= lo:
            return
        cand = _hard_match(b, lo, hi, po, self._pat, _MAX_ERRS)
        if cand.size == 0:
            return
        # soft correlation (offset-free: zero-mean template) for every candidate
        V = s[cand[:, None] + po[None, :]].astype(np.float64)
        Vc = V - V.mean(axis=1, keepdims=True)
        rho = (Vc @ self._t0) / np.maximum(np.sqrt((Vc ** 2).sum(axis=1)), 1e-9)
        good = rho >= _MIN_RHO
        cand, rho = cand[good], rho[good]
        if cand.size == 0:
            return
        splits = np.flatnonzero(np.diff(cand) > 2 * W) + 1
        for grp_c, grp_r in zip(np.split(cand, splits), np.split(rho, splits)):
            if g0 + st.base + int(grp_c[0]) < st.done_until:
                grp_keep = g0 + st.base + grp_c >= st.done_until
                grp_c, grp_r = grp_c[grp_keep], grp_r[grp_keep]
                if grp_c.size == 0:
                    continue
            order = np.argsort(-grp_r)[:_TRIES]
            got = None
            tried_len = False
            for k in order:
                res = self._decode(idx, st, s, z, int(grp_c[k]))
                if res is None:
                    continue
                if res is False:
                    tried_len = True
                    continue
                got = res
                break
            if got is None and tried_len:
                # soft-decision repair, on the best sample phase only
                res = self._decode(idx, st, s, z, int(grp_c[order[0]]), repair=True)
                got = res or None
            if got is None:
                if tried_len and grp_r.max() > 0.8:
                    self.crc_errors += 1
                continue
            pkt, end = got
            st.done_until = g0 + st.base + end
            self.packets += 1
            self.on_packet(pkt)

    def _decode(self, idx: int, st: _Chan, s: np.ndarray, z: np.ndarray, p: int,
                repair: bool = False):
        """Try one packet start. Returns (packet, end index in z), False on a bad CRC with a
        plausible header, or None if nothing plausible is there. With `repair`, also try
        flipping a few unreliable bits (see _chase)."""
        offs = self._offs
        n = s.size
        pos = p + offs
        pos = np.minimum(pos, n - 1)
        v = s[pos].astype(np.float64)
        # amplitude, neighbour ISI and carrier offset c (rad per symbol) from the known bits
        a0, a1, c = (float(q) for q in self._fit @ v[41 - _MATCH_BITS:39])
        if a0 <= 0:
            return None
        if not 0.0 <= a1 < 0.5 * a0:
            a1 = 0.0
        white = self._white[st.ch]
        rest = v[40:]
        bits = (rest > c).astype(np.uint8)
        hdr = bits[:16] ^ white[:16]
        length = int(_pack(hdr[8:16])[0])
        ptype = int(_pack(hdr[:4])[0]) & 0x0F
        if length < 1 or length > MAX_PAYLOAD or (ptype != ADV_EXT_IND and length < 6):
            # the header itself may be the damaged part: try the ISI-corrected slicer once
            if a1 == 0.0:
                return None
            bits = self._isi_slice(rest, bits, c, a1)
            hdr = bits[:16] ^ white[:16]
            length = int(_pack(hdr[8:16])[0])
            ptype = int(_pack(hdr[:4])[0]) & 0x0F
            if length < 1 or length > MAX_PAYLOAD or (ptype != ADV_EXT_IND and length < 6):
                return None
        nbits = 16 + 8 * length + 24
        if int(p + offs[40 + nbits - 1]) >= n:
            return False
        tries = [(bits, rest - c)]
        if a1:
            soft = rest - c - a1 * _neighbours(bits)
            tries.append(((soft > 0).astype(np.uint8), soft))
        end = int(p + offs[40 + nbits - 1])
        for bb, _soft in tries:
            raw = _pack(bb[:nbits] ^ white[:nbits])
            pdu, crc = raw[:2 + length], raw[2 + length:]
            if pdu[1] == length and crc24(pdu) == int.from_bytes(crc, "little"):
                return self._packet(st, idx, pdu, z, p, end, c), end
        if not repair:
            return False
        bb, soft = tries[-1]
        pdu = _chase(bb[:nbits] ^ white[:nbits], np.abs(soft[:nbits]), length, 0.5 * a0)
        if pdu is not None:
            return self._packet(st, idx, pdu, z, p, end, c), end
        return False

    @staticmethod
    def _isi_slice(rest: np.ndarray, bits: np.ndarray, c: float, a1: float) -> np.ndarray:
        """Slice again after removing the neighbours' ISI (estimated from a first pass)."""
        return (rest - a1 * _neighbours(bits) > c).astype(np.uint8)

    def _packet(self, st: _Chan, idx: int, pdu: bytes, z: np.ndarray, p: int, end: int,
                c: float) -> dict:
        h0 = pdu[0]
        ptype = h0 & 0x0F
        payload = pdu[2:]
        addr, data = payload[:6], payload[6:]
        if ptype == ADV_EXT_IND:                 # extended header: AdvA only if flagged
            hl = payload[0] & 0x3F if payload else 0
            flags = payload[1] if hl >= 1 and len(payload) > 1 else 0
            addr = payload[2:8] if flags & 0x01 and len(payload) >= 8 else b""
            data = payload[1 + hl:]
        p0 = max(0, p - self._W)
        seg = z[p0:end + 1]
        pw = float(np.mean(seg.real.astype(np.float64) ** 2 + seg.imag.astype(np.float64) ** 2))
        chz = self._chz
        cfo = c * chz.fs_out / (2 * math.pi * self._W) - chz.residual_hz(idx)
        return {"channel": st.ch, "pdu_type": ptype, "adv_addr": _addr_str(addr) if addr else "",
                "tx_add": (h0 >> 6) & 1, "rx_add": (h0 >> 7) & 1, "adv_data": bytes(data),
                "rssi_db": round(10 * math.log10(max(pw, 1e-20)), 1), "cfo_hz": round(cfo, 0)}


def _neighbours(bits: np.ndarray) -> np.ndarray:
    """Sum of the previous and next symbol (+-1) for every bit."""
    t = bits.astype(np.float64) * 2.0 - 1.0
    nb = np.zeros_like(t)
    nb[1:] += t[:-1]
    nb[:-1] += t[1:]
    return nb


def _syndromes() -> np.ndarray:
    """CRC change caused by a 1 followed by j zeros (zero preset), for every j."""
    g = np.zeros(8 * (2 + MAX_PAYLOAD) + 1, np.int64)
    c = 0xDA6000
    for j in range(g.size):
        g[j] = c
        c = (c >> 1) ^ 0xDA6000 if c & 1 else c >> 1
    return g


_SYN = _syndromes()
_CHASE_K = 8
_COMBOS = np.array([cmb + (_CHASE_K,) * (2 - len(cmb)) for r in (1, 2)
                    for cmb in itertools.combinations(range(_CHASE_K), r)], np.int64)


def _chase(dbits: np.ndarray, margin: np.ndarray, length: int, limit: float) -> bytes | None:
    """Flip 1 or 2 of the K least reliable (dewhitened) bits so that the CRC checks.

    Only bits whose soft margin is below `limit` (genuinely ambiguous) may flip, and
    never the length byte. The CRC is linear, so each flip changes (CRC of the PDU)
    xor (received CRC) by a fixed syndrome: a subset works if its syndromes cancel
    the observed one. 36 subsets are possible, so a damaged packet that is beyond
    repair is wrongly "repaired" with probability ~36 / 2^24 = 2e-6.
    Returns the repaired PDU or None.
    """
    nbits_pdu = 16 + 8 * length
    raw = _pack(dbits)
    pdu, rcrc = raw[:2 + length], int.from_bytes(raw[2 + length:], "little")
    syn = crc24(pdu) ^ rcrc
    m = margin.astype(np.float64)
    m[8:16] = np.inf
    weak = np.argsort(m, kind="stable")[:_CHASE_K]
    g = np.where(weak < nbits_pdu, _SYN[np.clip(nbits_pdu - 1 - weak, 0, _SYN.size - 1)],
                 np.left_shift(1, np.clip(weak - nbits_pdu, 0, 23)))
    gx = np.append(g, 0)
    usable = np.append(m[weak] < limit, True)[_COMBOS].all(axis=1)
    hits = np.flatnonzero(usable & (np.bitwise_xor.reduce(gx[_COMBOS], axis=1) == syn))
    if hits.size == 0:
        return None
    cost = np.append(m[weak], 0.0)[_COMBOS].sum(axis=1)
    best = _COMBOS[hits[np.argmin(cost[hits])]]
    fixed = dbits.copy()
    for k in best:
        if k < _CHASE_K:
            fixed[weak[k]] ^= 1
    raw = _pack(fixed)
    pdu, crc = raw[:2 + length], raw[2 + length:]
    if pdu[1] != length or crc24(pdu) != int.from_bytes(crc, "little"):
        return None
    return pdu


def _hard_match(b: np.ndarray, lo: int, hi: int, offs: np.ndarray, pat: np.ndarray,
                max_err: int) -> np.ndarray:
    """Positions p in [lo, hi) where b[p + offs[k]] matches pat[k] with <= max_err errors."""
    n = hi - lo
    first = min(12, offs.size)
    errs = np.zeros(n, np.uint8)
    for j in range(first):
        o = lo + int(offs[j])
        errs += b[o:o + n] ^ pat[j]
    idx = np.flatnonzero(errs <= max_err)
    e = errs[idx]
    for j in range(first, offs.size):
        if idx.size == 0:
            break
        e = e + (b[lo + idx + int(offs[j])] ^ pat[j])
        keep = e <= max_err
        idx, e = idx[keep], e[keep]
    return lo + idx
