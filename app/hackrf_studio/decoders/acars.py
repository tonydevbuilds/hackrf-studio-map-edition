"""ACARS (VHF, AM, 2400 bps MSK) receiver: HackRF IQ in, ACARS messages out.  Receive only.

All the US ACARS channels sit between 129.125 and 136.975 MHz, so one tuning
watches every chosen channel at once (10 Msps for all twelve, 2 Msps for the
main four around 130-131.5 MHz, 4 Msps adds 129.125).

Signal chain
------------
1. Channelizer (shared by all channels, worker thread): overlap-save fast
   convolution.  One N-point FFT per hop of 3N/4 input samples; for each
   channel the 128 bins around its frequency are multiplied by the response
   of an (N/4+1)-tap Kaiser low-pass (cut-off 8 kHz) and inverse-FFT'd, which
   is the filtered channel decimated by D = N/128 (fs/D = 20-40 kHz).  The
   phase steps between hops do not matter: only the envelope is used.
2. AM detection: envelope |z|.  A 4 ms power gate against a tracked noise
   floor cuts the stream into bursts (ACARS is bursty, push-to-talk style),
   so the bit-level work below runs only while a carrier is up.
3. MSK demodulation of a burst: envelope / (its 2-bit moving average) - 1
   removes the carrier level (a 2T average nulls both tones), then the audio
   is mixed with 1800 Hz and passed through a half-cosine matched filter 2T
   long (as acarsdec does).  At the bit instants k*T the output is
   b_k * j^k * e^{j theta}: a 2400 Hz tone advances the phase by +90 degrees
   (bit equal to the previous one), 1200 Hz by -90 degrees (bit changed); a
   constant 2400 Hz tone (the pre-key) is all ones.  theta is tracked
   without data from y_k^2 (-1)^k (a 32-bit moving sum, unwrapped); the bit
   timing is found by trying 8 phases of the bit clock and keeping whatever
   decodes.  The remaining sign ambiguity is the SYN / inverted-SYN check.
4. Link layer: SYN SYN SOH (0x16 0x16 0x01, LSB first; one bit error
   allowed), then 7-bit ASCII with odd parity up to ETX/ETB, then the two
   BCS bytes: CRC-16/KERMIT (reflected 0x1021, init 0, as acarsdec's table)
   over everything after SOH up to and including ETX/ETB, low byte first.
   Like acarsdec, up to two bytes with parity errors are repaired by the
   single bit flip that makes the CRC check, a parity-preserving double
   error inside one byte is tried when only the CRC fails, and an error in
   the BCS itself is accepted.
5. Block fields: mode, address (registration, 7 chars, '.'-padded), ack
   (NAK shown as '!'), label (2), block id (digit = downlink from the
   aircraft, letter = uplink), STX, text; downlinks start the text with
   the message number (4) and the flight id (6).

Sources read (re-implemented, nothing pasted): TLeconte/acarsdec (msk.c,
acars.c, output.c, syndrom.h: matched filter, bit/byte conventions, CRC
table and syndromes, block layout), airframesio/acars-decoder-typescript
(text formats, see acars_labels.py), ARINC 618 summaries in those projects.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy import fft as sfft
from scipy import signal

from .. import accel
from . import acars_labels as labels

BAUD = 2400.0
SYN, SOH, STX, ETX, ETB, DEL, NAK = 0x16, 0x01, 0x02, 0x03, 0x17, 0x7F, 0x15

US_CHANNELS: list[dict] = [
    {"freq": 131.550e6, "note": "Primary channel (ARINC), the busiest"},
    {"freq": 130.025e6, "note": "Secondary US channel"},
    {"freq": 129.125e6, "note": "Additional US channel"},
    {"freq": 130.450e6, "note": "Additional US channel"},
    {"freq": 131.125e6, "note": "Additional US channel"},
    {"freq": 136.700e6, "note": "Additional channel (may carry VDL2 in some areas)"},
    {"freq": 136.750e6, "note": "Additional channel (may carry VDL2 in some areas)"},
    {"freq": 136.800e6, "note": "Additional channel (may carry VDL2 in some areas)"},
    {"freq": 136.850e6, "note": "Additional channel (may carry VDL2 in some areas)"},
    {"freq": 136.900e6, "note": "Additional channel (may carry VDL2 in some areas)"},
    {"freq": 136.925e6, "note": "Additional channel (may carry VDL2 in some areas)"},
    {"freq": 136.975e6, "note": "Additional channel (VDL2 common channel in most of the US)"},
]
MAIN_CHANNELS = [131.550e6, 130.025e6, 130.450e6, 131.125e6]
DEFAULT_RATES = (2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6)


# --------------------------------------------------------------------------
# Character and block coding
# --------------------------------------------------------------------------
def odd_parity(c: int) -> int:
    """7-bit character -> 8 bits with the odd-parity bit in bit 7."""
    c &= 0x7F
    return c | (0x80 if bin(c).count("1") % 2 == 0 else 0)


def parity_ok(b: int) -> bool:
    return bin(b & 0xFF).count("1") % 2 == 1


def _crc_table() -> np.ndarray:
    t = np.zeros(256, np.uint16)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
        t[i] = c
    return t


CRC_TABLE = _crc_table()
_CRC_LIST = [int(v) for v in CRC_TABLE]


def crc16(data: bytes, crc: int = 0) -> int:
    """CRC-16/KERMIT (reflected CCITT polynomial, init 0, no final XOR), as ACARS's BCS."""
    t = _CRC_LIST
    for b in data:
        crc = (crc >> 8) ^ t[(crc ^ b) & 0xFF]
    return crc


def _syndromes(nbytes: int) -> np.ndarray:
    """S[j, i]: CRC residue of a single error in bit i of the byte followed by j more bytes."""
    S = np.zeros((nbytes, 8), np.int64)
    for i in range(8):
        c = int(CRC_TABLE[1 << i])
        S[0, i] = c
        for j in range(1, nbytes):
            c = (c >> 8) ^ _CRC_LIST[c & 0xFF]
            S[j, i] = c
    return S


SYNDROMES = _syndromes(260)


def encode_block(mode: str = "2", registration: str = ".N12345", label: str = "H1", block_id: str = "1",
                 text: str = "", ack: str = "\x15", msg_no: str | None = None, flight: str | None = None,
                 end: str = "ETX") -> bytes:
    """One ACARS block, SOH .. BCS + DEL suffix, parity bits set.

    For a downlink (block_id a digit) msg_no (4 chars) and flight (6 chars) are
    put in front of the text when given; registration is right-justified to 7
    characters with dots."""
    reg = registration[-7:].rjust(7, ".")
    t = text
    if block_id.isdigit() and (msg_no is not None or flight is not None):
        t = (msg_no or "M01A")[:4].ljust(4) + (flight or "")[:6].ljust(6) + text
    body = (mode[:1] + reg + ack[:1] + (label + "  ")[:2] + block_id[:1]).encode("latin-1")
    if t:
        body += bytes([STX]) + t.encode("latin-1", "replace")
    body += bytes([ETB if end.upper() == "ETB" else ETX])
    coded = bytes(odd_parity(c) for c in body)
    crc = crc16(coded)
    return bytes([SOH]) + coded + bytes([crc & 0xFF, crc >> 8, odd_parity(DEL)])


def frame_bits(block: bytes, prekey_bits: int = 128) -> np.ndarray:
    """Bits on the air for one block: pre-key (ones), '+' '*' bit sync, SYN SYN, the block; LSB first."""
    head = bytes([odd_parity(ord("+")), odd_parity(ord("*")), SYN, SYN])
    data = np.frombuffer(head + block, np.uint8)
    bits = np.unpackbits(data[:, None], axis=1, bitorder="little").ravel()
    return np.concatenate([np.ones(prekey_bits, np.uint8), bits, np.ones(8, np.uint8)])


def msk_audio(bits, fs: float, phase: float = 0.0, baud_error: float = 0.0) -> np.ndarray:
    """MSK audio (1200/2400 Hz, continuous phase) for bits: a 2400 Hz bit keeps the bit
    value of the one before, a 1200 Hz bit changes it (all ones = steady 2400 Hz)."""
    b = np.asarray(bits, np.int64) * 2 - 1
    K = b.size
    T = 1.0 / (BAUD * (1.0 + baud_error))
    # phase relative to 1800 Hz at bit instants: arg(b_k j^k), steps of +-90 degrees
    step = np.where(np.concatenate([[1], b[1:] * b[:-1]]) > 0, 0.5 * np.pi, -0.5 * np.pi)
    step[0] = 0.0
    phik = np.cumsum(step) + (0.0 if b[0] > 0 else np.pi)
    n = np.arange(int(math.ceil((K + 1) * T * fs)))
    t = n / fs
    phi = np.interp(t, np.arange(K) * T + 0.5 * T, phik)
    return np.cos(2 * np.pi * 1800.0 * (t - 0.5 * T) + phi + phase).astype(np.float32)


def acars_modulate(messages, fs: float, offset_hz: float = 0.0, amplitude: float = 0.3,
                   am_depth: float = 0.9, gap_s: float = 0.03, lead_s: float = 0.02,
                   prekey_bits: int = 128, baud_error: float = 0.0, rng=None) -> np.ndarray:
    """AM-MSK test bursts.

    messages: list of blocks (bytes from encode_block) or dicts of encode_block
    keyword arguments.  Each burst is carrier-up lead_s, the bits, carrier-down;
    bursts are separated by gap_s of silence.  Returns complex64 IQ at fs with the
    carrier at offset_hz (noise not included)."""
    if isinstance(messages, (bytes, bytearray, dict)):
        messages = [messages]
    rng = rng if rng is not None else np.random.default_rng()
    out = [np.zeros(int(gap_s * fs), np.complex64)]
    audio_fs = min(fs, 96e3)
    for m in messages:
        blk = bytes(m) if isinstance(m, (bytes, bytearray)) else encode_block(**m)
        a = msk_audio(frame_bits(blk, prekey_bits), audio_fs, float(rng.uniform(0, 2 * np.pi)), baud_error)
        lead = np.zeros(int(lead_s * audio_fs), np.float32)
        a = np.concatenate([lead, a, lead])
        if audio_fs != fs:
            n_out = int(round(a.size * fs / audio_fs))
            a = np.interp(np.arange(n_out) * audio_fs / fs, np.arange(a.size), a).astype(np.float32)
        env = amplitude * (1.0 + am_depth * a)
        ramp = min(int(0.001 * fs), env.size // 4)
        if ramp > 1:
            w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
            env[:ramp] *= w
            env[-ramp:] *= w[::-1]
        out.append(env.astype(np.complex64) * np.exp(1j * float(rng.uniform(0, 2 * np.pi))).astype(np.complex64))
        out.append(np.zeros(int(gap_s * fs), np.complex64))
    x = np.concatenate(out)
    if offset_hz:
        x = x * np.exp(2j * np.pi * offset_hz * np.arange(x.size) / fs).astype(np.complex64)
    return x.astype(np.complex64)


def example_messages() -> list[dict]:
    """A handful of typical blocks (encode_block keyword arguments) for the simulator:
    FMS position reports, OOOI, link test, acknowledgement, media advisory, a
    ground-station squitter.  Registrations and flights are made up."""
    return [
        dict(registration=".N12345", label="H1", block_id="2", msg_no="M85A", flight="XA0123",
             text="POSN40412W074109,COATE,215754,370,LANNA,220601,PARKE,M48,02216,185/TS215754,0921227A40"),
        dict(registration=".N54321", label="Q0", block_id="5", msg_no="S01A", flight="XA0456", text=""),
        dict(registration=".N54321", label="_\x7f", block_id="A", ack="5", text=""),
        dict(registration=".N67890", label="20", block_id="3", msg_no="M12A", flight="XB0789",
             text="POSN41020W073551,,211733,360,OTT,212041,,N42,19689,40,544"),
        dict(registration=".N13579", label="QQ", block_id="7", msg_no="M33A", flight="XC0012",
             text="KEWRKBOS0025\r\n001FE09002543N4110.6W07301.90281750042"),
        dict(registration=".N24680", label="SA", block_id="4", msg_no="S03A", flight="XD0034", text="0EV150843V/"),
        dict(registration=".N12345", label="5Z", block_id="6", msg_no="M86A", flight="XA0123",
             text="/B6 KJFK  RNWY 31L GATE B22"),
        dict(registration=".......", label="SQ", block_id="B", ack="\x15",
             text="02XAJFKKJFK34075N07398WV136975/"),
    ]


# --------------------------------------------------------------------------
# Block validation and fields
# --------------------------------------------------------------------------
def check_block(raw: bytes, soft=None, max_parity_errors: int = 4) -> tuple[bytes | None, bool, int]:
    """raw: bytes after SOH through ETX/ETB plus the two BCS bytes (parity bits included);
    soft: optional per-bit reliabilities (|soft value|, 8 per byte, LSB first).
    Returns (corrected bytes without BCS, or None when hopeless; crc_ok; bits corrected).

    Repairs (each verified by the CRC): an error in the BCS; one bit in each of up
    to two bytes failing parity (any bit, as acarsdec), or up to four such bytes
    using each byte's two least reliable bits; two bits inside one byte (parity
    unchanged) when only the CRC fails."""
    n = len(raw)
    if n < 15:
        return None, False, 0
    body = bytearray(raw[:-2])
    L = len(body)
    resid = crc16(raw)
    bad = [i for i, b in enumerate(body) if not parity_ok(b)]
    if resid == 0 and not bad:
        return bytes(body), True, 0
    if len(bad) > max_parity_errors or L + 2 > SYNDROMES.shape[0]:
        return None, False, 0
    bcs = set(int(v) for v in SYNDROMES[:2].ravel())

    def syn(k, i):
        return int(SYNDROMES[L - 1 - k + 2, i])

    if not bad:
        if resid in bcs:
            return bytes(body), True, 1
        j = (L - 1 - np.arange(L)) + 2
        S = SYNDROMES[j]                                   # (L, 8)
        X = S[:, :, None] ^ S[:, None, :]                   # (L, 8, 8)
        for k, i1, i2 in np.argwhere(X == resid):
            if i1 < i2:
                body[k] ^= (1 << int(i1)) | (1 << int(i2))
                return bytes(body), True, 2
        return bytes(body), False, 0
    targets = {resid} | {resid ^ v for v in bcs}
    if len(bad) <= 2:
        opts = [[(k, i, syn(k, i)) for i in range(8)] for k in bad]
        if len(opts) == 1:
            for k, i, s in opts[0]:
                if s in targets:
                    body[k] ^= 1 << i
                    return bytes(body), True, 1 + (s != resid)
        else:
            for k1, i1, s1 in opts[0]:
                for k2, i2, s2 in opts[1]:
                    if s1 ^ s2 == resid:
                        body[k1] ^= 1 << i1
                        body[k2] ^= 1 << i2
                        return bytes(body), True, 2
    if soft is not None and len(soft) >= 8 * L:
        rel = np.asarray(soft[:8 * L], np.float64).reshape(L, 8)
        opts = [[(k, int(i), syn(k, int(i))) for i in np.argsort(rel[k])[:2]] for k in bad]
        for combo in range(1 << len(opts)):
            acc = 0
            for m, o in enumerate(opts):
                acc ^= o[(combo >> m) & 1][2]
            if acc == resid:
                for m, o in enumerate(opts):
                    k, i, _ = o[(combo >> m) & 1]
                    body[k] ^= 1 << i
                return bytes(body), True, len(opts)
    return bytes(body), False, 0


def parse_block(body: bytes) -> dict | None:
    """Fields of a checked block (8-bit bytes after SOH through ETX/ETB, no BCS)."""
    b = bytes(c & 0x7F for c in body)
    if len(b) < 13:
        return None
    mode = chr(b[0])
    reg = b[1:8].decode("latin-1").replace(".", "").strip()
    ack = b[8]
    ack_s = "NAK" if ack == NAK else chr(ack)
    label = b[9:11].decode("latin-1")
    if b[10] == DEL:
        label = label[0] + "d"
    bid = chr(b[11])
    end = b[-1]
    down = bid.isdigit()
    text = ""
    msg_no = flight = ""
    if b[12] == STX:
        t = b[13:-1]
        if down:
            msg_no = t[:4].decode("latin-1")
            flight = t[4:10].decode("latin-1").strip()
            t = t[10:]
        text = t.decode("latin-1")
    text = "".join(ch if (ch >= " " or ch in "\r\n\t") else "." for ch in text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not all(32 <= c < 127 for c in b[:12] if c not in (NAK, DEL)):
        return None
    return {"mode": mode, "registration": reg, "ack": ack_s, "label": label, "block_id": bid,
            "msg_no": msg_no, "flight": _norm_flight(flight), "text": text,
            "end": "ETB" if end == ETB else "ETX",
            "direction": "air->ground" if down else "ground->air"}


def _norm_flight(f: str) -> str:
    """'UA0123' -> 'UA123' (the 6-char flight id is airline + zero-padded number)."""
    f = f.strip()
    if len(f) >= 3 and f[:2].isalnum() and f[2:].isdigit():
        return f[:2] + str(int(f[2:]))
    return f


# --------------------------------------------------------------------------
# Tuning plan
# --------------------------------------------------------------------------
def plan_tuning(channels, rates=DEFAULT_RATES, dc_guard: float = 40e3, edge: float = 0.4
                ) -> tuple[float, float, list[dict]]:
    """Centre frequency and the lowest sample rate holding every channel within
    +-edge*fs of the centre and at least dc_guard away from the DC spike.
    channels: dicts with "freq" (Hz) or plain frequencies.  Returns (centre_hz, fs,
    channels with "freq_offset").  Raises ValueError if they do not fit."""
    chans = [dict(c) if isinstance(c, dict) else {"freq": float(c)} for c in channels]
    if not chans:
        raise ValueError("no channels")
    half_bw = 10e3
    lo = min(c["freq"] for c in chans) - half_bw
    hi = max(c["freq"] for c in chans) + half_bw
    for fs in sorted(float(r) for r in rates):
        half = edge * fs
        if hi - lo > 2 * half:
            continue
        mid = 0.5 * (lo + hi)
        slack = half - 0.5 * (hi - lo)
        cands = sorted(set([0.0] + [s * d for d in np.arange(5e3, slack + 1, 5e3) for s in (1, -1)]),
                       key=abs)
        for d in cands:
            ctr = float(round((mid + d) / 1e3) * 1e3)
            if all(abs(c["freq"] - ctr) >= dc_guard for c in chans) and \
                    all(abs(c["freq"] - ctr) <= half for c in chans):
                return ctr, fs, [dict(c, freq_offset=float(c["freq"] - ctr)) for c in chans]
    raise ValueError("the channels span more than one tuning can hold")


# --------------------------------------------------------------------------
# Channelizer
# --------------------------------------------------------------------------
class Channelizer:
    """Overlap-save FFT filter bank: IQ at fs -> every channel at fs/D (complex64)."""

    M = 128                   # bins kept per channel = output samples per FFT block * 4/3
    CUTOFF = 8e3

    def __init__(self, fs: float, offsets, target: float = 20e3, force: str | None = None):
        self.fs = float(fs)
        self.force = force            # "cpu" / "gpu" for the GPU tuner; None = ask accel
        D = 1 << max(0, int(math.floor(math.log2(self.fs / target))))
        self.D = D
        self.fs_out = self.fs / D
        self.N = N = self.M * D
        self.V = V = N // 4
        self.L = N - V
        h = signal.firwin(V + 1, self.CUTOFF, window=("kaiser", 7.0), fs=self.fs)
        Hf = sfft.fft(h, N)
        half = self.M // 2
        self._rel = np.concatenate([np.arange(0, half), np.arange(-half, 0)])     # natural ifft order
        self.H = (Hf[self._rel % N] / D).astype(np.complex64)
        self.offsets = [float(o) for o in offsets]
        self.shift_hz = 0.0
        self.frame = 0
        self._ph0 = np.zeros(len(self.offsets))          # per-channel phase (units of 1/N cycle)
        self._set_bins()
        self.buf = np.zeros(V, np.complex64)
        self.drop = V // D

    def _set_bins(self) -> None:
        N = self.N
        self.k = [int(round((o + self.shift_hz) / self.fs * N)) for o in self.offsets]
        self.idx = np.array([(k + self._rel) % N for k in self.k], np.int64)   # (C, M)
        self.karr = np.array(self.k, np.int64) % N
        self._g = None                                   # GPU copies are rebuilt

    @property
    def bin_hz(self) -> float:
        return self.fs / self.N

    def set_shift(self, hz: float) -> None:
        """Take every channel from its offset + hz (a frequency correction for the radio's
        crystal error), keeping each channel's phase continuous at the next frame."""
        old = self.karr.astype(np.float64)
        self.shift_hz = float(hz)
        self._set_bins()
        m = float(self.frame)
        self._ph0 = (self._ph0 + (self.karr - old) * m * self.L) % self.N

    def reset(self) -> None:
        self.buf = np.zeros(self.V, np.complex64)

    def _gpu(self) -> bool:
        if self.force is not None:
            return self.force == "gpu"
        return accel.use_gpu("chz", accel.key("chz", self.fs, len(self.k)))

    def process(self, x: np.ndarray) -> np.ndarray:
        if self._gpu():
            try:
                return self._process_gpu(x)
            except Exception:  # noqa: BLE001 - GPU out of memory etc.: carry on here
                if self.force == "gpu":
                    raise
        if not isinstance(self.buf, np.ndarray):
            self.buf = accel.to_host(self.buf)
        buf = np.concatenate([self.buf, np.asarray(x, np.complex64)])
        nfr = (buf.size - self.V) // self.L
        C = len(self.k)
        if nfr <= 0:
            self.buf = buf
            return np.zeros((C, 0), np.complex64)
        fr = as_strided(buf, shape=(nfr, self.N), strides=(self.L * buf.itemsize, buf.itemsize))
        X = sfft.fft(fr, axis=1)
        Y = X[:, self.idx] * self.H                              # (nfr, C, M)
        # keep the carrier phase continuous from block to block: frame m started at
        # sample m*L, so its bins were mixed down with an extra exp(-2j*pi*k*m*L/N)
        m = self.frame + np.arange(nfr)
        ph = (np.outer(m % self.N, self.karr) * self.L - self._ph0) % self.N   # (nfr, C)
        Y *= np.exp(-2j * np.pi * ph / self.N).astype(np.complex64)[:, :, None]
        self.frame = int((self.frame + nfr) % self.N)
        y = sfft.ifft(Y, axis=2)[:, :, self.drop:]                # (nfr, C, L/D)
        self.buf = buf[nfr * self.L:].copy()
        return np.ascontiguousarray(y.transpose(1, 0, 2).reshape(C, -1)).astype(np.complex64, copy=False)

    def _process_gpu(self, x) -> np.ndarray:
        """The same filter bank on the GPU: one batched FFT for every channel at once."""
        xp = accel.xp()
        g = getattr(self, "_g", None)
        if g is None:
            self._g = g = {"idx": accel.to_device(self.idx), "H": accel.to_device(self.H),
                           "k": accel.to_device(self.karr.astype(np.float64)),
                           "ph0": accel.to_device(self._ph0)}
        xd = accel.shared_upload(x) if isinstance(x, np.ndarray) else x
        buf = xp.concatenate([accel.to_device(self.buf).astype(xp.complex64, copy=False), xd])
        nfr = (buf.size - self.V) // self.L
        C = len(self.k)
        if nfr <= 0:
            self.buf = buf
            return np.zeros((C, 0), np.complex64)
        from numpy.lib.stride_tricks import as_strided as np_strided
        strided = np_strided if xp is np else xp.lib.stride_tricks.as_strided
        fr = strided(buf, shape=(nfr, self.N), strides=(self.L * buf.itemsize, buf.itemsize))
        X = xp.fft.fft(fr, axis=1)
        Y = X[:, g["idx"]] * g["H"]                               # (nfr, C, M)
        m = (self.frame + xp.arange(nfr)) % self.N
        ph = (xp.outer(m.astype(xp.float64), g["k"]) * self.L - g["ph0"]) % self.N
        Y *= xp.exp(-2j * np.pi * ph / self.N).astype(xp.complex64)[:, :, None]
        y = xp.fft.ifft(Y, axis=2)[:, :, self.drop:]
        out = xp.ascontiguousarray(y.transpose(1, 0, 2).reshape(C, -1)).astype(xp.complex64, copy=False)
        out = accel.to_host(out)
        # state changes only once the GPU work has succeeded, so a failure (e.g. out of
        # memory) falls back to the processor path with the block not yet consumed
        self.frame = int((self.frame + nfr) % self.N)
        self.buf = buf[nfr * self.L:].copy()
        return out


# --------------------------------------------------------------------------
# Burst demodulator
# --------------------------------------------------------------------------
_PATTERN = np.unpackbits(np.array([SYN, SYN, SOH], np.uint8)[:, None], axis=1, bitorder="little").ravel()
_PAT_PM = _PATTERN.astype(np.float32) * 2 - 1


def coherent_am(z: np.ndarray, fs: float, max_offset: float = 7e3) -> np.ndarray:
    """Complex burst at fs -> AM audio normalised to the carrier (a = m * modulation).

    The carrier is the strongest line within +-max_offset (MSK has a spectral null
    at the carrier); after removing that offset its phase is followed with an
    8-bit moving average (multiples of 2T null both tones).  Coherent detection
    has no threshold effect and rejects the quadrature noise, unlike |z|."""
    n = z.size
    nfft = 1 << int(math.ceil(math.log2(max(n, 64)) + 1))
    Z = np.abs(sfft.fft(z, nfft))
    f = sfft.fftfreq(nfft, 1.0 / fs)
    band = np.nonzero(np.abs(f) <= max_offset)[0]
    i = int(band[np.argmax(Z[band])])
    a0, a1, a2 = Z[(i - 1) % nfft], Z[i], Z[(i + 1) % nfft]
    den = a0 - 2 * a1 + a2
    frac = 0.5 * (a0 - a2) / den if den < 0 else 0.0
    f0 = (i + frac) * fs / nfft if f[i] >= 0 else (i + frac - nfft) * fs / nfft
    zd = z.astype(np.complex128) * np.exp(-2j * np.pi * f0 / fs * np.arange(n))
    w = max(3, int(round(8 * fs / BAUD)))
    c = np.convolve(zd, np.ones(w) / w, mode="same")
    mag2 = np.abs(c) ** 2
    floor = 1e-6 * float(np.max(mag2)) + 1e-30
    return (zd * np.conj(c)).real / np.maximum(mag2, floor) - 1.0


def carrier_track(z: np.ndarray, fs: float, win_s: float = 0.04, max_offset: float = 7e3) -> np.ndarray:
    """Carrier frequency (Hz) of each win_s/2 hop of a burst (strongest line within +-max_offset)."""
    w = int(win_s * fs)
    hop = w // 2
    if z.size < 2 * w:
        return np.zeros(0)
    nfft = 1 << int(math.ceil(math.log2(w)) + 1)
    starts = np.arange(0, z.size - w + 1, hop)
    fr = np.stack([z[s0:s0 + w] for s0 in starts]) * np.hanning(w)
    Z = np.abs(sfft.fft(fr, nfft, axis=1))
    f = sfft.fftfreq(nfft, 1.0 / fs)
    band = np.nonzero(np.abs(f) <= max_offset)[0]
    i = band[np.argmax(Z[:, band], axis=1)]
    r = np.arange(len(starts))
    a0, a1, a2 = Z[r, (i - 1) % nfft], Z[r, i], Z[r, (i + 1) % nfft]
    den = a0 - 2 * a1 + a2
    frac = np.where(den < 0, 0.5 * (a0 - a2) / np.where(den < 0, den, -1.0), 0.0)
    return (f[i] + frac * fs / nfft).astype(np.float64)


def split_by_carrier(z: np.ndarray, fs: float, jump_hz: float = 80.0) -> list[np.ndarray]:
    """Back-to-back transmissions from different radios merged into one burst have
    different carrier offsets: cut the burst where the 40 ms carrier estimate jumps."""
    win = 0.04
    f = carrier_track(z, fs, win)
    if f.size < 4:
        return [z]
    hop = int(win * fs) // 2
    med = signal.medfilt(f, 3)
    cuts = [i for i in range(1, med.size) if abs(med[i] - med[i - 1]) > jump_hz]
    if not cuts:
        return [z]
    out, s0 = [], 0
    for c in cuts:
        e = (c + 1) * hop          # centre of the window that straddles the change
        if e - s0 > int(0.06 * fs):
            out.append(z[s0:e])
            s0 = e
    out.append(z[s0:])
    return out


def demod_burst(z: np.ndarray, fs: float, phases: int = 8) -> list[dict]:
    """One burst (complex channel samples at fs) -> list of {"raw": bytes after SOH
    .. BCS, "bit": start bit index, "quality": 0..1, "soft": per-bit reliabilities}."""
    sps = fs / BAUD
    if z.size < 40 * sps:
        return []
    a = coherent_am(z, fs)
    n = np.arange(a.size)
    bb = a * np.exp(-2j * np.pi * 1800.0 / fs * n)
    hl = int(round(sps))
    th = np.arange(-hl, hl + 1) / fs
    h = np.cos(2 * np.pi * 600.0 * th)
    h[h < 0] = 0
    y = np.convolve(bb, h, mode="same")
    K = int((a.size - 2 * sps) / sps)
    if K < 64:
        return []
    k = np.arange(K)
    sign = np.where(k % 2 == 0, 1.0, -1.0)
    rot = (-1j) ** (k % 4)
    W = 32
    box = np.ones(W)
    found: list[dict] = []
    for p in range(phases):
        t = sps * (k + 0.5 + p / phases)
        Y = np.interp(t, n, y.real) + 1j * np.interp(t, n, y.imag)
        C = np.convolve(Y * Y * sign, box, mode="same")
        mag = np.abs(C)
        theta = 0.5 * np.unwrap(np.angle(C))
        zz = Y * np.exp(-1j * theta) * rot
        soft = zz.real
        pw = np.convolve(np.abs(Y) ** 2, box, mode="same")
        qual = mag / np.maximum(pw, 1e-30)
        hard = (soft > 0).astype(np.float32) * 2 - 1
        if hard.size < _PAT_PM.size:
            continue
        corr = np.correlate(hard, _PAT_PM, mode="valid")
        for pol in (1, -1):
            hits = np.nonzero(pol * corr >= _PAT_PM.size - 2.5)[0]
            for st in hits:
                bits = (pol * soft[st + 24:]) > 0
                rel = np.abs(soft[st + 24:])
                raw = _read_bytes(bits)
                if raw is None:
                    continue
                q = float(np.median(qual[st:st + 24 + 8 * len(raw)]))
                found.append({"raw": raw, "bit": int(st), "phase": p, "quality": q,
                              "soft": rel[:8 * len(raw)], "pol": pol})
    return found


def _read_bytes(bits: np.ndarray) -> bytes | None:
    nb = bits.size // 8
    if nb < 15:
        return None
    by = np.packbits(bits[:nb * 8].reshape(nb, 8), axis=1, bitorder="little").ravel()
    lim = min(nb - 2, 250)
    seven = by[:lim] & 0x7F
    ends = np.nonzero((seven == ETX) | (seven == ETB))[0]
    ends = ends[ends >= 12]
    if ends.size == 0:
        return None
    e = int(ends[0])
    return bytes(by[:e + 3])


class _Channel:
    CHUNK_S = 0.004
    ON_DB = 3.5
    OFF_DB = 1.5
    PREROLL_S = 0.03
    HANG_CHUNKS = 3
    MAX_BURST_S = 2.0

    def __init__(self, fs: float, cfg: dict, index: int):
        self.fs = float(fs)
        self.cfg = dict(cfg)
        self.index = index
        self.freq = float(cfg.get("freq", 0.0) or 0.0)
        self.offset = float(cfg.get("freq_offset", 0.0))
        self.nc = max(8, int(round(self.CHUNK_S * fs)))
        self.floor: float | None = None
        self.nfloor = 0
        self.tail = np.zeros(0, np.complex64)                 # samples not yet a whole chunk
        self.pre: deque = deque(maxlen=max(1, int(self.PREROLL_S / self.CHUNK_S)))
        self.active = False
        self.burst: list = []
        self.burst_len = 0
        self.burst_pow = 0.0
        self.npow = 0
        self.quiet = 0
        self.messages: list[dict] = []
        self.counts = {"bursts": 0, "messages": 0, "crc_errors": 0, "corrected": 0}
        self.level_db = None
        self.cpu = 0.0
        self.sig_s = 0.0
        self.last_t = 0.0

    def gap(self) -> None:
        self._end_burst()
        self.tail = np.zeros(0, np.complex64)
        self.pre.clear()

    def feed(self, z: np.ndarray, now: float) -> None:
        t0 = time.thread_time()
        self.sig_s += z.size / self.fs
        e = np.asarray(z, np.complex64)
        if self.tail.size:
            e = np.concatenate([self.tail, e])
        nch = e.size // self.nc
        self.tail = e[nch * self.nc:].copy()
        if nch:
            ch = e[:nch * self.nc].reshape(nch, self.nc)
            p = (ch.real.astype(np.float64) ** 2 + ch.imag.astype(np.float64) ** 2).mean(axis=1)
            if self.floor is None:
                self.floor = max(float(np.min(p)), 1e-14)
            on = self.floor * 10 ** (self.ON_DB / 10)
            off = self.floor * 10 ** (self.OFF_DB / 10)
            if not self.active and not np.any(p > on):
                # fast path: no burst in this block, just follow the floor
                self._track_floor(p)
                self.pre.extend(ch[-self.pre.maxlen:])
            else:
                for i in range(nch):
                    pi = float(p[i])
                    if not self.active:
                        if pi > on:
                            self.active = True
                            self.burst = list(self.pre)
                            self.burst_len = len(self.burst)
                            self.burst_pow = 0.0
                            self.quiet = 0
                            self.npow = 0
                        else:
                            self._track_floor(p[i:i + 1])
                            self.pre.append(ch[i])
                            continue
                    self.burst.append(ch[i])
                    self.burst_len += 1
                    if pi > off:
                        self.quiet = 0
                        self.burst_pow += pi
                        self.npow += 1
                    else:
                        self.quiet += 1
                    if self.quiet >= self.HANG_CHUNKS or self.burst_len * self.CHUNK_S >= self.MAX_BURST_S:
                        if self.quiet < self.HANG_CHUNKS and self.npow:
                            # a carrier that never drops (interference): let the floor take it
                            self.floor = max(self.floor, self.burst_pow / self.npow * 10 ** (-self.OFF_DB / 10))
                        self._end_burst(now)
                        on = self.floor * 10 ** (self.ON_DB / 10)
                        off = self.floor * 10 ** (self.OFF_DB / 10)
        self.cpu += time.thread_time() - t0

    def _track_floor(self, p: np.ndarray) -> None:
        """Mean noise power outside bursts: an EMA, faster at the start and downwards."""
        f = self.floor
        for v in p.tolist():
            v = max(v, 1e-14)
            self.nfloor += 1
            w = max(0.01, 1.0 / self.nfloor)
            if v < f:
                w = max(w, 0.05)
            f += w * (min(v, 4.0 * f) - f)
        self.floor = f

    def _end_burst(self, now: float | None = None) -> None:
        if not self.active:
            return
        self.active = False
        segs = self.burst
        self.burst = []
        self.pre.clear()
        if not segs:
            return
        self.counts["bursts"] += 1
        env = np.concatenate(segs)
        level = self.burst_pow / max(self.npow, 1)
        self.level_db = 10 * math.log10(max(level, 1e-20))
        snr = 10 * math.log10(max(level / max(self.floor or 1e-14, 1e-14) - 1.0, 1e-3))
        self._decode(env, now if now is not None else time.time(), self.level_db, snr)

    def _decode(self, env: np.ndarray, now: float, level_db: float, snr_db: float) -> None:
        cands = []
        base = 0
        for seg in split_by_carrier(env, self.fs):
            for c in demod_burst(seg, self.fs):
                c["bit"] += base
                cands.append(c)
            base += int(seg.size / (self.fs / BAUD)) + 100
        if not cands:
            return
        # group candidates by start bit (same block found with several clock phases)
        cands.sort(key=lambda c: c["bit"])
        groups: list[list[dict]] = []
        for c in cands:
            if groups and abs(c["bit"] - groups[-1][0]["bit"]) <= 3:
                groups[-1].append(c)
            else:
                groups.append([c])
        for g in groups:
            best = None
            best_bad = None
            for c in sorted(g, key=lambda c: -c["quality"]):
                body, ok, nfix = check_block(c["raw"], c["soft"])
                if body is None:
                    continue
                if ok:
                    best = (c, body, nfix)
                    break
                if best_bad is None:
                    best_bad = (c, body, nfix)
            if best is None:
                if best_bad is not None:
                    self.counts["crc_errors"] += 1
                    c, body, nfix = best_bad
                    nbad = sum(1 for x in body if not parity_ok(x))
                    if nbad <= 2:
                        self._emit(body, False, 0, now, level_db, snr_db)
                continue
            c, body, nfix = best
            if nfix:
                self.counts["corrected"] += 1
            self._emit(body, True, nfix, now, level_db, snr_db)

    def _emit(self, body: bytes, ok: bool, nfix: int, now: float, level_db: float, snr_db: float) -> None:
        f = parse_block(body)
        if f is None:
            return
        if ok:
            self.counts["messages"] += 1
        f.update(time=now, freq=self.freq, channel=self.index, crc_ok=ok, corrected_bits=nfix,
                 level_db=round(level_db, 1), snr_db=round(snr_db, 1),
                 label_name=labels.label_name(f["label"]),
                 parsed=labels.parse(f["label"], f["text"]) if ok else {})
        self.messages.append(f)
        self.last_t = now


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class AcarsReceiver:
    """ACARS receiver for several channels inside the HackRF's IQ stream.

    channels: [{"freq": Hz (reported), "freq_offset": Hz from the IQ centre}, ...]
    process(iq) (radio thread) only copies the block onto a queue; a worker
    thread channelizes and decodes.  threaded=False decodes inside process()."""

    MAX_QUEUE_BYTES = 128 << 20

    def __init__(self, fs: float, channels: list[dict], threaded: bool = True):
        if not channels:
            raise ValueError("no channels")
        self.fs = float(fs)
        for c in channels:
            if abs(float(c.get("freq_offset", 0.0))) > 0.48 * self.fs:
                raise ValueError(f"channel {c.get('freq')} is outside the tuned band")
        self.chz = Channelizer(fs, [float(c.get("freq_offset", 0.0)) for c in channels])
        self.channels = [_Channel(self.chz.fs_out, c, i) for i, c in enumerate(channels)]
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: deque = deque()
        self._q_bytes = 0
        self._msgs: list[dict] = []
        self._busy = False
        self._stop = False
        self.dropped = 0
        self._cpu = 0.0
        self._cpu_q = 0.0
        self._sig_s = 0.0
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._run, name="acars", daemon=True)
            self._thread.start()

    # ---- radio thread ------------------------------------------------------------
    def process(self, iq) -> None:
        if iq is None or len(iq) == 0 or self._stop:
            return
        if self._thread is None:
            self._work(np.asarray(iq, np.complex64))
            return
        t0 = time.thread_time()
        x = np.array(iq, dtype=np.complex64, copy=True)
        with self._lock:
            self._q.append(x)
            self._q_bytes += x.nbytes
            if self._q_bytes > self.MAX_QUEUE_BYTES:
                while self._q and self._q_bytes > self.MAX_QUEUE_BYTES // 2:
                    it = self._q.popleft()
                    if isinstance(it, np.ndarray):
                        self._q_bytes -= it.nbytes
                        self.dropped += 1
                self._q.appendleft("gap")
            self._cpu_q += time.thread_time() - t0
            self._cv.notify()

    def gap(self) -> None:
        """Samples were lost (or the radio retuned) before the next block."""
        if self._stop:
            return
        if self._thread is None:
            self._do_gap()
            return
        with self._lock:
            self._q.append("gap")
            self._cv.notify()

    def _do_gap(self) -> None:
        self.chz.reset()
        for ch in self.channels:
            ch.gap()
        self._collect()

    # ---- worker --------------------------------------------------------------------
    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    self._cv.wait(0.5)
                if self._stop:
                    self._busy = False
                    self._cv.notify_all()
                    return
                item = self._q.popleft()
                if isinstance(item, np.ndarray):
                    self._q_bytes -= item.nbytes
                self._busy = True
            try:
                if isinstance(item, str):
                    self._do_gap()
                else:
                    self._work(item)
            except Exception:                    # never let one bad block kill the receiver
                import traceback
                traceback.print_exc()
                self._do_gap()

    def _work(self, x: np.ndarray) -> None:
        t0 = time.thread_time()
        now = time.time()
        y = self.chz.process(x)
        self._cpu += time.thread_time() - t0
        if y.shape[1]:
            for i, ch in enumerate(self.channels):
                ch.feed(y[i], now)
        self._sig_s += x.size / self.fs
        self._collect()

    def _collect(self) -> None:
        out = []
        for ch in self.channels:
            if ch.messages:
                out += ch.messages
                ch.messages = []
        if out:
            out.sort(key=lambda m: m["time"])
            with self._lock:
                self._msgs += out

    # ---- GUI side ------------------------------------------------------------------
    def take_messages(self) -> list[dict]:
        with self._lock:
            out, self._msgs = self._msgs, []
        return out

    def flush(self, timeout: float = 30.0) -> None:
        """Wait until everything queued has been decoded (threaded mode); then close
        any burst still open (end of a recording)."""
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)
        self.gap()
        if self._thread is not None:
            t_end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < t_end:
                    self._cv.wait(0.05)

    def stats(self) -> dict:
        chans = []
        for ch in self.channels:
            d = dict(ch.counts)
            d.update(freq=ch.freq, freq_offset=ch.offset,
                     noise_db=round(10 * math.log10(ch.floor), 1) if ch.floor else None,
                     level_db=round(ch.level_db, 1) if ch.level_db is not None else None,
                     last_message=ch.last_t or None)
            chans.append(d)
        cpu = self._cpu + self._cpu_q + sum(c.cpu for c in self.channels)
        with self._lock:
            backlog = self._q_bytes / 8.0 / self.fs
        return {"channels": chans,
                "bursts": sum(c["bursts"] for c in chans),
                "messages": sum(c["messages"] for c in chans),
                "crc_errors": sum(c["crc_errors"] for c in chans),
                "corrected": sum(c["corrected"] for c in chans),
                "cpu_s_per_s": round(cpu / self._sig_s, 4) if self._sig_s > 0 else 0.0,
                "signal_s": round(self._sig_s, 2),
                "backlog_s": round(backlog, 3),
                "dropped_blocks": self.dropped,
                "fs": self.fs, "channel_rate": self.chz.fs_out}

    def close(self) -> None:
        """Stops the worker; process() and gap() do nothing afterwards."""
        self._stop = True
        if self._thread is not None:
            with self._cv:
                self._q.clear()
                self._q_bytes = 0
                self._cv.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None


# --------------------------------------------------------------------------
# Tracker (GUI side)
# --------------------------------------------------------------------------
class AcarsTracker:
    """Collects messages (newest first) and a per-aircraft summary.  Thread safe.

    Multi-block downlinks (ETB, then the next block of the same message number)
    are joined into one entry.  Positions come only from CRC-checked messages."""

    MAX_MESSAGES = 5000
    JOIN_S = 120.0

    def __init__(self):
        self.lock = threading.Lock()
        self.messages: deque = deque(maxlen=self.MAX_MESSAGES)
        self.aircraft: dict[str, dict] = {}
        self.stations: dict[str, dict] = {}
        self.version = 0
        self.seq = 0
        self.counts = {"messages": 0, "crc_failed": 0, "positions": 0, "uplinks": 0, "downlinks": 0}

    def clear(self) -> None:
        with self.lock:
            self.messages.clear()
            self.aircraft.clear()
            self.stations.clear()
            self.counts = dict.fromkeys(self.counts, 0)
            self.version += 1

    def handle(self, msg: dict) -> dict:
        m = dict(msg)
        m.setdefault("time", time.time())
        m.setdefault("parsed", {})
        m.setdefault("label_name", labels.label_name(m.get("label", "")))
        with self.lock:
            ok = bool(m.get("crc_ok", True))
            self.counts["messages" if ok else "crc_failed"] += 1
            if ok:
                self.counts["downlinks" if m.get("direction") == "air->ground" else "uplinks"] += 1
                if (m.get("parsed") or {}).get("kind") == "position":
                    self.counts["positions"] += 1
            joined = self._join(m)
            if joined is not None:
                self.version += 1
                return joined
            self.seq += 1
            m["seq"] = self.seq
            m["rev"] = 0
            self.messages.appendleft(m)
            if ok:
                self._update_aircraft(m)
            self.version += 1
        return m

    def _join(self, m: dict) -> dict | None:
        if not m.get("msg_no") or m.get("direction") != "air->ground":
            return None
        for prev in list(self.messages)[:50]:
            if prev.get("registration") == m.get("registration") and prev.get("label") == m.get("label") \
                    and prev.get("end") == "ETB" and str(prev.get("msg_no", ""))[:3] == str(m["msg_no"])[:3] \
                    and prev.get("msg_no") != m.get("msg_no") and m["time"] - prev["time"] < self.JOIN_S:
                prev["text"] = (prev.get("text") or "") + (m.get("text") or "")
                prev["end"] = m.get("end")
                prev["msg_no"] = m.get("msg_no")
                prev["crc_ok"] = bool(prev.get("crc_ok", True) and m.get("crc_ok", True))
                prev["time_last"] = m["time"]
                prev["blocks"] = prev.get("blocks", 1) + 1
                prev["rev"] = prev.get("rev", 0) + 1
                prev["parsed"] = labels.parse(prev.get("label", ""), prev["text"]) if prev["crc_ok"] else {}
                if prev["crc_ok"]:
                    self._update_aircraft(prev)
                return prev
        return None

    def _update_aircraft(self, m: dict) -> None:
        p = m.get("parsed") or {}
        if p.get("kind") == "ground_station" and p.get("station"):
            self.stations[p["station"]] = {"station": p["station"], "lat": p["lat"], "lon": p["lon"],
                                           "time": m["time"], "freq": m.get("freq")}
        reg = (m.get("registration") or "").strip()
        if not reg:
            return
        a = self.aircraft.get(reg)
        if a is None:
            a = self.aircraft[reg] = {"registration": reg, "flight": "", "first": m["time"], "messages": 0,
                                      "last": m["time"], "last_label": "", "last_text": "", "lat": None,
                                      "lon": None, "alt": None, "pos_time": None, "freq": None,
                                      "origin": "", "destination": "", "level_db": None}
        a["messages"] += 1
        a["last"] = m["time"]
        a["freq"] = m.get("freq")
        a["level_db"] = m.get("level_db")
        a["last_label"] = m.get("label", "")
        if m.get("text"):
            a["last_text"] = m["text"]
        if m.get("flight"):
            a["flight"] = m["flight"]
        if p.get("kind") == "position" and m.get("direction") == "air->ground":
            a["lat"], a["lon"] = p["lat"], p["lon"]
            a["alt"] = p.get("alt", a["alt"])
            a["pos_time"] = m["time"]
        if p.get("origin"):
            a["origin"] = p["origin"]
        if p.get("destination"):
            a["destination"] = p["destination"]

    def snapshot(self) -> dict:
        """{"messages": newest first, "aircraft": most recently heard first,
        "stations": ground stations from squitters}, all copies."""
        with self.lock:
            msgs = [dict(m) for m in self.messages]
            ac = sorted((dict(a) for a in self.aircraft.values()), key=lambda a: -a["last"])
            st = [dict(v) for v in self.stations.values()]
        return {"messages": msgs, "aircraft": ac, "stations": st}

    def positions(self, max_age_s: float | None = None) -> list[dict]:
        """Aircraft with a known position: registration, flight, lat, lon, alt, time."""
        now = time.time()
        with self.lock:
            out = [{"registration": a["registration"], "flight": a["flight"], "lat": a["lat"], "lon": a["lon"],
                    "alt": a["alt"], "time": a["pos_time"]}
                   for a in self.aircraft.values() if a["lat"] is not None
                   and (max_age_s is None or now - a["pos_time"] <= max_age_s)]
        return out
