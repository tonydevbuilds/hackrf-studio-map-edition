"""Wi-Fi (IEEE 802.11) management-frame receiver for raw 20 Msps HackRF IQ.

Drones that broadcast FAA / ASTM F3411 Remote ID over Wi-Fi put it in beacon
frames (vendor element FA:0B:BC type 0x0D), normally on 2.4 GHz channel 6
(2437 MHz) or 5 GHz channel 149 (5745 MHz). A beacon can go out at 1 Mb/s DSSS
(802.11b) or 6 Mb/s OFDM (802.11a/g), so both PHYs are decoded here:

* DSSS (802.11b): long preamble (128 scrambled-ones SYNC + SFD), PLCP header
  with CRC-16, PSDU at 1 Mb/s DBPSK or 2 Mb/s DQPSK. Barker-11 at 11 Mchip/s is
  matched-filtered directly at 20 Msps (one symbol = 20 samples), symbol timing is
  tracked through the packet, x^7+x^4+1 self-synchronising descrambler, FCS check.
  CCK (5.5/11 Mb/s) and the short preamble are not decoded.
* OFDM (802.11a/g legacy non-HT, all eight rates 6..54 Mb/s): delay-16
  autocorrelation STF detection, coarse (STF) + fine (LTF) CFO, LTF cross-correlation
  timing and channel estimate, SIGNAL field, pilot phase and sampling-drift tracking,
  max-log soft demapping with channel-state weighting, deinterleaving, depuncturing,
  K=7 (133/171) Viterbi, descrambling seeded from the SERVICE field, FCS check.
  HT / VHT / HE packets (QBPSK or repeated L-SIG after the legacy SIGNAL) are skipped.

`WifiReceiver.process()` runs on the radio thread. An energy gate (chunk power vs
a tracked noise floor) finds bursts; only bursts get the heavy processing. With
`management_only=True` a packet is dropped as soon as its frame-control byte says
it is not a management frame (OFDM: SIGNAL + the first data symbols; DSSS: the
first PSDU byte), and PSDUs over 1600 bytes are skipped. A burst that runs past
the end of a block is kept and finished with the next block.

The modulators (`modulate_dsss`, `modulate_ofdm`) only make test signals and the
simulator's signals; the app never sends these.
"""
from __future__ import annotations

import math
import zlib
from fractions import Fraction

import numpy as np
from scipy import signal as _signal
from scipy import special as _special

FS = 20e6

# ======================================================================================
# MAC helpers: FCS, management-frame parsing, beacon builder
# ======================================================================================
MGMT_KINDS = {
    0: "Association request", 1: "Association response", 2: "Reassociation request",
    3: "Reassociation response", 4: "Probe request", 5: "Probe response",
    6: "Timing advertisement", 8: "Beacon", 9: "ATIM", 10: "Disassociation",
    11: "Authentication", 12: "Deauthentication", 13: "Action", 14: "Action no ack",
}
# bytes of fixed fields before the tagged parameters
_MGMT_FIXED = {0: 4, 1: 6, 2: 10, 3: 6, 4: 0, 5: 12, 8: 12}


def fcs(data: bytes) -> bytes:
    """802.11 FCS (CRC-32, transmitted little-endian)."""
    return (zlib.crc32(data) & 0xFFFFFFFF).to_bytes(4, "little")


def _fcs_ok(psdu: bytes) -> bool:
    return len(psdu) >= 5 and zlib.crc32(psdu[:-4]) & 0xFFFFFFFF == int.from_bytes(psdu[-4:], "little")


def _mac_str(b: bytes) -> str:
    return ":".join(f"{x:02x}" for x in b)


def _mac_bytes(s: str) -> bytes:
    b = bytes(int(p, 16) for p in s.replace("-", ":").split(":"))
    if len(b) != 6:
        raise ValueError(f"bad MAC address {s!r}")
    return b


def iter_ies(ies: bytes):
    """Yield (element id, body) for each tagged parameter."""
    i = 0
    while i + 2 <= len(ies):
        eid, ln = ies[i], ies[i + 1]
        if i + 2 + ln > len(ies):
            break
        yield eid, ies[i + 2:i + 2 + ln]
        i += 2 + ln


def parse_mgmt(frame: bytes) -> dict | None:
    """Management frame (MAC header + body, FCS removed) -> dict, or None.

    Beacon (8) / probe response (5): "ies" are the tagged parameters after the 12
    fixed bytes. Action (13/14): "ies" is the action body (category, action, ...).
    """
    if len(frame) < 24:
        return None
    fc0 = frame[0]
    if fc0 & 0x03 or (fc0 >> 2) & 0x03:
        return None                       # protocol version != 0 or not a management frame
    sub = fc0 >> 4
    body = frame[24:]
    if sub in (13, 14):
        ies = body
    else:
        ies = body[_MGMT_FIXED.get(sub, 0):]
    ssid = ""
    if sub not in (13, 14) and not frame[1] & 0x40:
        for eid, val in iter_ies(ies):
            if eid == 0:
                ssid = val.decode("utf-8", "replace")
                break
    out = {"subtype": sub, "kind": MGMT_KINDS.get(sub, f"Management {sub}"),
           "da": _mac_str(frame[4:10]), "sa": _mac_str(frame[10:16]), "bssid": _mac_str(frame[16:22]),
           "seq": int.from_bytes(frame[22:24], "little") >> 4, "ssid": ssid, "ies": bytes(ies)}
    if sub in (5, 8) and len(body) >= 12:
        out["timestamp_us"] = int.from_bytes(body[0:8], "little")
        out["interval_tu"] = int.from_bytes(body[8:10], "little")
        out["capability"] = int.from_bytes(body[10:12], "little")
    return out


def build_beacon(bssid: str, ssid: str, extra_ies: bytes = b"", seq: int = 0, channel: int = 6) -> bytes:
    """A complete beacon frame including FCS (for tests and the simulator)."""
    a = _mac_bytes(bssid)
    hdr = bytes([0x80, 0x00, 0x00, 0x00]) + b"\xff" * 6 + a + a + (((seq & 0xFFF) << 4).to_bytes(2, "little"))
    interval = 100                                       # TU (102.4 ms)
    fixed = (int(seq) * interval * 1024 & (2 ** 64 - 1)).to_bytes(8, "little") \
        + interval.to_bytes(2, "little") + (0x0001).to_bytes(2, "little")   # ESS
    s = ssid.encode("utf-8")[:32]
    ies = bytes([0, len(s)]) + s
    if channel <= 14:            # 2.4 GHz: 1, 2, 5.5, 11 (basic) + 6, 9, 12, 18 Mb/s
        ies += bytes([1, 8, 0x82, 0x84, 0x8B, 0x96, 0x0C, 0x12, 0x18, 0x24])
        ies += bytes([3, 1, channel & 0xFF])
    else:                        # 5 GHz: OFDM rates, 6/12/24 basic
        ies += bytes([1, 8, 0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C])
        ies += bytes([3, 1, channel & 0xFF])
    frame = hdr + fixed + ies + bytes(extra_ies)
    return frame + fcs(frame)


# ======================================================================================
# Shared bit helpers
# ======================================================================================
def _bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little")


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, np.uint8), bitorder="little").tobytes()


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-6:
        return x
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    return _signal.resample_poly(x, fr.numerator, fr.denominator)


# ======================================================================================
# OFDM (802.11a/g legacy) tables
# ======================================================================================
_PILOT_K = np.array([-21, -7, 7, 21])
_PILOT_V = np.array([1.0, 1.0, 1.0, -1.0])
_DATA_K = np.array([k for k in range(-26, 27) if k not in (0, -21, -7, 7, 21)])
_DATA_BINS = _DATA_K % 64
_PILOT_BINS = _PILOT_K % 64
_USED_BINS = np.arange(-26, 27)[np.arange(-26, 27) != 0] % 64

# long training sequence L_{-26..26} (802.11a OFDM PLCP preamble)
_LTF_SEQ = [1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
            1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1]
_LTF_F = np.zeros(64)
_LTF_F[np.arange(-26, 27) % 64] = _LTF_SEQ
# short training sequence S_{-26..26} * sqrt(13/6)
_STF_F = np.zeros(64, complex)
for _k, _v in {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}.items():
    _STF_F[_k % 64] = _v * (1 + 1j) * math.sqrt(13 / 6)
# time domain with the normalisation of the standard's annex example (numpy ifft, 1/64)
_LTF_T = np.fft.ifft(_LTF_F)
_STF_T = np.fft.ifft(_STF_F)
_LTF_REF = _LTF_T.astype(np.complex64)
_LTF_NORM = float(np.sqrt(np.sum(np.abs(_LTF_T) ** 2)))

# rate -> (RATE field R1..R4 with R1 as MSB, bits per subcarrier, code rate num, den)
OFDM_RATES = {6: (0b1101, 1, 1, 2), 9: (0b1111, 1, 3, 4), 12: (0b0101, 2, 1, 2), 18: (0b0111, 2, 3, 4),
              24: (0b1001, 4, 1, 2), 36: (0b1011, 4, 3, 4), 48: (0b0001, 6, 2, 3), 54: (0b0011, 6, 3, 4)}
_RATE_BY_CODE = {v[0]: r for r, v in OFDM_RATES.items()}


def _rate_params(rate: int) -> tuple[int, int, int, int, int]:
    code, nbpsc, num, den = OFDM_RATES[rate]
    ncbps = 48 * nbpsc
    return code, nbpsc, ncbps, ncbps * num // den, den


def _interleave_perm(ncbps: int, nbpsc: int) -> np.ndarray:
    """j[k]: position after both interleaver permutations of coded bit k (802.11a interleaver)."""
    k = np.arange(ncbps)
    i = (ncbps // 16) * (k % 16) + k // 16
    s = max(nbpsc // 2, 1)
    return s * (i // s) + (i + ncbps - (16 * i) // ncbps) % s


_PERM = {nb: _interleave_perm(48 * nb, nb) for nb in (1, 2, 4, 6)}


def _lfsr(seed: int, n: int) -> np.ndarray:
    """Scrambler x^7+x^4+1 output sequence; seed bits x1..x7 written MSB first."""
    x = [(seed >> (6 - i)) & 1 for i in range(7)]
    out = np.empty(min(n, 127), np.uint8)
    for i in range(out.size):
        fb = x[6] ^ x[3]
        out[i] = fb
        x = [fb] + x[:6]
    if n > 127:
        out = np.resize(out, n)        # the sequence repeats every 127 bits
    return out


_SCR127 = _lfsr(0x7F, 127)                       # all-ones seed
_SCR_EXT = np.concatenate((_SCR127, _SCR127[:6]))
_SCR_POS = {}
for _i in range(127):
    _SCR_POS[int(np.packbits(_SCR_EXT[_i:_i + 7], bitorder="little")[0])] = _i
_POLARITY = 1.0 - 2.0 * _SCR127                  # pilot polarity p_0..p_126

# convolutional code K=7, g0 = 133, g1 = 171 (octal); taps on b[n], b[n-1], ... b[n-6]
_G0 = np.array([1, 0, 1, 1, 0, 1, 1], np.int32)
_G1 = np.array([1, 1, 1, 1, 0, 0, 1], np.int32)


def _conv_encode(bits: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, np.int32)
    a = np.convolve(b, _G0)[:b.size] & 1
    c = np.convolve(b, _G1)[:b.size] & 1
    return np.stack((a, c), 1).ravel().astype(np.uint8)


# puncturing: mother code pattern length and the positions kept (A0 B0 A1 [B1] ...)
_PUNCT = {2: None, 3: (4, [0, 1, 2]), 4: (6, [0, 1, 2, 5])}


def _puncture(coded: np.ndarray, den: int) -> np.ndarray:
    p = _PUNCT[den]
    if p is None:
        return coded
    return coded.reshape(-1, p[0])[:, p[1]].ravel()


def _depuncture(llr: np.ndarray, den: int) -> np.ndarray:
    p = _PUNCT[den]
    if p is None:
        return llr
    m = llr.size // len(p[1])
    out = np.zeros((m, p[0]), np.float32)
    out[:, p[1]] = llr[:m * len(p[1])].reshape(m, len(p[1]))
    return out.ravel()


def _viterbi_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """+-1 coded bits of every 6-step trellis path s -> s'.

    State = the last six input bits, bit 0 the newest. With memory 6, any state is
    reached from any other in exactly six steps along a unique path, so six trellis
    stages collapse into one 64x64 add-compare-select (still exact ML decoding).
    Returns the full (12, 4096) table (column s' * 64 + s) and its two halves:
    steps 0-2 depend only on (s, s' >> 3) -> (6, 512) at column (s' >> 3) * 64 + s;
    steps 3-5 only on (s & 7, s')        -> (6, 512) at column s' * 8 + (s & 7).
    """
    sp, s0 = np.divmod(np.arange(4096), 64)
    h = np.zeros((4096, 12), np.int64)               # register history, oldest first
    for i in range(6):
        h[:, 5 - i] = (s0 >> i) & 1
        h[:, 11 - i] = (sp >> i) & 1
    out = np.zeros((4096, 12))
    for j in range(6):
        inp, p1, p2, p3, p5, p6 = h[:, 6 + j], h[:, 5 + j], h[:, 4 + j], h[:, 3 + j], h[:, 1 + j], h[:, j]
        out[:, 2 * j] = inp ^ p2 ^ p3 ^ p5 ^ p6
        out[:, 2 * j + 1] = inp ^ p1 ^ p2 ^ p3 ^ p6
    full = (2.0 * out - 1.0).T.astype(np.float32)
    ta = np.zeros((6, 512), np.float32)
    tb = np.zeros((6, 512), np.float32)
    ta[:, (sp >> 3) * 64 + s0] = full[:6]
    tb[:, sp * 8 + (s0 & 7)] = full[6:]
    return full, ta, tb


_VT, _VTA, _VTB = _viterbi_tables()
_AR64_64 = np.arange(64) * 64
_SHIFTS6 = np.arange(5, -1, -1)


def viterbi_decode(llr: np.ndarray, n_bits: int, terminated: bool = True) -> np.ndarray:
    """Soft-decision Viterbi for the 802.11 K=7 rate-1/2 code (no BLAS: single-threaded).

    `llr`: mother-code soft values A0 B0 A1 B1 ... (positive = 1, 0 = erased).
    Returns `n_bits` decoded bits; `terminated` forces the end state to zero.
    """
    nb = -(-n_bits // 6)
    v = np.zeros(nb * 12, np.float32)
    k = min(2 * n_bits, llr.size)
    v[:k] = llr[:k]
    v = v.reshape(nb, 12)
    m = np.full(64, -1e9, np.float32)
    m[0] = 0.0
    sur = np.empty((nb, 64), np.intp)
    t = np.empty((64, 64), np.float32)
    tf = t.ravel()
    for c0 in range(0, nb, 256):
        vc = v[c0:c0 + 256]
        kk = vc.shape[0]
        ba = vc[:, 0, None] * _VTA[0]
        bb = vc[:, 6, None] * _VTB[0]
        for j in range(1, 6):
            ba += vc[:, j, None] * _VTA[j]
            bb += vc[:, 6 + j, None] * _VTB[j]
        # [block, s' >> 3, s' & 7, s >> 3, s & 7] -> [block, s', s]
        bm = (ba.reshape(kk, 8, 1, 8, 8) + bb.reshape(kk, 8, 8, 1, 8)).reshape(kk, 64, 64)
        for b in range(kk):
            np.add(bm[b], m, out=t)
            p = sur[c0 + b]
            t.argmax(1, out=p)
            m = tf[p + _AR64_64]
            if b & 15 == 15:
                m -= m.max()
    s = 0 if terminated else int(m.argmax())
    states = np.empty(nb, np.intp)
    for b in range(nb - 1, -1, -1):
        states[b] = s
        s = sur[b, s]
    return ((states[:, None] >> _SHIFTS6) & 1).astype(np.uint8).ravel()[:n_bits]


# constellations: Gray mapped, unit average power (BPSK bit 1 -> +1)
_QAM16 = np.array([-3, -1, 3, 1], float)                    # index b0 b1
_QAM64 = np.array([-7, -5, -1, -3, 7, 5, 1, 3], float)      # index b0 b1 b2
_KMOD = {1: 1.0, 2: 1 / math.sqrt(2), 4: 1 / math.sqrt(10), 6: 1 / math.sqrt(42)}


def _map_bits(bits: np.ndarray, nbpsc: int) -> np.ndarray:
    b = np.asarray(bits, np.int64).reshape(-1, nbpsc)
    if nbpsc == 1:
        return (2.0 * b[:, 0] - 1.0).astype(complex)
    if nbpsc == 2:
        i, q = 2.0 * b[:, 0] - 1.0, 2.0 * b[:, 1] - 1.0
    elif nbpsc == 4:
        i, q = _QAM16[b[:, 0] * 2 + b[:, 1]], _QAM16[b[:, 2] * 2 + b[:, 3]]
    else:
        i, q = _QAM64[b[:, 0] * 4 + b[:, 1] * 2 + b[:, 2]], _QAM64[b[:, 3] * 4 + b[:, 4] * 2 + b[:, 5]]
    return (i + 1j * q) * _KMOD[nbpsc]


def _soft_demap(z: np.ndarray, g: np.ndarray, nbpsc: int) -> np.ndarray:
    """Max-log LLRs (positive = 1). z = Y * conj(H) (phase corrected), g = |H|^2."""
    i, q = z.real, z.imag
    if nbpsc == 1:
        return i.reshape(i.shape[0], -1)
    if nbpsc == 2:
        parts = (i, q)
    elif nbpsc == 4:
        c = 2.0 * _KMOD[4] * g
        parts = (i, c - np.abs(i), q, c - np.abs(q))
    else:
        c4, c2 = 4.0 * _KMOD[6] * g, 2.0 * _KMOD[6] * g
        ai, aq = np.abs(i), np.abs(q)
        parts = (i, c4 - ai, c2 - np.abs(ai - c4), q, c4 - aq, c2 - np.abs(aq - c4))
    return np.stack(parts, -1).reshape(z.shape[0], -1)


# ======================================================================================
# OFDM modulator (tests / simulator)
# ======================================================================================
def _signal_bits(rate: int, length: int) -> np.ndarray:
    code = OFDM_RATES[rate][0]
    b = [(code >> (3 - i)) & 1 for i in range(4)] + [0] + [(length >> i) & 1 for i in range(12)]
    b += [sum(b) & 1] + [0] * 6
    return np.array(b, np.uint8)


def _ofdm_tx_bits(psdu: bytes, rate: int, seed: int) -> dict:
    """Every intermediate stage of the DATA field, for the modulator and tests."""
    _, nbpsc, ncbps, ndbps, den = _rate_params(rate)
    n = len(psdu)
    nsym = -(-(16 + 8 * n + 6) // ndbps)
    bits = np.zeros(nsym * ndbps, np.uint8)
    bits[16:16 + 8 * n] = _bytes_to_bits(psdu)
    scr = bits ^ _lfsr(seed, bits.size)
    scr[16 + 8 * n:16 + 8 * n + 6] = 0                       # tail bits are zeroed after scrambling
    coded = _puncture(_conv_encode(scr), den)
    inter = np.empty((nsym, ncbps), np.uint8)
    inter[:, _PERM[nbpsc]] = coded.reshape(nsym, ncbps)
    return {"bits": bits, "scrambled": scr, "coded": coded, "interleaved": inter.ravel(),
            "symbols": _map_bits(inter.ravel(), nbpsc).reshape(nsym, 48), "nsym": nsym}


def _ofdm_signal_stages(rate: int, length: int) -> dict:
    bits = _signal_bits(rate, length)
    coded = _conv_encode(bits)
    inter = np.empty(48, np.uint8)
    inter[_PERM[1]] = coded
    return {"bits": bits, "coded": coded, "interleaved": inter, "symbols": _map_bits(inter, 1)}


def _ofdm_freq(data48: np.ndarray, sym_index0: int) -> np.ndarray:
    """(n, 48) data constellation -> (n, 64) subcarriers with pilots."""
    n = data48.shape[0]
    f = np.zeros((n, 64), complex)
    f[:, _DATA_BINS] = data48
    f[:, _PILOT_BINS] = _POLARITY[(sym_index0 + np.arange(n)) % 127][:, None] * _PILOT_V
    return f


def _ofdm_waveform(psdu: bytes, rate: int, seed: int) -> np.ndarray:
    """Complete PPDU at 20 Msps, annex normalisation, with the standard's edge windowing."""
    data = _ofdm_tx_bits(psdu, rate, seed)
    sig = _ofdm_signal_stages(rate, len(psdu))
    freq = np.vstack((_ofdm_freq(sig["symbols"][None, :], 0), _ofdm_freq(data["symbols"], 1)))
    t = np.fft.ifft(freq, axis=1)
    fields = [np.tile(_STF_T, 3)[:160], np.concatenate((_LTF_T[32:], _LTF_T, _LTF_T))]
    exts = [_STF_T[0], _LTF_T[0]]
    for row in t:
        fields.append(np.concatenate((row[48:], row)))
        exts.append(row[0])
    out = np.concatenate(fields + [np.zeros(1)])
    out[0] *= 0.5
    pos = 0
    for f, e in zip(fields, exts):          # T_TR = 100 ns windowing: one overlapping half sample
        pos += f.size
        out[pos] = 0.5 * out[pos] + 0.5 * e
    return out


def modulate_ofdm(frame_with_fcs: bytes, rate_mbps: int = 6, fs: float = 20e6) -> np.ndarray:
    """802.11a/g legacy PPDU (complex64 at 0 Hz, RMS about 0.3). For tests / simulator."""
    rate = int(rate_mbps)
    if rate not in OFDM_RATES:
        raise ValueError(f"unsupported OFDM rate {rate_mbps}")
    seed = zlib.crc32(bytes(frame_with_fcs)) % 127 + 1       # any non-zero scrambler seed
    x = _ofdm_waveform(bytes(frame_with_fcs), rate, seed) * (0.3 * 64 / math.sqrt(52))
    return _resample(x, FS, fs).astype(np.complex64)


# ======================================================================================
# DSSS (802.11b long preamble) tables and modulator
# ======================================================================================
BARKER = np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1], float)
_SFD_BITS = _bytes_to_bits(bytes([0xA0, 0xF3]))        # F3A0h sent LSB first
_DSSS_SIGNAL = {10: 1.0, 20: 2.0, 55: 5.5, 110: 11.0}  # SIGNAL field (100 kb/s units)
_DQPSK_PHASE = {(0, 0): 0.0, (0, 1): math.pi / 2, (1, 1): math.pi, (1, 0): -math.pi / 2}


def plcp_crc16(bits) -> np.ndarray:
    """PLCP header CRC-16 (CCITT, preset ones, ones complement), 16 bits x^15 first."""
    reg = 0xFFFF
    for b in bits:
        fb = ((reg >> 15) & 1) ^ int(b)
        reg = (reg << 1) & 0xFFFF
        if fb:
            reg ^= 0x1021
    reg ^= 0xFFFF
    return np.array([(reg >> (15 - i)) & 1 for i in range(16)], np.uint8)


def _dsss_header_bits(rate: float, n_bytes: int) -> np.ndarray:
    sig = {1.0: 10, 2.0: 20}[float(rate)]
    length_us = n_bytes * 8 if rate == 1.0 else n_bytes * 4
    b = np.concatenate((_bytes_to_bits(bytes([sig, 0x00])), _bytes_to_bits(length_us.to_bytes(2, "little"))))
    return np.concatenate((b, plcp_crc16(b)))


def _dsss_scramble(bits: np.ndarray, seed: int = 0b1101100) -> np.ndarray:
    """Self-synchronising scrambler s[n] = d[n] ^ s[n-4] ^ s[n-7]; seed = z1..z7 (z1 newest)."""
    z = [(seed >> (6 - i)) & 1 for i in range(7)]       # z[0] = z1 = s[n-1]
    out = np.empty(len(bits), np.uint8)
    for i, d in enumerate(bits):
        s = int(d) ^ z[3] ^ z[6]
        out[i] = s
        z = [s] + z[:6]
    return out


def _dsss_descramble(s: np.ndarray) -> np.ndarray:
    """d[n] = s[n] ^ s[n-4] ^ s[n-7]; the first 7 outputs are not valid."""
    s = np.asarray(s, np.uint8)
    d = s.copy()
    d[4:] ^= s[:-4]
    d[7:] ^= s[:-7]
    return d


def _chips_to_wave(chips: np.ndarray, fs: float) -> np.ndarray:
    """11 Mchip/s chips -> band-limited waveform at fs (rectangular chips, ideal low-pass)."""
    return _resample(np.repeat(chips, 2), 22e6, fs)


def modulate_dsss(frame_with_fcs: bytes, rate_mbps: float = 1.0, fs: float = 20e6) -> np.ndarray:
    """802.11b long-preamble PPDU at 1 (DBPSK) or 2 (DQPSK) Mb/s, complex64 at 0 Hz."""
    rate = float(rate_mbps)
    if rate not in (1.0, 2.0):
        raise ValueError("DSSS modulator supports 1 and 2 Mb/s")
    psdu = _bytes_to_bits(bytes(frame_with_fcs))
    pre = np.concatenate((np.ones(128, np.uint8), _SFD_BITS, _dsss_header_bits(rate, len(frame_with_fcs))))
    s = _dsss_scramble(np.concatenate((pre, psdu)))
    dphi = np.where(s[:192] == 1, math.pi, 0.0)
    if rate == 1.0:
        dphi = np.concatenate((dphi, np.where(s[192:] == 1, math.pi, 0.0)))
    else:
        d = s[192:].reshape(-1, 2)
        dphi = np.concatenate((dphi, np.array([_DQPSK_PHASE[(int(a), int(b))] for a, b in d])))
    sym = np.exp(1j * np.cumsum(dphi))
    x = _chips_to_wave((sym[:, None] * BARKER[None, :]).ravel(), fs)
    return (x / max(1.0, float(np.abs(x).max()))).astype(np.complex64)


def _barker_template() -> np.ndarray:
    """One 1 us period (20 samples) of the band-limited Barker waveform, unit energy."""
    w = _chips_to_wave(np.tile(BARKER, 16).astype(complex), FS).real
    t = w[160:180].astype(np.float64)
    return (t / np.sqrt(np.sum(t * t))).astype(np.float32)


_BARKER_TPL = _barker_template()

# ======================================================================================
# Receiver
# ======================================================================================
_CH = 32                                              # energy-gate chunk (1.6 us)
_GATE_P = 0.05                                        # noise floor = 5th percentile of chunk energies:
_GATE_Q = float(_special.gammaincinv(_CH, _GATE_P))   # ... works until the channel is ~90 % busy
_MAX_TAIL = 300_000                                   # 15 ms: longest burst carried to the next block
_NONE, _FOUND, _FAIL, _MORE = 0, 1, 2, 3
_BO = 3                                               # FFT window back-off into the cyclic prefix
_STF_L = 48


class WifiReceiver:
    """802.11 receiver for 20 Msps IQ blocks. Calls on_frame(dict) for each good frame.

    frame dict: {"phy": "DSSS"|"OFDM", "rate_mbps": 1.0, "frame": <MAC header + body,
    FCS removed>, "rssi_db": dBFS, "cfo_hz": carrier offset}.
    """

    def __init__(self, on_frame, management_only: bool = True):
        self.on_frame = on_frame
        self.management_only = bool(management_only)
        self.max_psdu = 1600 if self.management_only else 4095
        self.frames = 0
        self.fcs_errors = 0
        self._tail: np.ndarray | None = None
        self._skip = 0                        # samples of the next block that belong to a skipped packet
        self._floor: float | None = None
        self._dc: complex | None = None

    # ---- public --------------------------------------------------------------------------
    def reset(self) -> None:
        """Forget carried-over samples and the noise / DC estimates (retune, gap)."""
        self._tail = None
        self._skip = 0
        self._floor = None
        self._dc = None

    def gap(self) -> None:
        """Samples were dropped before the next block: drop the partial burst only."""
        self._tail = None
        self._skip = 0

    def process(self, iq, fs, center_hz) -> None:
        if abs(float(fs) - FS) > 1.0:
            self._tail = None                 # only 20 Msps is supported
            self._skip = 0
            return
        x = np.asarray(iq)
        if x.size == 0:
            return
        if x.dtype != np.complex64:
            x = x.astype(np.complex64)
        dc = complex(x[::8].mean())
        self._dc = dc if self._dc is None else 0.7 * self._dc + 0.3 * dc
        xs = x - np.complex64(self._dc)
        tail = self._tail
        self._tail = None
        nt = 0 if tail is None else tail.size
        buf = xs if tail is None else np.concatenate((tail, xs))
        self._run(buf, nt)

    # ---- energy gate -----------------------------------------------------------------------
    def _run(self, buf: np.ndarray, nt: int) -> None:
        n = buf.size
        nch = n // _CH
        if nch < 64:
            if self._skip:
                drop = min(self._skip, n)
                self._skip -= drop
                buf = buf[drop:]
            self._tail = buf.copy() if 0 < buf.size < _MAX_TAIL else None
            return
        v = buf[:nch * _CH].view(np.float32).reshape(nch, 2 * _CH)
        p = np.einsum("ij,ij->i", v, v)
        newp = p[min(nt // _CH, nch - 16):]
        if newp.size >= 256 or self._floor is None:
            k = int(newp.size * _GATE_P)
            est = float(np.partition(newp, k)[k]) / _GATE_Q * _CH
            if self._floor is None or est < self._floor:
                self._floor = est             # falls at once, rises with a ~100 ms time constant
            else:
                self._floor += (1.0 - math.exp(-newp.size * _CH / 2e6)) * (est - self._floor)
        floor = max(self._floor, 1e-30)
        # active chunk: 3-chunk mean > +3 dB, or (weak DSSS) 16-chunk mean > +1.3 dB
        cp = np.concatenate(([0.0], np.cumsum(p, dtype=np.float64)))
        act = np.zeros(nch, bool)
        act[1:-1] = cp[3:] - cp[:-3] > 3 * 2.0 * floor
        act[8:nch - 7] |= cp[16:] - cp[:-16] > 16 * 1.35 * floor
        d = np.diff(act.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        if starts.size > 1:
            g = starts[1:] - ends[:-1] > 2
            starts = starts[np.concatenate(([True], g))]
            ends = ends[np.concatenate((g, [True]))]
        consumed = min(self._skip, n)
        self._skip = 0
        keep = None
        for s, e in zip(starts.tolist(), ends.tolist()):
            open_ = e >= nch - 10             # still going (the 16-chunk mean cannot see the last chunks)
            if not open_ and e - s < 6:
                continue
            bs = max(s * _CH - 96, consumed, 0)
            be = n if open_ else min(e * _CH + 96, n)
            if be <= bs:
                continue
            st, nxt = self._burst(buf, bs, be, open_)
            if st == _MORE:
                keep = nxt
                break
            consumed = max(consumed, nxt if open_ else max(nxt, be))
        if keep is None or n - keep > _MAX_TAIL:
            keep = max(nch * _CH, consumed)             # only the partial chunk at the end
        if keep < n:
            self._tail = buf[keep:].copy()
        else:
            self._skip = min(keep - n, _MAX_TAIL)       # a skipped packet runs into the next block

    def _burst(self, buf: np.ndarray, bs: int, be: int, open_: bool) -> tuple[int, int]:
        """Find and decode the packets of one burst. Returns (status, where the burst was left)."""
        n = buf.size
        pos = bs
        fresh = True                          # pos is at the start of the burst or right after a packet
        for _ in range(64):
            if open_ and n - pos < 9000:
                return _MORE, pos             # too little of it yet: decide with the next block
            if be - pos < 320:
                break
            st, nxt = self._ofdm(buf, pos, min(pos + 1200, be))
            if st == _MORE:
                return st, nxt
            if st == _FOUND:
                pos, fresh = max(nxt, pos + 1), True
                continue
            if fresh and be - pos >= 3000:
                st2, nxt2 = self._dsss(buf, pos, be)
                if st2 == _MORE:
                    return st2, nxt2
                if st2 == _FOUND:
                    pos = max(nxt2, pos + 1)
                    continue
                if st2 == _FAIL:
                    pos, fresh = max(nxt2, pos + 1), False
                    continue
            fresh = False                     # keep looking for an OFDM preamble further in
            pos = max(nxt, pos + 1) if st == _FAIL else pos + 1100
        return _NONE, max(pos, be)

    # ---- OFDM ----------------------------------------------------------------------------------
    def _ofdm(self, buf: np.ndarray, a: int, b: int) -> tuple[int, int]:
        n = buf.size
        seg = buf[a:b + _STF_L + 16]
        if seg.size < _STF_L + 16 + 64:
            return _NONE, b
        x0 = seg[:-16]
        x1 = seg[16:]
        prod = (x0 * np.conj(x1)).astype(np.complex128)
        c = np.concatenate(([0j], np.cumsum(prod)))
        C = c[_STF_L:] - c[:-_STF_L]
        p0 = np.concatenate(([0.0], np.cumsum(x0.real.astype(np.float64) ** 2 + x0.imag.astype(np.float64) ** 2)))
        p1 = np.concatenate(([0.0], np.cumsum(x1.real.astype(np.float64) ** 2 + x1.imag.astype(np.float64) ** 2)))
        P0 = p0[_STF_L:] - p0[:-_STF_L]
        P1 = p1[_STF_L:] - p1[:-_STF_L]
        M = (C.real ** 2 + C.imag ** 2) / (P0 * P1 + 1e-30)
        above = M > 0.4
        if not above.any():
            return _NONE, b
        d = np.diff(above.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
        rs = np.flatnonzero(d == 1)
        re_ = np.flatnonzero(d == -1)
        good = np.flatnonzero(re_ - rs >= 32)
        if good.size == 0:
            return _NONE, b
        r0, r1 = int(rs[good[0]]), int(re_[good[0]])
        fail = (_FAIL, a + r1 + 64)
        f_c = -np.angle(C[r0:r1].sum()) / (2 * math.pi * 16)       # cycles / sample
        # ---- fine timing on the long training symbols
        s0 = a + r0 + 90
        s1 = a + r0 + 260
        if s1 + 128 > n:
            return _MORE, max(a + r0 - 200, 0)
        z = buf[s0:s1 + 128] * np.exp(-2j * math.pi * f_c * np.arange(s1 + 128 - s0)).astype(np.complex64)
        xc = np.abs(np.correlate(z, _LTF_REF, "valid"))
        met = xc[:-64] + xc[64:]
        i = int(met.argmax())
        e1 = float(np.vdot(z[i:i + 64], z[i:i + 64]).real)
        e2 = float(np.vdot(z[i + 64:i + 128], z[i + 64:i + 128]).real)
        rho = met[i] / (_LTF_NORM * (math.sqrt(e1) + math.sqrt(e2)) + 1e-30)
        if rho < 0.55:
            return fail
        f_f = -np.angle(np.vdot(z[i + 64:i + 128], z[i:i + 64])) / (2 * math.pi * 64)
        f = f_c + f_f
        t1 = s0 + i
        # ---- channel estimate + SIGNAL
        w0 = t1 - _BO
        if w0 < 0:
            return fail
        if t1 + 208 > n:
            return _MORE, max(t1 - 400, 0)
        dd = self._derot(buf, w0, 208 + 16, f, t1)
        y1 = np.fft.fft(dd[0:64])
        y2 = np.fft.fft(dd[64:128])
        h = 0.5 * (y1 + y2) * _LTF_F
        hp = h[_PILOT_BINS] * _PILOT_V
        hd = h[_DATA_BINS]
        g = (hd.real ** 2 + hd.imag ** 2)
        gm = float(g.mean())
        if gm <= 0:
            return fail
        ys = np.fft.fft(dd[144:208])
        ph = np.angle(np.sum(ys[_PILOT_BINS] * np.conj(hp)))
        zs = ys[_DATA_BINS] * np.conj(hd) * np.exp(-1j * ph)
        sig = viterbi_decode((zs.real / gm).astype(np.float32)[_PERM[1]], 24, terminated=False)
        code = int(sig[0]) << 3 | int(sig[1]) << 2 | int(sig[2]) << 1 | int(sig[3])
        if code not in _RATE_BY_CODE or sig[4] or int(sig[:18].sum()) & 1 or sig[18:].any():
            return fail
        rate = _RATE_BY_CODE[code]
        length = int(np.dot(sig[5:17].astype(np.int64), 1 << np.arange(12)))
        _, nbpsc, ncbps, ndbps, den = _rate_params(rate)
        nsym = -(-(16 + 8 * length + 6) // ndbps)
        end = t1 + 208 + 80 * nsym
        if length < 14 or length > self.max_psdu or (self.management_only and length < 28):
            return _FOUND, end
        # ---- first data symbols: HT/VHT/HE check and (management_only) frame control
        npre = min(nsym, max(2, -(-72 // ndbps)))
        if t1 + 208 + 80 * npre > n:
            return _MORE, max(t1 - 400, 0)
        dpre = self._derot(buf, t1 + 208, 80 * npre, f, t1)
        zpre, gpre = self._equalize(dpre, npre, 0, h, 0.0)
        if rate == 6:
            re_a = np.abs(zpre.real).sum(1)
            im_a = np.abs(zpre.imag).sum(1)
            if (im_a > 1.5 * re_a).any():
                return _FOUND, end              # QBPSK: HT-SIG / VHT-SIG-A follows L-SIG
            c0 = float(np.dot(zpre[0].real, zs.real))
            if c0 > 0.8 * math.sqrt(float(np.dot(zpre[0].real, zpre[0].real)) * float(np.dot(zs.real, zs.real))):
                return _FOUND, end              # RL-SIG repeats L-SIG: HE PPDU
        if self.management_only:
            llr = self._llr(zpre, gpre, nbpsc, gm, den)
            bits = viterbi_decode(llr, npre * ndbps, terminated=False)
            dsc = self._descramble(bits)
            if dsc is None:
                return _FOUND, end
            fc0 = int(_bits_to_bytes(dsc[16:24])[0])
            if fc0 & 0x0F:                      # version != 0 or type != management
                return _FOUND, end
        if end > n:
            return _MORE, max(t1 - 400, 0)
        # ---- whole DATA field
        dat = self._derot(buf, t1 + 208, 80 * nsym, f, t1)
        zz, gg = self._equalize(dat, nsym, 0, h, None)
        llr = self._llr(zz, gg, nbpsc, gm, den)
        bits = viterbi_decode(llr, 16 + 8 * length + 6, terminated=True)
        dsc = self._descramble(bits)
        if dsc is None:
            self.fcs_errors += 1
            return _FOUND, end
        psdu = _bits_to_bytes(dsc[16:16 + 8 * length])
        self._deliver("OFDM", float(rate), psdu, buf, t1 - 192, end, f * FS)
        return _FOUND, end

    @staticmethod
    def _derot(buf: np.ndarray, start: int, count: int, f: float, origin: int) -> np.ndarray:
        seg = buf[start:start + count]
        ph = (-2 * math.pi * f) * (np.arange(seg.size) + (start - origin))
        return seg * np.exp(1j * ph).astype(np.complex64)

    @staticmethod
    def _equalize(dat: np.ndarray, nsym: int, first: int, h: np.ndarray, eta: float | None):
        """FFT the data symbols, track common phase and sampling drift from the pilots.

        Returns z = Y * conj(H) (phase corrected, shape (nsym, 48)) and g = |H|^2.
        """
        idx = (80 * np.arange(nsym))[:, None] + np.arange(16 - _BO, 80 - _BO)[None, :]
        y = np.fft.fft(dat[idx], axis=1)
        hp = h[_PILOT_BINS] * _PILOT_V
        hd = h[_DATA_BINS]
        sidx = first + np.arange(nsym)
        a = y[:, _PILOT_BINS] * np.conj(hp) * _POLARITY[(sidx + 1) % 127][:, None]
        if eta is None:
            eta = 0.0
            if nsym >= 24:                    # phase slope drift from the +-21 pilots
                q = a[:, 3] * np.conj(a[:, 0])
                lag = min(16, nsym // 3)
                eta = float(np.angle(np.vdot(q[:-lag], q[lag:]))) / (42.0 * lag)
        tau = eta * (sidx + 2.4)              # slope is zero at the LTF (2.4 symbols earlier)
        a = a * np.exp(-1j * np.outer(tau, _PILOT_K))
        cpe = np.angle(a.sum(1))
        z = y[:, _DATA_BINS] * np.conj(hd)[None, :] * np.exp(-1j * (cpe[:, None] + np.outer(tau, _DATA_K)))
        return z, (hd.real ** 2 + hd.imag ** 2)

    @staticmethod
    def _llr(z: np.ndarray, g: np.ndarray, nbpsc: int, gm: float, den: int) -> np.ndarray:
        soft = _soft_demap(z, g[None, :], nbpsc)[:, _PERM[nbpsc]]
        return _depuncture((soft.ravel() / gm).astype(np.float32), den)

    @staticmethod
    def _descramble(bits: np.ndarray) -> np.ndarray | None:
        key = int(np.packbits(bits[:7], bitorder="little")[0])
        off = _SCR_POS.get(key)
        if off is None:
            return None                         # all-zero scrambler state: not a valid packet
        return bits ^ _SCR127[(off + np.arange(bits.size)) % 127]

    # ---- DSSS ----------------------------------------------------------------------------------
    def _dsss(self, buf: np.ndarray, pos: int, be: int) -> tuple[int, int]:
        n = buf.size
        w = min(be, n, pos + 9000) - pos
        if w < 3000:
            return _NONE, be
        y = _mf(buf[pos:pos + w])
        e = y.real ** 2 + y.imag ** 2
        ns = e.size // 20
        fold = e[:ns * 20].reshape(ns, 20).sum(0)
        ph = int(fold.argmax())
        if fold[ph] < 3.0 * float(fold.mean()):
            return _NONE, be
        fm, fp = fold[(ph - 1) % 20], fold[(ph + 1) % 20]
        den_ = fm - 2 * fold[ph] + fp
        p0 = ph + (0.5 * (fm - fp) / den_ if den_ < 0 else 0.0)
        if p0 < 0:
            p0 += 20.0
        nsym = int((y.size - 2 - p0) // 20) + 1
        if nsym < 8 + 64:
            return _NONE, be
        z = _interp(y, p0 + 20.0 * np.arange(nsym))
        dd = z[1:] * np.conj(z[:-1])
        mag = np.abs(dd) + 1e-30
        theta4 = float(np.angle(np.sum(dd ** 4 / mag ** 2))) / 4.0
        # 4th power: unambiguous for |CFO| < 125 kHz; then try the other quadrants (to ~370 kHz)
        for quad in (0, 1, -1, 2):
            rot = np.exp(-1j * (theta4 + quad * math.pi / 2))
            s = np.concatenate(([0], ((dd * rot).real < 0))).astype(np.uint8)   # s[k]: bit of symbol k
            desc = _dsss_descramble(s)
            win = np.lib.stride_tricks.sliding_window_view(desc[8:], 16)
            for ks in (np.flatnonzero((win == _SFD_BITS).all(1)) + 8).tolist():
                if ks + 64 > desc.size:
                    break
                hb = desc[ks + 16:ks + 64]
                if not np.array_equal(plcp_crc16(hb[:32]), hb[32:]):
                    continue
                rate = _DSSS_SIGNAL.get(int(_bits_to_bytes(hb[0:8])[0]))
                length_us = int.from_bytes(_bits_to_bytes(hb[16:32]), "little")
                if rate is None or length_us == 0:
                    continue
                k_end = ks + 64 + length_us                       # one symbol per microsecond
                end = pos + int(p0 + 20 * k_end) + 20
                if rate > 2.0:
                    return _FOUND, end                            # CCK: not decoded
                nbytes = length_us // 8 if rate == 1.0 else length_us // 4
                if length_us != (nbytes * 8 if rate == 1.0 else nbytes * 4):
                    continue
                if nbytes < 14 or nbytes > self.max_psdu or (self.management_only and nbytes < 28):
                    return _FOUND, end
                if self.management_only and ks + 64 + 8 < nsym:
                    fc0 = _dsss_psdu_bits(dd[ks + 63:ks + 72], rot, s[ks + 57:ks + 64], rate)[:8]
                    if int(_bits_to_bytes(fc0)[0]) & 0x0F:
                        return _FOUND, end
                if end + 40 > n:
                    return _MORE, pos
                return self._dsss_finish(buf, pos, end, p0, ks, k_end, rate, nbytes, rot)
        return (_FAIL, pos + w - 3000) if w > 6000 else (_NONE, be)

    def _dsss_finish(self, buf, pos, end, p0, ks, k_end, rate, nbytes, rot) -> tuple[int, int]:
        y = _mf(buf[pos:end + 40])
        e = y.real ** 2 + y.imag ** 2
        t = _track(e, p0, k_end)
        z = _interp(y, t)
        dd = z[1:] * np.conj(z[:-1])                            # dd[k-1]: symbol k vs k-1
        hdr = np.concatenate(([0], ((dd[:ks + 63] * rot).real < 0))).astype(np.uint8)
        psd = _dsss_psdu_bits(dd[ks + 63:k_end - 1], rot, hdr[-7:], rate)
        bits = psd[:nbytes * 8]
        if bits.size < nbytes * 8:
            self.fcs_errors += 1
            return _FOUND, end
        self._deliver("DSSS", rate, _bits_to_bytes(bits), buf, pos + int(p0 + 20 * max(ks - 128, 0)), end,
                      theta_hz(rot))
        return _FOUND, end

    # ---- output -------------------------------------------------------------------------------
    def _deliver(self, phy, rate, psdu, buf, start, end, cfo_hz) -> None:
        if not _fcs_ok(psdu):
            self.fcs_errors += 1
            return
        frame = psdu[:-4]
        if self.management_only and (frame[0] & 0x0F):
            return
        seg = buf[max(start, 0):min(end, buf.size)]
        pw = float(np.vdot(seg, seg).real) / max(seg.size, 1)
        self.frames += 1
        self.on_frame({"phy": phy, "rate_mbps": float(rate), "frame": frame,
                       "rssi_db": round(10 * math.log10(pw + 1e-20), 1), "cfo_hz": round(float(cfo_hz), 0)})


def theta_hz(rot: complex) -> float:
    """DSSS: per-symbol (1 us) phase rotation -> carrier offset in Hz."""
    return float(-np.angle(rot)) / (2 * math.pi * 1e-6)


def _mf(r: np.ndarray) -> np.ndarray:
    """Barker matched filter at 20 Msps: y[n] = sum_m r[n+m] * tpl[m]."""
    return (np.correlate(r.real, _BARKER_TPL, "valid") + 1j * np.correlate(r.imag, _BARKER_TPL, "valid"))


def _interp(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    i = np.clip(np.floor(t).astype(np.int64), 0, y.size - 2)
    f = t - i
    return y[i] * (1.0 - f) + y[i + 1] * f


_TRACK_OFFS = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])


def _track(e: np.ndarray, p0: float, nsym: int, block: int = 32, gain: float = 0.5) -> np.ndarray:
    """Symbol instants that follow the matched-filter energy peak (sampling clock drift)."""
    t = np.empty(nsym)
    pos = p0
    lim = e.size - 2
    for b0 in range(0, nsym, block):
        k = min(block, nsym - b0)
        tk = pos + 20.0 * np.arange(k)
        t[b0:b0 + k] = tk
        q = np.clip(tk[:, None] + _TRACK_OFFS[None, :], 0, lim)
        i = q.astype(np.int64)
        f = q - i
        val = (e[i] * (1.0 - f) + e[i + 1] * f).sum(0)
        m = int(val.argmax())
        dlt = _TRACK_OFFS[m]
        if 0 < m < 6:
            den = val[m - 1] - 2 * val[m] + val[m + 1]
            if den < 0:
                dlt += 0.25 * (val[m - 1] - val[m + 1]) / den
        pos += 20.0 * k + gain * dlt
    return t


def _dsss_psdu_bits(dd: np.ndarray, rot: complex, prev7: np.ndarray, rate: float) -> np.ndarray:
    """Differential products of PSDU symbols -> descrambled bits (needs the 7 previous scrambled bits)."""
    w = dd * rot
    if rate == 1.0:
        s = (w.real < 0).astype(np.uint8)
    else:
        w = w * np.exp(-1j * math.pi / 4)
        s = np.stack((w.real < 0, w.imag > 0), 1).astype(np.uint8).ravel()
    return _dsss_descramble(np.concatenate((np.asarray(prev7, np.uint8), s)))[7:]
