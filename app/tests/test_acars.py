"""Self-tests for the ACARS receiver (no hardware needed).

    python -m pytest -q tests/test_acars.py      or      python tests/test_acars.py

Reference checks (independent of this project's own modulator):
* CRC: the CRC-16/KERMIT check value (reveng catalogue: "123456789" -> 0x2189),
  the first entries of acarsdec's crc_ccitt_table and of its syndrom[] table
  (single-bit error residues, syndrom.h);
* parity: acarsdec's on-air constants SYN 0x16, SOH 0x01, ETX 0x83, ETB 0x97,
  DEL 0x7F all have odd parity, '+' goes on air as 0xAB;
* MSK convention: a transcription of acarsdec's demodMSK + decodeAcars state
  machine (msk.c / acars.c, 12.5 kHz) decodes this project's modulator, and a
  steady 2400 Hz tone is all ones (the pre-key) for both;
* message texts: real messages from airframesio/acars-decoder-typescript's unit
  tests, with the positions those tests expect.
Then the receiver is run on acars_modulate bursts (several channels, offsets,
AM depths, noise, back to back) and on noise alone.
"""
import cmath
import math
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import acars as A  # noqa: E402
from hackrf_studio.decoders import acars_labels as LB  # noqa: E402

RNG = np.random.default_rng(20261221)

# acarsdec syndrom.h: crc_ccitt_table[0..15] and syndrom[0..31]
ACARSDEC_TABLE = [0x0000, 0x1189, 0x2312, 0x329b, 0x4624, 0x57ad, 0x6536, 0x74bf,
                  0x8c48, 0x9dc1, 0xaf5a, 0xbed3, 0xca6c, 0xdbe5, 0xe97e, 0xf8f7]
ACARSDEC_SYNDROM = [0x1189, 0x2312, 0x4624, 0x8c48, 0x1081, 0x2102, 0x4204, 0x8408,
                    0x19d8, 0x33b0, 0x6760, 0xcec0, 0x9591, 0x2333, 0x4666, 0x8ccc,
                    0x5adc, 0xb5b8, 0x6361, 0xc6c2, 0x8595, 0x033b, 0x0676, 0x0cec,
                    0x1cbb, 0x3976, 0x72ec, 0xe5d8, 0xc3a1, 0x8f53, 0x16b7, 0x2d6e]


# --------------------------------------------------------------------------
# acarsdec transcription (msk.c demodMSK, acars.c decodeAcars), slow but exact
# --------------------------------------------------------------------------
def acarsdec_demod(audio, bits_out=None):
    INTRATE = 12500
    FLEN = INTRATE // 1200 + 1
    OVER = 12
    FLENO = FLEN * OVER + 1
    h = [max(math.cos(2 * math.pi * 600.0 / INTRATE / OVER * (i - (FLENO - 1) / 2)), 0.0) for i in range(FLENO)]
    inb = [0j] * FLEN
    idx = 0
    p = clk = df = 0.0
    S = 0
    outbits, nbits, state, blk, out = 0, 8, "WSYN", None, []
    for x in audio:
        s = 1800.0 / INTRATE * 2 * math.pi + df
        p += s
        if p >= 2 * math.pi:
            p -= 2 * math.pi
        inb[idx] = float(x) * cmath.exp(-1j * p)
        idx = (idx + 1) % FLEN
        clk += s
        if clk < 3 * math.pi / 2 - s / 2:
            continue
        clk -= 3 * math.pi / 2
        o = min(int(OVER * (clk / s + 0.5)), OVER)
        v = 0j
        for j in range(FLEN):
            v += h[o] * inb[(j + idx) % FLEN]
            o += OVER
        v /= abs(v) + 1e-8
        if S & 1:
            vo = v.imag
            dphi = -v.real if vo >= 0 else v.real
        else:
            vo = v.real
            dphi = v.imag if vo >= 0 else -v.imag
        bit = -vo if S & 2 else vo
        S += 1
        df = 0.52 * df + 0.48 * 38e-4 * dphi
        if bits_out is not None:
            bits_out.append(1 if bit > 0 else 0)
        outbits = (outbits >> 1) | (0x80 if bit > 0 else 0)
        nbits -= 1
        if nbits > 0:
            continue
        r = outbits
        nbits = 8
        if state == "WSYN":
            if r == 0x16:
                state = "SYN2"
            elif r == 0xE9:
                S ^= 2
                state = "SYN2"
            else:
                nbits = 1
        elif state == "SYN2":
            if r == 0x16:
                state = "SOH1"
            elif r == 0xE9:
                S ^= 2
            else:
                state, df, nbits = "WSYN", 0.0, 1
        elif state == "SOH1":
            if r == 0x01:
                state, blk = "TXT", bytearray()
            else:
                state, df, nbits = "WSYN", 0.0, 1
        elif state == "TXT":
            blk.append(r)
            if r in (0x83, 0x97):
                state = "CRC1"
            elif len(blk) > 240:
                state, df, nbits = "WSYN", 0.0, 1
        elif state == "CRC1":
            blk.append(r)
            state = "CRC2"
        elif state == "CRC2":
            blk.append(r)
            out.append(bytes(blk))
            state = "END"
        elif state == "END":
            state, df = "WSYN", 0.0
    return out


def crc_bitwise(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def receive(x, fs, channels, block=262144, threaded=False):
    rx = A.AcarsReceiver(fs, channels, threaded=threaded)
    for i in range(0, x.size, block):
        rx.process(x[i:i + block])
    rx.flush()
    msgs = rx.take_messages()
    st = rx.stats()
    rx.close()
    return msgs, st


def noise(n, sigma):
    return (sigma * (RNG.standard_normal(n) + 1j * RNG.standard_normal(n))).astype(np.complex64)


def place(x, y, at):
    x[at:at + y.size] += y[:max(0, min(y.size, x.size - at))]


# --------------------------------------------------------------------------
# coding
# --------------------------------------------------------------------------
def test_crc_reference():
    assert A.crc16(b"123456789") == 0x2189                    # CRC-16/KERMIT check value
    assert crc_bitwise(b"123456789") == 0x2189
    assert [int(v) for v in A.CRC_TABLE[:16]] == ACARSDEC_TABLE
    assert [int(v) for v in A.SYNDROMES[:4].ravel()] == ACARSDEC_SYNDROM
    blk = A.encode_block("2", ".N12345", "H1", "3", "HELLO", msg_no="M01A", flight="UA0123")
    assert A.crc16(blk[1:-1]) == 0                            # residue over text + BCS (low byte first)
    assert crc_bitwise(blk[1:-1]) == 0


def test_parity():
    for c in (0x16, 0x01, 0x83, 0x97, 0x7F):
        assert A.parity_ok(c), hex(c)
    assert A.odd_parity(0x03) == 0x83 and A.odd_parity(0x17) == 0x97 and A.odd_parity(0x7F) == 0x7F
    assert A.odd_parity(ord("+")) == 0xAB and A.odd_parity(ord("*")) == 0x2A
    for c in range(128):
        b = A.odd_parity(c)
        assert b & 0x7F == c and A.parity_ok(b)
    blk = A.encode_block("2", ".N12345", "H1", "3", "THE QUICK BROWN FOX 0123456789/-.,", msg_no="M01A",
                         flight="UA0123")
    assert all(A.parity_ok(b) for b in blk[1:-3])


def test_block_fields():
    blk = A.encode_block("2", ".N8545V", "H1", "4", "#M1BPOSN37533W096476,ROKNE,185212,330,DOSOA,190059",
                         ack="\x15", msg_no="M85A", flight="WN0123")
    body, ok, nfix = A.check_block(blk[1:-1])
    assert ok and nfix == 0
    f = A.parse_block(body)
    assert f["registration"] == "N8545V" and f["flight"] == "WN123" and f["msg_no"] == "M85A"
    assert f["label"] == "H1" and f["block_id"] == "4" and f["direction"] == "air->ground"
    assert f["ack"] == "NAK" and f["mode"] == "2" and f["end"] == "ETX"
    assert f["text"].startswith("#M1BPOS")
    # uplink with no text, general response label "_" DEL
    up = A.encode_block("2", ".N8545V", "_\x7f", "A", "", ack="4")
    f = A.parse_block(A.check_block(up[1:-1])[0])
    assert f["label"] == "_d" and f["direction"] == "ground->air" and f["text"] == "" and f["ack"] == "4"
    assert LB.is_empty_message(f) and "General response" in LB.label_name("_d")
    assert LB.label_name("Q0") == "Link test" and LB.label_name("SA").startswith("Media advisory")
    assert LB.label_name("5Z") == "Airline designated downlink" and LB.label_name("H1").startswith("Message")
    assert LB.label_name("SQ").startswith("Squitter") and LB.label_name("ZZ") == "Unknown label"
    # ETB: more blocks follow
    f = A.parse_block(A.check_block(A.encode_block(label="H1", block_id="2", text="PART", msg_no="M02A",
                                                   flight="AA0001", end="ETB")[1:-1])[0])
    assert f["end"] == "ETB" and f["flight"] == "AA1"


def test_error_correction():
    blk = A.encode_block("2", ".N12345", "H1", "5", "POSN43312W123174,EASON,215754,370,EBINY,220601",
                         msg_no="M01A", flight="UA0123")
    raw = bytearray(blk[1:-1])
    good = bytes(raw[:-2])
    # one bit (parity fails) -> any bit position found
    for k, bit in ((3, 0), (20, 6), (40, 2)):
        r = bytearray(raw)
        r[k] ^= 1 << bit
        body, ok, n = A.check_block(bytes(r))
        assert ok and body == good and n == 1
    # two bytes with parity errors
    r = bytearray(raw)
    r[5] ^= 0x04
    r[30] ^= 0x40
    body, ok, n = A.check_block(bytes(r))
    assert ok and body == good
    # two errors in one byte (parity still fine, only the CRC fails)
    r = bytearray(raw)
    r[17] ^= 0x11
    body, ok, n = A.check_block(bytes(r))
    assert ok and body == good and n == 2
    # error in the BCS
    r = bytearray(raw)
    r[-1] ^= 0x08
    body, ok, n = A.check_block(bytes(r))
    assert ok and body == good
    # four parity errors: needs the soft reliabilities
    r = bytearray(raw)
    soft = np.ones(8 * len(raw))
    for k, bit in ((2, 1), (12, 3), (25, 5), (33, 0)):
        r[k] ^= 1 << bit
        soft[8 * k + bit] = 0.05
    assert not A.check_block(bytes(r))[1]
    body, ok, n = A.check_block(bytes(r), soft)
    assert ok and body == good and n == 4
    # garbage is rejected
    g = bytes(RNG.integers(0, 256, 60, dtype=np.uint8))
    assert not A.check_block(g)[1]


# --------------------------------------------------------------------------
# message texts (real messages from acars-decoder-typescript's tests)
# --------------------------------------------------------------------------
REAL_POSITIONS = [
    ("H1", "POSN43312W123174,EASON,215754,370,EBINY,220601,ELENN,M48,02216,185/TS215754,0921227A40",
     43.52, -123.29, 37000),
    ("H1", "#M1BPOSN37533W096476,ROKNE,185212,330,DOSOA,190059,BUM,M50,272100,1571541", 37.888, -96.793, 33000),
    ("H1", "F37AMCLL93#M1BPOS/ID746026,,/DC03032024,173207/MR1,/ET031846/PSN42579W108090,173207,320,WAIDE,"
           "031759,WEDAK,M49,267070,T468/CG264,110,360/FB742/VR324E17", 42.965, -108.15, 32000),
    ("H1", "M85AQF0073YSSY,KSFO,101621,- 4.9985,-169.9820,35003,290,  35.1, 44100,S05W169,S02W167,1645",
     -4.9985, -169.982, 35003),
    ("20", "POSN38160W077075,,211733,360,OTT,212041,,N42,19689,40,544", 38.16, -77.075, None),
    ("21", "POSN 39.841W 75.791, 220,184218,17222,22051,  34,- 4,204748,KTPA", 39.841, -75.791, 17222),
    ("22", "N 370824W 760010,-------,194936,30418, ,      , ,M 42,27335  42, 107,", 37.14, -76.002778, 30418),
    ("22", "N 394138W 752038,-------,140706,11549, ,      , ,M  1,31175  14,  79,", 39.693889, -75.343889, 11549),
    ("16", "POSA1N37358W 77279,GEARS  ,221626,370,BBOBO  ,222053,,-61,139,1174,829", 37.358, -77.279, 37000),
    ("10", "POS082150, N 3885,W 7841,---,308,26922,  51,22290, 529,  19,-225,6", 38.85, -78.41, 22290),
    ("12", "POSN 390104W 754601,-------,1244,1446,,-  4,23249  12,FOB   73,ETA 1303,KATL,KPHL,",
     39.018, -75.767, 14460),
    ("15", "(2N38448W 77216--- 28 20  7(Z", 38.747, -77.360, 2000),
    ("15", "(2N40492W 77179248 99380-53(Z", 40.820, -77.298, 38000),
    ("44", "POS02,N38171W077507,319,KJFK,KUZA,0926,0245,0327,004.6", 38.285, -77.845, 31900),
    ("83", "KLAX,KEWR,220103, 40.53,- 74.47, 3836,212, 140.0, 19700", 40.53, -74.47, 3836),
    ("83", "001PR22035539N4038.6W07427.80292500008", 40.643333, -74.463333, None),
    ("QQ", "KSDLKLAS0025\r\n001FE09002543N3336.6W11155.90281750042", 33.61, -111.931667, None),
    ("4N", "22024N  MCI  JFK1\r\n0013  0072 N040586 W074421   230", 40.977, -74.702, 23000),
    ("4N", "285,B,69005074-507,10/12,+36.081,-094.810,35014,002.3,ELP,SDF,SDF,17R/,17L/,0,0,,,,,,0,0,0,0,1,,,,,"
           "247.0,014.2,261.2,421A", 36.081, -94.81, 35014),
    ("3L", "S 21.940 / E 147.806  / UTC 2146", -21.94, 147.806, None),
]


def test_parse_real_positions():
    for label, text, lat, lon, alt in REAL_POSITIONS:
        p = LB.parse(label, text)
        assert p.get("kind") == "position", (label, text, p)
        assert abs(p["lat"] - lat) < 2e-3 and abs(p["lon"] - lon) < 2e-3, (label, text, p)
        if alt is not None:
            assert p.get("alt") == alt, (label, text, p)
    p = LB.parse("44", "POS02,N38171W077507,319,KJFK,KUZA,0926,0245,0327,004.6")
    assert p["origin"] == "KJFK" and p["destination"] == "KUZA"
    p = LB.parse("SQ", "V2AA01XAJFKKJFK34075N7398WV136975/extra")
    assert p["kind"] == "ground_station" and p["station"] == "KJFK"
    assert abs(p["lat"] - 40.75) < 1e-6 and abs(p["lon"] + 73.98) < 1e-6
    for label, text in (("H1", "POS Bogus message"), ("21", "POS Bogus message"), ("15", "(2 Bogus message"),
                        ("H1", "FLR/FR24030411230034583106FWC2"), ("H1", "M85AQF0073YSSY,KSFO"),
                        ("5Z", "/R1 OS KORD /DEST"), ("16", "N Bogus message"), ("SA", "0EV150843V")):
        assert LB.parse(label, text).get("kind") != "position", (label, text)
    assert LB.parse("H1", None) == {} and LB.parse(None, "x") == {}


# --------------------------------------------------------------------------
# physical layer
# --------------------------------------------------------------------------
def test_msk_convention_against_acarsdec():
    tone = np.cos(2 * np.pi * 2400 * np.arange(1500) / 12500)
    bits = []
    acarsdec_demod(np.concatenate([np.zeros(100), tone]), bits)
    assert len(set(bits[40:])) == 1                           # steady 2400 Hz = constant bits (pre-key;
    bits = []                                                 # polarity is settled by SYN / ~SYN)
    acarsdec_demod(np.concatenate([np.zeros(100), np.cos(2 * np.pi * 1200 * np.arange(1500) / 12500)]), bits)
    assert all(a != b for a, b in zip(bits[40:], bits[41:]))  # steady 1200 Hz = alternating bits
    a = A.msk_audio(np.ones(200, np.uint8), 12500)
    f = np.fft.rfftfreq(a.size, 1 / 12500)[np.argmax(np.abs(np.fft.rfft(a)))]
    assert abs(f - 2400) < 20
    for i, phase in enumerate((0.0, 1.0, 2.5, 4.0)):
        blk = A.encode_block("2", ".N%dAB" % i, "H1", str(i), "ACARSDEC CHECK %d /POS N40 W074" % i,
                             msg_no="M%02dA" % i, flight="AA%04d" % i)
        a = A.msk_audio(A.frame_bits(blk), 12500, phase)
        out = acarsdec_demod(np.concatenate([np.zeros(150), a, np.zeros(150)]))
        assert len(out) == 1, i
        assert out[0] == blk[1:-1], i                         # same bytes, BCS included
        assert crc_bitwise(out[0]) == 0


def test_plan_tuning():
    c, fs, ch = A.plan_tuning(A.US_CHANNELS)
    assert fs == 10e6 and len(ch) == 12
    assert all(abs(x["freq_offset"]) <= 0.4 * fs and abs(x["freq_offset"]) >= 40e3 for x in ch)
    c, fs, ch = A.plan_tuning(A.MAIN_CHANNELS)
    assert fs == 2e6 and all(abs(x["freq"] - c - x["freq_offset"]) < 1 for x in ch)
    c, fs, ch = A.plan_tuning(A.MAIN_CHANNELS + [129.125e6])
    assert fs == 4e6
    c, fs, ch = A.plan_tuning([131.55e6])
    assert fs == 2e6 and abs(ch[0]["freq_offset"]) >= 40e3
    try:
        A.plan_tuning([118e6, 137e6], rates=(2e6, 10e6))
        raise AssertionError("should not fit")
    except ValueError:
        pass


def test_channelizer_continuity():
    """A tone near each channel comes out as one clean, continuous tone at unit gain."""
    for fs in (2e6, 10e6):
        offs = [-0.35 * fs + 12345.0, 100e3 + 777.0, 0.31 * fs - 4321.0]
        chz = A.Channelizer(fs, offs)
        n = int(0.12 * fs)
        t = np.arange(n) / fs
        x = sum(np.exp(2j * np.pi * (o + 900.0) * t) * 0.1 for o in offs).astype(np.complex64)
        y = np.concatenate([chz.process(x[i:i + 77777]) for i in range(0, n, 77777)], axis=1)
        for c in range(len(offs)):
            z = y[c, 300:]
            assert abs(np.mean(np.abs(z)) - 0.1) < 0.002, (fs, c, np.mean(np.abs(z)))
            f_inst = np.angle(z[1:] * np.conj(z[:-1])) * chz.fs_out / (2 * np.pi)
            expect = 900.0 + offs[c] - chz.k[c] * fs / chz.N
            assert np.max(np.abs(f_inst - expect)) < 5.0, (fs, c)


def test_long_message_and_clock_error():
    """220 characters, transmitter bit clock off by +-200 ppm."""
    fs = 2e6
    txt = "".join(chr(65 + (i * 7) % 26) for i in range(210)) + " END"
    blk = A.encode_block("2", ".N12345", "H1", "1", txt, msg_no="M01A", flight="UA0001")
    for be in (2e-4, -2e-4):
        x = A.acars_modulate([blk], fs, offset_hz=100e3, amplitude=0.05, am_depth=0.8, baud_error=be, rng=RNG)
        x = x + noise(x.size, 0.003)
        msgs, st = receive(x, fs, [{"freq": 131.55e6, "freq_offset": 100e3}])
        assert [m["text"] for m in msgs if m["crc_ok"]] == [txt], (be, st)


def _blocks(n, prefix="T"):
    out = []
    for i in range(n):
        out.append(A.encode_block("2", ".N%03d%s" % (i, prefix), "H1", str(i % 10),
                                  "%s MESSAGE %d POSN43312W123174,EASON,215754,370,EBINY" % (prefix, i),
                                  msg_no="M%02dA" % i, flight="UA%04d" % (100 + i)))
    return out


def test_roundtrip_main_channels():
    """2 Msps, the four main channels, +-1 kHz offsets, AM depth 0.3-0.9, noise."""
    c, fs, ch = A.plan_tuning(A.MAIN_CHANNELS)
    dur = 1.6
    x = noise(int(dur * fs), 0.004)
    expect = {}
    depths = [0.3, 0.5, 0.7, 0.9]
    for i, chan in enumerate(ch):
        blk = _blocks(1, "C%d" % i)[0]
        off = chan["freq_offset"] + (1000.0 if i % 2 else -1000.0)
        y = A.acars_modulate([blk], fs, offset_hz=off, amplitude=0.04, am_depth=depths[i], rng=RNG)
        place(x, y, int((0.05 + 0.3 * i) * fs))
        expect[chan["freq"]] = A.parse_block(blk[1:-3])["text"]
    msgs, st = receive(x, fs, ch)
    got = {m["freq"]: m for m in msgs if m["crc_ok"]}
    assert set(got) == set(expect), (sorted(got), st)
    for f, m in got.items():
        assert m["text"] == expect[f] and m["flight"].startswith("UA") and m["label"] == "H1"
        assert m["parsed"]["kind"] == "position" and abs(m["parsed"]["lat"] - 43.52) < 1e-6
        assert m["direction"] == "air->ground" and m["label_name"]
        assert -40 < m["level_db"] < -15
    assert st["crc_errors"] == 0


def test_roundtrip_all_us_channels_and_cpu():
    """10 Msps, all twelve US channels at once, overlapping bursts; CPU budget."""
    c, fs, ch = A.plan_tuning(A.US_CHANNELS)
    dur = 2.4
    x = noise(int(dur * fs), 0.006)
    for i, chan in enumerate(ch):
        blk = A.encode_block("2", ".N%02dUS" % i, "H1", "S" if i % 3 == 0 else str(i % 10),
                             "CH %.3f" % (chan["freq"] / 1e6), msg_no="M%02dA" % i, flight="DL%04d" % i)
        off = chan["freq_offset"] + (1000.0 if i % 2 else -1000.0)
        y = A.acars_modulate([blk], fs, offset_hz=off, amplitude=0.03, am_depth=0.5 + 0.035 * i, rng=RNG)
        place(x, y, int((0.05 + 0.17 * i) * fs))
    t0 = time.process_time()
    msgs, st = receive(x, fs, ch)
    cpu = (time.process_time() - t0) / dur
    texts = {m["freq"]: m["text"] for m in msgs if m["crc_ok"]}
    assert len(texts) == 12, (len(texts), st)
    for chan in ch:
        assert texts[chan["freq"]] == "CH %.3f" % (chan["freq"] / 1e6)
    ups = [m for m in msgs if m["block_id"] == "S"]
    assert ups and all(m["direction"] == "ground->air" and m["flight"] == "" for m in ups)
    print(f"    12 channels at 10 Msps: {st['cpu_s_per_s']:.3f} CPU-s/s (receiver), {cpu:.3f} (process)")
    assert st["cpu_s_per_s"] < 0.4, st["cpu_s_per_s"]


def test_back_to_back():
    fs = 2e6
    parts = []
    sent = []
    for i, (gap, off) in enumerate([(0.004, 900), (0.0, -800), (0.002, 300), (0.03, -1000), (0.0, 1000)]):
        blk = A.encode_block("2", ".N%04d" % i, "Q0" if i == 2 else "H1", "S" if i == 1 else str(i),
                             "" if i == 2 else "BACK TO BACK %d" % i, msg_no="M%02dA" % i, flight="DL%04d" % i)
        sent.append("N%04d" % i)
        parts.append(A.acars_modulate([blk], fs, offset_hz=200e3 + off, amplitude=0.05, am_depth=0.7,
                                      gap_s=gap / 2, lead_s=0.01, rng=RNG))
    x = np.concatenate(parts)
    x = x + noise(x.size, 0.004)
    msgs, st = receive(x, fs, [{"freq": 131.55e6, "freq_offset": 200e3}], block=100000)
    assert [m["registration"] for m in msgs if m["crc_ok"]] == sent, ([m["registration"] for m in msgs], st)
    q0 = [m for m in msgs if m["label"] == "Q0"][0]
    assert q0["text"] == "" and LB.is_empty_message(q0)


def test_example_messages_roundtrip():
    """The simulator's example blocks decode, parse and feed the tracker."""
    fs = 2e6
    ex = A.example_messages()
    x = A.acars_modulate(ex, fs, offset_hz=250e3 + 400, amplitude=0.05, am_depth=0.85, gap_s=0.04, rng=RNG)
    x = x + noise(x.size, 0.003)
    msgs, st = receive(x, fs, [{"freq": 131.55e6, "freq_offset": 250e3}])
    assert len(msgs) == len(ex) and all(m["crc_ok"] for m in msgs), st
    tr = A.AcarsTracker()
    for m in msgs:
        tr.handle(m)
    snap = tr.snapshot()
    assert {p["registration"] for p in tr.positions()} == {"N12345", "N67890", "N13579"}
    assert snap["stations"][0]["station"] == "KJFK"
    assert [m["label"] for m in msgs][:3] == ["H1", "Q0", "_d"]


def test_noise_gives_nothing():
    fs = 2e6
    x = noise(int(3.0 * fs), 0.01)
    # a few impulsive bursts and an unmodulated carrier too
    for k in range(5):
        place(x, noise(int(0.05 * fs), 0.05), int((0.3 + 0.5 * k) * fs))
    t = np.arange(int(0.4 * fs)) / fs
    place(x, (0.05 * np.exp(2j * np.pi * 200.6e3 * t)).astype(np.complex64), int(1.0 * fs))
    msgs, st = receive(x, fs, [{"freq": 131.55e6, "freq_offset": 200e3},
                               {"freq": 131.125e6, "freq_offset": -225e3}])
    assert msgs == [], msgs
    assert st["messages"] == 0


def test_threaded_smoke():
    fs = 2e6
    blks = _blocks(3, "TH")
    x = A.acars_modulate(blks, fs, offset_hz=-300e3, amplitude=0.05, am_depth=0.8, gap_s=0.05, rng=RNG)
    x = x + noise(x.size, 0.004)
    rx = A.AcarsReceiver(fs, [{"freq": 130.025e6, "freq_offset": -300e3}], threaded=True)
    for i in range(0, x.size, 65536):
        rx.process(x[i:i + 65536])
    rx.gap()
    rx.flush()
    msgs = rx.take_messages()
    assert len([m for m in msgs if m["crc_ok"]]) == 3, msgs
    assert rx.stats()["messages"] == 3
    rx.close()
    rx.process(x[:1000])                  # no-op after close
    rx.gap()
    assert rx.take_messages() == []


def test_tracker():
    tr = A.AcarsTracker()
    now = time.time()
    base = {"freq": 131.55e6, "mode": "2", "ack": "NAK", "crc_ok": True, "level_db": -30.0}
    pos_text = "POSN43312W123174,EASON,215754,370,EBINY,220601"
    tr.handle(dict(base, time=now, registration="N123UA", flight="UA123", label="H1", block_id="1",
                   msg_no="M01A", text=pos_text, direction="air->ground", end="ETX",
                   parsed=LB.parse("H1", pos_text)))
    tr.handle(dict(base, time=now + 1, registration="N123UA", flight="", label="_d", block_id="A",
                   msg_no="", text="", direction="ground->air", end="ETX", parsed={}))
    # two-block message: ETB then the next block
    tr.handle(dict(base, time=now + 2, registration="N456DL", flight="DL45", label="H1", block_id="2",
                   msg_no="M02A", text="FIRST HALF ", direction="air->ground", end="ETB", parsed={}))
    tr.handle(dict(base, time=now + 3, registration="N456DL", flight="DL45", label="H1", block_id="3",
                   msg_no="M02B", text="SECOND HALF", direction="air->ground", end="ETX", parsed={}))
    tr.handle(dict(base, time=now + 4, registration="N789", flight="", label="H1", block_id="4", msg_no="M03A",
                   text="GARBLED", direction="air->ground", end="ETX", crc_ok=False, parsed={}))
    sq = "V2AA01XAJFKKJFK34075N7398WV136975/extra"
    tr.handle(dict(base, time=now + 5, registration="", flight="", label="SQ", block_id="Z", msg_no="",
                   text=sq, direction="ground->air", end="ETX", parsed=LB.parse("SQ", sq)))
    snap = tr.snapshot()
    msgs = snap["messages"]
    assert [m["label"] for m in msgs] == ["SQ", "H1", "H1", "_d", "H1"]          # newest first; ETB joined
    joined = msgs[2]
    assert joined["text"] == "FIRST HALF SECOND HALF" and joined["blocks"] == 2 and joined["rev"] == 1
    ac = {a["registration"]: a for a in snap["aircraft"]}
    assert set(ac) == {"N123UA", "N456DL"}                    # CRC-failed message not counted
    assert ac["N123UA"]["flight"] == "UA123" and ac["N123UA"]["alt"] == 37000
    assert abs(ac["N123UA"]["lat"] - 43.52) < 1e-6
    pos = tr.positions()
    assert len(pos) == 1 and pos[0]["registration"] == "N123UA"
    assert snap["stations"][0]["station"] == "KJFK"
    assert tr.counts["messages"] == 5 and tr.counts["crc_failed"] == 1 and tr.counts["positions"] == 1
    v = tr.version
    tr.clear()
    assert tr.snapshot()["messages"] == [] and tr.version > v


def test_acars_view_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.acars_view import AcarsView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    ini = os.path.join(tmp, "s.ini")
    settings = QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
    tr = A.AcarsTracker()
    v = AcarsView(tr, settings)
    got = {}
    v.startRequested.connect(lambda chans: got.__setitem__("start", chans))
    v.stopRequested.connect(lambda: got.__setitem__("stop", True))
    v.showOnMap.connect(lambda la, lo: got.__setitem__("map", (la, lo)))
    # default: the four main channels
    assert sorted(c["freq"] for c in v.selected_channels()) == sorted(A.MAIN_CHANNELS)
    v.all_box.click()
    assert len(v.selected_channels()) == 12 and "10 Msps" in v.span_lbl.text()
    v.run_btn.click()
    assert len(got["start"]) == 12
    A.plan_tuning(got["start"])
    v.set_running(True)
    assert not v.chan_boxes[0][1].isEnabled()
    now = time.time()
    pos_text = "POSN43312W123174,EASON,215754,370,EBINY,220601"
    base = {"freq": 131.55e6, "mode": "2", "ack": "NAK", "crc_ok": True, "level_db": -30.0, "end": "ETX"}
    tr.handle(dict(base, time=now, registration="N123UA", flight="UA123", label="H1", block_id="1",
                   msg_no="M01A", text=pos_text, direction="air->ground", parsed=LB.parse("H1", pos_text),
                   label_name=LB.label_name("H1")))
    tr.handle(dict(base, time=now + 1, registration="N123UA", flight="", label="_d", block_id="A", msg_no="",
                   text="", direction="ground->air", parsed={}, label_name=LB.label_name("_d")))
    tr.handle(dict(base, time=now + 2, registration="N9", flight="", label="H1", block_id="2", msg_no="M02A",
                   text="BAD", direction="air->ground", crc_ok=False, parsed={}))
    v.refresh({"bursts": 4, "corrected": 1, "cpu_s_per_s": 0.1, "dropped_blocks": 0,
               "channels": [{"freq": 131.55e6, "messages": 3}]})
    app.processEvents()
    assert v.hide_empty.isChecked() and not v.show_bad.isChecked()
    assert v.msg_table.rowCount() == 1                                     # _d hidden, bad hidden
    assert v.msg_table.item(0, 3).text() == "UA123" and v.msg_table.item(0, 5).text() == "H1"
    assert v.ac_table.rowCount() == 1
    v.hide_empty.setChecked(False)
    v.show_bad.setChecked(True)
    assert v.msg_table.rowCount() == 3
    v.msg_table.selectRow(2)
    v._msg_selected()
    assert "POSN43312" in v.details.toPlainText() and "43.5200" in v.details.toPlainText()
    v._msg_activated(2, 0)
    assert got["map"] == (43.52, -123.29)
    got.pop("map")
    v._ac_activated(0, 0)
    assert got["map"] == (43.52, -123.29)
    # two-block message updates the same row
    tr.handle(dict(base, time=now + 3, registration="N4", flight="DL4", label="H1", block_id="3", msg_no="M05A",
                   text="ONE ", direction="air->ground", parsed={}, end="ETB"))
    v.refresh()
    tr.handle(dict(base, time=now + 4, registration="N4", flight="DL4", label="H1", block_id="4", msg_no="M05B",
                   text="TWO", direction="air->ground", parsed={}))
    v.refresh()
    assert v.msg_table.rowCount() == 4 and v.msg_table.item(0, 7).text() == "ONE TWO"
    assert "3 msg" in v.chan_counts[131.55e6].text()
    p_txt, p_csv = os.path.join(tmp, "log.txt"), os.path.join(tmp, "log.csv")
    assert v.save_log(p_txt) == 4 and v.save_log(p_csv) == 4
    assert "N123UA" in open(p_txt, encoding="utf-8").read()
    rows = open(p_csv, encoding="utf-8").read().splitlines()
    assert rows[0].startswith("time,freq_mhz") and len(rows) == 5
    v.run_btn.click()
    assert got.get("stop")
    v.set_running(False)
    assert v.chan_boxes[0][1].isEnabled()
    settings.sync()
    v2 = AcarsView(A.AcarsTracker(), QtCore.QSettings(ini, QtCore.QSettings.IniFormat))
    assert len(v2.selected_channels()) == 12 and v2.show_bad.isChecked() and not v2.hide_empty.isChecked()
    v._clear()
    assert v.msg_table.rowCount() == 0 and v.ac_table.rowCount() == 0


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
