"""Self-tests for the Wi-Fi (802.11 DSSS + OFDM) management-frame receiver (no hardware needed).

    python -m pytest -q tests/test_wifi.py      or      python tests/test_wifi.py

Reference values are hard-coded from published sources (see the comments) so a bug
that is consistent between our modulator and our receiver cannot hide.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import remoteid as rid  # noqa: E402
from hackrf_studio.decoders import wifi  # noqa: E402

FS = 20e6
BLOCK = 400_000                      # 20 ms, as the radio thread delivers it
RNG = np.random.default_rng(802_11)


def bits(s: str) -> np.ndarray:
    return np.array([int(c) for c in s if c in "01"], np.uint8)


def rid_pack():
    return rid.encode_pack([
        rid.encode_basic_id("1581F5FKD229400TEST", ua_type=2),
        rid.encode_location(37.4219, -122.0841, 120.0, 45.0, 7.25, 271.0),
        rid.encode_system(37.4200, -122.0800),
        rid.encode_operator_id("FAA-OP-0001"),
    ])


def rid_beacon(i=0, channel=6):
    return wifi.build_beacon(f"60:60:1f:12:34:{i:02x}", f"DRONE-{i}", rid.wifi_vendor_ie(rid_pack(), i),
                             seq=100 + i, channel=channel)


def channel(sig, snr_db, cfo_hz, total, lead, ppm=0.0, fc=2.437e9):
    """Place `sig` at `lead` in `total` samples of noise with a carrier (and clock) offset."""
    sig = np.asarray(sig, np.complex128)
    if ppm:                          # transmitter clock off by `ppm`: shorter/longer symbols
        from scipy import signal
        up = signal.resample_poly(np.concatenate((sig, np.zeros(64))), 16, 1)
        t = np.arange(0, up.size - 16, 16 * (1 + ppm * 1e-6))
        ax = np.arange(up.size)
        sig = np.interp(t, ax, up.real) + 1j * np.interp(t, ax, up.imag)
        cfo_hz = cfo_hz + ppm * 1e-6 * fc
    p = np.mean(np.abs(sig) ** 2)
    x = np.zeros(total, np.complex128)
    x[lead:lead + sig.size] = sig
    x *= np.exp(2j * np.pi * cfo_hz * np.arange(total) / FS)
    sigma = np.sqrt(p / 10 ** (snr_db / 10) / 2)
    x += sigma * (RNG.standard_normal(total) + 1j * RNG.standard_normal(total))
    return x.astype(np.complex64)


def receive(x, management_only=True, block=BLOCK, center_hz=2437e6):
    got = []
    rx = wifi.WifiReceiver(got.append, management_only=management_only)
    for k in range(0, x.size, block):
        rx.process(x[k:k + block], FS, center_hz)
    return got, rx


def assert_rid(got, beacon, phy, rate):
    hits = [g for g in got if g["frame"] == beacon[:-4]]
    assert hits, (phy, rate, [(g["phy"], g["rate_mbps"], len(g["frame"])) for g in got])
    g = hits[0]
    assert g["phy"] == phy and g["rate_mbps"] == float(rate), g
    m = wifi.parse_mgmt(g["frame"])
    assert m and m["kind"] == "Beacon" and m["subtype"] == 8, m
    msgs = rid.from_wifi_ies(m["ies"])
    kinds = sorted(x["kind"] for x in msgs)
    assert kinds == [0, 1, 4, 5], msgs
    basic = [x for x in msgs if x["kind"] == 0][0]
    loc = [x for x in msgs if x["kind"] == 1][0]
    assert basic["uas_id"] == "1581F5FKD229400TEST"
    assert abs(loc["lat"] - 37.4219) < 1e-6 and abs(loc["lon"] + 122.0841) < 1e-6
    return g


# ---------------------------------------------------------------------------------------------
# Independent reference vectors
# ---------------------------------------------------------------------------------------------
# IEEE 802.11 annex example (802.11a-1999 Annex G, 802.11-2012 Annex L): 100-octet PSDU at
# 36 Mb/s, scrambler initial state 1011101. Header + "Joy, bright spark of divinity, ..." + FCS
# 67 33 21 B6. The intermediate values below are the annex's; they are also what a port of
# gr-ieee802-11's transmitter (lib/utils.cc) produces bit for bit.
ANNEX_PSDU = bytes.fromhex(
    "0402002e006008cd37a60020d6013cf1006008ad3baf0000") + (
    b"Joy, bright spark of divinity,\nDaughter of Elysium,\nFire-insired we trea") + bytes.fromhex("673321b6")


def test_annex_signal_field():
    # Annex: SIGNAL bits (RATE 1011, LENGTH 100 LSB first, even parity, tail), BCC encoded, interleaved
    st = wifi._ofdm_signal_stages(36, 100)
    assert np.array_equal(st["bits"], bits("1011 0001 0011 0000 0000 0000"))
    assert np.array_equal(st["coded"], bits("1101 0001 1010 0001 0000 0010 0011 1110 0111 0000 0000 0000"))
    assert np.array_equal(st["interleaved"], bits("1001 0100 1101 0000 0001 0100 1000 0011 0010 0100 1001 0100"))


def test_annex_data_field():
    assert wifi.fcs(ANNEX_PSDU[:-4]) == ANNEX_PSDU[-4:]          # annex FCS of the 96-octet MPDU
    d = wifi._ofdm_tx_bits(ANNEX_PSDU, 36, 0b1011101)
    assert d["nsym"] == 6
    # annex: DATA bits after scrambling (first 96 bits; SERVICE field first)
    assert np.array_equal(d["scrambled"][:96], bits(
        "0110 1100 0001 1001 1000 1001 1000 1111 0110 1000 0010 0001 "
        "1111 0100 1010 0101 0110 0001 0100 1111 1101 0111 1010 1110"))
    # annex: DATA bits after rate-3/4 convolutional coding and puncturing (first 64)
    assert np.array_equal(d["coded"][:64], bits(
        "0010 1011 0000 1000 1010 0001 1111 0000 1001 1101 1011 0101 1001 1010 0001 1101"))
    # annex: interleaved bits of the first DATA symbol (first 48)
    assert np.array_equal(d["interleaved"][:48], bits(
        "0111 0111 1111 0000 1110 1111 1100 0100 0111 0011 0000 0000"))
    # annex: frequency domain of the first DATA symbol, subcarriers -26..-22 (16-QAM, x sqrt(10))
    sym0 = np.round(d["symbols"][0][:5] * np.sqrt(10)).astype(complex)
    assert np.array_equal(sym0, [-1 + 1j, -1 + 1j, 1 + 1j, -3 - 3j, 1 + 3j]), sym0


def test_annex_preamble_time_domain():
    # Annex time-domain short / long training samples (3-decimal tables; also in the openofdm
    # decoder, scripts/decode.py, SHORT_PREAMBLE_TXT / LONG_PREAMBLE_TXT)
    wave = wifi._ofdm_waveform(ANNEX_PSDU, 36, 0b1011101)
    stf = {16: 0.046 + 0.046j, 17: -0.132 + 0.002j, 18: -0.013 - 0.079j, 19: 0.143 - 0.013j,
           20: 0.092 + 0.0j, 25: 0.002 - 0.132j, 26: -0.079 - 0.013j, 27: -0.013 + 0.143j}
    for k, v in stf.items():
        assert abs(wave[k] - v) < 1.5e-3, (k, wave[k], v)
    assert abs(wave[0] - (0.023 + 0.023j)) < 1.5e-3             # windowed first sample
    ltf = {1: 0.012 - 0.098j, 2: 0.092 - 0.106j, 3: -0.092 - 0.115j, 32: 0.156 + 0.0j,
           33: -0.005 - 0.120j, 64: -0.156 + 0.0j, 96: 0.156 + 0.0j, 159: -0.005 + 0.120j}
    for k, v in ltf.items():
        assert abs(wave[160 + k] - v) < 1.5e-3, (k, wave[160 + k], v)
    # LTF sample 0 is -0.078 (windowed); in the packet it overlaps the STF's last half sample
    assert abs(wave[160] - (-0.078 + 0.023 + 0.023j)) < 1.5e-3


def test_scrambler_and_pilot_polarity():
    # 802.11a: the 127-bit scrambler sequence from the all-ones state, as printed in the standard
    ref = bits("00001110 11110010 11001001 00000010 00100110 00101110 10110110 00001100 "
               "11010100 11100111 10110100 00101010 11111010 01010001 10111000 1111111")
    assert np.array_equal(wifi._SCR127, ref)
    # pilot polarity p_0..p_31 (802.11a; same list in openofdm scripts/decode.py)
    pol = [1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1,
           1, 1, 1, 1, 1, 1, -1, 1]
    assert np.array_equal(wifi._POLARITY[:32], pol)
    # descrambling: any 7 received SERVICE bits identify the scrambler state
    for seed in (1, 0b1011101, 93, 127):
        seq = wifi._lfsr(seed, 300)
        assert np.array_equal(wifi.WifiReceiver._descramble(seq.copy()), np.zeros(300, np.uint8))


def test_interleaver_and_coder_independent_formulation():
    # Deinterleaver written as in gr-ieee802-11 lib/utils.cc (and openofdm): it must invert ours
    for nbpsc in (1, 2, 4, 6):
        ncbps = 48 * nbpsc
        s = max(nbpsc // 2, 1)
        first = [s * (j // s) + (j + (16 * j) // ncbps) % s for j in range(ncbps)]
        second = [16 * i - (ncbps - 1) * ((16 * i) // ncbps) for i in range(ncbps)]
        perm = wifi._PERM[nbpsc]                      # coded bit k -> transmitted position
        for k in range(ncbps):
            assert second[first[perm[k]]] == k
    # encoder as a shift register with the masks 0155 / 0117 (gr-ieee802-11 convention)
    data = RNG.integers(0, 2, 500).astype(np.uint8)
    out, st = [], 0
    for b in data:
        st = ((st << 1) & 0x7E) | int(b)
        out += [bin(st & 0o155).count("1") & 1, bin(st & 0o117).count("1") & 1]
    assert np.array_equal(wifi._conv_encode(data), out)
    # puncturing 3/4 keeps A0 B0 A1 B2, 2/3 keeps A0 B0 A1 (802.11a; gr-ieee802-11 puncturing())
    m = np.arange(12)
    assert list(wifi._puncture(m, 4)) == [0, 1, 2, 5, 6, 7, 8, 11]
    assert list(wifi._puncture(m, 3)) == [0, 1, 2, 4, 5, 6, 8, 9, 10]


def test_viterbi():
    # rate 1/2, 3/4, 2/3 with channel bit errors (5-10 % raw) -> error-free after decoding
    for den, sd in ((2, 0.6), (4, 0.45), (3, 0.5)):
        data = RNG.integers(0, 2, 600).astype(np.uint8)
        data[-6:] = 0
        coded = wifi._puncture(wifi._conv_encode(data), den).astype(np.float32) * 2 - 1
        rx = coded + RNG.standard_normal(coded.size).astype(np.float32) * sd
        assert np.sum((rx > 0) != (coded > 0)) > 0.01 * coded.size
        dec = wifi.viterbi_decode(wifi._depuncture(rx, den), data.size)
        assert int(np.sum(dec != data)) == 0, (den, int(np.sum(dec != data)))
    # not terminated: still decodes a prefix
    data = RNG.integers(0, 2, 90).astype(np.uint8)
    llr = wifi._conv_encode(data).astype(np.float32) * 2 - 1
    assert np.array_equal(wifi.viterbi_decode(llr, 90, terminated=False), data)


def test_dsss_plcp_reference():
    # 802.11b PLCP CRC example (text of IEEE 802.11 doc 98/342 "Harris proposal", adopted in
    # 802.11b): SIGNAL/SERVICE/LENGTH of a DBPSK packet of 192 us (24 octets) =
    # 0101 0000 0000 0000 0000 0011 0000 0000 -> CRC 0101 1011 0101 0111 (leftmost bit first in time)
    hdr = bits("0101 0000 0000 0000 0000 0011 0000 0000")
    assert np.array_equal(wifi.plcp_crc16(hdr), bits("0101 1011 0101 0111"))
    assert np.array_equal(wifi._dsss_header_bits(1.0, 24), np.concatenate((hdr, bits("0101 1011 0101 0111"))))
    # SFD F3A0h sent LSB first; DQPSK dibit (d0 first) 00:0, 01:+90, 11:180, 10:-90 degrees
    assert np.array_equal(wifi._SFD_BITS, bits("0000 0101 1100 1111"))
    assert wifi._DQPSK_PHASE == {(0, 0): 0.0, (0, 1): np.pi / 2, (1, 1): np.pi, (1, 0): -np.pi / 2}
    assert list(wifi.BARKER) == [1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1]
    # self-synchronising descrambler recovers data after 7 bits, whatever the seed
    data = RNG.integers(0, 2, 400).astype(np.uint8)
    for seed in (0b1101100, 0b0011011, 5):
        assert np.array_equal(wifi._dsss_descramble(wifi._dsss_scramble(data, seed))[7:], data[7:])
    # long-preamble SYNC: 128 scrambled ones
    assert np.all(wifi._dsss_descramble(wifi._dsss_scramble(np.ones(128, np.uint8)))[7:] == 1)


# ---------------------------------------------------------------------------------------------
# MAC frames
# ---------------------------------------------------------------------------------------------
def test_build_and_parse_beacon():
    ie = rid.wifi_vendor_ie(rid_pack(), 9)
    b = wifi.build_beacon("60:60:1F:AB:CD:EF", "DJI-RID", ie, seq=77, channel=6)
    assert wifi.fcs(b[:-4]) == b[-4:]
    assert b[0] == 0x80 and b[1] == 0 and b[4:10] == b"\xff" * 6
    assert b[10:16] == b[16:22] == bytes.fromhex("60601fabcdef")
    assert int.from_bytes(b[22:24], "little") >> 4 == 77
    assert int.from_bytes(b[32:34], "little") == 100 and int.from_bytes(b[34:36], "little") & 1   # ESS
    elems = list(wifi.iter_ies(b[36:-4]))
    assert elems[0] == (0, b"DJI-RID")
    assert elems[1][0] == 1 and 0x82 in elems[1][1]                          # supported rates, 1M basic
    assert (3, bytes([6])) in elems                                         # DS parameter set: channel
    assert b[-4 - len(ie):-4] == ie                                         # extra IEs last
    m = wifi.parse_mgmt(b[:-4])
    assert m["kind"] == "Beacon" and m["subtype"] == 8 and m["ssid"] == "DJI-RID"
    assert m["sa"] == m["bssid"] == "60:60:1f:ab:cd:ef" and m["seq"] == 77 and m["interval_tu"] == 100
    msgs = rid.from_wifi_ies(m["ies"])
    assert sorted(x["kind"] for x in msgs) == [0, 1, 4, 5]
    b5 = wifi.build_beacon("02:00:00:00:00:01", "x", b"", channel=149)
    assert (3, bytes([149])) in list(wifi.iter_ies(b5[36:-4]))
    # probe response, action (Wi-Fi NAN carries Remote ID in action frames), data, too short
    pr = bytes([0x50, 0]) + b[2:-4]
    assert wifi.parse_mgmt(pr)["kind"] == "Probe response" and wifi.parse_mgmt(pr)["ssid"] == "DJI-RID"
    act = bytes([0xD0, 0, 0, 0]) + b"\xff" * 6 + bytes(6) + bytes(6) + bytes(2) + bytes([4, 9, 0x50, 0x6F, 0x9A, 0x13])
    a = wifi.parse_mgmt(act)
    assert a["subtype"] == 13 and a["kind"] == "Action" and a["ies"] == bytes([4, 9, 0x50, 0x6F, 0x9A, 0x13])
    assert wifi.parse_mgmt(bytes([0x08, 0x01]) + bytes(30)) is None
    assert wifi.parse_mgmt(b[:20]) is None


# ---------------------------------------------------------------------------------------------
# Receiver
# ---------------------------------------------------------------------------------------------
def test_ofdm_receive_remote_id():
    for rate, snr in ((6, 10.0), (12, 12.0), (24, 15.0)):
        for cfo in (-118e3, 117e3):
            b = rid_beacon(rate)
            sig = wifi.modulate_ofdm(b, rate)
            lead = BLOCK - sig.size // 2 + int(RNG.integers(-200, 200))   # straddles the 20 ms boundary
            x = channel(sig, snr, cfo, 2 * BLOCK, lead)
            got, rx = receive(x)
            g = assert_rid(got, b, "OFDM", rate)
            assert abs(g["cfo_hz"] - cfo) < 10e3, (g["cfo_hz"], cfo)
            assert rx.frames == 1 and rx.fcs_errors == 0
    # 5 GHz channel 149, a long beacon with a 20 ppm clock error (carrier and symbol clock)
    b = wifi.build_beacon("60:60:1f:00:00:95", "R", rid.wifi_vendor_ie(rid_pack()) * 8, channel=149)
    x = channel(wifi.modulate_ofdm(b, 6), 12.0, 0.0, 2 * BLOCK, int(RNG.integers(0, BLOCK)), ppm=20, fc=5.745e9)
    got, _ = receive(x, center_hz=5745e6)
    assert any(g["frame"] == b[:-4] for g in got)


def test_dsss_receive_remote_id():
    for rate, snr in ((1.0, 10.0), (2.0, 12.0)):
        for cfo in (-58e3, 59e3):
            b = rid_beacon(int(rate * 10))
            sig = wifi.modulate_dsss(b, rate)
            lead = BLOCK - sig.size // 3 + int(RNG.integers(-200, 200))
            x = channel(sig, snr, cfo, 2 * BLOCK, lead)
            got, rx = receive(x)
            g = assert_rid(got, b, "DSSS", rate)
            assert abs(g["cfo_hz"] - cfo) < 3e3, (g["cfo_hz"], cfo)
            assert rx.frames == 1 and rx.fcs_errors == 0
    # a 1500-byte 1 Mb/s beacon (12 ms) with a 25 ppm clock error spans three blocks
    b = wifi.build_beacon("60:60:1f:00:00:01", "L", rid.wifi_vendor_ie(rid_pack()) * 9)
    x = channel(wifi.modulate_dsss(b, 1.0), 10.0, 20e3, 3 * BLOCK, BLOCK - 100_000, ppm=-25)
    got, _ = receive(x)
    assert any(g["frame"] == b[:-4] for g in got)


def test_several_bursts_in_one_block():
    frames = [rid_beacon(i) for i in range(4)]
    sigs = [wifi.modulate_ofdm(frames[0], 6), wifi.modulate_dsss(frames[1], 1.0),
            wifi.modulate_ofdm(frames[2], 24), wifi.modulate_ofdm(frames[3], 12)]
    gap = int(16e-6 * FS)                                     # SIFS-like gaps
    sig = np.concatenate([np.concatenate((s, np.zeros(gap, np.complex64))) for s in sigs])
    x = channel(sig, 18.0, 30e3, 3 * BLOCK, 20_000)
    got, rx = receive(x)
    for f in frames:
        assert any(g["frame"] == f[:-4] for g in got), [len(g["frame"]) for g in got]
    assert rx.frames == 4


def test_non_management_frames_skipped():
    data = bytes([0x08, 0x01, 0x2C, 0x00]) + bytes(range(6)) * 3 + bytes(2) + bytes(range(90))
    data = data + wifi.fcs(data)
    ack = bytes([0xD4, 0x00, 0x00, 0x00, 1, 2, 3, 4, 5, 6])
    ack = ack + wifi.fcs(ack)
    beacon = rid_beacon(3)
    sigs = [wifi.modulate_ofdm(data, 6), wifi.modulate_ofdm(ack, 24), wifi.modulate_dsss(data, 1.0),
            wifi.modulate_ofdm(data, 54), wifi.modulate_dsss(beacon, 1.0), wifi.modulate_ofdm(beacon, 6)]
    sig = np.concatenate([np.concatenate((s, np.zeros(2000, np.complex64))) for s in sigs])
    x = channel(sig, 25.0, -20e3, 2 * BLOCK, 50_000)
    got, rx = receive(x, management_only=True)
    assert [g["frame"] for g in got] == [beacon[:-4]] * 2 and rx.fcs_errors == 0
    got, rx = receive(x, management_only=False)
    kinds = [(g["phy"], g["frame"][0]) for g in got]
    assert kinds.count(("OFDM", 0x08)) == 2 and kinds.count(("DSSS", 0x08)) == 1, kinds
    assert ("OFDM", 0xD4) in kinds and kinds.count(("OFDM", 0x80)) == 1 and kinds.count(("DSSS", 0x80)) == 1


def test_noise_only_and_odd_input():
    got = []
    rx = wifi.WifiReceiver(got.append)
    noise = (RNG.standard_normal(2 * BLOCK) + 1j * RNG.standard_normal(2 * BLOCK)).astype(np.complex64) * 0.01
    for k in range(0, noise.size, BLOCK):
        rx.process(noise[k:k + BLOCK], FS, 2437e6)
    # HackRF-like int8 samples with a DC offset, odd and tiny block sizes, complex128, empty
    q = np.round(noise[:BLOCK] * 400 + (6 + 3j))
    q = (np.clip(q.real, -127, 127) + 1j * np.clip(q.imag, -127, 127)) / 128
    pos = 0
    for size in (1, 7, 31, 1000, 123_457, 4096, 300_000):
        rx.process(q[pos:pos + size].astype(np.complex128), FS, 5745e6)
        pos += size
    rx.process(np.zeros(0, np.complex64), FS, 2437e6)
    rx.process(np.zeros(BLOCK, np.complex64), FS, 2437e6)          # digital silence
    rx.process(noise[:BLOCK], 10e6, 2437e6)                         # unsupported rate: ignored
    rx.gap()
    rx.reset()
    rx.process(noise[:BLOCK], FS, 2437e6)
    assert got == [] and rx.frames == 0 and rx.fcs_errors == 0


def test_cpu_benchmark():
    """Half a second of IQ; targets are 0.25 s (noise) and 0.8 s (traffic) of CPU per second."""
    rng = np.random.default_rng(4)
    n = BLOCK * 25
    sigma = 0.3 / np.sqrt(2 * 10 ** 2)                               # 20 dB below the OFDM RMS
    noise = (sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    beacons = [rid_beacon(i) for i in range(15)]
    sigs = [wifi.modulate_ofdm(b, 6) for b in beacons[:10]] + [wifi.modulate_dsss(b, 1.0) for b in beacons[10:]]
    for i in range(100):
        f = (bytes([0xD4, 0, 0, 0]) + bytes(6)) if i % 2 else bytes([0x08, 1, 0, 0]) + bytes(rng.integers(
            0, 256, int(rng.integers(40, 160))).astype(np.uint8))
        sigs.append(wifi.modulate_ofdm(f + wifi.fcs(f), int(rng.choice([6, 12, 24, 54]))))
    x = noise.copy()
    order = rng.permutation(len(sigs))
    step = (n - sum(s.size for s in sigs)) // (len(sigs) + 1)
    pos = step // 2
    for k in order:
        s = sigs[k]
        x[pos:pos + s.size] += s * np.exp(2j * np.pi * rng.uniform(-1e5, 1e5) * np.arange(s.size) / FS)
        pos += s.size + step
    results = {}
    for name, data in (("noise", noise), ("traffic", x)):
        got = []
        rx = wifi.WifiReceiver(got.append)
        t = time.process_time()
        for k in range(0, n, BLOCK):
            rx.process(data[k:k + BLOCK], FS, 2437e6)
        results[name] = (time.process_time() - t) / (n / FS)          # CPU seconds per second of IQ
        if name == "traffic":
            assert sum(1 for g in got if g["frame"] + wifi.fcs(g["frame"]) in beacons) == 15, len(got)
    print(f"  CPU per second of IQ: noise {results['noise']:.3f} s, traffic {results['traffic']:.3f} s")
    assert results["noise"] < 3 * 0.25 and results["traffic"] < 3 * 0.8, results


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("ok")
