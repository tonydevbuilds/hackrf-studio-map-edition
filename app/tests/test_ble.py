"""Self-tests for the Bluetooth LE advertising receiver (decoders/ble.py), no hardware needed.

    python -m pytest tests/test_ble.py      or      python tests/test_ble.py
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import ble, remoteid  # noqa: E402

# ---------------------------------------------------------------------------------------------
# Independent reference data (not produced by our code)
# ---------------------------------------------------------------------------------------------
# A real ADV_IND captured off the air by an Ubertooth One (dewhitened by the Ubertooth), from
# scapy's regression tests: test/scapy/layers/bluetooth4LE.uts, "DLT_BLUETOOTH_LE_LL with PPI"
# (github.com/secdev/scapy). After the access address d6be898e: header 40 14 (ADV_IND, TxAdd=1,
# length 20), AdvA 4d9550 16fe76 (air order), AdvData (Apple, 14 bytes), then the CRC 5a f0 04.
CAPTURED_PDU = bytes.fromhex("4014" "4d955016fe76" "02011a0aff4c0010050b1c0ea836")
CAPTURED_CRC = bytes.fromhex("5af004")
# Two more from the same scapy test file, whose CRC bytes scapy's own BTLE.compute_crc made:
# "Default build" (empty ADV_IND) and the SCAN_REQ in "BTLE_DATA + EIR_ShortenedLocalName".
SCAPY_VECTORS = [
    (bytes.fromhex("0006000000000000"), bytes.fromhex("5a3960")),
    (bytes.fromhex("030c" "aaaaaaaaaaaa" "bbbbbbbbbbbb"), bytes.fromhex("07b261")),
]
# Whitening of all-zero data = the whitening sequence itself, byte by byte (LSB first), from
# JiaoXianjun/BTLE (a HackRF BLE transceiver): host/btle-tools/src/scramble_table.h,
# rows 37, 38 and 39 of scramble_table[40][42].
BTLE_SCRAMBLE = {
    37: "8dd257a13da766b0753111489677f8e346e9abd09e5333d8ba980824cb3bfc71a3f45568cfa9196c5d4c",
    38: "d6c5442059dee18f1ba5af427b4ecd60eb6222902ceff0c78dd257a13da766b0753111489677f8e346e9",
    39: "1f374a5f85f69c9ac1d6c5442059dee18f1ba5af427b4ecd60eb6222902ceff0c78dd257a13da766b075",
}
# Ubertooth firmware (greatscottgadgets/ubertooth, firmware/bluetooth_rxtx/bluetooth_le.h):
# the 127-bit whitening sequence whitening[] and each channel index's start in it.
UBERTOOTH_WHITENING = (
    "1111010101000010110111100111001010110011000001101101011101000110"
    "010001000000100100110100111101110000111111100011101100010100101")
UBERTOOTH_WHITENING_INDEX = [
    70, 62, 120, 111, 77, 46, 15, 101, 66, 39, 31, 26, 80, 83, 125, 89, 10, 35, 8, 54,
    122, 17, 33, 0, 58, 115, 6, 94, 86, 49, 52, 20, 40, 27, 84, 90, 63, 112, 47, 102]


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _bits(data: bytes) -> list[int]:
    return [(b >> i) & 1 for b in data for i in range(8)]


def _rid_adv(i: int) -> bytes:
    """A Remote ID advertising payload; mostly Location messages, some other kinds."""
    k = i % 4
    if k == 3:
        msg = remoteid.encode_basic_id(f"1581F5FKD22{i:05d}")
    elif k == 2:
        msg = remoteid.encode_operator_id(f"FIN87astrdge{i:04d}")
    else:
        msg = remoteid.encode_location(37.7749 + 1e-4 * i, -122.4194 - 2e-4 * i, 120.0 + i, 45.0 + i,
                                       7.5 + 0.25 * i, (37 * i) % 360, vspeed=1.5)
    return remoteid.ble_adv_data(msg, counter=i)


def _packets(n: int, rng, pdu_type: int = ble.ADV_NONCONN_IND, tx_add: int = 1):
    out = []
    for i in range(n):
        addr = "%02X:%02X:%02X:%02X:%02X:%02X" % tuple(rng.integers(0, 256, 6))
        out.append((addr, _rid_adv(i), pdu_type, tx_add))
    return out


def _stream(fs, center, channel, pkts, rng, snr_db=None, cfo=0.0, dc=0j, amp=1.0,
            gap_us=(150.0, 1200.0)):
    """Packets on `channel` as seen by a receiver tuned to `center`: random gaps, carrier
    offset, white noise (SNR in 1 MHz) and a constant DC term. Ends with 4 ms of quiet so
    that the receiver (which lags ~1.5 ms) has seen the last packet."""
    parts = [np.zeros(int(rng.uniform(50, 600) * 1e-6 * fs), np.complex64)]
    for addr, data, ptype, tx_add in pkts:
        parts.append(ble.modulate_adv(addr, data, channel, fs, pdu_type=ptype, tx_add=tx_add))
        parts.append(np.zeros(int(rng.uniform(*gap_us) * 1e-6 * fs), np.complex64))
    parts.append(np.zeros(int(4e-3 * fs), np.complex64))
    x = np.concatenate(parts).astype(np.complex128) * amp
    off = ble.ADV_CHANNELS[channel] - center + cfo
    x *= np.exp(1j * (2 * np.pi * off / fs * np.arange(x.size) + rng.uniform(0, 2 * np.pi)))
    if snr_db is not None:
        sigma = amp * math.sqrt(fs / 1e6 / 10 ** (snr_db / 10) / 2)
        x += sigma * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    return (x + dc).astype(np.complex64)


def _receive(iq, fs, center, rng, block=None, rx=None, got=None):
    """Feed `iq` in random-sized blocks (so packets straddle block boundaries)."""
    if got is None:
        got = []
    if rx is None:
        rx = ble.BleAdvReceiver(got.append)
    nominal = int(0.02 * fs) if block is None else block
    k = 0
    while k < iq.size:
        n = int(rng.integers(max(1, nominal // 3), 2 * nominal + 1))
        rx.process(iq[k:k + n], fs, center)
        k += n
    return rx, got


def _check(got, pkts, channel, need=None):
    sent = {(a, d): (pt, tx) for a, d, pt, tx in pkts}
    keys = [(p["adv_addr"], p["adv_data"]) for p in got]
    assert len(keys) == len(set(keys)), "a packet was reported twice"
    for p in got:
        key = (p["adv_addr"], p["adv_data"])
        assert key in sent, f"packet that was never sent: {p}"
        assert p["channel"] == channel, p
        assert (p["pdu_type"], p["tx_add"]) == sent[key], p
        assert isinstance(p["rssi_db"], float), p
        msgs = remoteid.from_ble_adv_data(p["adv_data"])
        if msgs or remoteid.from_ble_adv_data(key[1]):
            assert msgs and msgs == remoteid.from_ble_adv_data(key[1]), (msgs, key)
    need = len(pkts) if need is None else need
    assert len(got) >= need, f"decoded {len(got)} of {len(pkts)} packets (need {need})"


# ---------------------------------------------------------------------------------------------
# bit-exact link layer, checked against independent references
# ---------------------------------------------------------------------------------------------
def test_crc_reference_vectors():
    assert ble.crc24(CAPTURED_PDU) == int.from_bytes(CAPTURED_CRC, "little")
    assert ble.crc24(CAPTURED_PDU).to_bytes(3, "little") == CAPTURED_CRC
    for pdu, crc in SCAPY_VECTORS:
        assert ble.crc24(pdu, 0x555555).to_bytes(3, "little") == crc, pdu.hex()
    # one flipped bit anywhere must break it
    bad = bytearray(CAPTURED_PDU)
    bad[9] ^= 0x10
    assert ble.crc24(bytes(bad)) != int.from_bytes(CAPTURED_CRC, "little")


def test_whitening_reference_tables():
    for ch, hexrow in BTLE_SCRAMBLE.items():
        row = bytes.fromhex(hexrow)
        assert ble.whiten(bytes(len(row)), ch) == row, ch
    seq = [int(c) for c in UBERTOOTH_WHITENING]
    assert len(seq) == 127
    for ch in range(40):
        start = UBERTOOTH_WHITENING_INDEX[ch]
        want = [seq[(start + i) % 127] for i in range(8 * 45)]
        assert _bits(ble.whiten(bytes(45), ch)) == want, ch
    # whitening is its own inverse
    data = bytes(range(40))
    assert ble.whiten(ble.whiten(data, 38), 38) == data


def test_on_air_bits_of_captured_packet():
    """Preamble, access address and whitened PDU+CRC of a real packet, bit for bit, built from
    the reference tables (BTLE scramble table for the whitening, the capture for the CRC)."""
    for ch in (37, 38, 39):
        white = bytes(a ^ b for a, b in zip(CAPTURED_PDU + CAPTURED_CRC, bytes.fromhex(BTLE_SCRAMBLE[ch])))
        want = _bits(bytes([0xAA]) + bytes.fromhex("d6be898e") + white)
        got = [int(b) for b in ble.adv_packet_bits(CAPTURED_PDU, ch)]
        assert got == want, ch
    # the receiver hands back exactly what the Ubertooth captured
    addr = "76:FE:16:50:95:4D"                          # display order of air bytes 4d 95 50 16 fe 76
    pdu = ble.build_adv_pdu(addr, CAPTURED_PDU[8:], pdu_type=ble.ADV_IND, tx_add=1)
    assert pdu == CAPTURED_PDU
    fs = 8e6
    rng = np.random.default_rng(3)
    iq = _stream(fs, 2426e6 + 2.5e6, 38, [(addr, CAPTURED_PDU[8:], ble.ADV_IND, 1)], rng, snr_db=25,
                 cfo=40e3)
    rx, got = _receive(iq, fs, 2426e6 + 2.5e6, rng)
    assert len(got) == 1 and rx.packets == 1, got
    p = got[0]
    assert p["adv_addr"] == addr and p["pdu_type"] == 0 and p["tx_add"] == 1 and p["channel"] == 38
    assert p["adv_data"] == CAPTURED_PDU[8:]
    assert abs(p["cfo_hz"] - 40e3) < 10e3, p


def test_pdu_header_layout():
    pdu = ble.build_adv_pdu("C0:11:22:33:44:55", b"\x02\x01\x06", pdu_type=6, tx_add=1)
    assert pdu[0] == 0x46 and pdu[1] == 9                # type in bits 0-3, TxAdd bit 6, length
    assert pdu[2:8] == bytes.fromhex("5544332211c0")   # AdvA sent LSB first
    assert ble.build_adv_pdu("C0:11:22:33:44:55", b"", pdu_type=0, tx_add=0)[:2] == b"\x00\x06"
    try:
        ble.build_adv_pdu("C0:11:22:33:44:55", bytes(32))
    except ValueError:
        pass
    else:
        raise AssertionError("32 bytes of AdvData must be refused")


def test_modulator_waveform():
    fs = 8e6
    data = _rid_adv(0)
    x = ble.modulate_adv("C0:11:22:33:44:55", data, 37, fs)
    bits = ble.adv_packet_bits(ble.build_adv_pdu("C0:11:22:33:44:55", data), 37)
    assert x.dtype == np.complex64 and bits.size == 376
    nz = np.flatnonzero(np.abs(x) > 0.5)
    lead, tail = nz[0], x.size - 1 - nz[-1]
    assert 2e-6 * fs <= lead <= 10e-6 * fs and 2e-6 * fs <= tail <= 10e-6 * fs, (lead, tail)
    assert np.allclose(np.abs(x[nz[0]:nz[-1] + 1]), 1.0, atol=1e-4)
    assert abs((nz[-1] + 1 - nz[0]) - bits.size * fs / 1e6) <= 2
    # instantaneous frequency at each symbol centre: a 1 is a positive deviation (Core Vol 6 B 3.1)
    f = np.angle(x[nz[0] + 1:nz[-1] + 1] * np.conj(x[nz[0]:nz[-1]])) * fs / (2 * np.pi)
    sps = int(fs / 1e6)
    centres = f[np.arange(bits.size) * sps + sps // 2 - 1]
    assert np.array_equal(centres > 0, bits.astype(bool))
    assert 0.9 * 250e3 < np.max(np.abs(f)) < 1.05 * 250e3        # modulation index 0.5


def test_channels_in_band():
    assert ble.channels_in_band(20e6, 2406e6) == [37]
    assert ble.channels_in_band(20e6, 2402e6 + 8.8e6) == [37]
    assert ble.channels_in_band(20e6, 2402e6 + 8.9e6) == []
    assert ble.channels_in_band(8e6, 2426e6 - 2.8e6) == [38]
    assert ble.channels_in_band(4e6, 2480e6 + 0.8e6) == [39]
    assert ble.channels_in_band(4e6, 2480e6 + 0.9e6) == []
    assert ble.channels_in_band(20e6, 2440e6) == []
    assert ble.channels_in_band(2e6, 2402e6) == []


# ---------------------------------------------------------------------------------------------
# receiver
# ---------------------------------------------------------------------------------------------
def test_roundtrip_rates_cfo_noise_dc():
    """4, 8 and 20 Msps; +-150 kHz carrier offset; 15 dB SNR; DC spike; random gaps and blocks."""
    rng = np.random.default_rng(1)
    setups = [(4e6, 38, 2426e6 + 0.6e6), (8e6, 37, 2402e6 - 2.5e6), (20e6, 39, 2480e6 - 4e6),
              (20e6, 37, 2402e6 + 4e6)]
    for fs, ch, center in setups:
        for cfo in (150e3, -150e3):
            pkts = _packets(6, rng)
            iq = _stream(fs, center, ch, pkts, rng, snr_db=15, cfo=cfo, dc=0.2 - 0.1j)
            rx, got = _receive(iq, fs, center, rng)
            _check(got, pkts, ch)
            assert rx.packets == len(got) and rx.crc_errors == 0, (rx.packets, rx.crc_errors)
            assert all(abs(p["cfo_hz"] - cfo) < 15e3 for p in got), [p["cfo_hz"] for p in got]
            loc = [m for p in got for m in remoteid.from_ble_adv_data(p["adv_data"]) if m["kind"] == 1]
            assert loc and all(abs(m["lat"] - 37.77) < 0.01 for m in loc)


def test_low_snr_12db():
    rng = np.random.default_rng(2)
    fs, ch, center = 8e6, 38, 2426e6 + 2e6
    pkts = _packets(30, rng)
    iq = _stream(fs, center, ch, pkts, rng, snr_db=12, cfo=150e3, dc=0.05)
    _rx, got = _receive(iq, fs, center, rng)
    _check(got, pkts, ch, need=27)


def test_channel_on_the_dc_spike():
    """Channel exactly at the tuned frequency, under a DC term stronger than the signal."""
    rng = np.random.default_rng(4)
    fs = 8e6
    pkts = _packets(5, rng)
    iq = _stream(fs, 2402e6, 37, pkts, rng, snr_db=20, cfo=60e3, dc=1.5 + 0.5j)
    _rx, got = _receive(iq, fs, 2402e6, rng)
    _check(got, pkts, 37)


def test_block_straddling_and_reset():
    rng = np.random.default_rng(5)
    fs, ch, center = 8e6, 37, 2404e6
    pkts = _packets(6, rng)
    iq = _stream(fs, center, ch, pkts, rng, snr_db=20, cfo=-80e3, dc=0.1)
    # blocks cut every packet in half: find the packets and split at their middles
    env = np.abs(iq - 0.1) > 0.5
    edges = np.flatnonzero(np.diff(env.astype(np.int8)))
    cuts = [0] + [int((a + b) // 2) for a, b in zip(edges[::2], edges[1::2])] + [iq.size]
    got = []
    rx = ble.BleAdvReceiver(got.append)
    for a, b in zip(cuts[:-1], cuts[1:]):
        rx.process(iq[a:b], fs, center)
    _check(got, pkts, ch)
    # tiny blocks
    rx2, got2 = _receive(iq, fs, center, rng, block=777)
    _check(got2, pkts, ch)
    # reset (dropped samples): state is forgotten, counters are kept, decoding goes on
    rx.reset()
    pkts2 = _packets(3, rng)
    iq2 = _stream(fs, center, ch, pkts2, rng, snr_db=20, cfo=30e3)
    n0 = len(got)
    _receive(iq2, fs, center, rng, rx=rx, got=got)
    _check(got[n0:], pkts2, ch)
    assert rx.packets == len(pkts) + len(pkts2)
    # retune to another channel / rate on the same receiver
    pkts3 = _packets(3, rng)
    iq3 = _stream(20e6, 2480e6 + 5e6, 39, pkts3, rng, snr_db=20)
    n1 = len(got)
    _receive(iq3, 20e6, 2480e6 + 5e6, rng, rx=rx, got=got)
    _check(got[n1:], pkts3, 39)


def test_back_to_back_packets():
    """A busy channel: packets 30-80 us apart (the noise-floor estimate must not climb)."""
    rng = np.random.default_rng(10)
    fs, ch, center = 8e6, 37, 2402e6 + 2.5e6
    pkts = _packets(25, rng)
    iq = _stream(fs, center, ch, pkts, rng, snr_db=18, cfo=-60e3, dc=0.1, gap_us=(30.0, 80.0))
    _rx, got = _receive(iq, fs, center, rng)
    _check(got, pkts, ch)


def test_pdu_types_addresses_and_level():
    rng = np.random.default_rng(6)
    fs, ch, center = 20e6, 38, 2426e6 - 3e6
    pkts = [("C0:11:22:33:44:55", _rid_adv(0), ble.ADV_IND, 0),
            ("12:34:56:78:9A:BC", b"\x02\x01\x06\x05\x09test", ble.ADV_SCAN_IND, 1),
            ("FE:DC:BA:98:76:54", b"", ble.ADV_NONCONN_IND, 1),
            ("00:00:00:00:00:01", bytes(range(31)), ble.SCAN_RSP, 0)]
    iq = _stream(fs, center, ch, pkts, rng, snr_db=30, cfo=10e3, amp=0.25)
    _rx, got = _receive(iq, fs, center, rng)
    _check(got, pkts, ch)
    by_addr = {p["adv_addr"]: p for p in got}
    assert by_addr["C0:11:22:33:44:55"]["pdu_type"] == 0 and by_addr["C0:11:22:33:44:55"]["tx_add"] == 0
    assert by_addr["FE:DC:BA:98:76:54"]["adv_data"] == b""
    for p in got:
        assert abs(p["rssi_db"] - 20 * math.log10(0.25)) < 1.5, p["rssi_db"]


def test_modulation_index_range():
    rng = np.random.default_rng(7)
    fs, ch, center = 8e6, 39, 2480e6 - 2e6
    for h in (0.45, 0.55):
        pkts = _packets(4, rng)
        parts = [np.zeros(400, np.complex64)]
        for addr, data, _pt, _tx in pkts:
            bits = ble.adv_packet_bits(ble.build_adv_pdu(addr, data), ch)
            parts += [ble._gfsk(bits, fs, mod_index=h), np.zeros(int(rng.integers(1000, 6000)), np.complex64)]
        x = np.concatenate(parts + [np.zeros(40000, np.complex64)])
        x = x * np.exp(2j * np.pi * (ble.ADV_CHANNELS[ch] - center + 100e3) / fs * np.arange(x.size))
        x = x + 0.05 * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
        _rx, got = _receive(x.astype(np.complex64), fs, center, rng)
        _check(got, pkts, ch)


def test_noise_only_and_odd_input():
    rng = np.random.default_rng(8)
    for fs, center in ((4e6, 2402e6), (8e6, 2426e6 + 2e6), (20e6, 2480e6 - 4e6)):
        got = []
        rx = ble.BleAdvReceiver(got.append)
        n = int(0.05 * fs)
        iq = (0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) + 0.3 + 0.2j).astype(np.complex64)
        for k in range(0, n, int(0.02 * fs)):
            rx.process(iq[k:k + int(0.02 * fs)], fs, center)
        # a burst of loud non-BLE junk (random-phase noise, a carrier) must not produce packets
        rx.process((rng.standard_normal(20000) + 1j * rng.standard_normal(20000)).astype(np.complex64), fs, center)
        rx.process(np.ones(30000, np.complex64), fs, center)
        rx.process(np.zeros(0, np.complex64), fs, center)
        rx.process(np.zeros(1, np.complex64), fs, center)
        rx.process(np.zeros(5000, np.complex128), fs, center)
        rx.gap()
        rx.process(np.zeros(70000, np.complex64), fs, center)
        assert got == [] and rx.packets == 0, got
    # tuned where there is no advertising channel: nothing to do, no error
    rx = ble.BleAdvReceiver(got.append)
    rx.process(np.zeros(100000, np.complex64), 8e6, 2440e6)
    assert got == [] and rx.packets == 0


def test_cpu_budget():
    """Loose guard against slow code (the real budget is 0.5 s CPU per second at 20 Msps)."""
    rng = np.random.default_rng(9)
    fs, center = 20e6, 2402e6 + 4e6
    pkts = _packets(8, rng)
    iq = _stream(fs, center, 37, pkts, rng, snr_db=20, cfo=50e3, dc=0.05, gap_us=(5000, 20000))
    rx = ble.BleAdvReceiver(lambda p: None)
    blk = int(0.02 * fs)
    rx.process(iq[:blk], fs, center)                  # set-up cost is not part of the budget
    t = time.process_time()
    for k in range(blk, iq.size, blk):
        rx.process(iq[k:k + blk], fs, center)
    cpu = time.process_time() - t
    secs = (iq.size - blk) / fs
    assert cpu < 2.0 * secs, f"{cpu:.3f} s CPU for {secs:.3f} s of 20 Msps IQ"
    assert rx.packets >= 7


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("ok")
