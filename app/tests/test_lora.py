"""Self-tests for the LoRa receiver and the Meshtastic packet layer (no hardware needed).

    python -m pytest -q tests/test_lora.py      or      python tests/test_lora.py

Reference checks (independent of this project's own modulator):
* whitening table: gr-lora_sdr lib/tables.h (identical to LoRaPHY.m's table);
* CRC: the CRC-16/XMODEM check value, gr-lora_sdr add_crc's bitwise CRC,
  LoRaPHY calc_crc's rule for 1- and 2-byte payloads;
* header checksum: LoRaPHY's 5x12 GF(2) matrix, all 4096 inputs;
* Hamming: LoRaPHY hamming_encode's parity equations;
* symbols: a transcription of gr-lora_sdr's TX chain (whitening, header,
  add_crc, hamming_enc, interleaver, gray_demap) for SF7-12, CR 4/5-4/8, LDRO;
  symbol count against LoRaPHY calc_sym_num, sync word symbols against LoRaPHY
  (0x34 -> chirps 24, 32);
* AES: FIPS-197 appendix C, NIST SP 800-38A (as in Meshtastic's test_crypto),
  RFC 3686 counter mode;
* Meshtastic: a real default-key packet and real MQTT envelopes from
  austinmesh/bridger's tests, the PKI packet from Meshtastic's test_crypto
  (stays encrypted), channel hash 8 for LongFast;
* LoRaWAN: the example frame from the lora-packet README.
The PHY tests then run frames through lora_modulate (or modulate_symbols) and the receiver.
"""
import base64
import os
import struct
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import lora as L  # noqa: E402
from hackrf_studio.decoders import meshtastic as M  # noqa: E402

RNG = np.random.default_rng(20261221)

# gr-lora_sdr lib/tables.h whitening_seq[] (LoRaPHY.m whitening_seq is the same 255 bytes)
GR_WHITENING = bytes.fromhex(
    "fffefcf8f0e1c2850b172f5ebc78f1e3c68d1a3468d0a04080010204081123478e1c3871e2c48912254b972e5cb870e0"
    "c08103060c193264c992244993264d9b376edcb972e4c890204182050a152b56ad5bb66ddab56bd6ac59b265cb962c58"
    "b061c3870f1f3e7dfbf6eddbb76fdebd7af5ebd7ae5dba74e8d1a24488102143860d1b366cd8b163c78f1e3c79f3e7ce"
    "9c3973e6cc983162c58b162d5ab469d2a4489122458a142952a54a952a54a953a74e9d3b77eeddbb76ecd9b367cf9e3d"
    "7bf7efdfbf7efdfaf4e9d3a64c993366cd9a356ad4a851a3468c183060c183070e1d3a75ead5aa55ab57af5fbe7cf9f2"
    "e5ca942850a142840913274f9f3f7f")

# LoRaPHY.m header_checksum_matrix (rows c4..c0, columns = header nibbles 0..2, MSB first)
LORAPHY_HDR_MATRIX = np.array([
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1],
    [0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1],
    [0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1]])


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def receive(x, fs, channels, block_s=0.05, threaded=False):
    rx = L.LoraReceiver(fs, channels, threaded=threaded)
    step = max(1, int(fs * block_s))
    for i in range(0, len(x), step):
        rx.process(x[i:i + step])
    rx.flush()
    frames = rx.take_frames()
    st = rx.stats()
    rx.close()
    return frames, st


def channel(sf, bw, offset=0.0, label="test", freq=915e6):
    return {"freq_offset": offset, "sf": sf, "bw": bw, "label": label, "freq": freq}


def noise(n, sigma=0.05, rng=RNG):
    s = np.float32(sigma / np.sqrt(2))
    return (rng.standard_normal(n, dtype=np.float32) * s
            + 1j * rng.standard_normal(n, dtype=np.float32) * s).astype(np.complex64)


def gr_reference_symbols(payload, sf, cr, ldro):
    """gr-lora_sdr's transmit chain transcribed with its own conventions
    (MSB-first bit vectors, codewords d0 d1 d2 d3 p0.., interleaver
    inter[i][j] = cw[(i-j-1) mod sf_app][i], parity bit + 0 for reduced rate,
    gray_demap = binary-from-gray then +1).  Explicit header, CRC on."""
    def int2bool(v, n):
        return [(v >> (n - 1 - i)) & 1 for i in range(n)]

    def bool2int(b):
        v = 0
        for x in b:
            v = (v << 1) | x
        return v

    def crc16(crc, byte):                          # add_crc_impl::crc16
        for _ in range(8):
            if ((crc & 0x8000) >> 8) ^ (byte & 0x80):
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
            byte = (byte << 1) & 0xFF
        return crc

    n = len(payload)
    nib = []
    for i, b in enumerate(payload):                # whitening_impl
        w = b ^ GR_WHITENING[i]
        nib += [w & 0x0F, w >> 4]
    h = [n >> 4, n & 0x0F, (cr << 1) | 1]          # header_impl
    c4 = (h[0] >> 3 & 1) ^ (h[0] >> 2 & 1) ^ (h[0] >> 1 & 1) ^ (h[0] & 1)
    c3 = (h[0] >> 3 & 1) ^ (h[1] >> 3 & 1) ^ (h[1] >> 2 & 1) ^ (h[1] >> 1 & 1) ^ (h[2] & 1)
    c2 = (h[0] >> 2 & 1) ^ (h[1] >> 3 & 1) ^ (h[1] & 1) ^ (h[2] >> 3 & 1) ^ (h[2] >> 1 & 1)
    c1 = (h[0] >> 1 & 1) ^ (h[1] >> 2 & 1) ^ (h[1] & 1) ^ (h[2] >> 2 & 1) ^ (h[2] >> 1 & 1) ^ (h[2] & 1)
    c0 = (h[0] & 1) ^ (h[1] >> 1 & 1) ^ (h[2] >> 3 & 1) ^ (h[2] >> 2 & 1) ^ (h[2] >> 1 & 1) ^ (h[2] & 1)
    h += [c4, c3 << 3 | c2 << 2 | c1 << 1 | c0]
    crc = 0                                        # add_crc_impl
    for b in payload[:-2]:
        crc = crc16(crc, b)
    crc = crc ^ payload[-1] ^ (payload[-2] << 8)
    nib = h + nib + [crc & 0xF, (crc >> 4) & 0xF, (crc >> 8) & 0xF, (crc >> 12) & 0xF]
    cws = []                                       # hamming_enc_impl
    for cnt, v in enumerate(nib):
        cr_app = 4 if cnt < sf - 2 else cr
        d = int2bool(v, 4)
        if cr_app != 1:
            p0 = d[3] ^ d[2] ^ d[1]
            p1 = d[2] ^ d[1] ^ d[0]
            p2 = d[3] ^ d[2] ^ d[0]
            p3 = d[3] ^ d[1] ^ d[0]
            cws.append((d[3] << 7 | d[2] << 6 | d[1] << 5 | d[0] << 4 | p0 << 3 | p1 << 2 | p2 << 1 | p3)
                       >> (4 - cr_app))
        else:
            p4 = d[0] ^ d[1] ^ d[2] ^ d[3]
            cws.append(d[3] << 4 | d[2] << 3 | d[1] << 2 | d[0] << 1 | p4)
    out, pos, first = [], 0, True                  # interleaver_impl + gray_demap_impl
    N = 1 << sf
    while pos < len(cws):
        reduced = first or ldro
        sf_app = sf - 2 if reduced else sf
        cw_len = 8 if first else cr + 4
        blk = cws[pos:pos + sf_app]
        pos += sf_app
        cw_bin = [int2bool(blk[i] if i < len(blk) else 0, cw_len) for i in range(sf_app)]
        for i in range(cw_len):
            inter = [0] * sf
            for j in range(sf_app):
                inter[j] = cw_bin[(i - j - 1) % sf_app][i]
            if reduced:
                inter[sf_app] = sum(inter) % 2
            v = bool2int(inter)
            g = v
            for j in range(1, sf):
                g ^= v >> j
            out.append((g + 1) % N)
        first = False
    return out


# --------------------------------------------------------------------------
# coding: reference vectors
# --------------------------------------------------------------------------
def test_whitening_matches_reference_table():
    assert L.whitening_sequence(255) == GR_WHITENING
    assert L.WHITENING == GR_WHITENING


def test_crc16():
    assert L.crc16_ccitt(b"123456789") == 0x31C3          # CRC-16/XMODEM check value
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 17, 255):
        p = bytes(rng.integers(0, 256, n, dtype=np.uint8))
        c = L.payload_crc(p)
        if n == 1:                                          # LoRaPHY calc_crc special cases
            assert (c & 0xFF, c >> 8) == (p[-1], 0)
        elif n == 2:
            assert (c & 0xFF, c >> 8) == (p[-1], p[-2])
        ref = 0                                             # gr add_crc, bit by bit
        for b in p[:-2]:
            for _ in range(8):
                ref = (((ref << 1) ^ 0x1021) if ((ref & 0x8000) >> 8) ^ (b & 0x80) else (ref << 1)) & 0xFFFF
                b = (b << 1) & 0xFF
        assert c == ref ^ p[-1] ^ ((p[-2] if n >= 2 else 0) << 8)


def test_header_checksum_all_inputs():
    for v in range(4096):
        n0, n1, n2 = v >> 8, (v >> 4) & 15, v & 15
        bits = np.array([(x >> (3 - i)) & 1 for x in (n0, n1, n2) for i in range(4)])
        c = LORAPHY_HDR_MATRIX @ bits % 2
        want = (c[0] << 4) | (c[1] << 3) | (c[2] << 2) | (c[3] << 1) | c[4]
        assert L.header_checksum(n0, n1, n2) == want, v


def test_hamming_encode_and_decode():
    for nib in range(16):
        d = [(nib >> i) & 1 for i in range(4)]
        p1 = d[0] ^ d[2] ^ d[3]                  # LoRaPHY bit_reduce(nibble, [1 3 4]) etc. (1-based bits)
        p2 = d[0] ^ d[1] ^ d[3]
        p3 = d[0] ^ d[1] ^ d[2]
        p4 = d[0] ^ d[1] ^ d[2] ^ d[3]
        p5 = d[1] ^ d[2] ^ d[3]
        ref = {1: p4 << 4 | nib, 2: p5 << 5 | p3 << 4 | nib, 3: p2 << 6 | p5 << 5 | p3 << 4 | nib,
               4: p1 << 7 | p2 << 6 | p5 << 5 | p3 << 4 | nib}
        for cr in (1, 2, 3, 4):
            cw = L.hamming_encode(nib, cr)
            assert cw == ref[cr], (nib, cr)
            tab_nib, tab_st = L.HAMMING[cr]
            assert tab_nib[cw] == nib and tab_st[cw] == 0
            for bit in range(4 + cr):                 # every single-bit error
                bad = cw ^ (1 << bit)
                if cr >= 3:
                    assert tab_nib[bad] == nib and tab_st[bad] == 1
                else:
                    assert tab_st[bad] == 2


def test_symbols_match_gr_lora_sdr_chain():
    rng = np.random.default_rng(2)
    for sf in range(7, 13):
        for cr in (1, 2, 3, 4):
            for ldro in (False, True):
                for n in (2, 3, 9, 40):            # (gr-lora_sdr reads out of bounds for 1 byte)
                    p = bytes(rng.integers(0, 256, n, dtype=np.uint8))
                    mine = L.encode_symbols(p, sf, cr, True, ldro)
                    assert mine == gr_reference_symbols(p, sf, cr, ldro), (sf, cr, ldro, n)
    p = bytes(rng.integers(0, 256, 255, dtype=np.uint8))
    assert L.encode_symbols(p, 11, 1) == gr_reference_symbols(p, 11, 1, False)


def test_symbol_count_and_sync_word():
    for sf in range(7, 13):
        for cr in (1, 2, 3, 4):
            for ldro in (0, 1):
                for n in (1, 10, 100, 255):
                    want = 8 + max((4 + cr) * int(np.ceil((2 * n - sf + 7 + 4) / (sf - 2 * ldro))), 0)
                    assert L.symbol_count(n, sf, cr, True, bool(ldro)) == want       # LoRaPHY calc_sym_num
    assert L.sync_word_symbols(0x34) == (24, 32)       # LoRaPHY modulate: LoRaWAN netid chirps
    assert L.sync_word_symbols(0x2B) == (16, 88)       # Meshtastic
    assert L.sync_word_symbols(0x12) == (8, 16)
    # LDRO above 16 ms per symbol (SX127x/SX126x datasheets)
    assert L.use_ldro(11, 125e3) and L.use_ldro(12, 125e3) and L.use_ldro(12, 250e3)
    assert not L.use_ldro(11, 250e3) and not L.use_ldro(10, 125e3) and not L.use_ldro(12, 500e3)


def test_symbol_decode_with_errors():
    """encode -> (gr-lora_sdr hard demod mapping) -> decode, with symbol errors."""
    rng = np.random.default_rng(3)
    for sf in (7, 9, 12):
        for cr in (1, 2, 3, 4):
            for ldro in (False, True):
                p = bytes(rng.integers(0, 256, 30, dtype=np.uint8))
                s = L.encode_symbols(p, sf, cr, True, ldro)
                h = L.decode_header(s[:8], sf)
                assert h["valid"] and h["length"] == 30 and h["cr"] == cr and h["crc"]
                out, ok, fec = L.decode_payload(s[8:], sf, h, ldro)
                assert out == p and ok is True and fec == 0
                # one symbol per block off by one bin (the usual LoRa error): diagonal interleaving
                # puts at most one bit error in each codeword, which CR 4/7 and 4/8 correct
                bad = list(s)
                for b0 in range(8, len(bad), cr + 4):
                    bad[b0 + int(rng.integers(0, cr + 4))] += 1
                out, ok, fec = L.decode_payload(bad[8:], sf, h, ldro)
                if ldro:                                  # reduced rate: +-1 bin is absorbed
                    assert out == p and ok and fec == 0
                elif cr >= 3:
                    assert out == p and ok and fec > 0
                else:
                    assert ok is False
    # header symbols are reduced rate: +-1 bin off still decodes
    s = L.encode_symbols(b"hello", 10, 1)
    h = L.decode_header([k + (1 if i % 2 else -1) for i, k in enumerate(s[:8])], 10)
    assert h["valid"] and h["length"] == 5


# --------------------------------------------------------------------------
# AES and Meshtastic: reference vectors
# --------------------------------------------------------------------------
def test_aes_fips197_and_sp800_38a():
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    for kl, exp in ((16, "69c4e0d86a7b0430d8cdb78070b4c55a"), (24, "dda97ca4864cdfe06eaf70a0ec0d7191"),
                    (32, "8ea2b7ca516745bfeafc49904b496089")):
        assert M.AES(bytes(range(kl))).encrypt_block(pt).hex() == exp
    aes = M.AES(bytes.fromhex("603DEB1015CA71BE2B73AEF0857D77811F352C073B6108D72D9810A30914DFF4"))
    for p, c in (("6BC1BEE22E409F96E93D7E117393172A", "F3EED1BDB5D2A03C064B5A7E3DB181F8"),
                 ("AE2D8A571E03AC9C9EB76FAC45AF8E51", "591CCB10D410ED26DC5BA74A31362870"),
                 ("30C81C46A35CE411E5FBC1191A0A52EF", "B6ED21B99CA6F4F9F153E7B1BEAFED1D")):
        assert aes.encrypt_block(bytes.fromhex(p)).hex().upper() == c


def test_aes_ctr_rfc3686():
    cases = [
        ("AE6852F8121067CC4BF7A5765577F39E", "00000030000000000000000000000001", b"Single block msg",
         "E4095D4FB7A7B3792D6175A3261311B8"),
        ("7E24067817FAE0D743D6CE1F32539163", "006CB6DBC0543B59DA48D90B00000001", bytes(range(32)),
         "5104A106168A72D9790D41EE8EDAD388EB2E1EFC46DA57C8FCE630DF9141BE28"),
        ("776BEFF2851DB06F4C8A0542C8696F6C6A81AF1EEC96B4D37FC1D689E6C1C104", "00000060DB5672C97AA8F0B200000001",
         b"Single block msg", "145AD01DBF824EC7560863DC71E3E0C0"),
    ]
    for k, iv, pt, ct in cases:
        assert M.aes_ctr(bytes.fromhex(k), bytes.fromhex(iv), pt).hex().upper() == ct
        assert M.aes_ctr(bytes.fromhex(k), bytes.fromhex(iv), bytes.fromhex(ct)) == pt


def test_meshtastic_default_key_and_hash():
    assert M.expand_psk(b"\x01") == bytes.fromhex("d4f1bb3a20290759f0bcffabcf4e6901")
    assert M.parse_key("AQ==") == M.DEFAULT_KEY
    assert M.channel_hash("LongFast", M.DEFAULT_KEY) == 8        # 'channel: 8' in real LongFast MQTT envelopes
    k = M.expand_psk(b"\x02")
    assert k[:15] == M.DEFAULT_KEY[:15] and k[15] == (M.DEFAULT_KEY[15] + 1) & 0xFF
    for bad in ("", "!!!", base64.b64encode(b"12345").decode()):
        try:
            M.parse_key(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_meshtastic_known_packet():
    """A real LongFast position packet (austinmesh/bridger tests/test_crypto.py)."""
    sender, pid = 1129710788, 812977943
    enc = (b"\xc0W\xf2\xf2\x94\x81`\xf6\xd7\xe7\xb6\xc5>p\xa2\xb8\x00\x9bu\x8e\xaf\xfd\xc1t\x9f\n\x1cr"
           b"\xd1m")
    plain = b"\x08\x03\x12\x15\r\x00\x80\x02\x12\x15\x00\x80\xb6\xc5\x18\xc4\x01%\xefI\xdef\xb8\x01\x105\xd3\xd0<p"
    assert M.packet_nonce(sender, pid) == b"\x17\x0fu0\x00\x00\x00\x00\xc4\x04VC\x00\x00\x00\x00"
    assert M.crypt(M.DEFAULT_KEY, sender, pid, enc) == plain
    d = M.parse_data(plain)
    assert d["portnum"] == 3
    pos = M.parse_position(d["payload"])
    assert abs(pos["lat"] - 30.2153728) < 1e-7 and abs(pos["lon"] + 97.7895424) < 1e-7 and pos["alt"] == 196
    # the same packet as it would come off the air
    raw = struct.pack("<IIIBBBB", 0xFFFFFFFF, sender, pid, 0x63, 8, 0, sender & 0xFF) + enc
    p = M.decode_packet(raw)
    assert p["status"] == "public" and p["portnum"] == 3 and p["from_id"] == M.node_id(sender)
    assert abs(p["position"]["lat"] - 30.2153728) < 1e-7


def _envelope_to_radio(b64):
    """MQTT ServiceEnvelope -> the 16-byte radio header + encrypted bytes it was heard as."""
    env = base64.b64decode(b64)
    pkt = {f: v for f, _wt, v in M.pb_fields({f: v for f, _wt, v in M.pb_fields(env)}[1])}
    frm, to, ch, enc, pid = pkt[1], pkt[2], pkt.get(3, 0), pkt[5], pkt[6]
    flags = (pkt.get(9, 0) & 7) | ((pkt.get(15, 0) & 7) << 5)
    return struct.pack("<IIIBBBB", to, frm, pid, flags, ch, 0, frm & 0xFF) + enc, frm


def test_meshtastic_real_mqtt_envelopes():
    """Real packets from austinmesh/bridger tests/test_mesh.py."""
    raw, _ = _envelope_to_radio(
        "ClwN1bNHIBX/////GAgqMCjSKlNzvvW8rDUZjO5/jPMTm0NYltWLHRCbCDiPCP2nhV+/e6RjVuGMa5eBmNhm8zVpxh+dPbmG4GZF"
        "AADIQEgDYOX//////////wF4AxIITG9uZ0Zhc3QaCSEwYzE4YWFmNA==")
    p = M.decode_packet(raw)
    assert p["status"] == "public" and p["portnum"] == 4
    u = p["user"]
    assert (u["id"], u["long_name"], u["short_name"]) == ("!2047b3d5", "egrme.sh Palm", "egrp")
    assert u["hw_model"] == "RAK4631" and u["hw_model_num"] == 9 and u["role"] == "Client mute"
    raw, _ = _envelope_to_radio(
        "CjMN9KoYDBX/////GAgqFY3Y05LhKIBqMwjwGuGN5o6s3xa8wjXB1YJfPcDN32ZIA1gKeAMSCExvbmdGYXN0GgkhMGMxOGFhZjQ=")
    p = M.decode_packet(raw)
    assert p["status"] == "public" and p["portnum"] == 67 and p["telemetry"]["kind"] == "power"
    assert abs(p["telemetry"]["ch3_voltage"] - 12.2) < 0.01
    # a direct message (PKI, channel hash 0): stays encrypted
    raw, _ = _envelope_to_radio(
        "CkUNrblyoRX6jzHYKhb0yGmkfVrkb3IV3LoA5qiW1XZRw1gHNWPEqTA9WKroZ0UAAOBASANQAWDz//////////8BeAOIAQESA1BLSRoJITkzNGNjYzc0")
    p = M.decode_packet(raw)
    assert p["status"] == "encrypted (direct message)" and "text" not in p


def test_meshtastic_pki_radio_bytes_stay_encrypted():
    """radioBytes of Meshtastic's test_crypto.cpp test_PKC (a DM; its plaintext is Data 08011204746573744800)."""
    raw = bytes.fromhex("8c646d7a2909000062d6b2136b00000040df24abfcc30a17a3d9046726099e796a1c036a792b")
    h = M.parse_header(raw)
    assert h["from"] == 0x0929 and h["to"] == 0x7A6D648C and h["id"] == 0x13B2D662 and h["channel"] == 0
    p = M.decode_packet(raw, [(M.DEFAULT_KEY, None)])
    assert p["status"].startswith("encrypted") and "text" not in p
    d = M.parse_data(bytes.fromhex("08011204746573744800"))       # what it decrypts to with the right keys
    assert d["portnum"] == 1 and d["payload"] == b"test"


def test_meshtastic_presets():
    assert M.preset_frequency("LongFast") == 906.875e6          # the US default everyone uses (slot 20)
    assert M.preset_frequency("MediumFast") == 913.125e6
    assert M.preset_frequency("LongFast", channel_name="LongFast") == 906.875e6
    for name, p in M.PRESETS.items():
        f = M.preset_frequency(name)
        assert 902e6 + p["bw"] / 2 <= f <= 928e6 - p["bw"] / 2, name
        assert M.DEFAULT_HASHES[M.channel_hash(p["display"], M.DEFAULT_KEY)] == name
    ch = M.preset_channels(["LongFast", "LongSlow"])
    assert [c["sf"] for c in ch] == [11, 12] and ch[1]["bw"] == 125e3


def test_protobuf_and_builders():
    pos = M.encode_position(-33.8688, 151.2093, 58, 1700000000, 7)
    q = M.parse_position(pos)
    assert abs(q["lat"] + 33.8688) < 1e-7 and abs(q["lon"] - 151.2093) < 1e-7 and q["alt"] == 58
    assert q["sats"] == 7 and q["time"] == 1700000000
    u = M.parse_user(M.encode_user("!00000001", "Ünïcode ✓", "UC", 43, 2))
    assert u["long_name"] == "Ünïcode ✓" and u["hw_model"] == "HELTEC_V3" and u["role"] == "Router"
    t = M.parse_telemetry(M.encode_device_telemetry(101, 4.2, 5.0, 0.5, 10))
    assert t["battery"] == 101 and abs(t["voltage"] - 4.2) < 1e-6
    # malformed input never raises
    for junk in (b"\xff" * 10, b"\x0a\x80", b"", bytes(range(40))):
        M.parse_data(junk)
        M.describe_payload(3, junk)
        M.describe_payload(4, junk)
        M.describe_payload(67, junk)


def test_lorawan_header():
    """Example uplink from the lora-packet README (40 F17DBE49 00 0200 01 95437876 2B11FF0D)."""
    p = bytes.fromhex("40F17DBE4900020001954378762B11FF0D")
    lw = M.parse_lorawan(p)
    assert lw["mtype"] == "Unconfirmed data up" and lw["dev_addr"] == "49BE7DF1"
    assert lw["fcnt"] == 2 and lw["fport"] == 1 and lw["frm_len"] == 4 and lw["mic"] == "2b11ff0d"
    tr = M.MeshTracker()
    e = tr.handle({"time": 1.0, "sync_word": 0x34, "payload": p, "crc_ok": True, "label": "x"})
    assert e["type"] == "LoRaWAN" and e["from"] == "49BE7DF1" and "encrypted" in e["status"]


# --------------------------------------------------------------------------
# PHY through the receiver
# --------------------------------------------------------------------------
def _check(fr, payload, sf, bw, cr, sync=0x2B):
    assert fr["payload"] == payload, (fr["payload"][:16], payload[:16])
    assert fr["crc_ok"] is True and fr["sf"] == sf and fr["bw"] == bw and fr["cr"] == cr
    assert fr["sync_word"] == sync


def test_phy_round_trips():
    rng = np.random.default_rng(5)
    #        fs     sf  bw     cr  sync  offset   ppm  snr  len
    cases = [(2e6, 7, 125e3, 1, 0x12, 5e3, 0, 3, 12),
             (2e6, 9, 250e3, 2, 0x2B, -8e3, 0, -3, 40),
             (2e6, 11, 250e3, 1, 0x2B, 0, 10, -8, 60),          # LongFast
             (2e6, 11, 125e3, 4, 0x2B, 0, -12, -9, 30),         # LongModerate (LDRO)
             (2e6, 12, 125e3, 4, 0x2B, 0, 8, -10, 20),          # LongSlow (LDRO)
             (10e6, 7, 500e3, 3, 0x34, 0, -20, 2, 51),          # ShortTurbo-like, LoRaWAN sync
             (10e6, 10, 250e3, 1, 0x2B, 2.3e6, 0, -6, 100),     # far from the centre
             (12.5e6, 7, 500e3, 1, 0x2B, -4e6, 5, 3, 25),       # 12.5 Msps / 1 MHz: fractional resampler
             (20e6, 11, 250e3, 2, 0x2B, 7.1e6, -15, -5, 33)]    # top rate, near the edge
    for fs, sf, bw, cr, sw, off, ppm, snr, n in cases:
        p = bytes(rng.integers(0, 256, n, dtype=np.uint8))
        lead = (3.0 + rng.random()) * (1 << sf) / bw            # fractional chip / sample timing
        x = L.lora_modulate(p, fs, sf, bw, cr, sw, offset_hz=off, snr_db=snr, clock_ppm=ppm,
                            lead_s=lead, phase=rng.random() * 6.28, rng=rng)
        frames, st = receive(x, fs, [channel(sf, bw, off)])
        assert len(frames) == 1, (fs, sf, bw, cr, len(frames), st)
        f = frames[0]
        _check(f, p, sf, bw, cr, sw)
        assert f["ldro"] == L.use_ldro(sf, bw)
        want_cfo = ppm * 1e-6 * 915e6
        assert abs(f["cfo_hz"] - want_cfo) < 0.02 * bw / (1 << sf) * 64 + 200, (f["cfo_hz"], want_cfo)
        assert abs(f["snr_db"] - snr) < 4.0, (f["snr_db"], snr)


def test_cfo_plus_minus_20khz():
    rng = np.random.default_rng(6)
    sf, bw, rf = 11, 250e3, 906.875e6
    for cfo in (20e3, -20e3):
        for as_ppm in (True, False):             # crystal error (chip clock drifts too) or a pure offset
            p = bytes(rng.integers(0, 256, 40, dtype=np.uint8))
            kw = {"clock_ppm": cfo / rf * 1e6, "rf_hz": rf} if as_ppm else {"offset_hz": cfo}
            x = L.lora_modulate(p, 2e6, sf, bw, snr_db=0, rng=rng, lead_s=(2 + rng.random()) * 8.192e-3, **kw)
            frames, _ = receive(x, 2e6, [channel(sf, bw, 0.0, freq=rf)])
            assert len(frames) == 1, (cfo, as_ppm)
            _check(frames[0], p, sf, bw, 1)
            assert abs(frames[0]["cfo_hz"] - cfo) < 300, frames[0]["cfo_hz"]
    for cfo in (20e3, -20e3):                    # LongSlow: 20 kHz is 16 % of its 125 kHz bandwidth
        p = bytes(rng.integers(0, 256, 24, dtype=np.uint8))
        x = L.lora_modulate(p, 2e6, 12, 125e3, cr=4, snr_db=-8, rng=rng, clock_ppm=cfo / rf * 1e6, rf_hz=rf)
        frames, _ = receive(x, 2e6, [channel(12, 125e3, 0.0, freq=rf)])
        assert len(frames) == 1, cfo
        _check(frames[0], p, 12, 125e3, 4)
        assert abs(frames[0]["cfo_hz"] - cfo) < 200, frames[0]["cfo_hz"]


def test_packets_back_to_back():
    rng = np.random.default_rng(7)
    sf, bw = 9, 250e3
    pays = [b"first packet" * 3, b"second one", bytes(range(77)), b"last"]
    gaps = [0.0, 0.0, 1e-3, 20e-3]                      # silence before each frame
    x = np.concatenate([L.lora_modulate(p, 2e6, sf, bw, lead_s=g, tail_s=0.0 if i < 3 else None, amplitude=0.3,
                                        clock_ppm=3 * i) for i, (p, g) in enumerate(zip(pays, gaps))])
    x = x + noise(len(x), 0.05, rng)
    frames, _ = receive(x, 2e6, [channel(sf, bw)])
    assert [f["payload"] for f in frames] == pays
    assert all(f["crc_ok"] for f in frames)
    t = [f["stream_s"] for f in frames]
    assert t == sorted(t)


def test_two_channels_with_plan_tuning():
    chans = M.preset_channels(["LongFast", "MediumFast"])
    centre, fs, chans = L.plan_tuning(chans)
    assert fs == 10e6 and all(abs(c["freq_offset"]) >= 150e3 + c["bw"] / 2 for c in chans)
    assert abs(centre + chans[0]["freq_offset"] - 906.875e6) < 1
    rng = np.random.default_rng(8)
    pa, pb = b"on LongFast", b"on MediumFast!"
    xa = L.lora_modulate(pa, fs, 11, 250e3, offset_hz=chans[0]["freq_offset"], rng=rng, lead_s=0.01)
    xb = L.lora_modulate(pb, fs, 9, 250e3, offset_hz=chans[1]["freq_offset"], rng=rng, lead_s=0.05)
    n = max(len(xa), len(xb))
    x = noise(n, 0.02, rng)
    x[:len(xa)] += xa
    x[:len(xb)] += xb                                           # overlapping in time
    frames, st = receive(x, fs, chans)
    got = {f["label"]: f["payload"] for f in frames}
    assert got == {"Meshtastic LongFast": pa, "Meshtastic MediumFast": pb}, got
    assert {f["freq"] for f in frames} == {906.875e6, 913.125e6}
    assert len(st["channels"]) == 2
    try:
        L.plan_tuning(M.preset_channels(["LongFast", "ShortTurbo"]))
    except ValueError:
        pass
    else:
        raise AssertionError("20 MHz span accepted")
    _, fs1, ch1 = L.plan_tuning(M.preset_channels(["LongFast"]))
    assert fs1 == 2e6 and 150e3 + 125e3 <= abs(ch1[0]["freq_offset"]) <= 0.4 * fs1


def test_noise_only_gives_nothing():
    rng = np.random.default_rng(9)
    x = noise(int(4e6), 0.1, rng)
    frames, st = receive(x, 2e6, [channel(11, 250e3, -300e3), channel(7, 125e3, 400e3)])
    assert frames == [] and st["frames"] == 0


def test_corrupted_crc_flagged():
    sf, bw = 9, 250e3
    p = bytes(range(20))
    s = L.encode_symbols(p, sf, 1)
    s[8] = (s[8] + (1 << sf) // 2) % (1 << sf)         # first payload block: flips data bits at CR 4/5
    x = L.modulate_symbols(s, 2e6, sf, bw, snr_db=10, rng=np.random.default_rng(10))
    frames, st = receive(x, 2e6, [channel(sf, bw)])
    assert len(frames) == 1 and frames[0]["crc_ok"] is False and frames[0]["payload"] != p
    assert st["crc_errors"] == 1
    e = M.MeshTracker().handle(frames[0])
    assert e["status"] == "CRC error"


def test_meshtastic_end_to_end():
    rng = np.random.default_rng(11)
    chans = M.preset_channels(["LongFast"])
    _, fs, chans = L.plan_tuning(chans)
    ch = chans[0]
    node = 0xA1B2C3D4
    now = int(time.time())
    pkts = [
        M.build_packet(node, M.BROADCAST, 0x1001, 4, M.encode_user("!a1b2c3d4", "Test Node", "TN", 43, 0)),
        M.build_packet(node, M.BROADCAST, 0x1002, 3, M.encode_position(41.8781, -87.6298, 182, now, 9)),
        M.build_packet(node, M.BROADCAST, 0x1003, 1, "hello mesh 👋".encode()),
        M.build_packet(node, M.BROADCAST, 0x1004, 67, M.encode_device_telemetry(87, 4.05, 12.5, 1.25, 3600)),
        M.build_packet(0x11223344, M.BROADCAST, 0x2001, 1, b"secret", key=bytes(range(16)), channel_name="Private"),
    ]
    x = np.concatenate([L.lora_modulate(p, fs, ch["sf"], ch["bw"], offset_hz=ch["freq_offset"], snr_db=0,
                                        clock_ppm=float(rng.uniform(-10, 10)), rf_hz=ch["freq"], rng=rng)
                        for p in pkts])
    frames, st = receive(x, fs, chans, threaded=True)
    assert len(frames) == 5 and all(f["crc_ok"] for f in frames), st
    tr = M.MeshTracker()
    for f in frames:
        tr.handle(f)
    snap = tr.snapshot()
    n = tr.nodes[node]
    assert n["long_name"] == "Test Node" and n["short_name"] == "TN" and n["hw_model"] == "HELTEC_V3"
    assert abs(n["lat"] - 41.8781) < 1e-6 and abs(n["lon"] + 87.6298) < 1e-6 and n["alt"] == 182
    assert n["battery"] == 87 and n["packets"] == 4
    assert [m["text"] for m in snap["messages"]] == ["hello mesh 👋"]
    assert snap["messages"][0]["from"] == "Test Node" and snap["messages"][0]["channel"] == "LongFast"
    assert tr.positions() == [{"id": "!a1b2c3d4", "name": "Test Node", "lat": n["lat"], "lon": n["lon"],
                               "alt": 182, "last_heard": n["last_heard"], "snr": n["snr"]}]
    priv = [p for p in snap["packets"] if p.get("from_id") == "!11223344"]
    assert len(priv) == 1 and priv[0]["status"] == "encrypted (private channel)"
    assert "secret" not in str(snap)
    assert snap["counts"]["decrypted"] == 4 and snap["counts"]["encrypted"] == 1
    # the user's own key opens their own channel
    tr2 = M.MeshTracker()
    tr2.set_user_key(base64.b64encode(bytes(range(16))).decode(), "Private")
    tr2.handle(frames[-1])
    m = tr2.snapshot()["messages"]
    assert [x["text"] for x in m] == ["secret"] and tr2.snapshot()["packets"][0]["status"] == "own key"
    # repeats (same sender and packet id, e.g. via a relay) are marked, not doubled
    tr.handle(dict(frames[2]))
    assert len(tr.snapshot()["messages"]) == 1 and tr.snapshot()["packets"][-1]["status"].endswith("repeat")


def test_threaded_blocks_gap_and_close():
    rng = np.random.default_rng(12)
    sf, bw = 8, 250e3
    p1, p2 = b"before the gap", b"after the gap"
    x1 = L.lora_modulate(p1, 2e6, sf, bw, snr_db=5, rng=rng)
    x2 = L.lora_modulate(p2, 2e6, sf, bw, snr_db=5, rng=rng)
    rx = L.LoraReceiver(2e6, [channel(sf, bw)])
    sizes = rng.integers(1000, 300000, 200)
    i = 0
    for s in sizes:                                       # odd block sizes
        if i >= len(x1):
            break
        rx.process(x1[i:i + s])
        i += s
    rx.gap()
    rx.process(x2[:5000])                                 # a fragment, then the whole thing again
    rx.gap()
    rx.process(x2)
    rx.flush()
    frames = rx.take_frames()
    st = rx.stats()
    assert [f["payload"] for f in frames] == [p1, p2], [f["payload"] for f in frames]
    assert rx.take_frames() == []
    for k in ("channels", "preambles", "frames", "crc_errors", "cpu_s_per_s", "backlog_s", "dropped_blocks"):
        assert k in st
    assert st["channels"][0]["frames"] == 2 and st["frames"] == 2
    t = rx._thread
    rx.close()
    assert t is not None and not t.is_alive()
    rx.process(x1)                                        # ignored after close
    rx.gap()
    assert rx.take_frames() == []


def test_cpu_budget():
    """2 Msps, LongFast: well under 0.3 CPU-s per second of signal on a desktop (generous limit for CI)."""
    rng = np.random.default_rng(13)
    chans = M.preset_channels(["LongFast"])
    _, fs, chans = L.plan_tuning(chans)
    ch = chans[0]
    sig = L.lora_modulate(b"x" * 80, fs, 11, 250e3, offset_hz=ch["freq_offset"], snr_db=-5, rng=rng)
    x = noise(int(5 * fs), 0.05, rng)
    x[int(2 * fs):int(2 * fs) + len(sig)] += sig
    rx = L.LoraReceiver(fs, chans)
    blk = int(fs / 32)
    for i in range(0, len(x), blk):
        rx.process(x[i:i + blk])
    rx.flush()
    st = rx.stats()
    frames = rx.take_frames()
    rx.close()
    assert len(frames) == 1 and frames[0]["payload"] == b"x" * 80
    print(f"    LoRa CPU at 2 Msps, LongFast: {st['cpu_s_per_s']:.3f} CPU-s/s")
    assert st["cpu_s_per_s"] < 0.6, st
    assert st["dropped_blocks"] == 0


# --------------------------------------------------------------------------
# the tab (offscreen)
# --------------------------------------------------------------------------
def test_lora_view_smoke():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets

    from hackrf_studio.lora_view import LoraView

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ini = os.path.join(tempfile.mkdtemp(), "lora.ini")
    settings = QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
    tr = M.MeshTracker()
    v = LoraView(tr, settings)
    got = {}
    v.startRequested.connect(lambda c: got.__setitem__("start", c))
    v.stopRequested.connect(lambda: got.__setitem__("stop", True))
    v.showOnMap.connect(lambda a, b: got.__setitem__("map", (a, b)))
    assert [c["label"] for c in v.selected_channels()] == ["Meshtastic LongFast"]
    v.preset_boxes["MediumFast"].setChecked(True)
    v.run_btn.click()
    assert sorted(c["freq"] for c in got["start"]) == [906.875e6, 913.125e6]
    L.plan_tuning(got["start"])                         # what the app does next
    v.set_running(True)
    assert not v.preset_boxes["LongFast"].isEnabled()
    node = 0x0BADCAFE
    for i, (port, pl) in enumerate([(4, M.encode_user("!0badcafe", "Car", "CR", 9, 0)),
                                    (3, M.encode_position(47.6, -122.3, 10, 0, 5)), (1, b"hi")]):
        tr.handle({"time": time.time(), "label": "Meshtastic LongFast", "freq": 906.875e6, "sf": 11, "bw": 250e3,
                   "sync_word": 0x2B, "crc_ok": True, "snr_db": 5.0, "rssi_dbfs": -50.0,
                   "payload": M.build_packet(node, M.BROADCAST, 100 + i, port, pl)})
    v.refresh({"preambles": 3, "header_errors": 0, "cpu_s_per_s": 0.05, "dropped_blocks": 0})
    app.processEvents()
    assert v.msg_table.rowCount() == 1 and v.node_table.rowCount() == 1 and v.pkt_table.rowCount() == 3
    assert v.msg_table.item(0, 2).text() == "hi"
    v._node_activated(0, 0)
    assert got["map"] == (47.6, -122.3)
    v.refresh()
    assert v.pkt_table.rowCount() == 3                   # nothing added twice
    v.key_edit.setText("not a key!")
    v._key_changed()
    assert tr.user_keys == []
    v.run_btn.click()
    assert got.get("stop")
    v.set_running(False)
    assert v.preset_boxes["LongFast"].isEnabled()
    settings.sync()
    v2 = LoraView(M.MeshTracker(), QtCore.QSettings(ini, QtCore.QSettings.IniFormat))
    assert {n for n, cb in v2.preset_boxes.items() if cb.isChecked()} == {"LongFast", "MediumFast"}
    assert v2.key_edit.text() == ""                      # keys are only stored when asked to
    v._clear()
    assert v.node_table.rowCount() == 0 and v.pkt_table.rowCount() == 0


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
