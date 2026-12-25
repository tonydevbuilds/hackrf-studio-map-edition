"""Self-tests for the radiosonde decoders, the tracker and the Weather balloons tab (no hardware).

    python -m pytest -q tests/test_sonde.py      or      python tests/test_sonde.py

Checked against published data (independent of this project's modulator/frame builders):
* RS41 (rs1729/RS rs41/rs41.txt, bazjo/RS41_Decoding): RS(255,231) generator polynomial,
  two real frames with their RS parity and block CRCs, the reference decoder's correction of
  a frame with 3 symbol errors, a frame as sent over the air (whitening mask, bit order,
  ECEF -> lat/lon/height against the reference decoder's printout), an RS41-SGM frame
  (encrypted payload, plain status block), the whitening mask's LFSR rule;
* LMS6-400 (rs1729/RS lms6/lms6.txt, lms6Xmod.c): a real RS(255,223) block (field, roots,
  byte order), its frame CRC and fields, the telemetry rows decoded there, the convolutional
  code against the reference's coded sync word and on-air header (c1 inverted).
Round trip only (this project's own frame builders and modulators): demodulation of all three
formats, LMS6-1680 (Mk2a) framing, RS41 temperature/humidity from the calibration subframe,
the tracker's burst/landing logic.
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import sonde as S  # noqa: E402
from hackrf_studio.decoders import sonde_fec as F  # noqa: E402
from hackrf_studio.decoders import sonde_lms6 as L6  # noqa: E402
from hackrf_studio.decoders import sonde_rs41 as R  # noqa: E402

RNG = np.random.default_rng(20261221)

# rs1729/RS rs41/rs41.txt: example frame 1 (K1930293, 320 bytes, descrambled, no errors)
RS41_FRAME1 = bytes.fromhex(
    "8635f44093df1a602c87e0fa0521e8943d9cef4c7a67393f6d39fb546461f2111b6447ab79a746c80350cda5344157f8"
    "c0c12234f46902220f792816174b313933303239331a00000300000a00002f0007322ce53e31991abf12dada3eb68468"
    "c16755d51c7a2a15310216060245f302000d08a31607821e08bb210219060243f3020000000000000000000000000000"
    "00220d7c1e0807d03cdc071fd81ddb19d70a8d0eb602b60cb518d40692ff00ff00ff001c277d59b8d83301ff0f881f0f"
    "38f4fe18b283038735ff000000003eb8ff4947201e6e3aff55415f13fc6e005440440cf100009e9f7406f85800832b63"
    "1719d70010bebc172a8b00000000000000000000000000000000000000000000a48b7b15366181193ef05d07e1245b1b"
    "e0f721f801f60804107b0b76110000000000000000000000000000000000ecc7")
# rs1729/RS rs41/rs41.txt: example frame 2 (K4020244, 518 bytes with ozone xdata, 2 RS errors in parity)
RS41_FRAME2 = bytes.fromhex(
    "8635f44093df1a608f9b1025bf8ec9e28ad68413c31788307e9881c5cb2f37f754fa09b711c5c39977ed8fbf22377b3e"
    "5e1cee59fc644b19f0792896134b343032303234341c00000100000c00007a0007320f00000000008920bac200000000"
    "00000092697a2ae9030226fd015de502363208522a075f330874040228fd015de5020000000000000000000000000000"
    "00e7917c1e4d0750f1921703fb01f8068d1fd811f70bd604d50afa17f913d90c8b20f9a16a7d5921103501ff44000000"
    "6c1f00cd977e059ab7009566fd191d1affd82fbf143fb8ff5277180991faff9ca1d10d441b01927bf211dd190190999f"
    "0553a1ff9120b10c3847ff06eeee0e571301a2c0891c000000cddd1a0882d10011167b153c154217941930005fc50b1e"
    "b9fde107d2050902115a537ea6ed343030313030303120313037393020202033312e3720303637352030333439203037"
    "303020313238363620363030352031333933312036303134203134303832203538383020373831342038303237203130"
    "303920393039203935363135363220393530383932322034323838333931363338203239333538363620353934323820"
    "3335323439203636393920333738332034363837203637303120363930312037393939049a762d000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000f35a")
# the corrected parity of frame 2 given there
RS41_FRAME2_PARITY_FIXED = bytes.fromhex(
    "8f9b1025bf8ec9e28ad68413c31788307e9881c5cb2f37f754fa49b711c5c39977ed8fbf22377b3e5e1cee59bc644b19")
# rs1729/RS rs41/rs41.txt: RS decoder example (3 symbol errors) and the decoder's corrected frame
RS41_ECC_IN = bytes.fromhex(
    "8635f44093df1a60421080e56396389c102cf6db9276308a11f9f8792cb620beae0662688bba0eb2c0bdfa3bd10f0368"
    "c07ad0ac33c77046f0792888134b343032303234341c00000100000d00007a000732013230323434254e00002c011205"
    "b43ca475537a2a95050229fd015be502d931084d2a075b3308ed060228fd015de5020000000000000000000000000000"
    "0061d67c1e4d07a0ba92170e9003fa01f813b40c921ed811fa0bf504d20af920fa17f765137d59950b3501ffc4308620"
    "0a1101420000000521008f527605b1b600faa7e10e3b1301acce8e1c78c5ff0de3c41479b6ff48781a09dcfdffa2f1c3"
    "0d51190151e0e4113d1701e27da60504a4ffdb2511085bd1003f05bd0c8346ffda787b156d2f421735a22f00f88b0b1e"
    "a7fe220b23030902112a417ea5d0343030333030303120313036313320202033312e3620303637332030333532203037"
    "303020313232353120333830302031333430362035353339203134303538203532393320373830302038303231203733"
    "342039313920393535333837382039373238393738203432383833383533323620323930323136312035393130392033"
    "35303539203637303020333738352034363838203636393920363839392038303030c8e4762e00000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000bf08")
RS41_ECC_OUT = bytes.fromhex(
    "8635f44093df1a60421080e56396389c102cf6db9276308a11f9f8792cb620beae0662688bba0eb2c0bdfa3bd10f0368"
    "c07ad0ac33c77046f0792888134b343032303234341c00000100000d00007a000732013230323434254e00002c011205"
    "b43ca475537a2a95050229fd015be502d931084d2a075b3308ed060228fd015de5020000000000000000000000000000"
    "0061d67c1e4d07a0ba92170e9003fa01f813b40c921fd811fa0bf504d20af920fa17f765137d59950b3501ffc4308620"
    "0a1101420000000521008f527605b1b600faa7e10e3b1301acce8e1c78c5ff0de3c41479b6ff48781a09dcfdffa2f1c3"
    "0d51190150e0e4113d1701e27da60504a4ffdb2511085bd1003f05bd0c8346ffda787b156d2f421735a22f00f88b0b1e"
    "a7fe220b23030902112a417ea5d0343030313030303120313036313320202033312e3620303637332030333532203037"
    "303020313232353120333830302031333430362035353339203134303538203532393320373830302038303231203733"
    "342039313920393535333837382039373238393738203432383833383533323620323930323136312035393130392033"
    "35303539203637303020333738352034363838203636393920363839392038303030c8e4762e00000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000bf08")
# rs1729/RS rs41/rs41.txt: a frame as sent (scrambled), K1930293 frame 5808, decoded there as
# "Mo 2014-07-07 12:36:12 (W 1800)  lat: 46.04934  lon: 16.13034  h: 32347.21"
RS41_SCRAMBLED = bytes.fromhex(
    "10B6CA11229612F804A1EAAC92622978C044887A4ACE6BA0A35822FC5F447F349D9BA3603B69B89197656C6875B40A26"
    "24E5AE26788CCDFC7717131EA9307DF8A5B30C688252089833055902F944C6262652EE0F476CF4BBEB7B9DD6E25ED899"
    "3611D7626BE38846D57E1965F74ADD635DB1BC5410AD393D708208AC957D4E9A65813E51B14908983205590EF944C626"
    "21E7179667556AC1FAB340130BF5A9E8017C0C71D39B55206864E7655AEF2E9ED043B4358BD7AD58595A3A51E27522CE"
    "A36BC0BFBBF10BAC17FA790EF9442483DEFD0EB867CA545E45B0511F758E5CCC7C518E3DF3665C76A77A092FF5388691"
    "C65E60B60B5A9C34786E3BAEBF7B4CC196833E51B14908983205590EF944C6266D2FB9FF2F84E9B8F032260B90B403EA"
    "C7756786F09BAA2E82894215E4102E61D0BCB4B606AAF423786E3BAEBF7BA006")
# bazjo/RS41_Decoding RS41-SGM/example_raw_data (zilog80 decoder output, descrambled): RS41-SGM N5140102
RS41_SGM = bytes.fromhex(
    "8635f44093df1a6095b96c8eeb82a326430005451e1aac83871d4fd272cfdd8b8ee89fab6635f629715aaa156f92fd19"
    "7a3b64ac2e8780330f7928d7184e353134303130321a00000100031300002d00073232ffff63ed60020700f6f6c4011a"
    "640000097e80a7366593b77345b69166bccb3b86dce8ece8bbc0c04d8e1e85b7999fd5b0fca0daf53f375ff39f8722a5"
    "a8f8eb4464931055fa19fa53a330c344ef5a96a667b4c810fc08a635afa13a20f5647387f169d764dbd87a98cea0a669"
    "4fe1dd95998344252cee9bc676ae096c4377a944434b2b2f9ac3952e75b21556640190598a914aa9c5fbfbc26dc296d0"
    "4ac74525a3766356f42b5f0f0b0db8251021e4a9cd99b291f4c63f5a78c0b0cd762c0000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000789a")
# rs1729/RS lms6/lms6.txt: one LMS6-403 RS block (data | parity) after the 0058f33fb8 sync
LMS6_DATA = bytes.fromhex(
    "24540000007a9a4a1f130cbf07ebffe6d5a724379382ffa65ed3014af1e700c57f0030fc0016f30038062d1f83e87e6e"
    "1cfb46c5882b80000000000000000010241f93527ea51cf0fe0e092c1f7d6199e91cf727050300840000000000000000"
    "022d1f82806c481cf28f241a1e1f988f57a41cf61524172a1f8a93d8971cfad879072f1f82ce07431ced04ee05291f8d"
    "40eddb1ceaddfb1e2b1f8d3b04691ce93c511d1b1f95ed89031cf18e5203c33700000003a60a09b3110000000000001b"
    "e4360fc22803c34903c35003c34c03c34c00000026ee3986069d361682f5fb")
LMS6_PARITY = bytes.fromhex(
    "b00f3bd474dc5798959cb3abbd9a6b81a50b3bbbfeaf87cdc15a220cf5e6c437")
# rs1729/RS rs41/rs41.txt: RS(255,231) generator, highest degree first
RS41_GENERATOR = bytes.fromhex("017a76a946b2edd8667396e54982483d2bce01edf77fd99075")
# rs1729/RS lms6Xmod.c: coded sync (00 58 f3 3f b8) as (c0,c1) and the on-air header (c0, not c1)
LMS6_BLK_SYNCBITS = ("0000000000000000" "0000001101011101" "0100100111000010" "0100111111110010"
                     "0110100001101011")
LMS6_RAWHEADER = "0101011000001000" "0001110010010111" "0001101010100111" "0011110100111110"
# rs1729/RS lms6/lms6.txt: telemetry rows (from the serial number on) and the decoder's output
LMS6_ROWS = [
    ("7A9A4A1C5C0CB46D12FFE70DB6242DCA2DFF5236C2011EE66800B11B0011330011E4",
     7260, 50.876534, -0.954636, 18802.28, 45.6, 84.5, 4.6),
    ("7A9A4A1C5D0CB470FCFFECCA81242DCBCFFF5254CF011EF73A00B1D4000F7F0010B9",
     7261, 50.876569, -0.953991, 18806.59, 45.7, 85.0, 4.3),
    ("7A9A4A1C600CB47CB5FFDFA89C242DCD58FF52A97E011F270D00A3A200021C000E70",
     7264, 50.876602, -0.952174, 18818.83, 41.9, 89.3, 3.7),
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def feed(rx, x, block=262144):
    for i in range(0, x.size, block):
        rx.process(x[i:i + block])


def rs41_frames(serial, n, start=1, **kw):
    cal = R.sim_calibration()
    return [R.build_frame(serial, start + i, kw.get("lat", 41.0) + i * 1e-4, kw.get("lon", -88.0),
                          kw.get("alt", 5000.0) + 5 * i, vu=kw.get("vu", 5.0), cal=cal) for i in range(n)]


def second_of_iq(fs, i, sondes, snr_db=12.0, seed=0):
    """One second of IQ at fs with RS41 frame i of every sonde (serial, offset Hz, start s)."""
    x = S._noise(int(fs), snr_db, fs, 10e3, np.random.default_rng(seed + i))
    for serial, off, start in sondes:
        fr = R.build_frame(serial, i + 1, 41.0 + i * 1e-4, -88.0, 5000.0 + 5 * i)
        S.rs41_modulate([fr], fs, off, start_s=start, out=x, total_s=1.0)
    return x


# --------------------------------------------------------------------------
# error correction
# --------------------------------------------------------------------------
def test_crc16():
    assert F.crc16(b"123456789") == 0x29B1          # CRC-16/CCITT-FALSE check value
    assert F.crc16(b"123456789", 0) == 0x31C3       # CRC-16/XMODEM check value


def test_rs41_generator_polynomial():
    assert bytes(F.rs41_code().g[::-1]) == RS41_GENERATOR


def test_rs_error_correction():
    for code in (F.rs41_code(), F.lms6_code()):
        for nerr in (1, 5, code.R // 2):
            msg = RNG.integers(0, 256, code.K).tolist()
            cw = code.encode(msg)
            assert not any(code.syndromes(cw))
            bad = list(cw)
            for p in RNG.choice(255, nerr, replace=False):
                bad[p] ^= int(RNG.integers(1, 256))
            out, n = code.decode(bad)
            assert n == nerr and out == cw, (code.R, nerr, n)
        bad = list(cw)
        for p in RNG.choice(255, code.R // 2 + 3, replace=False):
            bad[p] ^= int(RNG.integers(1, 256))
        out, n = code.decode(bad)
        assert n < 0 or out != cw                   # beyond the code: flagged (or at worst a different codeword)


def test_viterbi_corrects_errors():
    bits = RNG.integers(0, 2, 400).astype(np.uint8)
    coded, _ = F.conv_encode(np.concatenate((bits, np.zeros(6, np.uint8))))
    soft = 2.0 * coded - 1.0
    soft += RNG.normal(0, 0.5, soft.size)
    soft[RNG.choice(soft.size, 20, replace=False)] *= -1          # hard flips too
    out = F.viterbi_decode(soft, 0)
    assert np.array_equal(out[:400], bits)


# --------------------------------------------------------------------------
# RS41 against published frames
# --------------------------------------------------------------------------
def test_rs41_whitening_mask():
    assert R.mask_lfsr(64) == R.MASK
    assert R.scramble(R.HEADER) == R.HEADER_RAW
    # the header as sent, read LSB first (bazjo/RS41_Decoding README)
    bits = "".join(str(b) for b in R.frame_bits(R.HEADER_RAW))
    assert bits == "0000100001101101010100111000100001000100011010010100100000011111"


def test_rs41_real_frames_rs_and_crc():
    for fr, ln in ((RS41_FRAME1, 320), (RS41_FRAME2, 518)):
        assert R.frame_length(fr) == ln
        blocks = list(R.iter_blocks(fr, ln))
        assert blocks and all(ok for _, _, _, ok in blocks), blocks
    out, n = R.rs_correct(RS41_FRAME1)
    assert n == 0 and out[:320] == RS41_FRAME1
    out, n = R.rs_correct(RS41_FRAME2)
    assert n == 2 and out[8:56] == RS41_FRAME2_PARITY_FIXED and out[56:] == RS41_FRAME2[56:]
    d = R.parse_frame(RS41_FRAME2, {})
    assert d["serial"] == "K4020244" and d["crc_ok"]


def test_rs41_reference_ecc_example():
    out, n = R.rs_correct(RS41_ECC_IN)
    assert n == 3, n
    assert out == RS41_ECC_OUT


def test_rs41_frame_as_sent():
    d = R.decode_frame(RS41_SCRAMBLED, {})
    assert d["crc_ok"] and d["rs_errors"] == 0
    assert d["serial"] == "K1930293" and d["frame_no"] == 5808
    assert d["gps_week"] == 1800
    tow = d["gps_tow"]
    assert (int(tow) // 86400, int(tow) % 86400) == (1, 12 * 3600 + 36 * 60 + 12)    # Monday 12:36:12 GPS
    assert abs(d["lat"] - 46.04934) < 6e-6 and abs(d["lon"] - 16.13034) < 6e-6
    assert abs(d["alt_m"] - 32347.21) < 0.006
    assert d["sats"] > 0 and 2.0 < d["batt_V"] < 3.5


def test_rs41_frame1_fields():
    d = R.parse_frame(RS41_FRAME1, {})
    assert d["serial"] == "K1930293" and d["frame_no"] == 0x1716
    # 102 s after the frame above: falling after burst, still near 46.05 N 16.1 E
    assert abs(d["lat"] - 46.05) < 0.01 and abs(d["lon"] - 16.11) < 0.03
    assert d["vel_v_ms"] < -20 and d["descending_flag"]


def test_rs41_sgm_encrypted():
    out, n = R.rs_correct(RS41_SGM)
    assert n == 0
    d = R.parse_frame(out, {})
    assert d["serial"] == "N5140102" and d["crc_ok"] and d.get("encrypted")
    assert "lat" not in d


def test_ecef_conversion():
    x, y, z = R.lla_to_ecef(41.8781, -87.6298, 12345.6)
    lat, lon, alt = R.ecef_to_lla(x, y, z)
    assert abs(lat - 41.8781) < 1e-7 and abs(lon + 87.6298) < 1e-7 and abs(alt - 12345.6) < 1e-3
    ve, vn, vu = R.ecef_vel_to_enu(41.8781, -87.6298, *R.enu_vel_to_ecef(41.8781, -87.6298, 3.0, -4.0, 5.0))
    assert abs(ve - 3) < 1e-9 and abs(vn + 4) < 1e-9 and abs(vu - 5) < 1e-9


def test_rs41_ptu_from_calibration():
    cal = R.sim_calibration(404.01e6, burst_countdown=4321)
    store = {}
    d = None
    for i in range(51):
        d = R.decode_frame(R.build_frame("P1234567", 1000 + i, temp=-23.4, rh=61.0, cal=cal), store)
    assert d["cal_frames"] == 51
    assert abs(d["temp_C"] + 23.4) < 0.05 and abs(d["humidity"] - 61.0) < 0.5, d
    assert d["subtype"] == "RS41-SG" and d["pressure_hPa"] is None
    assert d["sonde_freq"] == 404.01e6 and d["burst_timer"] == 4321


# --------------------------------------------------------------------------
# LMS6 against published data
# --------------------------------------------------------------------------
def test_lms6_real_block():
    cw = list((LMS6_DATA + LMS6_PARITY)[::-1])
    assert not any(F.lms6_code().syndromes(cw))
    assert L6.block_encode(LMS6_DATA)[5:] == LMS6_DATA + LMS6_PARITY
    bad = bytearray(LMS6_DATA + LMS6_PARITY)
    for p in (3, 77, 150, 240):
        bad[p] ^= 0x5A
    data, n = L6.block_decode(bytes(bad))
    assert n == 4 and data == LMS6_DATA
    assert L6.check_frame(LMS6_DATA)
    d = L6.parse_lms6_frame(LMS6_DATA)
    assert d["serial"] == "LMS6-8034890" and d["crc_ok"] and d["frame_no"] == 7955
    assert 50 < d["lat"] < 51 and -1 < d["lon"] < 0 and 15000 < d["alt_m"] < 25000


def test_lms6_reference_rows():
    for hexrow, fn, lat, lon, alt, vh, hd, vv in LMS6_ROWS:
        fr = (bytes([0x24, 0x54, 0, 0, 0]) + bytes.fromhex(hexrow)).ljust(223, b"\0")
        d = L6.parse_lms6_frame(fr)
        assert d["frame_no"] == fn and d["sn"] == 8034890
        # (lms6.txt was printed with 0xB60B60 as the scale, lms6Xmod.c now uses 2^30/90: 4e-6 deg apart)
        assert abs(d["lat"] - lat) < 5e-6 and abs(d["lon"] - lon) < 5e-6 and abs(d["alt_m"] - alt) < 0.01
        assert abs(d["vel_h_ms"] - vh) < 0.06 and abs(d["heading"] - hd) < 0.06 and abs(d["vel_v_ms"] - vv) < 0.06


def test_lms6_convolutional_code():
    assert "".join(map(str, L6.SYNC_CODED)) == LMS6_BLK_SYNCBITS
    assert "".join(map(str, L6.HEADER_RAW)) == LMS6_RAWHEADER
    bits = L6.lms6_stream_bits([L6.build_lms6_frame(frame_no=9)])
    blk = L6.decode_raw_block(2.0 * bits[:L6.RAW_BLOCK_BITS + 16] - 1.0)
    assert bytes(blk[:5]) == L6.SYNC_BYTES
    data, n = L6.block_decode(bytes(blk[5:260]))
    assert n == 0 and L6.parse_lms6_frame(data)["frame_no"] == 9


def test_mk2a_frames():
    g, m = L6.build_mk2a_frames(short_id=0x2345, full_id=0x01562345, frame_no=77, lat=35.2, lon=-97.4, alt=8123.4)
    ids = {}
    assert L6.parse_mk2a_frame(m + b"\xca" * 4, ids)["kind"] == "id" and ids == {0x2345: 0x01562345}
    d = L6.parse_mk2a_frame(g + b"\xca\xca", ids)
    assert d["crc_ok"] and d["serial"] == "LMS6-22422341" and d["frame_no"] == 77
    assert abs(d["lat"] - 35.2) < 1e-6 and abs(d["alt_m"] - 8123.4) < 1e-3
    assert L6.bits_8n1_to_bytes(L6.bytes_8n1(g)) == g
    assert not L6.parse_mk2a_frame(g[:-1] + bytes([g[-1] ^ 1]), ids)["crc_ok"]


# --------------------------------------------------------------------------
# demodulation (round trips)
# --------------------------------------------------------------------------
def _decode(fs, x, chans, threaded=False):
    rx = S.SondeReceiver(fs, chans, threaded=threaded)
    feed(rx, x)
    rx.flush()
    fr = rx.take_frames()
    st = rx.stats()
    rx.close()
    return fr, st


def test_rs41_roundtrip_2msps():
    fs = 2e6
    for drift in (-5000.0, 5000.0):
        frames = rs41_frames("A7654321", 4)
        x = S.rs41_modulate(frames, fs, -300e3 + drift)
        x += S._noise(x.size, 14, fs, 10e3, RNG)
        got, st = _decode(fs, x, [{"freq_offset": -300e3, "freq": 402.7e6, "type": "RS41"}])
        assert [f["frame_no"] for f in got] == [1, 2, 3, 4], (drift, got, st)
        f = got[-1]
        assert f["serial"] == "A7654321" and f["crc_ok"] and abs(f["lat"] - 41.0003) < 1e-6
        assert abs(f["freq"] - (402.7e6 + drift)) < 400, f["freq"]
        assert f["snr_db"] is not None and 8 < f["snr_db"] < 20


def test_rs41_roundtrip_8msps():
    fs = 8e6
    sondes = [("B1111111", 1.2345e6 + 4000, 0.1)]
    rx = S.SondeReceiver(fs, [{"freq_offset": 1.2345e6, "freq": 404.2345e6, "type": "auto"}], threaded=False)
    for i in range(3):
        feed(rx, second_of_iq(fs, i, sondes))
    got = rx.take_frames()
    assert [f["frame_no"] for f in got] == [1, 2, 3], got
    assert got[0]["type"] == "RS41" and rx.stats()["channels"][0]["type"] == "RS41"


def test_lms6_roundtrip():
    fs = 2e6
    frames = [L6.build_lms6_frame(sn=1234567, frame_no=i + 1, alt=1000.0 + 5 * i) for i in range(5)]
    x = S.lms6_modulate(frames, fs, 400e3 - 3000)
    x += S._noise(x.size, 14, fs, 10e3, RNG)
    got, _ = _decode(fs, x, [{"freq_offset": 400e3, "freq": 403.4e6, "type": "auto"}])
    assert [f["frame_no"] for f in got] == [1, 2, 3, 4, 5], got
    assert got[0]["serial"] == "LMS6-1234567" and got[0]["subtype"] == "LMS6-400"


def test_mk2a_roundtrip():
    fs = 2e6
    fr = []
    for i in range(4):
        g, m = L6.build_mk2a_frames(frame_no=i + 1, alt=2000.0 + i)
        fr += [m, g]
    x = S.mk2a_modulate(fr, fs, 300e3 + 15e3)
    x += S._noise(x.size, 12, fs, 100e3, RNG)
    car = S.find_carriers(x, fs, 1680.0e6, kind="1680")
    assert len(car) == 1 and abs(car[0] - 1680.315e6) < 5e3, car
    got, _ = _decode(fs, x, [{"freq_offset": 300e3, "freq": 1680.3e6, "type": "LMS6-1680"}])
    assert [f["frame_no"] for f in got] == [1, 2, 3, 4], got
    assert got[0]["serial"] == "LMS6-4526644" and abs(got[0]["alt_m"] - 2000.0) < 1e-3


def test_two_sondes_at_once():
    fs = 2e6
    x = S.rs41_modulate(rs41_frames("C2222222", 4), fs, -500e3 + 2000)
    lm = S.lms6_modulate([L6.build_lms6_frame(sn=7654321, frame_no=i + 1) for i in range(4)], fs, 600e3)
    n = min(x.size, lm.size)
    x = x[:n] + lm[:n]
    x += S._noise(n, 15, fs, 10e3, RNG)
    got, st = _decode(fs, x, [{"freq_offset": -500e3, "freq": 402.5e6, "type": "auto"},
                              {"freq_offset": 600e3, "freq": 403.6e6, "type": "auto"}])
    sers = {f["serial"] for f in got}
    assert sers == {"C2222222", "LMS6-7654321"}, (sers, st)
    assert sum(f["serial"] == "C2222222" for f in got) == 4


def test_find_carriers():
    fs, c = 8e6, 403e6
    x = second_of_iq(fs, 0, [("D1", 402.5e6 - c + 700, 0.1), ("D2", 405.31e6 - c - 2100, 0.3)])
    S.lms6_modulate([L6.build_lms6_frame()], fs, 401.1e6 - c, out=x)
    got = S.find_carriers(x, fs, c)
    want = [401.1e6, 402.5007e6, 405.3079e6]
    assert len(got) == 3 and all(abs(a - b) < 1500 for a, b in zip(got, want)), [g / 1e6 for g in got]
    assert S.find_carriers(S._noise(int(fs), 10, fs, 10e3, RNG), fs, c) == []


def test_search_mode_8msps():
    fs = 8e6
    centre, fs2, chans = S.plan_tuning([{"type": "search", "band": "400"}])
    assert (centre, fs2) == (403e6, 8e6)
    rx = S.SondeReceiver(fs, chans, threaded=False)
    rx.SEARCH_EVERY_S = 0.9
    sondes = [("E1111111", 401.7e6 - centre + 1800, 0.05), ("E2222222", 404.95e6 - centre - 900, 0.35)]
    t_cpu = 0.0
    for i in range(4):
        x = second_of_iq(fs, i, sondes)
        t0 = time.thread_time()
        feed(rx, x)
        if i >= 1:
            t_cpu += time.thread_time() - t0
    got = rx.take_frames()
    st = rx.stats()
    sers = {f["serial"] for f in got}
    assert sers == {"E1111111", "E2222222"}, (sers, st)
    assert {round(c["freq"] / 1e4) for c in st["carriers"]} >= {40170, 40495}
    print(f"     search, two sondes at 8 Msps: {t_cpu / 3:.3f} CPU-s/s")


def test_noise_only_gives_nothing():
    fs = 2e6
    x = S._noise(int(4 * fs), 10, fs, 10e3, RNG)
    got, st = _decode(fs, x, [{"freq_offset": 300e3, "freq": 403.3e6, "type": "auto"},
                              {"type": "search", "center": 403e6, "lo": 402e6, "hi": 404e6, "kind": "400"}])
    assert got == [] and st["frames"] == 0 and st["carriers"] == [], st
    got, _ = _decode(fs, x, [{"freq_offset": 300e3, "freq": 1680.3e6, "type": "LMS6-1680"}])
    assert got == []


def test_threaded_smoke():
    fs = 2e6
    x = S.rs41_modulate(rs41_frames("F3333333", 3), fs, 250e3)
    x += S._noise(x.size, 15, fs, 10e3, RNG)
    rx = S.SondeReceiver(fs, [{"freq_offset": 250e3, "freq": 403.25e6, "type": "RS41"}], threaded=True)
    feed(rx, x[:x.size // 2])
    rx.gap()
    feed(rx, x[x.size // 2:])
    rx.flush()
    got = rx.take_frames()
    st = rx.stats()
    rx.close()
    rx.process(x[:1000])                      # no-op after close
    assert len(got) >= 2 and all(f["serial"] == "F3333333" for f in got), got
    assert st["signal_s"] > 0 and st["dropped_blocks"] == 0


def test_simulator_stream():
    fs = 2e6
    sim = S.SondeSimulator(fs, [{"freq_offset": 300e3, "serial": "H1234567", "t_launch": 6000.0}])
    rx = S.SondeReceiver(fs, [{"freq_offset": 300e3, "freq": 403.3e6, "type": "auto"}], threaded=False)
    for _ in range(int(3 * fs) // 200000):
        rx.process(sim.read(200000))
    got = rx.take_frames()
    assert len(got) >= 2 and got[0]["serial"] == "H1234567", got
    assert got[0]["vel_v_ms"] < -5 and got[0]["temp_C"] is None          # 6000 s: falling; no calibration yet


def test_cpu_budget_8msps():
    fs = 8e6
    sondes = [("G1111111", -2.1e6, 0.1), ("G2222222", 1.7e6 + 2000, 0.4)]
    chans = [{"freq_offset": -2.1e6, "freq": 400.9e6, "type": "auto"},
             {"freq_offset": 1.7e6, "freq": 404.7e6, "type": "auto"},
             {"type": "search", "center": 403e6, "lo": 400e6, "hi": 406e6, "kind": "400"}]
    rx = S.SondeReceiver(fs, chans, threaded=False)
    secs = [second_of_iq(fs, i, sondes) for i in range(2)]
    feed(rx, secs[0])                         # warm-up (first calls, imports)
    t0 = time.thread_time()
    for i in range(3):
        feed(rx, secs[(i + 1) % 2])
    cpu = (time.thread_time() - t0) / 3
    n = rx.stats()["frames"]
    print(f"     two sondes + band search at 8 Msps: {cpu:.3f} CPU-s/s ({n} frames)")
    assert n >= 6 and cpu < 0.4, (cpu, n)


def test_plan_tuning():
    c, fs, ch = S.plan_tuning([{"freq": 403.0e6, "type": "RS41"}])
    assert fs == 2e6 and abs(ch[0]["freq_offset"]) >= 100e3 and ch[0]["freq"] == 403.0e6
    assert abs(c + ch[0]["freq_offset"] - 403e6) < 1
    c, fs, ch = S.plan_tuning([{"freq": 1680.0e6}])
    assert ch[0]["type"] == "MK2A"
    c, fs, ch = S.plan_tuning([{"type": "search", "band": "1680"}])
    assert c == 1679e6 and ch[0]["kind"] == "1680"
    try:
        S.plan_tuning([])
        raise AssertionError("empty plan accepted")
    except ValueError:
        pass


# --------------------------------------------------------------------------
# tracker
# --------------------------------------------------------------------------
def _frame(t, st, sn="T0000001"):
    return {"time": t, "type": "RS41", "serial": sn, "frame_no": int(t), "crc_ok": True, "lat": st["lat"],
            "lon": st["lon"], "alt_m": st["alt"], "vel_h_ms": (st["ve"] ** 2 + st["vn"] ** 2) ** 0.5,
            "heading": (np.degrees(np.arctan2(st["ve"], st["vn"])) % 360), "vel_v_ms": st["vu"],
            "freq": 403e6, "snr_db": 20.0}


def test_tracker_burst_and_landing():
    tr = S.SondeTracker()
    t0 = 1.8e9
    flight = dict(lat0=41.6, lon0=-88.1, alt0=200.0, burst_alt=30000.0)
    t_burst = (30000.0 - 200.0) / 5.0
    preds = {}
    t = 0
    while True:
        st = S.sim_flight(t, **flight)
        tr.handle(_frame(t0 + t, st))
        s = tr.snapshot(track=False)[0]
        if t == 3000:
            assert s["state"] == "ascending" and s["burst_alt"] is None
            assert s["prediction"]["kind"] == "assumed burst"
        if t > t_burst + 60 and st["alt"] < 15000 and "mid" not in preds:
            preds["mid"] = s["prediction"]
            assert s["state"] == "descending"
            assert abs(s["burst_alt"] - 30000) < 60
        if st["alt"] <= 200.0 and t > t_burst:
            break
        t += 10 if st["alt"] > 2000 else 2
    land = S.sim_flight(t, **flight)
    for k in range(40):                       # sits on the ground
        tr.handle(_frame(t0 + t + 2 * (k + 1), land))
    s = tr.snapshot()[0]
    assert s["status"] == "landed" and s["landed_at"] is not None
    # the descent prediction made at 15 km should be within a few km of the actual landing
    p = preds["mid"]
    d_km = np.hypot((p["lat"] - land["lat"]) * 111.3, (p["lon"] - land["lon"]) * 111.3 * np.cos(np.radians(41.6)))
    assert d_km < 5.0, d_km
    assert len(s["track"]) > 100 and tr.positions()[0]["landing"] is not None
    log = " | ".join(e["text"] for e in tr.log_since(0))
    assert "burst at" in log and "landed" in log


def test_tracker_ignores_bad_and_duplicate_frames():
    tr = S.SondeTracker()
    st = S.sim_flight(100.0)
    tr.handle({**_frame(1.8e9, st), "crc_ok": False})
    assert tr.sondes == {} and tr.counts["bad"] == 1
    tr.handle(_frame(1.8e9, st))
    tr.handle(_frame(1.8e9 + 0.5, st))            # same frame number via a second channel
    assert tr.counts["frames"] == 1
    tr.handle({"time": 1.8e9 + 1, "type": "LMS6", "serial": "LMS6-1", "frame_no": 1, "crc_ok": True})
    assert len(tr.snapshot()) == 2 and len(tr.positions()) == 1
    tr.clear()
    assert tr.snapshot() == []


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
def test_sonde_view_qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.sonde_view import SondeView, launch_times_local
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ini = os.path.join(tempfile.mkdtemp(), "s.ini")
    settings = QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
    tr = S.SondeTracker()
    v = SondeView(tr, settings)
    got = {}
    v.startRequested.connect(lambda r: got.setdefault("start", r))
    v.stopRequested.connect(lambda: got.setdefault("stop", True))
    v.showOnMap.connect(lambda a, b: got.setdefault("map", (a, b)))
    assert "and" in launch_times_local()
    v.mode_freq.setChecked(True)
    v.freq_spin.setValue(404.5)
    v.run_btn.click()
    assert got["start"] == [{"freq": 404.5e6, "type": "auto"}]
    S.plan_tuning(got["start"])
    v.set_running(True)
    assert not v.mode_400.isEnabled()
    for i, alt in enumerate((1000.0, 1005.0, 1010.0)):
        tr.handle({"time": time.time() + i, "type": "RS41", "subtype": "RS41-SG", "serial": "S7777777",
                   "frame_no": i, "crc_ok": True, "lat": 41.5, "lon": -88.0, "alt_m": alt, "vel_h_ms": 4.0,
                   "heading": 90.0, "vel_v_ms": 5.0, "temp_C": 3.5, "humidity": 70.0, "freq": 404.5e6,
                   "snr_db": 18.0, "sats": 9, "batt_V": 2.9})
    v.refresh({"channels": [{}], "carriers": [{"freq": 404.5e6, "level_db": 20.0, "kind": "400"}],
               "searching": True, "syncs": 3, "crc_errors": 0, "cpu_s_per_s": 0.1, "dropped_blocks": 0})
    app.processEvents()
    assert v.table.rowCount() == 1 and v.table.item(0, 0).text() == "S7777777"
    assert v.table.item(0, 13).text() == "ascending"
    assert "New sonde S7777777" in v.log.toPlainText() and "404.5000 MHz" in v.log.toPlainText()
    v._row_activated(0, 0)
    assert got["map"] == (41.5, -88.0)
    v.run_btn.click()
    assert got.get("stop")
    v.set_running(False)
    v.mode_400.setChecked(True)
    settings.sync()
    v2 = SondeView(S.SondeTracker(), QtCore.QSettings(ini, QtCore.QSettings.IniFormat))
    assert v2.mode_400.isChecked() and v2.requests() == [{"type": "search", "band": "400"}]
    v._clear()
    assert v.table.rowCount() == 0


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
