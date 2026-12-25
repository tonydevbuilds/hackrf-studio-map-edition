"""Self-tests for the Meteor-M LRPT picture receiver (no hardware needed).

    python -m pytest -q tests/test_lrpt.py      or      python tests/test_lrpt.py

Unit checks compare against published reference values (CCSDS randomiser,
the encoded sync words other decoders correlate against, the CCSDS RS
generator polynomial, the JPEG Annex K tables); the rest are full round trips
through lrpt_modulate() -> LrptReceiver with carrier offset, noise, Doppler
steps and gaps.
"""
import os
import sys
import tempfile
import threading
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import lrpt  # noqa: E402
from hackrf_studio.decoders import lrpt_demod as phy  # noqa: E402
from hackrf_studio.decoders import lrpt_fec as fec  # noqa: E402
from hackrf_studio.decoders import lrpt_jpeg as jpg  # noqa: E402
from hackrf_studio.decoders import lrpt_link as link  # noqa: E402

RNG = np.random.default_rng(20261221)
_CACHE = {}


def picture(lines=16, seed=0):
    """Three smooth-ish test channels (APIDs 64, 65, 66)."""
    y, x = np.mgrid[0:lines, 0:1568]
    a = (128 + 90 * np.sin(x / 70.0 + y / 9.0 + seed)).astype(np.uint8)
    b = ((x // 8 + y + 7 * seed) % 200 + 30).astype(np.uint8)
    c = (100 + 60 * np.cos(x / 31.0) * np.sin(y / 5.0 + seed)).astype(np.uint8)
    return {64: a, 65: b, 66: c}


def signal(mode, fs, offset, snr, lines=16, seed=1, **kw):
    key = (mode, fs, offset, snr, lines, seed, tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = lrpt.lrpt_modulate(picture(lines), fs, mode, offset, snr, seed=seed, **kw)
    return _CACHE[key]


def feed(rx, iq, fs, block=None):
    block = block or int(fs / 30)
    for i in range(0, iq.size, block):
        rx.process(iq[i:i + block])


def receive(iq, fs, mode="auto", offset=0.0):
    rx = lrpt.LrptReceiver(fs, offset, mode, threaded=False)
    feed(rx, iq, fs)
    rx.flush()
    return rx


def image_error(rx, lines=16, seed=0):
    """Mean absolute pixel error per APID against the transmitted picture."""
    src = picture(lines, seed)
    got = rx.channels()
    out = {}
    for a, img in src.items():
        if a not in got:
            out[a] = 255.0
            continue
        g = got[a]
        assert g.dtype == np.uint8 and g.shape[1] == 1568
        n = min(g.shape[0], img.shape[0])
        out[a] = float(np.abs(g[:n].astype(int) - img[:n]).mean()) if n else 255.0
    return out


def assert_picture(rx, lines=16, max_err=3.0):
    st = rx.stats()
    assert st["lines"] == lines, st
    errs = image_error(rx, lines)
    assert max(errs.values()) < max_err, errs
    assert st["apids"] == [64, 65, 66, 70], st
    return st


# --------------------------------------------------------------------------
# Unit checks against reference values
# --------------------------------------------------------------------------
def test_randomiser_reference():
    # CCSDS pseudo-randomiser (x^8+x^7+x^5+x^3+1, all ones): FF 48 0E C0 9A 0D 70 BC ...
    assert fec.PN[:8].tobytes() == bytes.fromhex("ff480ec09a0d70bc")
    assert fec.PN.size == 1020 and np.array_equal(fec.PN[255:510], fec.PN[:255])


def test_sync_word_reference():
    """The encoded ASM must equal the 64-bit words SatDump / medet / MeteorDemod
    correlate against (QPSK 0xFCA2B63DB00D9794, NRZ-M 0xFC4EF4FD0CC2DF89 -
    both are the bit-inverse of our encoder output, the code being transparent)."""
    def word(bits):
        return int("".join(map(str, bits)), 2)
    assert fec.ASM_BYTES.tobytes() == bytes.fromhex("1acffc1d")
    zero = np.zeros(6, np.uint8)
    c = fec.conv_encode(fec.ASM_BITS, zero)
    assert word(c) == 0x035D49C24FF2686B
    assert word(1 - c) == 0xFCA2B63DB00D9794
    c = fec.conv_encode(fec.nrzm_encode(fec.ASM_BITS, 0), zero)
    assert word(1 - c) == 0xFC4EF4FD0CC2DF89
    assert fec.INTER_MARKER == 0x27 and fec.INTER_BRANCHES == 36 and fec.INTER_DELAY == 2048


def test_nrzm_round_trip():
    b = RNG.integers(0, 2, 5000).astype(np.uint8)
    for prev in (0, 1):
        e = fec.nrzm_encode(b, prev)
        assert np.array_equal(fec.nrzm_decode(e, prev), b)
        assert np.array_equal(fec.nrzm_decode(1 - e, 1 - prev), b)     # polarity-free


def test_viterbi():
    info = RNG.integers(0, 2, 40000).astype(np.uint8)
    coded = fec.conv_encode(info, np.zeros(6, np.uint8))
    # noiseless: exact
    soft = (1.0 - 2.0 * coded).astype(np.float32)
    assert np.array_equal(fec.viterbi_decode(soft)[:info.size], info)
    # Es/N0 = 3 dB (raw coded-bit error ~8 %): decoded BER well below 1e-2
    snr = 10 ** (3 / 10)
    noisy = (soft + RNG.standard_normal(soft.size) / np.sqrt(snr)).astype(np.float32)
    raw = np.mean((noisy < 0) != coded.astype(bool))
    dec = fec.viterbi_decode(noisy)[:info.size]
    ber = np.mean(dec[100:-100] != info[100:-100])
    assert 0.06 < raw < 0.10 and ber < 4e-3, (raw, ber)
    # streaming decoder in odd chunks gives the same bits
    vs = fec.ViterbiStream()
    out = []
    s1, s2 = noisy[0::2], noisy[1::2]
    i = 0
    for n in (1, 7, 300, 4096, 12345, 100000):
        b, *_ = vs.push(s1[i:i + n], s2[i:i + n])
        out.append(b)
        i += n
    b, *_ = vs.push(s1[:0], s2[:0], flush=True)
    out.append(b)
    sb = np.concatenate(out)
    assert sb.size == info.size
    assert np.mean(sb[100:-100] != info[100:-100]) < 4e-3


def _gf_naive_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x187
        b >>= 1
    return r


def test_reed_solomon():
    # generator polynomial in index form = the CCSDS (255,223) one (libfec's table)
    ccsds = [0, 249, 59, 66, 4, 43, 126, 251, 97, 30, 3, 213, 50, 66, 170, 5, 24,
             5, 170, 66, 50, 213, 3, 30, 97, 251, 126, 43, 4, 66, 59, 249, 0]
    alpha = [1]
    for _ in range(254):
        alpha.append(_gf_naive_mul(alpha[-1], 2))
    log = {a: i for i, a in enumerate(alpha)}
    assert [log[int(g)] for g in fec.RS_GEN] == ccsds
    # codewords vanish at alpha^(11*(112+j)), j = 0..31 (independent evaluation)
    data = RNG.integers(0, 256, (3, 223)).astype(np.uint8)
    cw = fec.rs_encode(data)
    assert cw.shape == (3, 255) and np.array_equal(cw[:, :223], data)
    for row in cw:
        for j in range(32):
            x = alpha[(11 * (112 + j)) % 255]
            acc = 0
            for c in row:                      # Horner, first byte = highest power
                acc = _gf_naive_mul(acc, x) ^ int(c)
            assert acc == 0
    # error correction: up to 16 symbol errors per codeword, more are flagged
    for nerr in (1, 8, 16):
        for _ in range(5):
            bad = cw[0].copy()
            pos = RNG.choice(255, nerr, replace=False)
            bad[pos] ^= RNG.integers(1, 256, nerr).astype(np.uint8)
            fixed = bad.copy()
            n = fec.rs_decode_one(fixed)
            assert n == nerr and np.array_equal(fixed, cw[0])
    flagged = 0
    for _ in range(10):
        bad = cw[1].copy()
        pos = RNG.choice(255, 20, replace=False)
        bad[pos] ^= RNG.integers(1, 256, 20).astype(np.uint8)
        flagged += fec.rs_decode_one(bad.copy()) < 0
    assert flagged >= 9
    # 4-way interleaved frame
    v = RNG.integers(0, 256, 892).astype(np.uint8)
    f = fec.rs_encode_frame(v)
    assert f.size == 1020 and np.array_equal(f[:892], v)
    g = f.copy()
    g[RNG.choice(1020, 32, replace=False)] ^= 0x5A
    out, n = fec.rs_decode_frame(g)
    assert n == 32 and np.array_equal(out[:892], v)


def test_jpeg_tables_and_round_trip():
    # JPEG Annex K luminance tables (MSU-MR uses them unchanged)
    assert list(jpg.STD_QUANT.reshape(-1)[:8]) == [16, 11, 10, 16, 24, 40, 51, 61]
    assert jpg.DC_BITS == (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
    assert jpg.AC_BITS[:8] == (0, 2, 1, 3, 3, 2, 4, 3) and sum(jpg.AC_BITS) == 162
    assert jpg.DC_CODES[0] == (0b00, 2) and jpg.AC_CODES[0x00] == (0b1010, 4)    # EOB
    assert jpg.AC_CODES[0xF0] == (0b11111111001, 11)                              # ZRL
    assert list(jpg.ZIGZAG[:10]) == [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]
    # quality scaling as SatDump / medet do it
    assert np.array_equal(jpg.quant_table(50), np.maximum(jpg.STD_QUANT.reshape(-1), 1))
    assert jpg.quant_table(80)[0] == 6 and jpg.quant_table(25)[0] == 32
    strip = picture(8)[64]
    for qf in (40, 80, 95):
        for mcu in (0, 98, 182):
            data = jpg.encode_strip(strip, mcu, qf)
            pix, n = jpg.decode_strip(data, qf)
            assert n == 14
            err = np.abs(pix.astype(int) - strip[:, mcu * 8:mcu * 8 + 112]).mean()
            assert err < (3.0 if qf < 50 else 1.5), (qf, mcu, err)
    # truncated / junk data: no exception, partial count
    data = jpg.encode_strip(strip, 0, 80)
    pix, n = jpg.decode_strip(data[:len(data) // 2], 80)
    assert 0 < n < 14
    for _ in range(50):
        jpg.decode_strip(RNG.integers(0, 256, 200, np.uint8).tobytes(), int(RNG.integers(1, 100)))


def test_interleaver_and_marker_sync():
    """80k: interleave -> sync marker / deinterleave on soft values, starting
    mid-stream, with the OQPSK ambiguity (1-bit shift, alternate rail inverted)."""
    D = fec.INTER_D
    coded = RNG.integers(0, 2, 40 * D // 72 * 72).astype(np.uint8)
    tx = fec.interleave(coded, RNG.integers(0, 2, coded.size).astype(np.uint8))
    assert tx.size == coded.size * 80 // 72
    rows = tx.reshape(-1, 80)
    assert np.all(rows[:, :8] == fec.INTER_MARKER_BITS)
    start = 80 * 1000 + 37
    soft = (1.0 - 2.0 * tx[start - 1:].astype(np.float32)) * np.where(np.arange(tx.size - start + 1) % 2, -0.9, 1.1)
    ms = lrpt._MarkerSync(qpsk=False)
    di = fec.Deinterleaver()
    outs, first = [], None
    for i in range(0, soft.size, 14400):
        got = ms.push(soft[i:i + 14400])
        if got is not None:
            d, n0 = got
            if first is None:
                first = ms.next_start - d.shape[0] * 80 + start - 1
            di.write(d.reshape(-1), n0)
        outs.append(di.read())
    out = np.concatenate(outs)
    assert first % 80 == 0
    m = np.arange(out.size) - fec.Deinterleaver.EARLY + (first // 80) * 72
    ok = (m >= 0) & (out != 0)
    agree = (1.0 - 2.0 * coded[m[ok]]) * np.sign(out[ok])
    par = m[ok] % 2
    # every bit right up to the per-rail sign the Viterbi stage resolves
    assert abs(agree[par == 0].mean()) == 1.0 and abs(agree[par == 1].mean()) == 1.0
    assert ok.sum() > 300000
    # the erased part is only the partly filled start
    assert np.count_nonzero(out == 0) <= fec.Deinterleaver.EARLY // 2


def test_link_layer_bit_round_trip():
    """Picture -> packets -> VCDUs -> CADUs -> bits -> frame sync -> RS ->
    packets -> picture, both NRZ-M and plain, inverted polarity too."""
    pics = picture(16)
    pk = link.image_packets(pics, 80, seq0=16380, start_ms=(13 * 3600 + 14 * 60 + 15) * 1000)
    vc = link.packets_to_vcdus(pk, counter0=0xFFFFF0)
    cad = [link.cadu_from_vcdu(v) for v in vc]
    bits = np.concatenate([np.unpackbits(c) for c in cad])
    for diff in (False, True):
        for invert in (False, True):
            b = fec.nrzm_encode(bits, 1) if diff else bits.copy()
            if invert:
                b = 1 - b
            b = np.concatenate((RNG.integers(0, 2, 5000).astype(np.uint8), b))   # junk first
            fr = link.Framer(diff)
            asm = link.PacketAssembler()
            store = link.ImageStore()
            ok = 0
            for i in range(0, b.size, 7777):
                for c in fr.push(b[i:i + 7777]):
                    v, n = link.decode_cadu(c)
                    if v is None:
                        continue
                    assert n == 0
                    ok += 1
                    for p in asm.push(v):
                        store.add_packet(p)
            assert ok >= len(vc) - 1, (diff, invert, ok, len(vc))
            ch = store.channels()
            assert store.lines() == 16
            for a in (64, 65, 66):
                assert np.abs(ch[a].astype(int) - pics[a]).mean() < 1.5
            assert store.onboard_ms() // 1000 == 13 * 3600 + 14 * 60 + 15 + 1   # last strip's clock


def test_link_layer_survives_garbage():
    """RS-valid frames full of nonsense (plausible headers, random lengths,
    random entropy-coded data) must not raise, and the image stays bounded."""
    rng = np.random.default_rng(7)
    asm = link.PacketAssembler()
    store = link.ImageStore()
    for i in range(3000):
        v = rng.integers(0, 256, 892).astype(np.uint8)
        v[0] = 0x40 | (v[0] & 0x3F)
        v[1] = (v[1] & 0xC0) | link.VCID_IMAGE
        v[2], v[3], v[4] = (i >> 16) & 255, (i >> 8) & 255, i & 255
        if rng.random() < 0.5:
            fhp = int(rng.integers(0, 882))
            v[8], v[9] = fhp >> 8, fhp & 255
            q = 10 + fhp
            if q + 20 < 892:
                apid = int(rng.choice([64, 65, 66, 67, 68, 69, 70, 2047]))
                ln = int(rng.integers(10, 900))
                v[q], v[q + 1], v[q + 4], v[q + 5] = 0x08 | (apid >> 8), apid & 255, ln >> 8, ln & 255
                if rng.random() < 0.7:
                    v[q + 14:q + 20] = [int(rng.integers(0, 14)) * 14, 0, 0, 0xFF, 0xF0, int(rng.integers(1, 100))]
        for pk in asm.push(v):
            store.add_packet(pk)
    assert store.packets > 0 and store.bad_packets > 0
    assert 0 < store.lines() <= link.ImageStore.MAX_LOOPS * 8
    assert all(len(st) <= link.ImageStore.MAX_LOOPS for st in store.strips.values())


def test_parse_mode_and_labels():
    p = lrpt.parse_mode
    assert p("auto")["rate"] is None
    assert p("72k") == {**p("72k"), "rate": 72000.0, "interleaved": False}
    assert p("80k")["interleaved"] is True and p("80k")["rate"] == 80000.0
    assert p("72k qpsk")["oqpsk"] is False and p("72k oqpsk nodiff")["diff"] is False
    assert p("80k OQPSK diff")["diff"] is True
    assert lrpt.mode_label(72000.0, True, True, False) == "72k OQPSK diff"
    assert lrpt.mode_label(72000.0, False, False, False) == "72k QPSK"
    try:
        p("nonsense-mode")
    except ValueError:
        pass
    else:
        raise AssertionError("bad mode accepted")


def test_acquisition_tells_modes_apart():
    fs = 2e6
    fe = phy.FrontEnd(fs, 0.0)
    cands = [(72000.0, True), (72000.0, False), (80000.0, True), (80000.0, False)]
    cases = [("72k", 2500, 4, (72000.0, True)), ("72k qpsk", -2000, 4, (72000.0, False)),
             ("80k", -2500, 5, (80000.0, True))]
    for mode, off, snr, want in cases:
        gen = lrpt.lrpt_modulate_chunks(picture(8), fs, mode, off, snr, seed=5, chunk_s=0.6)
        iq = np.concatenate([next(gen), next(gen)])
        fe = phy.FrontEnd(fs, 0.0)
        y = fe.process(iq[int(0.3 * fs):])
        r = phy.acquire(y, fe.fs_d, cands)
        assert r is not None and (r["rate"], r["oqpsk"]) == want, (mode, r)
        assert abs(r["freq_hz"] - off) < 30, (mode, r["freq_hz"])
    # noise: nothing
    n = (RNG.standard_normal(200000) + 1j * RNG.standard_normal(200000)).astype(np.complex64)
    y = phy.FrontEnd(fs, 0.0).process(n.astype(np.complex64))
    assert phy.acquire(y, fe.fs_d, cands) is None


# --------------------------------------------------------------------------
# Full round trips
# --------------------------------------------------------------------------
def test_72k_oqpsk_auto_offset_noise():
    fs = 2e6
    iq = signal("72k", fs, 3000, 5.0)
    rx = receive(iq, fs)
    st = assert_picture(rx)
    assert st["mode"] == "72k OQPSK diff", st
    assert st["frames_ok"] == st["frames"] and st["frames_ok"] >= 15, st
    assert abs(st["freq_error_hz"] - 3000) < 20 and 2.0 < st["signal_db"] < 8.0, st
    assert st["onboard_time"] == "12:00:01", st
    c = rx.constellation(500)
    assert c.dtype == np.complex64 and c.size == 500
    rx.close()


def test_72k_qpsk_4msps_negative_offset():
    """Meteor-M2 style: QPSK, no NRZ-M, at 4 Msps, carrier -3 kHz."""
    fs = 4e6
    iq = signal("72k qpsk", fs, -3000, 7.0)
    rx = receive(iq, fs)
    st = assert_picture(rx)
    assert st["mode"] == "72k QPSK", st
    assert abs(st["freq_error_hz"] + 3000) < 20, st
    rx.close()


def test_72k_other_variants():
    fs = 2e6
    # OQPSK without NRZ-M, found by auto
    rx = receive(signal("72k oqpsk nodiff", fs, -1500, 6.0), fs)
    st = assert_picture(rx)
    assert st["mode"] == "72k OQPSK", st
    # QPSK with NRZ-M, mode forced the way the app's mode box would
    rx = receive(signal("72k qpsk diff", fs, 1000, 6.0), fs, mode="72k qpsk diff")
    st = assert_picture(rx)
    assert st["mode"] == "72k QPSK diff", st
    # forcing the wrong modulation gives nothing (and does not crash)
    rx = receive(signal("72k", fs, 0, 10.0), fs, mode="72k qpsk nodiff")
    assert rx.stats()["frames_ok"] == 0


def test_80k_interleaved_auto_streaming():
    """80k OQPSK + NRZ-M + interleaver, fed in pieces (the image comes out ~18 s
    of interleaver delay after the signal starts)."""
    fs = 2e6
    rx = lrpt.LrptReceiver(fs, 0.0, "auto", threaded=False)
    t = time.process_time()
    dur = 0.0
    gen = lrpt.lrpt_modulate_chunks(picture(16), fs, "80k", -2500, 6.0, seed=3, chunk_s=1.0)
    tg = 0.0
    while True:
        t0 = time.process_time()
        try:
            iq = next(gen)
        except StopIteration:
            break
        tg += time.process_time() - t0
        feed(rx, iq, fs)
        dur += iq.size / fs
    rx.flush()
    cpu = (time.process_time() - t - tg) / dur
    st = assert_picture(rx)
    assert st["mode"] == "80k OQPSK diff", st
    assert st["frames_ok"] >= 15, st
    assert abs(st["freq_error_hz"] + 2500) < 20, st
    print(f"     80k: {dur:.1f} s of signal, receiver {cpu:.3f} CPU-s/s, stats {st['cpu_s_per_s']:.3f}")
    rx.close()


def test_doppler_step_followed_by_set_offset():
    """Carrier jumps by 1.8 kHz mid-image; the app moves offset_hz along (40 Hz off)."""
    fs = 2e6
    iq = signal("72k", fs, 0, 8.0, lines=24).copy()
    f0, f1 = 1200.0, 3000.0
    blk = int(fs / 30)
    k_step = (iq.size // 2) // blk * blk
    n = np.arange(iq.size)
    ph = 2 * np.pi * f0 / fs * n
    ph[k_step:] = ph[k_step] + 2 * np.pi * f1 / fs * (n[k_step:] - k_step)
    iq = (iq * np.exp(1j * ph)).astype(np.complex64)
    rx = lrpt.LrptReceiver(fs, f0, "auto", threaded=False)
    for i in range(0, iq.size, blk):
        if i == k_step:
            rx.set_offset(f1 + 40.0)
        rx.process(iq[i:i + blk])
    rx.flush()
    st = assert_picture(rx, lines=24)
    assert st["frames_ok"] >= st["frames"] - 1, st
    assert abs(st["freq_error_hz"] + 40.0) < 15, st
    rx.close()


def test_noise_and_junk_give_no_frames():
    fs = 2e6
    n = int(3 * fs)
    t = np.arange(n) / fs
    noise = ((RNG.standard_normal(n) + 1j * RNG.standard_normal(n)) * 0.05).astype(np.complex64)
    junk = {
        "noise": noise,
        "carrier": (noise + 0.2 * np.exp(2j * np.pi * 4000 * t)).astype(np.complex64),
        "loud junk": (RNG.integers(-128, 128, n) + 1j * RNG.integers(-128, 128, n)).astype(np.complex64) / 128,
        "zeros": np.zeros(n, np.complex64),
    }
    # an unrelated digital signal: 50 ksym/s QPSK
    mod = phy.PhyModulator(fs, 50000.0, False)
    q = mod.push(RNG.integers(0, 2, 2 * 50000 * 3).astype(np.uint8))[:n]
    junk["other psk"] = (noise[:q.size] + 0.1 * q).astype(np.complex64)
    for name, x in junk.items():
        rx = lrpt.LrptReceiver(fs, 0.0, "auto", threaded=False)
        feed(rx, x, fs)
        rx.flush()
        st = rx.stats()
        assert st["frames"] == 0 and st["frames_ok"] == 0 and st["lines"] == 0, (name, st)
        assert not st["locked"] and rx.composite() is None and rx.channels() == {}, name
        with tempfile.TemporaryDirectory() as d:
            assert rx.save(d, "x") == []
        rx.close()


def test_gap_recovers():
    fs = 2e6
    lines = 48
    iq = signal("72k", fs, 2000, 8.0, lines=lines)
    blk = int(fs / 30)
    cut0 = (iq.size // 2) // blk * blk
    cut1 = cut0 + 18 * blk                               # 0.6 s lost
    rx = lrpt.LrptReceiver(fs, 0.0, "auto", threaded=False)
    feed(rx, iq[:cut0], fs)
    rx.gap()
    feed(rx, iq[cut1:], fs)
    rx.flush()
    st = rx.stats()
    assert st["lines"] == lines, st
    errs = {}
    src = picture(lines)
    got = rx.channels()
    for a in (64, 65, 66):
        # first and last two strips are complete
        errs[a] = max(np.abs(got[a][:16].astype(int) - src[a][:16]).mean(),
                      np.abs(got[a][-16:].astype(int) - src[a][-16:]).mean())
    assert max(errs.values()) < 3.0, (errs, st)
    full = signal("72k", fs, 2000, 8.0, lines=lines)
    assert st["frames_ok"] >= (full.size / fs - 1.5) / 0.1138 - 8, st
    rx.close()


def test_threaded_worker_smoke():
    fs = 2e6
    iq = signal("72k", fs, 3000, 5.0)
    rx = lrpt.LrptReceiver(fs, 0.0, "auto", threaded=True)
    assert rx._thread is not None and rx._thread.is_alive()
    seen = []

    def poll():
        for _ in range(20):
            seen.append(rx.stats()["state"])
            rx.constellation(100)
            rx.channels()
            time.sleep(0.01)

    th = threading.Thread(target=poll)
    th.start()
    feed(rx, iq, fs)
    rx.flush(timeout=60)
    th.join()
    st = assert_picture(rx)
    assert st["mode"] == "72k OQPSK diff"
    rx.close()
    assert rx._thread is None
    rx.close()                                     # twice is fine


def test_threaded_backlog_drops_stale_data():
    """A worker that cannot keep up must not let the queue grow without bound:
    the oldest data is dropped (and treated as a gap)."""
    fs = 2e6
    rx = lrpt.LrptReceiver(fs, 0.0, "auto", threaded=True)
    slow = rx._run_batch
    done = [0]

    def run_batch(y):
        time.sleep(0.02)
        done[0] += y.size
        slow(y)
    rx._run_batch = run_batch
    blk = int(fs / 30)
    noise = ((RNG.standard_normal(blk) + 1j * RNG.standard_normal(blk)) * 0.05).astype(np.complex64)
    for _ in range(30 * 10):                       # 10 s of signal, delivered at once
        rx.process(noise)
        assert rx._q_n <= (rx.MAX_BACKLOG_S + 0.1) * rx.fs_d
    rx.flush(timeout=60)
    assert rx._q_n == 0
    assert done[0] < 0.9 * 10 * rx.fs_d, done[0] / rx.fs_d       # some was skipped
    assert rx.stats()["frames"] == 0
    rx.close()


def test_save_png_and_composite():
    fs = 2e6
    rx = receive(signal("72k", fs, 3000, 5.0), fs)
    comp = rx.composite()
    assert comp.shape == (16, 1568, 3) and comp.dtype == np.uint8
    ch = rx.channels()
    assert np.array_equal(comp[..., 0], ch[66]) and np.array_equal(comp[..., 2], ch[64])
    assert rx.composite_name() == "RGB123"
    with tempfile.TemporaryDirectory() as d:
        paths = rx.save(d, "meteor")
        names = sorted(os.path.basename(p) for p in paths)
        assert names == ["meteor_apid64.png", "meteor_apid65.png", "meteor_apid66.png", "meteor_rgb.png"]
        for p in paths:
            with open(p, "rb") as f:
                raw = f.read()
            assert raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR"
            w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
            ctype = raw[25]
            assert (w, h) == (1568, 16) and ctype == (2 if p.endswith("rgb.png") else 0)
            # decode the IDAT back and compare
            pos, idat = 8, b""
            while pos < len(raw):
                ln = int.from_bytes(raw[pos:pos + 4], "big")
                tag = raw[pos + 4:pos + 8]
                if tag == b"IDAT":
                    idat += raw[pos + 8:pos + 8 + ln]
                assert zlib.crc32(raw[pos + 4:pos + 8 + ln]) == int.from_bytes(raw[pos + 8 + ln:pos + 12 + ln], "big")
                pos += 12 + ln
            nch = 3 if ctype == 2 else 1
            rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * nch)
            assert np.all(rows[:, 0] == 0)
            img = rows[:, 1:].reshape(h, w, nch)
            ref = comp if nch == 3 else ch[int(os.path.basename(p)[11:13])][..., None]
            assert np.array_equal(img, ref)
    rx.close()


def test_cpu_budget():
    """Target <= 0.4 CPU-s per s of signal at 2 Msps (asserted generously)."""
    fs = 2e6
    iq = signal("72k", fs, 1500, 6.0, lines=48)
    rx = lrpt.LrptReceiver(fs, 0.0, "auto", threaded=False)
    t = time.process_time()
    feed(rx, iq, fs)
    rx.flush()
    cpu = (time.process_time() - t) / (iq.size / fs)
    st = rx.stats()
    assert st["lines"] == 48, st
    print(f"     72k at 2 Msps: {cpu:.3f} CPU-s/s overall, stats() says {st['cpu_s_per_s']:.3f}")
    assert cpu < 0.8 and st["cpu_s_per_s"] < 0.8, (cpu, st)
    rx.close()


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print("ok", f"({time.time() - t_all:.1f} s)")
