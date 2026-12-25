"""Self-tests for the IMBE vocoder and the P25 Phase 1 voice receiver (no hardware needed).

    python -m pytest -q tests/test_imbe.py      or      python tests/test_imbe.py

Reference checks (independent of this project's own encoder): Golay(23,12) is a
perfect code with minimum distance 7, Hamming(15,11) and (10,6) have distance 3,
Reed-Solomon codewords vanish at alpha^1..alpha^(n-k) in GF(64) / x^6+x+1, the
interleave schedule is a bijection onto the 144 codeword bits, the bit-allocation
tables are consistent for every L.  Then encode -> decode round trips: FEC with
errors, parameters, audio pitch, the whole voice channel at 2 Msps with a
frequency error, encryption (no audio), events, CPU.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import imbe as I  # noqa: E402
from hackrf_studio.decoders import imbe_tables as T  # noqa: E402
from hackrf_studio.decoders import p25_voice as V  # noqa: E402

RNG = np.random.default_rng(20261222)


def _pitch(y, fs=8000, lo_hz=65, hi_hz=400) -> float:
    y = np.asarray(y, np.float64)
    y = y - y.mean()
    r = np.correlate(y, y, "full")[y.size - 1:]
    lo, hi = int(fs / hi_hz), int(fs / lo_hz)
    seg = r[lo:hi]
    # first local maximum within 10 % of the best (multiples of the period score the same)
    ok = np.flatnonzero((seg[1:-1] >= 0.9 * seg.max()) & (seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:]))
    lag = lo + 1 + int(ok[0]) if ok.size else lo + int(np.argmax(seg))
    # parabolic refinement
    a, b, c = r[lag - 1], r[lag], r[lag + 1]
    d = a - 2 * b + c
    frac = 0.5 * (a - c) / d if d < 0 else 0.0
    return fs / (lag + frac)


def _spectrum_peak(y, fs=8000):
    y = np.asarray(y, np.float64)
    X = np.abs(np.fft.rfft(y * np.hanning(y.size), 8 * y.size))
    f = np.fft.rfftfreq(8 * y.size, 1.0 / fs)
    return f[int(np.argmax(X))]


# --------------------------------------------------------------------------
# FEC
# --------------------------------------------------------------------------
def test_golay_perfect_code():
    d = np.arange(1, 4096)
    w = np.array([I.golay_encode(int(x)) for x in d], np.uint64)
    assert int(np.bitwise_count(w).min()) == 7                 # linear code: min weight = min distance
    # every syndrome is a pattern of weight <= 3 (perfect code)
    assert int(np.bitwise_count(I._GOLAY_FIX.astype(np.uint64)).max()) == 3
    for _ in range(300):
        u = int(RNG.integers(0, 4096))
        c = I.golay_encode(u)
        ne = int(RNG.integers(0, 4))
        for b in RNG.choice(23, ne, replace=False):
            c ^= 1 << int(b)
        assert I.golay_decode(c) == (u, ne)


def test_hamming_codes():
    w15 = np.array([I.hamming_encode(x) for x in range(1, 2048)], np.uint64)
    assert int(np.bitwise_count(w15).min()) == 3
    w10 = V._H10_CODES[1:].astype(np.uint64)
    assert int(np.bitwise_count(w10).min()) == 3
    for u in range(2048):
        c = I.hamming_encode(u)
        assert I.hamming_decode(c) == (u, 0)
        assert I.hamming_decode(c ^ (1 << (u % 15))) == (u, 1)
    for u in range(64):
        c = V.hamming10_encode(u)
        assert V.hamming10_decode(c) == (u, 0)
        for b in range(10):
            assert V.hamming10_decode(c ^ (1 << b)) == (u, 1)


def test_pr_modulation_and_fec_round_trip():
    # p(0) = 16 u0, p(n) = 173 p(n-1) + 13849 mod 2^16, bit = MSB
    p, bits = 16 * 0xABC, []
    for _ in range(114):
        p = (173 * p + 13849) % 65536
        bits.append(p // 32768)
    assert list(I.pr_sequence(0xABC)) == bits
    assert 40 < sum(bits) < 74
    for _ in range(300):
        u = [int(RNG.integers(0, 1 << n)) for n in I.U_BITS]
        c = I.fec_encode(u)
        assert c[0] == I.golay_encode(u[0]) and c[7] == u[7]
        r = list(c)
        nerr = 0
        for i in range(4):
            k = int(RNG.integers(0, 4))
            for b in RNG.choice(23, k, replace=False):
                r[i] ^= 1 << int(b)
            nerr += k
        for i in (4, 5, 6):
            if RNG.random() < 0.6:
                r[i] ^= 1 << int(RNG.integers(0, 15))
                nerr += 1
        u2, e0, et = I.fec_decode(r)
        assert u2 == u and et == nerr
        d = I.interleave(r)
        assert d.size == 72 and I.deinterleave(d) == r


def test_interleave_is_bijection():
    hi = set(zip(I.IW, I.IX))
    lo = set(zip(I.IY, I.IZ))
    allpos = hi | lo
    assert len(hi) == len(lo) == 72 and len(allpos) == 144
    for v, nb in enumerate(I.C_BITS):
        assert {b for (w, b) in allpos if w == v} == set(range(nb))


def test_reed_solomon():
    # GF(64): alpha has order 63
    assert len(set(int(v) for v in V._EXP[:63])) == 63
    for n, k in ((24, 12), (24, 16), (36, 20)):
        t = (n - k) // 2
        for _ in range(40):
            d = [int(x) for x in RNG.integers(0, 64, k)]
            w = d + V.rs_encode(d, n - k)
            # codeword vanishes at alpha^1..alpha^(n-k) (sent order = highest power first)
            for j in range(1, n - k + 1):
                assert V._poly_eval(list(reversed(w)), int(V._EXP[j])) == 0
            r = list(w)
            ne = int(RNG.integers(0, t + 1))
            for p in RNG.choice(n, ne, replace=False):
                r[p] ^= int(RNG.integers(1, 64))
            assert V.rs_decode(r, n - k) == (w, ne)
        r = list(w)
        for p in RNG.choice(n, t + 1, replace=False):
            r[p] ^= int(RNG.integers(1, 64))
        fixed, ne = V.rs_decode(r, n - k)
        assert ne == -1 or fixed != w                # beyond t: flagged (or, rarely, miscorrected)


def test_hdu_golay18():
    for u in range(64):
        c = V.golay18_encode(u)
        assert V.golay18_decode(c) == (u, 0)
        for b in RNG.choice(18, 3, replace=False):
            c ^= 1 << int(b)
        assert V.golay18_decode(c) == (u, 3)


# --------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------
def test_tables_and_pitch():
    for L9 in range(48):
        L = L9 + 9
        assert T.JI[L9].sum() == L and T.HOBA[L9].size == L - 6
        w = I.bit_widths(L)
        assert w.size == L + 2 and int(w.sum()) == 87         # 88 info bits, the last one unused
        bo = T.BIT_ORDER[L9]
        for b, j in bo:
            assert 1 <= b <= L + 1 and 0 <= j < w[b]
    seen = set()
    for b0 in range(208):
        w0, L, K = I.pitch_from_b0(b0)
        assert 9 <= L <= 56 and 1 <= K <= 12
        seen.add(L)
    assert seen == set(range(9, 57))
    assert I.b0_for_f0(150.0) == round(16000 / 150 - 39.5)


def test_bits_round_trip():
    for _ in range(300):
        b0 = int(RNG.integers(0, 208))
        L = I.pitch_from_b0(b0)[1]
        w = I.bit_widths(L)
        b = [b0] + [int(RNG.integers(0, 1 << int(x))) for x in w[1:]]
        d = I.pack_b(b)
        assert d.size == 88 and I.unpack_b(d) == b
        u = I.bits_to_u(d)
        assert np.array_equal(I.u_to_bits(u), d)
    sil = I.unpack_b(I.u_to_bits(I.fec_decode(I.deinterleave(I.silence_frame()))[0]))
    assert sil == [216]


def test_encoder_tracks_decoder_amplitudes():
    enc = I.ImbeEncoder()
    for f0 in (90.0, 150.0, 300.0):
        def amps(f):
            return 0.04 * np.exp(-f / 1500) * (1 + 0.8 * np.sin(f / 300))
        for _ in range(6):
            b = enc.params_to_b(f0, True, amps)
        L, fq = I.ImbeEncoder.harmonics(f0)
        tgt = np.log2(amps(fq * np.arange(1, L + 1)) / I.OUT_GAIN)
        got = enc.prev_log2M[1:L + 1]
        assert np.sqrt(np.mean((tgt - got) ** 2)) < 0.35, f0      # ~ 2 dB rms
        assert b[0] == I.b0_for_f0(f0)


# --------------------------------------------------------------------------
# synthesis
# --------------------------------------------------------------------------
def _decode_frames(frames, seed=1):
    dec = I.ImbeDecoder(seed)
    return np.concatenate([dec.decode(f) for f in frames]), dec


def test_tone_frames_give_the_pitch():
    for f0 in (85.0, 120.0, 150.0, 220.0, 310.0):
        enc = I.ImbeEncoder()
        L, fq = I.ImbeEncoder.harmonics(f0)
        frames = [enc.encode(f0, True, lambda f: 0.05 * np.exp(-f / 1200)) for _ in range(50)]
        y, dec = _decode_frames(frames)
        assert y.size == 50 * 160 and y.dtype == np.float32
        steady = y[1600:]
        assert 0.01 < steady.std() < 0.5
        assert abs(_pitch(steady) - fq) < 0.02 * fq, (f0, _pitch(steady))
        assert abs(_spectrum_peak(steady) - fq) < 0.03 * fq + 3        # fundamental strongest
        assert dec.stats()["repeated"] == 0


def test_vowel_like_frames():
    """A sliding-pitch, two-formant sound: the pitch follows, the strongest harmonic sits in F1."""
    enc = I.ImbeEncoder()
    frames, f0s = [], []
    for i in range(100):
        f0 = 120.0 + 40.0 * i / 100

        def amps(f):
            return 0.08 * (np.exp(-((f - 700) / 200) ** 2) + 0.5 * np.exp(-((f - 1200) / 250) ** 2) + 0.03)
        frames.append(enc.encode(f0, True, amps))
        f0s.append(I.ImbeEncoder.harmonics(f0)[1])
    y, _ = _decode_frames(frames)
    for k in (20, 50, 90):
        seg = y[k * 160 - 400:k * 160 + 400]
        assert abs(_pitch(seg) - f0s[k]) < 0.04 * f0s[k] + 2, (k, _pitch(seg), f0s[k])
    pk = _spectrum_peak(y[4000:6000])
    assert 500 < pk < 900, pk


def test_unvoiced_and_mixed():
    enc = I.ImbeEncoder()
    amps = lambda f: 0.05 + 0 * f  # noqa: E731
    y_uv, _ = _decode_frames([enc.encode(150.0, False, amps) for _ in range(40)])
    enc = I.ImbeEncoder()
    y_v, _ = _decode_frames([enc.encode(150.0, True, amps) for _ in range(40)])
    uv, v = y_uv[1600:], y_v[1600:]
    assert uv.std() > 0.2 * v.std() and uv.std() < 5 * v.std()
    # noise: no strong periodicity at the pitch lag; voiced: strong
    def periodicity(y):
        y = y - y.mean()
        r = np.correlate(y, y, "full")[y.size - 1:]
        lag = int(round(8000 / I.ImbeEncoder.harmonics(150.0)[1]))
        return r[lag - 1:lag + 2].max() / r[0]
    assert periodicity(v) > 0.6 and periodicity(uv) < 0.3
    # mixed: voiced low bands, noise above 1.5 kHz
    enc = I.ImbeEncoder()
    L, fq = I.ImbeEncoder.harmonics(150.0)
    voiced = np.arange(1, L + 1) * fq < 1500
    y_m, _ = _decode_frames([enc.encode(150.0, voiced, amps) for _ in range(40)])
    X = np.abs(np.fft.rfft(y_m[1600:]))
    f = np.fft.rfftfreq(y_m[1600:].size, 1 / 8000)
    lo, hi = X[(f > 100) & (f < 1400)], X[(f > 1700) & (f < 3500)]
    assert lo.max() / np.median(lo) > 5 * hi.max() / np.median(hi)          # lines below, flat above


def test_audio_analysis_encoder():
    t = np.arange(8000) / 8000
    aud = sum(0.08 / h * np.sin(2 * np.pi * 140 * h * t + h) for h in range(1, 15))
    frames = I.ImbeEncoder().encode_audio(aud)
    assert len(frames) == 50
    y, _ = _decode_frames(frames)
    assert abs(_pitch(y[800:]) - 140) < 3
    assert 0.3 < y[800:].std() / aud.std() < 3


def test_repeat_mute_and_silence():
    enc = I.ImbeEncoder()
    good = [I.deinterleave(enc.encode(150.0, True, lambda f: 0.05 + 0 * f)) for _ in range(10)]
    dec = I.ImbeDecoder(0)
    for c in good[:5]:
        dec.decode_codewords(c)
    bad = list(good[5])
    bad[0] ^= 0b1111 << 3                      # 4 errors in c0: wrong u0 -> everything garbled
    bad[1] ^= 0b111
    y = dec.decode_codewords(bad)
    assert dec.last_info["repeat"] and not dec.last_info["mute"] and np.abs(y).max() > 0
    for _ in range(4):
        y = dec.decode_codewords(bad)
    assert dec.last_info["mute"] and not np.any(y)
    y = dec.decode(I.silence_frame())
    assert dec.last_info["silence"] and not np.any(y)
    y = dec.decode_codewords(good[6])
    assert not dec.last_info["repeat"]
    st = dec.stats()
    assert st["repeated"] == 5 and st["muted"] >= 1


def test_decoder_speed():
    enc = I.ImbeEncoder()
    frames = []
    for i in range(250):
        f0, voiced, amps = V.vowel_params(i * 0.02)
        frames.append(enc.encode(f0, voiced if i % 5 else False, amps))
    dec = I.ImbeDecoder(0)
    t0 = time.process_time()
    for f in frames:
        dec.decode(f)
    cpu = (time.process_time() - t0) / (len(frames) * 0.02)
    print(f"     IMBE decode: {cpu:.3f} CPU-s per s of speech")
    assert cpu < 0.15, cpu


# --------------------------------------------------------------------------
# voice channel
# --------------------------------------------------------------------------
def _run(x, fs, offset, threaded=False, chunk=65536, **kw):
    rx = V.P25VoiceReceiver(fs, offset, threaded=threaded, freq=851.5e6, **kw)
    for i in range(0, x.size, chunk):
        rx.process(x[i:i + chunk])
    rx.flush()
    out = (rx.take_audio(), rx.take_events(), rx.stats())
    rx.close()
    return out


def test_frame_layout():
    call = V.make_call(1001, 1234501, 2)
    assert [f.size for f in call] == [396, 864, 864, 72]
    ldu = call[1]
    assert np.array_equal(ldu[:24], V.p25.SYNC_DIBITS)
    assert np.all(ldu[35::36] == V.p25.STATUS_DIBIT) and ldu.size % 36 == 0
    assert V.parse_lc(V.lc_group_voice(1001, 1234501))["talkgroup"] == 1001
    lc = V.parse_lc(V.lc_group_voice(65535, 0xFFFFFF, encrypted=True, emergency=True))
    assert lc["source"] == 0xFFFFFF and lc["encrypted"] and lc["emergency"]
    assert V.parse_lc(V.lc_unit_to_unit(77, 88))["target"] == 77
    assert V.parse_lc(bytes([0x80]) + bytes(8))["protected"]


def test_voice_channel_end_to_end():
    """2 Msps, channel 300 kHz off centre, 1.2 kHz frequency error, 18 dB SNR."""
    fs = 2e6
    call = V.make_call(1001, 1234501, 6)
    x = V.voice_modulate(call, fs, 300e3 + 1200.0, snr_db=18, rng=RNG)
    audio, ev, st = _run(x, fs, 300e3)
    assert [e["type"] for e in ev][0] == "call_start" and ev[-1]["type"] == "call_end"
    end = ev[-1]
    assert (end["talkgroup"], end["source"], end["encrypted"], end["algid"]) == (1001, 1234501, False, 0x80)
    assert end["end_reason"] == "tdu" and end["nac"] == 0x293
    assert audio.dtype == np.float32 and audio.size == 6 * 9 * 160
    assert st["rs_failed"] == 0 and st["hdu_ok"] == 1 and st["duids"]["LDU1"] == 3
    # the audio is the same as decoding the frames directly
    ref, _ = _decode_frames([f for fr in call[1:-1] for f in [fr[V.p25.data_positions(840)][o:o + 72]
                                                               for o in V.IMBE_OFF]])
    seg, rseg = audio[1600:], ref[1600:]
    assert abs(_pitch(seg) - _pitch(rseg)) < 3 and 0.7 < seg.std() / rseg.std() < 1.4
    y48 = V.to_48k(audio)
    assert y48.size == audio.size * 6


def test_late_entry_and_clock_error():
    """No HDU (tuned in mid-call), symbol clock off by 150 ppm, 12 dB SNR, threaded."""
    fs = 2.4e6
    call = V.make_call(1002, 1234502, 4, hdu=False, k=1)
    x = V.voice_modulate(call, fs, -400e3 - 800.0, snr_db=12, baud_error=1.5e-4, rng=RNG, gap_s=0.05)
    audio, ev, st = _run(x, fs, -400e3, threaded=True)
    end = [e for e in ev if e["type"] == "call_end"][0]
    assert (end["talkgroup"], end["source"], end["encrypted"]) == (1002, 1234502, False)
    assert audio.size >= 3 * 9 * 160                   # LDU1 held until LDU2 said "clear", then released
    assert st["vocoder"]["muted"] == 0


def test_encrypted_gives_no_audio():
    fs = 2e6
    for hdu in (True, False):
        call = V.make_call(2001, 1234503, 4, encrypted=True, kid=0x1234, hdu=hdu)
        x = V.voice_modulate(call, fs, 250e3, snr_db=20, rng=RNG)
        audio, ev, st = _run(x, fs, 250e3)
        assert audio.size == 0
        end = ev[-1]
        assert end["type"] == "call_end" and end["encrypted"] is True and end["talkgroup"] == 2001
        assert end["algid"] == 0x84 and end["kid"] == 0x1234 and end["algorithm"] == "AES-256"
        assert end["audio_frames"] == 0 and st["vocoder"]["frames"] == 0          # vocoder never ran
        assert st["encrypted_calls"] == 1 and st["frames_withheld"] == 36
    # an ALGID other than 0x80 with the LC "encrypted" bit clear is still encrypted
    frames = [I.silence_frame()] * 9
    call = [V.build_ldu1(frames, V.lc_group_voice(5, 6)), V.build_ldu2(frames, V.es_bytes(0x81, 7)),
            V.build_ldu1(frames, V.lc_group_voice(5, 6)), V.build_tdu()]
    audio, ev, st = _run(V.voice_modulate(call, fs, 250e3, snr_db=25, rng=RNG), fs, 250e3)
    assert audio.size == 0 and ev[-1]["encrypted"] and ev[-1]["algorithm"] == "DES-OFB"


def test_two_calls_and_timeout():
    """Two voice channels in one IQ stream; the second call has no TDU and ends by timeout."""
    fs = 2e6
    a = V.voice_modulate(V.make_call(1001, 11, 4), fs, 200e3, snr_db=20, rng=RNG)
    b = V.voice_modulate(V.make_call(1003, 33, 2, tdu=False, k=3), fs, -300e3, snr_db=20, rng=RNG)
    n = max(a.size, b.size) + int(1.5 * fs)
    x = np.zeros(n, np.complex64)
    x[:a.size] += a
    x[:b.size] += b
    x += (0.01 * (RNG.normal(size=n) + 1j * RNG.normal(size=n))).astype(np.complex64)
    ra = V.P25VoiceReceiver(fs, 200e3, threaded=True)
    rb = V.P25VoiceReceiver(fs, -300e3, threaded=True)
    for i in range(0, n, 131072):
        ra.process(x[i:i + 131072])
        rb.process(x[i:i + 131072])
    ra.flush()
    rb.flush()
    ea, eb = ra.take_events(), rb.take_events()
    assert ea[-1]["talkgroup"] == 1001 and ea[-1]["end_reason"] == "tdu"
    assert eb[-1]["talkgroup"] == 1003 and eb[-1]["end_reason"] == "timeout"
    assert ra.take_audio().size == 4 * 9 * 160 and rb.take_audio_48k().size == 2 * 9 * 160 * 6
    ra.close()
    rb.close()


def test_cpu_per_second():
    """Whole voice receiver (channelizer, demod, framing, IMBE) under 0.25 CPU-s per s at 2 Msps."""
    fs = 2e6
    call = V.make_call(1001, 1234501, 10)
    x = V.voice_modulate(call, fs, 300e3, snr_db=15, rng=RNG)
    t0 = time.process_time()
    audio, ev, st = _run(x, fs, 300e3)
    cpu = (time.process_time() - t0) / (x.size / fs)
    print(f"     voice channel: {cpu:.3f} CPU-s per s of 2 Msps signal (receiver says {st['cpu_s_per_s']:.3f})")
    assert audio.size == 90 * 160 and cpu < 0.25, cpu


def test_simulator_hook():
    from hackrf_studio.sources import SimulatedSource
    fs = 2e6
    src = SimulatedSource(fs, 851.5e6 - 250e3)
    n = int(2.0 * fs)
    t = np.arange(n) / fs
    x = np.zeros(n, np.complex64)
    x = src._add_bursts(x, t, n, fs, "p25voice", 851.5e6, 1.5, 0.1, V.sim_burst, -30)
    x += (1e-3 * (RNG.normal(size=n) + 1j * RNG.normal(size=n))).astype(np.complex64)
    audio, ev, st = _run(x, fs, 250e3)
    ends = [e for e in ev if e["type"] == "call_end"]
    assert ends and all(e["talkgroup"] in (1001, 1002, 2001, 1003) for e in ends)
    assert st["frames"] >= 5


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
