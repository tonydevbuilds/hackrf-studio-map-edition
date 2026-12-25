"""Self-tests for the DMR, NXDN and TETRA control-channel receivers (no hardware needed).

    python -m pytest -q tests/test_trunk_digital.py      or      python tests/test_trunk_digital.py

Reference checks (independent of this project's own modulators):
* DMR: sync words are all +-3 symbols and BS voice = -BS data; Golay(20,8) minimum distance >= 7
  and 3 errors corrected; every single-bit syndrome of Hamming(15,11)/(13,9) is distinct; the
  RS(12,9) generator is (x+a)(x+a^2)(x+a^3) over GF(256)/0x11D; CRC-CCITT check value.
* TETRA: RM(30,14) minimum distance 8; the scrambler sequence is not periodic over a block;
  interleavers are permutations.
* Viterbi corrects scattered errors at the NXDN and TETRA rates.
Then modulate -> decode round trips at 2 Msps (frequency error, noise, clock error, threaded,
odd chunk sizes), FEC repairing a noisy channel, parsing, detect() telling DMR / NXDN / TETRA /
P25 / noise apart, CPU per second, P25 TrunkTracker compatibility, the simulator hook.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import dmr as D  # noqa: E402
from hackrf_studio.decoders import nxdn as N  # noqa: E402
from hackrf_studio.decoders import p25 as P  # noqa: E402
from hackrf_studio.decoders import tetra as T  # noqa: E402

RNG = np.random.default_rng(20261222)
FS = 2e6


def _run(cls, x, fs, offset, chunk=None, threaded=False, **cfg):
    rx = cls(fs, [dict({"freq": 450.1e6, "freq_offset": offset, "label": "cc"}, **cfg)], threaded=threaded)
    chunk = chunk or 40960
    for i in range(0, x.size, chunk):
        rx.process(x[i:i + chunk])
    rx.flush()
    msgs = rx.take_messages()
    st = rx.stats()
    rx.close()
    return msgs, st


def _kinds(msgs):
    return [m["kind"] for m in msgs]


# ==========================================================================
# coding
# ==========================================================================
def test_dmr_sync_and_golay():
    assert set(D.BS_DATA_SYMS.tolist()) == {3.0, -3.0}
    assert np.array_equal(D.DIBIT_TO_SYM[D.BS_VOICE_DIBITS], -D.BS_DATA_SYMS)
    w = np.bitwise_count(D.GOLAY_20_8[1:])
    assert int(w.min()) >= 7
    for v in (0x00, 0x13, 0x39, 0xFF, 0xA5):
        cw = D.golay2087_encode(v)
        assert cw >> 12 == v                       # systematic
        for nerr in (1, 2, 3):
            e = 0
            for b in RNG.choice(20, nerr, replace=False):
                e |= 1 << int(b)
            assert D.golay2087_decode(cw ^ e) == (v, nerr)


def test_dmr_hamming_bptc():
    for H in (D.H15, D.H13):
        cols = {D.bits_to_int(H[:, j]) for j in range(H.shape[1])}
        assert len(cols) == H.shape[1] and 0 not in cols
    assert sorted(D.BPTC_INTERLEAVE.tolist()) == list(range(196))
    data = RNG.integers(0, 2, 96).astype(np.uint8)
    tx = D.bptc_encode(data)
    raw, fixed, n, clean = D.bptc_decode(tx)
    assert np.array_equal(raw, data) and np.array_equal(fixed, data) and n == 0 and clean
    # any single error, and one error in each of several rows
    for i in range(0, 196, 7):
        rx = tx.copy()
        rx[i] ^= 1
        assert np.array_equal(D.bptc_decode(rx)[1], data), i
    rx = tx.copy()
    for r in range(9):                             # deinterleaved bit k is sent at BPTC_INTERLEAVE[k]
        rx[D.BPTC_INTERLEAVE[1 + 15 * r + (r * 4) % 15]] ^= 1
    assert np.array_equal(D.bptc_decode(rx)[1], data)


def test_dmr_rs_crc_tact():
    g = [1]                                        # (x+a)(x+a^2)(x+a^3), a = 2, coefficients high -> low
    for k in (1, 2, 3):
        ng = g + [0]
        for i, c in enumerate(g):
            ng[i + 1] ^= D.gf_mul(c, 1 << k)
        g = ng
    assert tuple(g[1:]) == D.RS129_GEN
    lc = D.encode_lc(1234, 5678)
    blk = D.lc_block(lc)
    assert D.check_block(D.DT_VLC, blk) and not D.check_block(D.DT_TLC, blk)
    assert D.check_block(D.DT_TLC, D.lc_block(lc, terminator=True))
    assert D.crc_ccitt(b"123456789") == 0xCE3C
    c = D.csbk_aloha(D.syscode_encode(1, 37, 4))
    assert D.check_block(D.DT_CSBK, c) and not D.check_block(D.DT_DATA_HDR, c)
    for v in range(16):
        bits = D.tact_encode(v >> 3, (v >> 2) & 1, v & 3)
        assert D.tact_decode(bits)[:3] == (v >> 3, (v >> 2) & 1, v & 3)
        for i in range(7):
            e = bits.copy()
            e[i] ^= 1
            assert D.tact_decode(e) == (v >> 3, (v >> 2) & 1, v & 3, 1)


def test_viterbi_corrects():
    for code, n_in in ((N.CONV, 171), (T.CONV, 284)):
        u = np.concatenate([RNG.integers(0, 2, n_in), np.zeros(4, np.int64)]).astype(np.uint8)
        c = code.encode(u)
        soft = (c * 2.0 - 1.0)
        assert np.array_equal(code.decode(soft), u)
        s = soft.copy()
        idx = np.arange(5, s.size, 37)
        s[idx] = -s[idx]                             # scattered hard errors
        assert np.array_equal(code.decode(s), u)
        assert code.errors(s, u) == idx.size
        assert np.array_equal(code.decode(soft + RNG.normal(0, 0.7, soft.size)), u)


def test_nxdn_coding():
    msg = N.msg_vcall_assgn(301, 5001, 21)
    tx = N.cac_encode(msg, ran=9)
    assert tx.size == 300
    sr, out, ok, nfix = N.cac_decode(tx * 2.0 - 1.0)
    assert ok and out == msg and sr & 0x3F == 9 and nfix == 0
    s = tx * 2.0 - 1.0
    s[[3, 50, 97, 140, 201, 260]] *= -1
    sr, out, ok, nfix = N.cac_decode(s)
    assert ok and out == msg and nfix == 6
    f = N.facch1_encode(N.msg_vcall(301, 5001, cipher=3))
    m, ok, _ = N.facch1_decode(f * 2.0 - 1.0)
    assert ok and N.parse_message(m)["cipher_type"] == "AES"
    assert sorted(N.CAC_PERM.tolist()) == list(range(300)) and sorted(N.FACCH1_PERM.tolist()) == list(range(144))
    for v in range(128):
        li = N.lich_encode(v >> 5, (v >> 3) & 3, (v >> 1) & 3, bool(v & 1))
        d = N.lich_decode(li)
        assert d == {"rf": v >> 5, "fct": (v >> 3) & 3, "option": (v >> 1) & 3, "outbound": bool(v & 1)}
        assert N.lich_decode(li ^ 0x80) is None


def test_tetra_coding():
    assert int(np.bitwise_count(T.RM_TABLE[1:]).min()) == 8
    for v in (0, 0x1234, 0x3FFF, 0x0A5A):
        cw = T.rm3014_encode(v)
        assert T.rm3014_decode(cw) == (v, 0)
        e = cw.copy()
        e[[2, 17, 29]] ^= 1
        assert T.rm3014_decode(e) == (v, 3)
    for kind, (k1, K, a) in T.BLOCKS.items():
        assert sorted(T.interleave(np.arange(K), K, a).tolist()) == list(range(K))
        b = RNG.integers(0, 2, k1).astype(np.uint8)
        init = T.scramble_init(234, 14, 7)
        tx = T.encode_block(b, kind, init)
        assert tx.size == K
        soft = tx * 2.0 - 1.0
        out, ok, n = T.decode_block(soft, kind, init)
        assert ok and np.array_equal(out, b) and n == 0
        soft[np.arange(3, K, 29)] *= -1
        out, ok, n = T.decode_block(soft, kind, init)
        assert ok and np.array_equal(out, b) and n == np.arange(3, K, 29).size, kind
        # the wrong colour code scrambles it beyond repair
        assert not T.decode_block(tx * 2.0 - 1.0, kind, T.scramble_init(234, 14, 8))[1]
    s = T.scramble_seq(T.scramble_init(234, 14, 7), 432)
    assert 150 < int(s.sum()) < 280
    assert len(T.Y_TRAIN) == 38 and len(T.N_TRAIN) == len(T.P_TRAIN) == len(T.Q_TRAIN) == 22


# ==========================================================================
# parsing
# ==========================================================================
def test_dmr_parse():
    sc = D.syscode_encode(1, 37, 4)
    a = D.parse_csbk(D.csbk_aloha(sc, ms_address=77))
    assert (a["kind"], a["system_id"], a["site"], a["model"], a["ms_address"]) == ("net_status", 37, 4, "Small", 77)
    for model, net, site in ((0, 300, 5), (2, 9, 200), (3, 3, 1000)):
        d = D.syscode_decode(D.syscode_encode(model, net, site))
        assert (d["net"], d["site_id"]) == (net, site)
    g = D.parse_csbk(D.csbk_grant(0xABCDE, 0x123456, 0x7FF, slot=2, emergency=True))
    assert (g["kind"], g["talkgroup"], g["source"], g["channel"], g["voice_slot"], g["emergency"]) == \
        ("grant", 0xABCDE, 0x123456, 0x7FF, 2, True)
    p = D.parse_csbk(D.csbk_grant(55, 66, 3, opcode=0x30))
    assert p["kind"] == "other" and p["call_type"] == "private" and p["target"] == 55
    c = D.parse_csbk(D.csbk_capplus_status(2, {1: 10, 4: 20}))
    assert c["rest_channel"] == 2 and c["active"] == {1: 10, 4: 20}
    k = D.parse_csbk(D.csbk_conplus_grant(4001, 7001, 9, slot=2))
    assert (k["kind"], k["talkgroup"], k["source"], k["channel"], k["voice_slot"]) == ("grant", 4001, 7001, 9, 2)
    j = D.parse_csbk(D.csbk_bcast_adjacent(D.syscode_encode(1, 37, 5), 40))
    assert (j["kind"], j["site"], j["channel"]) == ("adjacent", 5, 40)
    lc = D.parse_lc(D.encode_lc(1001, 2002, privacy=True, emergency=True))
    assert (lc["talkgroup"], lc["source"], lc["encrypted"], lc["emergency"]) == (1001, 2002, True, True)
    assert D.parse_lc(D.encode_lc(5, 6, flco=3))["call_type"] == "private"
    assert D.parse_csbk(D.encode_csbk(0x31, 0x1234, protected=True))["kind"] == "other"


def test_nxdn_parse():
    v = N.parse_message(N.msg_vcall_assgn(301, 5001, 777))
    assert (v["kind"], v["talkgroup"], v["source"], v["channel"]) == ("grant", 301, 5001, 777)
    assert N.parse_message(N.msg_vcall_assgn(301, 5001, 7, call_type=4))["kind"] == "other"
    s = N.parse_message(N.msg_site_info(2, 0x1ABCD, 17))
    assert (s["kind"], s["system_id"], s["site"], s["category"]) == ("rfss_status", 0x1ABCD, 17, "local")
    a = N.parse_message(N.msg_adj_site([(0, 5, 6, 100)]))
    assert a["sites"][0]["site"] == 6 and a["sites"][0]["channel"] == 100
    r = N.parse_message(N.msg_grp_reg(5555, 303))
    assert (r["kind"], r["unit"], r["talkgroup"]) == ("affiliation", 5555, 303)
    c = N.parse_message(N.msg_vcall(301, 5001, cipher=2, key_id=5))
    assert c["encrypted"] and c["cipher_type"] == "DES" and c["key_id"] == 5
    assert N.parse_message(N.msg_vcall(301, 5001))["encrypted"] is False


def test_tetra_parse():
    cell = T.SIM_CELL
    s = T.parse_sync(T.sync_pdu(cell, 3, 18, 42))
    assert (s["mcc"], s["mnc"], s["color_code"], s["timeslot"], s["frame"], s["multiframe"]) == (234, 14, 7, 3, 18, 42)
    si = T.parse_sysinfo(T.sysinfo_pdu(cell))
    assert si["area"] == 1201 and abs(si["main_carrier_freq"] - 430.85e6) < 1
    pdus = T.parse_mac_block(T.mac_resource(9001, T.d_setup(5, 2001001, encrypted=True),
                                            chan_alloc=T.chan_alloc_bits(1240, 0b0010)), "sch_f")
    assert len(pdus) == 1
    p = pdus[0]
    assert (p["pdu"], p["ssi"], p["calling_ssi"], p["e2e_encrypted"], p["chan_alloc"]["carrier"]) == \
        ("D-SETUP", 9001, 2001001, True, 1240)
    e = T.parse_mac_block(T.mac_resource(9001, T.d_setup(5, 2001001), enc_mode=2), "sch_f")
    assert e == [{"pdu": "encrypted", "encryption_mode": 2}]
    h = T.parse_mac_block(T.mac_resource(9001, T.d_release(5), block_bits=124), "sch_hd")
    assert h[0]["pdu"] == "D-RELEASE" and h[0]["call_id"] == 5


# ==========================================================================
# modulate -> receive
# ==========================================================================
def test_dmr_round_trip():
    items = D.example_items(0) * 2
    want = ["net_status", "grant", "grant", "adjacent", "rfss_status", "grant_update", "grant_update", "call_end",
            "grant", "grant"] * 2
    cases = [dict(off=250e3, err=0.0, snr=20, baud=0.0), dict(off=-330e3, err=2500.0, snr=18, baud=2e-4),
             dict(off=410e3, err=-3000.0, snr=20, baud=-2e-4)]
    for c in cases:
        x = D.dmr_modulate(items, FS, c["off"] + c["err"], snr_db=c["snr"], baud_error=c["baud"], cc=3, rng=RNG)
        msgs, st = _run(D.DMRReceiver, x, FS, c["off"])
        assert _kinds(msgs) == want, (c, _kinds(msgs))
        assert st["crc_errors"] == 0 and st["locked"] and st["channels"][0]["color_code"] == 3
        assert all(m["protocol"] == "dmr" and m["color_code"] == 3 for m in msgs)
    g = [m for m in msgs if m["kind"] == "grant" and m.get("opcode") == 0x31][0]
    assert (g["talkgroup"], g["source"], g["channel"], g["voice_slot"], g["slot"]) == (101, 3100001, 12, 2, 1)
    v = [m for m in msgs if m.get("flco") == 0][0]
    assert v["slot"] == 2 and v["talkgroup"] == 101 and v["encrypted"] is False and v["voice_freq"] == 450.1e6
    a = msgs[0]
    assert a["system_id"] == 37 and a["site"] == 4 and a["freq"] == 450.1e6 and a["label"] == "cc"
    assert st["channels"][0]["voice_bursts"] >= 2
    # encrypted call (privacy bit) and a privacy header; an inverted spectrum
    items = [{"slot": 2, "type": "pi", "payload": D.pi_header()},
             {"slot": 2, "type": "vlc", "payload": D.encode_lc(201, 77, privacy=True)}] + D.example_items(1)
    x = np.conj(D.dmr_modulate(items, FS, -200e3, snr_db=20, rng=RNG))
    msgs, st = _run(D.DMRReceiver, x, FS, 200e3, channel_map={13: 451.0125e6})
    assert msgs[0]["encrypted"] and msgs[1]["encrypted"] and msgs[1]["talkgroup"] == 201, msgs[:2]
    assert st["channels"][0]["polarity"] == -1 and len(msgs) >= 11
    assert any(m.get("voice_freq") == 451.0125e6 for m in msgs if m["kind"] == "grant")


def test_nxdn_round_trip():
    items = N.example_items(0) + [{"type": "facch", "msg": N.msg_vcall(301, 5001, cipher=3)},
                                  {"type": "facch", "msg": N.msg_tx_rel(301, 5001)}]
    want = ["rfss_status", "grant", "net_status", "adjacent", "adjacent", "affiliation", "grant", "grant", "call_end"]
    for mode, off, err, snr in (("nxdn96", 300e3, 1500.0, 15), ("nxdn48", -420e3, -800.0, 14),
                                ("nxdn96", -250e3, -2500.0, 18)):
        x = N.nxdn_modulate(items, FS, off + err, mode=mode, ran=9, snr_db=snr, baud_error=1e-4, rng=RNG)
        msgs, st = _run(N.NXDNReceiver, x, FS, off)
        assert _kinds(msgs) == want, (mode, _kinds(msgs), st)
        assert len(st["channels"]) == 1 and st["channels"][0]["mode"] == mode and st["channels"][0]["ran"] == 9
        assert all(m["mode"] == mode and m["protocol"] == "nxdn" for m in msgs)
    g = msgs[1]
    assert (g["talkgroup"], g["source"], g["channel"], g["ran"], g["encrypted"]) == (301, 5001, 21, 9, None)
    assert msgs[0]["system_id"] == N.SIM_SYSTEM["system_id"] and msgs[0]["site"] == 3
    v = msgs[7]
    assert v["encrypted"] and v["cipher_type"] == "AES" and v["voice_freq"] == 450.1e6
    # a LICH whose parity rule differs on air: clean frames still decode (the CRC decides)
    fr = [N.build_frame(m, 9, RNG) for m in [N.msg_idle()] * 2 + N.example_items(0)[:2] + [N.msg_idle()] * 2]
    for f in fr:
        f[17] ^= 2                                   # the LICH parity bit (last LICH symbol)
    x = D.fsk4_modulate(np.concatenate(fr), 4800.0, 800.0, FS, 200e3, snr_db=25, rng=RNG)
    msgs, st = _run(N.NXDNReceiver, x, FS, 200e3, mode="nxdn96")
    assert _kinds(msgs) == ["rfss_status", "grant"] and st["channels"][0]["lich_errors"] >= 4, (msgs, st)
    # a fixed mode and the threaded worker with odd chunks
    x = N.nxdn_modulate(N.example_items(2) * 2, FS, 150e3, mode="nxdn48", snr_db=20, rng=RNG)
    msgs, st = _run(N.NXDNReceiver, x, FS, 150e3, chunk=12345, threaded=True, mode="nxdn48")
    assert len(msgs) == 14 and st["dropped_blocks"] == 0, (len(msgs), st)


def test_tetra_round_trip():
    mcch = T.example_mcch(0) + T.example_mcch(1)
    for off, err, snr, baud in ((300e3, 1800.0, 18, 0.0), (-380e3, -2500.0, 16, 1e-4), (220e3, 0.0, 25, -1e-4)):
        x = T.tetra_modulate(T.SIM_CELL, mcch, FS, off + err, n_frames=12, snr_db=snr, baud_error=baud, rng=RNG)
        msgs, st = _run(T.TETRAReceiver, x, FS, off)
        calls = [m for m in msgs if m["kind"] in ("grant", "grant_update", "call_end")]
        assert _kinds(calls) == ["grant", "grant_update", "grant_update", "call_end"] * 2, (off, _kinds(msgs))
        ch = st["channels"][0]
        assert (ch["mcc"], ch["mnc"], ch["color_code"], ch["area"]) == (234, 14, 7, 1201)
        assert abs(ch["freq_error_hz"] - err) < 600 and ch["skipped_traffic"] > 0
    g = calls[0]
    assert (g["talkgroup"], g["source"], g["channel"], g["voice_slot"], g["encrypted"]) == (9001, 2001001, 1237, 2, False)
    assert abs(g["voice_freq"] - (400e6 + 1237 * 25e3)) < 1 and g["timeslot"] == 1
    assert calls[4]["encrypted"] is True and calls[6]["source"] == 2001009
    assert {"net_status", "rfss_status"} <= set(_kinds(msgs))
    # an air-interface encrypted cell: reported once, nothing else read
    enc = [T.mac_resource(9001, T.d_setup(7, 2001001), enc_mode=1)] * 4
    x = T.tetra_modulate(T.SIM_CELL, enc, FS, 200e3, n_frames=8, snr_db=20, rng=RNG)
    msgs, st = _run(T.TETRAReceiver, x, FS, 200e3)
    e = [m for m in msgs if m.get("cell_encrypted")]
    assert len(e) == 1 and e[0]["encrypted"] and e[0].get("talkgroup") is None
    assert not any(m["kind"] == "grant" for m in msgs) and st["channels"][0]["encrypted_pdus"] == 4
    # known cell parameters let it decode before a BSCH (no SDB in these frames)
    x = T.tetra_modulate(T.SIM_CELL, mcch[:4], FS, 200e3, n_frames=6, fn0=1, snr_db=20, rng=RNG)
    msgs, _ = _run(T.TETRAReceiver, x, FS, 200e3, mcc=234, mnc=14, color_code=7)
    assert sum(m["kind"] == "grant" for m in msgs) == 1
    msgs, _ = _run(T.TETRAReceiver, x, FS, 200e3)
    assert msgs == []


def test_fec_repairs_noise():
    """At 8 dB SNR (in the channel bandwidth) most messages still pass, repaired by the FEC, and
    every message that passes is exactly what was sent."""
    rng = np.random.default_rng(5)
    x = D.dmr_modulate(D.example_items(1) * 3, FS, 200e3, snr_db=8, rng=rng)
    msgs, st = _run(D.DMRReceiver, x, FS, 200e3)
    assert len(msgs) >= 20 and st["corrected"] > 0, (len(msgs), st)
    sent = {bytes(it["payload"]).hex() for it in D.example_items(1) if it["type"] == "csbk"}
    assert all(m["raw"] in sent for m in msgs if m["data_type"] == "CSBK")
    x = N.nxdn_modulate(N.example_items(1) * 3, FS, 200e3, mode="nxdn96", snr_db=8, rng=rng)
    msgs, st = _run(N.NXDNReceiver, x, FS, 200e3)
    assert len(msgs) >= 14 and st["corrected"] > 0, (len(msgs), st)
    sent = {bytes(m).hex() for m in N.example_items(1)}
    assert all(m["raw"] in sent for m in msgs)
    x = T.tetra_modulate(T.SIM_CELL, T.example_mcch(2) * 2, FS, 200e3, n_frames=10, snr_db=8, rng=rng)
    msgs, st = _run(T.TETRAReceiver, x, FS, 200e3)
    assert sum(m["kind"] == "grant" for m in msgs) >= 1 and st["corrected"] > 0, (_kinds(msgs), st)


def test_noise_only():
    rng = np.random.default_rng(9)
    noise = (0.05 * (rng.normal(size=int(2 * FS)) + 1j * rng.normal(size=int(2 * FS)))).astype(np.complex64)
    for cls in (D.DMRReceiver, N.NXDNReceiver, T.TETRAReceiver):
        msgs, st = _run(cls, noise, FS, 200e3)
        assert msgs == [] and not st["locked"], (cls, st)


def test_two_channels_and_gap():
    a = D.dmr_modulate(D.example_items(0), FS, -400e3, cc=1, rng=RNG)
    b = D.dmr_modulate(D.example_items(2), FS, 350e3, cc=2, rng=RNG)
    n = min(a.size, b.size)
    x = a[:n] * 0.7 + b[:n] * 0.7
    rx = D.DMRReceiver(FS, [{"freq": 1.0, "freq_offset": -400e3}, {"freq": 2.0, "freq_offset": 350e3}], threaded=False)
    rx.process(x[:n // 2])
    rx.gap()
    rx.process(x[n // 2:])
    rx.flush()
    by = {}
    for m in rx.take_messages():
        by.setdefault(m["freq"], set()).add(m["color_code"])
    assert by == {1.0: {1}, 2.0: {2}}, by
    rx.close()
    rx.process(x)
    assert rx.take_messages() == []


# ==========================================================================
# detect(), CPU, tracker, simulator, tuning
# ==========================================================================
def _signals():
    rng = np.random.default_rng(11)
    n = int(1.05 * FS)

    def fit(x):
        x = np.resize(x, n) if x.size < n else x[:n]
        return x + (0.02 * (rng.normal(size=n) + 1j * rng.normal(size=n))).astype(np.complex64)
    off = 250e3
    return off, {
        "dmr": fit(D.dmr_modulate(D.example_items(0) * 4, FS, off + 900, snr_db=18, rng=rng)),
        "nxdn96": fit(N.nxdn_modulate(N.example_items(0) * 4, FS, off - 700, mode="nxdn96", snr_db=18, rng=rng)),
        "nxdn48": fit(N.nxdn_modulate(N.example_items(0) * 2, FS, off + 300, mode="nxdn48", snr_db=18, rng=rng)),
        "tetra": fit(T.tetra_modulate(T.SIM_CELL, T.example_mcch(0), FS, off + 1200, n_frames=18, snr_db=18,
                                      rng=rng)),
        "p25": fit(P.p25_modulate(P.example_frames(0) * 6, FS, off, snr_db=18, rng=rng)),
        "noise": fit(np.zeros(n, np.complex64)),
    }


def test_detect_discriminates():
    off, sigs = _signals()
    dets = {"dmr": D.detect, "nxdn": N.detect, "tetra": T.detect}
    own = {"dmr": "dmr", "nxdn96": "nxdn", "nxdn48": "nxdn", "tetra": "tetra"}
    table = {}
    t0 = time.process_time()
    for sname, x in sigs.items():
        for dname, fn in dets.items():
            table[(sname, dname)] = fn(x, FS, off)
    per = (time.process_time() - t0) / (len(sigs) * len(dets))
    print("     detect() scores:", {f"{s}/{d}": round(v, 2) for (s, d), v in table.items()},
          f"({per * 1e3:.0f} ms each)")
    for (s, d), v in table.items():
        if own.get(s) == d:
            assert v >= 0.7, (s, d, v)
        else:
            assert v <= 0.15, (s, d, v)
    assert per < 0.5


def test_cpu_budget():
    """CPU per second of 2 Msps signal (a busy, continuous control channel)."""
    rng = np.random.default_rng(3)
    cases = [("DMR", D.DMRReceiver, D.dmr_modulate(sum((D.example_items(k) for k in range(4)), []) * 2, FS, 300e3,
                                                    snr_db=15, rng=rng), {}),
             ("NXDN96 (auto)", N.NXDNReceiver, N.nxdn_modulate(N.example_items(0) * 8, FS, 300e3, snr_db=15,
                                                                rng=rng), {}),
             ("TETRA", T.TETRAReceiver, T.tetra_modulate(T.SIM_CELL, T.example_mcch(0) * 6, FS, 300e3, n_frames=36,
                                                         snr_db=15, rng=rng), {})]
    for name, cls, x, cfg in cases:
        t0 = time.process_time()
        msgs, st = _run(cls, x, FS, 300e3, **cfg)
        cpu = (time.process_time() - t0) / (x.size / FS)
        print(f"     {name}: CPU {cpu:.3f} s per s of signal ({x.size / FS:.1f} s), {len(msgs)} messages, "
              f"receiver says {st['cpu_s_per_s']:.3f}")
        assert len(msgs) >= 20 and cpu < 0.25, (name, cpu, len(msgs))


def test_p25_tracker_accepts_messages():
    msgs = []
    for cls, x, off in ((D.DMRReceiver, D.dmr_modulate(D.example_items(0), FS, 200e3, rng=RNG), 200e3),
                        (N.NXDNReceiver, N.nxdn_modulate(N.example_items(0), FS, 200e3, rng=RNG), 200e3),
                        (T.TETRAReceiver, T.tetra_modulate(T.SIM_CELL, T.example_mcch(0), FS, 200e3, rng=RNG), 200e3)):
        msgs += _run(cls, x, FS, off)[0]
    tr = P.MultiTrunkTracker()
    for m in msgs:
        tr.handle(m)
    snap = tr.snapshot()
    tgs = {g["talkgroup"] for g in snap["talkgroups"]}
    assert {101, 301, 9001} <= tgs, tgs
    for m in msgs:
        assert {"time", "freq", "label", "kind", "protocol"} <= set(m)


def test_simulator_hook():
    from hackrf_studio.sources import SimulatedSource
    for mod, cls in ((D, D.DMRReceiver), (N, N.NXDNReceiver), (T, T.TETRAReceiver)):
        src = SimulatedSource(FS, 451.0e6 - 250e3)
        n = int(1.4 * FS)
        t = np.arange(n) / FS
        x = np.zeros(n, np.complex64)
        x = src._add_bursts(x, t, n, FS, mod.__name__, 451.0e6, 1.0, 0.1, mod.sim_burst, -30)
        x += (1e-3 * (RNG.normal(size=n) + 1j * RNG.normal(size=n))).astype(np.complex64)
        msgs, _ = _run(cls, x, FS, 250e3)
        assert len(msgs) >= 5 and "grant" in _kinds(msgs), (mod.__name__, _kinds(msgs))


def test_plan_tuning():
    for mod in (D, N, T):
        c, fs, ch = mod.plan_tuning([451.0125e6, 453.5e6])
        assert fs == 4e6 and all(abs(x["freq_offset"]) >= 150e3 for x in ch) and ch[0]["label"]


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
