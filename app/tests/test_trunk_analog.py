"""Self-tests for the SmartNet, EDACS, LTR and MPT 1327 control-channel receivers
(no hardware needed).

    python -m pytest -q tests/test_trunk_analog.py      or      python tests/test_trunk_analog.py

Coding checks (error correction, CRC/BCH, field packing), then modulate -> decode
round trips at 2 Msps with frequency error, clock error, noise and inverted
data, several channels in one receiver, threaded mode, detect() telling the four
protocols, P25 and noise apart, the P25 tracker accepting the messages, and CPU
per second of signal.  The formats are written from memory of public
descriptions (see each module's docstring for what is unverified), so these
tests prove self-consistency, not over-the-air compatibility.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import edacs as E  # noqa: E402
from hackrf_studio.decoders import ltr as L  # noqa: E402
from hackrf_studio.decoders import mpt1327 as M  # noqa: E402
from hackrf_studio.decoders import p25 as P  # noqa: E402
from hackrf_studio.decoders import smartnet as S  # noqa: E402
from hackrf_studio.decoders import trunk_fsk as T  # noqa: E402

RNG = np.random.default_rng(20261222)
FS = 2e6
COMMON_KEYS = {"time", "freq", "label", "kind", "talkgroup", "source", "channel", "voice_freq", "encrypted",
               "emergency", "protocol"}


def _run(cls, x, offset, threaded=False, chunk=1 << 16, freq=851e6, **kw):
    rx = cls(FS, [{"freq": freq, "freq_offset": offset, "label": "cc"}], threaded=threaded, **kw)
    for i in range(0, x.size, chunk):
        rx.process(x[i:i + chunk])
    rx.flush()
    msgs = rx.take_messages()
    st = rx.stats()
    rx.close()
    return msgs, st


def _kinds(msgs):
    return [m["kind"] for m in msgs]


# --------------------------------------------------------------------------
# shared coding
# --------------------------------------------------------------------------
def test_cyclic_code():
    c = T.CyclicCode(0b10001001, 24, t=1)
    for info in (0, 1, 0xABCDEF, 0xFFFFFF):
        w = c.encode(info)
        assert c.decode(w) == (info, 0)
        for b in range(c.n):
            assert c.decode(w ^ (1 << b)) == (info, 1)
    assert T.poly_mul(0b11, 0b11) == 0b101
    assert T.int_of(T.bits_of(0x1234, 16)) == 0x1234


# --------------------------------------------------------------------------
# SmartNet
# --------------------------------------------------------------------------
def test_smartnet_coding():
    assert sorted(S.INTERLEAVE.tolist()) == list(range(76))
    d = S.osw_data_bits(0x1234, 1, 0x0A0)
    assert d.size == 38 and S.crc10(d[:27]) == T.int_of(d[27:37])
    for i in range(27):                                 # CRC catches every single-bit error
        e = d[:27].copy()
        e[i] ^= 1
        assert S.crc10(e) != T.int_of(d[27:37])
    b = S.osw_bits(0x1234, 1, 0x0A0)
    assert b.size == 84 and T.int_of(b[:8]) == 0xAC
    soft = b[8:].astype(float) * 2 - 1
    assert S.decode_osw(soft) == ((0x1234, 1, 0x0A0), 0)
    # any single bit error, and errors spread through the frame, are corrected
    for i in range(76):
        s = soft.copy()
        s[i] = -s[i]
        assert S.decode_osw(s) == ((0x1234, 1, 0x0A0), 1), i
    for trial in range(20):
        s = soft.copy()
        idx = RNG.choice(76, 3, replace=False)
        nat = np.sort(S.INTERLEAVE[idx])
        if np.min(np.diff(nat)) < 8:
            continue
        s[idx] = -s[idx]
        assert S.decode_osw(s)[0] == (0x1234, 1, 0x0A0), trial
    # a corrupted burst is rejected, not misread
    s = soft.copy()
    s[10:30] = -s[10:30]
    assert S.decode_osw(s)[0] is None


def test_smartnet_parse_and_bandplans():
    assert S.channel_freq(0, "800_standard") == 851.0125e6
    assert S.channel_freq(0x2CF, "800_standard") == 851.0125e6 + 25e3 * 0x2CF
    assert S.channel_freq(0, "800_splinter") == 851.0e6
    assert S.channel_freq(0x1DE, "900") == 935.0125e6 + 12.5e3 * 0x1DE
    vhf = {"base": 152.0075e6, "spacing": 7.5e3, "offset": 0x17C, "high": 0x1FF}
    assert S.channel_freq(0x17C + 4, vhf) == 152.0075e6 + 30e3
    assert S.channel_freq(0x10, vhf) is None
    msgs, hold = S.parse_osws(None, (4101, 1, S.CMD_DUAL_DIGITAL))
    assert msgs == [] and hold
    g, _ = S.parse_osws((4101, 1, S.CMD_DUAL_DIGITAL), (3056 | 8 | 2, 1, 0x0F0))
    g = g[0]
    assert (g["kind"], g["talkgroup"], g["source"], g["channel"]) == ("grant", 3056, 4101, 0x0F0)
    assert g["encrypted"] and g["emergency"] and g["digital"] and not g["analog"]
    assert g["voice_freq"] == 851.0125e6 + 25e3 * 0x0F0 and g["protocol"] == "smartnet"
    g, _ = S.parse_osws((4101, 1, S.CMD_DUAL_ANALOG), (2096 | 3, 1, 0x0A0))
    assert g[0]["analog"] and g[0]["patch"] and not g[0]["encrypted"] and g[0]["talkgroup_str"] == "2096"
    u, _ = S.parse_osws(None, (2096, 1, 0x0A0), "900")
    assert u[0]["kind"] == "grant_update" and u[0]["voice_freq"] == 935.0125e6 + 12.5e3 * 0x0A0
    # VHF/UHF plan: the same command is a channel there
    g, _ = S.parse_osws((77, 1, S.CMD_DUAL_ANALOG), (2096, 1, 0x17C + 4), vhf)
    assert g[0]["kind"] == "grant" and g[0]["voice_freq"] == 152.0075e6 + 30e3
    out = []
    pre = None
    for w in (S.osw_system_id(0x2B1C) + S.osw_site(0x2B1C, 3, 0x1F2) + S.osw_adjacent(0x2B1C, 4, 0x1F6)
              + S.osw_affiliation(4199, 2096) + S.osw_patch(2160, 2096) + S.osw_idle()):
        m, hold = S.parse_osws(pre, w)
        pre = w if hold else None
        out += m
    assert _kinds(out) == ["net_status", "rfss_status", "adjacent", "affiliation", "other"]
    assert out[0]["system_id"] == 0x2B1C and out[1]["site"] == 3 and out[1]["channel"] == 0x1F2
    assert out[2]["site"] == 4 and out[3]["unit"] == 4199 and out[3]["talkgroup"] == 2096
    assert out[4]["subkind"] == "patch" and out[4]["patch_group"] == 2160


def test_smartnet_round_trip():
    ws = S.example_osws(2) * 3
    want = []
    pre = None
    for w in ws:
        m, hold = S.parse_osws(pre, w)
        pre = w if hold else None
        want += [(x["kind"], x.get("talkgroup"), x.get("channel")) for x in m]
    for off, snr, inv, be in ((0.0, None, False, 0.0), (151.2e3, 18, False, 2e-4), (-200.9e3, 14, True, -2e-4),
                              (420e3 + 2500, 12, False, 1e-4)):
        x = S.smartnet_modulate(ws, FS, off, snr_db=snr, rng=RNG, invert=inv, baud_error=be)
        msgs, st = _run(S.SmartNetReceiver, x, off - (2500 if off > 400e3 else 0))
        got = [(m["kind"], m.get("talkgroup"), m.get("channel")) for m in msgs]
        assert got == want, (off, snr, len(got), len(want))
        assert all(COMMON_KEYS <= set(m) for m in msgs)
    enc = [m for m in msgs if m["kind"] == "grant" and m["encrypted"]]
    assert enc and enc[0]["talkgroup"] == 3056 and not enc[0]["analog"]


# --------------------------------------------------------------------------
# EDACS
# --------------------------------------------------------------------------
def test_edacs_coding():
    for v in (0, 0x123456, 0xFFFFFFF, 0xEE12345):
        w = E.BCH.encode(v)
        for _ in range(30):
            e = 0
            for b in RNG.choice(40, int(RNG.integers(0, 3)), replace=False):
                e |= 1 << int(b)
            assert E.BCH.decode(w ^ e) == (v, bin(e).count("1"))
    m1, m2 = E.msg_group_voice(E.afs_value("02-123"), 1201, 3)
    fb = E.frame_bits(m1, m2)
    assert fb.size == 288 and T.int_of(fb[:48]) == E.SYNC
    soft = fb.astype(float) * 2 - 1
    # one whole copy wiped out plus a bit error in another: majority + BCH still recover it
    soft[48:88] = -soft[48:88]
    soft[130] = -soft[130]
    assert E.decode_word(soft[48:168])[0] == m1
    assert E.decode_word(soft[168:288]) == (m2, 0)
    assert E.afs_str(E.afs_value("02-123")) == "02-123" and E.afs_value("15-157") == 2047


def test_edacs_parse():
    lcns = E.SIM_LCNS
    for mode in ("standard", "networked"):
        g = E.parse(*E.msg_group_voice(E.afs_value("05-061"), 3301, 5, digital=True, encrypted=True,
                                       emergency=True, mode=mode), mode=mode, lcns=lcns)
        assert (g["kind"], g["talkgroup"], g["talkgroup_str"], g["source"], g["channel"]) == \
            ("grant", E.afs_value("05-061"), "05-061", 3301, 5), (mode, g)
        assert g["digital"] and not g["analog"] and g["encrypted"] and g["emergency"]
        assert g["voice_freq"] == lcns[4]
        u = E.parse(*E.msg_group_voice(355, 1201, 3, update=True, mode=mode), mode=mode)
        assert u["kind"] == "grant_update" and u["analog"] and u["voice_freq"] is None
        s = E.parse(*E.msg_site(12, 1, 0x2A5, mode=mode), mode=mode, lcns=lcns)
        assert (s["kind"], s["site"], s["system_id"], s["channel"], s["control_freq"]) == \
            ("rfss_status", 12, 0x2A5, 1, lcns[0])
        a = E.parse(*E.msg_site(13, 2, 0x2A5, adjacent=True, mode=mode), mode=mode)
        assert a["kind"] == "adjacent" and a["site"] == 13
        lg = E.parse(*E.msg_login(1250, 355, mode=mode), mode=mode)
        assert (lg["kind"], lg["unit"], lg["talkgroup"]) == ("affiliation", 1250, 355)
        assert E.parse(*E.msg_idle(mode), mode=mode) is None


def test_edacs_round_trip():
    for mode in ("standard", "networked"):
        msgs_in = E.example_msgs(2, mode) * 2
        want = [E.parse(a, b, mode) for a, b in msgs_in]
        want = [(w["kind"], w.get("talkgroup"), w.get("channel")) for w in want if w]
        for off, snr, inv, be in ((0.0, None, False, 0.0), (180.7e3, 18, True, 2e-4), (-350e3 - 2000, 15, False, -1e-4)):
            x = E.edacs_modulate(msgs_in, FS, off, snr_db=snr, rng=RNG, invert=inv, baud_error=be, mode=mode)
            msgs, st = _run(E.EdacsReceiver, x, off + (2000 if off < -300e3 else 0), mode=mode, lcns=E.SIM_LCNS)
            got = [(m["kind"], m.get("talkgroup"), m.get("channel")) for m in msgs]
            assert got == want, (mode, off, got, want)
            assert all(COMMON_KEYS <= set(m) for m in msgs)
    enc = [m for m in msgs if m["kind"] == "grant" and m["encrypted"]]
    assert enc and enc[0]["talkgroup_str"] == "05-061" and enc[0]["voice_freq"] == E.SIM_LCNS[4]


# --------------------------------------------------------------------------
# LTR
# --------------------------------------------------------------------------
def test_ltr_coding():
    b = L.word_bits(1, 3, 5, 123, 7)
    assert b.size == 40 and "".join(map(str, b[:9])) == L.SYNC_BITS
    soft = b[9:].astype(float) * 2 - 1
    w0 = {"area": 1, "goto": 3, "home": 5, "id": 123, "free": 7}
    assert L.decode_word(soft) == (w0, 0)
    for i in range(31):
        s = soft.copy()
        s[i] = -s[i]
        assert L.decode_word(s) == (w0, 1)
    assert L.talkgroup_str(1, 5, 123) == "1-05-123" and L.talkgroup(1, 5, 123) == 105123
    assert L.decode_word(L.word_bits(0, 3, 25, 1, 0)[9:].astype(float) * 2 - 1)[0] is None   # home 25: invalid


def test_ltr_round_trip():
    words = [w for k in range(4) for w in L.example_words(k)]
    for off, snr, inv, be in ((0.0, None, False, 0.0), (151.2e3, 15, False, 1e-3), (-200.9e3, 10, True, -1e-3)):
        x = L.ltr_modulate(words, FS, off, snr_db=snr, rng=RNG, invert=inv, baud_error=be, repeat=5)
        msgs, st = _run(L.LtrReceiver, x, off, freq=451.0125e6, repeaters=L.SIM_REPEATERS)
        got = [(m["kind"], m["talkgroup_str"], m["channel"]) for m in msgs]
        assert got == [("grant", "0-05-123", 3), ("grant", "0-02-017", 3), ("grant", "1-04-200", 4),
                       ("grant", "0-05-009", 6)], (off, got)
        assert all(m["analog"] and COMMON_KEYS <= set(m) for m in msgs)
        assert msgs[2]["voice_freq"] == L.SIM_REPEATERS[3] and msgs[2]["talkgroup"] == 104200
    # a long call reports updates, at most one a second
    x = L.ltr_modulate(L.example_words(0), FS, 0.0, rng=RNG, repeat=30)
    msgs, _ = _run(L.LtrReceiver, x, 0.0, repeaters=L.SIM_REPEATERS)
    k = _kinds(msgs)
    assert k[0] == "grant" and 2 <= k.count("grant_update") <= 4, k
    # idle / turn-off words
    x = L.ltr_modulate([dict(area=0, goto=31, home=5, gid=255, free=2)], FS, 0.0, rng=RNG, repeat=4)
    msgs, _ = _run(L.LtrReceiver, x, 0.0)
    assert _kinds(msgs) == ["other"] and msgs[0]["subkind"] == "idle"


# --------------------------------------------------------------------------
# MPT 1327
# --------------------------------------------------------------------------
def test_mpt_coding():
    for info in (0, 0x8ABCDEF01234, 0xFFFFFFFFFFFF, M.ccsc_info(0x2A3C)):
        cw = M.codeword(info)
        assert bin(cw).count("1") % 2 == 0
        bits = T.bits_of(cw, 64)
        assert M.decode_codeword(bits) == (info, 0)
        for _ in range(25):
            e = bits.copy()
            idx = RNG.choice(64, int(RNG.integers(1, 3)), replace=False)
            e[idx] ^= 1
            got, n = M.decode_codeword(e)
            assert got == info and n == idx.size, (hex(info), idx)
    g = M.parse_acw(M.acw_gtc(20, 1201, 7, 1301), 0x2A3C, M.SIM_PLAN)
    assert (g["kind"], g["talkgroup_str"], g["calling"], g["channel"], g["voice_freq"]) == \
        ("grant", "020-1201", "020-1301", 7, 165.0e6 + 6 * 12.5e3)
    assert g["talkgroup"] == (20 << 13) | 1201 and g["analog"] and g["system_id"] == 0x2A3C
    d = M.parse_acw(M.acw_gtc(20, 1201, 7, 1301, data=True))
    assert d["kind"] == "other" and d["subkind"] == "data_gtc"
    a = M.parse_acw(M.acw_aloha(chan4=3, wt=2, m=5, n=4))
    assert (a["subkind"], a["chan4"], a["wt"], a["m"], a["n_slots"]) == ("aloha", 3, 2, 5, 4)
    b = M.parse_acw(M.acw_bcast(M.SYSDEF_ADJ, 41), 1, {41: 165.5e6})
    assert (b["kind"], b["channel"], b["control_freq"]) == ("adjacent", 41, 165.5e6)
    assert M.parse_acw(M.acw_bcast(M.SYSDEF_CC, 1))["kind"] == "rfss_status"


def test_mpt_round_trip():
    acws = M.example_acws(1) * 3
    want = [(M.parse_acw(a)["kind"], M.parse_acw(a).get("talkgroup")) for a in acws]
    for off, snr, inv, be in ((0.0, None, False, 0.0), (151.2e3, 20, False, 1e-3), (-200.9e3, 15, True, -1e-3),
                              (300e3 + 1500, 13, False, 5e-4)):
        x = M.mpt_modulate(acws, FS, off, snr_db=snr, rng=RNG, invert=inv, baud_error=be)
        msgs, st = _run(M.MptReceiver, x, off - (1500 if off > 250e3 else 0), freq=165.0125e6,
                        channel_plan=M.SIM_PLAN)
        got = [(m["kind"], m.get("talkgroup")) for m in msgs if m.get("subkind") != "aloha"]
        assert got == want, (off, got, want)
        assert all(COMMON_KEYS <= set(m) for m in msgs)
    assert [m for m in msgs if m.get("subkind") == "aloha"]          # aloha reported, rate-limited
    assert sum(m.get("subkind") == "aloha" for m in msgs) == 1


# --------------------------------------------------------------------------
# All
# --------------------------------------------------------------------------
def test_several_channels_threaded_and_gap():
    a = S.smartnet_modulate(S.example_osws(0) * 3, FS, -300e3, snr_db=20, rng=RNG)
    b = S.smartnet_modulate(S.example_osws(1) * 3, FS, 250e3 + 700, snr_db=20, rng=RNG)
    n = min(a.size, b.size)
    x = a[:n] + b[:n]
    rx = S.SmartNetReceiver(FS, [{"freq": 851.0e6, "freq_offset": -300e3, "label": "site A"},
                                 {"freq": 851.55e6, "freq_offset": 250e3, "label": "site B"}], threaded=True)
    half = n // 2
    for i in range(0, half, 50000):
        rx.process(x[i:min(i + 50000, half)])
    rx.gap()
    for i in range(half, n, 50000):
        rx.process(x[i:min(i + 50000, n)])
    rx.flush()
    msgs = rx.take_messages()
    st = rx.stats()
    rx.close()
    by = {}
    for m in msgs:
        by.setdefault(m["label"], set()).add(m.get("talkgroup"))
    assert {2096, 2128} <= by["site A"] and {2128, 3056} <= by["site B"], by
    assert {m["freq"] for m in msgs} == {851.0e6, 851.55e6}
    assert len(st["channels"]) == 2 and all(c["frames"] > 30 for c in st["channels"]) and st["locked"]


def _signals(off, rng):
    """About 1.2 s of each kind of channel at `off` (with 700 Hz of tuning error)."""
    o = off + 700
    sn = S.smartnet_modulate(S.example_osws(0) * 6, FS, o, snr_db=15, rng=rng)
    ed = E.edacs_modulate(E.example_msgs(0) * 6, FS, o, snr_db=15, rng=rng)
    lt = L.ltr_modulate(L.example_words(0), FS, o, snr_db=15, rng=rng, repeat=9)
    mp = M.mpt_modulate(M.example_acws(0) * 2, FS, o, snr_db=15, rng=rng)
    p25 = P.p25_modulate(P.example_frames(0) * 6, FS, o, snr_db=15, rng=rng)
    n = int(1.2 * FS)
    noise = ((rng.normal(0, 0.05, n) + 1j * rng.normal(0, 0.05, n))).astype(np.complex64)
    sig = {"smartnet": sn, "edacs": ed, "ltr": lt, "mpt1327": mp, "p25": p25, "noise": noise}
    return {k: v[:n] for k, v in sig.items()}


def test_detect():
    det = {"smartnet": S.detect, "edacs": E.detect, "ltr": L.detect, "mpt1327": M.detect}
    sig = _signals(120e3, np.random.default_rng(7))
    t0 = time.process_time()
    table = {}
    for name, x in sig.items():
        assert x.size >= int(1.0 * FS), (name, x.size)
        table[name] = {d: fn(x, FS, 120e3) for d, fn in det.items()}
    dt = (time.process_time() - t0) / (len(sig) * len(det))
    print("     detect():", "  ".join(f"{k}: " + ",".join(f"{v:.1f}" for v in row.values())
                                      for k, row in table.items()), f"({dt:.3f} s CPU each)")
    for name, row in table.items():
        for d, v in row.items():
            if d == name:
                assert v >= 0.9, (name, d, v)
            else:
                assert v <= 0.1, (name, d, v)


def test_tracker_accepts_messages():
    msgs = []
    for a, b in E.example_msgs(0):
        m = E.parse(a, b, lcns=E.SIM_LCNS)
        if m:
            msgs.append(m)
    pre = None
    for w in S.example_osws(0):
        out, hold = S.parse_osws(pre, w)
        pre = w if hold else None
        msgs += out
    msgs += [M.parse_acw(a, 1, M.SIM_PLAN) for a in M.example_acws(0)]
    tr = P.MultiTrunkTracker()
    for i, m in enumerate(msgs):
        m.update(time=1000.0 + i * 0.1, freq=851e6, label="cc")
        tr.handle(m)
    snap = tr.snapshot()
    assert {g["talkgroup"] for g in snap["talkgroups"]} >= {355, 2096, (20 << 13) | 1201}


def test_sim_bursts():
    for mod, cls, kw in ((S, S.SmartNetReceiver, {}), (E, E.EdacsReceiver, {}), (L, L.LtrReceiver, {}),
                         (M, M.MptReceiver, {})):
        x = mod.sim_burst(FS, 1)
        assert x.dtype == np.complex64 and 0.2 * FS < x.size < 1.0 * FS, (mod.PROTOCOL, x.size)
        msgs, _ = _run(cls, x, 0.0, **kw)
        assert any(m["kind"] in ("grant", "grant_update") for m in msgs), mod.PROTOCOL


def test_plan_tuning():
    for mod in (S, E, L, M):
        ctr, fs, ch = mod.plan_tuning([851.0125e6, 851.5125e6])
        assert fs == 2e6 and all(abs(c["freq_offset"]) >= 150e3 for c in ch)
        assert ch[0]["label"].endswith("MHz")


def test_cpu_budget():
    rng = np.random.default_rng(3)
    for mod, cls, x, kw in (
            (S, S.SmartNetReceiver, S.smartnet_modulate(S.example_osws(0) * 12, FS, 100e3, snr_db=20, rng=rng), {}),
            (E, E.EdacsReceiver, E.edacs_modulate(E.example_msgs(0) * 12, FS, 100e3, snr_db=20, rng=rng), {}),
            (L, L.LtrReceiver, L.ltr_modulate(L.example_words(0), FS, 100e3, snr_db=20, rng=rng, repeat=15), {}),
            (M, M.MptReceiver, M.mpt_modulate(M.example_acws(0) * 5, FS, 100e3, snr_db=20, rng=rng), {})):
        t0 = time.process_time()
        msgs, st = _run(cls, x, 100e3, **kw)
        cpu = (time.process_time() - t0) / (x.size / FS)
        print(f"     {mod.PROTOCOL:9s} CPU {cpu:.3f} s per s of signal ({x.size / FS:.1f} s at 2 Msps, "
              f"one channel); receiver says {st['cpu_s_per_s']:.3f}")
        assert msgs and cpu < 0.2, (mod.PROTOCOL, cpu)


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
