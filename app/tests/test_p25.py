"""Self-tests for the P25 Phase 1 control-channel receiver (no hardware needed).

    python -m pytest -q tests/test_p25.py      or      python tests/test_p25.py

Reference checks (independent of this project's own modulator):
* CRC: CRC-16/GSM check value from the reveng catalogue ("123456789" -> 0xCE3C);
* BCH(63,16,23): the generator is the standard table entry (octal 6331141367235453),
  every codeword is divisible by it and the minimum distance over a sample is >= 23;
* trellis: the next_words table and the 4-bit->constellation map agree with each
  other (each state's four outputs are distinct, and the map is a permutation);
* frame sync dibits are all +-3 symbols, as the standard requires.
Then modulate -> decode round trips (offsets, noise, sample rates, inverted
spectrum, clock error), error correction, band plan -> frequencies, the encrypted
flag, the tracker, talkgroup CSV import and the view.
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio.decoders import p25 as P  # noqa: E402

RNG = np.random.default_rng(20261221)


def _run(x, fs, offset, chunk=None, threaded=False, label="cc"):
    rx = P.P25Receiver(fs, [{"freq": 851.0125e6, "freq_offset": offset, "label": label}], threaded=threaded)
    chunk = chunk or max(16384, int(fs * 0.02)) // 1024 * 1024
    for i in range(0, x.size, chunk):
        rx.process(x[i:i + chunk])
    rx.flush()
    msgs = rx.take_messages()
    st = rx.stats()
    rx.close()
    return msgs, st


# --------------------------------------------------------------------------
# coding
# --------------------------------------------------------------------------
def test_crc():
    assert P.crc_ccitt(b"123456789") == 0xCE3C
    blk = P.tsbk_group_grant(1001, 1234501, P.channel_id(1, 160))
    assert P.crc_ccitt(blk[:10]) == int.from_bytes(blk[10:], "big")
    bad = bytearray(blk)
    bad[5] ^= 0x10
    assert P.crc_ccitt(bytes(bad[:10])) != int.from_bytes(bad[10:], "big")


def test_bch_nid():
    # generator: degree 47, divides every codeword
    assert P.BCH_GEN.bit_length() == 48

    def mod(v):
        for i in range(v.bit_length() - 1, 46, -1):
            if v >> i & 1:
                v ^= P.BCH_GEN << (i - 47)
        return v

    for nac, duid in ((0x293, 7), (0xF7E, 5), (0x001, 0xC), (0xFFF, 0xF)):
        nid = P.nid_encode(nac, duid)
        assert mod(nid >> 1) == 0
        assert nid >> 52 == nac and (nid >> 48) & 0xF == duid
        assert P.nid_decode(nid) == (nac, duid, 0)
        # up to 11 bit errors in the 63-bit codeword are corrected
        for nerr in (1, 5, 11):
            e = 0
            for b in RNG.choice(63, nerr, replace=False):
                e |= 1 << (int(b) + 1)
            assert P.nid_decode(nid ^ e) == (nac, duid, nerr), (nac, duid, nerr)
    cw = P._NID_CODEWORDS[1:4096:7]
    w = np.bitwise_count(cw)
    assert int(w.min()) >= 23


def test_trellis_tables():
    for s in range(4):
        assert len(set(P.TRELLIS[s].tolist())) == 4
    assert sorted(P.TRELLIS.ravel().tolist()) == list(range(16))
    assert sorted(P.INTERLEAVE.tolist()) == list(range(49))
    assert set(P.SYNC_SYMS.tolist()) == {3.0, -3.0} and P.SYNC_SYMS.size == 24
    # sync 0x5575F5FF77FF starts +3 +3 +3 +3 +3 -3
    assert P.SYNC_SYMS[:6].tolist() == [3, 3, 3, 3, 3, -3]


def test_trellis_corrects_errors():
    blk = P.tsbk_net_status(0xBEE00, 0x3A1, P.channel_id(1, 1))
    tx = P.trellis_encode(blk)
    assert tx.size == 98
    syms = P.DIBIT_TO_SYM[tx].astype(float)
    data, n = P.trellis_decode(syms)
    assert data == blk and n == 0
    # any single symbol error, even +3 <-> -3
    for i in range(98):
        s = syms.copy()
        s[i] = -s[i]
        data, n = P.trellis_decode(s)
        assert data == blk and n == 1, i
    # four noise-like errors (one level off) spread through the block
    for trial in range(30):
        s = syms.copy()
        idx = np.sort(RNG.choice(98, 4, replace=False))
        idx = idx[np.concatenate([[True], np.diff(idx) > 8])]
        s[idx] -= 2 * np.sign(s[idx])
        data, n = P.trellis_decode(s)
        assert data == blk, trial
        assert n == idx.size
    # soft noise
    s = syms + RNG.normal(0, 0.6, 98)
    assert P.trellis_decode(s)[0] == blk


def test_status_layout():
    fr = P.build_frame([P.tsbk_rfss_status(0x3A1, 1, 5, P.channel_id(1, 1))])
    assert fr.size % 36 == 0 and fr.size == 180
    assert np.all(fr[35::36] == P.STATUS_DIBIT)
    assert np.array_equal(fr[:24], P.SYNC_DIBITS)
    fr3 = P.build_frame([P.tsbk_rfss_status(0x3A1, 1, 5, 1)] * 3)
    assert fr3.size == 360


def test_parse_fields():
    ch = P.channel_id(2, 0x123)
    g = P.parse_tsbk(P.tsbk_group_grant(0xBEEF, 0xABCDEF, ch, encrypted=True, emergency=True, priority=5))
    assert (g["kind"], g["talkgroup"], g["source"], g["channel"]) == ("grant", 0xBEEF, 0xABCDEF, ch)
    assert g["encrypted"] and g["emergency"] and g["priority"] == 5 and g["last"]
    g = P.parse_tsbk(P.tsbk_group_grant(100, 200, ch))
    assert not g["encrypted"] and not g["emergency"]
    u = P.parse_tsbk(P.tsbk_grant_update(ch, 100, P.channel_id(2, 7), 300))
    assert (u["channel"], u["talkgroup"], u["channel_b"], u["talkgroup_b"]) == (ch, 100, 0x2007, 300)
    x = P.parse_tsbk(P.tsbk_grant_update_exp(ch, P.channel_id(3, 5), 400, encrypted=True))
    assert x["kind"] == "grant_update" and x["talkgroup"] == 400 and x["encrypted"] and x["channel_up"] == 0x3005
    r = P.parse_tsbk(P.tsbk_unit_reg_rsp(1234567, 0x3A1, result=0))
    assert (r["kind"], r["unit"], r["system_id"], r["result"]) == ("registration", 1234567, 0x3A1, "accepted")
    a = P.parse_tsbk(P.tsbk_group_aff_rsp(7654321, 1001))
    assert (a["kind"], a["unit"], a["talkgroup"], a["result"]) == ("affiliation", 7654321, 1001, "accepted")
    s = P.parse_tsbk(P.tsbk_rfss_status(0x3A1, 2, 9, ch, lra=4))
    assert (s["system_id"], s["rfss"], s["site"], s["channel"], s["lra"]) == (0x3A1, 2, 9, ch, 4)
    n = P.parse_tsbk(P.tsbk_net_status(0xBEE00, 0x3A1, ch))
    assert (n["wacn"], n["system_id"], n["channel"]) == (0xBEE00, 0x3A1, ch)
    j = P.parse_tsbk(P.tsbk_adjacent(0x3A1, 1, 6, ch))
    assert (j["kind"], j["site"], j["rfss"]) == ("adjacent", 6, 1)
    i = P.parse_tsbk(P.tsbk_iden_up(1, 851.00625e6, 6.25e3, -45e6))
    assert (i["ident"], i["base"], i["spacing"], i["tx_offset"], i["bandwidth"]) == (1, 851.00625e6, 6250.0,
                                                                                      -45e6, 12500.0)
    v = P.parse_tsbk(P.tsbk_iden_up_vu(3, 450.0e6, 12.5e3, 5e6))
    assert (v["ident"], v["base"], v["spacing"], v["tx_offset"], v["vhf_uhf"]) == (3, 450e6, 12500.0, 5e6, True)
    p = P.parse_tsbk(P.encode_tsbk(0x00, 0x1234, protected=True))
    assert p["kind"] == "protected" and "talkgroup" not in p
    m = P.parse_tsbk(P.encode_tsbk(0x00, 0x1234, mfid=0x90))
    assert m["kind"] == "vendor" and "talkgroup" not in m


def test_bandplan_grant_frequency():
    plan = P.BandPlan()
    ch = P.channel_id(1, 163)
    assert plan.freq(ch) is None
    plan.update(P.parse_tsbk(P.tsbk_iden_up(1, 851.00625e6, 6.25e3, -45e6)))
    assert abs(plan.freq(ch) - 852.025e6) < 1
    plan.update(P.parse_tsbk(P.tsbk_iden_up_vu(2, 154.0e6, 7.5e3, 0)))
    assert abs(plan.freq(P.channel_id(2, 100)) - 154.75e6) < 1


# --------------------------------------------------------------------------
# modulate -> receive
# --------------------------------------------------------------------------
def _kinds(msgs):
    return [m["kind"] for m in msgs]


def test_round_trip_2msps():
    fs = 2e6
    frames = P.example_frames(0) * 2
    x = P.p25_modulate(frames, fs, 250e3, snr_db=20, rng=RNG)
    msgs, st = _run(x, fs, 250e3)
    want = ["iden", "net_status", "rfss_status", "grant", "grant_update", "adjacent", "grant", "registration",
            "grant_update"] * 2
    assert _kinds(msgs) == want, _kinds(msgs)
    assert st["crc_errors"] == 0 and st["locked"] and st["channels"][0]["nac"] == 0x293
    g = [m for m in msgs if m["kind"] == "grant"][0]
    assert g["talkgroup"] == 1001 and g["source"] == 1234501 and not g["encrypted"]
    # the receiver's own band plan fills in the voice frequency once an iden update was heard
    assert abs(g["voice_freq"] - (851.00625e6 + 160 * 6.25e3)) < 1
    assert msgs[0]["freq"] == 851.0125e6 and msgs[0]["label"] == "cc"


def test_round_trip_conditions():
    fs = 2e6
    frames = P.example_frames(2)
    n_want = 9
    cases = [dict(offset=-310e3, err=0.0, snr=12, baud=0.0),
             dict(offset=180e3, err=3500.0, snr=20, baud=0.0),        # tuning error of a few kHz
             dict(offset=420e3, err=-2200.0, snr=20, baud=2e-4),       # and a 200 ppm symbol clock error
             dict(offset=200e3, err=0.0, snr=30, baud=-2e-4)]
    for c in cases:
        x = P.p25_modulate(frames, fs, c["offset"] + c["err"], snr_db=c["snr"], baud_error=c["baud"], rng=RNG)
        msgs, st = _run(x, fs, c["offset"])
        assert len(msgs) == n_want, (c, len(msgs), st)
    # inverted spectrum (I/Q swapped somewhere): conjugate
    x = np.conj(P.p25_modulate(frames, fs, -150e3, snr_db=20, rng=RNG))
    msgs, _ = _run(x, fs, 150e3)
    assert len(msgs) == n_want


def test_other_rates_and_threaded():
    frames = P.example_frames(1)
    for fs, off in ((48e3, 8e3), (2.4e6, -500e3), (10e6, 3.2e6)):
        x = P.p25_modulate(frames, fs, off, snr_db=20, rng=RNG)
        msgs, st = _run(x, fs, off)
        assert len(msgs) == 9, (fs, len(msgs), st)
    x = P.p25_modulate(frames * 2, 2e6, 300e3, snr_db=20, rng=RNG)
    msgs, st = _run(x, 2e6, 300e3, chunk=12345, threaded=True)
    assert len(msgs) == 18 and st["dropped_blocks"] == 0


def test_two_channels_and_gap():
    fs = 2e6
    a = P.p25_modulate([P.tsbk_group_grant(11, 111, P.channel_id(1, 10))] * 3, fs, -400e3, nac=0x111, rng=RNG)
    b = P.p25_modulate([P.tsbk_group_grant(22, 222, P.channel_id(1, 20))] * 3, fs, 350e3, nac=0x222, rng=RNG)
    n = min(a.size, b.size)
    x = a[:n] * 0.7 + b[:n] * 0.7
    rx = P.P25Receiver(fs, [{"freq": 1.0, "freq_offset": -400e3}, {"freq": 2.0, "freq_offset": 350e3}],
                       threaded=False)
    half = n // 2
    rx.process(x[:half])
    rx.gap()
    rx.process(x[half:])
    rx.flush()
    msgs = rx.take_messages()
    by = {}
    for m in msgs:
        by.setdefault(m["freq"], set()).add((m["nac"], m["talkgroup"]))
    assert by == {1.0: {(0x111, 11)}, 2.0: {(0x222, 22)}}, by
    st = rx.stats()
    assert len(st["channels"]) == 2 and st["channels"][0]["nac"] == 0x111
    rx.close()
    rx.process(x)                    # does nothing after close
    assert rx.take_messages() == []


def test_noise_and_weak_signal():
    fs = 2e6
    rng = np.random.default_rng(7)
    noise = (0.05 * (rng.normal(size=int(3 * fs)) + 1j * rng.normal(size=int(3 * fs)))).astype(np.complex64)
    msgs, st = _run(noise, fs, 200e3)
    assert msgs == [] and st["tsbks"] == 0 and not st["locked"]
    # at 8 dB channel SNR most blocks still get through, repaired by the trellis
    frames = P.example_frames(0) * 3
    x = P.p25_modulate(frames, fs, 200e3, snr_db=8, rng=rng)
    msgs, st = _run(x, fs, 200e3)
    assert len(msgs) >= 20 and st["corrected"] > 0, (len(msgs), st)
    # every message that passes the CRC is exactly what was sent
    sent = [bytes(b) for fr in frames for b in (fr if isinstance(fr, list) else [fr])]
    for m in msgs:
        raw = bytes.fromhex(m["raw"])
        assert any(raw[0] & 0x3F == s[0] & 0x3F and raw[1:10] == s[1:10] for s in sent)


def test_cpu_budget():
    """Under 0.2 CPU-s per second of 2 Msps signal (a busy, continuous control channel)."""
    fs = 2e6
    frames = []
    for k in range(4):
        frames += P.example_frames(k)
    x = P.p25_modulate(frames * 2, fs, 300e3, snr_db=15, rng=RNG)
    t0 = time.process_time()
    msgs, st = _run(x, fs, 300e3)
    cpu = (time.process_time() - t0) / (x.size / fs)
    assert len(msgs) >= 70
    print(f"     CPU {cpu:.3f} s per s of signal ({x.size / fs:.1f} s at 2 Msps); "
          f"receiver says {st['cpu_s_per_s']:.3f}")
    assert cpu < 0.2, cpu


def test_plan_tuning():
    c, fs, chans = P.plan_tuning([851.0125e6])
    assert fs == 2e6 and abs(chans[0]["freq_offset"]) >= 150e3 and abs(chans[0]["freq_offset"]) <= 0.4 * fs
    assert chans[0]["freq"] - c == chans[0]["freq_offset"] and chans[0]["label"]
    c, fs, chans = P.plan_tuning([{"freq": 851.0125e6, "label": "A"}, {"freq": 853.0e6, "label": "B"}])
    assert fs == 4e6 and [x["label"] for x in chans] == ["A", "B"]
    try:
        P.plan_tuning([150e6, 850e6])
        raise AssertionError("should not fit")
    except ValueError:
        pass


def test_simulator_hook():
    """sim_burst through the simulator's own burst adder (as sources.py would wire it)."""
    from hackrf_studio.sources import SimulatedSource
    fs = 2e6
    src = SimulatedSource(fs, 851.0125e6 - 250e3)
    n = int(1.4 * fs)
    t = np.arange(n) / fs
    x = np.zeros(n, np.complex64)
    x = src._add_bursts(x, t, n, fs, "p25", 851.0125e6, 1.0, 0.1, P.sim_burst, -30)
    x += (1e-3 * (RNG.normal(size=n) + 1j * RNG.normal(size=n))).astype(np.complex64)
    msgs, _ = _run(x, fs, 250e3)
    assert len(msgs) >= 9 and {"grant", "net_status", "iden"} <= set(_kinds(msgs))


# --------------------------------------------------------------------------
# tracker
# --------------------------------------------------------------------------
def _msg(tsbk, t, freq=851.0125e6, nac=0x293):
    m = P.parse_tsbk(tsbk)
    m.update(time=t, freq=freq, nac=nac)
    return m


def test_tracker():
    tr = P.TrunkTracker()
    now = time.time()
    s = P.SIM_SYSTEM
    ch = P.channel_id(1, 160)
    # a grant before the band plan is known: frequency filled in later
    tr.handle(_msg(P.tsbk_group_grant(1001, 1234501, ch), now - 10))
    snap = tr.snapshot()
    assert snap["talkgroups"][0]["freq"] is None
    tr.handle(_msg(P.tsbk_iden_up(**P.SIM_IDEN), now - 9))
    tr.handle(_msg(P.tsbk_net_status(s["wacn"], s["system_id"], P.channel_id(1, 1)), now - 9))
    tr.handle(_msg(P.tsbk_rfss_status(s["system_id"], 1, 5, P.channel_id(1, 1)), now - 9))
    tr.handle(_msg(P.tsbk_adjacent(s["system_id"], 1, 6, P.channel_id(1, 41)), now - 9))
    # the same call continues (updates within CALL_GAP_S) ...
    tr.handle(_msg(P.tsbk_grant_update(ch, 1001), now - 8))
    tr.handle(_msg(P.tsbk_grant_update(ch, 1001), now - 7))
    # ... then an encrypted call on another talkgroup, and a new call on 1001 later
    tr.handle(_msg(P.tsbk_group_grant(2001, 1234503, P.channel_id(1, 240), encrypted=True), now - 6))
    tr.handle(_msg(P.tsbk_grant_update(P.channel_id(1, 240), 2001), now - 5))
    tr.handle(_msg(P.tsbk_group_grant(1001, 1234599, P.channel_id(1, 200)), now - 1))
    tr.handle(_msg(P.tsbk_unit_reg_rsp(1234599, s["system_id"]), now))
    tr.handle(_msg(P.tsbk_group_aff_rsp(1234599, 1001), now))
    snap = tr.snapshot()
    sysd = snap["system"]
    assert (sysd["wacn"], sysd["system_id"], sysd["nac"], sysd["rfss"], sysd["site"]) == (0xBEE00, 0x3A1, 0x293, 1, 5)
    assert abs(sysd["control_channel_freq"] - 851.0125e6) < 1
    line = tr.system_line()
    assert "WACN BEE00" in line and "System 3A1" in line and "NAC 293" in line and "Site 5" in line
    tgs = {g["talkgroup"]: g for g in snap["talkgroups"]}
    assert tgs[1001]["count"] == 2 and tgs[1001]["source"] == 1234599
    assert abs(tgs[1001]["freq"] - (851.00625e6 + 200 * 6250)) < 1 and not tgs[1001]["encrypted"]
    assert tgs[2001]["encrypted"] and tgs[2001]["count"] == 1 and tgs[2001]["source"] == 1234503
    assert snap["talkgroups"][0]["talkgroup"] == 1001 and snap["talkgroups"][0]["active"]
    calls = snap["calls"]
    assert [c["talkgroup"] for c in calls] == [1001, 2001, 1001]
    assert calls[2]["duration"] == 3.0 and abs(calls[2]["freq"] - 852.00625e6) < 1
    assert calls[1]["encrypted"] and not calls[0]["encrypted"]
    assert tr.counts["calls"] == 3 and tr.counts["encrypted_calls"] == 1
    assert tr.counts["registrations"] == 1 and tr.counts["affiliations"] == 1
    assert snap["neighbors"][0]["site"] == 6 and abs(snap["neighbors"][0]["freq"] - 851.2625e6) < 1
    # repeated identical broadcasts don't make the view redraw
    v0 = tr.version
    tr.handle(_msg(P.tsbk_net_status(s["wacn"], s["system_id"], P.channel_id(1, 1)), now + 1))
    tr.handle(_msg(P.tsbk_iden_up(**P.SIM_IDEN), now + 1))
    tr.handle(_msg(P.tsbk_unit_reg_rsp(1234598, s["system_id"]), now + 1))
    assert tr.version == v0 and tr.counts["registrations"] == 2
    tr.handle(_msg(P.tsbk_grant_update(ch, 1001), now + 1))
    assert tr.version > v0
    # a grant update for an unknown call inherits the talkgroup's last known encryption
    tr.handle(_msg(P.tsbk_grant_update(P.channel_id(1, 260), 2001), now + 30))
    assert tr.snapshot()["calls"][0]["encrypted"]
    tr.clear()
    assert tr.snapshot()["talkgroups"] == [] and tr.system_line() == "No system heard yet"


def test_tracker_from_receiver():
    fs = 2e6
    x = P.p25_modulate(P.example_frames(2), fs, 300e3, snr_db=20, rng=RNG)
    msgs, _ = _run(x, fs, 300e3)
    tr = P.TrunkTracker()
    for m in msgs:
        tr.handle(m)
    snap = tr.snapshot()
    tgs = {g["talkgroup"]: g for g in snap["talkgroups"]}
    assert set(tgs) == {2001, 1003}
    assert tgs[2001]["encrypted"] and not tgs[1003]["encrypted"]
    assert abs(tgs[2001]["freq"] - (851.00625e6 + 240 * 6250)) < 1


def test_names_csv():
    tmp = tempfile.mkdtemp()
    tr = P.TrunkTracker()
    plain = os.path.join(tmp, "plain.csv")
    with open(plain, "w", encoding="utf-8") as fh:
        fh.write("1001,Fire Dispatch\n1002,\"Police, North\"\n")
    assert tr.load_names_csv(plain) == 2 and tr.name(1002) == "Police, North"
    rr = os.path.join(tmp, "rr.csv")
    with open(rr, "w", encoding="utf-8-sig") as fh:
        fh.write("Decimal,Hex,Alpha Tag,Mode,Description,Tag,Category\n"
                 "2001,7d1,PD Tac 1,DE,Police Tactical 1,Law Tac,Police\n"
                 "2002,7d2,EMS Ops,D,,EMS Dispatch,EMS\n"
                 "junk,,,,,,\n")
    assert tr.load_names_csv(rr) == 2
    assert tr.name(2001) == "Police Tactical 1" and tr.name(2002) == "EMS Ops" and tr.name(1001) == "Fire Dispatch"
    hdr = os.path.join(tmp, "hdr.csv")
    with open(hdr, "w", encoding="utf-8") as fh:
        fh.write("talkgroup,name\n3001,Public Works\n")
    assert tr.load_names_csv(hdr) == 1 and tr.name(3001) == "Public Works"
    tr.set_name(1001, "Fire Main")
    tr.set_name(1002, "")
    out = os.path.join(tmp, "out.csv")
    assert tr.save_names_csv(out) == 4
    tr2 = P.TrunkTracker()
    assert tr2.load_names_csv(out) == 4 and tr2.name(1001) == "Fire Main" and tr2.name(1002) == ""


# --------------------------------------------------------------------------
# view
# --------------------------------------------------------------------------
_APP = None


def test_trunk_view_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.trunk_view import TrunkView
    global _APP
    app = _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])   # outlives the widgets
    tmp = tempfile.mkdtemp()
    ini = os.path.join(tmp, "s.ini")
    settings = QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
    tr = P.TrunkTracker()
    v = TrunkView(tr, settings)
    got = {}
    v.startRequested.connect(lambda chans: got.__setitem__("start", chans))
    v.stopRequested.connect(lambda: got.__setitem__("stop", True))
    v.preset_combo.setCurrentIndex(1)
    v._preset_chosen(1)
    assert abs(v.freq_box.value() - 851.0125) < 1e-6
    v.set_frequency(769.40625e6)
    v.run_btn.click()
    assert got["start"][0]["freq"] == 769.40625e6
    P.plan_tuning(got["start"])
    v.set_running(True)
    assert not v.freq_box.isEnabled() and "Stop" in v.run_btn.text()
    # feed the tracker from a decoded signal
    x = P.p25_modulate(P.example_frames(0) + P.example_frames(2), 2e6, 300e3, snr_db=20, rng=RNG)
    msgs, st = _run(x, 2e6, 300e3)
    for m in msgs:
        tr.handle(m)
    v.refresh(st)
    app.processEvents()
    assert "WACN BEE00" in v.system_lbl.text() and "NAC 293" in v.system_lbl.text()
    assert v.tg_table.rowCount() == 4 and v.call_table.rowCount() >= 4 and v.site_table.rowCount() == 1
    assert "Decoding" in v.counts_lbl.text()
    rows = {v.tg_table.item(r, 0).text(): r for r in range(v.tg_table.rowCount())}
    enc = v.tg_table.item(rows["2001"], 6).text()
    assert enc == "encrypted" and v.tg_table.item(rows["1001"], 6).text() == ""
    assert v.tg_table.item(rows["1001"], 3).text() == f"{(851.00625e6 + 160 * 6250) / 1e6:.5f}"
    # import names, then edit one in the table
    p = os.path.join(tmp, "tg.csv")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("Decimal,Hex,Alpha Tag,Mode,Description,Tag,Category\n1001,3e9,FD Disp,D,Fire Dispatch,Fire,Fire\n")
    assert v.import_names(p) == 1
    rows = {v.tg_table.item(r, 0).text(): r for r in range(v.tg_table.rowCount())}
    assert v.tg_table.item(rows["1001"], 1).text() == "Fire Dispatch"
    v.tg_table.item(rows["1002"], 1).setText("Police North")
    assert tr.name(1002) == "Police North"
    v.refresh()
    calls_csv = os.path.join(tmp, "calls.csv")
    n = v.save_log(calls_csv)
    lines = open(calls_csv, encoding="utf-8").read().splitlines()
    assert n >= 4 and lines[0].startswith("time,talkgroup") and any(",encrypted" in ln for ln in lines)
    v.run_btn.click()
    assert got.get("stop")
    v.set_running(False)
    assert v.freq_box.isEnabled()
    settings.sync()
    # names and the frequency persist
    tr2 = P.TrunkTracker()
    v2 = TrunkView(tr2, QtCore.QSettings(ini, QtCore.QSettings.IniFormat))
    assert tr2.name(1001) == "Fire Dispatch" and tr2.name(1002) == "Police North"
    assert abs(v2.freq_box.value() - 769.40625) < 1e-6
    v._clear()
    assert v.tg_table.rowCount() == 0 and v.call_table.rowCount() == 0 and tr.name(1001) == "Fire Dispatch"
    assert v.add_many("851.0125c 851.2625\n 852.3375 , 70000.1 abc") == 3 and len(v.control_channels()) == 3
    import shiboken6                     # free the widgets now, not during interpreter shutdown
    shiboken6.delete(v)
    shiboken6.delete(v2)



def test_multi_control_channels_and_call_log():
    import csv
    import tempfile
    fs = 2e6
    f1, f2 = 851.0125e6, 851.5625e6
    centre, fs2, chans = P.plan_tuning([f1, f2], [2e6])
    assert fs2 == 2e6 and len(chans) == 2
    x = np.zeros(int(1.6 * fs), np.complex64)
    for ch in chans:
        b = P.sim_burst(fs, 0)
        t = np.arange(b.size) / fs
        x[:b.size] += b * np.exp(2j * np.pi * ch["freq_offset"] * t).astype(np.complex64)
        b = P.sim_burst(fs, 1)
        t = np.arange(b.size) / fs
        x[int(0.6 * fs):int(0.6 * fs) + b.size] += b * np.exp(2j * np.pi * ch["freq_offset"] * t).astype(np.complex64)
    rx = P.P25Receiver(fs, chans, threaded=False)
    for i in range(0, x.size, 100000):
        rx.process(x[i:i + 100000])
    msgs = rx.take_messages()
    assert {round(m["freq"]) for m in msgs} == {round(f1), round(f2)}
    tr = P.MultiTrunkTracker()
    tr.log_dir = tempfile.mkdtemp()
    tr.set_name(1001, "Fire Dispatch")
    for m in msgs:
        tr.handle(m)
    snap = tr.snapshot()
    assert len(snap["systems"]) == 2 and len(tr.system_line().splitlines()) == 2
    sites = {c["site"] for c in snap["calls"]}
    assert len(sites) == 2, sites
    names = {g["talkgroup"]: g["name"] for g in snap["talkgroups"]}
    assert names.get(1001) == "Fire Dispatch"
    assert tr.logged == 0 or tr.logged < tr.counts["calls"]     # calls still going aren't logged yet
    tr.flush_log(force=True)
    logs = os.listdir(tr.log_dir)
    assert len(logs) == 1 and logs[0].startswith("p25_calls_")
    with open(os.path.join(tr.log_dir, logs[0]), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == tr.logged == tr.counts["calls"] and rows[0]["time"].count(":") == 2
    assert any(r["name"] == "Fire Dispatch" for r in rows)
    assert {r["heard_on"] for r in rows} == sites


if __name__ == "__main__":
    t_all = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print("ok ", name, f"({time.time() - t0:.1f} s)")
    print(f"ok  ({time.time() - t_all:.1f} s)")
