"""Self-tests for the trunk scanner: database, Sentinel import, location control, the scan
engine's choices (priority, hold, lockout, avoid encrypted, ID search), protocol auto-detect,
the control-channel finder, analog voice following, recording and the tab (no hardware needed).

    python -m pytest -q tests/test_scanner.py      or      python tests/test_scanner.py
"""
import glob
import hashlib
import os
import sys
import tempfile
import time
import types
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hackrf_studio import scanlib as L  # noqa: E402
from hackrf_studio import sentinel_import as SI  # noqa: E402
from hackrf_studio import trunkscan as T  # noqa: E402
from hackrf_studio.decoders import p25 as P  # noqa: E402

RNG = np.random.default_rng(20261222)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def noise(n, sigma=0.01, rng=RNG):
    return ((rng.normal(0, 1, n) + 1j * rng.normal(0, 1, n)) * sigma * np.sqrt(0.5)).astype(np.complex64)


def nfm(fs, n, t0, offset, tone=1000.0, dev=2500.0, amp=0.3):
    """NFM voice stand-in: a tone at `tone` Hz, `dev` Hz deviation, carrier at `offset` (absolute
    sample index t0 so blocks join up)."""
    t = (t0 + np.arange(n)) / fs
    ph = 2 * np.pi * offset * t + (dev / tone) * np.sin(2 * np.pi * tone * t)
    return (amp * np.exp(1j * ph)).astype(np.complex64)


def peak_hz(a, rate=48000):
    a = np.asarray(a, np.float64)
    a = a - a.mean()
    spec = np.abs(np.fft.rfft(a * np.hanning(a.size)))
    return np.argmax(spec[5:]) * rate / a.size + 5 * rate / a.size


class FakeRx:
    """A control-channel receiver whose messages the test supplies."""
    instances = []

    def __init__(self, fs, channels, threaded=True):
        self.fs, self.channels = fs, channels
        self.q = []
        self.gaps = 0
        self.closed = False
        self.blocks = 0
        FakeRx.instances.append(self)

    def process(self, iq):
        self.blocks += 1

    def gap(self):
        self.gaps += 1

    def take_messages(self):
        out, self.q = self.q, []
        return out

    def stats(self):
        return {}

    def close(self):
        self.closed = True


def fake_module(tone_hz=2000.0):
    """A protocol module: FakeRx + detect() that says yes to a CW tone tone_hz above the channel."""
    def detect(iq, fs, offset_hz=0.0):
        z = np.asarray(iq, np.complex64)
        if z.size < 64:
            return 0.0
        z = z[z.size // 5:]
        d = np.angle(z[1:] * np.conj(z[:-1]))
        f = float(np.median(d)) * fs / (2 * np.pi) - offset_hz
        steady = float(np.std(d)) * fs / (2 * np.pi) < 1500
        return 0.95 if steady and abs(f - tone_hz) < 300 else 0.0
    return types.SimpleNamespace(FakeReceiver=FakeRx, detect=detect)


class use_protocols:
    """Context manager: swap in fake protocol modules (and optionally hide the real ones)."""

    def __init__(self, fakes: dict, only=None):
        self.fakes, self.only = fakes, only

    def __enter__(self):
        self.saved = dict(T._registry)
        self.saved_missing = set(T._missing)
        for k, v in self.fakes.items():
            T.register_protocol(k, v)
        if self.only is not None:
            for k in T.MODULES:
                if k not in self.only and k not in self.fakes:
                    T._registry.pop(k, None)
                    T._missing.add(k)
        return self

    def __exit__(self, *a):
        T._registry.clear()
        T._registry.update(self.saved)
        T._missing.clear()
        T._missing.update(self.saved_missing)


def trunk_db(cc=851.0125e6, typ="LTR", **site_kw):
    db = L.ScanDatabase()
    s = L.System(name="County", type=typ, sites=[L.Site(name="North", control_channels=[cc], **site_kw)])
    s.departments = [L.Department(name="Fire", channels=[
        L.Channel(name="Fire Dispatch", tgid="100", tag="Fire Dispatch"),
        L.Channel(name="Fire Tac", tgid="101", tag="Fire-Tac")]),
        L.Department(name="Police", channels=[
            L.Channel(name="PD Main", tgid="200", tag="Law Dispatch", priority=True),
            L.Channel(name="PD Records", tgid="201", tag="Law Talk", alert=True)])]
    db.favorites.append(L.FavoritesList(name="Home", systems=[s]))
    return db, s


def grant(eng, tg, vf, kind="grant", **kw):
    w = eng.watches[0]
    m = {"kind": kind, "talkgroup": tg, "voice_freq": vf, "freq": w.freq, "protocol": w.protocol}
    m.update(kw)
    eng.handle_message(m, w)


def run(eng, blocks, fs=None, make=None, n=None):
    fs = fs or eng.fs
    n = n or int(fs * 0.02)
    audio = []
    for b in range(blocks):
        x = make(b * n, n) if make else noise(n)
        eng.process(x)
        a = eng.take_audio()
        if a is not None:
            audio.append(a)
        eng.tick()
    return np.concatenate(audio) if audio else np.zeros(0, np.float32)


# --------------------------------------------------------------------------
# scanlib
# --------------------------------------------------------------------------
def test_scanlib_round_trip():
    db, s = trunk_db(lat=41.9, lon=-87.6, range_mi=25)
    s.sites[0].band_plan = [{"ident": 1, "base": 851.00625e6, "spacing": 6.25e3}]
    s.sites[0].lcns = {"1": 851.0125e6}
    s.unit_names = {"1234501": "Engine 5"}
    conv = L.System(name="Fire ground", type="Conventional", departments=[
        L.Department(name="Tac", lat=41.0, lon=-88.0, range_mi=10,
                     channels=[L.Channel(name="FG 1", freq=154.28e6, mode="NFM", tone="C100.0")])])
    db.favorites[0].systems.append(conv)
    db.disabled_services = {"Fire-Tac"}
    db.location = (41.88, -87.63)
    with tempfile.TemporaryDirectory() as d:
        p = db.save(os.path.join(d, "sub", "db.json"))
        db2 = L.ScanDatabase.load(p)
    assert db2.to_dict() == db.to_dict()
    s2 = db2.favorites[0].systems[0]
    assert s2.sites[0].channel_freq(L_ch(1, 160)) == 851.00625e6 + 160 * 6.25e3
    assert s2.sites[0].channel_freq("1") == 851.0125e6
    assert s2.find_talkgroup(100)[1].name == "Fire Dispatch"
    assert s2.find_talkgroup("0100")[1].name == "Fire Dispatch"
    assert db2.favorites[0].systems[1].departments[0].channels[0].tone == "C100.0"
    # missing / broken file -> empty database
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "x.json")
        open(bad, "w").write("{not json")
        assert L.ScanDatabase.load(bad).favorites == []
    assert L.norm_tgid("01001") == "1001" and L.norm_tgid(1001.0) == "1001" and L.norm_tgid("1-05-123") == "1-05-123"
    assert L.parse_latlon("41.88, -87.63") == (41.88, -87.63) and L.parse_latlon("x") is None
    obj, parent = db.find(s.departments[0].channels[0].id)
    assert obj.name == "Fire Dispatch" and parent is s.departments[0]
    assert db.remove(s.departments[0].id) and len(s.departments) == 1


def L_ch(ident, num):
    return P.channel_id(ident, num)


def test_location_and_filters():
    db = L.ScanDatabase()
    near = L.Site(name="Near", control_channels=[851.0125e6], lat=41.88, lon=-87.63, range_mi=20)
    far = L.Site(name="Far", control_channels=[852.0e6], lat=39.0, lon=-84.0, range_mi=20)
    boxed = L.Site(name="Boxed", control_channels=[853.0e6], areas=[[41.0, -88.0, 42.0, -87.0]])
    anywhere = L.Site(name="Anywhere", control_channels=[854.0e6])
    s = L.System(name="Sys", type="P25", sites=[near, far, boxed, anywhere])
    only_far = L.System(name="Far only", type="P25", sites=[L.Site(name="F", control_channels=[855e6], lat=30.0,
                                                                     lon=-90.0, range_mi=5)])
    conv = L.System(name="Conv", type="Conventional", departments=[
        L.Department(name="In", lat=41.9, lon=-87.6, range_mi=5, channels=[L.Channel(name="a", freq=154e6)]),
        L.Department(name="Out", lat=35.0, lon=-80.0, range_mi=5, channels=[L.Channel(name="b", freq=155e6)])])
    off = L.FavoritesList(name="Off", enabled=False, systems=[L.System(name="Disabled", type="P25", sites=[
        L.Site(control_channels=[856e6])])])
    db.favorites = [L.FavoritesList(name="On", systems=[s, only_far, conv]), off]
    here = (41.88, -87.63)
    sel = db.selection(here)
    names = {x.system.name: x for x in sel}
    assert set(names) == {"Sys", "Conv"}
    assert {st.name for st in names["Sys"].sites} == {"Near", "Boxed", "Anywhere"}
    assert [d.name for d in names["Conv"].departments] == ["In"]
    # location control off: everything enabled
    sel2 = db.selection(here, use_location=False)
    assert {x.system.name for x in sel2} == {"Sys", "Far only", "Conv"}
    # no location known: every site counts
    assert len(db.selection(None)) == 3
    # lockouts
    near.lockout = True
    assert {st.name for st in db.selection(here)[0].sites} == {"Boxed", "Anywhere"}
    s.lockout = True
    assert "Sys" not in {x.system.name for x in db.selection(here)}
    assert L.distance_mi(41.88, -87.63, 41.88, -87.63) == 0.0
    assert abs(L.distance_mi(41.0, -87.0, 42.0, -87.0) - 69.1) < 0.5


def test_rr_csv_import():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tg.csv")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("Decimal,Hex,Alpha Tag,Mode,Description,Tag,Category\n"
                     "100,064,FD Disp,D,Fire Dispatch,Fire Dispatch,Fire\n"
                     "200,0c8,PD Main,DE,Police Main,Law Dispatch,Police\n"
                     "201,0c9,,A,PD Records,Law Talk,Police\n")
        s = L.import_rr_csv(p)
        assert s.trunked and {dd.name for dd in s.departments} == {"Fire", "Police"}
        assert s.find_talkgroup(200)[1].tag == "Law Dispatch"
        assert s.find_talkgroup(201)[1].name == "PD Records"
        # merging renames, doesn't duplicate
        s2 = L.import_rr_csv(p, s)
        assert s2 is s and sum(len(dd.channels) for dd in s.departments) == 3
        p2 = os.path.join(d, "conv.csv")
        with open(p2, "w", encoding="utf-8") as fh:
            fh.write("Frequency,Input,Tone,Alpha Tag,Description,Mode,Tag,Group\n"
                     "154.2800,,CSQ,FG 1,Fireground 1,FMN,Fire-Tac,Fireground\n"
                     "453.1250,458.1250,NAC 293,PW,Public works,P25,Public Works,City\n")
        c = L.import_rr_csv(p2)
        assert c.type == "Conventional"
        chans = [ch for dd in c.departments for ch in dd.channels]
        assert chans[0].freq == 154.28e6 and chans[0].mode == "NFM" and chans[1].mode == "P25"


# --------------------------------------------------------------------------
# Sentinel import
# --------------------------------------------------------------------------
HPD = "\r\n".join([
    "TargetModel\tBCDx36HP",
    "FormatVersion\t1.00",
    "Trunk\tTrunkId=1\tStateId=14\tCook County P25\tOff\t\tP25Standard\tOn\tOff\tOff\tSrch\tNAC=293",
    "DQKs_Status\tTrunkId=1\tOn\tOn",
    "Site\tSiteId=11\tTrunkId=1\tChicago Simulcast\tOff\t41.880000\t-87.630000\t25.0\tAUTO\tStandard\tWide\tCircle",
    "BandPlan_P25\tSiteId=11\t851006250\t6250\t762006250\t12500",
    "T-Freq\tTFreqId=101\tSiteId=11\t\tOff\t851012500\t0\tSrch",
    "T-Freq\tTFreqId=102\tSiteId=11\t\tOff\t851512500\t0\tSrch",
    "Site\tSiteId=12\tTrunkId=1\tFar Site\tOff\t40.000000\t-80.000000\t10.0\tAUTO",
    "T-Freq\tTFreqId=103\tSiteId=12\t\tOff\t853012500\t0",
    "Rectangle\tSiteId=12\t42.5\t-88.5\t41.5\t-87.5",
    "T-Group\tTGroupId=21\tTrunkId=1\tFire\tOff\t0.000000\t0.000000\t0.0\tCircle",
    "TGID\tTid=301\tTGroupId=21\tFire Dispatch\tOff\t1001\tALL\t3\t2\t0\tOff\tAuto\tOff\tOff\tOff\tOn",
    "TGID\tTid=302\tTGroupId=21\tFire Tac 2\tOn\t1002\tDIGITAL\t8\t2\t0\tOff",
    "T-Group\tTGroupId=22\tTrunkId=1\tPolice\tOff",
    "TGID\tTid=303\tTGroupId=22\tPD Main\tOff\t2001\tALL\t2",
    "UnitIds\tUIdId=1\tTrunkId=1\tEngine 5\t1234501",
    "AvoidTgids\tTrunkId=1\t65535\t4000",
    "SomeFutureRecord\tFoo=1\tbar\tbaz",
    "Trunk\tTrunkId=2\tStateId=14\tCity EDACS\tOff\t\tEdacs\tOff",
    "Site\tSiteId=31\tTrunkId=2\tCity\tOff\t41.9\t-87.7\t15\tNFM",
    "T-Freq\tTFreqId=201\tSiteId=31\t\tOff\t866037500\t1",
    "T-Freq\tTFreqId=202\tSiteId=31\t\tOff\t866537500\t2",
    "T-Group\tTGroupId=41\tTrunkId=2\tCity\tOff",
    "TGID\tTid=401\tTGroupId=41\tStreets\tOff\t02-034\tANALOG\t14",
    "Conventional\tAgencyId=5\tStateId=14\tCounty Fireground\tOff\t\tConventional",
    "C-Group\tCGroupId=51\tAgencyId=5\tFireground\tOff\t41.88\t-87.63\t10.0\tCircle",
    "C-Freq\tCFreqId=501\tCGroupId=51\tFG 1\tOff\t154280000\tNFM\tTONE=C100.0\t8\t0\t2\t0\tOff\tAuto\tOff\tOff\tOff\tOn",
    "C-Freq\tCFreqId=502\tCGroupId=51\tFG Digital\tOff\t154295000\tAUTO\tNAC=293\t8",
    "C-Freq\tCFreqId=503\tCGroupId=51\tshort",
    "",
])
FLIST = "\r\n".join([
    "TargetModel\tBCDx36HP",
    "FormatVersion\t1.00",
    "F-List\tHome favorites\tf_000001.hpd\tOn\tOn\tOff\tOff",
    "F-List\tTravel\tf_000002.hpd\tOn\tOff\tOff\tOff",
    "F-List\tMissing file\tf_000009.hpd\tOn\tOn",
    "",
])


def write_sentinel(root):
    fav = os.path.join(root, "BCDx36HP", "favorites_lists")
    os.makedirs(fav)
    with open(os.path.join(fav, "f_list.cfg"), "w", encoding="utf-8", newline="") as fh:
        fh.write(FLIST)
    with open(os.path.join(fav, "f_000001.hpd"), "w", encoding="utf-8", newline="") as fh:
        fh.write(HPD)
    with open(os.path.join(fav, "f_000002.hpd"), "w", encoding="cp1252", newline="") as fh:
        fh.write("TargetModel\tBCDx36HP\r\nConventional\tAgencyId=9\tStateId=1\tCaf\xe9 Ops\tOff\t\tConventional\r\n"
                 "C-Group\tCGroupId=91\tAgencyId=9\tOps\tOff\r\n"
                 "C-Freq\tCFreqId=901\tCGroupId=91\tAir\tOff\t121500000\tAM\t\t15\r\n")
    return fav


def _digest(folder):
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        h.update(open(p, "rb").read())
        h.update(str(os.stat(p).st_mtime).encode())
    return h.hexdigest()


def test_sentinel_parse_hpd():
    with tempfile.TemporaryDirectory() as d:
        fav = write_sentinel(d)
        fl = SI.parse_hpd(os.path.join(fav, "f_000001.hpd"), "Home")
    assert [s.name for s in fl.systems] == ["Cook County P25", "City EDACS", "County Fireground"]
    p25s, edacs, conv = fl.systems
    assert p25s.type == "P25" and p25s.sys_id == "NAC=293" and p25s.id_search is True
    assert [st.name for st in p25s.sites] == ["Chicago Simulcast", "Far Site"]
    st = p25s.sites[0]
    assert (st.lat, st.lon, st.range_mi) == (41.88, -87.63, 25.0)
    assert st.control_channels == [851.0125e6, 851.5125e6]
    assert st.band_plan[0] == {"ident": 0, "base": 851.00625e6, "spacing": 6250.0}
    assert st.band_plan[1]["base"] == 762.00625e6 and st.band_plan[1]["spacing"] == 12500.0
    assert p25s.sites[1].areas == [[42.5, -88.5, 41.5, -87.5]]
    assert [dd.name for dd in p25s.departments] == ["Fire", "Police"]
    fd = p25s.departments[0].channels
    assert fd[0].tgid == "1001" and fd[0].tag == "Fire Dispatch" and fd[0].priority and not fd[0].lockout
    assert fd[1].lockout and fd[1].mode == "P25" and fd[1].tag == "Fire-Tac"
    assert p25s.departments[1].channels[0].tag == "Law Dispatch"
    assert p25s.unit_names == {"1234501": "Engine 5"} and p25s.avoid_tgids == ["65535", "4000"]
    assert edacs.type == "EDACS" and edacs.sites[0].lcns == {"1": 866.0375e6, "2": 866.5375e6}
    assert edacs.departments[0].channels[0].tgid == "02-034" and edacs.departments[0].channels[0].mode == "NFM"
    assert edacs.id_search is False
    assert conv.type == "Conventional" and conv.sites == []
    g = conv.departments[0]
    assert (g.lat, g.lon, g.range_mi) == (41.88, -87.63, 10.0)
    assert [c.name for c in g.channels] == ["FG 1", "FG Digital"]          # the short record is skipped
    fg1, fgd = g.channels
    assert fg1.freq == 154.28e6 and fg1.tone == "TONE=C100.0" and fg1.tag == "Fire-Tac" and fg1.priority
    assert fg1.delay_s == 2.0 and fgd.mode == "P25"


def test_sentinel_import_folder_and_resync():
    with tempfile.TemporaryDirectory() as d:
        fav = write_sentinel(d)
        before = _digest(fav)
        assert SI.favorites_folder(d) is None or SI.favorites_folder(os.path.join(d, "BCDx36HP")) == fav
        assert SI.favorites_folder(os.path.join(d, "BCDx36HP")) == fav
        assert SI.favorites_folder(os.path.join(fav, "f_list.cfg")) == fav
        lists = SI.parse_flist(os.path.join(fav, "f_list.cfg"))
        assert [e["name"] for e in lists] == ["Home favorites", "Travel", "Missing file"]
        assert [e["enabled"] for e in lists] == [True, False, True]
        db = L.ScanDatabase()
        db.favorites.append(L.FavoritesList(name="Mine"))
        got = SI.import_folder(db, os.path.join(d, "BCDx36HP"))
        assert [fl.name for fl in got] == ["Home favorites", "Travel"]
        assert [fl.name for fl in db.favorites] == ["Mine", "Home favorites", "Travel"]
        assert db.favorites[2].enabled is False
        assert db.favorites[2].systems[0].name == "Caf\xe9 Ops"
        assert db.favorites[2].systems[0].departments[0].channels[0].mode == "AM"
        assert db.imports[0]["path"] == fav and SI.needs_resync(db) == []
        # the user switches Travel on; the scanner's files change; re-sync keeps the switch
        db.favorites[2].enabled = True
        p = os.path.join(fav, "f_000002.hpd")
        with open(p, "a", encoding="cp1252", newline="") as fh:
            fh.write("C-Freq\tCFreqId=902\tCGroupId=91\tGround\tOff\t121900000\tAM\r\n")
        os.utime(p, (time.time() + 5, time.time() + 5))
        assert SI.needs_resync(db) == [fav]
        before = _digest(fav)
        SI.import_folder(db, fav)
        assert [fl.name for fl in db.favorites] == ["Mine", "Home favorites", "Travel"]
        assert db.favorites[2].enabled is True
        assert len(db.favorites[2].systems[0].departments[0].channels) == 2
        assert SI.needs_resync(db) == [] and len(db.imports) == 1
        assert _digest(fav) == before                      # read only: nothing written
        # survives a save / load
        p_db = db.save(os.path.join(d, "db.json"))
        assert L.ScanDatabase.load(p_db).imports[0]["path"] == fav
        # an empty folder is an error
        os.makedirs(os.path.join(d, "empty"))
        try:
            SI.read_folder(os.path.join(d, "empty"))
            raise AssertionError("expected an error")
        except ValueError:
            pass


# --------------------------------------------------------------------------
# engine: choices
# --------------------------------------------------------------------------
def make_engine(db, **kw):
    kw.setdefault("max_rate", 2e6)
    kw.setdefault("threaded", False)
    kw.setdefault("auto_detect", False)
    return T.ScanEngine(db, **kw)


def test_plan_stops():
    plan = T.plan_stops([851.0125e6, 851.5125e6, 860e6, 155.475e6], 2e6)
    assert len(plan) == 3
    for ctr, fl in plan:
        assert all(abs(f - ctr) <= 0.8e6 and abs(f - ctr) >= T.DC_GUARD for f in fl)
    fs, plan = T.choose_rate([851.0125e6, 853.0e6], (2e6, 4e6, 8e6), 8e6)
    assert fs == 4e6 and len(plan) == 1
    fs, plan = T.choose_rate([851.0125e6, 869e6], (2e6, 20e6), 20e6)
    assert fs == 2e6 and len(plan) == 2                   # 18 MHz apart: 2 stops even at 20 Msps


def test_priority_hold_lockout():
    db, s = trunk_db()
    with use_protocols({"LTR": fake_module()}):
        eng = make_engine(db)
        assert isinstance(eng.stop.receivers["LTR"], FakeRx)
        c0 = eng.center
        v1, v2, v3 = c0 + 300e3, c0 + 320e3, c0 + 340e3
        grant(eng, 100, v1, source=1234501)
        run(eng, 1)
        np_ = eng.now_playing()
        assert np_["state"] == "receiving" and np_["name"] == "Fire Dispatch" and np_["unit"] == "1234501"
        assert np_["department"] == "Fire" and np_["tag"] == "Fire Dispatch" and np_["audio"] is True
        # a priority talkgroup takes over
        grant(eng, 200, v2)
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "200" and eng.now_playing()["priority"]
        # another call doesn't take over from priority
        grant(eng, 101, v3)
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "200"
        # hold the talkgroup: the others are ignored even after it ends
        assert eng.hold() is True and "PD Main" in eng.now_playing()["hold"]
        # temporary lockout of the held one: nothing else is allowed while holding
        assert eng.lockout() == "PD Main"
        run(eng, 1)
        assert eng.now_playing()["state"] == "scanning"
        assert eng.hold(False) is False
        run(eng, 1)
        assert eng.now_playing()["tgid"] in ("100", "101")
        # TG 200 stays out for the session even with a new grant
        grant(eng, 200, v2)
        run(eng, 1)
        assert eng.now_playing()["tgid"] != "200"
        eng.unlock_all_temporary()
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "200"
        # permanent lockout goes into the database
        changed = []
        eng.on_db_changed = lambda: changed.append(1)
        eng.lockout(permanent=True)
        assert s.find_talkgroup(200)[1].lockout is True and changed
        eng.close()
        assert len(eng.log) >= 3 and all(r["system"] == "County" for r in eng.log)


def test_id_search_avoid_encrypted_skip_alerts():
    db, s = trunk_db()
    with use_protocols({"LTR": fake_module()}):
        alerts = []
        eng = make_engine(db, on_alert=alerts.append)
        c0 = eng.center
        # unlisted talkgroup: followed with ID search on, shown by number
        grant(eng, 777, c0 + 300e3)
        run(eng, 1)
        assert eng.now_playing()["name"] == "TG 777" and not eng.now_playing()["listed"]
        eng.skip()
        run(eng, 1)
        assert eng.now_playing()["state"] == "scanning"
        assert any(c["tgid"] == "777" for c in eng.snapshot()["calls"])     # still tracked, just skipped
        # unlisted with ID search off: never followed
        s.id_search = False
        grant(eng, 778, c0 + 310e3)
        run(eng, 1)
        assert eng.now_playing()["state"] == "scanning"
        # avoid encrypted
        eng.set_avoid_encrypted(True)
        grant(eng, 101, c0 + 320e3, encrypted=True)
        run(eng, 1)
        assert eng.now_playing()["state"] == "scanning"
        eng.set_avoid_encrypted(False)
        run(eng, 1)
        np_ = eng.now_playing()
        assert np_["tgid"] == "101" and np_["encrypted"] and np_["audio"] is False and "encrypted" in np_["reason"]
        # an audible call takes over from an encrypted one
        grant(eng, 100, c0 + 330e3)
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "100"
        # service type filter
        db.disabled_services.add("Fire Dispatch")
        run(eng, 1)
        assert eng.now_playing()["tgid"] != "100"
        db.disabled_services.clear()
        # alerts: a channel marked alert, and an emergency
        grant(eng, 201, c0 + 340e3)
        grant(eng, 100, c0 + 330e3, kind="grant_update", emergency=True)
        events = eng.tick()
        kinds = [e["kind"] for e in events]
        assert "channel" in kinds and "emergency" in kinds and len(alerts) == len(events)
        # emergency counts as priority
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "100" and eng.now_playing()["emergency"]
        # priority from the button adds an unlisted talkgroup to the database
        s.id_search = True
        grant(eng, 999, c0 + 350e3, emergency=True)
        eng.skip()
        run(eng, 1)
        while eng.now_playing().get("tgid") not in (None, "999"):
            eng.skip()
            run(eng, 1)
        assert eng.now_playing().get("tgid") == "999"
        assert eng.priority() is True
        assert s.find_talkgroup(999)[1].priority and s.find_talkgroup(999)[0].name == "Found while scanning"
        eng.close()


def test_same_control_channel_in_two_lists():
    db, s = trunk_db()
    copy = L.System(name="County (travel copy)", type="LTR", sites=[L.Site(control_channels=[851.0125e6])],
                    departments=[L.Department(name="Extra", channels=[L.Channel(name="Only here", tgid="555")])])
    db.favorites.append(L.FavoritesList(name="Travel", systems=[copy]))
    with use_protocols({"LTR": fake_module()}):
        eng = make_engine(db)
        assert len(eng.watches) == 1 and eng.watches[0].alts == [copy]
        assert len(eng.stop.receivers["LTR"].channels) == 1
        grant(eng, 555, eng.center + 300e3)
        run(eng, 1)
        assert eng.now_playing()["name"] == "Only here" and eng.now_playing()["department"] == "Extra"
        eng.close()


def test_calls_end_and_log_csv():
    db, s = trunk_db()
    with use_protocols({"LTR": fake_module()}), tempfile.TemporaryDirectory() as d:
        eng = make_engine(db, log_dir=d, hang_s=0.5)
        grant(eng, 101, eng.center + 900e3)            # outside the tuning, no retune: shown only
        run(eng, 1)
        np_ = eng.now_playing()
        assert np_["tgid"] == "101" and "outside" in np_["reason"]
        run(eng, int(T.ScanEngine.CALL_GAP_S / 0.02) + 5)  # no more grants: over after CALL_GAP_S
        assert eng.now_playing()["state"] == "scanning" and not eng.snapshot()["calls"]
        # inside the tuning but nothing on the voice channel: over after hang_s, and the system's
        # updates for it right after don't start a new call; a new grant does
        grant(eng, 100, eng.center + 300e3)
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "100"
        run(eng, 30)
        assert eng.now_playing()["state"] == "scanning"
        grant(eng, 100, eng.center + 300e3, kind="grant_update")
        run(eng, 1)
        assert eng.now_playing()["state"] == "scanning" and not eng.snapshot()["calls"]
        grant(eng, 100, eng.center + 300e3)
        run(eng, 1)
        assert eng.now_playing()["tgid"] == "100"
        eng.close()
        files = glob.glob(os.path.join(d, "scanner_calls_*.csv"))
        assert len(files) == 1
        rows = open(files[0], encoding="utf-8").read().splitlines()
        assert rows[0].startswith("date,time,system") and len(rows) == 4, rows
        assert ",101,Fire Tac," in rows[1] and ",100,Fire Dispatch," in rows[2] and rows[2].endswith(",yes,")


# --------------------------------------------------------------------------
# voice
# --------------------------------------------------------------------------
def test_noise_squelch_metric():
    fs, off = 2e6, 300e3
    n = int(fs * 0.02)
    for sig_db, want in ((None, False), (15.0, True)):
        f = T.VoiceFollower(fs, off)
        opened = 0
        for b in range(15):
            x = noise(n)
            if sig_db is not None:
                pn = 1e-4 * 12.5e3 / fs
                x = x + nfm(fs, n, b * n, off, amp=np.sqrt(pn * 10 ** (sig_db / 10)))
            a = f.process(x, b * 0.02)
            opened += f.open
            if not want:
                assert a.size == 0
        assert (opened >= 12) if want else (opened == 0), (sig_db, opened)


def test_analog_voice_follow_and_record():
    db, s = trunk_db()
    s.find_talkgroup(100)[1].record = True
    with use_protocols({"LTR": fake_module()}), tempfile.TemporaryDirectory() as d:
        eng = make_engine(db, record_dir=d, hang_s=0.4)
        fs = eng.fs
        voff = 330e3 if abs(eng.watches[0].offset - 330e3) > 50e3 else -330e3
        vf = eng.center + voff
        on_blocks = 40

        def make(t0, n_):
            b = t0 // n_
            x = noise(n_)
            if b < on_blocks:
                x = x + nfm(fs, n_, t0, voff, tone=1000.0)
            return x
        grant(eng, 100, vf, analog=True, source=42)
        a = run(eng, on_blocks + 40, make=make)
        assert a.size > 0.6 * 48000 * on_blocks * 0.02, a.size
        assert abs(peak_hz(a) - 1000.0) < 30, peak_hz(a)
        assert eng.now_playing()["state"] == "scanning"         # ended after the hang time
        log = list(eng.log)
        assert log and log[0]["tgid"] == "100" and log[0]["followed"] and log[0]["heard_s"] > 0.6
        eng.close()
        wavs = glob.glob(os.path.join(d, "*.wav"))
        assert len(wavs) == 1 and "_County_TG100_Fire Dispatch" in os.path.basename(wavs[0])
        assert os.path.basename(wavs[0])[:10] == time.strftime("%Y-%m-%d")
        with wave.open(wavs[0]) as w:
            assert w.getframerate() == 48000 and abs(w.getnframes() - a.size) < 4800
        assert log[0]["recorded"] == wavs[0]


def test_conventional_scan():
    db = L.ScanDatabase()
    conv = L.System(name="Ops", type="Conventional", departments=[L.Department(name="Ch", channels=[
        L.Channel(name="Quiet", freq=154.1e6, mode="NFM"),
        L.Channel(name="Busy", freq=154.4e6, mode="NFM", alert=True, delay_s=0.4),
        L.Channel(name="Data", freq=154.6e6, mode="DMR")])])
    db.favorites.append(L.FavoritesList(name="F", systems=[conv]))
    eng = make_engine(db)
    assert len(eng.stops) == 1
    fs = eng.fs
    busy = next(w for w in eng.watches if w.channel.name == "Busy")

    def make(t0, n_):
        x = noise(n_)
        if t0 // n_ < 30:
            x = x + nfm(fs, n_, t0, busy.offset, tone=700.0, amp=0.05)
        return x
    a = run(eng, 60, make=make)
    assert a.size > 0.3 * 48000 and abs(peak_hz(a) - 700.0) < 30
    assert any(e for e in eng.log if e["name"] == "Busy")
    assert eng.now_playing()["state"] == "scanning"
    # DMR conventional: shown without audio
    data = next(w for w in eng.watches if w.channel.name == "Data")
    a = run(eng, 5, make=lambda t0, n_: noise(n_) + nfm(fs, n_, t0, data.offset, amp=0.05))
    np_ = eng.now_playing()
    assert np_["name"] == "Data" and np_["audio"] is False and "DMR" in np_["reason"] and a.size == 0
    eng.close()


def test_voice_outside_tuning_retunes_and_returns():
    db, s = trunk_db()
    with use_protocols({"LTR": fake_module()}):
        tuned = []
        state = {"center": None}

        def retune(hz):
            tuned.append(hz)
            state["center"] = hz
        eng = make_engine(db, retune=retune, center_getter=lambda: state["center"], hang_s=0.3, settle_blocks=0)
        state["center"] = eng.center
        home = eng.center
        vf = home + 3e6
        fs = eng.fs
        n = int(fs * 0.02)

        def make(t0, n_):
            x = noise(n_)
            if t0 // n_ < 30:
                x = x + nfm(fs, n_, t0, vf - state["center"], tone=800.0)
            return x
        grant(eng, 100, vf, analog=True)
        a = run(eng, 60, make=make, n=n)
        assert tuned and abs(tuned[0] - vf) < 0.45 * fs and tuned[-1] == home
        assert a.size > 0.3 * 48000 and abs(peak_hz(a) - 800.0) < 30
        assert eng.now_playing()["state"] == "scanning" and eng.center == home
        eng.close()


def test_rotation_between_stops():
    db = L.ScanDatabase()
    a = L.System(name="VHF", type="LTR", sites=[L.Site(control_channels=[155.475e6])])
    b = L.System(name="800", type="LTR", sites=[L.Site(control_channels=[851.0125e6])])
    db.favorites.append(L.FavoritesList(systems=[a, b]))
    with use_protocols({"LTR": fake_module()}):
        tuned = []
        eng = make_engine(db, retune=tuned.append, dwell_s=0.2, settle_blocks=0)
        assert len(eng.stops) == 2
        run(eng, 30)
        assert len(tuned) >= 2 and len(set(round(t) for t in tuned)) == 2
        # hold on a system keeps it on that system's stop
        eng.hold(True, what="system")
        held = eng.stop.center
        tuned.clear()
        run(eng, 30)
        assert all(t == held for t in tuned)
        eng.close()


# --------------------------------------------------------------------------
# protocol detect
# --------------------------------------------------------------------------
def test_auto_detect_p25_and_fake():
    fs = 2e6
    db = L.ScanDatabase()
    p25sys = L.System(name="Mystery A", type="Auto", sites=[L.Site(control_channels=[851.0125e6])])
    fakesys = L.System(name="Mystery B", type="Auto", sites=[L.Site(control_channels=[851.5e6])])
    db.favorites.append(L.FavoritesList(systems=[p25sys, fakesys]))
    with use_protocols({"LTR": fake_module(2000.0)}, only=["P25"]):
        eng = T.ScanEngine(db, max_rate=fs, threaded=False, detect_s=0.6)
        assert len(eng.stops) == 1 and eng.stop.detector is not None
        wa = next(w for w in eng.watches if w.system is p25sys)
        wb = next(w for w in eng.watches if w.system is fakesys)
        sig = np.concatenate([P.p25_modulate(P.example_frames(k), fs, wa.offset, rng=np.random.default_rng(k),
                                             snr_db=25) for k in range(4)])
        t = np.arange(sig.size) / fs
        sig = sig + (0.3 * np.exp(2j * np.pi * (wb.offset + 2000.0) * t)).astype(np.complex64)
        n = int(fs * 0.02)
        for i in range(0, sig.size, n):
            eng.process(sig[i:i + n])
        assert wa.protocol == "P25" and wa.score >= 0.6, (wa.protocol, wa.score, wa.info)
        assert wb.protocol == "LTR" and wb.score >= 0.9
        assert set(eng.stop.receivers) == {"P25", "LTR"}
        snap = eng.snapshot()
        assert {w["protocol"] for w in snap["watches"]} == {"P25", "LTR"}
        assert any(c["tgid"] for c in snap["calls"]) or eng.log       # P25 grants decoded after detection
        eng.close()
    scores = T.detect_protocols(np.zeros(1000, np.complex64), 62.5e3, 0.0, ["P25"])
    assert scores == [("P25", 0.0)]


def test_p25_engine_end_to_end():
    """Real P25 control channel: grants become calls with names and voice frequencies."""
    db, s = trunk_db(typ="P25")
    s.departments[0].channels[0].tgid = "1001"
    with use_protocols({}, only=["P25"]):
        eng = T.ScanEngine(db, max_rate=2e6, threaded=False)
        off = eng.watches[0].offset
        x = np.concatenate([P.p25_modulate(P.example_frames(k), eng.fs, off, rng=np.random.default_rng(k),
                                           snr_db=25) for k in range(4)])
        n = int(eng.fs * 0.02)
        for i in range(0, x.size, n):
            eng.process(x[i:i + n])
        snap = eng.snapshot()
        tgs = {c["tgid"]: c for c in snap["calls"]}
        assert "1001" in tgs and tgs["1001"]["name"] == "Fire Dispatch"
        assert tgs["1001"]["freq"] == 851.00625e6 + 160 * 6.25e3
        assert tgs["2001"]["encrypted"] is True
        assert snap["watches"][0]["locked"] and snap["watches"][0]["info"]["nac"] == 0x293
        eng.close()


def test_p25_voice_follow_if_available():
    try:
        from hackrf_studio.decoders import p25_voice as V
    except Exception:  # noqa: BLE001
        print("p25_voice not available: skipped")
        return
    db, s = trunk_db(typ="P25")
    s.departments[0].channels[0].tgid = "1001"
    with use_protocols({}, only=["P25"]):
        T.ScanEngine._p25v = None
        eng = T.ScanEngine(db, max_rate=4e6, rates=(2e6, 4e6), threaded=False, wide=True)
        fs = eng.fs
        off = eng.watches[0].offset
        cc = np.concatenate([P.p25_modulate(P.example_frames(0), fs, off, rng=np.random.default_rng(k),
                                            snr_db=25) for k in range(8)])
        vo = V.voice_modulate(V.make_call(1001, 1234501, n_ldu=8), fs, 852.00625e6 - eng.center,
                              rng=np.random.default_rng(5), snr_db=25)
        x = cc.copy()
        st = int(0.3 * fs)
        m = min(vo.size, x.size - st)
        x[st:st + m] += vo[:m]
        n = int(fs * 0.02)
        audio = []
        for i in range(0, x.size, n):
            eng.process(x[i:i + n])
            a = eng.take_audio()
            if a is not None:
                audio.append(a)
        a = np.concatenate(audio) if audio else np.zeros(0)
        assert a.size > 0.5 * 48000 and np.abs(a).max() > 0.05
        eng.close()
        assert any(r["tgid"] == "1001" and r["followed"] for r in eng.log)


def test_smartnet_analog_follow_if_available():
    """Real SmartNet control channel (decoders/smartnet.py) granting an analog channel 300 kHz
    away: the engine follows it and plays the NFM audio."""
    sn = T.protocol_module("SmartNet")
    if sn is None or not hasattr(sn, "smartnet_modulate"):
        print("smartnet not available: skipped")
        return
    db = L.ScanDatabase()
    s = L.System(name="Metro", type="SmartNet", sites=[L.Site(control_channels=[851.0125e6])],
                 departments=[L.Department(name="Ops", channels=[L.Channel(name="Ops 1", tgid="2096")])])
    db.favorites.append(L.FavoritesList(systems=[s]))
    with use_protocols({}, only=["SmartNet"]):
        eng = T.ScanEngine(db, max_rate=2e6, threaded=False, hang_s=0.5)
        fs = eng.fs
        cc_off = eng.watches[0].offset
        cmd = 12                                          # 851.0125 + 12 * 25 kHz = 851.3125 MHz
        vf = 851.0125e6 + 25e3 * cmd
        osws = []
        for _ in range(12):
            osws += sn.osw_group_grant(2096, 4101, cmd) + sn.osw_grant_update(2096, cmd) + sn.osw_idle(0x2B1C) * 4
        cc = sn.smartnet_modulate(osws, fs, cc_off, amplitude=0.3, rng=np.random.default_rng(3))
        n = int(fs * 0.02)
        on = int(1.5 * fs)

        def make(t0, n_):
            x = noise(n_)
            if t0 < cc.size:
                seg = cc[t0:t0 + n_]
                x[:seg.size] += seg
            if t0 < on:
                x += nfm(fs, n_, t0, vf - eng.center, tone=600.0)
            return x
        a = run(eng, int(2.6 * fs / n), make=make)
        assert a.size > 0.5 * 48000, a.size
        assert abs(peak_hz(a) - 600.0) < 30
        eng.close()
        r = [x for x in eng.log if x["tgid"] == "2096"]
        assert r and r[0]["name"] == "Ops 1" and r[0]["followed"] and r[0]["unit"] == "4101" and r[0]["freq"] == vf


# --------------------------------------------------------------------------
# control-channel finder
# --------------------------------------------------------------------------
def test_find_carriers_synthetic():
    fs, center = 2e6, 851.3e6
    n = int(fs * 0.02)
    frames = []
    from hackrf_studio.dsp import psd_db
    nfft = 1024
    steady_off, burst_off, wide_off = 250e3, -400e3, 500e3
    cc = P.p25_modulate(P.example_frames(0) * 8, fs, steady_off, amplitude=0.2, rng=np.random.default_rng(1))
    for b in range(40):
        x = noise(n)
        x += cc[b * n:(b + 1) * n] if (b + 1) * n <= cc.size else 0
        if b % 3 == 0:
            x += nfm(fs, n, b * n, burst_off, amp=0.2)
        wide = np.convolve(noise(n + 9, 0.2), np.ones(10) / 10, mode="valid")[:n]     # ~200 kHz wide
        x += (wide * np.exp(2j * np.pi * wide_off * np.arange(n) / fs)).astype(np.complex64)
        frames.append(psd_db(x, nfft))
    found = T.find_carriers(np.array(frames), fs, center)
    assert len(found) == 1, found
    assert abs(found[0]["freq"] - (center + steady_off)) < 3e3 and found[0]["occupancy"] >= 0.9
    steps = T.finder_steps(T.BANDS, 20e6)
    for label, lo, hi in T.BANDS:
        mine = [s for s in steps if s[3] == label]
        assert mine and mine[0][1] <= lo + 61e3 and mine[-1][2] >= hi - 1
    assert len(steps) <= 12


def test_control_channel_finder_end_to_end():
    fs = 2e6
    with use_protocols({}, only=["P25"]):
        f = T.ControlChannelFinder([("test", 850.9e6, 851.6e6)], fs, threaded=False, psd_s=0.4, detect_s=0.6)
        assert len(f.steps) == 1
        ctr = f.first_center
        cc_freq = 851.0125e6
        x = np.concatenate([P.p25_modulate(P.example_frames(k), fs, cc_freq - ctr, amplitude=0.3,
                                           rng=np.random.default_rng(k), snr_db=30) for k in range(6)])
        n = int(fs * 0.02)
        for i in range(0, x.size, n):
            f.process(x[i:i + n] + noise(min(n, x.size - i), 0.003))
            if f.done:
                break
        assert f.done, f.stats()
        res = f.results()
        assert res and res[0]["protocol"] == "P25" and abs(res[0]["freq"] - cc_freq) < 3e3, res
        s = T.system_from_finds(res[:1], "Found")
        assert s.type == "P25" and s.sites[0].control_channels == [cc_freq]


# --------------------------------------------------------------------------
# the tab
# --------------------------------------------------------------------------
def test_view_offscreen():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.trunkscan_view import FinderDialog, RecordDialog, TrunkScannerView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as d:
        settings = QtCore.QSettings(os.path.join(d, "s.ini"), QtCore.QSettings.IniFormat)
        db, s = trunk_db()
        db.path = os.path.join(d, "db.json")
        v = TrunkScannerView(settings, db=db)
        heard = []
        v.audio_sink = heard.append
        alerts = []
        v.alertRaised.connect(alerts.append)
        v.resize(1200, 800)
        v.show()
        app.processEvents()
        assert v.fav_list.count() == 1 and v.tree.topLevelItemCount() == 1
        # import RadioReference talkgroups into the selected system
        p = os.path.join(d, "tg.csv")
        open(p, "w").write("Decimal,Alpha Tag,Tag,Category\n300,EMS 1,EMS Dispatch,EMS\n")
        v.select_id(s.id)
        assert v.import_rr(p, quiet=True) is s and s.find_talkgroup(300)[1].name == "EMS 1"
        # Sentinel import
        fav = write_sentinel(os.path.join(d, "card"))
        assert v.import_sentinel(fav, quiet=True) == 2 and v.fav_list.count() == 3
        assert os.path.exists(db.path)
        # record editor
        ch = s.find_talkgroup(100)[1]
        dlg = RecordDialog(ch, s)
        dlg.w["name"].setText("Fire Main")
        dlg.w["priority"].setChecked(True)
        dlg.apply()
        assert ch.name == "Fire Main" and ch.priority
        site_dlg = RecordDialog(s.sites[0], s)
        site_dlg.w["control_channels"].setPlainText("851.0125, 851.5125")
        site_dlg.apply()
        assert s.sites[0].control_channels == [851.0125e6, 851.5125e6]
        # typed location, then scanning with a fake protocol
        v.loc_off.setChecked(True)
        for i in range(v.fav_list.count()):
            it = v.fav_list.item(i)
            it.setCheckState(QtCore.Qt.Checked if i == 0 else QtCore.Qt.Unchecked)
        with use_protocols({"LTR": fake_module()}):
            eng = v.build_engine(max_rate=2e6, threaded=False)
            eng.auto_detect = False
            v.set_running(eng)
            assert v.scan_btn.isChecked()
            grant(eng, 201, eng.center + 300e3)
            fs = eng.fs
            n = int(fs * 0.02)
            for b in range(10):
                eng.process(noise(n) + nfm(fs, n, b * n, 300e3))
            v._tick()
            assert "PD Records" in v.np_name.text() and heard and alerts
            v.hold_btn.setChecked(True)
            assert eng.hold_target is not None
            v._lockout(False)
            v._tick()
            eng.close()
            v._tick()
            assert v.log_table.rowCount() >= 1
            n_saved = v.save_log(os.path.join(d, "log.csv"))
            assert n_saved >= 1
            v.set_running(None)
            assert not v.scan_btn.isChecked() and v.np_name.text() == "Scanner stopped"
        # finder dialog + add to a new system
        fd = FinderDialog()
        fd.show_results([{"freq": 851.0125e6, "protocol": "P25", "score": 0.9, "snr_db": 20, "width_hz": 9000,
                          "occupancy": 1.0, "band": "800", "state": "control channel"}],
                        {"done": True, "step": 0, "steps": 1, "band": "800", "found": 1})
        assert fd.table.rowCount() == 1
        new = v.add_found_named([{"freq": 851.0125e6, "protocol": "P25"}], "Found test")
        assert new.type == "P25" and any(x is new for _fl, x in db.all_systems())
        f = v.build_finder(2e6, threaded=False)
        assert isinstance(f, T.ControlChannelFinder)
        v.close()
        app.processEvents()


def test_control_channel_store_and_lock():
    """Finds are saved by themselves, survive a restart, and locking scans only that channel."""
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.trunkscan_view import TrunkScannerView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class Finder:
        version, done = 1, False

        def results(self):
            return [{"freq": 855.2126e6, "protocol": "SmartNet", "snr_db": 21.0},
                    {"freq": 856.0e6, "protocol": "", "snr_db": 30.0}]        # a steady carrier, not a control channel

    with tempfile.TemporaryDirectory() as d:
        settings = QtCore.QSettings(os.path.join(d, "s.ini"), QtCore.QSettings.IniFormat)
        db, s = trunk_db()
        db.path = os.path.join(d, "db.json")
        v = TrunkScannerView(settings, db=db)
        starts, stops = [], []
        v.startRequested.connect(lambda: starts.append(1))
        v.stopRequested.connect(lambda: stops.append(1))
        fake = Finder()
        v.set_finder(fake)
        v.set_finder(None)                                   # stopped before the timer ran
        again = L.ScanDatabase.load(db.path)
        assert [(c["freq"], c["protocol"]) for c in again.control_channels] == [(855.2125e6, "SmartNet")]
        db.control_channels[0]["name"] = "County"
        db.remember_control_channel(855.2130e6, "SmartNet", 25.0)            # found again: no second row
        assert len(db.control_channels) == 1 and db.control_channels[0]["name"] == "County"

        # a channel that isn't in the favorites
        v._lock_row(0)
        assert starts == [1] and v.lock_bar.isVisibleTo(v) and v.cc_table.item(0, 0).text()
        eng = v.build_engine(max_rate=2e6, threaded=False)
        assert [w.freq for w in eng.watches] == [855.2125e6] and eng.watches[0].system.type == "SmartNet"
        eng.close()
        assert L.ScanDatabase.load(db.path).cc_lock == 855.2125e6            # still locked after a restart

        # one that is in the favorites keeps its talkgroups, even if locked out or out of range there
        s.sites[0].lockout = True
        cc = s.sites[0].control_channels[0]
        v.lock_cc(cc)
        eng = v.build_engine(max_rate=2e6, threaded=False)
        assert [w.freq for w in eng.watches] == [cc]
        assert eng.watches[0].system.departments is s.departments
        eng.close()
        assert s.sites[0].lockout and len(db.favorites) == 1                 # the favorites are unchanged

        v.set_running(eng)
        v.unlock_cc()                                        # nothing else to scan: stops
        assert db.cc_lock is None and stops == [1] and not v.lock_bar.isVisibleTo(v)
        s.sites[0].lockout = False
        v.lock_cc(855.2125e6)
        n = len(starts)
        v.cc_table.setCurrentCell(0, 1)
        v._forget_cc()                                       # removing the locked one unlocks and scans on
        assert db.cc_lock is None and not db.control_channels and len(starts) == n + 1
        v.set_running(None)
        v.close()
        app.processEvents()


if __name__ == "__main__":
    t0 = time.time()
    names = [k for k in sorted(globals()) if k.startswith("test_")]
    for k in names:
        t = time.time()
        globals()[k]()
        print(f"ok  {k}  ({time.time() - t:.1f} s)")
    print(f"all {len(names)} passed in {time.time() - t0:.1f} s")
