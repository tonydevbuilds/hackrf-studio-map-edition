"""Self-tests for the Alerts and Recordings tabs: the alert rules fed with real trackers
(ADS-B, Remote ID, AIS) and FPV auto-scan hits, watchlist wildcards, the once-per-appearance
cooldown, settings round trips, and offscreen smoke tests of both views (no hardware needed).

    python -m pytest tests      or      python tests/test_alerts.py
"""
import csv
import json
import os
import struct
import sys
import tempfile
import wave

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import adsb  # noqa: E402
from hackrf_studio import alerts as A  # noqa: E402
from hackrf_studio.decoders import remoteid as R  # noqa: E402
from hackrf_studio.decoders.ais import AisTracker  # noqa: E402

HOME = (41.9, -87.6)
T0 = 1_800_000_000.0


def _plane(t, icao, callsign=None, lat=None, lon=None, alt=2000, now=T0):
    if callsign is not None:
        t.handle(adsb.encode_ident(icao, callsign), now)
    if lat is not None:
        t.handle(adsb.encode_position(icao, lat, lon, alt, False), now)
        t.handle(adsb.encode_position(icao, lat, lon, alt, True), now + 0.1)
    if callsign is None and lat is None:
        t.handle(adsb.encode_velocity(icao, 250, 90, 0), now)


def _heard(t, icao, now):
    t.handle(adsb.encode_velocity(icao, 250, 90, 0), now)


def _only(rules_kw=None, **kw):
    r = A.AlertRules(new_drone=False, plane_watch=False, squawk=False, ship_watch=False, fpv=False)
    for k, v in (rules_kw or kw).items():
        setattr(r, k, v)
    return r


# --------------------------------------------------------------------------
# Watchlists and rules
# --------------------------------------------------------------------------
def test_wildcards():
    m = A.wildcard_match
    assert m("N123*", "n123ab") and m("n123*", "N123AB") and m("N123*", "N123")
    assert m("AAL*", "AAL123") and not m("AAL*", "UAL123") and not m("N123*", "XN123AB")
    assert m("A1B2C3", "a1b2c3") and m(" a1b2c3 ", "A1B2C3") and not m("A1B2C3", "A1B2C34")
    assert m("?AL12?", "AAL123") and not m("?AL12?", "AAL1234")
    assert m("*GIVEN", "EVER GIVEN") and m("*express*", "Stena Express One")
    assert m("[AB]", "[ab]") and not m("[AB]", "A")              # only * and ? are special
    assert m("A.B", "a.b") and not m("A.B", "AXB")
    assert not m("", "AAL123") and not m("*", "") and not m("AAL*", None)
    e = A.WatchEntry("aal*", "American")
    assert e.matches("", "AAL9") and e.matches(None, "AAL9") and not e.matches("A1B2C3", "UAL1")
    assert A.first_match([A.WatchEntry("UAL*"), e], "AAL1", "ABCDEF") is e


def test_parse_watchlist():
    text = ("\ufeffCallsign,Note\n# my planes\nN123AB, my neighbour's Cessna\n\n"
            "AAL*;American\nA1B2C3\tmystery jet\t(heard twice)\n\"UAL*\",\"United, all flights\"\n"
            "n123ab,duplicate\n")
    got = A.parse_watchlist(text)
    assert [(e.pattern, e.note) for e in got] == [
        ("N123AB", "my neighbour's Cessna"), ("AAL*", "American"), ("A1B2C3", "mystery jet (heard twice)"),
        ("UAL*", "United, all flights")], got
    assert A.parse_watchlist("") == [] and [e.pattern for e in A.parse_watchlist("ABC\nDEF")] == ["ABC", "DEF"]


def test_rules_json_round_trip():
    r = A.AlertRules(drone_near=True, drone_near_m=250.0, planes=[A.WatchEntry("N123*", "Cessna"),
                     A.WatchEntry("A1B2C3")], ships=[A.WatchEntry("235*", "UK")], low_plane=True,
                     low_plane_km=2.5, low_plane_ft=1500.0, fpv=False, realert_min=30.0)
    s = r.to_json()
    assert isinstance(s, str) and json.loads(s)["planes"][0] == {"pattern": "N123*", "note": "Cessna"}
    assert A.AlertRules.from_json(s) == r
    assert A.AlertRules.from_json("") == A.AlertRules()
    assert A.AlertRules.from_json(None) == A.AlertRules()
    assert A.AlertRules.from_json("{not json") == A.AlertRules()
    assert A.AlertRules.from_json("[1, 2]") == A.AlertRules()
    assert A.AlertRules.from_json(s.encode()) == r
    assert A.AlertRules.from_json(s.split(",")) == r                    # QSettings ini string-list quirk
    odd = A.AlertRules.from_json(json.dumps({"fpv": "false", "drone_near_m": "abc", "low_plane_km": -3,
                                             "planes": ["AAL*", {"pattern": "UAL*"}, {"note": "x"}, 5],
                                             "unknown": 1}))
    assert odd.fpv is False and odd.drone_near_m == 500.0 and odd.low_plane_km == 5.0
    assert [e.pattern for e in odd.planes] == ["AAL*", "UAL*"]


def test_distance():
    assert abs(A.distance_m(0, 0, 1, 0) - 111195) < 10
    assert abs(A.distance_m(41.9, -87.6, 41.9, -87.6)) < 1e-6
    # ADS-B's own nautical-mile distance agrees
    assert abs(A.distance_m(41.9, -87.6, 42.3, -88.1) / 1852 - adsb.haversine_nm(41.9, -87.6, 42.3, -88.1)) < 0.05


# --------------------------------------------------------------------------
# Planes (real AdsbTracker)
# --------------------------------------------------------------------------
def test_watched_plane_once_per_appearance():
    t = adsb.AdsbTracker()
    t.home = HOME
    _plane(t, 0xA1B2C3, "AAL123", 41.95, -87.65, 12000)
    _plane(t, 0xC0FFEE, "UAL9", 41.95, -87.65, 12000)
    e = A.AlertEngine(_only(plane_watch=True, planes=[A.WatchEntry("aal*", "American")]))
    got = e.check(adsb_tracker=t, home=HOME, now=T0 + 1)
    assert len(got) == 1, got
    a = got[0]
    assert a.kind == "plane_watch" and a.key == "A1B2C3" and "AAL123" in a.title and a.severity == "info"
    assert "aal* (American)" in a.detail and "12,000 ft" in a.detail and a.pos is not None
    assert abs(a.pos[0] - 41.95) < 1e-3
    assert e.check(adsb_tracker=t, home=HOME, now=T0 + 2) == []
    # still in the air 20 minutes later (heard all along): no repeat
    for k in range(1, 21):
        _heard(t, 0xA1B2C3, T0 + 60 * k)
        assert e.check(adsb_tracker=t, home=HOME, now=T0 + 60 * k + 1) == [], k
    # gone for 5 minutes, back: still the same appearance
    last = T0 + 1200
    _heard(t, 0xA1B2C3, last + 300)
    assert e.check(adsb_tracker=t, home=HOME, now=last + 301) == []
    # gone for 11 minutes (10 is the default), back: alert again
    last += 300
    assert e.check(adsb_tracker=t, home=HOME, now=last + 120) == []     # silent, and stale for the tracker
    _heard(t, 0xA1B2C3, last + 660)
    got = e.check(adsb_tracker=t, home=HOME, now=last + 661)
    assert len(got) == 1 and got[0].key == "A1B2C3", got


def test_realert_time_is_a_parameter():
    t = adsb.AdsbTracker()
    _plane(t, 0xA1B2C3, "AAL123")
    e = A.AlertEngine(_only(plane_watch=True, planes=[A.WatchEntry("AAL*")]), realert_s=60)
    assert e.realert_s == 60 and e.rules.realert_min == 1
    assert len(e.check(adsb_tracker=t, now=T0 + 1)) == 1
    _heard(t, 0xA1B2C3, T0 + 70)
    assert len(e.check(adsb_tracker=t, now=T0 + 71)) == 1
    e.reset()
    assert len(e.check(adsb_tracker=t, now=T0 + 72)) == 1


def test_watchlist_by_icao_and_late_callsign():
    t = adsb.AdsbTracker()
    _plane(t, 0xABCDEF)                                   # no callsign, no position yet
    e = A.AlertEngine(_only(plane_watch=True, planes=[A.WatchEntry("abcdef", "by hex"), A.WatchEntry("N123*")]))
    got = e.check(adsb_tracker=t, now=T0 + 1)
    assert len(got) == 1 and got[0].title == "Watched plane ABCDEF spotted" and got[0].pos is None
    assert "no position yet" in got[0].detail
    _plane(t, 0x123456, now=T0 + 2)
    assert e.check(adsb_tracker=t, now=T0 + 3) == []      # its callsign isn't known yet
    t.handle(adsb.encode_ident(0x123456, "N123AB"), T0 + 4)
    got = e.check(adsb_tracker=t, now=T0 + 5)
    assert len(got) == 1 and got[0].key == "123456" and "N123AB" in got[0].title, got


def test_emergency_squawks():
    t = adsb.AdsbTracker()
    _plane(t, 0xA1B2C3, "AAL123", 41.95, -87.65, 9000)
    _plane(t, 0x111111, "N1", 41.95, -87.65, 3000)
    _plane(t, 0x222222, "N2", 41.95, -87.65, 3000)
    e = A.AlertEngine(_only(squawk=True))
    assert e.check(adsb_tracker=t, now=T0 + 1) == []      # no squawk decoded: nothing
    t.aircraft["A1B2C3"].squawk = "7700"
    t.aircraft["111111"].squawk = 7500                    # an int works too
    t.aircraft["222222"].squawk = "1200"                  # ordinary VFR code
    got = {a.key: a for a in e.check(adsb_tracker=t, now=T0 + 2)}
    assert set(got) == {"A1B2C3:7700", "111111:7500"}, got
    assert got["A1B2C3:7700"].severity == "critical" and "7700 (emergency)" in got["A1B2C3:7700"].title
    assert "hijack" in got["111111:7500"].title
    _heard(t, 0xA1B2C3, T0 + 3)
    assert e.check(adsb_tracker=t, now=T0 + 4) == []
    t.aircraft["A1B2C3"].squawk = "7600"                  # a new code is a new alert
    _heard(t, 0xA1B2C3, T0 + 5)
    got = e.check(adsb_tracker=t, now=T0 + 6)
    assert len(got) == 1 and got[0].key == "A1B2C3:7600" and got[0].severity == "warning", got
    assert "radio failure" in got[0].title


def test_low_plane_near_home():
    t = adsb.AdsbTracker()
    t.home = HOME
    _plane(t, 0x000001, "LOW1", 41.91, -87.61, 1500)      # ~1.4 km, 1500 ft: yes
    _plane(t, 0x000002, "HIGH", 41.91, -87.61, 30000)     # too high
    _plane(t, 0x000003, "FAR", 42.30, -87.60, 1500)       # ~44 km
    _plane(t, 0x000004, "NOPOS")                          # no position
    e = A.AlertEngine(_only(low_plane=True, low_plane_km=5.0, low_plane_ft=3000.0))
    assert e.check(adsb_tracker=t, now=T0 + 1) == []      # no home: distance rules wait
    got = e.check(adsb_tracker=t, home=HOME, now=T0 + 2)
    assert [a.key for a in got] == ["000001"], got
    assert got[0].title.startswith("Low plane LOW1: 1,500 ft, 1.4 km") and got[0].severity == "warning"
    # flies out of the zone and comes back 3 minutes later: same appearance
    t.handle(adsb.encode_position(0x000001, 42.30, -87.60, 1500, False), T0 + 60)
    t.handle(adsb.encode_position(0x000001, 42.30, -87.60, 1500, True), T0 + 60.1)
    assert e.check(adsb_tracker=t, home=HOME, now=T0 + 61) == []
    t.handle(adsb.encode_position(0x000001, 41.91, -87.61, 1500, False), T0 + 180)
    t.handle(adsb.encode_position(0x000001, 41.91, -87.61, 1500, True), T0 + 180.1)
    assert e.check(adsb_tracker=t, home=HOME, now=T0 + 181) == []
    # out of the zone for 11 minutes, then back: alert again
    t.handle(adsb.encode_position(0x000001, 42.30, -87.60, 1500, False), T0 + 200)
    t.handle(adsb.encode_position(0x000001, 42.30, -87.60, 1500, True), T0 + 200.1)
    for k in range(1, 14):
        _heard(t, 0x000001, T0 + 200 + 60 * k)
        assert e.check(adsb_tracker=t, home=HOME, now=T0 + 201 + 60 * k) == []
    t.handle(adsb.encode_position(0x000001, 41.91, -87.61, 1500, False), T0 + 1000)
    t.handle(adsb.encode_position(0x000001, 41.91, -87.61, 1500, True), T0 + 1000.1)
    assert [a.key for a in e.check(adsb_tracker=t, home=HOME, now=T0 + 1001)] == ["000001"]
    # the limits are read live from the rules
    e.rules.low_plane_ft = 1000.0
    e.reset()
    assert e.check(adsb_tracker=t, home=HOME, now=T0 + 1002) == []


# --------------------------------------------------------------------------
# Drones (real DroneTracker)
# --------------------------------------------------------------------------
def _loc(lat, lon):
    return R.parse_message(R.encode_location(lat, lon, 250, 55, 6.5, 270))


def test_new_drone_and_drone_near_home():
    dt = R.DroneTracker()
    msgs = [R.parse_message(m) for m in (R.encode_basic_id("1581F5FJD123456789AB"),
                                         R.encode_system(41.9005, -87.6005, 200), R.encode_operator_id("FA3OP"))]
    dt.handle(msgs + [_loc(41.901, -87.601)], "C0:11:22:33:44:55", "Bluetooth", -50.0, T0)
    dt.handle([R.parse_message(R.encode_basic_id("FARAWAYDRONE0000001")), _loc(42.2, -87.6)],
              "C0:00:00:00:00:02", "Wi-Fi beacon", -70.0, T0)
    e = A.AlertEngine(_only(new_drone=True, drone_near=True, drone_near_m=500.0))
    got = e.check(drone_tracker=dt, home=HOME, now=T0 + 1)
    kinds = sorted((a.kind, a.key) for a in got)
    assert kinds == [("drone_near", "1581F5FJD123456789AB"), ("new_drone", "1581F5FJD123456789AB"),
                     ("new_drone", "FARAWAYDRONE0000001")], kinds
    a = next(x for x in got if x.kind == "new_drone" and x.key.startswith("1581"))
    assert a.title == "Drone 1581F5FJD12… appeared" and a.severity == "warning"
    assert "ID 1581F5FJD123456789AB" in a.detail and "pilot at 41.90050" in a.detail and "FA3OP" in a.detail
    assert a.pos is not None and abs(a.pos[0] - 41.901) < 1e-6
    near = next(x for x in got if x.kind == "drone_near")
    assert near.severity == "critical" and "of home" in near.title
    dt.handle([_loc(41.9011, -87.6011)], "C0:11:22:33:44:55", "Bluetooth", -50.0, T0 + 30)
    assert e.check(drone_tracker=dt, home=HOME, now=T0 + 31) == []
    # without a home only "new drone" can fire
    e2 = A.AlertEngine(_only(new_drone=False, drone_near=True))
    assert e2.check(drone_tracker=dt, home=None, now=T0 + 31) == []


def test_drone_alerts_once_when_its_serial_arrives_late():
    dt = R.DroneTracker()
    e = A.AlertEngine(_only(new_drone=True), id_grace_s=10.0)
    # position first (keyed by radio address), serial number a few seconds later
    dt.handle([_loc(41.95, -87.6)], "AA:01", "Bluetooth", None, T0)
    assert e.check(drone_tracker=dt, home=HOME, now=T0) == []
    dt.handle([R.parse_message(R.encode_basic_id("SERIALONE0000000001"))], "AA:01", "Bluetooth", None, T0 + 3)
    got = e.check(drone_tracker=dt, home=HOME, now=T0 + 3)
    assert [a.key for a in got] == ["SERIALONE0000000001"], got
    assert e.check(drone_tracker=dt, home=HOME, now=T0 + 20) == []
    # a drone that never sends its serial alerts by address after the grace time ...
    dt.handle([_loc(41.96, -87.6)], "BB:02", "Bluetooth", None, T0 + 30)
    assert e.check(drone_tracker=dt, home=HOME, now=T0 + 30) == []
    dt.handle([_loc(41.96, -87.6)], "BB:02", "Bluetooth", None, T0 + 41)
    got = e.check(drone_tracker=dt, home=HOME, now=T0 + 41)
    assert [a.key for a in got] == ["BB:02"] and "no serial number yet" in got[0].detail, got
    # ... and doesn't alert again when the tracker renames it to its serial
    dt.handle([R.parse_message(R.encode_basic_id("SERIALTWO0000000002"))], "BB:02", "Bluetooth", None, T0 + 45)
    assert "SERIALTWO0000000002" in dt.drones
    assert e.check(drone_tracker=dt, home=HOME, now=T0 + 45) == []
    # the same drone heard on a second radio (Wi-Fi) after the serial is known: still one drone
    dt.handle([R.parse_message(R.encode_basic_id("SERIALTWO0000000002")), _loc(41.96, -87.6)],
              "60:60:1F:00:00:01", "Wi-Fi beacon", None, T0 + 46)
    assert e.check(drone_tracker=dt, home=HOME, now=T0 + 46) == []


def test_stale_things_do_not_alert():
    dt = R.DroneTracker()
    dt.handle([R.parse_message(R.encode_basic_id("OLDDRONE00000000001")), _loc(41.9, -87.6)], "CC:03",
              "Bluetooth", None, T0)
    e = A.AlertEngine(_only(new_drone=True))
    assert e.check(drone_tracker=dt, now=T0 + dt.expire_s + 5) == []   # last heard too long ago
    dt.handle([_loc(41.9, -87.6)], "CC:03", "Bluetooth", None, T0 + 400)
    assert len(e.check(drone_tracker=dt, now=T0 + 401)) == 1            # heard again: it's here now


# --------------------------------------------------------------------------
# Ships (real AisTracker) and FPV
# --------------------------------------------------------------------------
def test_watched_ship():
    t = AisTracker()
    t.handle({"mmsi": 353136000, "type": 1, "lat": 41.95, "lon": -87.55, "speed": 12.5, "course": 90.0}, T0)
    t.handle({"mmsi": 353136000, "type": 5, "name": "EVER GIVEN", "callsign": "H3RC", "destination": "ROTTERDAM",
              "shiptype": 70}, T0 + 1)
    t.handle({"mmsi": 235000001, "type": 1, "lat": 41.95, "lon": -87.55}, T0 + 1)
    e = A.AlertEngine(_only(ship_watch=True, ships=[A.WatchEntry("*given", "the famous one")]))
    got = e.check(ais_tracker=t, home=HOME, now=T0 + 2)
    assert len(got) == 1 and got[0].key == "353136000" and got[0].title == "Watched ship EVER GIVEN spotted"
    assert "ROTTERDAM" in got[0].detail and "the famous one" in got[0].detail and got[0].pos == (41.95, -87.55)
    assert e.check(ais_tracker=t, home=HOME, now=T0 + 3) == []
    e.rules.ships = [A.WatchEntry("235*")]                              # by MMSI prefix (UK)
    got = e.check(ais_tracker=t, home=HOME, now=T0 + 4)
    assert [a.key for a in got] == ["235000001"] and got[0].title == "Watched ship 235000001 spotted"
    e.rules.ship_watch = False
    e.reset()
    assert e.check(ais_tracker=t, home=HOME, now=T0 + 5) == []


def test_fpv_hits():
    hits = [{"time": T0 - 3600, "label": "R1", "hz": 5658e6, "above": 20.0, "standard": "NTSC"}]
    e = A.AlertEngine(_only(fpv=True))
    assert e.check(fpv_hits=hits, now=T0) == []                         # an hour-old hit isn't news
    hits.append({"time": T0, "label": "R1", "hz": 5658e6, "above": 22.0, "standard": "PAL"})
    got = e.check(fpv_hits=hits, now=T0 + 1)
    assert len(got) == 1 and got[0].title == "Live FPV video on R1 (5658 MHz)" and "PAL" in got[0].detail
    assert e.check(fpv_hits=hits, now=T0 + 2) == []
    hits.append({"time": T0 + 40, "label": "R1", "hz": 5658e6, "above": 21.0, "standard": "PAL"})  # cycled back
    hits.append({"time": T0 + 41, "label": "F4", "hz": 5800e6, "above": 15.0, "standard": ""})
    got = e.check(fpv_hits=hits, now=T0 + 42)
    assert [a.key for a in got] == ["5800000000"], got
    hits.append({"time": T0 + 40 + 700, "label": "R1", "hz": 5658e6, "above": 21.0, "standard": "PAL"})
    assert [a.key for a in e.check(fpv_hits=hits, now=T0 + 741)] == ["5658000000"]
    assert e.check(fpv_hits=[{"bad": 1}, {"time": "x", "hz": 1}], now=T0) == []


def test_first_check_alerts_on_what_is_already_there():
    """Documented choice: drones and watched planes present at the first check DO alert."""
    t = adsb.AdsbTracker()
    for i in range(3):
        _plane(t, 0xAA0000 + i, f"AAL{i}")
    e = A.AlertEngine(A.AlertRules(planes=[A.WatchEntry("AAL*")]))
    got = e.check(adsb_tracker=t, now=T0 + 1)
    assert len(got) == 3
    s = A.summarise(got, now=T0 + 1)
    assert s.kind == "several" and s.title.startswith("3 alerts") and "AAL" in s.detail
    assert A.summarise(got[:1]) is got[0] and A.summarise([]) is None
    crit = A.Alert(T0, "squawk", "X squawking 7700", severity="critical", pos=(1.0, 2.0))
    s = A.summarise(got + [crit])
    assert s.severity == "critical" and s.title == "4 alerts: X squawking 7700" and s.pos == (1.0, 2.0)


def test_rules_switched_off_and_empty_inputs():
    t = adsb.AdsbTracker()
    _plane(t, 0xA1B2C3, "AAL123", 41.91, -87.61, 1000)
    t.aircraft["A1B2C3"].squawk = "7700"
    dt = R.DroneTracker()
    dt.handle([R.parse_message(R.encode_basic_id("D0000000000000000001")), _loc(41.9, -87.6)], "x", "Bluetooth",
              None, T0)
    off = A.AlertRules(new_drone=False, plane_watch=False, squawk=False, ship_watch=False, fpv=False,
                       planes=[A.WatchEntry("*")], ships=[A.WatchEntry("*")])
    e = A.AlertEngine(off)
    hits = [{"time": T0, "label": "R1", "hz": 5658e6, "above": 20.0, "standard": ""}]
    assert e.check(adsb_tracker=t, drone_tracker=dt, ais_tracker=AisTracker(), fpv_hits=hits, home=HOME,
                   now=T0 + 1) == []
    assert A.AlertEngine().check(now=T0) == []
    assert A.AlertEngine().check(home=("bad", None), now=T0) == []
    ta = e.test_alert(now=T0)
    assert ta.kind == "test" and ta.what == "Test" and ta.to_dict()["lat"] is None


# --------------------------------------------------------------------------
# Qt views (offscreen)
# --------------------------------------------------------------------------
def _qt():
    try:
        from PySide6 import QtCore, QtWidgets
    except ImportError:          # no Qt here
        return None
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return app, QtCore, QtWidgets


def _settings(QtCore, d):
    return QtCore.QSettings(os.path.join(d, "settings.ini"), QtCore.QSettings.IniFormat)


def test_alerts_view():
    qt = _qt()
    if qt is None:
        return
    app, QtCore, QtWidgets = qt
    from hackrf_studio.alerts_view import AlertsView
    with tempfile.TemporaryDirectory() as d:
        s = _settings(QtCore, d)
        v = AlertsView(s)
        assert isinstance(v.engine, A.AlertEngine) and v.unread == 0
        notes, unread, maps = [], [], []
        v.notify.connect(notes.append)
        v.unreadChanged.connect(unread.append)
        v.showOnMap.connect(lambda la, lo: maps.append((la, lo)))

        a1 = A.Alert(T0, "new_drone", "Drone X appeared", "details 1", "X", (41.9, -87.6), "warning")
        a2 = A.Alert(T0 + 1, "plane_watch", "Watched plane AAL1 spotted", "details 2", "AAAAAA", None, "info")
        v.add_alerts([a1])
        v.add_alerts([a2])
        assert v.table.rowCount() == 2 and v.table.item(0, 1).text().endswith("Watched plane AAL1 spotted")
        assert v.table.item(0, 2).text() == "details 2" and v.alerts() == [a2, a1]
        assert notes == [a1, a2] and v.unread == 2 and unread == [1, 2]
        v.add_alerts([])
        assert len(notes) == 2
        # a batch is one notification, first alert of the batch on top
        b = [A.Alert(T0 + 2, "fpv", f"Feed {i}", "", str(i)) for i in range(3)]
        v.add_alerts(b)
        assert len(notes) == 3 and notes[-1].kind == "several" and notes[-1].title.startswith("3 alerts")
        assert v.table.item(0, 1).text().endswith("Feed 0") and v.unread == 5
        v.mark_read()
        assert v.unread == 0 and unread[-1] == 0
        # double-click: only alerts with a position go to the map
        row_a1 = [x.key for x in v.alerts()].index("X")
        v.table.cellDoubleClicked.emit(row_a1, 1)
        v.table.cellDoubleClicked.emit(0, 1)
        assert maps == [(41.9, -87.6)], maps
        # save, then the 500-row cap
        path = os.path.join(d, "log.csv")
        v.save_log(path)
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert rows[0][0] == "Date and time" and len(rows) == 6 and rows[-1][2] == "Drone X appeared"
        assert rows[-1][5] == "41.900000"
        v.add_alerts([A.Alert(T0 + 3 + i, "test", f"T{i}") for i in range(505)])
        assert v.table.rowCount() == 500 and v.table.item(0, 1).text().endswith("T0")
        v.clear_log()
        assert v.table.rowCount() == 0 and v.unread == 0
        v.test_alert()
        assert v.table.rowCount() == 1 and notes[-1].kind == "test"

        # notification switches are remembered
        assert v.popup_enabled() and v.sound_enabled()
        v.sound_check.setChecked(False)
        assert not v.sound_enabled()
        assert AlertsView.tray_icon(a1) == QtWidgets.QSystemTrayIcon.MessageIcon.Warning

        # rule editor -> engine + settings
        v.drone_near_check.setChecked(True)
        v.drone_near_m.setValue(250)
        v.low_plane_ft.setValue(2000)
        v.planes_edit.add_entries([A.WatchEntry("N123*", "Cessna"), A.WatchEntry("AAL*")])
        lst = os.path.join(d, "ships.csv")
        with open(lst, "w", encoding="utf-8") as f:
            f.write("MMSI,Note\n235000001,ferry\n*GIVEN,\n")
        assert v.ships_edit.import_file(lst) == 2 and v.ships_edit.import_file(lst) == 0
        r = v.engine.rules
        assert r.drone_near and r.drone_near_m == 250 and r.low_plane_ft == 2000
        assert [(e.pattern, e.note) for e in r.planes] == [("N123*", "Cessna"), ("AAL*", "")]
        assert [e.pattern for e in r.ships] == ["235000001", "*GIVEN"]
        v.planes_edit.table.selectRow(1)
        v.planes_edit.remove_selected()
        assert [e.pattern for e in v.engine.rules.planes] == ["N123*"]
        v.planes_edit.table.item(0, 1).setText("Cessna 172")            # editing a cell saves too
        assert v.engine.rules.planes[0].note == "Cessna 172"
        s.sync()
        v2 = AlertsView(_settings(QtCore, d))
        assert v2.engine.rules == v.engine.rules and not v2.sound_enabled() and v2.popup_enabled()
        assert v2.planes_edit.entries()[0].note == "Cessna 172" and v2.drone_near_m.value() == 250
        v2.set_rules(A.AlertRules())
        assert v2.engine.rules == A.AlertRules() and v2.planes_edit.entries() == []

        # check() runs the engine and logs what it finds
        t = adsb.AdsbTracker()
        _plane(t, 0xA1B2C3, "N123AB")
        v.clear_log()
        got = v.check(adsb_tracker=t, now=T0 + 1)
        assert len(got) == 1 and v.table.rowCount() == 1 and "N123AB" in v.table.item(0, 1).text()
        assert v.check(adsb_tracker=object(), now=T0 + 2) == []           # a bad tracker doesn't raise
        v.deleteLater()
        v2.deleteLater()


def _write_wav(path, rate=8000, seconds=0.5):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(rate * seconds))


def _make_folder(d, QtGui):
    base = os.path.join(d, "iq_20261220_101530_100.1000MHz")
    with open(base + ".sigmf-data", "wb") as f:
        f.write(bytes(2 * 2000))                                       # 2000 ci8 samples
    meta = {"global": {"core:datatype": "ci8", "core:sample_rate": 1000.0, "core:version": "1.0.0",
                       "core:hw": "HackRF One", "core:recorder": "HackRF Studio test", "core:description": "x"},
            "captures": [{"core:sample_start": 0, "core:frequency": 100.1e6,
                          "core:datetime": "2026-12-20T10:15:30Z"}], "annotations": []}
    with open(base + ".sigmf-meta", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    _write_wav(os.path.join(d, "audio_20261220_101600_145.5000MHz.wav"))
    img = QtGui.QImage(64, 48, QtGui.QImage.Format_RGB32)
    img.fill(0x336699)
    assert img.save(os.path.join(d, "fpv_snapshot_20261220_101700_5800MHz.png"))
    assert img.save(os.path.join(d, "meteor_20261220_0930_rgb.png"))
    with open(os.path.join(d, "decoder_log.txt"), "w", encoding="utf-8") as f:
        f.write("first line\nsecond line\n")
    os.makedirs(os.path.join(d, "old"))
    with open(os.path.join(d, "old", "capture_433920000Hz.cs8"), "wb") as f:
        f.write(bytes(1000))
    with open(os.path.join(d, "notes.xyz"), "wb") as f:
        f.write(b"?")
    with open(os.path.join(d, ".hidden"), "wb") as f:
        f.write(b"?")
    return base


def test_recording_helpers():
    from hackrf_studio import recordings_view as RV
    assert RV.freq_from_name("iq_20261220_101530_100.1000MHz") == 100.1e6
    assert RV.freq_from_name("fpv_video_20261220_101530_5800MHz.avi") == 5800e6
    assert RV.freq_from_name("x_433.92mhz.wav") == 433.92e6 and RV.freq_from_name("SDR_100100000Hz_IQ.wav") == 100.1e6
    assert RV.freq_from_name("notes.txt") is None
    assert RV.date_from_name("iq_20261220_101530_100.1MHz") is not None and RV.date_from_name("abc") is None
    assert RV.classify("a.sigmf-data") == RV.IQ and RV.classify("A.CS8") == RV.IQ
    assert RV.classify("noaa19_rgb.png") == RV.WEATHER and RV.classify("m2_apid66.png") == RV.WEATHER
    assert RV.classify("fpv_snapshot.png") == RV.PICTURE and RV.classify("x.avi") == RV.VIDEO
    assert RV.classify("ais.txt") == RV.LOG and RV.classify("x.wav") == RV.AUDIO and RV.classify("x.zip") == RV.OTHER
    assert RV.iq_bytes_per_sample("ci8") == 2 and RV.iq_bytes_per_sample("cf32_le") == 8
    assert RV.iq_bytes_per_sample("ri16_le") == 2 and RV.iq_bytes_per_sample("?") is None
    assert RV.fmt_size(20 * 1024 ** 2) == "20.0 MB" and RV.fmt_size(12) == "12 bytes"
    assert RV.fmt_freq(100.1e6) == "100.1 MHz" and RV.fmt_freq(1090e6) == "1090 MHz" and RV.fmt_freq(None) == ""
    assert RV.fmt_rate(10e6) == "10 Msps" and RV.fmt_rate(2.4e6) == "2.4 Msps" and RV.fmt_rate(250e3) == "250 ksps"
    assert RV.fmt_length(12.34) == "12.3 s" and RV.fmt_length(83) == "1:23" and RV.fmt_length(3723) == "1:02:03"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.wav")
        _write_wav(p, 48000, 1.5)
        assert RV.wav_info(p) == (48000, 1, 1.5)
        # a WAV still being written has a zero data size in its header: use the file size
        with open(p, "r+b") as f:
            f.seek(40)
            f.write(struct.pack("<I", 0))
        assert RV.wav_info(p) == (48000, 1, 1.5)
        with open(p, "wb") as f:
            f.write(b"not a wav")
        assert RV.wav_info(p) is None
        from hackrf_studio.avi import MjpegAviWriter
        av = os.path.join(d, "v.avi")
        w = MjpegAviWriter(av, 64, 48, 10.0)
        for _ in range(25):
            w.add_jpeg(b"\xff\xd8" + bytes(100) + b"\xff\xd9")
        w.close()
        assert abs(RV.avi_seconds(av) - 2.5) < 1e-6
        # half a SigMF pair: metadata whose data file is gone
        with open(os.path.join(d, "lost.sigmf-meta"), "w", encoding="utf-8") as f:
            json.dump({"global": {"core:datatype": "cf32_le", "core:sample_rate": 2e6}, "captures": []}, f)
        e = next(x for x in RV.scan_folder(d) if x.name == "lost")
        assert e.kind == RV.IQ and e.rate == 2e6 and e.length is None and not e.playable_iq


def test_recordings_view():
    qt = _qt()
    if qt is None:
        return
    app, QtCore, QtWidgets = qt
    from PySide6 import QtGui

    from hackrf_studio import recordings_view as RV
    with tempfile.TemporaryDirectory() as d:
        rec = os.path.join(d, "HackRF Recordings")
        os.makedirs(rec)
        base = _make_folder(rec, QtGui)
        s = _settings(QtCore, d)
        v = RV.RecordingsView(s, lambda: rec)
        assert v.entries == []                                         # read on first show, or now:
        v.refresh()
        opened, external, trashed, errors = [], [], [], []
        v.openIqRequested.connect(opened.append)
        v._open_external = external.append
        v._show_error = lambda title, text: errors.append(text)

        def trash(p):
            trashed.append(p)
            os.remove(p)
            return True
        v._move_to_trash = trash

        names = {e.name: e for e in v.entries}
        assert v.table.rowCount() == 7 == len(v.entries), sorted(names)
        iq = names["iq_20261220_101530_100.1000MHz"]
        assert iq.kind == RV.IQ and len(iq.files) == 2 and iq.path.endswith(".sigmf-data")
        assert iq.freq == 100.1e6 and iq.rate == 1000.0 and abs(iq.length - 2.0) < 1e-9 and iq.size == 4000 + \
            os.path.getsize(base + ".sigmf-meta")
        wav = names["audio_20261220_101600_145.5000MHz.wav"]
        assert wav.kind == RV.AUDIO and abs(wav.length - 0.5) < 1e-9 and wav.freq == 145.5e6 and wav.rate is None
        assert names["meteor_20261220_0930_rgb.png"].kind == RV.WEATHER
        assert names["fpv_snapshot_20261220_101700_5800MHz.png"].kind == RV.PICTURE
        assert names["decoder_log.txt"].kind == RV.LOG and names["notes.xyz"].kind == RV.OTHER
        raw = names[os.path.join("old", "capture_433920000Hz.cs8")]
        assert raw.kind == RV.IQ and raw.freq == 433.92e6 and raw.rate is None and raw.length is None
        assert "recordings" in v.total_lbl.text() and rec in v.watcher.directories()

        # the table shows the details
        def row_of(path):
            for r in range(v.table.rowCount()):
                if v.table.item(r, 0).data(QtCore.Qt.UserRole) == path:
                    return r
            return -1
        r = row_of(iq.path)
        cells = [v.table.item(r, c).text() for c in range(7)]
        assert cells[:4] == ["iq_20261220_101530_100.1000MHz", "IQ recording", "100.1 MHz", "1 ksps"], cells
        assert cells[5] == "2.0 s" and cells[4].startswith("2026-12-")

        # filter and search
        v.type_combo.setCurrentIndex(v.type_combo.findData(RV.IQ))
        assert v.table.rowCount() == 2
        v.type_combo.setCurrentIndex(0)
        v.search.setText("SNAPSHOT")
        assert v.table.rowCount() == 1
        v.search.setText("")
        assert v.table.rowCount() == 7

        # play / open
        assert v.select_path(iq.path) and v.current_entry() is not None
        assert v.open_act.isEnabled() and v.open_act.text() == "▶ Play"
        assert "Sample rate: 1 ksps" in v.preview_text.text() and "HackRF One" in v.preview_text.text()
        v.open_selected()
        assert opened == [iq.path]
        v.select_path(raw.path)
        v.open_selected()
        assert opened == [iq.path, raw.path]
        png = names["fpv_snapshot_20261220_101700_5800MHz.png"]
        v.select_path(png.path)
        assert v.preview_img.pixmap() is not None and not v.preview_img.pixmap().isNull()
        v.open_selected()
        assert external == [png.path]
        v.copy_paths()
        assert QtWidgets.QApplication.clipboard().text() == QtCore.QDir.toNativeSeparators(png.path)
        v.select_path(names["decoder_log.txt"].path)
        assert "second line" in v.preview_text.text()

        # rename: a SigMF pair moves together, the extension stays
        v.select_path(iq.path)
        v.ask_new_name = lambda e: "my capture.sigmf-data"
        v.rename_selected()
        assert not errors, errors
        new = os.path.join(rec, "my capture")
        assert os.path.exists(new + ".sigmf-data") and os.path.exists(new + ".sigmf-meta")
        assert not os.path.exists(base + ".sigmf-data") and not os.path.exists(base + ".sigmf-meta")
        cur = v.current_entry()
        assert cur is not None and cur.name == "my capture" and cur.freq == 100.1e6   # metadata still read
        wav_e = next(e for e in v.entries if e.kind == RV.AUDIO)
        assert v.rename_entry(wav_e, "my capture") is None                 # different extension: fine
        assert os.path.exists(os.path.join(rec, "my capture.wav"))
        wav_e = next(e for e in v.entries if e.kind == RV.AUDIO)
        log_e = next(e for e in v.entries if e.kind == RV.LOG)
        open(os.path.join(rec, "taken.txt"), "w").close()
        v.refresh()
        assert "already" in (v.rename_entry(log_e, "taken") or "")
        assert "can't contain" in (v.rename_entry(log_e, "a/b") or "")
        assert v.rename_entry(log_e, "decoder_log") is None                # unchanged: nothing to do

        # delete: asks first; a SigMF pair goes to the bin together
        pair = next(e for e in v.entries if e.name == "my capture")
        v.confirm_delete = lambda entries: False
        assert v.delete_entries([pair]) == 0 and os.path.exists(new + ".sigmf-data")
        asked = []
        v.confirm_delete = lambda entries: asked.append([e.name for e in entries]) or True
        v.select_path(pair.path)
        v.delete_selected()
        assert asked == [["my capture"]] and sorted(trashed) == sorted([new + ".sigmf-data", new + ".sigmf-meta"])
        assert not os.path.exists(new + ".sigmf-data") and all(e.name != "my capture" for e in v.entries)
        v._move_to_trash = lambda p: False
        assert v.delete_entries([wav_e]) == 0 and errors and "Recycle Bin" in errors[-1]
        assert os.path.exists(wav_e.path)

        # a file that grows (still recording) is updated in place
        _write_wav(wav_e.path, 8000, 1.0)
        v.refresh()
        r = row_of(wav_e.path)
        assert v.table.item(r, 5).text() == "1.0 s", v.table.item(r, 5).text()
        # an IQ recording still being made: data file, no metadata yet
        with open(os.path.join(rec, "iq_20261221_080000_433.9200MHz.sigmf-data"), "wb") as f:
            f.write(bytes(100))
        v.refresh()
        live = next(e for e in v.entries if e.name == "iq_20261221_080000_433.9200MHz")
        assert live.kind == RV.IQ and live.freq == 433.92e6 and live.rate is None and live.playable_iq
        v.select_path(live.path)
        assert "still recording" in v.preview_text.text()

        # new files show up by themselves while the tab is on screen
        v.show()
        n = v.table.rowCount()
        _write_wav(os.path.join(rec, "audio_20261221_090000_162.0000MHz.wav"))
        deadline = QtCore.QDeadlineTimer(5000)
        while v.table.rowCount() == n and not deadline.hasExpired():
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        assert v.table.rowCount() == n + 1
        v.hide()

        # an empty / missing folder
        v.folder_getter = lambda: os.path.join(d, "nothing here")
        v.refresh()
        assert v.table.rowCount() == 0 and "Nothing here yet" in v.total_lbl.text()
        assert "not created yet" in v.folder_lbl.text()
        v.deleteLater()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
