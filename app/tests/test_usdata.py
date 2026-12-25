"""The built-in US station list and the trunk scanner tab that uses it."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hackrf_studio import scanlib as L  # noqa: E402
from hackrf_studio import trunkscan as T  # noqa: E402
from hackrf_studio import usdata as U  # noqa: E402

CHICAGO = (41.88, -87.63)
_data = None


def data() -> U.Stations:
    global _data
    _data = _data or U.Stations()
    return _data


def test_list_is_whole_and_sane():
    d = data()
    assert len(d.states) >= 50 and {"IL", "CA", "TX", "AK", "HI"} <= set(d.states)
    for kind in U.KINDS:
        rows, total = d.search("", [kind], limit=50)
        assert total > 1000, (kind, total)
        for st in rows:
            assert st.kind == kind and st.name and st.freqs
            assert all(20 < f < 1000 for f in st.freqs), st
            assert -90 <= st.lat <= 90 and -180 <= st.lon <= 180


def test_search_near_by_state_text_and_frequency():
    d = data()
    rows, total = d.search("", ["safety"], near=CHICAGO, miles=25)
    assert rows and total >= len(rows)
    miles = [s.miles for s in rows]
    assert miles == sorted(miles) and miles[-1] <= 25
    rows, _ = d.search("", None, state="HI")
    assert rows and all(s.state == "HI" for s in rows)
    rows, _ = d.search("illinois", ["safety"], state="IL")
    assert rows and all("illinois" in f"{s.name} {s.place}".lower() for s in rows)
    f = rows[0].freqs[0]
    assert any(abs(f - x) < 1e-3 for s in d.search(f"{f:.4f}", ["safety"], state="IL")[0] for x in s.freqs)
    assert d.search("no such station zzzz") == ([], 0)


def test_to_system_and_control_bands():
    st = next(s for s in data().search("", ["safety"], state="IL")[0] if len(s.freqs) > 3)
    s = U.to_system(st)
    assert s.trunked and s.name.startswith(st.name)
    assert s.sites[0].control_channels == [round(f * 1e6) for f in st.freqs] or \
        np.allclose(s.sites[0].control_channels, np.array(st.freqs) * 1e6)
    air = data().search("", ["air"], state="IL")[0][0]
    a = U.to_system(air)
    assert not a.trunked and [c.mode for d in a.departments for c in d.channels] == ["AM"] * len(air.freqs)
    freqs = [851.0125e6, 852.5e6, 859.9e6, 154.31e6]
    steps = T.finder_steps(U.control_bands(freqs, 8e6, "x"), 8e6)
    assert all(any(lo <= f <= hi for _c, lo, hi, _n in steps) for f in freqs), steps


def test_ready_lists_added_once_and_off():
    db = L.ScanDatabase()
    n = U.preload(db)
    assert n == len(db.favorites) >= 5
    assert not any(fl.enabled for fl in db.favorites)
    assert all(fl.systems and any(s.departments for s in fl.systems) for fl in db.favorites)
    db2 = L.ScanDatabase.from_dict(db.to_dict())
    db2.favorites.pop()                                  # deleted ones stay deleted
    assert U.preload(db2) == 0 and len(db2.favorites) == n - 1


def test_finder_only_checks_the_listed_frequencies():
    from hackrf_studio.decoders import p25 as P
    fs, wanted, other = 2e6, 851.0125e6, 851.4125e6
    for only, expect in (([wanted], [wanted]), ([851.2e6], [])):
        f = T.ControlChannelFinder([("t", 850.9e6, 851.6e6)], fs, threaded=False, psd_s=0.4, detect_s=0.6, only=only)
        n = int(fs * 0.02)
        x = np.concatenate([sum(P.p25_modulate(P.example_frames(k), fs, c - f.first_center, amplitude=0.2,
                                               rng=np.random.default_rng(k), snr_db=30) for c in (wanted, other))
                            for k in range(6)])
        rng = np.random.default_rng(5)
        for i in range(0, x.size, n):
            b = x[i:i + n]
            f.process((b + 0.003 * (rng.normal(size=b.size) + 1j * rng.normal(size=b.size))).astype(np.complex64))
            if f.done:
                break
        assert f.done
        got = [r["freq"] for r in f.results() if r.get("protocol")]
        assert len(got) == len(expect) and all(abs(a - b) < 3e3 for a, b in zip(got, expect)), got


def test_tab_offscreen():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.trunkscan_view import TrunkScannerView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as d:
        settings = QtCore.QSettings(os.path.join(d, "s.ini"), QtCore.QSettings.IniFormat)
        db = L.ScanDatabase()
        db.path = os.path.join(d, "db.json")
        v = TrunkScannerView(settings, db=db)
        assert v.us_list.data is None                    # nothing is read until the tab is opened
        v.location = lambda: CHICAGO
        v.us_list.location = v.location
        v.show()
        assert v.preload_lists() >= 5 and v.preload_lists() == 0
        v.tabs.setCurrentWidget(v.us_list)
        app.processEvents()
        us = v.us_list
        assert us.table.rowCount() == len(us.shown) > 5 and us.find_btn.isEnabled()

        starts, tuned = [], []
        v.findRequested.connect(lambda: starts.append(1))
        v.tuneRequested.connect(lambda *a: tuned.append(a))
        st = us.selected()[0]
        us.tune_btn.click()
        assert tuned and abs(tuned[0][0] - st.freqs[0] * 1e6) < 1 and st.name in tuned[0][2]
        us.add_btn.click()
        us.add_btn.click()
        mine = [f for f in db.favorites if f.source == "uslist"]
        assert len(mine) == 1 and len(mine[0].systems) == 1       # adding twice keeps one

        class Fake:
            """A finished finder."""
            done, version = True, 1

            def __init__(self, res, station):
                self.res, self.station = res, station

            def stats(self):
                return {"label": "x", "progress": 1.0, "step": 1, "steps": 1, "done": True}

            def results(self):
                return self.res

        us.find_btn.click()
        assert starts == [1]
        f = v.build_finder(8e6, lambda f: None, lambda: 0.0, threaded=False)
        assert f.only == [f * 1e6 for f in st.freqs] and f.station is st
        assert v._finder_station is None
        v.set_finder(Fake([], st))
        v._tick()
        assert "No control channel" in v._find_dlg.progress.text()
        assert db.cc_lock is None
        us.find_btn.click()
        hz = st.freqs[0] * 1e6
        v.set_finder(Fake([{"freq": hz, "protocol": "P25", "snr_db": 20.0, "width_hz": 9e3, "occupancy": 1.0}], st))
        v._tick()
        assert db.cc_lock and abs(db.cc_lock - hz) < 10
        assert st.name in db.control_channels[0]["name"]
        v.set_finder(None)
        v._finder_start([("t", 851e6, 852e6)])                                # an ordinary search looks everywhere again
        assert v.build_finder(8e6, lambda f: None, lambda: 0.0, threaded=False).only is None
        v._find_dlg.hide()
        v.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
