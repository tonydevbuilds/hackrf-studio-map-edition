"""Scheduled scanning in the Scanner tab (Tony): time windows, the daily hit log, and the radio rules
(never during an update or a firmware write; a scan stopped by hand stays stopped)."""
import csv
import datetime as dt
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

from hackrf_studio.scanner import ScanSchedule, ScanWindow, append_log, log_path, when_text  # noqa: E402

D = dt.datetime


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# --------------------------------------------------------------------------
# the plain timer logic
# --------------------------------------------------------------------------
def test_overnight_window():
    s = ScanSchedule([ScanWindow("22:00", "06:00", "FRS")])
    assert s.active(D(2026, 12, 24, 21, 59)) is None
    run = s.active(D(2026, 12, 24, 23, 0))
    assert run.window.group == "FRS" and run.start == D(2026, 12, 24, 22) and run.end == D(2026, 12, 25, 6)
    assert s.active(D(2026, 12, 25, 5, 59)).start == D(2026, 12, 24, 22)      # still last night's run
    assert s.active(D(2026, 12, 25, 6, 0)) is None
    assert s.next_event(D(2026, 12, 24, 21, 0))[:2] == (D(2026, 12, 24, 22), "start")
    assert s.next_event(D(2026, 12, 24, 23, 0))[:2] == (D(2026, 12, 25, 6), "stop")
    assert s.next_start(D(2026, 12, 24, 23, 0)).start == D(2026, 12, 25, 22)


def test_one_date_and_whole_day():
    s = ScanSchedule([ScanWindow("09:30", "11:00", "Marine", date="2026-12-31")])
    assert s.active(D(2026, 12, 30, 10)) is None
    assert s.active(D(2026, 12, 31, 10)).window.group == "Marine"
    assert s.next_event(D(2027, 1, 1)) is None
    assert s.next_start(D(2026, 12, 24)).start == D(2026, 12, 31, 9, 30)
    day = ScanSchedule([ScanWindow("00:00", "00:00", "All")])            # end = start: 24 hours
    assert day.active(D(2026, 12, 24, 13)).end == D(2026, 12, 25)


def test_overlap_latest_wins_then_the_first_carries_on():
    s = ScanSchedule([ScanWindow("22:00", "06:00", "FRS"), ScanWindow("23:00", "23:30", "Marine")])
    assert s.active(D(2026, 12, 24, 23, 10)).window.group == "Marine"
    t, kind, run = s.next_event(D(2026, 12, 24, 23, 10))
    assert (t, kind, run.window.group) == (D(2026, 12, 24, 23, 30), "start", "FRS")   # FRS picks up again
    assert s.next_start(D(2026, 12, 24, 23, 10)).start == D(2026, 12, 25, 22)       # not counted as new


def test_off_switches_and_saved_text():
    w = ScanWindow("08:00", "09:00", "FRS", enabled=False)
    s = ScanSchedule([w, ScanWindow("10:00", "11:00", "")])                  # no group: never runs
    assert s.active(D(2026, 12, 24, 8, 30)) is None and s.next_event(D(2026, 12, 24)) is None
    w.enabled = True
    assert s.active(D(2026, 12, 24, 8, 30)) is not None
    s.enabled = False
    assert s.active(D(2026, 12, 24, 8, 30)) is None
    back = ScanSchedule.from_json(s.to_json())
    assert back.enabled is False and back.windows == s.windows
    broken = ScanSchedule.from_json('{"windows": [{"start": "25:00", "end": "1", "group": "X"}, '
                                    '{"start": "07:00", "end": "08:00", "group": "Y", "date": "2026-13-01"}, '
                                    '{"start": "07:00", "end": "08:00", "group": "Z"}]}')
    assert [w.group for w in broken.windows] == ["Z"]
    assert ScanSchedule.from_json("not json").windows == [] and ScanSchedule.from_json(None).windows == []
    assert when_text(D(2026, 12, 25, 6), D(2026, 12, 24, 23)) == "tomorrow 06:00"
    assert when_text(D(2026, 12, 24, 22), D(2026, 12, 24, 9)) == "today 22:00"


def test_daily_log_files():
    with tempfile.TemporaryDirectory() as d:
        folder = os.path.join(d, "Scanner logs")
        before = D(2026, 12, 24, 23, 59, 50).timestamp()
        after = D(2026, 12, 25, 0, 0, 5).timestamp()
        append_log(folder, [{"time": before, "note": "Scanning FRS on schedule"},
                            {"time": before, "freq": 462.5625e6, "name": "FRS 1", "mode": "NFM", "snr": 17.6,
                             "duration": 4.2}])
        append_log(folder, [{"time": after, "freq": 467.7125e6, "name": "FRS 22", "mode": "NFM", "snr": 9.0,
                             "duration": 1.0}])
        append_log(folder, [{"time": after + 1, "freq": 462.6e6, "name": "GMRS 17", "mode": "NFM", "snr": 12,
                             "duration": 0}])
        a = _read_csv(log_path(folder, dt.date(2026, 12, 24)))
        b = _read_csv(log_path(folder, dt.date(2026, 12, 25)))
        assert os.path.basename(log_path(folder, dt.date(2026, 12, 24))) == "scan-2026-12-24.csv"
        assert a[0] == ["Time", "MHz", "Channel", "Mode", "Strength (dB)", "Seconds"]
        assert a[1] == ["2026-12-24 23:59:50", "", "Scanning FRS on schedule", "schedule", "", ""]
        assert a[2] == ["2026-12-24 23:59:50", "462.5625", "FRS 1", "NFM", "18", "4"]
        assert len(b) == 3 and b[0][0] == "Time" and b[1][2] == "FRS 22" and b[2][2] == "GMRS 17"


# --------------------------------------------------------------------------
# the Scanner tab
# --------------------------------------------------------------------------
_APP = None


def _app():
    from PySide6 import QtWidgets
    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])     # outlives the widgets
    return _APP


def _groups():
    from hackrf_studio.catalog import Preset
    frs = [Preset(462.5625e6 + 25e3 * i, "NFM", f"FRS {i + 1}") for i in range(7)]
    marine = [Preset(156.8e6, "NFM", "Marine 16"), Preset(156.45e6, "NFM", "Marine 9")]
    return [("FRS", frs), ("Marine", marine)]


def _view(d, busy=lambda: ""):
    """A Scanner tab wired up the way app.py does it (start_scan / stop_scan just run the scanner)."""
    from PySide6 import QtCore
    from hackrf_studio.scanner_view import ScannerView
    _app()
    settings = QtCore.QSettings(os.path.join(d, "s.ini"), QtCore.QSettings.IniFormat)
    v = ScannerView(_groups, settings, log_folder=lambda: os.path.join(d, "Scanner logs"), radio_busy=busy)
    clock = [D(2026, 12, 24, 21, 0)]
    v.clock = lambda: clock[0]
    v.startRequested.connect(v.set_running)
    v.stopRequested.connect(lambda: v.set_running(None))
    notes = []
    v.scheduleNote.connect(notes.append)
    return v, clock, notes


def _plain(label):
    return label.text().replace("<b>", "").replace("</b>", "")


def _rows(d):
    out = []
    for p in sorted(glob.glob(os.path.join(d, "Scanner logs", "scan-*.csv"))):
        out += _read_csv(p)[1:]
    return out


def test_tab_starts_logs_and_stops_on_time():
    with tempfile.TemporaryDirectory() as d:
        v, clock, notes = _view(d)
        v.add_window(ScanWindow("22:00", "06:00", "Marine"))
        assert v.scanner is None and "Next scheduled scan:" in v.sched_next.text() and "today 22:00" in \
            v.sched_next.text()
        clock[0] = D(2026, 12, 24, 22, 0, 2)
        v.schedule_tick()
        sc = v.scanner
        assert sc is not None and v.run_btn.isChecked() and sc.label.startswith("Marine")
        assert {c.name for c in sc.channels} == {"Marine 16", "Marine 9"}
        assert "On now:" in v.sched_next.text() and "scanning" in v.sched_next.text()
        # two hits: one finished, one the scanner is still on
        t = D(2026, 12, 24, 23, 15).timestamp()
        h1 = {"time": t, "freq": 156.8e6, "name": "Marine 16", "mode": "NFM", "snr": 21.0, "duration": 6.0}
        h2 = {"time": t + 30, "freq": 156.45e6, "name": "Marine 9", "mode": "NFM", "snr": 11.0, "duration": 1.0}
        sc._new_hits += [h1, h2]
        sc._hit = h2
        v.refresh()
        assert v.table.rowCount() == 2
        assert [r[2] for r in _rows(d) if r[3] == "NFM"] == ["Marine 16"]          # h2 not finished yet
        h2["duration"] = 9.0
        clock[0] = D(2026, 12, 25, 6, 0, 1)
        v.schedule_tick()
        assert v.scanner is None and not v.run_btn.isChecked()
        rows = _rows(d)
        hits = [r for r in rows if r[3] == "NFM"]
        assert [(r[1], r[2], r[4], r[5]) for r in hits] == [("156.8000", "Marine 16", "21", "6"),
                                                             ("156.4500", "Marine 9", "11", "9")]
        said = " | ".join(r[2] for r in rows if r[3] == "schedule")
        assert "Scanning Marine on schedule until 06:00" in said and "scheduled scan of Marine ended" in said
        assert any("ended" in n for n in notes)
        assert "Next scheduled scan: today 22:00 to 06:00, Marine" in _plain(v.sched_next)
        # the windows are kept in the settings
        from hackrf_studio.scanner_view import ScannerView
        again = ScannerView(_groups, v.settings)
        assert again.schedule.windows == [ScanWindow("22:00", "06:00", "Marine")]


def test_never_during_update_or_firmware_then_starts():
    with tempfile.TemporaryDirectory() as d:
        why = ["the app is updating, or the radio's firmware is being read or written"]
        v, clock, notes = _view(d, busy=lambda: why[0])
        v.add_window(ScanWindow("22:00", "23:00", "FRS"))
        clock[0] = D(2026, 12, 24, 22, 0)
        for k in range(3):
            clock[0] += dt.timedelta(seconds=5)
            v.schedule_tick()
        assert v.scanner is None and not v.run_btn.isChecked()
        assert len([n for n in notes if n.startswith("Waiting to scan FRS")]) == 1        # logged once
        assert "waiting" in v.sched_next.text()
        why[0] = ""                                         # the firmware write finished
        v.schedule_tick()
        assert v.scanner is not None and v.scanner.label.startswith("FRS")


def test_hand_stop_is_left_alone_until_the_next_window():
    with tempfile.TemporaryDirectory() as d:
        v, clock, notes = _view(d)
        v.add_window(ScanWindow("08:00", "09:00", "FRS"))
        clock[0] = D(2026, 12, 24, 8, 0)
        v.schedule_tick()
        assert v.scanner is not None
        v.run_btn.setChecked(False)                         # Stop scanning, pressed by hand
        assert v.scanner is None and any("stopped by hand" in n for n in notes)
        clock[0] = D(2026, 12, 24, 8, 30)
        v.schedule_tick()
        assert v.scanner is None and "stopped by hand" in v.sched_next.text()
        v.run_btn.setChecked(True)                          # scanning by hand now: not the schedule's
        clock[0] = D(2026, 12, 24, 9, 0)
        v.schedule_tick()
        assert v.scanner is not None                        # the schedule doesn't stop a scan it didn't start
        v.run_btn.setChecked(False)
        clock[0] = D(2026, 12, 25, 8, 0, 3)                 # next morning's window starts again
        v.schedule_tick()
        assert v.scanner is not None


def test_takes_over_a_scan_and_comes_back_after_a_reset():
    with tempfile.TemporaryDirectory() as d:
        v, clock, notes = _view(d)
        v.select("FRS")
        v.run_btn.setChecked(True)                          # scanning FRS by hand
        mine = v.scanner
        v.add_window(ScanWindow("10:00", "11:00", "Marine"))
        clock[0] = D(2026, 12, 24, 10, 0)
        v.schedule_tick()
        assert v.scanner is not mine and v.scanner.label.startswith("Marine")      # taken over, like Scan
        v.set_running(None)                                 # the app stopped it (another mode, a reset...)
        assert any("stopped early" in n for n in notes)
        clock[0] += dt.timedelta(minutes=5)
        v.schedule_tick()
        assert v.scanner is None                            # someone else has the radio: not taken back
        v.run_btn.setChecked(True)                          # Reset radio starts the same scan again
        assert v.scanner is not None and any(n.startswith("Scanning again: Marine") for n in notes)
        clock[0] = D(2026, 12, 24, 11, 0)
        v.schedule_tick()
        assert v.scanner is None                            # and the schedule still stops it on time


def test_failed_start_is_quiet_and_retried():
    from PySide6 import QtWidgets
    with tempfile.TemporaryDirectory() as d:
        v, clock, notes = _view(d)
        v.startRequested.disconnect()
        tries = []

        def cant_start(_sc):                                # like start_scan with the HackRF unplugged
            tries.append(1)
            QtWidgets.QMessageBox.warning(v, "Can't start", "No HackRF found.")
            v.set_running(None)
        v.startRequested.connect(cant_start)
        shown = []
        real = QtWidgets.QMessageBox.warning
        QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: shown.append(a))
        try:
            v.add_window(ScanWindow("01:00", "05:00", "FRS"))
            clock[0] = D(2026, 12, 25, 1, 0)
            v.schedule_tick()
            clock[0] += dt.timedelta(seconds=30)
            v.schedule_tick()                               # too soon to try again
            assert len(tries) == 1 and not shown and not v.run_btn.isChecked()
            assert any("No HackRF found." in n and "every minute" in n for n in notes)
            clock[0] += dt.timedelta(seconds=31)
            v.startRequested.disconnect()
            v.startRequested.connect(v.set_running)         # plugged back in
            v.schedule_tick()
            assert v.scanner is not None
        finally:
            QtWidgets.QMessageBox.warning = real


def test_missing_group_is_skipped_and_marked():
    with tempfile.TemporaryDirectory() as d:
        v, clock, notes = _view(d)
        v.add_window(ScanWindow("10:00", "11:00", "Gone"))
        assert "not in the frequency list" in v.sched_table.item(0, 2).text()
        clock[0] = D(2026, 12, 24, 10, 0)
        v.schedule_tick()
        assert v.scanner is None and any(n.startswith("Skipped the 10:00 scan of Gone") for n in notes)
        v.sched_box.setChecked(False)                       # paused: nothing runs, the logs still open
        assert not v.schedule.enabled and v.sched_logs_btn.isEnabled() and "paused" in v.sched_next.text()
        assert v.schedule.active(D(2026, 12, 24, 10, 30)) is None


def test_window_dialog_round_trip():
    from hackrf_studio.scanner_view import WindowDialog
    _app()
    w = ScanWindow("21:30", "05:15", "Marine", date="2026-12-31", enabled=False)
    dlg = WindowDialog(None, ["FRS", "Marine"], w)
    assert dlg.scan_window() == w
    dlg.days.setCurrentIndex(0)
    assert dlg.scan_window().date == "" and not dlg.date.isEnabled()


def test_main_window_never_scans_during_update():
    from PySide6 import QtWidgets
    from hackrf_studio.scanner import Scanner
    _app()
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No)
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok)
    from hackrf_studio.app import MainWindow
    w = MainWindow()
    v = w.scanner_view
    saved = w.settings.value("scan_schedule")
    try:
        with tempfile.TemporaryDirectory() as d:
            w.dir_edit.setText(d)
            w.src_combo.setCurrentIndex(w.src_combo.findData("sim"))
            clock = [D(2026, 12, 24, 21, 0)]
            v.clock = lambda: clock[0]
            v.schedule.windows = []
            groups = v.group_names()
            assert groups
            v.add_window(ScanWindow("22:00", "23:00", groups[0]))
            w._set_updating(True)
            clock[0] = D(2026, 12, 24, 22, 0)
            v.schedule_tick()
            assert w.engine.source is None and w.engine.scanner is None and v.scanner is None
            w.start_scan(Scanner(v.channels(), "by hand"))     # the Scan button is guarded too
            assert w.engine.source is None and w.engine.scanner is None
            w._set_updating(False)
            v.schedule_tick()                                  # the update is over: the schedule runs
            assert w.engine.scanner is not None and w.engine.scanner is v.scanner
            assert w._current_mode() == ("scan",)              # so Reset radio scans again afterwards
            clock[0] = D(2026, 12, 24, 23, 0)
            v.schedule_tick()
            assert w.engine.scanner is None and v.scanner is None
            assert glob.glob(os.path.join(d, "Scanner logs", "scan-2026-12-24.csv"))
            w.start_btn.setChecked(False)
    finally:
        if saved is None:
            w.settings.remove("scan_schedule")
        else:
            w.settings.setValue("scan_schedule", saved)
        w.close()


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
    print("all passed")
