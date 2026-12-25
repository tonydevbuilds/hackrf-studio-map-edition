"""Trunk scanner tab: scans favorites lists of trunked systems and conventional channels like a
digital scanner, with a big "now playing" display, Hold / Lockout / Priority / Skip / Record,
location control, a database editor, Sentinel and RadioReference import, a control-channel
finder and the activity log.  Receive only; encrypted calls are shown, never decrypted.

The app owns the radio.  Wiring (see trunkscan.py for the engine):

* startRequested()  -> app: eng = view.build_engine(max_rate, rates, retune, center_getter,
                       record_dir, log_dir); tune to eng.center at eng.fs (gains trunkscan.GAINS);
                       engine.extra = eng; view.set_running(eng).  build_engine raises ValueError
                       with a plain-words reason when there is nothing to scan.
* stopRequested()   -> app stops engine.extra, then view.set_running(None).
* findRequested()   -> app: f = view.build_finder(fs, retune, center_getter); tune to f.first_center;
                       engine.extra = f; view.set_finder(f).   findStopRequested() -> stop it, set_finder(None).
* tuneRequested(Hz, mode, name) -> app leaves the scanner and listens to that frequency.
* alertRaised(dict) -> app's alert pop-up / sound.
* view.audio_sink   =  callable(np.ndarray 48 kHz float32), e.g. AudioOutput.write.
* view.location_provider = callable() -> (lat, lon) | None (the app's GPS fix or Map-tab home).
The view's own timer (5 Hz) calls the engine's tick()/take_audio() and refreshes itself.
"""
from __future__ import annotations

import datetime as _dt
import csv
import html
import os

from PySide6 import QtCore, QtGui, QtWidgets

from . import scanlib as L
from . import sentinel_import as SI
from . import trunkscan as T
from . import usdata as U
from .usdata_view import UsListView

INTRO = ("<b>Trunk scanner</b>: listens to your favorites the way a digital scanner does: trunked "
         "systems (P25, SmartNet, EDACS, LTR, MPT 1327, DMR, NXDN...) and conventional channels. It "
         "follows calls to their voice channel, plays analog and P25 Phase 1 voice, shows the talkgroup, "
         "radio ID and time, and logs every call. Encrypted calls are only shown as encrypted. Receive only.")

LOG_COLS = ["Time", "System", "Department", "Talkgroup", "Name", "Unit", "Frequency (MHz)", "Length (s)",
            "Heard", "Recording"]
WATCH_COLS = ["Frequency (MHz)", "System", "Site / channel", "Protocol", "State", "Signal (dB)", "Messages"]
CC_COLS = ["", "Frequency (MHz)", "Type", "Name", "Signal (dB)", "Last found"]
FIND_COLS = ["Frequency (MHz)", "Protocol", "Score", "Signal (dB)", "Width (kHz)", "Steady", "Band", "State"]
MAX_LOG_ROWS = 1000
ID_ROLE = QtCore.Qt.UserRole + 1


def _ts(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t)).strftime("%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _mhz(f) -> str:
    return f"{float(f) / 1e6:.5f}" if f else ""


def _item(text, sort=None) -> QtWidgets.QTableWidgetItem:
    it = QtWidgets.QTableWidgetItem(str(text))
    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
    if sort is not None:
        it.setData(QtCore.Qt.UserRole, sort)
    return it


def _table(cols) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.horizontalHeader().setStretchLastSection(True)
    t.setAlternatingRowColors(True)
    return t


def _badge(text, color) -> QtWidgets.QLabel:
    lb = QtWidgets.QLabel(text)
    lb.setStyleSheet(f"QLabel {{ background: {color}; color: white; border-radius: 4px; padding: 2px 8px; "
                     "font-weight: bold; }")
    lb.setVisible(False)
    return lb


# --------------------------------------------------------------------------
# Record editor
# --------------------------------------------------------------------------
def _parse_mhz_list(text: str) -> list[float]:
    out = []
    for tok in text.replace(";", ",").replace("\n", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        f = L._freq_hz(tok)
        if f <= 0:
            raise ValueError(f"'{tok}' isn't a frequency")
        out.append(f)
    return out


class RecordDialog(QtWidgets.QDialog):
    """Edits one Favorites list / System / Site / Department / Channel in place."""

    def __init__(self, obj, system: L.System | None = None, parent=None):
        super().__init__(parent)
        self.obj = obj
        self.system = system
        self.setWindowTitle(f"Edit {type(obj).__name__.replace('FavoritesList', 'favorites list').lower()}")
        f = QtWidgets.QFormLayout(self)
        self.w: dict = {}

        def line(key, label, text):
            e = QtWidgets.QLineEdit(str(text))
            f.addRow(label, e)
            self.w[key] = e

        def check(key, label, val):
            c = QtWidgets.QCheckBox(label)
            c.setChecked(bool(val))
            f.addRow("", c)
            self.w[key] = c

        def combo(key, label, items, cur):
            c = QtWidgets.QComboBox()
            c.addItems(items)
            c.setEditable(key == "tag")
            i = c.findText(cur)
            if i >= 0:
                c.setCurrentIndex(i)
            elif cur:
                c.setEditText(cur)
            f.addRow(label, c)
            self.w[key] = c

        def loc(o):
            line("lat", "Latitude", "" if o.lat is None else o.lat)
            line("lon", "Longitude", "" if o.lon is None else o.lon)
            line("range_mi", "Range (miles, 0 = everywhere)", o.range_mi or 0)

        o = obj
        line("name", "Name", o.name)
        if isinstance(o, L.FavoritesList):
            check("enabled", "Scan this list", o.enabled)
        elif isinstance(o, L.System):
            combo("type", "Type", L.SYSTEM_TYPES, o.type)
            line("sys_id", "System id / NAC (optional)", o.sys_id)
            check("id_search", "ID search: also follow talkgroups that aren't listed", o.id_search)
            check("avoid_encrypted", "Skip encrypted calls on this system", o.avoid_encrypted)
            check("lockout", "Locked out (don't scan)", o.lockout)
            line("avoid_tgids", "Talkgroups locked out (not listed)", ", ".join(o.avoid_tgids))
        elif isinstance(o, L.Site):
            ed = QtWidgets.QPlainTextEdit(", ".join(f"{x / 1e6:.5f}" for x in o.control_channels))
            ed.setMaximumHeight(70)
            f.addRow("Control channels (MHz)", ed)
            self.w["control_channels"] = ed
            loc(o)
            line("nac", "NAC / colour code (optional)", o.nac)
            check("lockout", "Locked out (don't scan)", o.lockout)
        elif isinstance(o, L.Department):
            loc(o)
            check("lockout", "Locked out (don't scan)", o.lockout)
        elif isinstance(o, L.Channel):
            trunked = system is not None and system.trunked
            if trunked:
                line("tgid", "Talkgroup", o.tgid)
            else:
                line("freq", "Frequency (MHz)", f"{o.freq / 1e6:.5f}" if o.freq else "")
                combo("mode", "Mode", L.CHANNEL_MODES, o.mode)
                line("tone", "Tone / NAC (note)", o.tone)
                line("delay_s", "Stay after the signal stops (s)", o.delay_s)
            combo("tag", "Service type", [""] + L.SERVICE_NAMES, o.tag)
            check("priority", "Priority", o.priority)
            check("lockout", "Locked out (avoid)", o.lockout)
            check("record", "Record every call", o.record)
            check("alert", "Alert when it's active", o.alert)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _val(self, key):
        w = self.w[key]
        if isinstance(w, QtWidgets.QCheckBox):
            return w.isChecked()
        if isinstance(w, QtWidgets.QComboBox):
            return w.currentText().strip()
        if isinstance(w, QtWidgets.QPlainTextEdit):
            return w.toPlainText()
        return w.text().strip()

    def apply(self) -> None:
        """Copies the form into the record; ValueError with a reason if something is wrong."""
        o = self.obj
        vals = {k: self._val(k) for k in self.w}
        if "control_channels" in vals:
            vals["control_channels"] = _parse_mhz_list(vals["control_channels"])
        if "freq" in vals:
            f = L._freq_hz(vals["freq"])
            if f <= 0:
                raise ValueError("Enter the frequency in MHz, e.g. 154.430")
            vals["freq"] = f
        if "tgid" in vals:
            vals["tgid"] = L.norm_tgid(vals["tgid"])
            if not vals["tgid"]:
                raise ValueError("Enter the talkgroup number")
        if "avoid_tgids" in vals:
            vals["avoid_tgids"] = [L.norm_tgid(t) for t in vals["avoid_tgids"].replace(";", ",").split(",") if t.strip()]
        for k in ("lat", "lon"):
            if k in vals:
                vals[k] = float(vals[k]) if vals[k] else None
        for k in ("range_mi", "delay_s"):
            if k in vals:
                vals[k] = float(vals[k] or 0)
        if "lat" in vals and (vals["lat"] is None) != (vals["lon"] is None):
            raise ValueError("Give both latitude and longitude, or neither")
        for k, v in vals.items():
            setattr(o, k, v)
        if hasattr(o, "_fix"):
            o._fix()

    def _ok(self):
        try:
            self.apply()
        except ValueError as e:
            QtWidgets.QMessageBox.information(self, "Check the values", str(e))
            return
        self.accept()


# --------------------------------------------------------------------------
# Control-channel finder dialog
# --------------------------------------------------------------------------
class FinderDialog(QtWidgets.QDialog):
    startRequested = QtCore.Signal(list)          # [(label, lo, hi)]
    stopRequested = QtCore.Signal()
    addRequested = QtCore.Signal(list)            # [result dicts]
    lockRequested = QtCore.Signal(dict)           # one result dict

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Find control channels")
        self.resize(760, 480)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(
            "Sweeps the usual trunking bands at the radio's widest setting, looks for carriers that are on all "
            "the time and narrow (control channels never stop), then listens to each to tell which protocol it "
            "speaks. Takes about 2 s per step. The normal radio view pauses meanwhile.\n"
            "Control channels it recognizes are saved by themselves in the Control channels list."))
        row = QtWidgets.QHBoxLayout()
        self.bands = []
        for label, lo, hi in T.BANDS:
            c = QtWidgets.QCheckBox(label)
            c.setChecked(True)
            row.addWidget(c)
            self.bands.append((c, (label, lo, hi)))
        v.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("▶ Search")
        self.start_btn.setCheckable(True)
        self.start_btn.toggled.connect(self._toggled)
        self.progress = QtWidgets.QLabel("")
        row.addWidget(self.start_btn)
        row.addWidget(self.progress, 1)
        v.addLayout(row)
        self.table = _table(FIND_COLS)
        self.table.setSortingEnabled(False)
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("Add selected to a new system")
        self.add_btn.clicked.connect(self._add)
        self.lock_btn = QtWidgets.QPushButton("🔒 Lock onto selected")
        self.lock_btn.setToolTip("Stop searching and listen to just this control channel")
        self.lock_btn.clicked.connect(self._lock)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._lock())
        row.addStretch(1)
        row.addWidget(self.lock_btn)
        row.addWidget(self.add_btn)
        v.addLayout(row)
        self._results: list[dict] = []

    def chosen_bands(self) -> list:
        return [b for c, b in self.bands if c.isChecked()]

    def _toggled(self, on: bool):
        if on:
            bands = self.chosen_bands()
            if not bands:
                self.set_running(False)
                return
            self.startRequested.emit(bands)
        else:
            self.stopRequested.emit()

    def set_running(self, on: bool):
        self.start_btn.blockSignals(True)
        self.start_btn.setChecked(on)
        self.start_btn.setText("■ Stop" if on else "▶ Search")
        self.start_btn.blockSignals(False)

    def show_results(self, results: list[dict], stats: dict | None = None):
        self._results = results
        t = self.table
        t.setRowCount(len(results))
        for r, d in enumerate(results):
            cells = [_mhz(d["freq"]), d.get("protocol", ""), "" if d.get("score") is None else f"{d['score']:.2f}",
                     f"{d['snr_db']:.0f}", f"{d['width_hz'] / 1e3:.1f}", f"{d['occupancy'] * 100:.0f}%",
                     d.get("band", ""), d.get("state", "")]
            for c, val in enumerate(cells):
                t.setItem(r, c, _item(val))
        if stats:
            done = stats.get("done")
            self.progress.setText("Done." if done else
                                  f"Step {stats['step'] + 1} of {stats['steps']}: {stats['band']}. "
                                  f"{stats['found']} steady carriers so far.")

    def _lock(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        chosen = [self._results[r] for r in rows if r < len(self._results)]
        if not chosen:
            chosen = [d for d in self._results if d.get("protocol")][:1]      # the strongest match
        if not chosen:
            QtWidgets.QMessageBox.information(self, "Find control channels", "Select a row first.")
            return
        self.lockRequested.emit(chosen[0])

    def _add(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        chosen = [self._results[r] for r in rows if r < len(self._results)]
        if not chosen:
            chosen = [d for d in self._results if d.get("protocol")]
        if not chosen:
            QtWidgets.QMessageBox.information(self, "Find control channels", "Select one or more rows first.")
            return
        self.addRequested.emit(chosen)


# --------------------------------------------------------------------------
# The tab
# --------------------------------------------------------------------------
class TrunkScannerView(QtWidgets.QWidget):
    startRequested = QtCore.Signal()
    stopRequested = QtCore.Signal()
    findRequested = QtCore.Signal()
    findStopRequested = QtCore.Signal()
    alertRaised = QtCore.Signal(dict)
    dbChanged = QtCore.Signal()
    tuneRequested = QtCore.Signal(float, str, str)      # Hz, mode, name

    def __init__(self, settings: QtCore.QSettings, db: L.ScanDatabase | None = None, db_path: str | None = None,
                 parent=None):
        super().__init__(parent)
        self.settings = settings
        self.db = db if db is not None else L.ScanDatabase.load(db_path)
        self.engine: T.ScanEngine | None = None
        self.finder: T.ControlChannelFinder | None = None
        self.audio_sink = None
        self.location_provider = None
        self._log_version = -1
        self._finder_bands: list = []
        self._finder_station: U.Station | None = None       # the next finder looks only for this one's
        self._log_dir: str | None = None
        self._find_dlg: FinderDialog | None = None
        self._finder_version = -1

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        intro = QtWidgets.QLabel(INTRO)
        intro.setWordWrap(True)
        v.addWidget(intro)
        v.addWidget(self._build_display())
        v.addLayout(self._build_buttons())
        self.resync_bar = QtWidgets.QWidget()
        rb = QtWidgets.QHBoxLayout(self.resync_bar)
        rb.setContentsMargins(0, 0, 0, 0)
        self.resync_label = QtWidgets.QLabel("")
        self.resync_btn = QtWidgets.QPushButton("Re-sync")
        self.resync_btn.clicked.connect(self.resync)
        rb.addWidget(self.resync_label, 1)
        rb.addWidget(self.resync_btn)
        self.resync_bar.setVisible(False)
        v.addWidget(self.resync_bar)
        self.lock_bar = QtWidgets.QWidget()
        lb = QtWidgets.QHBoxLayout(self.lock_bar)
        lb.setContentsMargins(0, 0, 0, 0)
        self.lock_label = QtWidgets.QLabel("")
        unlock = QtWidgets.QPushButton("🔓 Unlock")
        unlock.setToolTip("Go back to scanning the ticked favorites lists")
        unlock.clicked.connect(self.unlock_cc)
        lb.addWidget(self.lock_label, 1)
        lb.addWidget(unlock)
        v.addWidget(self.lock_bar)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(self._build_left())
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_log(), "Activity log")
        self.tabs.addTab(self._build_watch(), "Being watched")
        self.tabs.addTab(self._build_db(), "Systems && channels")
        self.cc_tab = self._build_cc()
        self.tabs.addTab(self.cc_tab, "Control channels")
        self.us_list = UsListView(settings, self._any_location)
        self.us_list.findRequested.connect(self.find_station)
        self.us_list.addRequested.connect(self.add_stations)
        self.us_list.tuneRequested.connect(self.tuneRequested)
        self.tabs.addTab(self.us_list, "US list")
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 3)
        v.addWidget(split, 1)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self._resync_timer = QtCore.QTimer(self)
        self._resync_timer.setInterval(30000)
        self._resync_timer.timeout.connect(self.check_resync)
        self._resync_timer.timeout.connect(self.check_location)
        self._resync_timer.start()
        self.reload()
        self.check_resync()
        self.show_now_playing(None)

    # ---- building --------------------------------------------------------------------------
    def _build_display(self) -> QtWidgets.QWidget:
        box = QtWidgets.QFrame()
        box.setFrameShape(QtWidgets.QFrame.StyledPanel)
        box.setStyleSheet("QFrame { background: #101820; } QLabel { color: #e8f0f8; }")
        g = QtWidgets.QGridLayout(box)
        self.np_system = QtWidgets.QLabel("")
        self.np_dept = QtWidgets.QLabel("")
        self.np_name = QtWidgets.QLabel("Scanner stopped")
        f = self.np_name.font()
        f.setPointSize(f.pointSize() + 12)
        f.setBold(True)
        self.np_name.setFont(f)
        self.np_details = QtWidgets.QLabel("")
        self.np_reason = QtWidgets.QLabel("")
        self.np_reason.setStyleSheet("QLabel { color: #f0c060; }")
        self.np_time = QtWidgets.QLabel("")
        f2 = self.np_system.font()
        f2.setPointSize(f2.pointSize() + 3)
        self.np_system.setFont(f2)
        self.badge_enc = _badge("ENCRYPTED", "#a03030")
        self.badge_emerg = _badge("EMERGENCY", "#e00000")
        self.badge_pri = _badge("PRIORITY", "#2060c0")
        self.badge_hold = _badge("HOLD", "#806000")
        self.badge_rec = _badge("● REC", "#c02020")
        self.signal_bar = QtWidgets.QProgressBar()
        self.signal_bar.setRange(0, 70)            # -80 .. -10 dBFS in the voice channel
        self.signal_bar.setFormat("")
        self.signal_bar.setMaximumWidth(220)
        badges = QtWidgets.QHBoxLayout()
        for b in (self.badge_emerg, self.badge_enc, self.badge_pri, self.badge_hold, self.badge_rec):
            badges.addWidget(b)
        badges.addStretch(1)
        badges.addWidget(self.signal_bar)
        g.addWidget(self.np_system, 0, 0)
        g.addWidget(self.np_time, 0, 1, QtCore.Qt.AlignRight)
        g.addWidget(self.np_dept, 1, 0, 1, 2)
        g.addWidget(self.np_name, 2, 0, 1, 2)
        g.addWidget(self.np_details, 3, 0, 1, 2)
        g.addWidget(self.np_reason, 4, 0, 1, 2)
        g.addLayout(badges, 5, 0, 1, 2)
        return box

    def _build_buttons(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        self.scan_btn = QtWidgets.QPushButton("▶ Scan")
        self.scan_btn.setCheckable(True)
        self.scan_btn.toggled.connect(self._scan_toggled)
        self.hold_btn = QtWidgets.QPushButton("Hold")
        self.hold_btn.setCheckable(True)
        self.hold_btn.setToolTip("Stay on the talkgroup/channel being heard (or the current system when idle)")
        self.hold_btn.toggled.connect(self._hold_toggled)
        self.lock_btn = QtWidgets.QToolButton()
        self.lock_btn.setText("Lockout")
        self.lock_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(self.lock_btn)
        m.addAction("Lock out for this session", lambda: self._lockout(False))
        m.addAction("Lock out permanently", lambda: self._lockout(True))
        m.addSeparator()
        m.addAction("Clear session lockouts", lambda: self.engine and self.engine.unlock_all_temporary())
        self.lock_btn.setMenu(m)
        self.pri_btn = QtWidgets.QPushButton("Priority")
        self.pri_btn.setToolTip("Make the talkgroup/channel being heard a priority channel (or not)")
        self.pri_btn.clicked.connect(self._priority)
        self.skip_btn = QtWidgets.QPushButton("Skip ⏭")
        self.skip_btn.clicked.connect(lambda: self.engine and self.engine.skip())
        self.rec_btn = QtWidgets.QPushButton("● Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(lambda on: self.engine and self.engine.record(on))
        self.avoid_enc = QtWidgets.QCheckBox("Avoid encrypted")
        self.avoid_enc.setChecked(self.settings.value("tscan_avoid_enc", "false") in (True, "true"))
        self.avoid_enc.toggled.connect(self._avoid_enc_toggled)
        self.rec_all = QtWidgets.QCheckBox("Record every call")
        self.rec_all.setChecked(self.settings.value("tscan_rec_all", "false") in (True, "true"))
        self.rec_all.toggled.connect(self._rec_all_toggled)
        self.beep = QtWidgets.QCheckBox("Beep on alerts")
        self.beep.setChecked(self.settings.value("tscan_beep", "true") in (True, "true"))
        self.beep.toggled.connect(lambda on: self.settings.setValue("tscan_beep", on))
        for w in (self.scan_btn, self.hold_btn, self.lock_btn, self.pri_btn, self.skip_btn, self.rec_btn):
            row.addWidget(w)
        row.addSpacing(12)
        for w in (self.avoid_enc, self.rec_all, self.beep):
            row.addWidget(w)
        row.addStretch(1)
        self.status_label = QtWidgets.QLabel("")
        row.addWidget(self.status_label)
        return row

    def _build_left(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(QtWidgets.QLabel("<b>Favorites lists</b> (ticked ones are scanned)"))
        self.fav_list = QtWidgets.QListWidget()
        self.fav_list.itemChanged.connect(self._fav_changed)
        v.addWidget(self.fav_list, 1)
        self.svc_btn = QtWidgets.QToolButton()
        self.svc_btn.setText("Service types…")
        self.svc_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.svc_menu = QtWidgets.QMenu(self.svc_btn)
        self.svc_btn.setMenu(self.svc_menu)
        self.svc_menu.aboutToShow.connect(self._fill_svc_menu)
        v.addWidget(self.svc_btn)
        loc = QtWidgets.QGroupBox("Location control")
        g = QtWidgets.QGridLayout(loc)
        self.loc_app = QtWidgets.QRadioButton("Use the app's location (GPS or Map tab)")
        self.loc_typed = QtWidgets.QRadioButton("Use this location:")
        self.loc_off = QtWidgets.QRadioButton("Off: scan every site")
        mode = str(self.settings.value("tscan_loc_mode", "app"))
        {"app": self.loc_app, "typed": self.loc_typed, "off": self.loc_off}.get(mode, self.loc_app).setChecked(True)
        self.loc_edit = QtWidgets.QLineEdit(str(self.settings.value("tscan_loc", "")))
        self.loc_edit.setPlaceholderText("lat, lon  e.g. 41.88, -87.63")
        self.loc_info = QtWidgets.QLabel("")
        self.loc_info.setWordWrap(True)
        g.addWidget(self.loc_app, 0, 0, 1, 2)
        g.addWidget(self.loc_typed, 1, 0)
        g.addWidget(self.loc_edit, 1, 1)
        g.addWidget(self.loc_off, 2, 0, 1, 2)
        g.addWidget(self.loc_info, 3, 0, 1, 2)
        for b in (self.loc_app, self.loc_typed, self.loc_off):
            b.toggled.connect(self._loc_changed)
        self.loc_edit.editingFinished.connect(self._loc_changed)
        v.addWidget(loc)
        return w

    def _build_log(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        self.log_table = _table(LOG_COLS)
        self.log_table.itemDoubleClicked.connect(self._log_double)
        v.addWidget(self.log_table, 1)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Open log folder")
        b1.clicked.connect(self._open_logs)
        b2 = QtWidgets.QPushButton("Save as CSV…")
        b2.clicked.connect(self._save_log)
        self.log_count = QtWidgets.QLabel("")
        row.addWidget(self.log_count, 1)
        row.addWidget(b1)
        row.addWidget(b2)
        v.addLayout(row)
        return w

    def _build_watch(self) -> QtWidgets.QWidget:
        self.watch_table = _table(WATCH_COLS)
        return self.watch_table

    def _build_db(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Name", "Details", "Flags"])
        self.tree.setColumnWidth(0, 260)
        self.tree.setColumnWidth(1, 300)
        self.tree.itemDoubleClicked.connect(lambda *_: self.edit_selected())
        v.addWidget(self.tree, 1)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QToolButton()
        add.setText("+ Add")
        add.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(add)
        m.addAction("Favorites list", lambda: self.add_record("list"))
        m.addAction("Trunked system", lambda: self.add_record("trunk"))
        m.addAction("Conventional system", lambda: self.add_record("conv"))
        m.addAction("Site", lambda: self.add_record("site"))
        m.addAction("Department", lambda: self.add_record("dept"))
        m.addAction("Channel / talkgroup", lambda: self.add_record("chan"))
        add.setMenu(m)
        row.addWidget(add)
        for text, fn in (("Edit…", self.edit_selected), ("Delete", self.delete_selected)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addSpacing(12)
        imp = QtWidgets.QToolButton()
        imp.setText("Import ▾")
        imp.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m2 = QtWidgets.QMenu(imp)
        m2.addAction("From Sentinel favorites (PC folder or SD card)…", self._import_sentinel)
        m2.addAction("RadioReference CSV (talkgroups or frequencies)…", self._import_rr)
        imp.setMenu(m2)
        row.addWidget(imp)
        find = QtWidgets.QPushButton("Find control channels…")
        find.clicked.connect(self.open_finder)
        row.addWidget(find)
        row.addStretch(1)
        self.db_count = QtWidgets.QLabel("")
        row.addWidget(self.db_count)
        v.addLayout(row)
        return w

    # ---- saved control channels: one tap locks the scanner onto one ---------------------------------
    def _build_cc(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        info = QtWidgets.QLabel("Every control channel the finder recognizes is saved here. <b>Lock on</b> (or a "
                                "double-click) listens to just that one until you press Unlock.")
        info.setWordWrap(True)
        v.addWidget(info)
        self.cc_table = _table(CC_COLS)
        self.cc_table.setSortingEnabled(False)          # rows follow db.control_channels
        self.cc_table.cellDoubleClicked.connect(lambda r, _c: self._lock_row(r))
        v.addWidget(self.cc_table, 1)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("🔒 Lock on", lambda: self._lock_row(None)), ("Name…", self._name_cc),
                         ("Add to favorites", self._favorite_cc), ("Remove", self._forget_cc),
                         ("Find control channels…", self.open_finder)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _on=False, fn=fn: fn())
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self._fill_cc()
        return w

    def _fill_cc(self) -> None:
        t, lock = self.cc_table, self.db.cc_lock
        t.setRowCount(len(self.db.control_channels))
        for r, c in enumerate(self.db.control_channels):
            on = lock is not None and abs(lock - c["freq"]) <= self.db.CC_MATCH_HZ
            when = _dt.datetime.fromtimestamp(c["last"]).strftime("%Y-%m-%d %H:%M") if c.get("last") else ""
            cells = ["🔒" if on else "", _mhz(c["freq"]), c.get("protocol") or "", c.get("name") or "",
                     "" if c.get("snr_db") is None else f"{c['snr_db']:.0f}", when]
            for i, val in enumerate(cells):
                t.setItem(r, i, _item(val))
        self.lock_bar.setVisible(lock is not None)
        if lock is not None:
            c = self.db.saved_control_channel(lock) or {}
            what = " ".join(x for x in (c.get("name"), c.get("protocol")) if x)
            self.lock_label.setText(f"🔒 <b>Locked on {_mhz(lock)} MHz</b> {html.escape(what)}: "
                                    "the favorites lists are not scanned.")

    def _cc_row(self) -> dict | None:
        r = self.cc_table.currentRow()
        if 0 <= r < len(self.db.control_channels):
            return self.db.control_channels[r]
        self.status_label.setText("Select a control channel first.")
        return None

    def _lock_row(self, r: int | None) -> None:
        c = self._cc_row() if r is None else self.db.control_channels[r]
        if c is not None:
            self.lock_cc(c["freq"])

    def _lock_found(self, d: dict) -> None:
        c = self.db.remember_control_channel(T.snap_channel(float(d["freq"])), d.get("protocol") or "",
                                             d.get("snr_db"))
        self.lock_cc(c["freq"])

    def lock_cc(self, freq: float) -> None:
        """Stay on one control channel (kept between runs) and start listening to it."""
        self.db.cc_lock = float(freq)
        self.save_db()
        self._fill_cc()
        self.startRequested.emit()              # the app stops the finder or the old scan first

    def unlock_cc(self) -> None:
        self.db.cc_lock = None
        self.save_db()
        self._fill_cc()
        if self.engine is None:
            return
        loc = self.location() if not self.loc_off.isChecked() else None
        if self.db.selection(loc, use_location=not self.loc_off.isChecked()):
            self.startRequested.emit()
        else:
            self.stopRequested.emit()           # nothing else to scan

    def _name_cc(self) -> None:
        c = self._cc_row()
        if c is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Control channel", f"Name for {_mhz(c['freq'])} MHz:",
                                                  text=c.get("name") or "")
        if ok:
            c["name"] = name.strip()
            self.save_db()
            self._fill_cc()

    def _favorite_cc(self) -> None:
        c = self._cc_row()
        if c is not None:
            self.add_found_named([c], c.get("name") or f"{c.get('protocol') or 'System'} {_mhz(c['freq'])}")

    def _forget_cc(self) -> None:
        c = self._cc_row()
        if c is None:
            return
        was_locked = self.db.cc_lock is not None
        self.db.forget_control_channel(c["freq"])
        if was_locked and self.db.cc_lock is None:
            self.unlock_cc()
        else:
            self.save_db()
            self._fill_cc()

    def _remember_finds(self, finder) -> None:
        if finder.version == self._finder_version:
            return
        self._finder_version = finder.version
        found = [d for d in finder.results() if d.get("protocol")]
        for d in found:
            c = self.db.remember_control_channel(T.snap_channel(float(d["freq"])), d["protocol"], d.get("snr_db"))
            st = getattr(finder, "station", None)
            if st is not None and not c["name"]:
                c["name"] = f"{st.name}, {st.place}".strip(", ")
        if found:
            self.save_db()
            self._fill_cc()

    # ---- database / tree -------------------------------------------------------------------------
    def save_db(self) -> None:
        try:
            self.db.save()
        except OSError as e:
            self.status_label.setText(f"Couldn't save the scanner database: {e}")
        self.dbChanged.emit()

    def reload(self) -> None:
        """Rebuild the favorites list and the tree from the database."""
        self.fav_list.blockSignals(True)
        self.fav_list.clear()
        for fl in self.db.favorites:
            it = QtWidgets.QListWidgetItem(fl.name)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if fl.enabled else QtCore.Qt.Unchecked)
            it.setData(ID_ROLE, fl.id)
            n = len(fl.systems)
            it.setToolTip(f"{n} system{'s' if n != 1 else ''}" + (f"\nfrom {fl.source}" if fl.source and ":" in fl.source and
                                                                       not fl.source.startswith("ready:") else ""))
            self.fav_list.addItem(it)
        self.fav_list.blockSignals(False)
        expanded = self._expanded_ids()
        sel = self._selected_id()
        self.tree.clear()
        for fl in self.db.favorites:
            fi = self._node(None, fl, fl.name, f"{len(fl.systems)} systems", "" if fl.enabled else "off")
            for s in fl.systems:
                si = self._node(fi, s, s.name, s.type + (f" · {s.sys_id}" if s.sys_id else ""),
                                ", ".join(x for x in ("locked out" if s.lockout else "",
                                                      "ID search" if s.id_search and s.trunked else "") if x))
                for st in s.sites:
                    loc = f" · {st.range_mi:g} mi" if st.has_location() else ""
                    self._node(si, st, f"Site: {st.name}",
                               ", ".join(f"{f / 1e6:.4f}" for f in st.control_channels[:6]) +
                               ("…" if len(st.control_channels) > 6 else "") + loc,
                               "locked out" if st.lockout else "")
                for d in s.departments:
                    di = self._node(si, d, d.name, f"{len(d.channels)} channels" +
                                    (f" · {d.range_mi:g} mi" if d.has_location() else ""),
                                    "locked out" if d.lockout else "")
                    for c in d.channels:
                        det = f"TG {c.tgid}" if c.tgid else f"{c.freq / 1e6:.5f} {c.mode}"
                        if c.tag:
                            det += f" · {c.tag}"
                        flags = [n for n, on in (("priority", c.priority), ("locked out", c.lockout),
                                                 ("record", c.record), ("alert", c.alert)) if on]
                        self._node(di, c, c.name, det, ", ".join(flags))
        for it in self._iter_items():
            if it.data(0, ID_ROLE) in expanded:
                it.setExpanded(True)
            if it.data(0, ID_ROLE) == sel:
                self.tree.setCurrentItem(it)
        self.db_count.setText(L.summary(self.db))
        self._update_loc_info()

    def _node(self, parent, obj, name, details, flags):
        it = QtWidgets.QTreeWidgetItem([name, details, flags])
        it.setData(0, ID_ROLE, obj.id)
        if parent is None:
            self.tree.addTopLevelItem(it)
        else:
            parent.addChild(it)
        return it

    def _iter_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            it = stack.pop()
            yield it
            stack += [it.child(i) for i in range(it.childCount())]

    def _expanded_ids(self) -> set:
        return {it.data(0, ID_ROLE) for it in self._iter_items() if it.isExpanded()}

    def _selected_id(self):
        it = self.tree.currentItem()
        return it.data(0, ID_ROLE) if it is not None else None

    def select_id(self, obj_id: str) -> None:
        for it in self._iter_items():
            if it.data(0, ID_ROLE) == obj_id:
                self.tree.setCurrentItem(it)
                p = it.parent()
                while p is not None:
                    p.setExpanded(True)
                    p = p.parent()
                return

    def _context(self):
        """(favorites list, system, department) around the selected tree item."""
        oid = self._selected_id()
        fl = s = d = None
        obj, parent = self.db.find(oid) if oid else (None, None)
        chain = []
        while obj is not None:
            chain.append(obj)
            obj, parent = (parent, self.db.find(parent.id)[1]) if parent is not None else (None, None)
        for o in chain:
            if isinstance(o, L.FavoritesList):
                fl = o
            elif isinstance(o, L.System):
                s = o
            elif isinstance(o, L.Department):
                d = o
        return fl, s, d

    def _fav_changed(self, it: QtWidgets.QListWidgetItem):
        obj, _p = self.db.find(it.data(ID_ROLE))
        if isinstance(obj, L.FavoritesList):
            obj.enabled = it.checkState() == QtCore.Qt.Checked
            self.save_db()
            self.reload()
            self._note_restart()

    def _own_list(self) -> L.FavoritesList | None:
        """Where new systems go when no list is selected: not one of the ready-made ones."""
        return next((f for f in self.db.favorites if not f.source.startswith("ready:")), None)

    def _note_restart(self):
        if self.engine is not None:
            self.status_label.setText("Changes apply when you start scanning again.")

    def _fill_svc_menu(self):
        m = self.svc_menu
        m.clear()
        in_use = set(self.db.services_in_use())
        for group, names in L.SERVICE_GROUPS.items():
            sub = m.addMenu(group)
            act_all = sub.addAction("All on")
            act_all.triggered.connect(lambda _=False, ns=names: self._set_services(ns, True))
            act_none = sub.addAction("All off")
            act_none.triggered.connect(lambda _=False, ns=names: self._set_services(ns, False))
            sub.addSeparator()
            for nm in names:
                a = sub.addAction(nm + ("" if nm in in_use else "  (none listed)"))
                a.setCheckable(True)
                a.setChecked(self.db.service_enabled(nm))
                a.toggled.connect(lambda on, n=nm: self._set_services([n], on))
        extra = sorted(in_use - {n for ns in L.SERVICE_GROUPS.values() for n in ns})
        if extra:
            m.addSeparator()
            for nm in extra:
                a = m.addAction(nm)
                a.setCheckable(True)
                a.setChecked(self.db.service_enabled(nm))
                a.toggled.connect(lambda on, n=nm: self._set_services([n], on))

    def _set_services(self, names, on: bool):
        for n in names:
            if on:
                self.db.disabled_services.discard(n)
            else:
                self.db.disabled_services.add(n)
        self.save_db()
        off = len(self.db.disabled_services)
        self.svc_btn.setText("Service types…" + (f" ({off} off)" if off else ""))
        self._note_restart()

    # ---- editing ------------------------------------------------------------------------------------
    def add_record(self, kind: str) -> None:
        fl, s, d = self._context()
        if kind == "list":
            obj = L.FavoritesList(name="New list")
            self.db.favorites.append(obj)
            parent_sys = None
        elif kind in ("trunk", "conv"):
            if fl is None:
                fl = self._own_list()
            if fl is None:
                fl = L.FavoritesList(name="My favorites")
                self.db.favorites.append(fl)
            obj = L.System(name="New system", type="Auto" if kind == "trunk" else "Conventional")
            if kind == "trunk":
                obj.sites.append(L.Site(name="Site 1"))
            fl.systems.append(obj)
            parent_sys = obj
        elif kind == "site":
            if s is None or not s.trunked:
                QtWidgets.QMessageBox.information(self, "Add site", "Select a trunked system first.")
                return
            obj = L.Site(name=f"Site {len(s.sites) + 1}")
            s.sites.append(obj)
            parent_sys = s
        elif kind == "dept":
            if s is None:
                QtWidgets.QMessageBox.information(self, "Add department", "Select a system first.")
                return
            obj = L.Department(name="New department")
            s.departments.append(obj)
            parent_sys = s
        else:
            if s is None:
                QtWidgets.QMessageBox.information(self, "Add channel", "Select a system or department first.")
                return
            if d is None:
                d = s.departments[0] if s.departments else s.department("Channels" if not s.trunked else "Talkgroups")
            obj = L.Channel(name="New channel", mode="NFM" if not s.trunked else "AUTO")
            d.channels.append(obj)
            parent_sys = s
        dlg = RecordDialog(obj, parent_sys, self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            self.db.remove(obj.id)
            return
        self.save_db()
        self.reload()
        self.select_id(obj.id)
        self._note_restart()

    def edit_selected(self) -> None:
        oid = self._selected_id()
        if not oid:
            return
        obj, _p = self.db.find(oid)
        if obj is None:
            return
        _fl, s, _d = self._context()
        if RecordDialog(obj, s, self).exec() == QtWidgets.QDialog.Accepted:
            self.save_db()
            self.reload()
            self._note_restart()

    def delete_selected(self) -> None:
        oid = self._selected_id()
        obj, _p = self.db.find(oid) if oid else (None, None)
        if obj is None:
            return
        if QtWidgets.QMessageBox.question(self, "Delete", f"Delete “{obj.name}” and everything under it?") != \
                QtWidgets.QMessageBox.Yes:
            return
        self.db.remove(oid)
        self.save_db()
        self.reload()
        self._note_restart()

    # ---- import ---------------------------------------------------------------------------------------
    def _import_sentinel(self):
        found = SI.find_folders()
        start = found[0] if found else os.path.join(os.path.expanduser("~"), "Documents")
        if found:
            self.status_label.setText("Found: " + "; ".join(found[:3]))
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "The favorites_lists folder (Documents\\Uniden\\<model>\\… or the SD card)", start)
        if folder:
            self.import_sentinel(folder)

    def import_sentinel(self, folder: str, quiet: bool = False) -> int:
        try:
            lists = SI.import_folder(self.db, folder)
        except (OSError, ValueError) as e:
            if not quiet:
                QtWidgets.QMessageBox.information(self, "Import favorites", f"Couldn't read that folder:\n{e}")
            return 0
        self.save_db()
        self.reload()
        nsys = sum(len(fl.systems) for fl in lists)
        self.status_label.setText(f"Imported {len(lists)} favorites lists ({nsys} systems). "
                                  "The scanner's files were only read, not changed.")
        self.check_resync()
        self._note_restart()
        return len(lists)

    def check_resync(self) -> list:
        changed = SI.needs_resync(self.db)
        self.resync_bar.setVisible(bool(changed))
        if changed:
            self.resync_label.setText("The favorites files changed since they were imported: " + "; ".join(changed))
        return changed

    def resync(self):
        for p in SI.needs_resync(self.db):
            self.import_sentinel(p)

    def _import_rr(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "RadioReference CSV export", "",
                                                        "CSV files (*.csv *.txt);;All files (*)")
        if path:
            self.import_rr(path)

    def import_rr(self, path: str, quiet: bool = False):
        fl, s, _d = self._context()
        try:
            sysobj = L.import_rr_csv(path, s)
        except (OSError, ValueError) as e:
            if not quiet:
                QtWidgets.QMessageBox.information(self, "Import", f"Couldn't import that file:\n{e}")
            return None
        if s is None:
            if fl is None:
                fl = next((x for x in self.db.favorites if x.source.startswith("rr:")), None)
                if fl is None:
                    fl = L.FavoritesList(name="Imported", source="rr:")
                    self.db.favorites.append(fl)
            fl.systems.append(sysobj)
            if sysobj.trunked and not sysobj.sites:
                sysobj.sites.append(L.Site(name="Site 1"))
        self.save_db()
        self.reload()
        self.select_id(sysobj.id)
        n = sum(len(d.channels) for d in sysobj.departments)
        self.status_label.setText(f"Imported into {sysobj.name}: {n} channels." +
                                  (" Add the site's control channels (Edit the site)." if sysobj.trunked and
                                   not any(st.control_channels for st in sysobj.sites) else ""))
        self._note_restart()
        return sysobj

    # ---- location -------------------------------------------------------------------------------------
    def location(self):
        """(lat, lon) to use for location control, or None (location control off / unknown)."""
        if self.loc_off.isChecked():
            return None
        if self.loc_typed.isChecked():
            return L.parse_latlon(self.loc_edit.text())
        if self.location_provider is not None:
            try:
                return self.location_provider()
            except Exception:  # noqa: BLE001
                return None
        return None

    def _any_location(self):
        """Like location(), but also when location control is off (the US list searches near you)."""
        if self.loc_off.isChecked() and self.location_provider is not None:
            return self.location_provider()
        return self.location()

    def _loc_changed(self, *_):
        mode = "off" if self.loc_off.isChecked() else ("typed" if self.loc_typed.isChecked() else "app")
        self.settings.setValue("tscan_loc_mode", mode)
        self.settings.setValue("tscan_loc", self.loc_edit.text())
        self.db.use_location = mode != "off"
        loc = L.parse_latlon(self.loc_edit.text())
        if mode == "typed" and loc:
            self.db.location = loc
        self._update_loc_info()
        self._note_restart()

    def check_location(self) -> bool:
        """While scanning with the app's (GPS) location: if the move brings other sites into or
        out of range, restart so the scanner follows, like a scanner in a car."""
        eng = self.engine
        if eng is None or not self.loc_app.isChecked():
            return False
        loc = self.location()
        if loc is None or not eng.selection_changed(loc):
            return False
        self.status_label.setText("You moved: restarting with the sites in range now.")
        self.stopRequested.emit()
        QtCore.QTimer.singleShot(500, self.startRequested.emit)
        return True

    def _update_loc_info(self):
        loc = self.location()
        use = not self.loc_off.isChecked()
        sel = self.db.selection(loc, use_location=use)
        nsites = sum(len(s.sites) for s in sel)
        where = f"{loc[0]:.4f}, {loc[1]:.4f}" if loc else ("not known: every site counts" if use else "off")
        self.loc_info.setText(f"Location: {where}. {len(sel)} systems, {nsites} sites in range.")

    # ---- running ---------------------------------------------------------------------------------------
    def build_engine(self, max_rate: float = 20e6, rates=T.DEFAULT_RATES, retune=None, center_getter=None,
                     record_dir: str | None = None, log_dir: str | None = None, threaded: bool = True,
                     fixed_center: float | None = None, fixed_fs: float | None = None) -> T.ScanEngine:
        loc = self.location()
        use = not self.loc_off.isChecked()
        self.db.use_location = use
        locked = self.db.cc_lock is not None
        eng = T.ScanEngine(self.db.locked_view() if locked else self.db, location=loc if use and not locked else None, rates=rates, max_rate=max_rate,
                           threaded=threaded, retune=retune, center_getter=center_getter,
                           fixed_center=fixed_center, fixed_fs=fixed_fs, record_dir=record_dir, log_dir=log_dir,
                           avoid_encrypted=self.avoid_enc.isChecked(), record_all=self.rec_all.isChecked(),
                           on_alert=self._on_alert, on_db_changed=self._engine_db_changed)
        self._log_dir = log_dir
        return eng

    def _scan_toggled(self, on: bool):
        if on:
            self.startRequested.emit()
        else:
            self.stopRequested.emit()

    def set_running(self, engine) -> None:
        """engine: the running ScanEngine, or None/False when stopped."""
        engine = engine or None
        self.engine = engine
        self.scan_btn.blockSignals(True)
        self.scan_btn.setChecked(engine is not None)
        self.scan_btn.setText("■ Stop" if engine is not None else "▶ Scan")
        self.scan_btn.blockSignals(False)
        for b in (self.hold_btn, self.rec_btn):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)
        self._log_version = -1
        if engine is None:
            self.show_now_playing(None)
            self.status_label.setText("")
        else:
            self.status_label.setText(f"{len(engine.stops)} tuning{'s' if len(engine.stops) != 1 else ''} at "
                                      f"{engine.fs / 1e6:g} Msps, {len(engine.watches)} "
                                      f"frequenc{'ies' if len(engine.watches) != 1 else 'y'} watched")
        self._tick()

    def _hold_toggled(self, on: bool):
        if self.engine is not None:
            got = self.engine.hold(on)
            if got != on:
                self.hold_btn.blockSignals(True)
                self.hold_btn.setChecked(got)
                self.hold_btn.blockSignals(False)

    def _lockout(self, permanent: bool):
        if self.engine is None:
            return
        name = self.engine.lockout(permanent)
        if name:
            self.status_label.setText(f"Locked out {name}" + (" permanently." if permanent else " for this session."))

    def _priority(self):
        if self.engine is None:
            return
        on = self.engine.priority()
        if on is not None:
            self.status_label.setText("Priority on." if on else "Priority off.")

    def _avoid_enc_toggled(self, on: bool):
        self.settings.setValue("tscan_avoid_enc", on)
        if self.engine is not None:
            self.engine.set_avoid_encrypted(on)

    def _rec_all_toggled(self, on: bool):
        self.settings.setValue("tscan_rec_all", on)
        if self.engine is not None:
            self.engine.set_record_all(on)

    def _engine_db_changed(self):
        # called from the engine (under its lock, possibly on the radio thread): save on the GUI thread
        QtCore.QTimer.singleShot(0, self._after_engine_edit)

    def _after_engine_edit(self):
        self.save_db()
        self.reload()

    def _on_alert(self, ev: dict):
        if self.beep.isChecked():
            QtWidgets.QApplication.beep()
        self.alertRaised.emit(ev)

    # ---- refresh -----------------------------------------------------------------------------------------
    def _tick(self):
        eng = self.engine
        if eng is not None:
            try:
                eng.tick()
                a = eng.take_audio()
                if a is not None and self.audio_sink is not None:
                    self.audio_sink(a)
                np_ = eng.now_playing()
                self.show_now_playing(np_)
                if eng.version != self._log_version:
                    self._log_version = eng.version
                    snap = eng.snapshot()
                    self._fill_log(snap["log"])
                    self._fill_watch(snap["watches"])
            except Exception as e:  # noqa: BLE001
                self.status_label.setText(f"Scanner update failed: {type(e).__name__}: {e}")
        f = self.finder
        if f is not None:
            self._remember_finds(f)
        if f is not None and self._find_dlg is not None:
            st = f.stats()
            self._find_dlg.show_results(f.results(), st)
            if st["done"]:
                station = getattr(f, "station", None)
                self.findStopRequested.emit()
                if station is not None:
                    self._station_checked(station, f.results())

    def show_now_playing(self, d: dict | None) -> None:
        if not d:
            self.np_system.setText("")
            self.np_dept.setText("")
            self.np_name.setText("Scanner stopped")
            self.np_details.setText("Press Scan to start. Tick the favorites lists to scan on the left.")
            self.np_reason.setText("")
            self.np_time.setText("")
            for b in (self.badge_enc, self.badge_emerg, self.badge_pri, self.badge_hold, self.badge_rec):
                b.setVisible(False)
            self.signal_bar.setValue(0)
            return
        self.badge_hold.setVisible(bool(d.get("hold")))
        self.np_time.setText(_dt.datetime.now().strftime("%H:%M:%S"))
        if d.get("state") != "receiving":
            sysn = ", ".join(d.get("systems") or [])
            self.np_system.setText(sysn)
            self.np_dept.setText(d.get("hold") or "")
            self.np_name.setText("Detecting protocol…" if d.get("state") == "detecting" else "Scanning…")
            self.np_details.setText(f"Tuning {d['stop'] + 1} of {d['stops']} · {d['center'] / 1e6:.4f} MHz "
                                    f"± {d['fs'] * 0.4 / 1e6:.1f} MHz")
            self.np_reason.setText(d.get("error") or "")
            for b in (self.badge_enc, self.badge_emerg, self.badge_pri, self.badge_rec):
                b.setVisible(False)
            self.signal_bar.setValue(0)
            return
        site = f" · {d['site']}" if d.get("site") else ""
        self.np_system.setText(f"{d['system']}{site}")
        dept = d.get("department") or ""
        if d.get("tag"):
            dept = f"{dept} · {d['tag']}" if dept else d["tag"]
        self.np_dept.setText(dept)
        self.np_name.setText(d.get("name") or "")
        parts = []
        if d.get("tgid"):
            parts.append(f"TGID {d['tgid']}")
        if d.get("unit"):
            parts.append(f"Unit {d['unit']}" + (f" ({d['unit_name']})" if d.get("unit_name") else ""))
        if d.get("freq"):
            parts.append(f"{d['freq'] / 1e6:.5f} MHz")
        if d.get("protocol"):
            parts.append(str(d["protocol"]))
        parts.append(f"{d.get('duration', 0):.0f} s")
        self.np_details.setText("  ·  ".join(parts))
        reason = d.get("reason") or ""
        if d.get("away"):
            reason = (reason + "  " if reason else "") + "(control channel paused while on the voice channel)"
        self.np_reason.setText(reason)
        self.badge_enc.setVisible(bool(d.get("encrypted")))
        self.badge_emerg.setVisible(bool(d.get("emergency")))
        self.badge_pri.setVisible(bool(d.get("priority")))
        self.badge_rec.setVisible(bool(d.get("recording")))
        if self.rec_btn.isChecked() != bool(d.get("recording")):
            self.rec_btn.blockSignals(True)
            self.rec_btn.setChecked(bool(d.get("recording")))
            self.rec_btn.blockSignals(False)
        sig = d.get("signal_db")
        if sig is None:
            self.signal_bar.setValue(0)
            self.signal_bar.setFormat("")
        else:
            self.signal_bar.setValue(int(max(0, min(70, sig + 80))))
            self.signal_bar.setFormat(f"{sig:.0f} dB" + (" over noise" if d.get("conventional") else "FS"))

    def _fill_log(self, rows: list[dict]):
        t = self.log_table
        rows = rows[:MAX_LOG_ROWS]
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for r, d in enumerate(rows):
            tg = d.get("tgid") or ""
            cells = [_ts(d["time"]), d["system"], d["department"], tg, d["name"],
                     d["unit"] + (f" ({d['unit_name']})" if d.get("unit_name") else ""), _mhz(d["freq"]),
                     f"{d['duration']:.0f}", "yes" if d.get("followed") else ("encrypted" if d.get("encrypted") else ""),
                     os.path.basename(d["recorded"]) if d.get("recorded") else ""]
            for c, val in enumerate(cells):
                it = _item(val)
                if c == 9 and d.get("recorded"):
                    it.setData(QtCore.Qt.UserRole, d["recorded"])
                t.setItem(r, c, it)
            if d.get("emergency"):
                for c in range(len(cells)):
                    t.item(r, c).setBackground(QtGui.QColor("#ffd0d0"))
        self.log_count.setText(f"{len(rows)} calls this session" +
                               (f"; saved daily in {self._log_dir}" if self._log_dir else ""))

    def _fill_watch(self, rows: list[dict]):
        t = self.watch_table
        t.setRowCount(len(rows))
        for r, d in enumerate(rows):
            site = d["name"] if d["conventional"] else d["site"]
            state = d["state"] or ("conventional" if d["conventional"] else "")
            if d.get("locked"):
                state = "decoding"
            cells = [_mhz(d["freq"]), d["system"], site, d["protocol"] or ("" if d["conventional"] else "?"), state,
                     "" if d["snr_db"] is None else f"{d['snr_db']:.0f}", d["messages"] or ""]
            for c, val in enumerate(cells):
                t.setItem(r, c, _item(val))

    def _log_double(self, it: QtWidgets.QTableWidgetItem):
        row = it.row()
        rec = self.log_table.item(row, 9)
        path = rec.data(QtCore.Qt.UserRole) if rec is not None else None
        if path and os.path.exists(path):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def _open_logs(self):
        d = self._log_dir
        if d:
            os.makedirs(d, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

    def save_log(self, path: str) -> int:
        rows = list(self.engine.log) if self.engine is not None else []
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["date_time", "system", "department", "talkgroup", "name", "unit", "frequency_mhz",
                        "length_s", "encrypted", "emergency", "heard", "recording"])
            for d in reversed(rows):
                w.writerow([_dt.datetime.fromtimestamp(d["time"]).strftime("%Y-%m-%d %H:%M:%S"), d["system"],
                            d["department"], d["tgid"], d["name"], d["unit"], _mhz(d["freq"]), d["duration"],
                            "yes" if d["encrypted"] else "", "yes" if d["emergency"] else "",
                            "yes" if d.get("followed") else "", d.get("recorded") or ""])
        return len(rows)

    def _save_log(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the activity log", "scanner_log.csv",
                                                        "CSV (*.csv)")
        if path:
            n = self.save_log(path)
            self.status_label.setText(f"Saved {n} calls.")

    # ---- finder ---------------------------------------------------------------------------------------
    def open_finder(self):
        if self._find_dlg is None:
            self._find_dlg = FinderDialog(self)
            self._find_dlg.startRequested.connect(self._finder_start)
            self._find_dlg.stopRequested.connect(self.findStopRequested.emit)
            self._find_dlg.addRequested.connect(self.add_found)
            self._find_dlg.lockRequested.connect(self._lock_found)
        self._find_dlg.show()
        self._find_dlg.raise_()

    def _finder_start(self, bands: list):
        self._finder_bands, self._finder_station = bands, None
        self.findRequested.emit()

    # ---- the US list ---------------------------------------------------------------------------------
    def find_station(self, st: U.Station) -> None:
        """Look for one licensed system's control channel among its own frequencies."""
        self.open_finder()
        self._finder_station = st
        self.status_label.setText(f"Looking for {st.name}'s control channel among its {len(st.freqs)} frequencies…")
        self.findRequested.emit()

    def _station_checked(self, st: U.Station, results: list[dict]) -> None:
        found = [d for d in results if d.get("protocol")]
        if found:
            self._find_dlg.hide()
            self.tabs.setCurrentWidget(self.cc_tab)
            self._lock_found(found[0])                  # the best match
            return
        self._find_dlg.progress.setText(
            f"No control channel heard on {st.name}'s {len(st.freqs)} frequencies. It may be out of range, off the air "
            "or not a trunked system any more. Try another site, a better antenna or more gain.")
        self.status_label.setText(f"No control channel heard for {st.name}.")

    def add_stations(self, stations: list) -> None:
        fl = next((f for f in self.db.favorites if f.source == "uslist"), None)
        if fl is None:
            fl = L.FavoritesList(name="From the US list", source="uslist")
            self.db.favorites.append(fl)
        def key(s):
            return (s.name, [(x.name, x.control_channels) for x in s.sites],
                    [(d.name, [c.freq for c in d.channels]) for d in s.departments])
        have = [key(s) for s in fl.systems]
        new = [s for s in map(U.to_system, stations) if key(s) not in have]
        if not new:
            self.status_label.setText(f"Already in “{fl.name}”.")
            return
        fl.systems += new
        self.save_db()
        self.reload()
        self._note_restart()
        self.status_label.setText(f"Added {', '.join(s.name for s in new[:3])}{'…' if len(new) > 3 else ''} to "
                                  f"“{fl.name}”.")

    def preload_lists(self) -> int:
        """The nationwide lists (weather, marine, railroad...), added once and switched off."""
        n = U.preload(self.db)
        if n:
            self.save_db()
            self.reload()
        return n

    def build_finder(self, fs: float, retune=None, center_getter=None, threaded: bool = True):
        only, bands = None, self._finder_bands or [b for b in T.BANDS]
        station, self._finder_station = self._finder_station, None
        if station is not None:
            only = [f * 1e6 for f in station.freqs]
            bands = U.control_bands(only, fs, station.name)
        f = T.ControlChannelFinder(bands, fs, retune=retune, center_getter=center_getter, threaded=threaded, only=only)
        f.station = station                              # finds are saved under its name
        return f

    def set_finder(self, finder) -> None:
        finder = finder or None
        if self.finder is not None and finder is not self.finder:
            self._remember_finds(self.finder)      # stopped early: keep what it found so far
        self.finder = finder
        self._finder_version = -1
        if self._find_dlg is not None:
            self._find_dlg.set_running(finder is not None and not finder.done)

    def add_found(self, found: list):
        name, ok = QtWidgets.QInputDialog.getText(self, "New system", "Name for the new system:",
                                                  text=f"Found {_dt.date.today().isoformat()}")
        if not ok:
            return None
        return self.add_found_named(found, name)

    def add_found_named(self, found: list, name: str):
        sysobj = T.system_from_finds(found, name)
        fl, _s, _d = self._context()
        fl = fl or self._own_list()
        if fl is None:
            fl = L.FavoritesList(name="My favorites")
            self.db.favorites.append(fl)
        fl.systems.append(sysobj)
        self.save_db()
        self.reload()
        self.select_id(sysobj.id)
        self.tabs.setCurrentIndex(2)
        self.status_label.setText(f"Added {sysobj.name} ({sysobj.type}) with {len(found)} control channels.")
        return sysobj

    def closeEvent(self, ev):
        self.timer.stop()
        super().closeEvent(ev)
