"""Recordings tab: everything in the recordings folder (IQ, audio, FPV video, snapshots, weather
satellite pictures, decoder logs) in one table, with play/open, rename, delete and a preview.

IQ recordings are SigMF pairs (<base>.sigmf-data + <base>.sigmf-meta, written by recorder.py
and named <kind>_<YYYYmmdd>_<HHMMSS>_<MHz>MHz by the app) or raw hackrf_transfer-style files;
a SigMF pair is one row and is always renamed and deleted together.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass, field

from PySide6 import QtCore, QtGui, QtWidgets

IQ, AUDIO, VIDEO, PICTURE, WEATHER, LOG, OTHER = ("IQ recording", "Audio", "Video", "Picture", "Weather image",
                                                  "Log", "Other")
SUB = "Flipper .sub"
TYPES = [IQ, AUDIO, VIDEO, PICTURE, WEATHER, SUB, LOG, OTHER]
TYPE_FILTERS = [("All files", ""), ("IQ recordings", IQ), ("Audio", AUDIO), ("Video", VIDEO),
                ("Pictures", PICTURE), ("Weather images", WEATHER), ("Flipper .sub files", SUB), ("Logs", LOG), ("Other", OTHER)]
SIGMF_EXTS = (".sigmf-data", ".sigmf-meta")
RAW_IQ_EXTS = {".cs8", ".s8", ".iq8", ".cs16", ".cf32", ".cfile", ".fc32", ".iq", ".bin", ".raw"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}
VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}
LOG_EXTS = {".txt", ".log", ".csv"}
SKIP_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}
COLUMNS = ["Name", "Type", "Frequency", "Sample rate", "Date", "Length", "Size"]
_WEATHER_RX = re.compile(r"(_rgb|_apid\d+)\.[a-z]+$|^(noaa|meteor|apt_|lrpt_|wefax_)", re.I)
_FREQ_RX = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*([kmg])hz", re.I)
_HZ_RX = re.compile(r"(?<![\d.])(\d{5,})hz", re.I)
_DATE_RX = re.compile(r"(?<!\d)(20\d{6})[_-]?(\d{6})(?!\d)")
_BAD_CHARS = set('\\/:*?"<>|')


def default_folder() -> str:
    return os.path.join(os.path.expanduser("~"), "HackRF Recordings")


# --------------------------------------------------------------------------
# Reading the folder (no Qt)
# --------------------------------------------------------------------------
@dataclass
class RecEntry:
    path: str                    # what Play / Open / Copy path use (the .sigmf-data of a pair)
    files: list[str]             # every file on disk (both halves of a SigMF pair)
    name: str                    # shown name: relative to the folder; a SigMF pair without extension
    kind: str
    size: int = 0
    mtime: float = 0.0
    freq: float | None = None    # Hz
    rate: float | None = None    # samples per second (IQ)
    dtype: str = ""
    date: float | None = None    # when it was recorded (epoch seconds)
    length: float | None = None  # seconds
    channels: int | None = None  # audio
    meta: dict | None = field(default=None, repr=False)

    @property
    def is_sigmf(self) -> bool:
        return any(f.endswith(SIGMF_EXTS) for f in self.files)

    @property
    def playable_iq(self) -> bool:
        return self.kind == IQ and os.path.isfile(self.path) and not self.path.endswith(".sigmf-meta")


def classify(name: str) -> str:
    low = name.lower()
    ext = os.path.splitext(low)[1]
    if low.endswith(SIGMF_EXTS) or ext in RAW_IQ_EXTS:
        return IQ
    if ext in AUDIO_EXTS:
        return AUDIO
    if ext in VIDEO_EXTS:
        return VIDEO
    if ext in IMAGE_EXTS:
        return WEATHER if _WEATHER_RX.search(os.path.basename(low)) else PICTURE
    if ext == ".sub":
        return SUB
    if ext in LOG_EXTS:
        return LOG
    return OTHER


def freq_from_name(name: str) -> float | None:
    """'iq_20261220_101530_100.1000MHz' -> 100.1e6; also kHz/GHz and plain '100100000Hz'."""
    base = os.path.basename(name)
    m = None
    for m in _FREQ_RX.finditer(base):
        pass                                   # the last one: the app puts the frequency at the end
    if m is not None:
        return float(m.group(1)) * {"k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()]
    m = _HZ_RX.search(base)
    return float(m.group(1)) if m else None


def date_from_name(name: str) -> float | None:
    m = _DATE_RX.search(os.path.basename(name))
    if not m:
        return None
    try:
        return _dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
    except ValueError:
        return None


def iq_bytes_per_sample(dtype: str) -> int | None:
    """SigMF datatype ('ci8', 'cf32_le', 'ri16_be'...) -> bytes per sample."""
    m = re.match(r"([cr])([fiu])(\d+)", (dtype or "").lower())
    if not m:
        return None
    return (2 if m.group(1) == "c" else 1) * int(m.group(3)) // 8


def wav_info(path: str) -> tuple[int, int, float] | None:
    """(sample rate, channels, seconds) from a WAV header; copes with one still being written."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(12)
            if len(hdr) < 12 or hdr[:4] not in (b"RIFF", b"RF64") or hdr[8:12] != b"WAVE":
                return None
            total = os.fstat(f.fileno()).st_size
            fmt = None
            for _ in range(64):
                ch = f.read(8)
                if len(ch) < 8:
                    return None
                cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
                if cid == b"fmt ":
                    body = f.read(size)
                    if len(body) < 16:
                        return None
                    _tag, chans, rate, byterate, _align, _bits = struct.unpack("<HHIIHH", body[:16])
                    fmt = (rate, chans, byterate)
                    if size & 1:
                        f.seek(1, 1)
                elif cid == b"data":
                    if fmt is None:
                        return None
                    avail = total - f.tell()
                    if size == 0 or size == 0xFFFFFFFF or size > avail:
                        size = avail           # header not finished yet (still recording)
                    rate, chans, byterate = fmt
                    return rate, chans, (size / byterate if byterate else 0.0)
                else:
                    f.seek(size + (size & 1), 1)
    except (OSError, struct.error):
        return None
    return None


def avi_seconds(path: str) -> float | None:
    """Length from the AVI main header (0 frames = still recording -> None)."""
    try:
        with open(path, "rb") as f:
            h = f.read(56)
    except OSError:
        return None
    if len(h) < 56 or h[:4] != b"RIFF" or h[8:12] != b"AVI " or h[24:28] != b"avih":
        return None
    us, frames = struct.unpack("<I", h[32:36])[0], struct.unpack("<I", h[48:52])[0]
    return frames * us / 1e6 if frames and us else None


def _iso_to_epoch(s) -> float | None:
    if not isinstance(s, str) or not s:
        return None
    try:
        return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def read_sigmf_meta(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


class _Cache:
    """Details that need the file opened, kept per (path, size, mtime)."""

    def __init__(self):
        self.d: dict[str, tuple[tuple, object]] = {}

    def get(self, path: str, stamp: tuple, fn):
        hit = self.d.get(path)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        val = fn(path)
        self.d[path] = (stamp, val)
        return val

    def drop(self, paths) -> None:
        for p in paths:
            self.d.pop(p, None)


def _list_dir(folder: str, depth: int) -> list[tuple[str, os.stat_result]]:
    out = []
    try:
        with os.scandir(folder) as it:
            for de in it:
                low = de.name.lower()
                if de.name.startswith(".") or low in SKIP_NAMES:
                    continue
                try:
                    if de.is_dir(follow_symlinks=False):
                        if depth > 0:
                            out += _list_dir(de.path, depth - 1)
                    elif de.is_file():
                        out.append((de.path, de.stat()))
                except OSError:
                    continue
    except OSError:
        pass
    return out


def scan_folder(folder: str, depth: int = 1, cache: _Cache | None = None) -> list[RecEntry]:
    """Every recording in `folder` and its subfolders `depth` levels down."""
    cache = cache or _Cache()
    files = _list_dir(folder, depth)
    pairs: dict[str, dict[str, tuple[str, os.stat_result]]] = {}
    entries: list[RecEntry] = []
    for path, st in files:
        low = path.lower()
        ext = next((e for e in SIGMF_EXTS if low.endswith(e)), None)
        if ext:
            pairs.setdefault(path[:-len(ext)], {})[ext] = (path, st)
            continue
        rel = os.path.relpath(path, folder)
        e = RecEntry(path, [path], rel, classify(path), st.st_size, st.st_mtime)
        stamp = (st.st_size, st.st_mtime_ns)
        e.freq = freq_from_name(path)
        e.date = date_from_name(path)
        if e.kind == AUDIO and low.endswith(".wav"):
            info = cache.get(path, stamp, wav_info)
            if info:                              # (the "Sample rate" column stays for IQ)
                e.channels, e.length = info[1], info[2]
                e.meta = {"rate": info[0], "channels": info[1]}
        elif e.kind == VIDEO and low.endswith(".avi"):
            e.length = cache.get(path, stamp, avi_seconds)
        entries.append(e)
    for base, parts in pairs.items():
        data = parts.get(".sigmf-data")
        meta = parts.get(".sigmf-meta")
        main = data or meta
        have = [x for x in (data, meta) if x is not None]
        files_ = [p for p, _st in have]
        size = sum(st.st_size for _p, st in have)
        mtime = max(st.st_mtime for _p, st in have)
        e = RecEntry(main[0], files_, os.path.relpath(base, folder), IQ, size, mtime)
        e.freq = freq_from_name(base)
        e.date = date_from_name(base)
        if meta is not None:
            m = cache.get(meta[0], (meta[1].st_size, meta[1].st_mtime_ns), read_sigmf_meta)
            if m:
                e.meta = m
                g = m.get("global") or {}
                cap = (m.get("captures") or [{}])[0] or {}
                e.dtype = str(g.get("core:datatype") or "")
                try:
                    e.rate = float(g["core:sample_rate"]) or None
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    e.freq = float(cap["core:frequency"])
                except (KeyError, TypeError, ValueError):
                    pass
                e.date = _iso_to_epoch(cap.get("core:datetime")) or e.date
        if data is not None and e.rate:
            bps = iq_bytes_per_sample(e.dtype or "ci8")
            if bps:
                e.length = data[1].st_size / bps / e.rate
        entries.append(e)
    for e in entries:
        if e.date is None:
            e.date = e.mtime
    return entries


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------
def fmt_size(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return (f"{n:.0f} byte" + ("" if n == 1 else "s")) if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024.0
    return ""


def fmt_freq(hz: float | None) -> str:
    if not hz:
        return ""
    return f"{hz / 1e6:.6f}".rstrip("0").rstrip(".") + " MHz"


def fmt_rate(sps: float | None) -> str:
    if not sps:
        return ""
    if sps >= 1e6:
        return f"{sps / 1e6:.3f}".rstrip("0").rstrip(".") + " Msps"
    return f"{sps / 1e3:.3f}".rstrip("0").rstrip(".") + " ksps"


def fmt_length(s: float | None) -> str:
    if s is None:
        return ""
    if s < 60:
        return f"{s:.1f} s"
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_date(t: float | None) -> str:
    return _dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S") if t else ""


def _dtype_text(dt: str) -> str:
    names = {"ci8": "8-bit complex (HackRF native)", "ci16": "16-bit complex", "cf32": "32-bit float complex",
             "cu8": "8-bit unsigned complex (RTL-SDR)"}
    return names.get(dt.split("_")[0].lower(), dt) if dt else ""


# --------------------------------------------------------------------------
# The tab
# --------------------------------------------------------------------------
class _Item(QtWidgets.QTableWidgetItem):
    """Sorts by the value in UserRole + 1 (numbers or lower-case text)."""
    KEY = QtCore.Qt.UserRole + 1

    def __lt__(self, other):
        a, b = self.data(self.KEY), other.data(self.KEY)
        if a is None or b is None:
            return (a is None) < (b is None)
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


class RecordingsView(QtWidgets.QWidget):
    openIqRequested = QtCore.Signal(str)     # path of an IQ recording to play back in the app
    radioHackerRequested = QtCore.Signal(object)     # the RecEntry to take apart

    POLL_MS = 2000                           # while the tab is visible (files being recorded grow)

    def __init__(self, settings: QtCore.QSettings, folder_getter, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.folder_getter = folder_getter
        self.folder = ""
        self.entries: list[RecEntry] = []
        self._by_path: dict[str, RecEntry] = {}
        self._cache = _Cache()
        self._sig = None
        self._dirty = True
        self._preview_path = None

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Show"))
        self.type_combo = QtWidgets.QComboBox()
        for label, kind in TYPE_FILTERS:
            self.type_combo.addItem(label, kind)
        i = self.type_combo.findData(str(settings.value("rec_view_type", "") or ""))
        self.type_combo.setCurrentIndex(max(0, i))
        self.type_combo.setToolTip("Only show one kind of file")
        self.type_combo.currentIndexChanged.connect(self._filter_changed)
        top.addWidget(self.type_combo)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search names (e.g. 1090, fpv, 2026-12-20)…")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Show only files whose name, type, frequency or date contains this text")
        self.search.textChanged.connect(self._filter_changed)
        top.addWidget(self.search, 1)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.setToolTip("Read the folder again")
        refresh.clicked.connect(lambda: self.refresh(force=True))
        top.addWidget(refresh)
        open_sub = QtWidgets.QPushButton("Open .sub file…")
        open_sub.setToolTip("View a Flipper Zero .sub file from anywhere: its pulses, and what kind of remote or\n"
                            "sensor sent it. Codes are not shown.")
        open_sub.clicked.connect(self.pick_sub)
        top.addWidget(open_sub)
        open_folder = QtWidgets.QPushButton("Open folder")
        open_folder.setToolTip("Open the recordings folder in Explorer")
        open_folder.clicked.connect(self.open_folder)
        top.addWidget(open_folder)
        v.addLayout(top)

        self.folder_lbl = QtWidgets.QLabel("")
        self.folder_lbl.setStyleSheet("color: gray")
        self.folder_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(self.folder_lbl)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(4, QtCore.Qt.DescendingOrder)        # newest first
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self.open_selected())
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.setToolTip("Double-click to play or open. Right-click for more.")
        split.addWidget(self.table)

        pv = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(pv)
        pl.setContentsMargins(4, 0, 0, 0)
        self.preview_img = QtWidgets.QLabel()
        self.preview_img.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_img.setMinimumSize(200, 0)
        pl.addWidget(self.preview_img)
        self.preview_text = QtWidgets.QLabel("Select a file to see it here.")
        self.preview_text.setWordWrap(True)
        self.preview_text.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        self.preview_text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        pl.addWidget(self.preview_text, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(pv)
        split.addWidget(scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([900, 320])
        v.addWidget(split, 1)

        # ---- actions -------------------------------------------------------------------
        def act(text, tip, fn, key=None):
            a = QtGui.QAction(text, self)
            a.setToolTip(tip)
            a.setStatusTip(tip)
            a.triggered.connect(fn)
            if key is not None:
                a.setShortcut(QtGui.QKeySequence(key))
                a.setShortcutContext(QtCore.Qt.WidgetShortcut)
                self.table.addAction(a)
            return a

        self.open_act = act("▶ Play / Open", "IQ recordings play back in HackRF Studio (like a live radio); "
                            "other files open in their usual app", self.open_selected, QtCore.Qt.Key_Return)
        self.hack_act = act("🔬 Radio Hacker", "Take this signal apart in Universal Radio Hacker: see its pulses, "
                            "work out the bits and the protocol. It gets a copy of the recording.",
                            lambda: self.radioHackerRequested.emit(self.current_entry()))
        self.show_act = act("Show in folder", "Open the folder with this file selected", self.show_selected)
        self.rename_act = act("Rename…", "Give the recording a new name (both files of an IQ recording are "
                              "renamed together)", self.rename_selected, QtCore.Qt.Key_F2)
        self.delete_act = act("Delete…", "Move the selected files to the Recycle Bin",
                              self.delete_selected, QtGui.QKeySequence.Delete)
        self.copy_act = act("Copy path", "Copy the file's full path to the clipboard", self.copy_paths,
                            QtGui.QKeySequence.Copy)
        self.actions_ = [self.open_act, self.hack_act, self.show_act, self.rename_act, self.delete_act, self.copy_act]

        bar = QtWidgets.QHBoxLayout()
        self.buttons = {}
        for a in self.actions_:
            b = QtWidgets.QPushButton(a.text())
            b.setToolTip(a.toolTip())
            b.clicked.connect(a.trigger)
            bar.addWidget(b)
            self.buttons[a] = b
        bar.addStretch(1)
        self.total_lbl = QtWidgets.QLabel("")
        bar.addWidget(self.total_lbl)
        v.addLayout(bar)

        self.watcher = QtCore.QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(self._on_dir_changed)
        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(500)
        self._debounce.timeout.connect(self.refresh)
        self._poll = QtCore.QTimer(self)
        self._poll.setInterval(self.POLL_MS)
        self._poll.timeout.connect(self.refresh)
        self._selection_changed()        # the folder is read when the tab is first shown (or by refresh())

    # ---- folder ---------------------------------------------------------------------------
    def current_folder(self) -> str:
        try:
            f = self.folder_getter() if self.folder_getter else ""
        except Exception:  # noqa: BLE001 - a broken getter should not break the tab
            f = ""
        return os.path.abspath(os.path.expanduser(f or default_folder()))

    def _watch(self, dirs: list[str]) -> None:
        old = set(self.watcher.directories())
        new = {d for d in dirs if os.path.isdir(d)}
        if old - new:
            self.watcher.removePaths(sorted(old - new))
        if new - old:
            self.watcher.addPaths(sorted(new - old))

    def _on_dir_changed(self, _path: str) -> None:
        if self.isVisible():
            if not self._debounce.isActive():
                self._debounce.start()
        else:
            self._dirty = True

    def open_folder(self) -> None:
        folder = self.current_folder()
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            pass
        self._open_external(folder)

    # ---- refresh --------------------------------------------------------------------------
    def refresh(self, force: bool = False) -> None:
        folder = self.current_folder()
        if folder != self.folder:
            self.folder, force = folder, True
        self._dirty = False
        entries = scan_folder(folder, 1, self._cache)
        # only the folder itself is watched (Windows keeps a watched folder from being renamed or
        # deleted); subfolders are picked up by the poll while the tab is on screen
        self._watch([folder])
        sig = tuple(sorted((e.path, e.size, e.mtime) for e in entries))
        if sig == self._sig and not force:
            return
        same_files = self._sig is not None and {x[0] for x in sig} == {x[0] for x in self._sig}
        self._sig = sig
        self.entries = entries
        self._by_path = {e.path: e for e in entries}
        live = {p for e in entries for p in e.files}
        self._cache.drop([p for p in self._cache.d if p not in live])
        if same_files and not force:
            self._update_rows()          # files only grew (recording): no rebuild, no flicker
        else:
            self._fill()
        self._update_total()

    def _update_rows(self) -> None:
        t = self.table
        t.setSortingEnabled(False)
        for r in range(t.rowCount()):
            e = self.entry_at(r)
            if e is None:
                continue
            for c, (text, key) in ((3, (fmt_rate(e.rate), e.rate)), (5, (fmt_length(e.length), e.length)),
                                   (6, (fmt_size(e.size), e.size))):
                it = t.item(r, c)
                if it is not None and it.text() != text:
                    it.setText(text)
                    it.setData(_Item.KEY, key)
        t.setSortingEnabled(True)
        self._preview(self.current_entry() if len(self.selected_entries()) == 1 else None,
                      len(self.selected_entries()))

    def _visible_entries(self) -> list[RecEntry]:
        kind = self.type_combo.currentData() or ""
        q = self.search.text().strip().lower()
        out = []
        for e in self.entries:
            if kind and e.kind != kind:
                continue
            if q and q not in " ".join((e.name, e.kind, fmt_freq(e.freq), fmt_date(e.date))).lower():
                continue
            out.append(e)
        return out

    def _filter_changed(self, *_):
        self.settings.setValue("rec_view_type", self.type_combo.currentData() or "")
        self._fill()

    def _fill(self) -> None:
        selected = set(p for p in (e.path for e in self.selected_entries()))
        current = self.current_entry()
        vpos = self.table.verticalScrollBar().value()
        rows = self._visible_entries()
        t = self.table
        sort_col = t.horizontalHeader().sortIndicatorSection()
        sort_order = t.horizontalHeader().sortIndicatorOrder()
        t.setUpdatesEnabled(False)
        t.blockSignals(True)
        t.setSortingEnabled(False)
        t.clearContents()
        t.setRowCount(len(rows))
        for r, e in enumerate(rows):
            cells = [(e.name, e.name.lower()), (e.kind, e.kind), (fmt_freq(e.freq), e.freq),
                     (fmt_rate(e.rate), e.rate), (fmt_date(e.date), e.date), (fmt_length(e.length), e.length),
                     (fmt_size(e.size), e.size)]
            tip = "\n".join(e.files)
            for c, (text, key) in enumerate(cells):
                it = _Item(text)
                it.setData(_Item.KEY, key)
                if c == 0:
                    it.setData(QtCore.Qt.UserRole, e.path)
                    it.setToolTip(tip)
                if c >= 2:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                t.setItem(r, c, it)
        t.setSortingEnabled(True)
        t.sortByColumn(sort_col, sort_order)
        if selected or current:
            mode = QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows
            sm = t.selectionModel()
            for r in range(t.rowCount()):
                p = t.item(r, 0).data(QtCore.Qt.UserRole)
                if current is not None and p == current.path:
                    t.setCurrentCell(r, 0, QtCore.QItemSelectionModel.NoUpdate)
                if p in selected:
                    sm.select(t.model().index(r, 0), mode)
        t.blockSignals(False)
        t.setUpdatesEnabled(True)
        t.verticalScrollBar().setValue(vpos)
        self._selection_changed()

    def _update_total(self) -> None:
        total = sum(e.size for e in self.entries)
        n = sum(len(e.files) for e in self.entries)
        exists = os.path.isdir(self.folder)
        self.folder_lbl.setText(f"Folder: {QtCore.QDir.toNativeSeparators(self.folder)}"
                                + ("" if exists else "  (not created yet: it appears with your first recording)"))
        if not self.entries:
            text = "Nothing here yet. IQ and audio recordings, FPV videos and snapshots you make appear here."
        else:
            text = f"{len(self.entries)} recording{'' if len(self.entries) == 1 else 's'} " \
                   f"({n} file{'' if n == 1 else 's'}), {fmt_size(total)} in all"
        if exists:
            try:
                text += f"  |  {fmt_size(shutil.disk_usage(self.folder).free)} free on this drive"
            except OSError:
                pass
        self.total_lbl.setText(text)

    # ---- selection ----------------------------------------------------------------------
    def entry_at(self, row: int) -> RecEntry | None:
        it = self.table.item(row, 0)
        return self._by_path.get(it.data(QtCore.Qt.UserRole)) if it else None

    def current_entry(self) -> RecEntry | None:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        r = self.table.currentRow()
        if r < 0 or (rows and r not in rows):
            r = rows[0] if rows else -1
        return self.entry_at(r) if r >= 0 else None

    def selected_entries(self) -> list[RecEntry]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [e for e in (self.entry_at(r) for r in rows) if e is not None]

    def select_path(self, path: str) -> bool:
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).data(QtCore.Qt.UserRole) == path:
                self.table.selectRow(r)
                return True
        return False

    def _selection_changed(self) -> None:
        sel = self.selected_entries()
        one = len(sel) == 1
        for a, on in ((self.open_act, one), (self.show_act, one), (self.rename_act, one),
                      (self.delete_act, bool(sel)), (self.copy_act, bool(sel))):
            a.setEnabled(on)
            self.buttons[a].setEnabled(on)
        e = sel[0] if one else None
        self.hack_act.setEnabled(e is not None and e.playable_iq)
        self.buttons[self.hack_act].setEnabled(self.hack_act.isEnabled())
        self.open_act.setText("▶ Play" if e is not None and e.playable_iq else "▶ Play / Open")
        self.buttons[self.open_act].setText(self.open_act.text())
        self._preview(e, len(sel))

    # ---- preview --------------------------------------------------------------------------
    def _preview(self, e: RecEntry | None, count: int = 0) -> None:
        if e is None:
            self.preview_img.clear()
            self.preview_img.hide()
            self._preview_path = None
            self.preview_text.setText(f"{count} files selected." if count > 1 else "Select a file to see it here.")
            return
        lines = [f"<b>{html.escape(os.path.basename(e.name))}</b>", html.escape(e.kind)]
        if e.kind in (PICTURE, WEATHER):
            if self._preview_path != e.path:
                self._preview_path = e.path
                self.preview_img.setPixmap(self._thumbnail(e.path))
            self.preview_img.show()
        else:
            self.preview_img.clear()
            self.preview_img.hide()
            self._preview_path = None
        if e.kind == IQ:
            g = (e.meta or {}).get("global") or {}
            cap = ((e.meta or {}).get("captures") or [{}])[0] or {}
            rows = [("Centre frequency", fmt_freq(e.freq)), ("Sample rate", fmt_rate(e.rate)),
                    ("Sample format", _dtype_text(e.dtype)), ("Length", fmt_length(e.length)),
                    ("Recorded", fmt_date(e.date)), ("Radio", str(g.get("core:hw") or "")),
                    ("Made with", str(g.get("core:recorder") or "")),
                    ("Description", str(g.get("core:description") or "")),
                    ("Notes", f"{len((e.meta or {}).get('annotations') or [])} annotations"
                     if (e.meta or {}).get("annotations") else "")]
            if e.meta is None:
                rows.append(("", "No SigMF metadata: playing it asks for the sample rate and format."
                             if not e.path.endswith(".sigmf-data") else
                             "No .sigmf-meta file yet (still recording, or it was lost)."))
            if e.is_sigmf and not os.path.isfile(e.path):
                rows.append(("", "The .sigmf-data file is missing."))
            if cap.get("core:datetime"):
                rows.append(("Start (UTC)", str(cap["core:datetime"])))
        elif e.kind == AUDIO:
            m = e.meta or {}
            rows = [("Length", fmt_length(e.length)), ("Sample rate", f"{m['rate']} Hz" if m.get("rate") else ""),
                    ("Channels", {1: "mono", 2: "stereo"}.get(m.get("channels"), str(m.get("channels") or ""))),
                    ("Frequency", fmt_freq(e.freq)), ("Recorded", fmt_date(e.date))]
        else:
            rows = [("Length", fmt_length(e.length)), ("Frequency", fmt_freq(e.freq)), ("Date", fmt_date(e.date))]
        rows.append(("Size", fmt_size(e.size)))
        for k, val in rows:
            if val:
                lines.append(f"{html.escape(k)}: {html.escape(val)}" if k else f"<i>{html.escape(val)}</i>")
        if len(e.files) > 1:
            lines.append("Files: " + ", ".join(html.escape(os.path.basename(f)) for f in e.files))
        if e.kind == SUB:
            lines.append(self._cache.get(e.path, (e.size, e.mtime), self._sub_details))
        if e.kind == LOG:
            lines.append("<pre>" + html.escape(self._head(e.path)) + "</pre>")
        self.preview_text.setText("<br>".join(lines))

    @staticmethod
    def _thumbnail(path: str, box: int = 320) -> QtGui.QPixmap:
        r = QtGui.QImageReader(path)
        r.setAutoTransform(True)
        sz = r.size()
        if sz.isValid() and (sz.width() > box or sz.height() > box):
            r.setScaledSize(sz.scaled(box, box, QtCore.Qt.KeepAspectRatio))
        img = r.read()
        return QtGui.QPixmap.fromImage(img) if not img.isNull() else QtGui.QPixmap()

    @staticmethod
    def _head(path: str, nbytes: int = 3000, nlines: int = 40) -> str:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read(nbytes)
        except OSError:
            return ""
        return "\n".join(text.splitlines()[:nlines])

    # ---- actions --------------------------------------------------------------------------
    def _context_menu(self, pos) -> None:
        if not self.selected_entries():
            return
        m = QtWidgets.QMenu(self)
        for a in self.actions_:
            if a is self.delete_act:
                m.addSeparator()
            m.addAction(a)
        m.exec(self.table.viewport().mapToGlobal(pos))

    def open_entry(self, e: RecEntry) -> None:
        if e.playable_iq:
            self.openIqRequested.emit(e.path)
        elif e.kind == SUB:
            self.show_sub(e.path)
        elif os.path.exists(e.path):
            self._open_external(e.path)

    def open_selected(self) -> None:
        e = self.current_entry()
        if e is not None:
            self.open_entry(e)

    def pick_sub(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a Flipper .sub file", self.current_folder(),
                                                        "Flipper Sub-GHz (*.sub)")
        if path:
            self.show_sub(path)

    def show_sub(self, path: str) -> None:
        from .sub_view import SubDialog
        try:
            dlg = SubDialog(path, self)
        except (OSError, ValueError) as ex:
            self._show_error("Flipper .sub file", str(ex))
            return
        dlg.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dlg.show()

    @staticmethod
    def _sub_details(path: str) -> str:
        from . import sub_view, subfile
        try:
            s = subfile.load(path)
            return sub_view.details_html(s, sub_view.describe(s))
        except (OSError, ValueError) as ex:
            return html.escape(str(ex))

    def show_selected(self) -> None:
        e = self.current_entry()
        if e is not None:
            self._show_in_folder(e.path)

    def copy_paths(self) -> None:
        paths = [QtCore.QDir.toNativeSeparators(e.path) for e in self.selected_entries()]
        if paths:
            QtWidgets.QApplication.clipboard().setText("\n".join(paths))

    def rename_selected(self) -> None:
        e = self.current_entry()
        if e is None:
            return
        new = self.ask_new_name(e)
        if new is None:
            return
        err = self.rename_entry(e, new)
        if err:
            self._show_error("Rename", err)

    def rename_entry(self, e: RecEntry, new_name: str) -> str | None:
        """Rename a recording (keeping its extension; both files of a SigMF pair).
        Returns an error message, or None when it worked (or nothing changed)."""
        new = new_name.strip()
        if not new:
            return "Please type a name."
        if any(c in _BAD_CHARS for c in new) or new in (".", ".."):
            return 'A name can\'t contain any of these: \\ / : * ? " < > |'
        d = os.path.dirname(e.path)
        moves = []
        if e.is_sigmf:
            for ext in (".sigmf-data", ".sigmf-meta", ".sigmf"):
                if new.lower().endswith(ext):
                    new = new[:-len(ext)]
                    break
            for f in e.files:
                ext = next(x for x in SIGMF_EXTS if f.endswith(x))
                moves.append((f, os.path.join(d, new + ext)))
        else:
            ext = os.path.splitext(e.path)[1]
            if ext and new.lower().endswith(ext.lower()):
                new = new[:-len(ext)]
            moves.append((e.path, os.path.join(d, new + ext)))
        if not new.strip(" ."):
            return "Please type a name."
        same = [os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b)) for a, b in moves]
        if all(a == b for a, b in moves):
            return None
        for (_src, dst), is_same in zip(moves, same):
            if os.path.exists(dst) and not is_same:
                return f"There is already a file called {os.path.basename(dst)}."
        done = []
        try:
            for src, dst in moves:
                os.rename(src, dst)
                done.append((src, dst))
        except OSError as ex:
            for src, dst in reversed(done):          # put the pair back together
                try:
                    os.rename(dst, src)
                except OSError:
                    pass
            return (f"Could not rename {os.path.basename(e.path)} (is it playing or still recording?):\n"
                    f"{ex.strerror or ex}")
        self._cache.drop(e.files)
        self.refresh(force=True)
        self.select_path(moves[0][1])
        return None

    def delete_selected(self) -> None:
        sel = self.selected_entries()
        if sel:
            self.delete_entries(sel)

    def delete_entries(self, entries: list[RecEntry]) -> int:
        """Move recordings to the Recycle Bin after asking. Returns how many files went."""
        if not entries or not self.confirm_delete(entries):
            return 0
        moved, failed = 0, []
        for e in entries:
            for f in e.files:
                if not os.path.exists(f):
                    continue
                if self._move_to_trash(f):
                    moved += 1
                else:
                    failed.append(os.path.basename(f))
        self._cache.drop([f for e in entries for f in e.files])
        self.refresh(force=True)
        if failed:
            self._show_error("Delete", "Could not move these to the Recycle Bin (are they playing or still "
                                       "recording?):\n" + "\n".join(failed[:20]))
        return moved

    # ---- small overridable pieces (dialogs and the desktop), so tests never block ------------
    def confirm_delete(self, entries: list[RecEntry]) -> bool:
        n = len(entries)
        names = "\n".join(os.path.basename(e.name) for e in entries[:10]) + ("\n…" if n > 10 else "")
        size = fmt_size(sum(e.size for e in entries))
        what = "this recording" if n == 1 else f"these {n} recordings"
        r = QtWidgets.QMessageBox.question(
            self, "Delete", f"Move {what} ({size}) to the Recycle Bin?\n\n{names}",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        return r == QtWidgets.QMessageBox.Yes

    def ask_new_name(self, e: RecEntry) -> str | None:
        base = os.path.basename(e.name)
        stem = base if e.is_sigmf else os.path.splitext(base)[0]
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename", "New name (the file type stays the same):",
                                                  QtWidgets.QLineEdit.Normal, stem)
        return text if ok else None

    def _show_error(self, title: str, text: str) -> None:
        QtWidgets.QMessageBox.warning(self, title, text)

    @staticmethod
    def _move_to_trash(path: str) -> bool:
        r = QtCore.QFile.moveToTrash(path)
        return bool(r[0] if isinstance(r, tuple) else r)

    @staticmethod
    def _open_external(path: str) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    @staticmethod
    def _show_in_folder(path: str) -> None:
        if sys.platform.startswith("win"):
            QtCore.QProcess.startDetached("explorer.exe", ["/select,", QtCore.QDir.toNativeSeparators(path)])
        else:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(os.path.dirname(path)))

    # ---- visibility: only watch closely while the tab is on screen ------------------------------
    def showEvent(self, ev):
        super().showEvent(ev)
        self.refresh(force=self._dirty)
        self._poll.start()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        self._poll.stop()
