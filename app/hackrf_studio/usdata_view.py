"""The trunk scanner's "US list" tab: search the built-in US stations (usdata.py) near you, by state
or by name; find a trunked system's control channel; add stations to the favorites; tune one."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from . import usdata as U

COLS = ["Name", "Place", "Type", "Miles", "Frequencies (MHz)"]
RADII = [10, 25, 50, 100]
MAX_ROWS = 500


def _table(cols) -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setStretchLastSection(True)
    return t


class UsListView(QtWidgets.QWidget):
    findRequested = QtCore.Signal(object)          # Station: look for its control channel
    addRequested = QtCore.Signal(list)             # [Station]: to the favorites
    tuneRequested = QtCore.Signal(float, str, str)  # Hz, mode, name

    def __init__(self, settings: QtCore.QSettings, location, parent=None):
        """location: callable() -> (lat, lon) | None"""
        super().__init__(parent)
        self.settings, self.location = settings, location
        self.data: U.Stations | None = None
        self.shown: list[U.Station] = []
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        info = QtWidgets.QLabel("US stations by place. Pick a trunked system and press <b>Find control channel</b>: the "
                                "app checks only that system's frequencies, saves the one it finds and locks on. "
                                + U.SOURCE_NOTE)
        info.setWordWrap(True)
        v.addWidget(info)
        row = QtWidgets.QHBoxLayout()
        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("Everything", None)
        for k, name in U.KINDS.items():
            self.kind.addItem(name, k)
        self.where = QtWidgets.QComboBox()
        for r in RADII:
            self.where.addItem(f"Within {r} miles", r)
        self.where.addItem("Whole US", 0)
        self.text = QtWidgets.QLineEdit()
        self.text.setPlaceholderText("Name, city or MHz")
        self.text.setClearButtonEnabled(True)
        row.addWidget(self.kind)
        row.addWidget(self.where)
        row.addWidget(self.text, 1)
        v.addLayout(row)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = _table(COLS)
        for c, w in enumerate((260, 150, 150, 55)):
            self.table.setColumnWidth(c, w)
        self.freqs = _table(["Frequency (MHz)", "Use"])
        self.freqs.setColumnWidth(0, 130)
        self.freqs.setToolTip("Double-click a frequency to listen to it")
        split.addWidget(self.table)
        split.addWidget(self.freqs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        v.addWidget(split, 1)
        row = QtWidgets.QHBoxLayout()
        self.find_btn = QtWidgets.QPushButton("🔒 Find control channel")
        self.find_btn.clicked.connect(self._find)
        self.add_btn = QtWidgets.QPushButton("Add to favorites")
        self.add_btn.clicked.connect(self._add)
        self.tune_btn = QtWidgets.QPushButton("▶ Tune")
        self.tune_btn.setToolTip("Listen to the selected frequency")
        self.tune_btn.clicked.connect(self._tune)
        for b in (self.find_btn, self.tune_btn, self.add_btn):
            row.addWidget(b)
        self.count = QtWidgets.QLabel("")
        self.count.setWordWrap(True)
        row.addWidget(self.count, 1)
        v.addLayout(row)

        self.where.setCurrentIndex(max(0, self.where.findData(int(settings.value("uslist_miles", 25)))))
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(settings.value("uslist_kind", "safety")))))
        self._wait = QtCore.QTimer(self)
        self._wait.setSingleShot(True)
        self._wait.setInterval(250)
        self._wait.timeout.connect(self.refresh)
        self.text.textChanged.connect(lambda _t: self._wait.start())
        self.kind.currentIndexChanged.connect(lambda _i: self.refresh())
        self.where.currentIndexChanged.connect(lambda _i: self.refresh())
        self.table.itemSelectionChanged.connect(self._selected)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._activate())
        self.freqs.cellDoubleClicked.connect(lambda _r, _c: self._tune())
        self._selected()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.refresh()                                   # first time: reads the list; later: the location may differ

    def refresh(self) -> None:
        if self.data is None:
            if not self.isVisible():
                return
            try:
                self.data = U.Stations()
            except (OSError, ValueError, KeyError) as e:
                self.count.setText(f"Couldn't read the US list: {e}")
                return
            for s in self.data.states:
                self.where.addItem(s, s)
            i = self.where.findData(str(self.settings.value("uslist_state", "")))
            if i >= 0:
                self.where.blockSignals(True)
                self.where.setCurrentIndex(i)
                self.where.blockSignals(False)
        w, k = self.where.currentData(), self.kind.currentData()
        by_state = isinstance(w, str)
        self.settings.setValue("uslist_state", w if by_state else "")
        if not by_state:
            self.settings.setValue("uslist_miles", w)
        self.settings.setValue("uslist_kind", k or "")
        loc = self.location()
        note = ""
        if loc is None and w and not by_state:
            note = " Your location isn't known: set it on the Map tab, or pick a state."
        self.shown, total = self.data.search(self.text.text(), None if k is None else [k], w if by_state else "",
                                             loc, 0 if by_state else w, MAX_ROWS)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.shown))
        for r, st in enumerate(self.shown):
            typ = st.note if st.trunked or st.kind == "ham" else ""
            what = U.KINDS[st.kind] if k is None else ""
            cells = [st.name, ", ".join(x for x in (st.place, st.state) if x), " · ".join(x for x in (what, typ) if x),
                     "" if st.miles is None else f"{st.miles:.0f}",
                     ", ".join(f"{f:.5f}".rstrip("0").rstrip(".") for f in st.freqs[:12])
                     + ("…" if len(st.freqs) > 12 else "")]
            for c, val in enumerate(cells):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(val))
        more = f"The first {len(self.shown)} of {total}." if total > len(self.shown) else f"{total} found."
        self.count.setText(more + note)
        if self.shown:
            self.table.selectRow(0)
        self._selected()

    def selected(self) -> list[U.Station]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.shown[r] for r in rows if r < len(self.shown)]

    def _selected(self) -> None:
        sel = self.selected()
        st = sel[0] if sel else None
        self.find_btn.setEnabled(st is not None and st.trunked)
        self.add_btn.setEnabled(bool(sel))
        self.tune_btn.setEnabled(st is not None)
        self.freqs.setRowCount(len(st.freqs) if st else 0)
        for i, f in enumerate(st.freqs if st else ()):
            self.freqs.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{f:.5f}"))
            self.freqs.setItem(i, 1, QtWidgets.QTableWidgetItem(st.label(i)))
        if st:
            self.freqs.selectRow(0)

    def _activate(self) -> None:
        self._find() if self.find_btn.isEnabled() else self._tune()

    def _find(self) -> None:
        sel = self.selected()
        if sel and sel[0].trunked:
            self.findRequested.emit(sel[0])

    def _add(self) -> None:
        if self.selected():
            self.addRequested.emit(self.selected())

    def _tune(self) -> None:
        sel, i = self.selected(), max(0, self.freqs.currentRow())
        if sel and i < len(sel[0].freqs):
            st = sel[0]
            self.tuneRequested.emit(st.freqs[i] * 1e6, st.mode, f"{st.name} {st.label(i)}".strip())
