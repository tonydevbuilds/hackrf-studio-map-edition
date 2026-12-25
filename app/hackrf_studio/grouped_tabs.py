"""The main window's tabs, grouped: a short row of sections (Listen, Maps, Video, Decoders, Trunking,
Tools), each with its own row of pages. It keeps the QTabWidget calls the app uses (addTab, indexOf,
setCurrentWidget, setTabText, tabBar().setTabTextColor...) working on the flat list of pages, so the
rest of the app doesn't need to know about the groups."""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

# Section name, then words that put a page in it (matched against the page's label, first match wins).
GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("📡 Listen", ("spectrum", "scanner", "band survey", "history", "recordings")),
    ("🗺 Maps && tracking", ("map", "drones", "balloons", "acars", "signal finder")),
    ("📺 Video && TV", ("fpv", "digital tv", "camera")),
    ("📟 Decoders", ("decoders", "satellites", "lora", "sensors", "meters", "railroad", "hotspots")),
    ("📻 Trunking", ("trunk",)),
    ("🔧 Tools", ("alerts", "phone remote", "firmware")),
    ("📤 Transmit", ("transmit",)),
]
OTHER = "🔧 Tools"


def group_for(label: str) -> str:
    low = label.lower().replace("&&", "&")
    if "trunk" in low:                         # "Trunk scanner" belongs with trunking, not the scanner
        return "📻 Trunking"
    for name, words in GROUPS:
        if any(w in low for w in words):
            return name
    return OTHER


class _BarProxy:
    """Stands in for tabBar(): a colour set on a page's tab also marks its section's tab."""

    def __init__(self, owner: GroupedTabs):
        self._o = owner

    def setTabTextColor(self, index: int, color: QtGui.QColor):
        o = self._o
        w = o.widget(index)
        if w is None:
            return
        inner = o._inner_of(w)
        inner.tabBar().setTabTextColor(inner.indexOf(w), color)
        o._colors[w] = QtGui.QColor(color) if color is not None and QtGui.QColor(color).isValid() else None
        o._refresh_group_color(inner)

    def __getattr__(self, name):              # anything else goes to the section bar
        return getattr(self._o._outer_bar(), name)


class GroupedTabs(QtWidgets.QTabWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pages: list[QtWidgets.QWidget] = []
        self._inner: dict[str, QtWidgets.QTabWidget] = {}
        self._colors: dict[QtWidgets.QWidget, QtGui.QColor | None] = {}
        self._proxy = _BarProxy(self)
        self.setDocumentMode(True)
        for name, _w in GROUPS:                # sections in a fixed order; empty ones stay hidden
            t = QtWidgets.QTabWidget()
            t.setDocumentMode(True)
            t.setObjectName("subtabs")
            t.setUsesScrollButtons(True)
            self._inner[name] = t
            super().addTab(t, name)
            super().setTabVisible(super().indexOf(t), False)

    # ---- helpers
    def _outer_bar(self) -> QtWidgets.QTabBar:
        return super().tabBar()

    def _inner_of(self, w: QtWidgets.QWidget) -> QtWidgets.QTabWidget:
        for t in self._inner.values():
            if t.indexOf(w) >= 0:
                return t
        raise ValueError("not a page of these tabs")

    def _refresh_group_color(self, inner: QtWidgets.QTabWidget):
        col = None
        for k in range(inner.count()):
            c = self._colors.get(inner.widget(k))
            if c is not None:
                col = c
                break
        super().tabBar().setTabTextColor(super().indexOf(inner), col if col is not None else QtGui.QColor())

    def _place(self, w: QtWidgets.QWidget, label: str, at: int | None) -> int:
        inner = self._inner[group_for(label)]
        # keep the pages' order inside the section the same as the flat order
        pos = inner.count()
        if at is not None:
            later = [p for p in self._pages[at:] if inner.indexOf(p) >= 0]
            if later:
                pos = inner.indexOf(later[0])
        inner.insertTab(pos, w, label)
        super().setTabVisible(super().indexOf(inner), True)
        if at is None or at >= len(self._pages):
            self._pages.append(w)
            return len(self._pages) - 1
        self._pages.insert(max(0, at), w)
        return max(0, at)

    # ---- the QTabWidget calls the app uses, on the flat list of pages
    def addTab(self, w, label):                # noqa: N802 - Qt naming
        return self._place(w, label, None)

    def insertTab(self, index, w, label):      # noqa: N802
        return self._place(w, label, index)

    def count(self):
        return len(self._pages)

    def widget(self, index):
        return self._pages[index] if 0 <= index < len(self._pages) else None

    def indexOf(self, w):                      # noqa: N802
        try:
            return self._pages.index(w)
        except ValueError:
            return -1

    def currentWidget(self):                   # noqa: N802
        inner = super().currentWidget()
        return inner.currentWidget() if isinstance(inner, QtWidgets.QTabWidget) else None

    def currentIndex(self):                    # noqa: N802
        return self.indexOf(self.currentWidget())

    def setCurrentWidget(self, w):             # noqa: N802
        if self.indexOf(w) < 0:
            return
        inner = self._inner_of(w)
        inner.setCurrentWidget(w)
        super().setCurrentWidget(inner)

    def setCurrentIndex(self, index):          # noqa: N802
        w = self.widget(index)
        if w is not None:
            self.setCurrentWidget(w)

    def tabText(self, index):                  # noqa: N802
        w = self.widget(index)
        if w is None:
            return ""
        inner = self._inner_of(w)
        return inner.tabText(inner.indexOf(w))

    def setTabText(self, index, text):         # noqa: N802
        w = self.widget(index)
        if w is not None:
            inner = self._inner_of(w)
            inner.setTabText(inner.indexOf(w), text)

    def setTabEnabled(self, index, on):        # noqa: N802
        w = self.widget(index)
        if w is not None:
            inner = self._inner_of(w)
            inner.setTabEnabled(inner.indexOf(w), on)

    def setTabToolTip(self, index, tip):       # noqa: N802
        w = self.widget(index)
        if w is not None:
            inner = self._inner_of(w)
            inner.setTabToolTip(inner.indexOf(w), tip)

    def setTabVisible(self, index, on):        # noqa: N802
        w = self.widget(index)
        if w is not None:
            inner = self._inner_of(w)
            inner.setTabVisible(inner.indexOf(w), on)

    def tabBar(self):                          # noqa: N802
        return self._proxy

    def sections(self) -> list[str]:
        """Names of the sections that have pages, in order (for tests)."""
        return [super(GroupedTabs, self).tabText(k) for k in range(super().count())
                if super().isTabVisible(k)]
