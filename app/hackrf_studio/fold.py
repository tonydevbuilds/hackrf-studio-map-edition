"""Fold-away sections for the Controls panel: click a section's heading to hide or show it.
Which sections are folded is saved between runs."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

OPEN, SHUT = "▾ ", "▸ "


def _name(g: QtWidgets.QGroupBox) -> str:
    t = g.title()
    return t[2:] if t.startswith((OPEN, SHUT)) else t


class _Folder(QtCore.QObject):
    def __init__(self, g: QtWidgets.QGroupBox, settings):
        super().__init__(g)
        self.g, self.settings = g, settings
        self.hidden: list[QtWidgets.QWidget] = []
        self.folded = False
        g.setToolTip("Click the heading to fold this section away or open it again.")
        g.installEventFilter(self)
        if settings is not None and settings.value(f"fold/{_name(g)}", False, type=bool):
            self.set_folded(True)
        else:
            g.setTitle(OPEN + _name(g))

    def set_folded(self, on: bool):
        g = self.g
        if on and not self.folded:
            self.hidden = [w for w in g.findChildren(QtWidgets.QWidget, options=QtCore.Qt.FindDirectChildrenOnly)
                           if w.isVisibleTo(g)]
            for w in self.hidden:
                w.hide()
        elif not on and self.folded:
            for w in self.hidden:
                w.show()
            self.hidden = []
        self.folded = on
        g.setTitle((SHUT if on else OPEN) + _name(g))
        if self.settings is not None:
            self.settings.setValue(f"fold/{_name(g)}", on)

    def eventFilter(self, obj, ev):           # noqa: N802 - Qt naming
        if ev.type() == QtCore.QEvent.MouseButtonRelease and ev.button() == QtCore.Qt.LeftButton:
            if ev.position().y() <= self.g.fontMetrics().height() + 8:
                self.set_folded(not self.folded)
                return True
        return False


def make_foldable(panel: QtWidgets.QWidget, settings=None) -> list[_Folder]:
    """Make every top-level section (QGroupBox) of the panel foldable."""
    out = []
    for g in panel.findChildren(QtWidgets.QGroupBox, options=QtCore.Qt.FindDirectChildrenOnly):
        f = _Folder(g, settings)
        g._folder = f
        out.append(f)
    return out
