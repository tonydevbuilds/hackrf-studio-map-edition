"""Grouped tabs, fold-away sections and the Professional start-up style (0.12)."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from hackrf_studio import styles  # noqa: E402
from hackrf_studio.fold import make_foldable  # noqa: E402
from hackrf_studio.grouped_tabs import GroupedTabs, group_for  # noqa: E402


def test_group_for():
    assert group_for("📟 Trunk scanner") == "📻 Trunking"
    assert group_for("🔎 Scanner") == "📡 Listen"
    assert group_for("🗺 Map (aircraft, ships, APRS, drones)") == "🗺 Maps && tracking"
    assert group_for("🔧 Firmware") == "🔧 Tools"
    assert group_for("📺 Digital TV") == "📺 Video && TV"
    assert group_for("🔌 Utility meters") == "📟 Decoders"


def test_grouped_tabs_api():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    t = GroupedTabs()
    a, b, c, d = (QtWidgets.QWidget() for _ in range(4))
    t.addTab(a, "Spectrum && waterfall")
    t.addTab(b, "🔔 Alerts")
    t.addTab(d, "📻 Trunking")
    t.insertTab(t.indexOf(d), c, "📟 Trunk scanner")
    assert t.count() == 4 and t.indexOf(c) == 2 and t.widget(3) is d
    assert t.sections() == ["📡 Listen", "📻 Trunking", "🔧 Tools"]
    t.setCurrentWidget(c)
    assert t.currentWidget() is c and t.currentIndex() == 2
    t.setTabText(t.indexOf(b), "🔔 Alerts (2)")
    assert t.tabText(1) == "🔔 Alerts (2)"
    t.tabBar().setTabTextColor(1, QtGui.QColor("#ffb74d"))
    outer = QtWidgets.QTabWidget.tabBar(t)
    tools = [k for k in range(outer.count()) if QtWidgets.QTabWidget.tabText(t, k) == "🔧 Tools"][0]
    assert outer.tabTextColor(tools) == QtGui.QColor("#ffb74d")
    t.tabBar().setTabTextColor(1, QtGui.QColor())
    assert not outer.tabTextColor(tools).isValid() or outer.tabTextColor(tools) != QtGui.QColor("#ffb74d")
    t.setCurrentIndex(0)
    assert t.currentWidget() is a


def test_fold():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    s = QtCore.QSettings(os.path.join(os.environ.get("TMPDIR", "/tmp"), "fold_test.ini"), QtCore.QSettings.IniFormat)
    s.clear()
    panel = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(panel)
    g = QtWidgets.QGroupBox("Record")
    f = QtWidgets.QFormLayout(g)
    shown, hidden = QtWidgets.QLabel("a"), QtWidgets.QLabel("b")
    f.addRow(shown)
    f.addRow(hidden)
    hidden.hide()
    v.addWidget(g)
    panel.show()
    (fd,) = make_foldable(panel, s)
    assert g.title() == "▾ Record"
    fd.set_folded(True)
    assert not shown.isVisibleTo(g) and g.title() == "▸ Record" and s.value("fold/Record", type=bool)
    fd.set_folded(False)
    assert shown.isVisibleTo(g) and not hidden.isVisibleTo(g)   # what was hidden before stays hidden


def test_professional_default():
    assert styles.DEFAULT == "professional"
    assert styles.get(None).key == "professional"
    assert "QTabBar::tab" in styles.stylesheet(styles.get("professional"), __import__("hackrf_studio.skins").skins.SKINS[0])
    assert {"standard", "starship", "vintage_walnut"} <= set(styles.BY_KEY)


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
    print("all passed")
