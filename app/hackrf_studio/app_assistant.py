"""The help assistant's place in the main window: the Ask panel, and what its buttons do."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .assistant import Context
from .assistant_topics import CALLS, PAGES
from .assistant_view import AssistantView


class AssistantMixin:
    def _build_assistant(self):
        self.assistant = AssistantView(self.settings, self._assistant_context, self.measure_signal)
        self.assistant.actionRequested.connect(self.on_assistant_action)
        d = self.assistant_dock = QtWidgets.QDockWidget("Ask")
        d.setObjectName("assistant")
        d.setWidget(self.assistant)
        d.setMinimumWidth(300)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, d)
        d.hide()
        b = self.ask_btn = QtWidgets.QToolButton()
        b.setText("💬 Ask")
        b.setToolTip("Ask how to do something, or what a signal is (F1)")
        b.setAutoRaise(True)
        b.setStyleSheet("QToolButton { padding: 1px 8px; margin: 1px; }")      # no taller than the menus
        b.clicked.connect(self.toggle_assistant)
        self.menuBar().setCornerWidget(b)
        QtGui.QShortcut(QtGui.QKeySequence("F1"), self, activated=self.open_assistant)

    def toggle_assistant(self):
        if self.assistant_dock.isVisible() and not self.assistant_dock.visibleRegion().isEmpty():
            self.assistant_dock.hide()
        else:
            self.open_assistant()

    def open_assistant(self):
        d, fr = self.assistant_dock, self.presets_dock
        if d.isHidden() and not d.isFloating() and not fr.isFloating() and not fr.isHidden() \
                and self.dockWidgetArea(fr) == QtCore.Qt.RightDockWidgetArea:
            self.tabifyDockWidget(fr, d)            # share the Frequencies panel's place, so the waterfall keeps its width
        d.show()
        d.raise_()
        self.assistant.edit.setFocus()

    # ---- what it can see ------------------------------------------------------------------
    def _assistant_context(self) -> Context:
        e = self.engine
        page = self.tabs.tabText(self.tabs.currentIndex()).replace("&&", "&")
        return Context(float(e.listen_freq or 0.0), self.mode_combo.currentText(), e.source is not None,
                       bool(getattr(e, "overload", False)), page.lstrip("".join(c for c in page if ord(c) > 0x2000) + " "))

    # ---- what its buttons do ----------------------------------------------------------------
    def on_assistant_action(self, a):
        """Runs only when the person presses a button under an answer. None of them transmits."""
        if a.kind == "page":
            w = self
            for name in PAGES[a.arg].split("."):
                w = getattr(w, name, None)
            if w is None:
                self.status("That tab isn't available in this copy of the app.")
            else:
                self._show(w)
        elif a.kind == "preset":
            if a.arg.is_range:
                self.on_scan_preset(a.arg)
                return
            self.on_preset(a.arg)
            if self.engine.source is None and self.tabs.currentWidget() in (self.view, self.decoders):
                self.start_btn.setChecked(True)
        elif a.kind == "range":
            self.on_scan_preset(a.arg)
        elif a.kind == "group":
            self.on_scan_group(a.arg)
        elif a.kind == "survey":
            self.on_survey_range(*a.arg)
        elif a.kind == "control":
            self._point_at(getattr(self, a.arg))
        elif a.kind == "call" and a.arg in CALLS:
            getattr(self, a.arg)()

    def assistant_identify(self):
        self.open_assistant()
        self.assistant.ask("What is this signal?")

    def check_updates_now(self):
        self.check_updates(quiet=False)

    def _point_at(self, w):
        """Unfold and scroll to a control, and mark it for a moment."""
        w = w[0] if isinstance(w, tuple) else w     # sliders are (row, slider, step)
        dock = self.findChild(QtWidgets.QDockWidget, "controls")
        dock.show()
        dock.raise_()
        p = w.parentWidget()
        while p is not None and p is not dock:
            folder = getattr(p, "_folder", None)
            if folder is not None and folder.folded:
                folder.set_folded(False)
            p = p.parentWidget()

        def show():
            dock.widget().ensureWidgetVisible(w, 20, 60)
            ring = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Rectangle, w.parentWidget())
            ring.setGeometry(w.geometry().adjusted(-3, -3, 3, 3))
            ring.show()
            self._ring = ring
            QtCore.QTimer.singleShot(2500, ring.deleteLater)
        QtCore.QTimer.singleShot(50, show)          # after the unfolded section has been laid out

    def measure_signal(self):
        """sigid's measurements of the signal at the tuned frequency, or a sentence saying why there are none."""
        if self.engine.source is None:
            return "Start the radio first, then tune to the signal."
        return self._identify(self.engine.listen_freq) or ("There's nothing recent to measure yet. Let the radio run a "
                                                           "second and try again.")
