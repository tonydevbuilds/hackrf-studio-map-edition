"""The Ask panel: a chat with the help assistant, and the switch between the built-in guide and the small AI."""
from __future__ import annotations

import html
import re
import threading

from PySide6 import QtCore, QtWidgets

from . import localai
from .assistant import Action, Answer, Context, Guide

GUIDE, AI = "guide", "ai"
HELLO = "Ask me how to do something, or what you're looking at. For example:"
EXAMPLES = ("What is this signal?", "How do I see planes?", "Scan marine", "Best settings for the airband")


def to_html(text: str) -> str:
    """Plain answer text to HTML: "1. " lines become a list, everything else paragraphs. Nothing else is markup."""
    out, items = [], []

    def flush():
        if items:
            out.append("<ol style='margin:2px 0 2px -18px'>" + "".join(f"<li>{x}</li>" for x in items) + "</ol>")
            items.clear()
    for line in text.replace("**", "").split("\n"):
        line = line.strip()
        m = re.match(r"\d+[.)]\s+(.*)", line)
        if m:
            items.append(html.escape(m.group(1)))
        elif line:
            flush()
            out.append(f"<p style='margin:2px 0'>{html.escape(line)}</p>")
    flush()
    return "".join(out)


class _Bubble(QtWidgets.QFrame):
    """One message, with the buttons that go with it."""
    clicked = QtCore.Signal(object)

    def __init__(self, mine: bool):
        super().__init__()
        self.mine, self.plain = mine, ""
        self.setObjectName("askMine" if mine else "askAnswer")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(9, 6, 9, 6)
        self.label = QtWidgets.QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(QtCore.Qt.RichText)
        self.label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(self.label)
        self.buttons: list[QtWidgets.QPushButton] = []
        if mine:
            # palette roles, so it follows every skin; only this frame, not the label in it
            self.setStyleSheet("#askMine { border-left: 3px solid palette(highlight); }")

    def set_text(self, text: str):
        self.plain = text
        self.label.setText(f"<b>{to_html(text)}</b>" if self.mine else to_html(text))

    def set_actions(self, actions):
        for a in actions:
            b = QtWidgets.QPushButton(a.label)
            b.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Fixed)
            b.clicked.connect(lambda _on=False, a=a: self.clicked.emit(a))
            self.layout().addWidget(b, 0, QtCore.Qt.AlignLeft)
            self.buttons.append(b)


class AssistantView(QtWidgets.QWidget):
    actionRequested = QtCore.Signal(object)         # assistant.Action, when its button is pressed

    _piece = QtCore.Signal(int, str)
    _answered = QtCore.Signal(int, object)
    _failed = QtCore.Signal(int, str)
    _progress = QtCore.Signal(object, object, str)  # object: byte counts don't fit a 32-bit int
    _installed = QtCore.Signal(str)                 # "" = fine, "cancelled", or what went wrong

    def __init__(self, settings, context=lambda: Context(), identify=lambda: "", guide: Guide | None = None,
                 store: localai.Store | None = None):
        super().__init__()
        self.settings, self.context, self.identify = settings, context, identify
        self.guide = guide or Guide()
        self.store = store or localai.Store()
        self.server = localai.Server(self.store)
        self.history: list[tuple[str, str]] = []
        self._id = 0                                # the question being answered; older threads are ignored
        self._cancel = threading.Event()
        self._install_cancel: threading.Event | None = None
        self._live: _Bubble | None = None
        self._question = ""

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Answers from"))
        self.engine_combo = QtWidgets.QComboBox()
        self.engine_combo.addItem("Built-in guide (no AI)", GUIDE)
        self.engine_combo.addItem("Small AI on this PC", AI)
        self.engine_combo.setToolTip("Built-in guide: instant, finds the closest written answer.\n"
                                     "Small AI: understands looser questions. One download, then works offline.\n"
                                     "Neither sends your questions anywhere.")
        row.addWidget(self.engine_combo, 1)
        self.more_btn = QtWidgets.QToolButton()
        self.more_btn.setText("⋯")
        self.more_btn.setToolTip("Clear the chat, or remove the small AI")
        self.more_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.more_btn)
        menu.addAction("Clear the chat", self.clear)
        self.remove_act = menu.addAction("Remove the small AI from this PC…", self.on_remove)
        self.more_btn.setMenu(menu)
        row.addWidget(self.more_btn)
        v.addLayout(row)

        # what the small AI needs before it can be used
        self.setup = QtWidgets.QFrame()
        s = QtWidgets.QVBoxLayout(self.setup)
        s.setContentsMargins(0, 2, 0, 2)
        self.setup_lbl = QtWidgets.QLabel()
        self.setup_lbl.setWordWrap(True)
        s.addWidget(self.setup_lbl)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1000)
        s.addWidget(self.bar)
        r2 = QtWidgets.QHBoxLayout()
        self.get_btn = QtWidgets.QPushButton("Download")
        self.get_btn.clicked.connect(self.on_download)
        self.stop_get_btn = QtWidgets.QPushButton("Cancel")
        self.stop_get_btn.clicked.connect(self.on_cancel_download)
        r2.addWidget(self.get_btn)
        r2.addWidget(self.stop_get_btn)
        r2.addStretch(1)
        s.addLayout(r2)
        v.addWidget(self.setup)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        inner = QtWidgets.QWidget()
        self.log = QtWidgets.QVBoxLayout(inner)
        self.log.setContentsMargins(0, 0, 0, 0)
        self.log.addStretch(1)
        self.scroll.setWidget(inner)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._follow)
        v.addWidget(self.scroll, 1)

        row = QtWidgets.QHBoxLayout()
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText("Ask a question")
        self.edit.setMaxLength(500)
        self.edit.returnPressed.connect(self.on_ask)
        row.addWidget(self.edit, 1)
        self.ask_btn = QtWidgets.QPushButton("Ask")
        self.ask_btn.clicked.connect(self.on_ask_or_stop)
        row.addWidget(self.ask_btn)
        v.addLayout(row)

        self._piece.connect(self._on_piece)
        self._answered.connect(self._on_answered)
        self._failed.connect(self._on_failed)
        self._progress.connect(self._on_progress)
        self._installed.connect(self._on_installed)
        i = self.engine_combo.findData(str(settings.value("assistant_engine", GUIDE)))
        self.engine_combo.setCurrentIndex(max(0, i))
        self.engine_combo.currentIndexChanged.connect(self.on_engine)
        self.idle = QtCore.QTimer(self)
        self.idle.timeout.connect(self.server.stop_if_idle)
        self.idle.start(30_000)
        self._update_setup()
        self.clear()

    # ---- which engine -------------------------------------------------------------------
    def engine(self) -> str:
        return self.engine_combo.currentData()

    def on_engine(self, _i=None):
        self.settings.setValue("assistant_engine", self.engine())
        if self.engine() == GUIDE:
            self._stop_answer()
            self.server.stop()                      # give its memory back
        self._update_setup()

    def _update_setup(self, note: str = ""):
        busy = self._install_cancel is not None
        ready = self.store.installed()
        self.setup.setVisible(self.engine() == AI and (busy or not ready))
        self.bar.setVisible(busy)
        self.stop_get_btn.setVisible(busy)
        self.get_btn.setVisible(not busy)
        self.remove_act.setEnabled(not busy and self.store.size_on_disk() > 0)
        if not busy and not ready:
            left, whole = self.store.bytes_to_get(), self.store.runtime.size + self.store.model.size
            self.get_btn.setText("Download" if left >= whole else "Continue the download")
            self.setup_lbl.setText(note or f"The small AI is a one-time {left / 1e9:.1f} GB download. After that it works "
                                   "offline, and your questions stay on this PC. The built-in guide answers until "
                                   "it's here.")

    def on_download(self):
        if self._install_cancel is not None:
            return
        stop = self._install_cancel = threading.Event()
        self.setup_lbl.setText("Downloading the small AI. You can keep using the app.")
        self.bar.setValue(0)
        self.bar.setFormat("Starting…")
        self._update_setup()

        def work():
            last = [0.0, -1.0, ""]

            def progress(done, total, label):
                frac = done / total
                if label != last[2] or frac - last[1] >= 0.001 or done >= total:
                    last[1:] = [frac, label]
                    self._emit(self._progress, done, total, label)
            try:
                self.store.install(progress, stop.is_set)
                msg = ""
            except localai.Cancelled:
                msg = "cancelled"
            except localai.LocalAIError as e:
                msg = str(e)
            except Exception as e:  # noqa: BLE001 - shown to the person
                msg = f"Couldn't set up the small AI: {e}"
            self._emit(self._installed, msg)
        threading.Thread(target=work, name="assistant-download", daemon=True).start()

    def on_cancel_download(self):
        if self._install_cancel is not None:
            self._install_cancel.set()

    def _on_progress(self, done, total, label):
        self.bar.setValue(int(1000 * done / total))
        what = f"{done / 1e9:.2f} of {total / 1e9:.2f} GB" if total >= 1e9 else f"{done / 1e6:.0f} of {total / 1e6:.0f} MB"
        self.bar.setFormat(label[:1].upper() + label[1:] + ("" if label.startswith("checking") else ": " + what))

    def _on_installed(self, msg: str):
        self._install_cancel = None
        self._update_setup("The download is paused. What it got so far is kept." if msg == "cancelled" else msg)
        if not msg:
            self._note("The small AI is ready. The first answer takes longest, while it loads.")

    def on_remove(self):
        gb = self.store.size_on_disk() / 1e9
        if QtWidgets.QMessageBox.question(
                self, "Remove the small AI", f"Delete the small AI from this PC and free {gb:.1f} GB? You can download it "
                "again later.") != QtWidgets.QMessageBox.Yes:
            return
        self.engine_combo.setCurrentIndex(self.engine_combo.findData(GUIDE))
        self.server.stop()
        try:
            self.store.remove()
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Remove the small AI", f"Some files couldn't be deleted:\n{e}")
        self._update_setup()

    # ---- the chat -----------------------------------------------------------------------
    def clear(self):
        self._stop_answer()
        self.history.clear()
        while self.log.count() > 1:
            w = self.log.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        self._add(HELLO, [Action(e, "ask", e) for e in EXAMPLES])

    def _add(self, text: str, actions=(), mine: bool = False) -> _Bubble:
        b = _Bubble(mine)
        b.set_text(text)
        b.set_actions(actions)
        b.clicked.connect(self._on_action)
        self.log.insertWidget(self.log.count() - 1, b)
        return b

    def _note(self, text: str):
        self._add(text)

    def _follow(self, _lo, hi):
        self.scroll.verticalScrollBar().setValue(hi)

    def _on_action(self, a: Action):
        if a.kind == "ask":
            self.ask(a.arg)
        else:
            self.actionRequested.emit(a)

    def on_ask(self):
        q = self.edit.text().strip()
        if q:
            self.edit.clear()
            self.ask(q)

    def on_ask_or_stop(self):
        if self._live is not None:
            self._stop_answer()
        else:
            self.on_ask()

    def ask(self, q: str):
        self._stop_answer()
        self._add(q, mine=True)
        ctx = self.context()
        if self.engine() == AI and self.store.installed():
            self._ask_ai(q, ctx)
        else:
            self._finish(q, self.guide.answer(q, ctx))

    def _finish(self, q: str, a: Answer, bubble: _Bubble | None = None):
        if a.kind == "identify" and not a.text:
            res = self.identify()                   # a dict of measurements, or why there are none
            a = self.guide.describe_signal(res) if isinstance(res, dict) else Answer(res, kind="identify")
        if bubble is None:
            self._add(a.text, a.actions)
        else:
            bubble.set_text(a.text)
            bubble.set_actions(a.actions)
        self.history = (self.history + [(q, a.text)])[-4:]

    # ---- the small AI, on its own thread --------------------------------------------------
    def _ask_ai(self, q: str, ctx: Context):
        self._id += 1
        n, self._question = self._id, q
        stop = self._cancel = threading.Event()
        self._live = self._add("Thinking…" if self.server.running() else "Starting the small AI…")
        self._live.plain = ""
        self.ask_btn.setText("Stop")
        history = list(self.history)

        def work():
            try:
                a = localai.ask(self.server, self.guide, q, ctx, history, lambda t: self._emit(self._piece, n, t),
                                stop.is_set)
                self._emit(self._answered, n, a)
            except localai.Cancelled:
                pass
            except Exception as e:  # noqa: BLE001 - shown to the person, with the guide's answer
                if not stop.is_set():
                    self._emit(self._failed, n, str(e))
        threading.Thread(target=work, name="assistant", daemon=True).start()

    @staticmethod
    def _emit(sig, *args):
        try:
            sig.emit(*args)
        except RuntimeError:                        # the app closed meanwhile
            pass

    def _done(self) -> _Bubble | None:
        b, self._live = self._live, None
        self.ask_btn.setText("Ask")
        return b

    def _stop_answer(self):
        if self._live is None:
            return
        self._cancel.set()
        self._id += 1                               # whatever still arrives belongs to nobody
        b = self._done()
        b.set_text((b.plain + "\n" if b.plain else "") + "(Stopped.)")

    def _on_piece(self, n: int, text: str):
        if n == self._id and self._live is not None:
            self._live.set_text(self._live.plain + text)

    def _on_answered(self, n: int, a: Answer):
        if n == self._id and self._live is not None:
            self._finish(self._question, a, self._done())

    def _on_failed(self, n: int, why: str):
        if n != self._id or self._live is None:
            return
        b = self._done()
        b.set_text(why + "\nHere's what the built-in guide says instead:")
        self._finish(self._question, self.guide.answer(self._question, self.context()))

    def shutdown(self):
        self._cancel.set()
        self._id += 1
        if self._install_cancel is not None:
            self._install_cancel.set()
        self.idle.stop()
        self.server.stop()
