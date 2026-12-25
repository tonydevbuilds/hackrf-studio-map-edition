"""The Display group's controls, the "More display settings…" dialog and the start-up
"open on FM radio" step.

`DisplayControls(win, form)` adds its rows to the Display group (the app builds FFT
size, Response, Floor and Ceiling first and this class takes them over), keeps a
`displays.DisplaySettings` in step with every control, applies it to the spectrum view,
the scopes and the engine (FFT size, spectra a second), and saves it in the settings
half a second after the last change.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import displays as D


def _hslider(lo, hi, val, tip=""):
    s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    if tip:
        s.setToolTip(tip)
    return s


def _row(*widgets, stretch_last=False):
    w = QtWidgets.QWidget()
    h = QtWidgets.QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(4)
    for x in widgets:
        h.addWidget(x)
    if stretch_last:
        h.addStretch(1)
    return w


class DisplayControls(QtCore.QObject):
    gpuChanged = QtCore.Signal()

    def __init__(self, win, form: QtWidgets.QFormLayout):
        super().__init__(win)
        self.win, self.view, self.settings = win, win.view, win.settings
        self.opts = D.load(self.settings)
        self.gpu = D.gpu_extras()
        self.dialog = None
        self._save_timer = QtCore.QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(500)
        self._save_timer.timeout.connect(self.save)
        o = self.opts

        # --- the app's own rows: FFT size, Response, Floor, Ceiling -------------------------
        self.fft = win.fft_combo
        self.fft.setToolTip("Frequency resolution of the spectrum and waterfall.\n"
                            "Bigger = finer detail, more work for the computer.")
        self._fill_fft()
        self.fft.currentIndexChanged.connect(self._fft_picked)
        win.avg_slider[1].setValue(o.response)
        win.lo_slider[1].setValue(o.floor)
        win.hi_slider[1].setValue(o.ceiling)
        win.avg_slider[1].valueChanged.connect(lambda v: self._set("response", v, apply=False))
        win.lo_slider[1].valueChanged.connect(lambda v: self._set("floor", v, apply=False))
        win.hi_slider[1].valueChanged.connect(lambda v: self._set("ceiling", v, apply=False))

        # --- contrast, palette, waterfall speed ---------------------------------------------
        self.gamma = _hslider(20, 300, int(o.gamma * 100),
                              "Contrast of the waterfall colours.\nLeft: weak signals brighter. "
                              "Right: darker noise, strong signals stand out.")
        self.gamma_lbl = QtWidgets.QLabel()
        self.gamma_lbl.setMinimumWidth(52)
        self.gamma.valueChanged.connect(lambda v: self._set("gamma", v / 100.0))
        form.addRow("Contrast", _row(self.gamma, self.gamma_lbl))
        self.palette = QtWidgets.QComboBox()
        for k, (label, _stops) in D.PALETTES.items():
            self.palette.addItem(label, k)
        self.palette.setToolTip("Waterfall colours. \"Skin colours\" follows the Skins menu.")
        self.palette.currentIndexChanged.connect(lambda _i: self._set("palette", self.palette.currentData()))
        form.addRow("Colours", self.palette)
        self.speed = _hslider(1, int(D.limits(self.gpu)["fps"]), int(o.wf_rate),
                              "Waterfall speed: new rows a second. Slower = more history on screen.")
        self.speed_lbl = QtWidgets.QLabel()
        self.speed_lbl.setMinimumWidth(52)
        self.speed.valueChanged.connect(lambda v: self._set("wf_rate", float(v)))
        form.addRow("Waterfall", _row(self.speed, self.speed_lbl))

        # --- buttons and traces ---------------------------------------------------------------
        auto = QtWidgets.QPushButton("Auto levels")
        auto.setToolTip("Set Floor and Ceiling from what's on screen now")
        auto.clicked.connect(win.on_auto_levels)
        full = QtWidgets.QPushButton("⤢ Full span")
        full.setToolTip("Zoom back out to the whole band.\nZoom in with the mouse wheel on the spectrum or\n"
                        "waterfall, drag to pan, double-click to zoom out.")
        full.clicked.connect(self.view.reset_zoom)
        form.addRow(_row(auto, full))
        self.peak = QtWidgets.QCheckBox("Peak")
        self.peak.setToolTip("Peak hold: the highest level each frequency reached\n"
                             "(fall-off and colour under More display settings)")
        self.minh = QtWidgets.QCheckBox("Min")
        self.minh.setToolTip("Min hold: the lowest level (shows the true noise floor)")
        self.avg = QtWidgets.QCheckBox("Average")
        self.avg.setToolTip("A long average line (a few seconds), to see weak steady signals")
        self.peak.toggled.connect(lambda on: (self._set("peak", on), self.view.reset_peak()))
        self.minh.toggled.connect(lambda on: (self._set("minhold", on), self.view.reset_peak()))
        self.avg.toggled.connect(lambda on: self._set("average", on))
        form.addRow("Hold", _row(self.peak, self.minh, self.avg, stretch_last=True))
        win.peak_chk = self.peak                 # old name, still used by a few places

        # --- scopes ---------------------------------------------------------------------------
        self.scope = QtWidgets.QComboBox()
        self.scope.setToolTip("An extra view beside the spectrum: oscilloscope, IQ constellation,\n"
                              "persistence spectrum, audio spectrum (and a 3D waterfall in the\n"
                              "GPU edition). A second one is under More display settings.")
        self._fill_scope_combo()
        self.scope.currentIndexChanged.connect(lambda _i: self._set("scope1", self.scope.currentData()))
        form.addRow("Scope", self.scope)
        more = QtWidgets.QPushButton("More display settings…")
        more.clicked.connect(self.show_dialog)
        form.addRow(more)

        self.view.optionsChanged.connect(self._view_changed)
        self.view.bandChanged.connect(lambda _c, _r: self._apply_fft())
        self.tap = D.AudioTap(win.audio)
        self.view.scopes.attach(win.engine, self.tap)
        self.gpuChanged.connect(self._gpu_check)
        try:
            from . import accel
            accel.on_change(self.gpuChanged.emit)   # may be called from the GPU tuner's thread
        except Exception:  # noqa: BLE001
            pass
        self.sync_widgets()
        self.apply()

    # ------------------------------------------------------------------ helpers
    def _fill_fft(self):
        self.fft.blockSignals(True)
        self.fft.clear()
        for n in D.ALL_FFT_SIZES:
            self.fft.addItem(f"{n:,}".replace(",", " ") if n >= 10000 else str(n), n)
            if n in D.GPU_FFT_SIZES and not self.gpu:
                it = self.fft.model().item(self.fft.count() - 1)
                it.setEnabled(False)
                it.setToolTip(D.gpu_reason())
        if self.opts.fft not in D.fft_sizes(self.gpu):
            self.opts.fft = 16384
        self.fft.setCurrentIndex(max(0, self.fft.findData(self.opts.fft)))
        self.fft.blockSignals(False)

    def _fill_scope_combo(self):
        self.scope.blockSignals(True)
        self.scope.clear()
        for k in D.SCOPES:
            self.scope.addItem(D.SCOPE_LABELS[k], k)
            if k in D.GPU_ONLY_SCOPES and not self.gpu:
                it = self.scope.model().item(self.scope.count() - 1)
                it.setEnabled(False)
                it.setToolTip(D.gpu_reason())
        self.scope.setCurrentIndex(max(0, self.scope.findData(self.opts.scope1)))
        self.scope.blockSignals(False)

    def _rate(self) -> float:
        src = self.win.engine.source
        if src is not None:
            return float(src.sample_rate)
        r = self.win.rate_combo.currentData()
        return float(r) if r else self.view.rate

    def _apply_fft(self):
        self.win.engine.set_fft_size(D.effective_fft(self.opts.fft, self._rate()))
        self.win.engine.fft_size = D.effective_fft(self.opts.fft, self._rate())

    def _fft_picked(self, _i):
        n = self.fft.currentData()
        eff = D.effective_fft(n, self._rate())
        if eff != n:
            self.win.status(f"FFT {n} needs a higher sample rate: using {eff} at this rate.", 6000)
        self._set("fft", int(n))

    def _set(self, key, value, apply=True):
        if getattr(self.opts, key) == value:
            return
        setattr(self.opts, key, value)
        D.sanitize(self.opts)
        if apply:
            self.apply()
            self.sync_widgets()
            if self.dialog is not None:
                self.dialog.sync()
        self._save_timer.start()

    def _view_changed(self):
        # splitters or a scope's own controls; the scope type pickers in the panels too
        self._fill_scope_combo()
        if self.dialog is not None:
            self.dialog.sync()
        self._save_timer.start()

    def _gpu_check(self):
        gpu = D.gpu_extras()
        if gpu == self.gpu:
            return
        self.gpu = gpu
        self._fill_fft()
        self._fill_scope_combo()
        self.speed.setMaximum(int(D.limits(gpu)["fps"]))
        self.apply()
        if self.dialog is not None:
            self.dialog.refill()

    # ------------------------------------------------------------------ public
    def apply(self):
        o = self.opts
        lim = D.limits(self.gpu)
        if not self.gpu and o.fft not in D.STD_FFT_SIZES:
            o.fft = 16384
        self.view.apply_options(o, self.gpu)
        self.win.engine.fps = float(min(lim["fps"], max(o.fps, o.wf_rate)))
        self._apply_fft()

    def sync_widgets(self):
        o = self.opts
        for w, val in ((self.gamma, int(round(o.gamma * 100))), (self.speed, int(round(o.wf_rate)))):
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)
        self.gamma_lbl.setText(f"γ {o.gamma:.2f}")
        self.speed_lbl.setText(f"{o.wf_rate:g}/s · {o.wf_span_s:g} s")
        for combo, val in ((self.palette, o.palette), (self.fft, o.fft), (self.scope, o.scope1)):
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, combo.findData(val)))
            combo.blockSignals(False)
        for chk, val in ((self.peak, o.peak), (self.minh, o.minhold), (self.avg, o.average)):
            chk.blockSignals(True)
            chk.setChecked(val)
            chk.blockSignals(False)

    def save(self):
        self._save_timer.stop()
        D.save(self.settings, self.opts)

    def reset(self):
        keep = (self.opts.start_fm, self.opts.start_fm_mhz)
        self.opts = D.DisplaySettings()
        self.opts.start_fm, self.opts.start_fm_mhz = keep
        self.win.avg_slider[1].setValue(self.opts.response)
        self.win.lo_slider[1].setValue(self.opts.floor)
        self.win.hi_slider[1].setValue(self.opts.ceiling)
        self.view.split.setSizes([300, 500])
        self.apply()
        self.sync_widgets()
        self.view.reset_zoom()
        self._save_timer.start()

    def show_dialog(self):
        if self.dialog is None:
            self.dialog = MoreDisplayDialog(self, self.win)
        self.dialog.sync()
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()


# ======================================================================================
class _ColorButton(QtWidgets.QWidget):
    """A colour swatch button plus "Skin" (empty = follow the skin)."""
    picked = QtCore.Signal(str)

    def __init__(self, title: str, allow_skin: bool = True):
        super().__init__()
        self.title = title
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.btn = QtWidgets.QPushButton()
        self.btn.setMinimumWidth(70)
        self.btn.clicked.connect(self._pick)
        h.addWidget(self.btn)
        self.skin_btn = None
        if allow_skin:
            self.skin_btn = QtWidgets.QPushButton("Skin")
            self.skin_btn.setToolTip("Use the skin's colour")
            self.skin_btn.clicked.connect(lambda: self.picked.emit(""))
            h.addWidget(self.skin_btn)
        h.addStretch(1)
        self.value = ""

    def set_value(self, v: str, fallback: str):
        self.value = v
        c = v or fallback
        self.btn.setText(v or "skin")
        self.btn.setStyleSheet(f"QPushButton {{ background: {c}; color: "
                               f"{'#000' if QtGui.QColor(c).lightness() > 128 else '#fff'}; }}")

    def _pick(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.value or "#4fc3f7"), self, self.title)
        if c.isValid():
            self.picked.emit(c.name())


class MoreDisplayDialog(QtWidgets.QDialog):
    def __init__(self, ctl: DisplayControls, parent=None):
        super().__init__(parent)
        self.ctl = ctl
        self.setWindowTitle("Display settings")
        self.setModal(False)
        outer = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget()
        outer.addWidget(tabs)
        self._w = {}

        # ---- Waterfall ----
        page = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(page)
        self.palette = QtWidgets.QComboBox()
        for k, (label, _s) in D.PALETTES.items():
            self.palette.addItem(label, k)
        self.palette.currentIndexChanged.connect(lambda _i: ctl._set("palette", self.palette.currentData()))
        f.addRow("Colours", self.palette)
        self.gamma = self._dspin(0.2, 3.0, 0.05, 2, "gamma", "Below 1: weak signals brighter. Above 1: more contrast.")
        f.addRow("Contrast (gamma)", self.gamma)
        self.rate = self._dspin(1, 60, 1, 0, "wf_rate", "New waterfall rows a second", suffix=" rows/s")
        f.addRow("Speed", self.rate)
        self.span = self._dspin(2, 600, 5, 0, "wf_span_s", "How many seconds of history the waterfall shows",
                                suffix=" s")
        f.addRow("Time on screen", self.span)
        self.merge = QtWidgets.QComboBox()
        self.merge.addItem("Average them (smooth)", "mean")
        self.merge.addItem("Keep the strongest (short bursts stay visible)", "max")
        self.merge.currentIndexChanged.connect(lambda _i: ctl._set("wf_merge", self.merge.currentData()))
        f.addRow("When slower than the spectrum", self.merge)
        tabs.addTab(page, "Waterfall")

        # ---- Spectrum ----
        page = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(page)
        self.fps = self._dspin(5, 60, 1, 0, "fps", "How many spectra a second the radio computes", suffix=" /s")
        f.addRow("Spectrum updates", self.fps)
        self.width = self._dspin(0.5, 5, 0.5, 1, "line_width", "Thickness of the spectrum lines", suffix=" px")
        f.addRow("Line width", self.width)
        self.fill = QtWidgets.QCheckBox("Fill under the line")
        self.fill.toggled.connect(lambda on: ctl._set("fill", on))
        self.fill_alpha = QtWidgets.QSpinBox()
        self.fill_alpha.setRange(0, 255)
        self.fill_alpha.setToolTip("How solid the fill is (0-255)")
        self.fill_alpha.valueChanged.connect(lambda v: ctl._set("fill_alpha", v))
        f.addRow(_row(self.fill, self.fill_alpha, stretch_last=True))
        self.c_trace = _ColorButton("Spectrum line colour")
        self.c_trace.picked.connect(lambda c: ctl._set("trace_color", c))
        f.addRow("Line colour", self.c_trace)
        self.peak = QtWidgets.QCheckBox("Peak hold")
        self.peak.toggled.connect(lambda on: ctl._set("peak", on))
        self.c_peak = _ColorButton("Peak hold colour")
        self.c_peak.picked.connect(lambda c: ctl._set("peak_color", c))
        f.addRow(self.peak, self.c_peak)
        self.decay = self._dspin(0, 60, 1, 0, "peak_decay_db_s", "0 = hold until you switch it off and on",
                                 suffix=" dB/s")
        f.addRow("Peak fall-off", self.decay)
        self.minh = QtWidgets.QCheckBox("Min hold")
        self.minh.toggled.connect(lambda on: ctl._set("minhold", on))
        self.c_min = _ColorButton("Min hold colour", allow_skin=False)
        self.c_min.picked.connect(lambda c: ctl._set("min_color", c))
        f.addRow(self.minh, self.c_min)
        self.avg = QtWidgets.QCheckBox("Average")
        self.avg.toggled.connect(lambda on: ctl._set("average", on))
        self.c_avg = _ColorButton("Average colour", allow_skin=False)
        self.c_avg.picked.connect(lambda c: ctl._set("avg_color", c))
        f.addRow(self.avg, self.c_avg)
        self.avg_t = self._dspin(0.2, 120, 0.5, 1, "avg_time_s", "Time constant of the average line", suffix=" s")
        f.addRow("Average over", self.avg_t)
        tabs.addTab(page, "Spectrum")

        # ---- Scopes ----
        page = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(page)
        self.s1 = QtWidgets.QComboBox()
        self.s2 = QtWidgets.QComboBox()
        self.s1.currentIndexChanged.connect(lambda _i: ctl._set("scope1", self.s1.currentData()))
        self.s2.currentIndexChanged.connect(lambda _i: ctl._set("scope2", self.s2.currentData()))
        f.addRow("Scope 1", self.s1)
        f.addRow("Scope 2", self.s2)
        self.srate = self._dspin(2, 30, 1, 0, "scope_rate", "Scope refreshes a second (lower = less work)",
                                 suffix=" /s")
        f.addRow("Refresh", self.srate)
        note = QtWidgets.QLabel("The I/Q oscilloscope and the constellation show the channel you're\n"
                                "listening to, from the History tab's IQ memory (keep it switched on).")
        note.setStyleSheet("color: gray")
        f.addRow(note)
        tabs.addTab(page, "Scopes")

        # ---- GPU edition ----
        page = QtWidgets.QWidget()
        f = QtWidgets.QVBoxLayout(page)
        self.gpu_lbl = QtWidgets.QLabel()
        self.gpu_lbl.setWordWrap(True)
        f.addWidget(self.gpu_lbl)
        self.smooth = QtWidgets.QCheckBox("Smooth persistence (blurred glow)")
        self.smooth.toggled.connect(lambda on: ctl._set("smooth", on))
        f.addWidget(self.smooth)
        f.addStretch(1)
        tabs.addTab(page, "GPU edition")

        # ---- Start-up ----
        page = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(page)
        self.start_fm = QtWidgets.QCheckBox("Start on FM radio when the app opens")
        self.start_fm.setToolTip("If a HackRF is plugged in, start receiving FM broadcast radio straight\n"
                                 "away, so there's something to see and hear.")
        self.start_fm.toggled.connect(lambda on: ctl._set("start_fm", on, apply=False))
        f.addRow(self.start_fm)
        self.fm_mhz = QtWidgets.QDoubleSpinBox()
        self.fm_mhz.setRange(87.5, 108.0)
        self.fm_mhz.setDecimals(1)
        self.fm_mhz.setSingleStep(0.1)
        self.fm_mhz.setSuffix(" MHz")
        self.fm_mhz.valueChanged.connect(lambda v: ctl._set("start_fm_mhz", float(v), apply=False))
        f.addRow("Around", self.fm_mhz)
        note = QtWidgets.QLabel("It then moves to the strongest station nearby.")
        note.setStyleSheet("color: gray")
        f.addRow(note)
        tabs.addTab(page, "Start-up")

        btns = QtWidgets.QHBoxLayout()
        reset = QtWidgets.QPushButton("Reset display settings")
        reset.clicked.connect(ctl.reset)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        btns.addWidget(reset)
        btns.addStretch(1)
        btns.addWidget(close)
        outer.addLayout(btns)
        self.refill()

    def _dspin(self, lo, hi, step, dec, key, tip, suffix=""):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        s.setKeyboardTracking(False)
        s.valueChanged.connect(lambda v: self.ctl._set(key, float(v)))
        self._w[key] = s
        return s

    def refill(self):
        gpu = self.ctl.gpu
        lim = D.limits(gpu)
        for combo in (self.s1, self.s2):
            combo.blockSignals(True)
            combo.clear()
            for k in D.SCOPES:
                combo.addItem(D.SCOPE_LABELS[k], k)
                if k in D.GPU_ONLY_SCOPES and not gpu:
                    it = combo.model().item(combo.count() - 1)
                    it.setEnabled(False)
                    it.setToolTip(D.gpu_reason())
            combo.blockSignals(False)
        for key in ("fps", "wf_rate"):
            self._w[key].setMaximum(lim["fps"])
            self._w[key].setToolTip(self._w[key].toolTip().split("\n")[0] +
                                    ("" if gpu else f"\nUp to {GPU_FPS:g} a second in the GPU edition."))
        self.smooth.setEnabled(gpu)
        self.smooth.setToolTip("" if gpu else D.gpu_reason())
        if gpu:
            self.gpu_lbl.setText("The GPU edition with a working graphics card adds: FFT sizes up to 65 536, "
                                 "spectrum and waterfall at up to 60 updates a second, a finer, smooth "
                                 "persistence display, a sharper audio spectrum and a 3D waterfall scope"
                                 + (" (OpenGL)." if _have_gl() else " (drawn in perspective; install PyOpenGL "
                                    "for the rotatable OpenGL one)."))
        else:
            self.gpu_lbl.setText("These are in the GPU edition: FFT sizes up to 65 536, spectrum and waterfall "
                                 "at up to 60 updates a second, a smooth persistence display and a 3D "
                                 "waterfall.\n\n" + D.gpu_reason())
        self.sync()

    def sync(self):
        o = self.ctl.opts
        widgets = [self.palette, self.merge, self.s1, self.s2, self.fill, self.fill_alpha, self.peak, self.minh,
                   self.avg, self.smooth, self.start_fm, self.fm_mhz] + list(self._w.values())
        for w in widgets:
            w.blockSignals(True)
        try:
            for key, s in self._w.items():
                s.setValue(getattr(o, key))
            for combo, val in ((self.palette, o.palette), (self.merge, o.wf_merge), (self.s1, o.scope1),
                               (self.s2, o.scope2)):
                combo.setCurrentIndex(max(0, combo.findData(val)))
            self.fill.setChecked(o.fill)
            self.fill_alpha.setValue(o.fill_alpha)
            self.peak.setChecked(o.peak)
            self.minh.setChecked(o.minhold)
            self.avg.setChecked(o.average)
            self.smooth.setChecked(o.smooth)
            self.start_fm.setChecked(o.start_fm)
            self.fm_mhz.setValue(o.start_fm_mhz)
        finally:
            for w in widgets:
                w.blockSignals(False)
        sk = self.ctl.view.skin
        self.c_trace.set_value(o.trace_color, sk.trace if sk else "#4fc3f7")
        self.c_peak.set_value(o.peak_color, sk.peak if sk else "#ffb74d")
        self.c_min.set_value(o.min_color, "#81c784")
        self.c_avg.set_value(o.avg_color, "#e0e0e0")


GPU_FPS = D.GPU_LIMITS["fps"]


def _have_gl() -> bool:
    from . import scopes
    return scopes.HAVE_GL


# ======================================================================================
# start-up: FM radio
# ======================================================================================
def hackrf_present() -> bool:
    """Is a HackRF plugged in? (False, quietly, without SoapySDR or on any error.)"""
    try:
        import SoapySDR
        return len(SoapySDR.Device.enumerate({"driver": "hackrf"})) > 0
    except Exception:  # noqa: BLE001
        return False


def maybe_start_fm(win, present=hackrf_present) -> str:
    """The "Start on FM radio when the app opens" step. Returns what it did (for tests):
    "off", "busy" (already running / another radio picked), "absent" or "started"."""
    ctl = getattr(win, "display", None)
    if ctl is None or not ctl.opts.start_fm:
        return "off"
    if getattr(win, "_updating", False):          # never start the radio during an update download
        return "busy"
    if win.start_btn.isChecked() or win.src_combo.currentData() != "hackrf" or win.file_info is not None:
        return "busy"
    if not present():
        win.status("No HackRF found. Plug it in and press ▶ Start, or pick Simulator under Device "
                   "to look around.", 0)
        return "absent"
    mhz = ctl.opts.start_fm_mhz
    win.mode_combo.setCurrentText("WFM")
    win.on_mode("WFM")
    win.freq_box.setValue(mhz)
    mb = QtWidgets.QMessageBox
    saved = mb.warning, mb.critical
    errors = []

    def quiet(_parent, title, text, *_a, **_k):     # no pop-ups at start-up: the status bar says it
        errors.append(f"{title}: {text}")
        return mb.Ok
    mb.warning = mb.critical = quiet
    try:
        win.start_btn.setChecked(True)
    finally:
        mb.warning, mb.critical = saved
    if errors or not win.start_btn.isChecked():
        win.status((errors[0] if errors else "Couldn't start the HackRF.") + " Press ▶ Start to try again.", 0)
        return "absent"
    win.status(f"Started on FM radio around {mhz:.1f} MHz (turn this off under Display ▸ More display "
               "settings ▸ Start-up).", 10000)
    QtCore.QTimer.singleShot(2500, lambda: _to_strongest_station(win, mhz))
    return "started"


def _to_strongest_station(win, mhz: float) -> None:
    """Move to the strongest FM station on screen, unless the user has tuned since."""
    import numpy as np
    if not win.start_btn.isChecked() or abs(win.freq_box.value() - mhz) > 1e-6:
        return
    s = getattr(win, "_last_spec", None)
    if s is None:
        return
    f = D.strongest_fm(np.asarray(s[0]), s[1], s[2])
    if f is not None:
        win.freq_box.setValue(f / 1e6)
        win.status(f"Tuned to the strongest FM station: {f / 1e6:.1f} MHz.", 8000)
