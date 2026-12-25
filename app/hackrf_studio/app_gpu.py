"""Graphics card settings, desktop icons, and the CPU and GPU monitors.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import os
import sys
import threading
from PySide6 import QtCore, QtGui, QtWidgets
from . import __version__, updater
from . import accel, edition, sysmon
from .monitor_view import LoadMeter


class GpuMixin:
    def _start_gpu(self):
        self._gpuChanged.connect(self._update_gpu_label)
        accel.on_change(self._gpuChanged.emit)
        accel.set_enabled(self.settings.value("gpu_enabled", True, type=bool))
        # the user's manual choices (per job, balance, memory cap) from Tools > GPU acceleration
        accel.load_manual_state(str(self.settings.value("gpu_manual", "") or ""))
        if edition.IS_GPU or accel.available():
            self._gpu_tuner = accel.Tuner()
            self._gpu_tuner.start()
        self._update_gpu_label()

    def _save_gpu_manual(self):
        import json
        self.settings.setValue("gpu_manual", json.dumps(accel.manual_state()))

    def _update_gpu_label(self):
        if not (edition.IS_GPU or accel.available()):
            self.gpu_lbl.setText("")
            return
        i = accel.info()
        if not i.ok:
            self.gpu_lbl.setText("GPU: not found, using the processor")
            self.gpu_lbl.setStyleSheet("color: #ffb74d")
        elif not accel.enabled():
            self.gpu_lbl.setText("GPU: off")
            self.gpu_lbl.setStyleSheet("color: #9e9e9e")
        elif not accel.tuning_done() and not accel.decisions():
            self.gpu_lbl.setText(f"GPU: measuring {i.name}…")
            self.gpu_lbl.setStyleSheet("color: #81c784")
        else:
            n, total = accel.gpu_job_count()
            manual = ", manual" if accel.manual() != accel.Manual() else ""
            self.gpu_lbl.setText(f"GPU: {i.name} ({n}/{total} jobs{manual})")
            self.gpu_lbl.setStyleSheet("color: #81c784")
        self.gpu_lbl.setToolTip(accel.summary() + "\nClick for details and settings.")

    def _startup_questions(self):
        """One at a time: did the last update work, then the shortcuts."""
        if self._report_last_update():
            return                               # updating again: this copy is about to close
        if edition.should_offer_shortcuts(self.settings):
            self._offer_shortcuts()
            return
        if updater.is_frozen():
            edition.remember_copy(self.settings, sys.executable, __version__)
        if edition.should_check_shortcuts(self.settings, __version__):
            def work():
                try:
                    self._shortcutsFound.emit(edition.find_shortcuts_elsewhere())
                except Exception:  # noqa: BLE001 - no PowerShell, timed out...: asked again next start
                    pass
            threading.Thread(target=work, name="find-shortcuts", daemon=True).start()

    def _on_shortcuts_found(self, found):
        """The desktop icon or Start menu entry opens a different copy than this one: a new zip
        unpacked beside the old folder leaves the old icon opening the old version."""
        if not found:
            edition.shortcuts_right(self.settings, __version__)
            return
        if self._updating or edition.was_declined(self.settings, found):
            return
        versions = [(edition.copy_version(self.settings, s.target), s.target) for s in found]
        other, target = max(versions, key=lambda v: updater.parse_version(v[0]))
        if updater.is_newer(other):
            self.status(f"This is an older copy ({__version__}). Your {edition.APP_NAME} icon opens {other} in "
                        f"{os.path.dirname(target)}.", 0)
            return
        gone = not os.path.exists(target)
        what = "a copy that no longer exists" if gone else f"a different copy{f', version {other}' if other else ''}"
        r = QtWidgets.QMessageBox.question(
            self, edition.APP_NAME,
            f"Your {edition.APP_NAME} desktop icon or Start menu entry opens {what}:\n{target}\n\n"
            f"You are running version {__version__} from:\n{sys.executable}\n\n"
            "Make it open this copy from now on?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        if r != QtWidgets.QMessageBox.Yes:
            edition.decline(self.settings, found)
            return
        self._run_shortcuts(work=lambda: edition.repoint_shortcuts([s.path for s in found]))

    def _offer_shortcuts(self):
        """First start on Windows (portable .exe or run_windows.bat): a Start menu entry is
        always added; the desktop icon only if wanted. Asked once, never again."""
        if self.settings.value(edition.ASKED_KEY, False, type=bool):
            return
        other = ("\n\nIt's a separate app from the standard HackRF Studio, so you can keep both and compare "
                 "them. Your frequency list and recordings are shared; settings are kept separately."
                 if edition.IS_GPU else "")
        r = QtWidgets.QMessageBox.question(
            self, edition.APP_NAME,
            f"Create a desktop icon for {edition.APP_NAME}?\n\n"
            f"\"{edition.APP_NAME}\" is added to the Start menu either way. You can add the desktop icon "
            f"later with Tools > Create desktop icon.{other}",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        desktop = r == QtWidgets.QMessageBox.Yes
        edition.remember_answer(self.settings, desktop)
        self._run_shortcuts(desktop)

    def _run_shortcuts(self, desktop: bool = False, done=None, work=None):
        """Makes the shortcuts in a thread (PowerShell takes a second or two to start)."""
        if not getattr(self, "_shortcuts_hooked", False):
            self._shortcuts_hooked = True
            self._shortcutsDone.connect(self._on_shortcuts_done)
        self._shortcuts_cb = done
        work = work or (lambda: edition.create_shortcuts(desktop=desktop, start_menu=True))
        threading.Thread(target=lambda: self._shortcutsDone.emit(work()), name="shortcuts", daemon=True).start()

    def _on_shortcuts_done(self, msg: str):
        self.status(msg, 10000)
        cb, self._shortcuts_cb = getattr(self, "_shortcuts_cb", None), None
        if cb is not None:
            cb(msg)

    def on_antenna_calculator(self):
        from .antenna import AntennaDialog
        dlg = AntennaDialog(self.engine.listen_freq or 100e6, self)
        dlg.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dlg.show()

    def on_create_desktop_icon(self):
        if os.name != "nt":
            QtWidgets.QMessageBox.information(
                self, "Create desktop icon", "Desktop icons are made on Windows only. On this system, start "
                "HackRF Studio with  python -m hackrf_studio  or add a launcher with your desktop's tools.")
            return
        edition.remember_answer(self.settings, True)
        self.status("Adding the desktop icon and Start menu entry…", 5000)
        self._run_shortcuts(True, done=lambda m: QtWidgets.QMessageBox.information(
            self, "Create desktop icon", m))

    def on_gpu_dialog(self):
        self._build_gpu_dialog().exec()

    def _build_gpu_dialog(self) -> QtWidgets.QDialog:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("GPU acceleration")
        dlg.resize(780, 720)
        v = QtWidgets.QVBoxLayout(dlg)
        i = accel.info()
        if i.ok:
            head = (f"<b>{i.name}</b> — {i.cores:,} CUDA cores (about), {i.memory_gb:.1f} GB, "
                    f"compute {i.sm}, CUDA {i.cuda}, driver {i.driver}")
        elif edition.IS_GPU:
            head = ("<b>The graphics card isn't being used.</b> Everything runs on the processor for now, "
                    "so the GPU settings are hidden until the card works. "
                    "<b>Copy details</b> puts the full check on the clipboard to send.")
        else:
            head = ("This is the standard edition, which runs everything on the processor. "
                    "<b>HackRF Studio GPU</b> (a separate download on the releases page) uses an NVIDIA card.")
        lbl = QtWidgets.QLabel(head)
        lbl.setWordWrap(True)
        v.addWidget(lbl)
        if edition.IS_GPU and not i.ok:
            why = QtWidgets.QLabel(f"Reason: {i.reason}")
            why.setWordWrap(True)
            why.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            why.setStyleSheet("color: #9e9e9e; font-size: 9pt")
            v.addWidget(why)
        live = QtWidgets.QLabel("")
        live.setStyleSheet("color: #9e9e9e")
        v.addWidget(live)
        on = QtWidgets.QCheckBox("Use the GPU")
        on.setChecked(accel.enabled() or (not i.ok and self.settings.value("gpu_enabled", True, type=bool)))
        on.setEnabled(i.ok)
        on.setToolTip("Master switch. Off: everything runs on the processor, whatever is set below.")
        v.addWidget(on)
        note = QtWidgets.QLabel(
            "When the app starts, it times each heavy job on the graphics card and on the processor, checks "
            "that both give the same answer, and uses whichever is faster. With the GPU, the waterfall also "
            "averages every sample instead of a sample of them, so the noise floor is smoother.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #9e9e9e")
        v.addWidget(note)

        # ---- manual controls on top of the automatic choice
        mg = QtWidgets.QGroupBox("Processor / GPU split")
        mf = QtWidgets.QGridLayout(mg)
        combos = {}
        names = {"auto": "Automatic (measured)", "cpu": "Processor", "gpu": "GPU"}
        for r_, (op, label) in enumerate(accel.TASKS.items()):
            mf.addWidget(QtWidgets.QLabel(label), r_, 0)
            cb = QtWidgets.QComboBox()
            for c in accel.CHOICES:
                cb.addItem(names[c], c)
            cb.setToolTip("Automatic: wherever it measured faster (with the balance below).\n"
                          "Processor / GPU: always there. A job that failed the GPU check stays on the processor.")
            mf.addWidget(cb, r_, 1, 1, 2)
            combos[op] = cb
        r_ = len(accel.TASKS)
        mf.addWidget(QtWidgets.QLabel("Balance (Automatic jobs)"), r_, 0)
        bal = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        bal.setRange(0, len(accel.BALANCE) - 1)
        bal.setPageStep(1)
        bal.setTickPosition(QtWidgets.QSlider.TicksBelow)
        bal.setToolTip("Left: keep work on the processor unless the GPU is much faster.\n"
                       "Right: send more work to the GPU to free the processor, even if the GPU is a bit slower.")
        mf.addWidget(bal, r_, 1)
        bal_lbl = QtWidgets.QLabel("")
        bal_lbl.setMinimumWidth(260)
        bal_lbl.setWordWrap(True)
        mf.addWidget(bal_lbl, r_, 2)
        r_ += 1
        mf.addWidget(QtWidgets.QLabel("GPU memory cap"), r_, 0)
        mem = QtWidgets.QSpinBox()
        mem.setRange(0, 100)
        mem.setSingleStep(5)
        mem.setSuffix(" % of the card")
        mem.setSpecialValueText("No cap")
        mem.setToolTip("The most graphics memory this app keeps for its work. A job that needs more runs on\n"
                       "the processor instead. Leave room for games or other GPU programs running alongside.")
        mf.addWidget(mem, r_, 1)
        mem_lbl = QtWidgets.QLabel("")
        mem_lbl.setStyleSheet("color: #9e9e9e")
        mf.addWidget(mem_lbl, r_, 2)
        r_ += 1
        reset = QtWidgets.QPushButton("Reset to automatic")
        reset.setToolTip("Every job back to Automatic, balance in the middle, no memory cap.")
        mf.addWidget(reset, r_, 0)
        cores = QtWidgets.QLabel(
            "The graphics driver shares the card's CUDA cores between all programs: an app can't reserve a "
            "number of them. These settings regulate the load instead, by choosing which work goes to the card "
            "and how much of its memory this app may hold.")
        cores.setWordWrap(True)
        cores.setStyleSheet("color: #9e9e9e")
        mf.addWidget(cores, r_ + 1, 0, 1, 3)
        mf.setColumnStretch(2, 1)
        v.addWidget(mg)

        def show_manual():
            m = accel.manual()
            for op, cb in combos.items():
                cb.blockSignals(True)
                cb.setCurrentIndex(max(0, cb.findData(m.overrides.get(op, "auto"))))
                cb.blockSignals(False)
            bal.blockSignals(True)
            bal.setValue(m.balance)
            bal.blockSignals(False)
            bal_lbl.setText(accel.BALANCE[m.balance][0])
            mem.blockSignals(True)
            mem.setValue(m.mem_limit_pct)
            mem.blockSignals(False)
        show_manual()

        def changed():
            for op, cb in combos.items():
                accel.set_override(op, cb.currentData())
            accel.set_balance(bal.value())
            if mem.value() != accel.memory_limit_pct():
                accel.set_memory_limit(mem.value())
            bal_lbl.setText(accel.BALANCE[bal.value()][0])
            self._save_gpu_manual()
            fill()
        for cb in combos.values():
            cb.currentIndexChanged.connect(lambda _i: changed())
        bal.valueChanged.connect(lambda _v: changed())
        mem.valueChanged.connect(lambda _v: changed())

        def do_reset():
            accel.reset_manual()
            self._save_gpu_manual()
            show_manual()
            fill()
        reset.clicked.connect(do_reset)

        table = QtWidgets.QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["Job", "Runs on", "Why", "Processor (ms)", "GPU (ms)"])
        table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        v.addWidget(table, 1)
        status = QtWidgets.QLabel("")
        v.addWidget(status)
        if not i.ok:                     # nothing to split or time without a card: keep the window short
            for w_ in (on, note, mg, table, status):
                w_.hide()
            dlg.resize(640, dlg.sizeHint().height())

        def fill():
            d = accel.decisions()
            table.setRowCount(0)
            for k, r in d.items():
                row = table.rowCount()
                table.insertRow(row)
                gpu, why = accel.where(k.split("|")[0], k)
                for c, val in enumerate((r.get("label", k), "GPU" if gpu else "processor", why,
                                         r.get("cpu_ms", ""), r.get("gpu_ms", ""))):
                    it = QtWidgets.QTableWidgetItem(f"{val:.2f}" if isinstance(val, float) else str(val))
                    if c == 1 and gpu:
                        it.setForeground(QtGui.QColor("#81c784"))
                    table.setItem(row, c, it)
            if i.ok and not accel.tuning_done():
                status.setText("Measuring… (the table fills in as each job is timed)")
            elif d:
                n, total = accel.gpu_job_count()
                status.setText(f"{n} of {total} jobs run on the GPU.")
            else:
                status.setText("")
            live.setText(self._gpu_live_text())
            used, held = accel.memory_in_use()
            mem_lbl.setText(f"this app: {sysmon.fmt_mb(used / 2 ** 20)} in use, "
                            f"{sysmon.fmt_mb(held / 2 ** 20)} held" if held else "")
        fill()
        timer = QtCore.QTimer(dlg)
        timer.timeout.connect(fill)
        timer.start(1000)

        def toggled(c):
            self.settings.setValue("gpu_enabled", bool(c))
            accel.set_enabled(bool(c))
            fill()
        on.toggled.connect(toggled)
        row = QtWidgets.QHBoxLayout()
        again = QtWidgets.QPushButton("Measure again")
        again.setEnabled(i.ok)
        again.setToolTip("Times every job again (after a driver update, or with fewer programs open).")

        def remeasure():
            if not accel.tuning_done():
                return
            accel.forget_tuning()
            self._gpu_tuner = accel.Tuner(use_cache=False)
            self._gpu_tuner.start()
            fill()
        again.clicked.connect(remeasure)
        row.addWidget(again)
        details = QtWidgets.QPushButton("Copy details")
        details.setToolTip("Copies the step-by-step GPU check (driver, CUDA, which step failed) to the clipboard.")

        def copy_details():
            try:
                with open(accel.probe_log_path(), encoding="utf-8") as f:
                    text = f.read()
            except OSError:
                text = f"{i.name or 'no card'}: {i.reason or 'ok'}"
            QtWidgets.QApplication.clipboard().setText(f"HackRF Studio {__version__} GPU check\n{text}")
            self.status("GPU check copied: paste it into a message.", 6000)
        details.clicked.connect(copy_details)
        row.addWidget(details)
        if edition.IS_GPU:
            parts = QtWidgets.QPushButton("Test every GPU part")
            parts.setToolTip("Tries the driver, each NVIDIA library, each module and the card one by one,\n"
                             "and lists which ones work. Copy details then has the whole list.")

            def test_parts():
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
                try:
                    res = accel.parts_check()
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
                bad = [r for r in res if not r[1]]
                box = QtWidgets.QDialog(dlg)
                box.setWindowTitle("GPU parts")
                box.resize(760, 520)
                bv = QtWidgets.QVBoxLayout(box)
                bv.addWidget(QtWidgets.QLabel(
                    f"<b>{len(res) - len(bad)} of {len(res)} parts work.</b>"
                    + (f" {len(bad)} failed (listed first)." if bad else " Everything loaded.")))
                txt = QtWidgets.QPlainTextEdit()
                txt.setReadOnly(True)
                txt.setPlainText("\n".join(f"{'FAIL' if not ok else 'OK  '}  {n}: {d}"
                                           for n, ok, d in bad + [r for r in res if r[1]]))
                bv.addWidget(txt, 1)
                bb = QtWidgets.QHBoxLayout()
                cp_ = QtWidgets.QPushButton("Copy list")
                cp_.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(
                    f"HackRF Studio {__version__} GPU parts\n" + txt.toPlainText()))
                bb.addWidget(cp_)
                bb.addStretch(1)
                ok_ = QtWidgets.QPushButton("Close")
                ok_.clicked.connect(box.accept)
                bb.addWidget(ok_)
                bv.addLayout(bb)
                box.exec()
            parts.clicked.connect(test_parts)
            row.addWidget(parts)
        if os.name == "nt":
            sc = QtWidgets.QPushButton("Create desktop icon")
            sc.clicked.connect(self.on_create_desktop_icon)
            row.addWidget(sc)
        row.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(dlg.accept)
        row.addWidget(close)
        v.addLayout(row)
        return dlg

    def _gpu_live_text(self) -> str:
        mon = getattr(self, "_gpu_mon", None)
        r = mon.latest if mon is not None else None
        if r is None:
            return ""
        util = f"{r.util_pct:.0f}% busy" if r.util_pct is not None else "load unknown"
        return (f"Card now: {util}, memory {sysmon.fmt_mb(r.mem_used_mb)} of {sysmon.fmt_mb(r.mem_total_mb)} "
                f"(all programs; from {r.source})")

    # ---- CPU / GPU monitors on the status bar ---------------------------------------
    def _start_monitors(self, sb):
        self._cpu_mon = sysmon.CpuMonitor()
        self.cpu_meter = LoadMeter("CPU", "#4fc3f7")
        self.cpu_meter.setToolTip("Processor used by HackRF Studio (blue), and by the whole PC (grey line).\n"
                                  "Click for details.")
        self.cpu_meter.clicked.connect(self._on_monitor_clicked)
        sb.addPermanentWidget(self.cpu_meter)
        self._gpu_mon = None
        self.gpu_meter = None
        if edition.IS_GPU:
            self._gpu_mon = sysmon.GpuMonitor(interval=2.0)
            self._gpu_mon.start()
            self.gpu_meter = LoadMeter("GPU", "#81c784")
            self.gpu_meter.setToolTip("Graphics card load (all programs). Click for GPU settings.")
            self.gpu_meter.clicked.connect(self.on_gpu_dialog)
            sb.addPermanentWidget(self.gpu_meter)
        self._mon_timer = QtCore.QTimer(self)
        self._mon_timer.timeout.connect(self._update_monitors)
        self._mon_timer.start(2000)

    def _update_monitors(self):
        app_pct, sys_pct = self._cpu_mon.sample()
        if app_pct is not None:
            txt = f"CPU {app_pct:.0f}%" + (f" · PC {sys_pct:.0f}%" if sys_pct is not None else "")
            self.cpu_meter.push(app_pct, txt, sys_pct)
        if self.gpu_meter is not None:
            r = self._gpu_mon.latest
            if r is not None:
                util = f"{r.util_pct:.0f}%" if r.util_pct is not None else "?"
                self.gpu_meter.push(r.util_pct, f"GPU {util} · {sysmon.fmt_mb(r.mem_used_mb)}/"
                                    f"{sysmon.fmt_mb(r.mem_total_mb)}")
                self.gpu_meter.setToolTip(f"{r.name or 'Graphics card'}: {util} busy, memory "
                                          f"{sysmon.fmt_mb(r.mem_used_mb)} of {sysmon.fmt_mb(r.mem_total_mb)} "
                                          f"(all programs, {r.source}).\nClick for GPU settings.")
            elif not self._gpu_mon.available:
                self.gpu_meter.push(None, "GPU –")
                self.gpu_meter.setToolTip(f"Can't read the graphics card's load: {self._gpu_mon.error or '?'}.\n"
                                          "Click for GPU settings.")

    def _on_monitor_clicked(self):
        if edition.IS_GPU:
            self.on_gpu_dialog()
            return
        m = self._cpu_mon
        app_pct = "?" if m.app_pct is None else f"{m.app_pct:.0f}%"
        sys_pct = "?" if m.sys_pct is None else f"{m.sys_pct:.0f}%"
        QtWidgets.QMessageBox.information(
            self, "Processor load",
            f"HackRF Studio: {app_pct} of the whole processor ({m.ncpu} logical cores = 100%).\n"
            f"Whole PC: {sys_pct}.\n\n"
            "To use less: lower the sample rate or the FFT size, close tabs that decode in the background "
            "(trunking, ACARS, Remote ID), or try HackRF Studio GPU on a PC with an NVIDIA card.\n\n"
            f"(measured with {m.source})")

    def on_about(self):
        QtWidgets.QMessageBox.about(
            self, f"About {edition.APP_NAME}",
            f"<b>{edition.APP_NAME} {__version__}</b><br>{accel.summary()}<br><br>Spectrum, listening, recording, transmitting, "
            f"decoding (RDS, APRS, AIS, ADS-B, SAME, tones, Morse), scanning and band-survey app "
            f"for the HackRF One, with a drone tracker (Remote ID over Bluetooth and Wi-Fi, signal finder) "
            f"and an analog FPV video viewer.<br><br>"
            f"<a href='https://github.com/{updater.REPO}'>github.com/{updater.REPO}</a>")
