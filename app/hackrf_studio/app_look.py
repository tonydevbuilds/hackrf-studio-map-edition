"""The Tools and GNU Radio menus, and the look of the window: skins, text and styles.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import os
import sys
import time
from PySide6 import QtCore, QtGui, QtWidgets
from . import skins, styles


class LookMixin:
    # ---- Tools menu ------------------------------------------------------------------
    def open_database(self):
        """Open HackRF_Frequency_Database.xlsx in Excel: a copy in Documents\\HackRF Studio, so
        edits survive app updates. Rows added or changed there come in with Tools > Import."""
        from .presets_view import user_database_path
        try:
            path = user_database_path(create=True)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Frequency database", f"Couldn't find or copy the database:\n{e}")
            return
        if not path:
            QtWidgets.QMessageBox.warning(self, "Frequency database", "HackRF_Frequency_Database.xlsx isn't "
                                          "in this copy of the app.")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
        self.status(f"Opened {path}. Add or edit rows there, save, then Tools > Import frequencies from Excel "
                    "to bring them into My frequencies.", 15000)

    def _current_mode(self):
        """What the radio is doing now, so Reset can pick it up again."""
        e = self.engine
        if e.adsb is not None:
            return ("adsb",)
        if e.ais is not None:
            return ("ais",)
        if e.drones is not None:
            return ("rid", e.drones.plan)
        if self._extra_kind == "weather" and self._weather_sat is not None:
            return ("weather", {k: v for k, v in self._weather_sat.items() if not k.startswith("_")})
        if self._extra_kind == "lora":
            return ("lora", self.lora.selected_channels())
        if self._extra_kind == "ism":
            return ("ism", self.sensors.selected_frequency())
        if self._extra_kind == "acars":
            return ("acars", self.acars.selected_channels())
        if self._extra_kind == "meters":
            return ("meters",)
        if self._fpv_auto is not None:
            return ("fpv_auto",)
        if e.video is not None and self._video_hz is not None:
            return ("video", self._video_hz)
        if e.scanner is not None:
            return ("scan",)
        return ("listen", self.engine.listen_freq)

    def on_reset_radio(self, keep_gains: bool = False, delay_ms: int = 700, quiet: bool = False):
        """Close the HackRF, put the default gains back and start again where we were.
        keep_gains: the automatic recovery after a stall keeps the user's gains."""
        if self._file_src() is not None:
            self.status("Reset radio works on the HackRF; close the recording first.")
            return
        was_running = self.engine.source is not None
        mode = self._current_mode()
        self._fpv_auto_stop()
        self._stop_other_modes("")
        if self.engine.scanner is not None:
            self.stop_scan()
        self.start_btn.setChecked(False)          # stops the engine and releases the HackRF
        if not keep_gains:
            self._user_gains = None
            self._set_gains(16, 20, False)
        self._ovl_since = None
        self._gain_hold_until = 0.0
        self._drops = (None, 0, 0.0)
        self.drop_lbl.setText("")
        self.ovl_lbl.setText("")
        self.status("Resetting the radio…")
        if not was_running:
            self.status("Radio reset: default gains (LNA 16, VGA 20, amp off). Press Start when ready.", 8000)
            return

        def again():
            kind = mode[0]
            if kind == "adsb":
                self.aircraft.set_running(True)
                self.start_adsb()
            elif kind == "ais":
                self.start_ais()
            elif kind == "rid":
                self.start_drones(mode[1])
            elif kind == "fpv_auto":
                self.fpv_view.set_auto(True)
            elif kind == "weather":
                self.start_weather(mode[1])
            elif kind == "lora":
                self.start_lora(mode[1])
            elif kind == "ism":
                self.start_sensors(mode[1])
            elif kind == "acars":
                self.start_acars(mode[1])
            elif kind == "meters":
                self.start_meters()
            elif kind == "video":
                self.start_video(mode[1])
            elif kind == "scan":                  # e.g. after a USB stall: scan what the Scanner tab has picked
                self.scanner_view.run_btn.setChecked(True)
            else:
                self.start_btn.setChecked(True)
                if self.engine.source is not None:
                    self.tune(mode[1], recenter=True)
            if self.engine.source is not None and not quiet:
                self.status("Radio reset: HackRF reopened with default gains (LNA 16, VGA 20, amp off).", 8000)
            elif self.engine.source is not None:
                self.status("The HackRF is back: picked up where it was.", 8000)
        QtCore.QTimer.singleShot(delay_ms, again)     # give the USB device a moment to close

    def _auto_recover(self, msg: str) -> bool:
        """A HackRF that stops sending samples (USB hiccup) is reopened automatically, up to 3 times
        in 2 minutes with a growing pause; returns True while a recovery is under way."""
        if "stopped sending samples" not in msg or self._file_src() is not None:
            return False
        if getattr(self, "_updating", False):      # never restart the radio while an update downloads
            return False
        now = time.monotonic()
        tries = [t for t in getattr(self, "_recover_times", []) if now - t < 120]
        if len(tries) >= 3:
            self._recover_times = []
            return False
        tries.append(now)
        self._recover_times = tries
        wait = (1000, 3000, 6000)[len(tries) - 1]
        self.status(f"The HackRF stopped sending samples: reopening it (try {len(tries)} of 3)…", wait + 4000)
        self.on_reset_radio(keep_gains=True, delay_ms=wait, quiet=True)
        return True

    # settings that survive "Restore default settings"
    KEEP_ON_RESTORE = ("last_update_check",)

    def on_restore_defaults(self):
        """Every setting back to stock, then restart. My frequencies (a separate file), recordings
        and the user's copy of the frequency database are left alone."""
        r = QtWidgets.QMessageBox.question(
            self, "Restore default settings",
            "Put every setting back the way it was when HackRF Studio was installed?\n\n"
            "Frequency, mode, sample rate, gains, volume, recordings folder, map location, decoder, "
            "scanner, survey, drone and video options and the window layout go back to stock.\n\n"
            "Kept: My frequencies, your recordings and your copy of the frequency database.\n\n"
            "HackRF Studio will close and start again.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
        if r != QtWidgets.QMessageBox.Yes:
            return
        s = self.settings
        keep = {k: s.value(k) for k in self.KEEP_ON_RESTORE if s.contains(k)}
        self._restoring_defaults = True          # closeEvent must not save the current settings
        self.close()                             # stops everything and releases the HackRF
        s.clear()
        for k, v in keep.items():
            s.setValue(k, v)
        s.sync()
        prog, args, cwd = self._restart_command()
        ok = QtCore.QProcess.startDetached(prog, args, cwd)
        if isinstance(ok, tuple):
            ok = ok[0]
        if not ok:
            QtWidgets.QMessageBox.information(
                None, "HackRF Studio", "Settings are back to stock. Start HackRF Studio again.")
        QtWidgets.QApplication.quit()

    @staticmethod
    def _restart_command() -> tuple[str, list[str], str]:
        if getattr(sys, "frozen", False):         # the .exe
            return sys.executable, sys.argv[1:], os.path.dirname(sys.executable)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return sys.executable, ["-m", "hackrf_studio"] + sys.argv[1:], root

    # ---- GNU Radio menu ------------------------------------------------------------------------
    def _fill_grc_menu(self):
        from . import grc
        m = self.grc_menu
        m.clear()
        lib = grc.library()
        subs: dict[str, QtWidgets.QMenu] = {}
        mine_started = False
        for d in lib:
            target = m
            if d["bundled"] and d["group"]:
                if d["group"] not in subs:
                    subs[d["group"]] = m.addMenu(d["group"])
                    subs[d["group"]].setToolTipsVisible(True)
                target = subs[d["group"]]
            elif not d["bundled"] and not mine_started:
                m.addSeparator()
                m.addSection("My flowgraphs")
                mine_started = True
            sub = target.addMenu(d["title"] + ("  ✎" if not d["bundled"] and grc.bundled_twin(d["path"]) else ""))
            sub.setToolTipsVisible(True)
            sub.menuAction().setToolTip(d["description"])
            sub.menuAction().setStatusTip(d["description"])
            sub.addAction("✎ Open in GNU Radio Companion (see and edit the blocks)",
                          lambda p=d["path"]: self.open_flowgraph(p))
            sub.addAction("▶ Run it on the radio now", lambda p=d["path"]: self.run_flowgraph(p))
            mine = d["path"] if not d["bundled"] else os.path.join(grc.user_folder(), os.path.relpath(d["path"], grc.BUNDLED))
            if os.path.exists(mine) and grc.bundled_twin(mine) and grc.is_edited(mine):
                sub.addAction("↺ Put back the original", lambda p=mine: self._restore_flowgraph(p))
        if not lib:
            m.addAction("(no flowgraphs found)").setEnabled(False)
        m.setToolTipsVisible(True)
        m.addSeparator()
        if getattr(self, "_grc_run", None):
            m.addAction("■ Stop the running flowgraph", self.stop_flowgraph)
        m.addAction("Open a flowgraph file…", self._open_flowgraph_file)
        m.addAction("Open GNU Radio Companion", lambda: self.open_flowgraph(None))
        m.addAction("Open my flowgraph folder", self._open_grc_folder)
        m.addSeparator()
        m.addAction("Where is GNU Radio?…", self._pick_companion)

    def _companion(self, ask: bool = True) -> str | None:
        from . import grc
        p = grc.find_companion(str(self.settings.value("grc_path", "") or ""))
        if p is None and ask:
            r = QtWidgets.QMessageBox.question(
                self, "GNU Radio not found",
                "GNU Radio Companion wasn't found. On Windows the easy way to get it is radioconda "
                "(github.com/ryanvolz/radioconda), which includes the HackRF drivers.\n\n"
                "Already installed somewhere else? Press Yes to point to gnuradio-companion.")
            if r == QtWidgets.QMessageBox.Yes:
                p = self._pick_companion()
        return p

    def _pick_companion(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Find gnuradio-companion", os.path.expanduser("~"),
            "GNU Radio Companion (gnuradio-companion*);;All files (*)")
        if p:
            self.settings.setValue("grc_path", p)
            self.status(f"GNU Radio Companion: {p}", 6000)
            return p
        return None

    def open_flowgraph(self, path: str | None):
        from . import grc
        comp = self._companion()
        if comp is None:
            return
        self._release_for_gnuradio()
        try:
            proc = grc.launch(comp, path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "GNU Radio", f"Couldn't start GNU Radio Companion:\n{comp}\n\n{e}")
            return
        self.status("Opening GNU Radio Companion… (it can take 10-20 seconds the first time)", 15000)

        def check(proc=proc, comp=comp):
            code = proc.poll()
            said = grc.read_log()
            if code is None or (code == 0 and "Traceback" not in said and "rror" not in said):
                return                                  # still running (the editor is up) or closed normally
            QtWidgets.QMessageBox.warning(
                self, "GNU Radio Companion closed",
                f"GNU Radio Companion stopped right away (exit code {code}).\n\nProgram: {comp}\n\n"
                f"What it said:\n{said or '(nothing)'}\n\nIf this isn't radioconda's "
                "gnuradio-companion, use GNU Radio > Where is GNU Radio? to pick the right one. "
                f"The full log is in {grc.log_path()}.")
        QtCore.QTimer.singleShot(12000, check)

    def run_flowgraph(self, path: str):
        """Compile the user's copy with grcc and run it on the HackRF (its own window, if it has one)."""
        from . import grc
        comp = self._companion()
        if comp is None:
            return
        try:
            cmds, work = grc.run_commands(comp, path)
        except (OSError, FileNotFoundError) as e:
            QtWidgets.QMessageBox.warning(self, "GNU Radio", str(e))
            return
        self.stop_flowgraph()
        if getattr(self, "tv", None) is not None:
            self.tv.stop()
        self._release_for_gnuradio()
        env = QtCore.QProcessEnvironment()
        for k, v in grc.clean_env(comp).items():
            env.insert(k, v)
        title = grc.flowgraph_info(path)["title"]
        self._grc_out = []
        self._grc_run = []

        def step(i):
            p = QtCore.QProcess(self)
            p.setWorkingDirectory(work)
            p.setProcessEnvironment(env)
            p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            p.readyReadStandardOutput.connect(
                lambda p=p: self._grc_out.append(bytes(p.readAllStandardOutput()).decode("utf-8", "replace")))

            def done(code, _st, p=p, i=i):
                if p in self._grc_run:
                    self._grc_run.remove(p)
                if code == 0 and i + 1 < len(cmds):
                    step(i + 1)
                elif code != 0:
                    QtWidgets.QMessageBox.warning(
                        self, "GNU Radio", f"“{title}” stopped (exit code {code}).\n\nWhat it said:\n"
                        + ("".join(self._grc_out)[-2500:] or "(nothing)"))
                else:
                    self.status(f"“{title}” finished. Press Start here to use the HackRF again.", 8000)
            def failed(err, p=p, i=i):
                if err != QtCore.QProcess.FailedToStart:
                    return                              # crashes and exits arrive through finished
                if p in self._grc_run:
                    self._grc_run.remove(p)
                QtWidgets.QMessageBox.warning(
                    self, "GNU Radio", f"Couldn't start “{title}”:\n{cmds[i][0]}\n\n{p.errorString()}")
            p.finished.connect(done)
            p.errorOccurred.connect(failed)
            self._grc_run.append(p)
            p.start(cmds[i][0], cmds[i][1:])

        step(0)
        self.status(f"Running “{title}” on the HackRF (GNU Radio > Stop to end it)…", 10000)

    def stop_flowgraph(self):
        for p in list(getattr(self, "_grc_run", []) or []):
            for sig in (p.finished, p.errorOccurred):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
            p.kill()
            p.waitForFinished(2000)
        self._grc_run = []

    def _restore_flowgraph(self, mine: str):
        from . import grc
        twin = grc.bundled_twin(mine)
        if twin and QtWidgets.QMessageBox.question(
                self, "Put back the original", f"Replace your edited copy with the original?\n\n{mine}") \
                == QtWidgets.QMessageBox.Yes:
            import shutil
            try:
                shutil.copy2(twin, mine)
            except OSError as e:
                QtWidgets.QMessageBox.warning(self, "Put back the original",
                                              f"Couldn't replace your copy (is it open in GNU Radio?):\n{e}")
                return
            self.status("Original flowgraph put back.", 6000)

    def _release_for_gnuradio(self):
        self._release_radio("GNU Radio")

    def _release_radio(self, who: str):
        self._stop_transmit()
        if self.start_btn.isChecked():
            self.start_btn.setChecked(False)          # let go of the HackRF so the other program can open it
            self.status(f"Stopped the radio so {who} can use the HackRF. Press Start here when you're done.", 10000)

    # ---- Universal Radio Hacker (radiohacker.py) -------------------------------------
    def open_radio_hacker(self, entry=None):
        from . import radiohacker as R
        title = "Universal Radio Hacker"
        hacker = R.find()
        if hacker is None:
            QtWidgets.QMessageBox.information(
                self, title, "Universal Radio Hacker isn't installed yet.\n\nClose HackRF Studio and double-click "
                "START HERE again: it adds it. (Running from source: see the User Guide.)")
            return
        opening = getattr(self, "_hacker_opening", None)        # (the watching timer, its box, the program)
        if opening:
            timer, box, proc = opening
            if timer.isActive() and proc.poll() is None:
                box.show()                                     # still on its way: don't start a second one
                return
            timer.stop()
            box.hide()
        path = None
        if entry is not None:
            if entry.size > R.BIG and QtWidgets.QMessageBox.question(
                    self, title, f"This recording is {entry.size / 1e9:.1f} GB, and all of it is loaded into memory. "
                    "A few seconds is usually plenty.\n\nOpen it anyway?") != QtWidgets.QMessageBox.Yes:
                return
            try:
                path = R.prepare(entry, R.folder())
            except (OSError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, title, str(e))
                return
        self._release_radio(title)
        try:
            proc = R.launch(hacker, path, entry and entry.rate, entry and entry.freq)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, title, f"Couldn't start it:\n{hacker.program}\n\n{e}")
            return
        self.status("Opening Universal Radio Hacker… (it can take 10-20 seconds the first time)", 15000)
        if path and not hacker.python:
            QtWidgets.QMessageBox.information(self, title, f"In it, press File > Open and choose:\n{path}")

        def failed():
            QtWidgets.QMessageBox.warning(self, title, f"It stopped before its window opened.\n\nWhat it said:\n"
                                          f"{R.read_log() or '(nothing)'}\n\nThe full log is in {R.log_path()}.")
        if not hacker.python:
            QtCore.QTimer.singleShot(12000, lambda: proc.poll() not in (None, 0) and failed())
            return
        # its window can take a while the first time: show that something is happening until it is up
        box = QtWidgets.QProgressDialog("Opening Universal Radio Hacker…\nThe first time can take a minute or two.",
                                        "Hide", 0, 0, self)
        box.setWindowTitle(title)
        box.setMinimumDuration(0)
        box.setAutoClose(False)
        box.setAutoReset(False)
        box.show()
        self._hacker_box = box
        timer, end, log = QtCore.QTimer(box), time.monotonic() + 300, R.log_path()
        self._hacker_opening = (timer, box, proc)

        def watch():
            up, stopped = R.READY in R.read_log(100_000, log), proc.poll() is not None
            if up or stopped or time.monotonic() > end:
                timer.stop()
                box.hide()
                if stopped and not up:
                    failed()
        timer.timeout.connect(watch)
        timer.start(300)

    def _open_flowgraph_file(self):
        from . import grc
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a GNU Radio flowgraph", grc.user_folder(),
                                                     "GNU Radio flowgraphs (*.grc)")
        if p:
            self.open_flowgraph(p)

    def _open_grc_folder(self):
        from . import grc
        os.makedirs(grc.user_folder(), exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(grc.user_folder()))

    # ---- look: Skins (colours), Text (font, size), Style (layout) ------------------
    def _build_look_menus(self, mb):
        self._look_groups = {}

        def group(m, setting, default, items, slot, prefix=""):
            g = QtGui.QActionGroup(self)
            cur = self.settings.value(setting, default)
            for key, name, tip in items:
                act = m.addAction(prefix + name)
                act.setCheckable(True)
                act.setChecked(key == cur)
                act.setToolTip(tip)
                act.setData(key)
                g.addAction(act)
                act.triggered.connect(lambda _c=False, k=key: slot(k))
            self._look_groups[setting] = g

        m = mb.addMenu("S&kins")
        m.setToolTipsVisible(True)
        group(m, "skin", skins.DEFAULT, [(x.key, x.name, x.blurb) for x in skins.SKINS], self.set_skin)
        m = mb.addMenu("Te&xt")
        group(m, "text_font", "style", [(k, n, "") for k, n in styles.FONTS], self.set_text_font)
        m.addSeparator()
        group(m, "text_size", "normal", [(k, n, "") for k, n, _d in styles.SIZES], self.set_text_size, "Size: ")
        m = mb.addMenu("St&yle")
        m.setToolTipsVisible(True)
        group(m, "style", styles.DEFAULT, [(x.key, x.name, x.blurb) for x in styles.STYLES], self.set_style)

    def _check_look(self, setting, key):
        g = self._look_groups.get(setting)
        if g is not None:
            for a in g.actions():
                a.setChecked(a.data() == key)

    def set_skin(self, key: str):
        sk = skins.get(key)
        self.settings.setValue("skin", sk.key)
        self._check_look("skin", sk.key)
        self.apply_look()
        self.status(f"Skin: {sk.name}. {sk.blurb}", 6000)

    def set_text_font(self, key: str):
        self.settings.setValue("text_font", key)
        self._check_look("text_font", key)
        self.apply_look()

    def set_text_size(self, key: str):
        self.settings.setValue("text_size", key)
        self._check_look("text_size", key)
        self.apply_look()

    def set_style(self, key: str):
        st = styles.get(key)
        self.settings.setValue("style", st.key)
        self._check_look("style", st.key)
        self.apply_style_layout(st)
        self.apply_look()
        self.status(f"Style: {st.name}. {st.blurb}", 8000)

    def apply_style_layout(self, st=None):
        """Where the panels and tabs go for a style (Reset layout uses it too)."""
        st = st or styles.get(self.settings.value("style", styles.DEFAULT))
        area = {"left": QtCore.Qt.LeftDockWidgetArea, "right": QtCore.Qt.RightDockWidgetArea}
        ctrl = self.findChild(QtWidgets.QDockWidget, "controls")
        fr = self.presets_dock
        for d in (ctrl, fr):
            d.setFloating(False)
            d.show()
        self.addDockWidget(area[st.controls], ctrl)
        if st.freqs == "tabbed":
            self.addDockWidget(area[st.controls], fr)
            self.tabifyDockWidget(ctrl, fr)
            ctrl.raise_()
        else:
            self.addDockWidget(area[st.freqs], fr)
        self.tabs.setTabPosition({"north": QtWidgets.QTabWidget.North, "south": QtWidgets.QTabWidget.South,
                                  "west": QtWidgets.QTabWidget.West}[st.tabs])
        self._show_front_panel(st.front)

    def _show_front_panel(self, finish: str):
        """The vintage styles' dial, swing meters and push buttons across the top."""
        if not finish:
            if getattr(self, "front_dock", None) is not None:
                self.front_dock.hide()
            return
        if getattr(self, "front_dock", None) is None:
            from .vintage import FrontPanel
            fp = FrontPanel()
            grp = QtWidgets.QButtonGroup(self)
            grp.setExclusive(True)
            for m in ("WFM", "NFM", "AM", "USB", "LSB", "CW"):
                fp.add_key(m, m, lambda _c=False, m=m: self.mode_combo.setCurrentText(m), group=grp)
            fp.keys.addSpacing(18)
            fp.add_key("mute", "MUTE", lambda c: self.mute.setChecked(c))
            fp.add_key("power", "POWER", lambda c: self.start_btn.setChecked(c))
            fp.keys.addStretch(1)
            d = QtWidgets.QDockWidget("Front panel")
            d.setObjectName("front_panel")
            d.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
            d.setTitleBarWidget(QtWidgets.QWidget())
            d.setWidget(fp)
            self.addDockWidget(QtCore.Qt.TopDockWidgetArea, d)
            self.front_dock, self.front_panel = d, fp
        self.front_panel.set_finish(finish)
        self.front_dock.show()
        self._sync_front_keys()

    def _sync_front_keys(self):
        fp = getattr(self, "front_panel", None)
        if fp is None or not self.front_dock.isVisible():
            return
        b = fp.buttons
        m = self.mode_combo.currentText()
        if m in b:
            b[m].setChecked(True)
        for k, on in (("mute", self.mute.isChecked()), ("power", self.start_btn.isChecked())):
            if b[k].isChecked() != on:
                b[k].setChecked(on)

    def apply_look(self):
        """Skin colours, Text font/size and Style decoration, on every window and plot."""
        app = QtWidgets.QApplication.instance()
        sk = skins.get(self.settings.value("skin", skins.DEFAULT))
        st = styles.get(self.settings.value("style", styles.DEFAULT))
        if not hasattr(self, "_base_font"):
            self._base_font = QtGui.QFont(app.font())
        f = QtGui.QFont(self._base_font)
        fam = self.settings.value("text_font", "style")
        size = self._base_font.pointSizeF()
        if size <= 0:                                  # a pixel-sized system font has no point size
            size = 9.0
        if fam == "style":
            if st.font and st.font in QtGui.QFontDatabase.families():
                f.setFamily(st.font)
            size += st.font_delta
        elif fam != "system":
            f.setFamily(fam)
        size += styles.size_delta(self.settings.value("text_size", "normal"))
        f.setPointSizeF(max(6.0, size))
        app.setFont(f)
        skins.apply_app(app, sk)
        app.setStyleSheet(styles.stylesheet(st, sk))
        skins.apply_spectrum(self.view, sk)
        rf = QtGui.QFont(f)
        if sk.display_font:
            rf.setFamily(sk.display_font)
        rf.setPointSizeF(f.pointSizeF() + st.readout_pt)
        rf.setBold(True)
        self.freq_box.setFont(rf)
        self.freq_box.setMinimumHeight(int(QtGui.QFontMetrics(rf).height() * 1.5))
        self.freq_box.setStyleSheet(skins.display_style(sk))
        # Band survey: spectrum + its own waterfall
        sv = self.survey
        skins.apply_plot(sv.plot, sk)
        skins.apply_plot(sv.wf, sk, grid=False)
        skins.apply_image(sv.img, sk)
        skins.apply_curve(sv.c_peak, sk, sk.peak)
        skins.apply_curve(sv.c_avg, sk)
        skins.apply_curve(sv.c_live, sk, sk.axis)   # grey, so it doesn't match Average
        # Drone signal finder: spectrum + signal-strength sparkline
        fv = self.finder
        skins.apply_plot(fv.plot, sk)
        skins.apply_plot(fv.spark, sk, grid=False)
        skins.apply_curve(fv.c_peak, sk, sk.peak)
        skins.apply_curve(fv.c_avg, sk)
        skins.apply_curve(fv.spark_curve, sk)
        # Weather satellites: constellation box (axes hidden, background only)
        if getattr(self, "weather", None) is not None:
            skins.apply_plot(self.weather.const, sk, grid=False)
