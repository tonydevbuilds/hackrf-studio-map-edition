"""Mystery signal, macros, plugins and the overnight log.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import collections
import json
import os
import time

from PySide6 import QtCore, QtGui, QtWidgets

from . import macros as M
from . import nightlog as N
from . import plugins as P
from .dsp import MODES

# what sigid calls a signal -> the mode to listen to it in
LISTEN_AS = {"FM": "WFM", "NFM": "NFM", "AM": "AM", "Carrier": "CW", "OOK": "CW", "2-FSK": "NFM", "4-FSK": "NFM"}
SETTLE_MS = 1500                            # after tuning, before asking what a signal is


class ExtrasMixin:
    # ---- mystery signal --------------------------------------------------------------
    def on_mystery(self, quiet: bool = False):
        """Go to the strongest signal around and say what it probably is. Again: the next strongest.
        `quiet` (the phone): the answer goes to the phone and the status bar, not to a window."""
        self._mystery_quiet = quiet
        if self._mystery_timer.isActive():
            return
        if self.engine.source is None:
            self.start_btn.setChecked(True)
            if self.engine.source is None:
                self._mystery_text = "The radio isn't running."
                return
            self._last_spec = None
        self._mystery_text = "Looking for the strongest signal…"
        self.status(self._mystery_text, 5000)
        self._mystery_hz = None
        self._mystery_timer.start(50 if self._last_spec is not None else SETTLE_MS)

    def _mystery_step(self):
        if self.engine.source is None:
            self._mystery_text = "The radio stopped."
            return
        if self._mystery_hz is None:
            f = self._find_strongest(include_tuned=time.time() - self._strong_t > 60.0, again_s=60.0)
            if f is None:
                self._mystery_text = "Nothing stands out above the noise here. Try another band."
                self.status(self._mystery_text, 8000)
                return
            self._mystery_hz = f
            self.freq_box.setValue(f / 1e6)
            self._mystery_text = f"Listening to {f / 1e6:.4f} MHz…"
            self.status(self._mystery_text, 5000)
            self._mystery_timer.start(SETTLE_MS)
            return
        res = self._identify(self._mystery_hz)
        if res is None:
            self._mystery_text = "Couldn't get a sample of the signal. Try again."
            self.status(self._mystery_text, 8000)
            return
        best = (res.get("candidates") or [None])[0]
        what = "no idea what this is"
        if best:
            sure = best["confidence"]
            what = f"{'probably' if sure >= 0.5 else 'not sure, maybe'} {best['name']} ({sure * 100:.0f}% sure)"
        self._mystery_text = f"{self._mystery_hz / 1e6:.4f} MHz: {what}"
        self.status(self._mystery_text, 15000)
        if not self._mystery_quiet:
            self._show_mystery(res)

    def _show_mystery(self, res: dict):
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, "Mystery signal", self._mystery_text, parent=self)
        box.setInformativeText("\n".join(self._identified_lines(res)))
        from . import siglib
        if not siglib.can_save(res):                       # teach it: My signals
            box.addButton("Save to My signals…", QtWidgets.QMessageBox.ActionRole).clicked.connect(
                lambda: self._save_to_my_signals(res))
        mode = LISTEN_AS.get(res.get("modulation") or "")
        if mode is not None and mode != self.mode_combo.currentText():
            box.addButton(f"Listen as {mode}", QtWidgets.QMessageBox.ActionRole).clicked.connect(
                lambda: self.mode_combo.setCurrentText(mode))
        box.addButton("Next signal", QtWidgets.QMessageBox.ActionRole).clicked.connect(lambda: self.on_mystery())
        box.addButton(QtWidgets.QMessageBox.Close)
        box.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        box.setModal(False)
        box.show()
        self._mystery_box = box

    # ---- macros -----------------------------------------------------------------------
    def _build_extras(self):
        from .lockout_view import lockout_file
        self.night: N.NightLog | None = None
        self._mystery_text, self._mystery_hz, self._mystery_quiet = "", None, False
        self._mystery_timer = QtCore.QTimer(self)
        self._mystery_timer.setSingleShot(True)
        self._mystery_timer.timeout.connect(self._mystery_step)
        self._recent = collections.deque(maxlen=40)         # decoder lines for the phone
        self._macros_path = os.path.join(os.path.dirname(lockout_file()), M.FILE_NAME)
        self.macros = M.load(self._macros_path)
        self._fill_macro_menu()
        self._load_plugins()

    def _fill_macro_menu(self):
        """The Macros menu; its entries carry the hotkeys."""
        m = self.macro_menu
        m.clear()
        taken = self._keys_in_use()
        for x in self.macros:
            a = m.addAction(x.name, lambda x=x: self.run_macro(x))
            if x.key and x.key not in taken:
                a.setShortcut(QtGui.QKeySequence(x.key))
        if self.macros:
            m.addSeparator()
        m.addAction("Save the current setup as a macro…", self.on_new_macro)
        m.addAction("Edit macros and keys…", self.on_macros)

    def _keys_in_use(self) -> set[str]:
        """Shortcuts the app itself has."""
        mine = set(self.macro_menu.actions())
        keys = [a.shortcut() for a in self.findChildren(QtGui.QAction) if a not in mine]
        keys += [s.key() for s in self.findChildren(QtGui.QShortcut)]
        keys += [b.shortcut() for b in self.findChildren(QtWidgets.QAbstractButton)]
        return {k.toString() for k in keys if not k.isEmpty()}

    def capture_macro(self, name: str) -> M.Macro:
        lna, vga, amp = self._user_gains or self._gains()
        running = [k for k, on in self._remote_running().items() if on]
        return M.Macro(name, M.free_key(self.macros, self._keys_in_use()), float(self.freq_box.value() * 1e6),
                       self.mode_combo.currentText(), self._bandwidth(), float(self.rate_combo.currentData() or 0),
                       int(lna), int(vga), bool(amp), self.sq[1].value() * self.sq[2], self.vol[1].value() * self.vol[2],
                       sorted(self.decoders.enabled()), running[0] if running else "")

    def add_macro(self, name: str) -> M.Macro:
        m = self.capture_macro(name)
        self.macros.append(m)
        self._macros_changed()
        self.status(f"Saved “{m.name}”" + (f": press {m.key} to bring it back." if m.key else "."), 8000)
        return m

    def _macros_changed(self):
        self._fill_macro_menu()
        try:
            M.save(self._macros_path, self.macros)
        except OSError as e:
            self.status(f"Couldn't save the macros: {e}", 8000)

    def on_new_macro(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save the current setup", "Name")
        if ok and name.strip():
            self.add_macro(name.strip()[:60])

    def on_macros(self):
        from .macros_view import MacrosDialog
        d = MacrosDialog(self, self.macros, self.REMOTE_RECEIVERS, self._keys_in_use)
        d.changed.connect(self._macros_changed)
        d.addRequested.connect(self.add_macro)
        d.runRequested.connect(self.run_macro)
        d.exec()
        d.deleteLater()

    def run_macro(self, m: M.Macro):
        if self.night is not None:
            self.status("The overnight log is running: stop it first (Tools menu).", 8000)
            return
        if self._file_src() is not None:
            self.status("Close the recording first.", 8000)
            return
        if self.engine.scanner is not None:
            self.stop_scan()
        self._stop_receivers()
        i = self.rate_combo.findData(m.rate)
        if i >= 0 and i != self.rate_combo.currentIndex():
            self.rate_combo.setCurrentIndex(i)
        if m.mode in MODES:
            self.mode_combo.setCurrentText(m.mode)
            i = self.bw_combo.findData(int(m.bw))
            if i >= 0 and i != self.bw_combo.currentIndex():
                self.bw_combo.setCurrentIndex(i)
                self.on_bw(i)
        if m.freq:
            self.freq_box.setValue(m.freq / 1e6)
        self._set_gains(m.lna, m.vga, m.amp)
        self.sq[1].setValue(m.squelch // self.sq[2])
        self.vol[1].setValue(m.volume // self.vol[2])
        self.decoders.set_selection(set(m.decoders), force=True)
        if m.receiver in self.REMOTE_RECEIVERS:
            self._set_receiver(m.receiver, True)
        else:
            self.start_btn.setChecked(True)
        self.status(f"Macro: {m.name}", 5000)

    def _stop_receivers(self):
        for name, on in self._remote_running().items():
            if on:
                self._set_receiver(name, False)

    # ---- plugins ----------------------------------------------------------------------
    def _load_plugins(self):
        ok = P.allowed(self.settings)
        for f in P.find(P.folder()) if ok else ():
            if ok.get(f.file) == f.sha:
                err = self._switch_plugin(f, True, remember=False)
                if err:
                    self.status(f"Plugin {f.file}: {err}", 10000)

    def _switch_plugin(self, f: P.Found, on: bool, remember: bool = True) -> str:
        """"" or what went wrong. A plugin that doesn't load isn't remembered as on."""
        hub = self.engine.decoders
        key = "plugin:" + f.file
        self.decoders.remove_plugin(key)
        hub.remove_plugin(key)
        err = ""
        if on:
            try:
                p = P.load(f.path, f.sha)
                hub.add_plugin(p)
                self.decoders.add_plugin(p)
            except (P.PluginError, OSError) as e:
                err, on = str(e), False
        if remember:
            P.allow(self.settings, f, on)
        return err

    def on_plugins(self):
        from .plugins_view import PluginsDialog
        d = PluginsDialog(self, self.settings, lambda: self.engine.decoders.plugins, self._switch_plugin)
        d.exec()
        d.deleteLater()

    # ---- overnight log ------------------------------------------------------------------
    def night_jobs(self) -> dict[str, str]:
        """What the log can listen to: key -> name."""
        out = dict(self.REMOTE_RECEIVERS)
        out.update({f"scan:{g}": f"Scan: {g}" for g, items in self.presets.groups() if items})
        return out

    def on_night(self):
        if self.night is not None:
            self.stop_night()
            return
        from .night_view import NightDialog
        d = NightDialog(self, self.night_jobs(), self.settings)
        if d.exec() == QtWidgets.QDialog.Accepted:
            hour, minute = d.end_time()
            self.start_night(N.next_time(hour, minute), d.jobs(), d.minutes())
        d.deleteLater()

    def start_night(self, until: float | None = None, jobs: list[str] | None = None, minutes: float | None = None) -> bool:
        """Log everything heard until `until` (epoch seconds; default: the last end time chosen).
        `jobs` take turns; [] = keep whatever runs now. Defaults come from the last time."""
        if self.night is not None or self._file_src() is not None or self._updating:
            self.status("The overnight log can't start now.", 8000)
            return False
        s = self.settings
        if until is None:
            h, m = (str(s.value("night_end", "7:00")) + ":0").split(":")[:2]
            until = N.next_time(int(h), int(m))
        if jobs is None:
            try:
                jobs = [str(j) for j in json.loads(s.value("night_jobs", "[]") or "[]")]
            except (TypeError, ValueError):
                jobs = []
        jobs = [j for j in jobs if j in self.night_jobs()]
        minutes = float(s.value("night_minutes", 15) or 15) if minutes is None else minutes
        if not jobs and self.engine.source is None:
            self.start_btn.setChecked(True)
            if self.engine.source is None:
                return False
        try:
            self.night = N.NightLog(os.path.join(self.dir_edit.text() or ".", "Overnight"), until)
        except OSError as e:
            self.status(f"Couldn't start the overnight log: {e}", 10000)
            return False
        self._night_turns = N.Rotation(jobs, minutes, self.night.started)
        self._night_job, self._night_retry = None, 0.0
        self._night_hits: set[tuple] = set()
        self.night_action.setText("■ Stop the overnight log and show the summary")
        N.keep_awake(True)
        self._tick_night()
        self.status(f"Overnight log on until {N._clock(until)}. Leave the app open.", 0)
        return True

    def stop_night(self, show: bool = True) -> str:
        """Ends the log, stops its receiver, and returns the headline."""
        log, self.night = self.night, None
        if log is None:
            return ""
        N.keep_awake(False)
        self.night_action.setText("Overnight log…")
        if self._night_job is not None:
            self._night_stop_job()
        try:
            log.close()
        except OSError as e:
            self.status(f"Couldn't save the summary: {e}", 10000)
        self.settings.setValue("night_last", log.folder)
        self._night_text = log.headline()
        self.status(f"Overnight log: {self._night_text}", 0)
        if show:
            self.show_night(log.folder, log.html())
        return self._night_text

    def show_night(self, folder: str, html: str):
        from .night_view import SummaryDialog
        d = SummaryDialog(self, folder, html)
        d.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        d.show()
        self._night_dialog = d

    def _night_stop_job(self):
        if self._night_job.startswith("scan:"):
            self.stop_scan()
        elif self._remote_running().get(self._night_job):
            self._set_receiver(self._night_job, False)
        self._night_job = None

    def _night_start_job(self, job: str):
        self._night_job = job
        if job.startswith("scan:"):
            self.on_scan_group(job[5:])
        else:
            self._set_receiver(job, True)

    def _night_job_runs(self) -> bool:
        if self._night_job is None:
            return self.engine.source is not None
        if self._night_job.startswith("scan:"):
            return self.engine.scanner is not None
        return bool(self._remote_running().get(self._night_job)) and self.engine.source is not None

    def _tick_night(self):
        """About once a second while the log runs."""
        log, now = self.night, time.time()
        want = self._night_turns.current(now)
        if self.transmit.is_running():
            return                                  # the radio is busy sending
        if want != self._night_job:
            if self._night_job is not None:
                self._night_stop_job()
            self._night_start_job(want)
            self._night_retry = now + 60.0
        elif not self._night_job_runs() and now >= self._night_retry:
            log.seen("problem", "restart", "The radio had stopped", "started it again", now)
            self._night_retry = now + 60.0
            if want is None:
                self.start_btn.setChecked(True)
            else:
                self._night_stop_job()              # it may still count as running without the radio
                self._night_start_job(want)
        try:
            self._night_collect(log)
            done = log.tick(now)
        except OSError as e:                        # disk full, folder gone
            self.status(f"Overnight log: {e}", 0)
            done = now >= log.until
        if done:
            self.stop_night()

    def _night_collect(self, log: N.NightLog):
        now, e = time.time(), self.engine
        for a in self.tracker.snapshot():
            alt = f"{a['altitude']:,} ft" if a.get("altitude") is not None else ""
            log.seen("aircraft", a["icao"], a["callsign"] or a["icao"], alt, now - a["age"])
        for s in e.decoders.ais.snapshot():
            log.seen("ship", s["mmsi"], s["name"] or s["mmsi"], s["type"] or "", now - s["age"])
        for d in self.drone_tracker.snapshot():
            log.seen("drone", d["id"], d["uas_id"] or d["id"], d["ua_type"] or "", now - d["age"])
        for s in e.decoders.aprs.snapshot():
            log.seen("aprs", s["call"], s["call"], s["kind"], now - s["age"])
        for n in self.mesh_tracker.snapshot()["nodes"]:
            log.seen("mesh", n["id"], n["long_name"] or n["short_name"] or n["id"], n["hw_model"] or "", n["last_heard"])
        for a in self.acars_tracker.snapshot()["aircraft"]:
            log.seen("acars", a["registration"], a["flight"] or a["registration"], a["last_text"][:80], a["last"])
        for s in self.sonde_tracker.snapshot(track=False):
            alt = f"highest {s['max_alt']:,.0f} m" if s.get("max_alt") else ""
            log.seen("balloon", s["serial"], f"{s.get('type') or 'Balloon'} {s['serial']}", alt, s.get("last_seen") or 0.0)
        from .sensors_view import readings
        for d in self.sensor_tracker.snapshot()["devices"]:
            log.seen("sensor", d["key"], f"{d['model']} {d['id'] if d['id'] is not None else ''}".strip(),
                     readings(d["fields"], with_temp_hum=True), d.get("last_seen", 0.0))
        if e.scanner is not None:
            for h in list(e.scanner.hits):
                if (h["time"], h["freq"]) not in self._night_hits:
                    self._night_hits.add((h["time"], h["freq"]))
                    log.seen("scan", h["freq"], h["name"] or f"{h['freq'] / 1e6:.4f} MHz",
                             f"{h['freq'] / 1e6:.4f} MHz", h["time"], again=True)
        elif self._night_job is None and self._extra_kind is None and self._last_spec is not None \
                and not any(self._remote_running().values()):
            log.spectrum(*self._last_spec, now)

    def _note_events(self, events: list[tuple]):
        """Decoder lines, for the phone and the overnight log."""
        for t, kind, text, _kw in events:
            if not text:
                continue
            self._recent.append(f"{time.strftime('%H:%M:%S', time.localtime(t))} {kind}: {text[:160]}")
            if self.night is not None:
                self.night.seen("problem" if kind == "Error" else "decoded", (kind, text), f"{kind}: {text}", "", t,
                                again=True)

    def _note_alert(self, alert):
        if self.night is not None:
            self.night.seen("alert", (alert.title, time.time()), alert.title, alert.detail or "")

    def _tell(self, title: str, text: str, warn: bool = False):
        """A message box, unless the overnight log runs: nobody is there to close it, so it's logged."""
        if getattr(self, "night", None) is not None:
            self.night.seen("problem", (title, text), title, text)
            return
        (QtWidgets.QMessageBox.warning if warn else QtWidgets.QMessageBox.information)(self, title, text)

    def _tell_warn(self, title: str, text: str):
        self._tell(title, text, warn=True)

    # ---- what the phone sees of all this ----------------------------------------------------
    def _extras_state(self) -> dict:
        log = self.night
        return {"macros": [m.name for m in self.macros], "mystery": self._mystery_text, "log": list(self._recent)[-25:],
                "night": {"on": log is not None, "until": N._clock(log.until) if log else "",
                          "text": log.headline() if log else getattr(self, "_night_text", "")}}

    def _apply_extras(self, c: dict) -> bool:
        cmd = c.get("cmd")
        if cmd == "mystery":
            self.on_mystery(quiet=True)
        elif cmd == "snap":
            self.on_snap()
        elif cmd == "macro":
            if 0 <= c["index"] < len(self.macros) and self.macros[c["index"]].name == c["name"]:
                self.run_macro(self.macros[c["index"]])
        elif cmd == "night":
            if c["on"] != (self.night is not None):
                self.start_night() if c["on"] else self.stop_night()
        else:
            return False
        return True
