"""The radio itself: device, rate, gain, recording, playback and auto tune.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import datetime as _dt
import os
import time
from PySide6 import QtWidgets
from . import radios
from .decoders.hub import auto_decoders
from .dsp import MODES
from .sources import (FileInfo, FileSource, SimulatedSource, SoapySource, SourceError,
                      guess_dtype, inspect_file)
from .app_common import fmt_hz, fmt_bw, SAMPLE_RATES


class RadioMixin:
    # ---- other radios ------------------------------------------------------------------
    def _radio_profile(self):
        """The profile of the selected live radio, or None for the simulator."""
        d = self.src_combo.currentData()
        return None if d == "sim" else radios.BY_DRIVER.get(d)

    def _rates(self) -> list[float]:
        p = self._radio_profile()
        return p.sample_rates(SAMPLE_RATES) if p is not None else list(SAMPLE_RATES)

    def _fit_rate(self, fs: float) -> float:
        """The closest rate the selected radio offers (not above `fs` where possible)."""
        rates = self._rates()
        below = [r for r in rates if r <= fs * 1.001]
        return max(below) if below else min(rates)

    def _radio_check(self, center: float, fs: float, what: str) -> bool:
        """Tell the user (and return False) when the selected radio can't do `what`."""
        if isinstance(self.engine.source, FileSource):
            return True
        p = self._radio_profile()
        why = p.can(center, fs) if p is not None else None
        if why:
            self._tell(what, f"{what} {why}.\n\nA HackRF One can do it.")
            return False
        return True

    def on_radio_changed(self, _i=None):
        p = self._radio_profile()
        cur = self.rate_combo.currentData()
        self.rate_combo.blockSignals(True)
        self.rate_combo.clear()
        for r in self._rates():
            self.rate_combo.addItem(f"{r / 1e6:g} Msps", r)
        i = self.rate_combo.findData(cur)
        self.rate_combo.setCurrentIndex(i if i >= 0 else self.rate_combo.count() - 1)
        self.rate_combo.blockSignals(False)
        tabs = {"fpv": self.fpv_view, "drones": self.drones_view, "weather": self.weather, "lora": self.lora,
                "sensors": self.sensors, "sonde": self.sonde, "acars": self.acars, "camfinder": self.camfinder,
                "meters": self.meters, "hotspots": self.hotspots}
        for key, w in tabs.items():
            i = self.tabs.indexOf(w)
            if i < 0:                                  # a page inside a combined tab
                why = radios.tab_reason(p, key)
                w.setEnabled(why is None)
                w.setToolTip(why or "")
                continue
            why = radios.tab_reason(p, key)
            self.tabs.setTabEnabled(i, why is None)
            self.tabs.setTabToolTip(i, why or "")
        why = radios.tab_reason(p, "adsb")
        self.aircraft.setToolTip(why or "")
        if p is not None and p.driver != "hackrf":
            self.status(f"{p.name} selected. Greyed-out tabs need more than this radio can do.", 8000)

    def on_rate(self, _i):
        if self.engine.source is not None and self.engine.source.can_set_rate:
            if isinstance(self.engine.source, SimulatedSource):
                return
            rate = self.rate_combo.currentData()
            self.engine.set_sample_rate(rate)
            self.engine.source.sample_rate = rate
            self._sync_view()

    def on_mode(self, mode: str):
        self.bw_combo.clear()
        _, default, options = MODES[mode]
        for bw in options:
            self.bw_combo.addItem(fmt_bw(bw), bw)
        self.bw_combo.setCurrentIndex(options.index(default))
        self.engine.set_mode(mode, default)
        self.decoders.set_mode(mode)
        self.decoders.set_selection(auto_decoders(mode))
        self._sync_view()

    def on_bw(self, _i):
        self.engine.set_mode(self.mode_combo.currentText(), self._bandwidth())
        self._sync_view()

    def on_volume(self, x):
        self.audio.volume = (x / 100.0) ** 2  # perceptual-ish curve

    def on_levels(self):
        if hasattr(self, "hi_slider"):
            lo, hi = self.lo_slider[1].value(), self.hi_slider[1].value()
            if hi <= lo:
                hi = lo + 1
            self.view.set_levels(lo, hi)

    def on_auto_levels(self):
        lv = self.view.auto_levels()
        if lv:
            self.lo_slider[1].setValue(int(lv[0]))
            self.hi_slider[1].setValue(int(lv[1]))

    def on_pick_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Recording folder", self.dir_edit.text())
        if d:
            self.dir_edit.setText(d)

    def _rec_base(self, kind: str) -> str:
        d = self.dir_edit.text() or "."
        os.makedirs(d, exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        f = self.engine.listen_freq / 1e6
        return os.path.join(d, f"{kind}_{ts}_{f:.4f}MHz")

    def on_rec_iq(self, on: bool):
        if on:
            if self.engine.source is None:
                self.status("Start the radio first")
                self.rec_iq_btn.setChecked(False)
                return
            try:
                base = self._rec_base("iq")
                self.engine.start_iq_recording(base, self.fmt_combo.currentData())
            except OSError as e:
                self._rec_failed(self.rec_iq_btn, e)
                return
            self.rec_iq_btn.setText("■ Stop IQ")
            self.status(f"Recording IQ to {base}.sigmf-data")
        else:
            self.engine.stop_iq_recording()
            self.rec_iq_btn.setText("● Record IQ")

    def on_rec_wav(self, on: bool):
        if on:
            if self.engine.source is None:
                self.status("Start the radio first")
                self.rec_wav_btn.setChecked(False)
                return
            try:
                path = self._rec_base("audio") + ".wav"
                self.engine.start_wav_recording(path)
            except OSError as e:
                self._rec_failed(self.rec_wav_btn, e)
                return
            self.rec_wav_btn.setText("■ Stop audio")
            self.status(f"Recording audio to {path}")
        else:
            self.engine.stop_wav_recording()
            self.rec_wav_btn.setText("● Record audio")

    def _rec_failed(self, btn, err: OSError):
        btn.blockSignals(True)
        btn.setChecked(False)
        btn.blockSignals(False)
        QtWidgets.QMessageBox.warning(
            self, "Can't record", f"Couldn't create the recording in\n{self.dir_edit.text()}\n\n{err}\n\n"
            "Pick another folder with the … button under Record.")

    def _stop_recordings(self):
        for b in (self.rec_iq_btn, self.rec_wav_btn):
            if b.isChecked():
                b.setChecked(False)

    # ---- playback ----------------------------------------------------------
    def on_open_file(self, path: str | None = None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open IQ recording", self.dir_edit.text(),
                "IQ recordings (*.sigmf-meta *.sigmf-data *.cs8 *.cf32 *.cfile *.iq *.bin *.raw);;All files (*)")
        if not path:
            return
        self._stop_extra()
        try:
            info = inspect_file(path)
            if info is None:
                info = self._ask_raw_params(path)
                if info is None:
                    return
            size = os.path.getsize(info.data_path)
        except (OSError, ValueError, SourceError) as e:
            QtWidgets.QMessageBox.warning(self, "Open recording", f"Couldn't open that recording:\n{path}\n\n{e}")
            return
        if self.start_btn.isChecked():
            self.start_btn.setChecked(False)
        self.file_info = info
        self.play_group.setVisible(True)
        self.gain_group.setEnabled(False)
        self.src_combo.setEnabled(False)
        self.rate_combo.setEnabled(False)
        bps = {"ci8": 2, "ci16": 4, "cf32": 8}.get(info.dtype, 8)
        secs = size / bps / info.sample_rate
        self.file_lbl.setText(f"<b>{os.path.basename(info.data_path)}</b><br>"
                              f"{fmt_hz(info.center_freq)}, {info.sample_rate / 1e6:g} Msps, "
                              f"{info.dtype}, {secs:.1f} s")
        self.pause_btn.setChecked(False)
        self.start_btn.setChecked(True)

    def _ask_raw_params(self, path: str) -> FileInfo | None:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Raw IQ file settings")
        f = QtWidgets.QFormLayout(dlg)
        f.addRow(QtWidgets.QLabel("This file has no metadata. hackrf_transfer files are 8-bit (ci8)."))
        fmt = QtWidgets.QComboBox()
        fmt.addItems(["ci8", "ci16", "cf32"])
        fmt.setCurrentText(guess_dtype(path))
        rate = QtWidgets.QDoubleSpinBox()
        rate.setRange(0.001, 40)
        rate.setDecimals(6)
        rate.setValue(10)
        rate.setSuffix(" Msps")
        freq = QtWidgets.QDoubleSpinBox()
        freq.setRange(0, 7000)
        freq.setDecimals(6)
        freq.setValue(self.freq_box.value())
        freq.setSuffix(" MHz")
        f.addRow("Sample format", fmt)
        f.addRow("Sample rate", rate)
        f.addRow("Centre frequency", freq)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        return FileInfo(path, fmt.currentText(), rate.value() * 1e6, freq.value() * 1e6)

    def on_close_file(self):
        if self.start_btn.isChecked():
            self.start_btn.setChecked(False)
        self.file_info = None
        self.play_group.setVisible(False)
        self.gain_group.setEnabled(True)
        self.src_combo.setEnabled(True)
        self.rate_combo.setEnabled(True)

    def on_pause(self, on: bool):
        s = self._file_src()
        if s:
            s.paused = on
            if not on and s.finished:
                s.finished = False
                s.pos = 0
        self.pause_btn.setText("Play" if on else "Pause")

    def on_speed(self, _i):
        s = self._file_src()
        sp = self.speed_combo.currentData()
        if s:
            s.speed = sp
        self.engine.listening = sp == 1.0
        if sp != 1.0:
            self.audio.clear()

    # ================================================================ refresh
    # ---- gain helpers ---------------------------------------------------------------
    def _gains(self) -> tuple[int, int, bool]:
        return self.lna[1].value() * 8, self.vga[1].value() * 2, self.amp.isChecked()

    def _set_gains(self, lna: int, vga: int, amp: bool):
        self.lna[1].setValue(int(lna) // 8)
        self.vga[1].setValue(int(vga) // 2)
        self.amp.setChecked(bool(amp))

    def _mode_gains(self, lna: int, vga: int, amp: bool):
        """A mode (ADS-B, AIS, Remote ID) sets its own gains; the user's come back when it stops."""
        if self._user_gains is None:
            self._user_gains = self._gains()
        self._set_gains(lna, vga, amp)

    def _restore_user_gains(self):
        if self._user_gains is not None:
            g, self._user_gains = self._user_gains, None
            if isinstance(self.engine.source, SoapySource):
                self._set_gains(*g)

    def _check_drops(self):
        """Show when the HackRF driver drops samples (it used to print a wall of "O"s)."""
        src = self.engine.source
        if not isinstance(src, SoapySource):
            self.drop_lbl.setText("")
            self._drops = (None, 0, 0.0)
            return
        now = time.monotonic()
        last_src, last_n, last_t = self._drops
        if last_src is not src:
            self._drops = (src, src.overflows, now)
            return
        if now - last_t < 1.0:
            return
        n = src.overflows
        per_s = (n - last_n) / (now - last_t)
        self._drops = (src, n, now)
        if per_s >= 1.0:
            self.drop_lbl.setText(f"DROPPING SAMPLES ({per_s:.0f}/s)")
            if now - self._drop_hint_at > 60:
                self._drop_hint_at = now
                self.status(f"The PC isn't keeping up with {src.sample_rate / 1e6:g} Msps, so samples are being "
                            "dropped. Try a lower sample rate (if this mode allows it), close other programs, or "
                            "plug the HackRF straight into a USB port on the PC.", 15000)
        else:
            self.drop_lbl.setText("")

    def _auto_gain_active(self) -> bool:
        """Automatic gain backoff is for continuous signals (listening, FPV video). The burst
        receivers (ADS-B, AIS, Remote ID) keep their gain: a strong nearby plane or ship clips
        for a moment, which doesn't hurt decoding, and lowering the gain would lose the weak ones.
        Scans and the strength tracker keep theirs too, so readings stay comparable."""
        e = self.engine
        if e.adsb is not None or e.ais is not None or e.drones is not None or e.tool is not None:
            return False
        return self.auto_gain.isChecked() and isinstance(e.source, SoapySource)

    def _auto_gain(self):
        """Step the gain down while the input clips (never up)."""
        e = self.engine
        if not e.overload or not self._auto_gain_active():
            self._ovl_since = None
            return
        now = time.monotonic()
        if self._ovl_since is None:
            self._ovl_since = now
            return
        if now - self._ovl_since < 0.4 or now < self._gain_hold_until:
            return
        lna, vga, amp = self._gains()
        if amp:
            self.amp.setChecked(False)
            what = "switched the RF amp off"
        elif lna > 0:
            self.lna[1].setValue(self.lna[1].value() - 1)
            what = f"lowered LNA to {self.lna[1].value() * 8} dB"
        elif vga > 0:
            self.vga[1].setValue(max(0, self.vga[1].value() - 3))
            what = f"lowered VGA to {self.vga[1].value() * 2} dB"
        else:
            self._gain_hold_until = now + 15.0
            self.status("Still overloaded at the lowest gain: a transmitter is very close. Move the antenna "
                        "away from it or use an attenuator.", 15000)
            return
        self._ovl_since = None
        self._gain_hold_until = now + 0.8
        self.status(f"Too much signal: {what}. (Untick \"Lower the gain automatically\" under RF gain to "
                    "stop this.)", 8000)

    def _sync_view(self):
        src = self.engine.source
        if src is not None:
            i = self.rate_combo.findData(src.sample_rate)
            if i >= 0 and i != self.rate_combo.currentIndex():   # e.g. Remote ID switched the rate
                self.rate_combo.blockSignals(True)
                self.rate_combo.setCurrentIndex(i)
                self.rate_combo.blockSignals(False)
            self.view.set_band(src.center_freq, src.sample_rate)
            self.center_lbl.setText(fmt_hz(src.center_freq))
        self.view.set_channel(self.engine.listen_freq, self._bandwidth(), self.mode_combo.currentText())

    # ---- auto tune -------------------------------------------------------------------------
    def _spec_now(self):
        s = getattr(self, "_last_spec", None)
        if s is None:
            self.status("Auto tune needs the spectrum: press Start first.", 5000)
        return s

    def on_snap(self):
        from . import autotune
        s = self._spec_now()
        if s is None:
            return
        bw = float(self.bw_combo.currentData() or 25e3)
        tuned = self.freq_box.value() * 1e6
        f = autotune.snap(s[0], s[1], s[2], tuned, max(25e3, bw), lockouts=self._lockout_ranges())
        if f is None:
            self.status("Auto tune: no signal close to the tuned frequency"
                        + (" (lockouts skipped)." if self._lockout_ranges() else "."), 5000)
            return
        self.freq_box.setValue(f / 1e6)
        self.status(f"Snapped to {f / 1e6:.6f} MHz.", 5000)

    def on_strongest(self):
        f = self._find_strongest()
        if f is None:
            if self._spec_now() is not None:
                self.status("Auto tune: nothing stands out above the noise"
                            + (" (lockouts skipped)." if self._lockout_ranges() else "."), 5000)
            return
        self.freq_box.setValue(f / 1e6)
        self.status(f"Jumped to the strongest signal: {f / 1e6:.6f} MHz.", 5000)

    def _find_strongest(self, include_tuned: bool = False, again_s: float = 8.0) -> float | None:
        """The strongest signal on screen, then the next one each time this is asked again within
        `again_s`. Skips lockouts and, unless `include_tuned`, what's tuned now."""
        from . import autotune
        s = self._spec_now()
        if s is None:
            return None
        bw = max(25e3, float(self.bw_combo.currentData() or 25e3))
        tuned = self.freq_box.value() * 1e6
        now = time.time()
        if now - self._strong_t > again_s:              # a fresh run of presses
            self._strong_seen = []
        self._strong_t = now
        locks = self._lockout_ranges()
        # pressed again: also skip the ones already visited, so it walks down the list
        f = autotune.strongest(s[0], s[1], s[2], avoid=None if include_tuned else tuned, avoid_hz=bw,
                               lockouts=locks + self._strong_seen)
        if f is None and self._strong_seen:          # visited them all: start over (lockouts still apply)
            self._strong_seen = []
            f = autotune.strongest(s[0], s[1], s[2], avoid=tuned, avoid_hz=bw, lockouts=locks)
        if f is not None:
            self._strong_seen += [(tuned - bw, tuned + bw), (f - bw, f + bw)]
        return f

    # auto-tune lockouts
    def _lockout_ranges(self) -> list[tuple[float, float]]:
        from . import lockout as _lockout
        return _lockout.ranges(self.lockouts)

    def _lockouts_changed(self):
        n = len(self.lockouts)
        off = sum(1 for x in self.lockouts if not x.enabled)
        self.lockouts_btn.setText(f"Lockouts ({n})…" if not off else f"Lockouts ({n - off}/{n})…")

    def _lockout_here(self):
        """(Hz, width, tag) for a lockout at the tuned frequency."""
        from . import lockout as _lockout
        hz = self.freq_box.value() * 1e6
        width = max(_lockout.MIN_WIDTH_HZ, float(self._bandwidth() or _lockout.DEFAULT_WIDTH_HZ))
        tag = _lockout.suggest_tag(hz, self.presets.all_presets(), getattr(self, "_last_sigid", None),
                                   tolerance=max(15e3, width / 2))
        return hz, width, tag

    def on_lockout(self):
        from . import lockout as _lockout
        hz, width, tag = self._lockout_here()
        tag, ok = QtWidgets.QInputDialog.getText(
            self, "Lock out", f"Skip {hz / 1e6:.4f} MHz (± {width / 2e3:g} kHz) when auto tuning.\nTag:",
            text=tag)
        if not ok:
            return
        _lockout.add(self.lockouts, hz, width, tag.strip())
        try:
            _lockout.save(self._lockout_path, self.lockouts)
        except OSError as e:
            self.status(f"Couldn't save the lockout list: {e}", 8000)
        self._lockouts_changed()
        self.status(f"Locked out {hz / 1e6:.4f} MHz ({tag.strip() or 'no tag'}).", 5000)

    def on_lockouts(self):
        from .lockout_view import LockoutDialog
        d = LockoutDialog(self, self.lockouts, self._lockout_path, current=self._lockout_here,
                          tune=lambda hz: self.freq_box.setValue(hz / 1e6))
        d.changed.connect(self._lockouts_changed)
        d.exec()
        self._lockouts_changed()
