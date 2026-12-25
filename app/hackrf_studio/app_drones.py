"""Drone Remote ID, FPV video, channel scans and the strength tracker.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import importlib
from PySide6 import QtWidgets
from .drones import AUTO, AUTO_CYCLE, PLANS, RATE as WIDE_RATE, RemoteIdReceiver, plan_center
from .rfmeter import ChannelPowerScan, PowerTrack
from .sources import (FileSource, SimulatedSource, SoapySource)


class DronesMixin:
    # ---- 20 Msps drone modes: Remote ID, FPV video, channel scan, strength tracker ------------
    def _ensure_wide(self, center: float):
        """Make sure the radio runs at 20 Msps with a 20 MHz filter, tuned to `center` (live sources)."""
        if not self._radio_check(center, WIDE_RATE, "Drones and FPV video"):
            return None
        src = self.engine.source
        if isinstance(src, FileSource):
            return src
        self.rate_combo.blockSignals(True)
        self.rate_combo.setCurrentIndex(self.rate_combo.findData(WIDE_RATE))
        self.rate_combo.blockSignals(False)
        if src is None:
            self.engine.listen_freq = center + self._tune_offset()
            self._sim_cap = WIDE_RATE
            try:
                self.start_btn.setChecked(True)
            finally:
                self._sim_cap = 4e6
            src = self.engine.source
            if src is None:
                return None
        if src.sample_rate != WIDE_RATE and src.can_set_rate:
            self.engine.set_sample_rate(WIDE_RATE)
            src.sample_rate = WIDE_RATE
        if src.can_tune and src.center_freq != center:
            self.engine.set_center_freq(center)
            src.center_freq = center
        self.engine.set_baseband_filter(WIDE_RATE)
        self.engine.listening = False
        self.audio.clear()
        self.freq_box.blockSignals(True)
        self.freq_box.setValue(center / 1e6)
        self.freq_box.blockSignals(False)
        self.engine.listen_freq = center
        self._sync_view()
        return src

    def _leave_wide(self):
        """Back to normal listening once no 20 Msps drone mode is running."""
        e = self.engine
        if e.drones is not None or e.video is not None or e.tool is not None:
            return
        e.listening = self.speed_combo.currentData() == 1.0
        if e.source is None:
            return
        e.set_baseband_filter(None)
        if isinstance(e.source, SimulatedSource) and e.source.sample_rate > 4e6:
            e.set_sample_rate(4e6)          # the simulator is too slow for 20 Msps FM stations
            e.source.sample_rate = 4e6
            self.rate_combo.blockSignals(True)
            self.rate_combo.setCurrentIndex(self.rate_combo.findData(4e6))
            self.rate_combo.blockSignals(False)
        self._sync_view()

    def _stop_drone_modes(self, leave: bool = True, keep: str = ""):
        if keep not in ("video", "tool"):
            self._fpv_auto_stop()          # auto-scan itself uses the video decoder and the channel scan
        if keep != "rid" and self.engine.drones is not None:
            self.stop_drones(leave=False)
        if keep != "video" and self.engine.video is not None:
            self.stop_video(leave=False)
        if keep != "tool" and keep != "cam" and self.engine.tool is not None:
            self.stop_tool(leave=False)
        if leave:
            self._leave_wide()

    def _stop_other_modes(self, keep: str):
        if self.engine.adsb is not None:
            self.stop_adsb()
        if self.engine.ais is not None:
            self.stop_ais()
        if self.engine.scanner is not None:
            self.stop_scan()
        self._stop_sweeps()
        if keep != "extra":
            self._stop_extra()
        self._stop_drone_modes(leave=False, keep=keep)

    # Remote ID
    def start_drones(self, plan: str = AUTO):
        self._stop_other_modes("rid")
        src = self.engine.source
        if isinstance(src, FileSource):
            rx = RemoteIdReceiver(self.drone_tracker, plan, tunable=False)
        else:
            first = plan if plan in PLANS else AUTO_CYCLE[0][0]
            first = first if first in PLANS else "ble37"
            src = self._ensure_wide(plan_center(first))
            if src is None:
                self.drones_view.set_running(False)
                self.aircraft.set_rid_running(False)
                return
            if isinstance(src, SoapySource):
                self._mode_gains(32, 30, False)
            rx = RemoteIdReceiver(self.drone_tracker, plan)
        if len(rx.missing) == 2:
            self._tell_warn("Remote ID", "The Bluetooth and Wi-Fi receivers aren't installed "
                                          "in this copy of the app.")
            self.drones_view.set_running(False)
            self.aircraft.set_rid_running(False)
            self._leave_wide()
            return
        self.engine.drones = rx
        self.drones_view.set_running(True)
        self.aircraft.set_rid_running(True)
        what = PLANS[plan][0] if plan in PLANS else "Bluetooth and Wi-Fi in turn"
        self.status(f"Remote ID receiver running ({what}). Drones near you show up on the map within seconds "
                    "of being heard.", 10000)

    def stop_drones(self, leave: bool = True):
        self.engine.drones = None
        self._restore_user_gains()
        self.drones_view.set_running(False)
        self.aircraft.set_rid_running(False)
        if leave:
            self._leave_wide()

    def on_drone_plan(self, plan: str):
        rx = self.engine.drones
        if rx is not None and rx.tunable:
            rx.set_plan(plan)

    def on_show_drone(self, drone_id: str):
        self.tabs.setCurrentWidget(self.aircraft)
        self.aircraft.refresh()
        if drone_id:
            self.aircraft.focus_drone(drone_id)

    # FPV video
    def _new_video_decoder(self, src, hz: float):
        from . import fpv
        o = self.fpv_view.current_options()
        dec = fpv.VideoDecoder(src.sample_rate, standard=o["standard"], invert=o["invert"], max_fps=25.0,
                               color=o["color"])
        dec.offset_hz = hz - src.center_freq
        if o["audio"] and hasattr(dec, "audio_subcarrier_hz"):
            dec.audio_subcarrier_hz = o["audio"]
        return dec

    def _swap_video(self, dec):
        e = self.engine

        def swap():
            old, e.video = e.video, dec
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
        e.call(swap)

    def start_video(self, hz: float):
        try:
            importlib.import_module(".fpv", __package__)
        except ImportError as ex:
            QtWidgets.QMessageBox.warning(self, "FPV video", f"The video decoder isn't installed ({ex}).")
            return
        self.tabs.setCurrentWidget(self.fpv_view)
        self._stop_other_modes("video")
        src = self.engine.source
        if isinstance(src, FileSource):
            if abs(hz - src.center_freq) > src.sample_rate / 2 - 4e6 or src.sample_rate < 10e6:
                QtWidgets.QMessageBox.warning(self, "FPV video", "This recording doesn't contain that channel "
                                              "(video needs a 10-20 Msps recording centred on it).")
                self.fpv_view.set_running(None)
                return
        else:
            src = self._ensure_wide(hz)
            if src is None:
                self.fpv_view.set_running(None)
                return
        try:
            dec = self._new_video_decoder(src, hz)
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, "FPV video", f"Couldn't start the video decoder:\n{ex}")
            self.fpv_view.set_running(None)
            self._leave_wide()
            return
        self._swap_video(dec)
        self._video_hz = hz
        from .dronefinder import fpv_channel
        self.fpv_view.set_running(hz, fpv_channel(hz) or "")
        self.status(f"FPV video on {hz / 1e6:.0f} MHz. Turn the gain up in the Controls panel if the picture "
                    "is noisy, down if it tears.", 10000)

    def stop_video(self, leave: bool = True):
        self._swap_video(None)              # the radio thread closes the decoder
        self._video_hz = None
        self.fpv_view.set_running(None)
        if leave:
            self._leave_wide()

    def on_video_options(self):
        if self._video_hz is not None and self.engine.video is not None and self.engine.source is not None:
            try:
                self._swap_video(self._new_video_decoder(self.engine.source, self._video_hz))
            except Exception as ex:
                self.status(f"Video decoder: {ex}")

    def start_fpv_scan(self, channels, then_watch: bool = False):
        if not channels:
            return
        self._stop_other_modes("tool")
        if self.engine.tool is not None:
            self.stop_tool(leave=False)
        src = self.engine.source
        if isinstance(src, FileSource):
            QtWidgets.QMessageBox.information(self, "FPV video", "Close the recording to scan with the HackRF.")
            return
        src = self._ensure_wide(channels[0][1])
        if src is None:
            return
        self._scan_then_watch = then_watch
        self.engine.tool = ChannelPowerScan(channels, bw=8e6)
        self.fpv_view.set_scanning(True)
        self.status(f"Measuring {len(channels)} video channels…")

    def stop_fpv_scan(self):
        if self._fpv_auto is not None:
            self._fpv_auto_stop()
            self._stop_drone_modes()
            return
        if isinstance(self.engine.tool, ChannelPowerScan):
            self.stop_tool()

    # FPV auto-scan: sweep, stop on live video, resume when it ends
    def on_fpv_auto(self, on: bool):
        if not on:
            if self._fpv_auto is not None:
                self._fpv_auto_stop()
                self._stop_drone_modes()
            return
        from .fpvscan import FpvAutoScan
        chans = self.fpv_view.channels()
        if not chans or isinstance(self.engine.source, FileSource):
            if isinstance(self.engine.source, FileSource):
                QtWidgets.QMessageBox.information(self, "FPV video", "Close the recording to scan with the HackRF.")
            self.fpv_view.set_auto_running(False)
            return
        self._fpv_auto = FpvAutoScan(chans, self.fpv_view.cycle_seconds())
        self.fpv_view.reset_hits_counter()
        self._fpv_auto_scan()
        if self._fpv_auto is not None:
            self.status(f"Auto-scan: sweeping {len(chans)} video channels; it stops on any live analog video.",
                        10000)

    def _fpv_auto_scan(self):
        """(Re)start the channel sweep for auto-scan."""
        a = self._fpv_auto
        if a is None:
            return
        if self.engine.video is not None:
            self.stop_video(leave=False)
        chans = a.sweep_channels()
        self.start_fpv_scan(chans, False)
        if not isinstance(self.engine.tool, ChannelPowerScan):     # couldn't start (no radio)
            self._fpv_auto_stop()
            return
        self.fpv_view.set_scanning(False)          # the Scan button stays a plain Scan button
        self.fpv_view.video.set_message("Auto-scan: sweeping for video…")

    def _fpv_auto_stop(self):
        if self._fpv_auto is None:
            return
        self._fpv_auto = None
        self.fpv_view.set_auto_running(False)
        if isinstance(self.engine.tool, ChannelPowerScan):
            self.stop_tool(leave=False)

    def on_fpv_next(self):
        a = self._fpv_auto
        if a is not None and a.state != "scan":
            a.next()
            self._fpv_auto_scan()

    def _tick_fpv_auto(self):
        a = self._fpv_auto
        if a is None:
            return
        e = self.engine
        if e.source is None:                        # radio stopped
            self._fpv_auto_stop()
            return
        if a.state == "scan":
            tool = e.tool
            if not isinstance(tool, ChannelPowerScan):
                self._fpv_auto_scan()
                return
            with tool.lock:
                measured = len(tool.levels)
            cand = a.pick(tool.results(), measured, tool.done)
            if cand is not None:
                self.stop_tool(leave=False)
                a.start_try(cand)
                self.start_video(cand[1])
                self.fpv_view.set_auto_running(True)   # start_video must not look like a manual stop
                if self._video_hz is None:          # the decoder couldn't start
                    self._fpv_auto_stop()
                    return
            elif tool.done:
                self._fpv_auto_scan()               # nothing this sweep: go round again
        else:
            if self._video_hz is None:              # video was stopped
                self._fpv_auto_scan()
                return
            try:                                    # (the radio thread installs the decoder a moment later)
                stats = e.video.stats() if e.video is not None else None
            except Exception:
                stats = None
            if a.on_stats(stats) == "scan":
                self._fpv_auto_scan()
        if self._ticks % 10 == 0 and self._fpv_auto is not None:
            self.fpv_view.show_auto(self._fpv_auto.describe(), self._fpv_auto.hits)

    # signal finder: strength tracker
    def start_track(self, hz: float, bw: float, tone: bool):
        self._fpv_auto_stop()
        self._stop_other_modes("tool")
        if self.engine.tool is not None:
            self.stop_tool(leave=False)
        src = self.engine.source
        if isinstance(src, FileSource):
            QtWidgets.QMessageBox.information(self, "Signal finder", "Close the recording to track with the HackRF.")
            self.finder.set_tracking(False)
            return
        t = PowerTrack(hz, bw, tone)
        src = self._ensure_wide(t.center_for(WIDE_RATE))
        if src is None:
            self.finder.set_tracking(False)
            return
        self.engine.tool = t
        self.finder.set_tracking(True)
        self.status(f"Tracking {hz / 1e6:.3f} MHz: point a directional antenna around and watch the meter.", 10000)

    def stop_track(self):
        if isinstance(self.engine.tool, PowerTrack):
            self.stop_tool()

    def stop_tool(self, leave: bool = True):
        tool, self.engine.tool = self.engine.tool, None
        if isinstance(tool, ChannelPowerScan):
            self.fpv_view.set_scanning(False)
            self.fpv_view.show_scan(tool.results(), tool.progress(), True)
        if isinstance(tool, PowerTrack):
            self.finder.set_tracking(False)
            self.audio.clear()
        if hasattr(self, "camfinder") and tool is not None and type(tool).__name__ == "CameraFinder":
            self.camfinder.attach(None)
        if hasattr(self, "hotspots") and tool is not None and type(tool).__name__ == "HotspotFinder":
            self.hotspots.attach(None)
        if leave:
            self._leave_wide()

    def _tick_drone_modes(self):
        e = self.engine
        if e.hook_error:
            msg, e.hook_error = e.hook_error, None
            self.status(msg, 15000)
            if e.drones is None and self.drones_view.running:
                self.stop_drones()
            if e.video is None and self._video_hz is not None:
                self.stop_video()
        if e.video is not None:
            if self.tabs.currentWidget() is self.fpv_view or self.fpv_view._rec is not None:
                try:
                    frame, stats = e.video.take_frame(), e.video.stats()
                except Exception:
                    frame, stats = None, None
                self.fpv_view.update_video(frame, stats)
        if self._fpv_auto is not None:
            self._tick_fpv_auto()
            tool = e.tool
            if isinstance(tool, ChannelPowerScan) and self._ticks % 5 == 0:
                self.fpv_view.show_scan(tool.results(), tool.progress(), False)
                self.fpv_view.show_auto(self._fpv_auto.describe(), self._fpv_auto.hits)
        tool = e.tool
        if self._fpv_auto is not None:
            pass                                    # auto-scan drives the channel scan itself (above)
        elif isinstance(tool, ChannelPowerScan):
            if self._ticks % 5 == 0 or tool.done:
                self.fpv_view.show_scan(tool.results(), tool.progress(), tool.done)
            if tool.done:
                results = tool.results()
                self.stop_tool(leave=False)
                if self._scan_then_watch and results and results[0][3] >= 8:
                    self.start_video(results[0][1])
                else:
                    self._leave_wide()
        elif isinstance(tool, PowerTrack):
            self.finder.show_track(tool.snapshot())
        if e.drones is not None and self._ticks % 10 == 0:
            self.drones_view.refresh(e.drones.status(), e.drones.take_events())
