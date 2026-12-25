"""Who gets the HackRF: band survey, signal and remote finders, and transmit.

Part of the main window (app.MainWindow); `self` is the window.
"""
from __future__ import annotations

import os
import numpy as np
from PySide6 import QtCore, QtGui
from .catalog import find_nearest
from .presets_view import Preset
from .sources import (FileSource)
from .survey import guess_listen


class SweepsMixin:
    # ---- band survey -----------------------------------------------------------------
    def on_survey_range(self, lo: float, hi: float):
        self.survey.set_range(int(lo // 1e6), int(-(-hi // 1e6)))
        self.tabs.setCurrentWidget(self.survey)
        self.status("Press ▶ Start survey to sweep this range (the radio view pauses while it runs).")

    def _save_radio_picture(self, t: float, kind: str, kw: dict):
        """Keep a finished slow-scan TV or weather fax picture in the recordings folder."""
        from .decoders import sstv, wefax
        name = wefax.file_name(t) if kind == "FAX" else sstv.file_name(kw["name"], t)
        path = os.path.join(self.dir_edit.text(), name)
        px = np.ascontiguousarray(kw["picture"])
        fmt = QtGui.QImage.Format_Grayscale8 if px.ndim == 2 else QtGui.QImage.Format_RGB888
        try:
            os.makedirs(self.dir_edit.text(), exist_ok=True)
            ok = QtGui.QImage(px.data, px.shape[1], px.shape[0], px.strides[0], fmt).save(path)
        except OSError:
            ok = False
        if ok:
            self.decoders.picture.saved = path
            self.decoders.picture.open_btn.setEnabled(True)
        self.status(f"Picture saved: {path}" if ok else f"Couldn't save the picture to {path}", 10000)

    def _set_transmit_practice(self):
        """Only a HackRF One sends; with any other source the Transmit tab just practices."""
        self.transmit.stop()
        self.transmit.practice = self.src_combo.currentData() != "hackrf"

    def on_transmit_needs_device(self):
        if self.transmit.practice:
            return
        self._stop_sweeps(keep=self.transmit)
        self.stop_flowgraph()
        if getattr(self, "tv", None) is not None:
            self.tv.stop()
        self._receive_after_tx = self.start_btn.isChecked()
        self.start_btn.setChecked(False)

    def _on_transmit_state(self, sending: bool):
        self.tx_sign.setText(self.transmit.on_air_text())
        self.tx_sign.setVisible(sending)
        if not sending and getattr(self, "_receive_after_tx", False):
            self._receive_after_tx = False
            if not self._updating:
                QtCore.QTimer.singleShot(300, lambda: self.start_btn.setChecked(True))

    def _stop_transmit(self):
        """Something else needs the HackRF, or the app is closing."""
        self._receive_after_tx = False
        if getattr(self, "transmit", None) is not None:
            self.transmit.stop()

    def _stop_sweeps(self, keep=None):
        """Free the HackRF for `keep`: only one program can use it, so sweeps and sending stop."""
        if keep is None or keep is not getattr(self, "transmit", None):
            self._stop_transmit()
        for page in (self.survey, self.finder, getattr(self, "remote_finder", None)):
            if page is not None and page is not keep and page.is_running():
                page.stop()

    def _hand_radio_to(self, page):
        page.simulate = self.src_combo.currentIndex() == 1
        self._stop_sweeps(keep=page)
        if self.engine.source is not None and not isinstance(self.engine.source, FileSource):
            self.start_btn.setChecked(False)

    def on_survey_needs_device(self):
        self._hand_radio_to(self.survey)

    def on_finder_needs_device(self):
        self._hand_radio_to(self.finder)

    def on_remote_finder_needs_device(self):
        self._hand_radio_to(self.remote_finder)

    def name_remote(self, hz: float):
        """Remote finder: listen there with the sensor receiver, which names the type of remote."""
        band = self.sensors.band
        i = min(range(band.count()), key=lambda k: abs((band.itemData(k) or 0) - hz))
        if abs((band.itemData(i) or 0) - hz) > 200e3:
            i = band.findData(None)
            self.sensors.custom_mhz.setValue(hz / 1e6)
        band.setCurrentIndex(i)
        self._show(self.sensors.rem_table)
        self.start_sensors(float(self.sensors.selected_frequency()))
        self.status("Press the remote again: its type shows up in the Remotes list.", 10000)

    def on_survey_tune(self, hz: float):
        near = find_nearest(self.presets.all_presets(), hz, 150e3)
        if near is None:
            f, mode = guess_listen(hz)
            p = Preset(f, mode, f"{f / 1e6:.4f} MHz")
        else:
            p = near
        self.tabs.setCurrentWidget(self.view)
        self.on_preset(p)
        if self.engine.source is None:
            self.start_btn.setChecked(True)
