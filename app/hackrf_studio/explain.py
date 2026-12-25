"""Little ⓘ marks in the Controls panel. Clicking one opens a short note under that row:
what the setting is, when you'd use it, and what to watch out for. One note is open at a time."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

MARK = "ⓘ"

# attribute name on the main window -> (what it is, when to use it, watch out)
HELP: dict[str, tuple[str, str, str]] = {
    "src_combo": ("The radio HackRF Studio listens with.",
                  "Pick HackRF One normally, or Simulator to try the app with no radio plugged in.",
                  "Other radios cover less, so tabs they can't use are greyed out."),
    "rate_combo": ("How wide a slice of the band you see and capture at once.",
                   "Go wider to watch a whole band; narrower to save processor time on a slow PC.",
                   "8 to 10 Msps suits most things. Very high rates can drop samples on USB 2."),
    "ppm_spin": ("A correction for the radio's clock, which is usually a little off.",
                 "If a station you know shows a bit too low, raise it; too high, lower it.",
                 "Only matters for narrow signals and decoders. Set it once; it's saved."),
    "start_btn": ("Starts and stops the radio.",
                  "Press it to begin receiving on the tuned frequency.",
                  "Updates and firmware writing stop the radio first."),
    "reset_btn": ("Closes and reopens the HackRF with the default gains.",
                  "When anything seems stuck, frozen or silent.",
                  "It puts LNA 16, VGA 20 and the amp off back."),
    "open_btn": ("Plays back a recording you made, as if it were live.",
                 "To look at a signal again, or run it through a decoder.",
                 "The radio stops while a recording plays."),
    "snap_btn": ("Moves onto the exact centre of the nearest signal. Shortcut S.",
                 "After clicking near a signal on the waterfall.",
                 "It skips frequencies you've locked out."),
    "mystery_btn": ("Goes to the strongest signal on screen and says what it probably is. Shortcut I.",
                    "When you wonder what's around. Press it again for the next strongest.",
                    "It's a guess from the shape of the signal. Lock out a station (L) to have it skipped."),
    "strong_btn": ("Jumps to the strongest signal on screen. Shortcut J.",
                   "To find what's active fast. Press again for the next strongest.",
                   "A strong steady carrier can win every time: lock it out with L."),
    "lockout_btn": ("Tells Snap and Jump to skip the tuned frequency. Shortcut L.",
                    "For birdies, noise and stations you don't care about.",
                    "See or remove lockouts with the button beside it."),
    "step_combo": ("How far the arrow keys and mouse wheel move the frequency.",
                   "Match it to the band: 12.5 kHz for two-way radio, 100 kHz for FM broadcast.",
                   ""),
    "lna": ("The first gain stage inside the HackRF (0 to 40 dB).",
            "Raise it for weak signals; it adds the least noise of the gains.",
            "Too high near strong stations causes OVERLOAD and fake signals."),
    "vga": ("The second gain stage, after the mixer (0 to 62 dB).",
            "Fine tuning once LNA is set; raise it if everything looks faint.",
            "Raising it adds noise as well as signal."),
    "amp": ("An extra +14 dB amplifier right at the antenna input.",
            "Weak or far-away signals, or a small antenna.",
            "Turn it off near strong transmitters (FM, TV, cell towers). Too much signal "
            "overloads the HackRF and a very strong one nearby can damage its input (max about -5 dBm)."),
    "auto_gain": ("Watches for OVERLOAD (clipping) and turns the gain down for you.",
                  "Leave it on, especially with the amp on or near busy bands. It saves "
                  "the input and stops fake signals from overload.",
                  "It only lowers gain, never raises it. Turn it off only to set the gain by hand."),
    "mode_combo": ("How the audio is taken out of the signal.",
                   "WFM for broadcast radio, NFM for two-way radio and ham, AM for airband and shortwave.",
                   "The wrong mode sounds like noise or distortion."),
    "bw_combo": ("How wide a filter is put around the tuned signal.",
                 "Wider for broadcast FM, narrower to cut out a neighbouring channel.",
                 "Too narrow cuts off the audio; too wide lets in noise."),
    "vol": ("Speaker volume.", "", ""),
    "sq": ("Mutes the audio when nothing is being sent.",
           "Raise it until the hiss stops between transmissions.",
           "Too high and quiet stations get cut off. Far left is off."),
    "meter": ("How strong the tuned signal is.",
              "Use it to aim an antenna or compare antennas.", ""),
    "fmt_combo": ("The file format for IQ recordings.",
                  "8-bit is half the size and matches the HackRF; 32-bit float suits other tools.",
                  "IQ files are big: about 20 MB a second at 10 Msps in 8-bit."),
    "rec_iq_btn": ("Records the raw radio signal (IQ), the whole slice you see.",
                   "To decode or look at something again later, or share it.",
                   "Fills the disk fast at high sample rates."),
    "rec_wav_btn": ("Records just the audio you hear, as a WAV file.",
                    "To keep a conversation or broadcast.", ""),
    "speed_combo": ("Playback speed of a recording.",
                    "Speed up to skim a long recording.",
                    "Audio is only right at 1×."),
    "fft_combo": ("How finely the spectrum and waterfall split the band.",
                  "Bigger shows narrow signals more sharply.",
                  "Bigger costs more processor (the GPU edition can go higher)."),
    "avg_slider": ("How fast the spectrum line reacts.",
                   "Lower to smooth out a jumpy line and see weak steady signals.", ""),
    "lo_slider": ("The level drawn as the darkest colour.",
                  "Raise it to hide the noise floor; lower it to see faint signals.",
                  "The Auto button next to the colours sets Floor and Ceiling for you."),
    "hi_slider": ("The level drawn as the brightest colour.",
                  "Lower it if strong signals are washed out; raise it if all looks bright.", ""),
}


def text_for(what: str, when: str, watch: str) -> str:
    parts = [f"<b>What it is:</b> {what}"]
    if when:
        parts.append(f"<b>When to use it:</b> {when}")
    if watch:
        parts.append(f"<b>Watch out:</b> {watch}")
    return "<br>".join(parts)


class _Notes(QtCore.QObject):
    """Keeps one note open at a time."""
    def __init__(self, parent):
        super().__init__(parent)
        self.pairs: list[tuple[QtWidgets.QToolButton, QtWidgets.QLabel]] = []

    def toggle(self, btn, lbl, on):
        for b, l in self.pairs:
            if b is not btn and b.isChecked():
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
                l.hide()
        lbl.setVisible(on)


def _find_row(form: QtWidgets.QFormLayout, w: QtWidgets.QWidget):
    """The form row holding w (directly or inside a row's layout), and that row's layout if any."""
    row, _ = form.getWidgetPosition(w)
    if row >= 0:
        return row, None
    for r in range(form.rowCount()):
        for role in (QtWidgets.QFormLayout.FieldRole, QtWidgets.QFormLayout.SpanningRole):
            it = form.itemAt(r, role)
            lay = it.layout() if it else None
            if lay is not None and lay.indexOf(w) >= 0:
                return r, lay
    return -1, None


def add_marks(window, panel: QtWidgets.QWidget, helps: dict | None = None) -> list:
    """Put a ⓘ after each control named in HELP; returns the (button, note) pairs made."""
    helps = HELP if helps is None else helps
    notes = _Notes(panel)
    for name, (what, when, watch) in helps.items():
        obj = getattr(window, name, None)
        w = obj[0] if isinstance(obj, tuple) else obj           # sliders are (widget, slider, step)
        if not isinstance(w, QtWidgets.QWidget):
            continue
        form = w.parentWidget().layout() if w.parentWidget() else None
        if not isinstance(form, QtWidgets.QFormLayout):
            continue
        row, lay = _find_row(form, w)
        if row < 0:
            continue
        btn = QtWidgets.QToolButton()
        btn.setText(MARK)
        btn.setObjectName("explain")
        btn.setCheckable(True)
        btn.setAutoRaise(True)
        btn.setCursor(QtCore.Qt.PointingHandCursor)
        btn.setToolTip("What is this? Click for a short explanation.")
        btn.setStyleSheet("QToolButton#explain{color:#8a96a8;border:none;padding:0 2px;}"
                          "QToolButton#explain:checked{color:#4aa3ff;}")
        lbl = QtWidgets.QLabel(text_for(what, when, watch))
        lbl.setObjectName("explainNote")
        lbl.setWordWrap(True)
        lbl.setTextFormat(QtCore.Qt.RichText)
        lbl.setStyleSheet("QLabel#explainNote{color:#b8c2d0;background:rgba(74,163,255,0.08);"
                          "border-left:2px solid #4aa3ff;padding:4px 6px;}")
        lbl.hide()
        if lay is not None:                                     # a row of buttons: mark after this one
            lay.insertWidget(lay.indexOf(w) + 1, btn)
        else:
            holder = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(holder)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(2)
            form.replaceWidget(w, holder)
            h.addWidget(w, 1)
            h.addWidget(btn)
        form.insertRow(row + 1, lbl)
        btn.toggled.connect(lambda on, b=btn, l=lbl: notes.toggle(b, l, on))
        notes.pairs.append((btn, lbl))
    panel._explain = notes
    return notes.pairs
