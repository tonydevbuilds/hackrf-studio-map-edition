"""Styles (the Style menu): where the panels sit and how the controls are drawn.

A style is separate from the skin (colours) and the text (font and size): every
style is drawn in the current skin's colours, so any skin works with any style.

Each style sets
  * the layout: which side the Controls and Frequencies panels dock on, where the
    tabs are, how big the frequency readout is;
  * the decoration, as a Qt stylesheet made from the skin's colours: frames,
    buttons, sliders, tabs, group headings;
  * a suggested font, used when Text is set to "Match the style".
"""
from __future__ import annotations

from dataclasses import dataclass

from .skins import Skin


@dataclass(frozen=True)
class Style:
    key: str
    name: str
    blurb: str
    controls: str = "left"          # "left" / "right"
    freqs: str = "right"            # "left" / "right" / "tabbed" (shares the Controls panel)
    tabs: str = "north"             # "north" / "south" / "west"
    readout_pt: int = 5             # extra points on the frequency readout
    font: str = ""                  # suggested font family ("" = system default)
    font_delta: int = 0             # suggested size change, in points
    front: str = ""                 # vintage front panel finish: "chrome" / "aluminum" / "walnut"


STYLES = [
    Style("standard", "Standard", "The usual layout: controls on the left, frequency list on the right."),
    Style("professional", "Professional",
          "Clean and quiet, like a lab instrument's software: flat panels, thin dividers, small caps section "
          "headings, underlined tabs and one accent colour for what's selected or running.",
          controls="left", freqs="right", tabs="north", readout_pt=8, font="Segoe UI"),
    Style("dispatch", "Dispatch console",
          "Like a dispatcher's console: the channel list on the left, big console buttons, the radio's "
          "controls on the right and the tabs down the side.",
          controls="right", freqs="left", tabs="west", readout_pt=12, font="Segoe UI", font_delta=1),
    Style("military", "Military", "Square framed panels, heavy borders and stencilled headings, like field "
          "equipment. Tabs along the bottom.",
          controls="left", freqs="right", tabs="south", readout_pt=9, font="Bahnschrift Condensed", font_delta=1),
    Style("hacker", "Hacker", "Terminal look: monospace everywhere, thin dashed frames, square corners, and the "
          "frequency list tucked behind the controls so the waterfall gets the room.",
          controls="left", freqs="tabbed", tabs="north", readout_pt=7, font="Consolas"),
    Style("steampunk", "Steampunk", "Brass and riveted bezels, rounded gauges and a serif typeface.",
          controls="left", freqs="right", tabs="north", readout_pt=10, font="Georgia", font_delta=1),
    Style("analog", "Analog", "Old receiver front panel: bevelled sections, round knob sliders, a big dial "
          "readout and the tabs along the bottom like band switches.",
          controls="right", freqs="left", tabs="south", readout_pt=14, font="Arial", font_delta=1),
    Style("vintage_chrome", "Vintage chrome ('70s)",
          "A '70s receiver: black faceplate with chrome trim, piano-key push buttons, a backlit amber tuning "
          "dial and needle swing meters.",
          controls="left", freqs="right", tabs="south", readout_pt=10, font="Arial", front="chrome"),
    Style("vintage_aluminum", "Vintage brushed aluminum ('80s)",
          "An '80s silver-face receiver: brushed aluminum panels, blue-lit meters and dial, black push keys.",
          controls="left", freqs="right", tabs="south", readout_pt=10, font="Arial", front="aluminum"),
    Style("vintage_walnut", "Vintage walnut ('70s hi-fi)",
          "Silver and walnut: wood side cheeks, a warm cream dial and meters, chrome keys.",
          controls="right", freqs="left", tabs="south", readout_pt=10, font="Georgia", front="walnut"),
    Style("starship", "Starship bridge console",
          "A sci-fi bridge console: black glass, rounded colour-coded light bars for every button and tab, "
          "pill-shaped panel headers and big tracked-out lettering. Best with the Starship skin.",
          controls="left", freqs="right", tabs="west", readout_pt=12, font="Bahnschrift Condensed"),
]
BY_KEY = {s.key: s for s in STYLES}
DEFAULT = "professional"   # the app always starts in this style


def get(key: str | None) -> Style:
    return BY_KEY.get(key or DEFAULT, BY_KEY[DEFAULT])


# --------------------------------------------------------------------------
# colour helpers
# --------------------------------------------------------------------------
def _rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _mix(a: str, b: str, t: float) -> str:
    """t=0 -> a, t=1 -> b."""
    ra, rb = _rgb(a), _rgb(b)
    return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * t)) for x, y in zip(ra, rb))


def _light(skin: Skin) -> bool:
    r, g, b = _rgb(skin.window)
    return 0.299 * r + 0.587 * g + 0.114 * b > 140


# --------------------------------------------------------------------------
# stylesheets
# --------------------------------------------------------------------------
def stylesheet(style: Style, skin: Skin) -> str:
    fn = _QSS.get(style.key)
    return fn(skin) if fn else ""


def _dispatch(s: Skin) -> str:
    edge = _mix(s.window, s.text, 0.25)
    btn = _mix(s.window, s.accent, 0.18)
    btn_hi = _mix(s.window, s.accent, 0.35)
    return f"""
QPushButton, QToolButton {{ background: {btn}; border: 1px solid {edge}; border-radius: 6px;
    padding: 7px 12px; font-weight: bold; min-height: 22px; }}
QPushButton:hover, QToolButton:hover {{ background: {btn_hi}; }}
QPushButton:checked, QPushButton:pressed {{ background: {s.accent}; color: {s.accent_text}; border-color: {s.accent}; }}
QGroupBox {{ border: 1px solid {edge}; border-radius: 8px; margin-top: 14px; padding-top: 6px;
    background: {_mix(s.window, s.base, 0.4)}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 1px 8px; background: {s.accent};
    color: {s.accent_text}; border-radius: 4px; font-weight: bold; }}
QTabBar::tab {{ background: {btn}; border: 1px solid {edge}; border-radius: 6px; padding: 9px 10px;
    margin: 2px; min-width: 24px; font-weight: bold; }}
QTabBar::tab:selected {{ background: {s.accent}; color: {s.accent_text}; }}
QDockWidget::title {{ background: {_mix(s.window, s.accent, 0.3)}; padding: 6px; font-weight: bold; }}
QTreeView::item, QListView::item {{ padding: 3px; }}
QHeaderView::section {{ background: {btn}; padding: 4px; border: 0; font-weight: bold; }}
"""


def _military(s: Skin) -> str:
    edge = _mix(s.window, s.text, 0.45)
    plate = _mix(s.window, s.base, 0.5)
    return f"""
QWidget {{ letter-spacing: 0.5px; }}
QGroupBox {{ border: 2px solid {edge}; border-radius: 0; margin-top: 16px; padding-top: 6px; background: {plate}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding: 1px 10px; background: {edge};
    color: {s.window}; font-weight: bold; }}
QPushButton, QToolButton {{ background: {_mix(s.window, s.text, 0.12)}; border: 2px solid {edge}; border-radius: 0;
    padding: 5px 10px; font-weight: bold; }}
QPushButton:checked, QPushButton:pressed {{ background: {s.accent}; color: {s.accent_text}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ border: 2px solid {edge}; border-radius: 0; padding: 2px 4px;
    background: {s.base}; }}
QTabBar::tab {{ background: {plate}; border: 2px solid {edge}; border-radius: 0; padding: 6px 14px;
    margin-right: -2px; font-weight: bold; }}
QTabBar::tab:selected {{ background: {edge}; color: {s.window}; }}
QDockWidget::title {{ background: {edge}; color: {s.window}; padding: 5px; font-weight: bold; }}
QHeaderView::section {{ background: {edge}; color: {s.window}; border: 0; padding: 3px; font-weight: bold; }}
QSlider::groove:horizontal {{ height: 8px; background: {s.base}; border: 2px solid {edge}; }}
QSlider::handle:horizontal {{ width: 12px; margin: -6px 0; background: {s.accent}; border: 2px solid {edge}; }}
QProgressBar {{ border: 2px solid {edge}; border-radius: 0; text-align: center; }}
QProgressBar::chunk {{ background: {s.accent}; }}
"""


def _hacker(s: Skin) -> str:
    edge = s.trace
    dim = _mix(s.base, s.trace, 0.35)
    return f"""
QMainWindow, QDockWidget > QWidget, QScrollArea, QTabWidget::pane {{ background: {s.base}; }}
QGroupBox {{ border: 1px dashed {dim}; border-radius: 0; margin-top: 14px; padding-top: 4px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 6px; padding: 0 4px; color: {edge}; }}
QGroupBox::title:before {{ content: "> "; }}
QPushButton, QToolButton {{ background: transparent; color: {edge}; border: 1px solid {edge}; border-radius: 0;
    padding: 3px 8px; }}
QPushButton:hover {{ background: {_mix(s.base, edge, 0.15)}; }}
QPushButton:checked, QPushButton:pressed {{ background: {edge}; color: {s.base}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTreeView, QTableView, QListView, QTextEdit, QPlainTextEdit {{
    background: {s.base}; border: 1px solid {dim}; border-radius: 0; selection-background-color: {edge};
    selection-color: {s.base}; }}
QTabBar::tab {{ background: {s.base}; color: {dim}; border: 0; border-bottom: 2px solid transparent;
    padding: 5px 10px; }}
QTabBar::tab:selected {{ color: {edge}; border-bottom: 2px solid {edge}; }}
QDockWidget::title {{ background: {s.base}; color: {edge}; padding: 3px; border-bottom: 1px dashed {dim}; }}
QHeaderView::section {{ background: {s.base}; color: {edge}; border: 0; border-bottom: 1px dashed {dim}; }}
QSlider::groove:horizontal {{ height: 2px; background: {dim}; }}
QSlider::handle:horizontal {{ width: 8px; margin: -6px 0; background: {edge}; }}
QMenuBar, QMenu, QStatusBar {{ background: {s.base}; color: {edge}; }}
QMenu::item:selected, QMenuBar::item:selected {{ background: {edge}; color: {s.base}; }}
QScrollBar:vertical {{ width: 8px; background: {s.base}; }}
QScrollBar::handle:vertical {{ background: {dim}; min-height: 20px; }}
"""


def _steampunk(s: Skin) -> str:
    brass = "#b5893b" if not _light(s) else "#9a6f22"
    brass_hi = "#e3c27a"
    brass_lo = "#6e4c17"
    wood = _mix(s.window, "#3b2412", 0.55)
    return f"""
QMainWindow, QDockWidget > QWidget {{ background: {wood}; }}
QGroupBox {{ border: 3px solid {brass}; border-radius: 12px; margin-top: 18px; padding-top: 8px;
    background: qradialgradient(cx:0.5, cy:0.3, radius:1.0, fx:0.5, fy:0.2,
        stop:0 {_mix(s.window, brass_hi, 0.10)}, stop:1 {_mix(s.window, brass_lo, 0.25)}); }}
QGroupBox::title {{ subcontrol-origin: margin; left: 14px; padding: 1px 10px; border-radius: 8px;
    color: #2a1a06; background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {brass_hi}, stop:1 {brass}); }}
QPushButton, QToolButton {{ border: 2px solid {brass_lo}; border-radius: 11px; padding: 5px 12px; color: #2a1a06;
    font-weight: bold;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {brass_hi}, stop:0.5 {brass}, stop:1 {brass_lo}); }}
QPushButton:checked, QPushButton:pressed {{ color: {brass_hi};
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {brass_lo}, stop:1 {brass}); }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ border: 2px solid {brass}; border-radius: 8px; padding: 2px 6px; }}
QTabBar::tab {{ border: 2px solid {brass_lo}; border-bottom: 0; border-top-left-radius: 10px;
    border-top-right-radius: 10px; padding: 6px 14px; color: #2a1a06;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {brass_hi}, stop:1 {brass}); }}
QTabBar::tab:!selected {{ background: {brass_lo}; color: {brass_hi}; }}
QTabWidget::pane {{ border: 3px solid {brass}; border-radius: 6px; }}
QDockWidget::title {{ padding: 6px; color: #2a1a06;
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {brass_hi}, stop:1 {brass}); }}
QHeaderView::section {{ background: {brass}; color: #2a1a06; border: 1px solid {brass_lo}; padding: 3px; }}
QSlider::groove:horizontal {{ height: 6px; border-radius: 3px; background: {brass_lo}; }}
QSlider::handle:horizontal {{ width: 18px; height: 18px; margin: -7px 0; border-radius: 9px;
    border: 2px solid {brass_lo};
    background: qradialgradient(cx:0.35, cy:0.35, radius:0.8, stop:0 {brass_hi}, stop:1 {brass}); }}
QProgressBar {{ border: 2px solid {brass}; border-radius: 7px; text-align: center; }}
QProgressBar::chunk {{ border-radius: 5px; background: {s.accent}; }}
"""


def _analog(s: Skin) -> str:
    hi = _mix(s.window, "#ffffff", 0.18)
    lo = _mix(s.window, "#000000", 0.45)
    face = _mix(s.window, s.base, 0.3)
    return f"""
QGroupBox {{ border: 2px solid; border-color: {hi} {lo} {lo} {hi}; border-radius: 4px; margin-top: 16px;
    padding-top: 6px; background: {face}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 6px; color: {s.trace}; font-weight: bold; }}
QPushButton, QToolButton {{ border: 2px solid; border-color: {hi} {lo} {lo} {hi}; border-radius: 3px;
    padding: 5px 10px; background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {hi}, stop:1 {s.window}); }}
QPushButton:checked, QPushButton:pressed {{ border-color: {lo} {hi} {hi} {lo}; background: {lo}; color: {s.trace}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ border: 2px solid; border-color: {lo} {hi} {hi} {lo};
    border-radius: 2px; padding: 2px 4px; background: {s.base}; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {lo}; }}
QSlider::handle:horizontal {{ width: 24px; height: 24px; margin: -10px 0; border-radius: 12px;
    border: 2px solid {lo};
    background: qconicalgradient(cx:0.5, cy:0.5, angle:90, stop:0 {hi}, stop:0.25 {s.window}, stop:0.5 {lo},
        stop:0.75 {s.window}, stop:1 {hi}); }}
QSlider {{ min-height: 28px; }}
QTabBar::tab {{ border: 2px solid; border-color: {hi} {lo} {lo} {hi}; border-radius: 3px; padding: 6px 12px;
    margin: 2px; background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {hi}, stop:1 {s.window}); }}
QTabBar::tab:selected {{ border-color: {lo} {hi} {hi} {lo}; background: {lo}; color: {s.trace}; }}
QDockWidget::title {{ padding: 5px; background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {hi}, stop:1 {lo}); }}
QProgressBar {{ border: 2px solid; border-color: {lo} {hi} {hi} {lo}; border-radius: 2px; background: {s.base};
    text-align: center; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2e7d32, stop:0.7 #f9a825,
    stop:1 #c62828); }}
"""


_CHROME = ("qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #fbfbfb, stop:0.2 #a9a9a9, stop:0.42 #ffffff, "
           "stop:0.6 #6a6a6a, stop:0.85 #dedede, stop:1 #8a8a8a)")
_CHROME_IN = ("qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #6a6a6a, stop:0.3 #bdbdbd, stop:0.7 #8d8d8d, "
              "stop:1 #d6d6d6)")


def _brushed_qss(base: str) -> str:
    stops = []
    for i in range(24):
        d = ((i * 7919) % 17) - 8
        r, g, b = (max(0, min(255, x + d)) for x in _rgb(base))
        stops.append(f"stop:{i / 23:.3f} #{r:02x}{g:02x}{b:02x}")
    return "qlineargradient(x1:0, y1:0, x2:0, y2:1, " + ", ".join(stops) + ")"


def _piano(key_bg: str, key_fg: str, pressed_bg: str, lamp: str, border: str) -> str:
    return f"""
QPushButton#pianoKey {{ background: {key_bg}; color: {key_fg}; border: 1px solid {border}; border-radius: 2px;
    border-bottom: 5px solid {border}; padding: 6px 8px 3px 8px; font-weight: bold; letter-spacing: 1px; }}
QPushButton#pianoKey:checked {{ background: {pressed_bg}; border-bottom: 5px solid {lamp}; padding-top: 9px;
    padding-bottom: 0px; }}
QPushButton#pianoKey:pressed {{ background: {pressed_bg}; padding-top: 9px; padding-bottom: 0px; }}
"""


def _vintage_chrome(s: Skin) -> str:
    plate = "#151515"
    return f"""
QMainWindow, QDockWidget > QWidget, QScrollArea > QWidget > QWidget {{ background: {plate}; }}
QDockWidget::title {{ background: {_CHROME}; color: #111; padding: 4px; font-weight: bold; }}
QGroupBox {{ border: 2px solid #9a9a9a; border-radius: 6px; margin-top: 16px; padding-top: 6px; background: #1d1d1d; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 1px 8px; color: #111; border-radius: 3px;
    background: {_CHROME}; font-weight: bold; }}
QGroupBox, QLabel, QCheckBox, QRadioButton {{ color: #e8e8e8; }}
QPushButton, QToolButton {{ background: {_CHROME}; color: #111; border: 1px solid #3a3a3a; border-radius: 3px;
    padding: 5px 10px; font-weight: bold; }}
QPushButton:checked, QPushButton:pressed {{ background: {_CHROME_IN}; border-bottom: 3px solid #ffb347; }}
QSlider::groove:horizontal {{ height: 5px; background: #050505; border: 1px solid #555; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 22px; height: 22px; margin: -9px 0; border-radius: 11px; border: 1px solid #333;
    background: qconicalgradient(cx:0.5, cy:0.5, angle:30, stop:0 #ffffff, stop:0.25 #8a8a8a, stop:0.5 #f0f0f0,
        stop:0.75 #7a7a7a, stop:1 #ffffff); }}
QTabBar::tab {{ background: {_CHROME}; color: #111; border: 1px solid #333; border-radius: 2px; padding: 6px 12px;
    margin: 2px; font-weight: bold; }}
QTabBar::tab:selected {{ background: {_CHROME_IN}; border-bottom: 3px solid #ffb347; }}
QProgressBar {{ border: 2px solid #9a9a9a; border-radius: 3px; background: #050505; text-align: center; color: #ffd27a; }}
QProgressBar::chunk {{ background: #ffb347; }}
""" + _piano(_CHROME, "#111", _CHROME_IN, "#ffb347", "#2b2b2b")


def _vintage_aluminum(s: Skin) -> str:
    al = _brushed_qss("#c4c7cb")
    al_dark = _brushed_qss("#a9adb2")
    return f"""
QMainWindow, QDockWidget > QWidget, QScrollArea > QWidget > QWidget {{ background: {al}; }}
QDockWidget::title {{ background: {al_dark}; color: #111; padding: 4px; font-weight: bold; }}
QGroupBox {{ border: 1px solid #7d8187; border-radius: 3px; margin-top: 16px; padding-top: 6px; background: {al}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 6px; color: #111; font-weight: bold;
    letter-spacing: 1px; }}
QGroupBox, QLabel, QCheckBox, QRadioButton {{ color: #141414; }}
QPushButton, QToolButton {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3a3a3a, stop:1 #101010);
    color: #e6e6e6; border: 1px solid #000; border-radius: 2px; padding: 5px 10px; font-weight: bold; }}
QPushButton:checked, QPushButton:pressed {{ background: #000; border-bottom: 3px solid #3aa0ff; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: #0b1622; color: #9fd4ff; border: 1px solid #5c6066;
    border-radius: 2px; padding: 2px 4px; }}
QSlider::groove:horizontal {{ height: 4px; background: #5c6066; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 24px; margin: -10px 0; border-radius: 2px; border: 1px solid #222;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #f2f2f2, stop:0.5 #9ea2a7, stop:1 #e0e0e0); }}
QTabBar::tab {{ background: {al_dark}; color: #111; border: 1px solid #7d8187; padding: 6px 12px; margin: 1px;
    font-weight: bold; }}
QTabBar::tab:selected {{ background: #101010; color: #9fd4ff; }}
QProgressBar {{ border: 1px solid #5c6066; background: #06121f; color: #9fd4ff; text-align: center; }}
QProgressBar::chunk {{ background: #3aa0ff; }}
""" + _piano("qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3c3c3c, stop:1 #0d0d0d)", "#e8e8e8", "#000000",
             "#3aa0ff", "#000000")


def _vintage_walnut(s: Skin) -> str:
    wood = ("qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #5a3215, stop:0.15 #6b3d1a, stop:0.3 #4b2810, "
            "stop:0.45 #734420, stop:0.6 #5a3215, stop:0.75 #6b3d1a, stop:0.9 #4b2810, stop:1 #734420)")
    al = _brushed_qss("#d6cfc2")
    return f"""
QMainWindow {{ background: {wood}; }}
QDockWidget > QWidget, QScrollArea > QWidget > QWidget {{ background: {al}; }}
QDockWidget::title {{ background: {wood}; color: #f6ead0; padding: 5px; font-weight: bold; }}
QGroupBox {{ border: 1px solid #8b7a5e; border-radius: 4px; margin-top: 16px; padding-top: 6px; background: {al}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 6px; color: #3b2410; font-weight: bold; }}
QGroupBox, QLabel, QCheckBox, QRadioButton {{ color: #2b1a0c; }}
QPushButton, QToolButton {{ background: {_CHROME}; color: #111; border: 1px solid #4b3a22; border-radius: 3px;
    padding: 5px 10px; font-weight: bold; }}
QPushButton:checked, QPushButton:pressed {{ background: {_CHROME_IN}; border-bottom: 3px solid #ffd88a; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: #1a120a; color: #ffe2a8; border: 1px solid #8b7a5e;
    border-radius: 2px; padding: 2px 4px; }}
QSlider::groove:horizontal {{ height: 5px; background: #3b2410; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 22px; height: 22px; margin: -9px 0; border-radius: 11px; border: 1px solid #333;
    background: qconicalgradient(cx:0.5, cy:0.5, angle:30, stop:0 #ffffff, stop:0.25 #8a8a8a, stop:0.5 #f0f0f0,
        stop:0.75 #7a7a7a, stop:1 #ffffff); }}
QTabBar::tab {{ background: {wood}; color: #f6ead0; border: 1px solid #2b1a0c; padding: 6px 12px; margin: 1px; }}
QTabBar::tab:selected {{ background: {_CHROME}; color: #111; font-weight: bold; }}
QProgressBar {{ border: 1px solid #8b7a5e; background: #1a120a; color: #ffe2a8; text-align: center; }}
QProgressBar::chunk {{ background: #ffb347; }}
""" + _piano(_CHROME, "#111", _CHROME_IN, "#ffd88a", "#4b3a22")


def _starship(s: Skin) -> str:
    # colour-coded bars; the palette is fixed so the console reads the same with any skin
    o, lav, sky, peach, rose, gold = "#ff9c3a", "#c9a0dc", "#99ccff", "#ffcc99", "#cc6699", "#ffcc33"
    return f"""
QMainWindow, QDockWidget > QWidget, QScrollArea > QWidget > QWidget, QTabWidget::pane {{ background: #000000; }}
QDockWidget::title {{ background: {o}; color: #000; padding: 5px 16px; border-top-left-radius: 16px;
    border-bottom-left-radius: 16px; font-weight: bold; text-transform: uppercase; }}
QGroupBox {{ border: 0; border-left: 14px solid {lav}; border-top-left-radius: 14px; border-bottom-left-radius: 14px;
    margin-top: 20px; padding: 8px 4px 4px 8px; background: #000; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0px; padding: 2px 14px; color: #000; background: {lav};
    border-top-right-radius: 10px; border-bottom-right-radius: 10px; font-weight: bold; }}
QGroupBox, QLabel, QCheckBox, QRadioButton {{ color: {peach}; }}
QPushButton, QToolButton {{ background: {sky}; color: #000; border: 0; border-radius: 13px; padding: 6px 12px;
    font-weight: bold; min-height: 14px; }}
QPushButton:hover {{ background: {peach}; }}
QPushButton:checked, QPushButton:pressed {{ background: {o}; }}
QPushButton:disabled {{ background: #333; color: #777; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: #000; color: {o}; border: 2px solid {rose};
    border-radius: 10px; padding: 2px 8px; }}
QComboBox::drop-down {{ border: 0; width: 18px; }}
QTreeView, QTableView, QListView, QTextEdit, QPlainTextEdit {{ background: #000; color: {peach}; border: 0;
    border-left: 8px solid {rose}; selection-background-color: {o}; selection-color: #000; }}
QHeaderView::section {{ background: {lav}; color: #000; border: 0; border-right: 3px solid #000; padding: 3px 8px;
    font-weight: bold; }}
QTabBar::tab {{ background: {lav}; color: #000; border: 0; padding: 8px 14px; margin: 3px; border-radius: 14px;
    font-weight: bold; }}
QTabBar::tab:first, QTabBar::tab:last {{ background: {sky}; }}
QTabBar::tab:selected {{ background: {o}; }}
QTabBar::tab:hover {{ background: {peach}; }}
QSlider::groove:horizontal {{ height: 6px; border-radius: 3px; background: #331a00; }}
QSlider::sub-page:horizontal {{ border-radius: 3px; background: {o}; }}
QSlider::handle:horizontal {{ width: 26px; height: 16px; margin: -5px 0; border-radius: 8px; background: {gold}; }}
QProgressBar {{ background: #000; border: 2px solid {lav}; border-radius: 9px; color: #000; text-align: center; }}
QProgressBar::chunk {{ border-radius: 7px; background: {o}; }}
QScrollBar:vertical {{ width: 12px; background: #000; }}
QScrollBar::handle:vertical {{ background: {rose}; border-radius: 6px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QMenuBar {{ background: #000; color: {o}; }}
QMenuBar::item {{ padding: 4px 12px; border-radius: 10px; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {o}; color: #000; }}
QMenu {{ background: #000; color: {peach}; border: 2px solid {lav}; border-radius: 6px; }}
QStatusBar {{ background: #000; color: {sky}; }}
"""


def _professional(s: Skin) -> str:
    edge = _mix(s.window, s.text, 0.14)
    panel = _mix(s.window, s.base, 0.5)
    dim = _mix(s.window, s.text, 0.6)
    btn = _mix(s.window, s.text, 0.07)
    btn_hi = _mix(s.window, s.text, 0.13)
    return f"""
QMainWindow::separator {{ background: {edge}; width: 1px; height: 1px; }}
QDockWidget::title {{ background: {panel}; padding: 6px 8px; border-bottom: 1px solid {edge}; }}
QGroupBox {{ border: 0; border-top: 1px solid {edge}; margin-top: 18px; padding-top: 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding: 0 6px 0 0; color: {dim};
    font-size: 8pt; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; }}
QPushButton, QToolButton {{ background: {btn}; border: 1px solid {edge}; border-radius: 4px;
    padding: 5px 12px; min-height: 20px; }}
QPushButton:hover, QToolButton:hover {{ background: {btn_hi}; }}
QPushButton:checked, QPushButton:pressed {{ background: {s.accent}; color: {s.accent_text}; border-color: {s.accent}; }}
QPushButton:disabled {{ color: {dim}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {s.base}; border: 1px solid {edge}; border-radius: 4px;
    padding: 3px 6px; min-height: 20px; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {s.accent}; }}
QTabWidget::pane {{ border: 0; border-top: 1px solid {edge}; }}
QTabBar::tab {{ background: transparent; border: 0; border-bottom: 2px solid transparent; padding: 7px 14px; }}
QTabBar::tab:hover {{ background: {btn}; }}
QTabBar::tab:selected {{ border-bottom: 2px solid {s.accent}; font-weight: 600; }}
QTabWidget#subtabs QTabBar::tab {{ padding: 5px 12px; font-size: 9pt; }}
QSlider::groove:horizontal {{ height: 4px; background: {edge}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {s.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {s.text}; width: 12px; margin: -5px 0; border-radius: 6px; }}
QHeaderView::section {{ background: {panel}; color: {dim}; border: 0; border-bottom: 1px solid {edge};
    padding: 5px 6px; font-weight: 600; }}
QTableView, QTreeView, QListView {{ border: 1px solid {edge}; gridline-color: {edge}; }}
QStatusBar {{ border-top: 1px solid {edge}; }}
QScrollBar:vertical {{ width: 10px; background: transparent; }}
QScrollBar::handle:vertical {{ background: {edge}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
"""


_QSS = {"professional": _professional, "dispatch": _dispatch, "military": _military, "hacker": _hacker, "steampunk": _steampunk,
        "analog": _analog, "vintage_chrome": _vintage_chrome, "vintage_aluminum": _vintage_aluminum,
        "vintage_walnut": _vintage_walnut, "starship": _starship}


# --------------------------------------------------------------------------
# Text (the Text menu)
# --------------------------------------------------------------------------
FONTS = [("style", "Match the style"), ("system", "System default"), ("Segoe UI", "Segoe UI"),
         ("Arial", "Arial"), ("Verdana", "Verdana"), ("Tahoma", "Tahoma"), ("Georgia", "Georgia"),
         ("Bahnschrift", "Bahnschrift"), ("Consolas", "Consolas (monospace)"),
         ("Courier New", "Courier New (typewriter)")]
SIZES = [("small", "Small", -1), ("normal", "Normal", 0), ("large", "Large", 2), ("xlarge", "Extra large", 4)]


def size_delta(key: str) -> int:
    return next((d for k, _n, d in SIZES if k == key), 0)
