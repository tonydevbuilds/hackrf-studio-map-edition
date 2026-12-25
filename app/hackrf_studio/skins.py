"""Skins: the whole look of the app (window colours, spectrum, waterfall, frequency display).

Pick one from the Skins menu; it's saved, applies straight away, and Reset layout
doesn't touch it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Skin:
    key: str
    name: str
    blurb: str
    window: str          # panels and buttons
    base: str            # text boxes, tables
    text: str
    accent: str          # selection, highlights
    accent_text: str
    trace: str           # spectrum line
    fill: tuple          # spectrum fill RGBA
    peak: str            # peak-hold line
    tune: str            # tuning marker
    grid_alpha: float
    plot_bg: str
    axis: str
    waterfall: tuple     # colour stops, dark to bright
    display_bg: str      # big frequency readout
    display_fg: str
    display_font: str = ""


SKINS = [
    Skin("midnight", "Midnight (standard)", "The dark grey look HackRF Studio has always had.",
         "#252526", "#19191a", "#dcdcdc", "#2a82da", "#000000",
         "#4fc3f7", (79, 195, 247, 40), "#ffb74d", "#ff5252", 0.25, "#000000", "#b0b0b0",
         ("inferno",), "#19191a", "#dcdcdc"),
    Skin("lcd", "Scanner LCD", "Amber digits on a dark display, like a desktop scanner's front panel.",
         "#2b2620", "#1a1612", "#f2c47a", "#ffb000", "#1a1612",
         "#ffb000", (255, 176, 0, 45), "#fff1c4", "#ff6a3d", 0.18, "#120e0a", "#c9a060",
         ("#000000", "#2a1500", "#7a3d00", "#d97b00", "#ffb000", "#fff3c8"), "#3d4a2a", "#0e140a", "Consolas"),
    Skin("nightred", "Night vision (red)", "All red on black, so your eyes stay used to the dark outside.",
         "#140606", "#0a0303", "#e05050", "#8b1a1a", "#ffd0d0",
         "#ff3030", (255, 48, 48, 40), "#ff9090", "#ffffff", 0.2, "#000000", "#a03030",
         ("#000000", "#2a0000", "#6b0000", "#b30000", "#ff2020", "#ffb0b0"), "#000000", "#ff2a2a", "Consolas"),
    Skin("tactical", "Tactical green", "Olive panels and a green phosphor screen.",
         "#262b1f", "#171a12", "#c8d6a8", "#5f7a2e", "#0b0d08",
         "#39ff14", (57, 255, 20, 35), "#d4ff9a", "#ffcc00", 0.22, "#030803", "#8fa86a",
         ("#000000", "#002a05", "#006b12", "#1fbf2a", "#7dff5a", "#eaffd8"), "#0a1a0a", "#39ff14", "Consolas"),
    Skin("ocean", "Deep ocean", "Navy blues and cyan, easy on the eyes for long sessions.",
         "#0f1f33", "#0a1524", "#cfe6ff", "#1f8ad1", "#001018",
         "#3ee6ff", (62, 230, 255, 40), "#ffd166", "#ff4f81", 0.22, "#040b14", "#8fb4d9",
         ("#000814", "#001d3d", "#003566", "#0077b6", "#00b4d8", "#caf0f8"), "#061325", "#3ee6ff"),
    Skin("daylight", "Daylight", "Light panels for a bright room or outdoors on a laptop.",
         "#ececec", "#ffffff", "#1a1a1a", "#1565c0", "#ffffff",
         "#0d47a1", (13, 71, 161, 35), "#e65100", "#d50000", 0.3, "#ffffff", "#424242",
         ("viridis",), "#ffffff", "#0d47a1"),
    Skin("starship", "Starship", "Black console glass with amber, lavender and sky-blue light bars.",
         "#000000", "#05060a", "#ffcc99", "#ff9c3a", "#000000",
         "#99ccff", (153, 204, 255, 40), "#cc99cc", "#ff9c3a", 0.18, "#000000", "#c9a0dc",
         ("#000000", "#1a0d33", "#5a3d8a", "#cc6699", "#ff9c3a", "#ffe8c2"), "#000000", "#ff9c3a"),
]
BY_KEY = {s.key: s for s in SKINS}
DEFAULT = "midnight"


def get(key: str | None) -> Skin:
    return BY_KEY.get(key or DEFAULT, BY_KEY[DEFAULT])


def colormap(skin: Skin):
    import pyqtgraph as pg
    if len(skin.waterfall) == 1:
        return pg.colormap.get(skin.waterfall[0])
    stops = np.linspace(0.0, 1.0, len(skin.waterfall))
    cols = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) + (255,) for c in skin.waterfall]
    return pg.ColorMap(stops, cols)


def palette(skin: Skin):
    from PySide6 import QtGui
    P = QtGui.QPalette
    C = QtGui.QColor
    pal = P()
    win, base, text = C(skin.window), C(skin.base), C(skin.text)
    for role, col in [(P.Window, win), (P.Base, base), (P.AlternateBase, win), (P.Button, win),
                      (P.WindowText, text), (P.Text, text), (P.ButtonText, text), (P.ToolTipBase, base),
                      (P.ToolTipText, text), (P.Highlight, C(skin.accent)), (P.HighlightedText, C(skin.accent_text)),
                      (P.Link, C(skin.accent)), (P.PlaceholderText, C(skin.axis))]:
        pal.setColor(role, col)
    dim = C(skin.axis)
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(P.Disabled, role, dim)
    return pal


def apply_app(app, skin: Skin) -> None:
    """Window colours for the whole app."""
    app.setPalette(palette(skin))


def apply_spectrum(view, skin: Skin) -> None:
    """The main spectrum + waterfall (views.SpectrumView)."""
    import pyqtgraph as pg
    from PySide6 import QtCore
    for w in (view.spec, view.wfw):
        w.setBackground(skin.plot_bg)
        for ax in ("left", "bottom"):
            a = w.getPlotItem().getAxis(ax)
            a.setPen(pg.mkPen(skin.axis))
            a.setTextPen(pg.mkPen(skin.axis))
    view.spec.showGrid(x=True, y=True, alpha=skin.grid_alpha)
    view.curve.setPen(pg.mkPen(skin.trace, width=1))
    view.curve.setBrush(pg.mkBrush(*skin.fill))
    view.peak_curve.setPen(pg.mkPen(skin.peak, width=1))
    view.tune_line.setPen(pg.mkPen(skin.tune, width=1.5))
    c = pg.mkColor(skin.tune)
    view.wf_line.setPen(pg.mkPen((c.red(), c.green(), c.blue(), 140), width=1, style=QtCore.Qt.DashLine))
    view.img.setColorMap(colormap(skin))
    hook = getattr(view, "apply_skin", None)     # the user's own display colours win (views.py)
    if hook is not None:
        hook(skin)


def _luminance(col) -> float:
    """WCAG relative luminance of a QColor (0 black .. 1 white)."""
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(col.red()) + 0.7152 * ch(col.green()) + 0.0722 * ch(col.blue())


def _contrast(a, b) -> float:
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def apply_plot(plot_widget, skin: Skin, grid: bool | None = None) -> None:
    """Background, axes, grid and legend text of any pg.PlotWidget.

    Data lines keep their own colours unless they'd be unreadable on a light
    background (see apply_curve). grid=None leaves the grid on/off as it was.
    """
    import pyqtgraph as pg
    plot_widget.setBackground(skin.plot_bg)
    pi = plot_widget.getPlotItem()
    for ax in ("left", "bottom", "right", "top"):
        a = pi.getAxis(ax)
        a.setPen(pg.mkPen(skin.axis))
        a.setTextPen(pg.mkPen(skin.axis))
    if grid is None:
        grid = bool(pi.getAxis("bottom").grid) or bool(pi.getAxis("left").grid)
    if grid:
        plot_widget.showGrid(x=True, y=True, alpha=skin.grid_alpha)
    leg = pi.legend
    if leg is not None:
        leg.setLabelTextColor(skin.axis)
        bg = pg.mkColor(skin.plot_bg)
        bg.setAlpha(170)
        leg.setBrush(pg.mkBrush(bg))
        for _sample, label in leg.items:   # existing labels keep the old colour otherwise
            label.setText(label.text, color=skin.axis)


def apply_curve(curve, skin: Skin, fallback: str | None = None) -> None:
    """Keep a data line's own colour, but swap it for `fallback` (default skin.trace)
    when it's too faint against the skin's plot background. Remembers the original
    pen so switching back to a dark skin restores it."""
    import pyqtgraph as pg
    orig = getattr(curve, "_skin_orig_pen", None)
    if orig is None:
        orig = pg.mkPen(curve.opts["pen"])
        curve._skin_orig_pen = orig
    bg = pg.mkColor(skin.plot_bg)
    col = orig.color()
    # blend translucent lines with the background before judging them
    a = col.alphaF()
    seen = pg.mkColor((int(col.red() * a + bg.red() * (1 - a)), int(col.green() * a + bg.green() * (1 - a)),
                       int(col.blue() * a + bg.blue() * (1 - a))))
    if _contrast(seen, bg) >= 2.2:
        curve.setPen(pg.mkPen(orig))
        return
    pen = pg.mkPen(orig)
    fb = pg.mkColor(fallback or skin.trace)
    fb.setAlpha(max(col.alpha(), 160))   # keep a translucent line looking secondary
    pen.setColor(fb)
    curve.setPen(pen)


def apply_image(image_item, skin: Skin) -> None:
    """Waterfall / heat-map colour map of a pg.ImageItem."""
    image_item.setColorMap(colormap(skin))


def display_style(skin: Skin) -> str:
    """Stylesheet for the big frequency readout."""
    font = f"font-family: '{skin.display_font}';" if skin.display_font else ""
    return (f"QDoubleSpinBox {{ background: {skin.display_bg}; color: {skin.display_fg}; {font}"
            f" border: 1px solid {skin.axis}; border-radius: 3px; padding: 2px 4px; }}")
