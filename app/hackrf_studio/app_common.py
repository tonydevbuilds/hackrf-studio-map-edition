"""Small things the main window and its parts share."""
from __future__ import annotations

import os

AIS_RATE = 2e6
ICON = os.path.join(os.path.dirname(__file__), "web", "app_icon.png")
SAMPLE_RATES = [2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6]


def fmt_hz(hz: float) -> str:
    return f"{hz / 1e6:,.6f} MHz"


def fmt_bw(hz: float) -> str:
    return f"{hz / 1e3:g} kHz"


def _app_data_dir() -> str:
    """%APPDATA%\\HackRF Studio (where my_frequencies.json lives); orbit data is cached here."""
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    path = os.path.join(base, "HackRF Studio")
    os.makedirs(path, exist_ok=True)
    return path
