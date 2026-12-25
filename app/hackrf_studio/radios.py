"""Which SDRs the app can drive (through SoapySDR) and what each one can do.

The app was built around the HackRF One (1 MHz - 6 GHz, up to 20 Msps). Other radios cover
less, so each mode checks `RadioProfile.can()` before it starts and the tabs a radio can't use
at all are greyed out when it's picked as the source.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RadioProfile:
    driver: str                 # SoapySDR driver name
    name: str                   # shown in the Device list
    fmin: float                 # tuning range, Hz
    fmax: float
    max_rate: float             # highest sample rate that streams reliably over USB, samples/s
    rates: tuple = ()           # sample rates to offer (empty: the app's usual list up to max_rate)
    note: str = ""              # setup hint shown when the radio isn't found
    native_gains: bool = False  # True: the HackRF's LNA/VGA/AMP stages exist as such
    fixed_rates: bool = False   # True: only the rates in `rates` work (Airspy)
    min_rate: float = 0.0
    extra_args: dict = field(default_factory=dict)

    def can(self, center: float, fs: float) -> str | None:
        """None if the radio can tune `center` at `fs`; otherwise the reason, in plain words."""
        if fs > self.max_rate * 1.001:
            return f"needs {fs / 1e6:g} Msps; the {self.name} goes up to {self.max_rate / 1e6:g} Msps"
        if self.fixed_rates and not any(abs(fs - r) < 1 for r in self.rates):
            offered = ", ".join(f"{r / 1e6:g}" for r in self.rates)
            return f"needs {fs / 1e6:g} Msps; the {self.name} only runs at {offered} Msps"
        if fs < self.min_rate * 0.999:
            return f"needs {fs / 1e6:g} Msps; the {self.name} starts at {self.min_rate / 1e6:g} Msps"
        lo, hi = center - fs / 2, center + fs / 2
        if lo < self.fmin - fs / 2 or hi > self.fmax + fs / 2:
            return (f"needs {center / 1e6:.1f} MHz; the {self.name} tunes "
                    f"{_mhz(self.fmin)} to {_mhz(self.fmax)}")
        return None

    def sample_rates(self, usual: list[float]) -> list[float]:
        if self.rates:
            return list(self.rates)
        out = [r for r in usual if r <= self.max_rate * 1.001]
        return out or [self.max_rate]


def _mhz(hz: float) -> str:
    return f"{hz / 1e9:g} GHz" if hz >= 1e9 else f"{hz / 1e6:g} MHz"


_ZADIG = "On Windows, install the WinUSB driver for it with Zadig (see README)."

RADIOS: list[RadioProfile] = [
    RadioProfile("hackrf", "HackRF One", 1e6, 6e9, 20e6, native_gains=True,
                 note="Check the USB cable. " + _ZADIG),
    RadioProfile("rtlsdr", "RTL-SDR", 24e6, 1766e6, 2.4e6, rates=(1.024e6, 2e6, 2.048e6, 2.4e6), min_rate=0.9e6,
                 note="Plug it in and install the WinUSB driver for 'Bulk-In, Interface (Interface 0)' with "
                      "Zadig (see README). Close any other SDR program that has it open."),
    RadioProfile("airspy", "Airspy R2 / Mini", 24e6, 1800e6, 10e6, rates=(2.5e6, 3e6, 6e6, 10e6),
                 fixed_rates=True,
                 note="Install the Airspy driver (zadig or the Airspy installer) and close SDR# first."),
    RadioProfile("airspyhf", "Airspy HF+", 0.5e6, 260e6, 0.768e6, rates=(0.192e6, 0.384e6, 0.768e6),
                 fixed_rates=True,
                 note="Install the Airspy HF+ driver and close SDR# first."),
    RadioProfile("sdrplay", "SDRplay (RSP1A, RSPdx, RSPduo...)", 1e3, 2e9, 10e6,
                 rates=(2e6, 4e6, 6e6, 8e6, 10e6), min_rate=2e6,
                 note="SDRplay radios need SDRplay's own API installed first (free download from sdrplay.com; "
                      "its licence doesn't allow bundling it). Then restart the app."),
    RadioProfile("lime", "LimeSDR", 30e6, 3.8e9, 20e6,
                 note="Install the LimeSDR USB driver (LimeSuite) and plug it into a USB 3 port."),
    RadioProfile("bladerf", "bladeRF", 47e6, 6e9, 20e6,
                 note="Install the bladeRF USB driver from Nuand and plug it into a USB 3 port."),
    RadioProfile("plutosdr", "ADALM-Pluto", 325e6, 3.8e9, 4e6, rates=(2e6, 3e6, 4e6),
                 note="Plug in the Pluto; Windows needs the PlutoSDR USB drivers from Analog Devices. "
                      "A Pluto that was unlocked to 70 MHz - 6 GHz still works here."),
]

BY_DRIVER = {r.driver: r for r in RADIOS}
HACKRF = BY_DRIVER["hackrf"]

# What each tab needs at the least: (lowest frequency, highest frequency, sample rate).
TAB_NEEDS = {
    "fpv": (900e6, 1.3e9, 16e6),        # analog video: 20 MHz wide, needs a wide radio
    "drones": (2.4e9, 2.48e9, 8e6),     # Bluetooth / Wi-Fi Remote ID at 2.4 GHz
    "adsb": (1090e6, 1090e6, 2e6),
    "weather": (137.1e6, 137.1e6, 2e6),
    "lora": (902e6, 928e6, 0.5e6),
    "sensors": (433.92e6, 433.92e6, 1e6),
    "sonde": (400e6, 406e6, 1e6),
    "acars": (129e6, 137e6, 1e6),
    "meters": (910e6, 920e6, 1e6),         # utility meters: narrower radios listen around 912.6 MHz
    "camfinder": (2.4e9, 2.48e9, 16e6),
    "hotspots": (2.4e9, 5.9e9, 16e6),     # Wi-Fi beacons need 20 Msps   # Wi-Fi cameras and analog video need 20 Msps
}


def tab_reason(profile: RadioProfile | None, tab: str) -> str | None:
    """Why `profile` can't run `tab` at all (None if it can, or for the simulator / files)."""
    if profile is None or tab not in TAB_NEEDS:
        return None
    lo, hi, fs = TAB_NEEDS[tab]
    if tab in ("adsb", "weather") and profile.can(lo, 2e6):
        return f"The {profile.name} can't run this: it " + profile.can(lo, 2e6)
    if fs > profile.max_rate * 1.001:
        return f"The {profile.name} is too narrow for this ({fs / 1e6:g} Msps needed)."
    if hi < profile.fmin or lo > profile.fmax:
        return f"The {profile.name} can't tune {_mhz(lo)}."
    return None


def gain_fraction(lna: float, vga: float, amp: float) -> float:
    """The HackRF's three gain controls as one 0..1 setting, for radios with a single gain."""
    return max(0.0, min(1.0, (float(lna) + float(vga) + float(amp)) / (40 + 62 + 14)))
