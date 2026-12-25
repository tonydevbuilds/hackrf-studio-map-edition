"""The built-in frequency list (presets.json) without any GUI code.

Used by the Frequencies panel, the scanner and tools/make_frequency_xlsx.py.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

BUILTIN = os.path.join(os.path.dirname(__file__), "presets.json")

MODE_TEXT = {
    "WFM": "Wideband FM", "NFM": "Narrowband FM", "AM": "AM",
    "USB": "Upper sideband (SSB)", "LSB": "Lower sideband (SSB)", "CW": "Morse code (CW)",
    "ADSB": "ADS-B decoder (aircraft map)", "AIS": "AIS decoder (ship map)", "VIEW": "Spectrum view only",
    "FPV": "Analog FPV video viewer", "RID": "Drone Remote ID receiver (map)",
    "SENSOR": "Sensors tab: weather stations, tire pressure (TPMS) and other sensors",
    "METER": "Sensors && meters tab, Utility meters page: electric, gas and water meter readings (unencrypted ERT / R900)",
    "SONDE": "Weather balloons tab: radiosonde tracking",
    "ACARS": "ACARS tab: airliner text messages",
    "LORA": "LoRa / Meshtastic tab",
    "WXSAT": "Weather satellites tab: Meteor pictures",
    "EOT": "Railroad tab: End-of-Train / Head-of-Train data",
    "RAIL": "Railroad tab: records each transmission (defect detectors)",
    "PTC": "Railroad & vehicles tab: PTC activity",
    "TOLL": "Railroad & vehicles tab: toll tag activity (no tag IDs)",
    "FOB": "Railroad & vehicles tab: key fob presses (no codes)",
    "TRUNK": "Trunk scanner tab, P25 control channel monitor page: control channel, talkgroups and call log",
    "CAM": "Signal finder tab, Hidden cameras page: video transmitters and Wi-Fi cameras",
    "GPS": "Spectrum view (GPS is below the noise; it only shows as a slight rise)",
}

# modes that open one of the app's receivers (tab) instead of listening
TAB_MODES = tuple(k for k in MODE_TEXT if k not in ("WFM", "NFM", "AM", "USB", "LSB", "CW", "VIEW"))

# what the app decodes automatically in each listening mode
AUTO_DECODER = {"WFM": "RDS", "NFM": "TONES", "CW": "CW"}

DECODER_TEXT = {
    "RDS": "RDS: station name, song title",
    "TONES": "Tone codes: CTCSS, DCS, DTMF",
    "CW": "Morse code decoder",
    "APRS": "APRS / AX.25 packets, to the map",
    "SAME": "SAME weather alerts",
    "FT8": "FT8 ham messages",
    "RTTY": "Radioteletype text",
    "SSTV": "Slow-scan TV pictures",
    "FAX": "Weather fax charts",
    "VOR": "VOR beacon: direction and name",
    "ADSB": "ADS-B aircraft, to the map",
    "AIS": "AIS ships, to the map",
    "FPV": "Analog FPV video picture",
    "RID": "Drone Remote ID, to the map",
    "SENSOR": "Sensors tab: weather stations, tire pressure (TPMS) and other sensors",
    "METER": "Sensors && meters tab, Utility meters page: electric, gas and water meter readings (unencrypted ERT / R900)",
    "SONDE": "Weather balloons tab: radiosonde tracking",
    "ACARS": "ACARS tab: airliner text messages",
    "LORA": "LoRa / Meshtastic tab",
    "WXSAT": "Weather satellites tab: Meteor pictures",
    "EOT": "Railroad tab: End-of-Train / Head-of-Train data",
    "RAIL": "Railroad tab: records each transmission (defect detectors)",
    "PTC": "Railroad & vehicles tab: PTC activity",
    "TOLL": "Railroad & vehicles tab: toll tag activity (no tag IDs)",
    "FOB": "Railroad & vehicles tab: key fob presses (no codes)",
    "TRUNK": "Trunk scanner tab, P25 control channel monitor page: control channel, talkgroups and call log",
    "CAM": "Signal finder tab, Hidden cameras page: video transmitters and Wi-Fi cameras",
}


@dataclass
class Preset:
    freq: float                 # Hz (start of the range for range entries)
    mode: str                   # see MODE_TEXT
    name: str
    note: str = ""
    bw: float | None = None     # channel filter, Hz
    rate: float | None = None   # sample rate, samples/s
    user: bool = False
    to: float | None = None     # Hz: makes this a range to scan
    step: float | None = None   # Hz: scan step for ranges
    dec: str | None = None      # extra decoder: APRS, CW, SAME
    ext: str = ""               # other software that decodes it
    category: str = field(default="", compare=False)

    @property
    def is_range(self) -> bool:
        return self.to is not None and self.step is not None

    def decoders(self) -> list[str]:
        """Decoders the app runs for this entry."""
        out = []
        if self.mode in TAB_MODES and self.mode != "GPS":
            out.append(self.mode)
        auto = AUTO_DECODER.get(self.mode)
        if auto:
            out.append(auto)
        if self.dec and self.dec not in out:
            out.append(self.dec)
        return out

    def tool_text(self) -> str:
        parts = [DECODER_TEXT[d] for d in self.decoders() if d in DECODER_TEXT]
        if self.mode == "VIEW":
            parts.append("Spectrum view")
        if self.is_range:
            parts.insert(0, "Scanner (range)")
        return "; ".join(parts) if parts else "Listen"

    def channels(self) -> list[float]:
        """Every frequency (Hz) the scanner visits for this entry."""
        if not self.is_range or not self.step or self.step <= 0:
            return [self.freq]
        n = max(0, int(round((self.to - self.freq) / self.step)))
        return [self.freq + i * self.step for i in range(n + 1)]

    def to_json(self) -> dict:
        d = {"freq": self.freq, "mode": self.mode, "name": self.name, "note": self.note,
             "bw": self.bw, "rate": self.rate}
        for k in ("to", "step", "dec"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        return d

    @classmethod
    def from_json(cls, d: dict, user: bool = False) -> Preset:
        keys = {"freq", "mode", "name", "note", "bw", "rate", "to", "step", "dec", "ext"}
        return cls(**{k: v for k, v in d.items() if k in keys}, user=user)


def item_to_preset(it: list, category: str = "") -> Preset:
    extra = it[4] if len(it) > 4 else {}
    to = extra.get("to")
    step = extra.get("step")
    return Preset(it[0] * 1e6, it[1], it[2], it[3], extra.get("bw"), extra.get("rate"),
                  to=None if to is None else to * 1e6, step=None if step is None else step * 1e3,
                  dec=extra.get("dec"), ext=extra.get("ext", ""), category=category)


def load_builtin(path: str = BUILTIN) -> list[tuple[str, str, list[Preset]]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for c in data["categories"]:
        out.append((c["name"], c.get("note", ""), [item_to_preset(it, c["name"]) for it in c["items"]]))
    return out


def find_nearest(presets: list[Preset], hz: float, tolerance: float) -> Preset | None:
    """The single-frequency preset closest to `hz`, if within `tolerance` Hz."""
    best, best_d = None, tolerance
    for p in presets:
        if p.is_range:
            continue
        d = abs(p.freq - hz)
        if d <= best_d:
            best, best_d = p, d
    return best
