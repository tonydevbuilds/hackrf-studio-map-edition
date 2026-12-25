"""SAME (Specific Area Message Encoding): the data bursts that start NOAA Weather Radio alerts."""
from __future__ import annotations

import math
import re
import time

import numpy as np

from .afsk import AfskDemod

BAUD = 520.0 + 5.0 / 6.0           # 520.83 bit/s
MARK = 4 * BAUD                    # 2083.3 Hz = 1
SPACE = 3 * BAUD                   # 1562.5 Hz = 0

EVENTS = {
    "ADR": "Administrative Message", "AVA": "Avalanche Watch", "AVW": "Avalanche Warning",
    "BLU": "Blue Alert", "BZW": "Blizzard Warning", "CAE": "Child Abduction Emergency",
    "CDW": "Civil Danger Warning", "CEM": "Civil Emergency Message", "CFA": "Coastal Flood Watch",
    "CFW": "Coastal Flood Warning", "DMO": "Practice/Demo Warning", "DSW": "Dust Storm Warning",
    "EAN": "Emergency Action Notification", "EQW": "Earthquake Warning", "EVI": "Evacuation Immediate",
    "EWW": "Extreme Wind Warning", "FFA": "Flash Flood Watch", "FFS": "Flash Flood Statement",
    "FFW": "Flash Flood Warning", "FLA": "Flood Watch", "FLS": "Flood Statement", "FLW": "Flood Warning",
    "FRW": "Fire Warning", "FSW": "Flash Freeze Warning", "FZW": "Freeze Warning", "HLS": "Hurricane Statement",
    "HMW": "Hazardous Materials Warning", "HUA": "Hurricane Watch", "HUW": "Hurricane Warning",
    "HWA": "High Wind Watch", "HWW": "High Wind Warning", "LAE": "Local Area Emergency",
    "LEW": "Law Enforcement Warning", "MEP": "Missing and Endangered Persons", "NIC": "National Information Center",
    "NMN": "Network Message Notification", "NPT": "National Periodic Test", "NUW": "Nuclear Power Plant Warning",
    "RHW": "Radiological Hazard Warning", "RMT": "Required Monthly Test", "RWT": "Required Weekly Test",
    "SMW": "Special Marine Warning", "SPS": "Special Weather Statement", "SPW": "Shelter in Place Warning",
    "SQW": "Snow Squall Warning", "SSA": "Storm Surge Watch", "SSW": "Storm Surge Warning",
    "SVA": "Severe Thunderstorm Watch", "SVR": "Severe Thunderstorm Warning", "SVS": "Severe Weather Statement",
    "TOA": "Tornado Watch", "TOE": "911 Telephone Outage Emergency", "TOR": "Tornado Warning",
    "TRA": "Tropical Storm Watch", "TRW": "Tropical Storm Warning", "TSA": "Tsunami Watch",
    "TSW": "Tsunami Warning", "VOW": "Volcano Warning", "WSA": "Winter Storm Watch", "WSW": "Winter Storm Warning",
}
ORIGINATORS = {"WXR": "National Weather Service", "EAS": "EAS station", "CIV": "Civil authorities",
               "PEP": "Primary Entry Point"}
STATES = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA",
    15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD",
    25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ",
    35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC",
    46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY",
    60: "AS", 66: "GU", 69: "MP", 72: "PR", 78: "VI",
}
_HEADER = re.compile(r"ZCZC-([A-Z]{3})-([A-Z]{3})-((?:\d{6}-?)+)\+(\d{4})-(\d{7})-([^-]{1,8})-?")


def parse_header(text: str) -> dict | None:
    m = _HEADER.search(text)
    if not m:
        return None
    org, ev, locs, dur, issued, station = m.groups()
    areas = []
    for loc in filter(None, locs.split("-")):
        st = STATES.get(int(loc[1:3]), f"state {loc[1:3]}")
        county = loc[3:]
        areas.append(f"{st} (all)" if county == "000" else f"{st} county {county}")
    return {
        "originator": ORIGINATORS.get(org, org), "event_code": ev, "event": EVENTS.get(ev, ev),
        "areas": areas, "locations": [x for x in locs.split("-") if x],
        "duration": f"{int(dur[:2])} h {int(dur[2:])} min",
        "issued": f"day {int(issued[:3])} {issued[3:5]}:{issued[5:]} UTC", "station": station.strip(),
        "raw": m.group(0),
    }


class SameDecoder:
    name = "SAME"

    def __init__(self, fs_in: float, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.demod = AfskDemod(fs_in, BAUD, MARK, SPACE, spb=16)
        self.shift = 0
        self.byte_bits = 0
        self.inbytes = False
        self.text = ""
        self.last_raw = None
        self.last_time = -1e9
        # 1050 Hz attention tone
        self.fs_in = fs_in
        self.tone_hits = 0
        self.tone_reported = False

    def process(self, discr: np.ndarray) -> None:
        self._tone(discr)
        for b in self.demod.process(discr):
            self.shift = ((self.shift >> 1) | (b << 7)) & 0xFF   # bytes arrive LSB first
            if not self.inbytes:
                if self.shift == 0xAB:
                    self.inbytes = True
                    self.byte_bits = 0
                    self.text = ""
                continue
            self.byte_bits += 1
            if self.byte_bits < 8:
                continue
            self.byte_bits = 0
            c = self.shift
            if c == 0xAB and not self.text:
                continue                                     # still in the preamble
            if 32 <= c < 127:
                self.text += chr(c)
                if len(self.text) < 260:
                    continue
            self._done()

    def _done(self):
        t, self.text, self.inbytes = self.text, "", False
        if t.startswith("NNNN"):
            self.emit("SAME", "End of message (NNNN)", same={"eom": True})
            return
        if not t.startswith("ZCZC"):
            return
        h = parse_header(t)
        now = time.monotonic()
        # the header is sent three times: report the first good copy, ignore the repeats
        if h and h["raw"] != self.last_raw and now - self.last_time > 15.0:
            self.last_raw, self.last_time = h["raw"], now
            self.tone_reported = False
            where = ", ".join(h["areas"][:6]) + (" ..." if len(h["areas"]) > 6 else "")
            self.emit("SAME", f"ALERT: {h['event']} from {h['originator']} for {where}; "
                              f"valid {h['duration']}, issued {h['issued']} ({h['station']})", same=h)

    def _tone(self, x: np.ndarray):
        """Report the 1050 Hz warning tone once it has lasted about a second."""
        n = x.size
        if n < 256:
            return
        w = np.hanning(n)
        k = np.arange(n)
        ref = np.abs(np.sum(x * w * np.exp(-2j * math.pi * 1050.0 * k / self.fs_in))) ** 2
        tot = np.sum((x * w) ** 2) * np.sum(w * w) + 1e-20
        if ref / tot > 0.25:
            self.tone_hits += 1
            if self.tone_hits * n / self.fs_in > 1.0 and not self.tone_reported:
                self.tone_reported = True
                self.emit("SAME", "1050 Hz weather alert tone", same={"tone": True})
        else:
            self.tone_hits = 0


def encode_header(text: str) -> list[int]:
    """Bits (1 = mark) for preamble + text, LSB first."""
    data = bytes([0xAB] * 16) + text.encode("ascii")
    return [(byte >> j) & 1 for byte in data for j in range(8)]
