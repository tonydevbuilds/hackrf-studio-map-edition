"""ACARS label meanings and parsing of the common message texts (positions, routes).

Label meanings follow the ARINC 618/620 label assignments as listed by the
public decoders (acarsdec, FlightAirMap's label table, airframesio's
acars-decoder-typescript).  The text formats below are re-implemented from the
airframesio/acars-decoder-typescript plugins (Label_10_POS, Label_12_POS,
Label_15, Label_16_POSA1, Label_20_POS, Label_21_POS, Label_22_POS,
Label_44_POS, Label_4N, Label_83, Label_H1 POS/M_POS, Label_3L_POS, Label_QQ,
Label_SQ); their unit tests (real messages) are used in tests/test_acars.py.

parse(label, text) -> dict, possibly empty.  Keys when known:
    lat, lon       degrees (north / east positive)
    alt            feet
    kind           "position" | "ground_station" | "route"
    origin, destination   ICAO airport codes
    station        ground station ICAO code (label SQ)
    format         which layout matched (for the details pane)
No exceptions escape: anything that does not match gives {}.
"""
from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Label meanings
# --------------------------------------------------------------------------
LABELS: dict[str, str] = {
    "_d": "General response / no message (demand mode)",
    "_j": "General response / no message",
    ":;": "Data transceiver auto-tune (uplink)",
    "00": "Emergency situation report",
    "10": "Airline defined (often a position report)",
    "12": "Airline defined (often a position report)",
    "15": "Airline defined (often a position report)",
    "16": "Airline defined (often a position report)",
    "20": "Airline defined (often a position report)",
    "21": "Airline defined (often a position report)",
    "22": "Airline defined (often a position report)",
    "2S": "Weather request",
    "2U": "Weather",
    "44": "Airline defined (often a position report)",
    "4M": "Cargo information",
    "4N": "Airline defined (often a position report)",
    "51": "Ground GMT request/response",
    "52": "Ground UTC request/response",
    "54": "Aircrew initiated voice contact request",
    "57": "Alternate aircrew initiated position report",
    "5D": "ATIS request",
    "5P": "Temporary suspension of ACARS",
    "5R": "Aircraft initiated position report",
    "5U": "Weather request",
    "5V": "VDL switch advisory",
    "5Y": "Revision to previous ETA",
    "5Z": "Airline designated downlink",
    "7A": "Aircraft initiated engine data",
    "7B": "Aircraft initiated miscellaneous message",
    "80": "Aircrew addressed downlink (airline defined)",
    "83": "Aircrew addressed downlink (often a position report)",
    "8D": "Aircrew addressed downlink (airline defined)",
    "8E": "Aircrew addressed downlink (airline defined)",
    "8S": "Aircrew addressed downlink (airline defined)",
    "A0": "FANS-1/A application message",
    "A1": "Deliver oceanic clearance",
    "A2": "Deliver departure clearance",
    "A3": "Deliver departure clearance",
    "A4": "Acknowledge departure clearance",
    "A5": "Request position report",
    "A6": "Request ADS report",
    "A7": "Forward free text to aircraft",
    "A8": "Deliver departure slot",
    "A9": "Deliver ATIS information",
    "AA": "ATC communications (CPDLC)",
    "AB": "Terminal weather information for pilots",
    "AC": "Pushback clearance",
    "AD": "Expected taxi clearance",
    "AE": "Unassigned",
    "AF": "CPC command response",
    "B0": "ATS facility notification (FANS)",
    "B1": "Request oceanic clearance",
    "B2": "Oceanic clearance readback",
    "B3": "Request departure clearance",
    "B4": "Acknowledge departure clearance",
    "B5": "Provide position report",
    "B6": "Provide ADS report",
    "B7": "Forward free text to ATS",
    "B8": "Request departure slot",
    "B9": "Request ATIS information",
    "BA": "ATC communications (CPDLC)",
    "BB": "Terminal weather information request",
    "BC": "Pushback clearance request",
    "BD": "Expected taxi clearance request",
    "BE": "CPC log-on/log-off request",
    "BF": "CPC WILCO/UNABLE response",
    "C0": "Uplink to all cockpit printers",
    "C1": "Uplink to cockpit printer #1",
    "C2": "Uplink to cockpit printer #2",
    "C3": "Uplink to cockpit printer #3",
    "CA": "Printer status: error",
    "CB": "Printer status: busy",
    "CC": "Printer status: local",
    "CD": "Printer status: no paper",
    "CE": "Printer status: buffer overrun",
    "F3": "Dedicated transceiver advisory",
    "H1": "Message to/from an onboard system (FMS, printer, CMU)",
    "H2": "Meteorological report",
    "H3": "Icing report",
    "HX": "Undelivered uplink report",
    "M1": "IATA departure message",
    "M2": "IATA arrival message",
    "M3": "IATA return-to-ramp message",
    "M4": "IATA return-from-airborne message",
    "MA": "MIAM (compressed/large message)",
    "Q0": "Link test",
    "Q1": "Departure/arrival report",
    "Q2": "ETA report",
    "Q3": "Clock update",
    "Q4": "Voice circuit busy",
    "Q5": "Unable to process uplink",
    "Q6": "Voice-to-ACARS change-over",
    "Q7": "Delay message",
    "QA": "Out/fuel report",
    "QB": "Off report",
    "QC": "On report",
    "QD": "In/fuel report",
    "QE": "Out/fuel destination report",
    "QF": "Off/destination report",
    "QG": "Out/return-in report",
    "QH": "Out report",
    "QK": "Landing report",
    "QL": "Arrival report",
    "QM": "Arrival information report",
    "QN": "Diversion report",
    "QP": "Out report",
    "QQ": "Off report",
    "QR": "On report",
    "QS": "In report",
    "QT": "Out/return-in report",
    "QX": "Intercept",
    "RA": "Uplink command to an onboard terminal / printer",
    "RB": "Response to an RA uplink",
    "S1": "VHF network statistics report",
    "S2": "VHF performance report",
    "S3": "LRU configuration report",
    "SA": "Media advisory (link up/down)",
    "SQ": "Squitter (ground station identification)",
    "X1": "Service provider defined",
}


def label_name(label: str) -> str:
    label = label or ""
    if label in LABELS:
        return LABELS[label]
    if len(label) == 2:
        a = label[0]
        if a in "1234":
            return "Airline defined"
        if a == "8":
            return "Aircrew addressed downlink (airline defined)"
        if a == "Q":
            return "OOOI / airline report"
        if a == "5":
            return "Aircrew / system downlink"
        if a == "C":
            return "Uplink to cockpit printer"
        if a == "H":
            return "Message to/from an onboard system"
    return "Unknown label"


def is_empty_message(msg: dict) -> bool:
    """Ack-only or empty blocks: general responses, link tests, no text."""
    lab = msg.get("label") or ""
    if lab in ("_d", "_j", "Q0"):
        return True
    return not str(msg.get("text") or "").strip()


# --------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------
def _sgn(c: str) -> int:
    return -1 if c in "SW" else 1


def _ok(lat, lon) -> bool:
    return lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 \
        and not (lat == 0.0 and lon == 0.0)


def _dmm(digits: str) -> float:
    """DDMMm / DDDMMm (tenths of a minute) -> degrees."""
    v = int(digits)
    deg, mt = divmod(v, 1000)
    return deg + (mt / 10.0) / 60.0


def _dms(digits: str) -> float | None:
    """Packed DDMMSS / DDDMMSS -> degrees."""
    v = int(digits)
    deg, rest = divmod(v, 10000)
    mi, se = divmod(rest, 100)
    if mi >= 60 or se >= 60:
        return None
    return deg + mi / 60.0 + se / 3600.0


def _num(s) -> float | None:
    try:
        return float(str(s).replace(" ", ""))
    except (TypeError, ValueError):
        return None


def _alt(s, scale=1.0) -> int | None:
    v = _num(s)
    if v is None or v < -2000 or v * scale > 70000:
        return None
    return int(round(v * scale))


def _pos(out: dict, lat, lon, fmt: str, alt=None) -> dict:
    if lat is None or lon is None or not _ok(lat, lon):
        return out
    out.update(lat=round(lat, 6), lon=round(lon, 6), kind="position", format=fmt)
    if alt is not None:
        out["alt"] = alt
    return out


_RE_POS_DMM = re.compile(r"POS([NS])\s?(\d{5})([EW])\s?(\d{5,6})")        # H1 / ARINC 702 FMS report
_RE_PS_DMM = re.compile(r"/PS([NS])(\d{5})([EW])(\d{5,6})")
_RE_DEC_MIN = re.compile(r"([NS])\s?(\d{2})(\d{2}\.\d)\s?([EW])\s?(\d{3})(\d{2}\.\d)")   # N3336.6W11155.9
_RE_AIRPORTS = re.compile(r"^([A-Z]{4})([A-Z]{4})\d{4}")


def _h1_pos(text: str) -> dict:
    out: dict = {}
    m = _RE_POS_DMM.search(text)
    if m:
        lat = _sgn(m.group(1)) * _dmm(m.group(2))
        lon = _sgn(m.group(3)) * _dmm(m.group(4))
        fields = text[m.end():].split(",")
        alt = _alt(fields[3], 100) if len(fields) > 3 else None   # ,WPT,HHMMSS,FL,...
        return _pos(out, lat, lon, "FMS position report (POS)", alt)
    m = _RE_PS_DMM.search(text)
    if m:
        lat = _sgn(m.group(1)) * _dmm(m.group(2))
        lon = _sgn(m.group(3)) * _dmm(m.group(4))
        fields = text[m.end():].split(",")
        alt = _alt(fields[2], 100) if len(fields) > 2 else None   # ,HHMMSS,FL,...
        return _pos(out, lat, lon, "FMS position report (/PS)", alt)
    # Mxx position: M85AQF0073YSSY,KSFO,101621,- 4.9985,-169.9820,35003,...
    f = text.split(",")
    if len(f) >= 6 and re.match(r"^M\d\d[A-Z]", text):
        lat, lon = _num(f[3]), _num(f[4])
        if lat is not None and lon is not None:
            o = _pos(out, lat, lon, "M-series position report", _alt(f[5]))
            if o:
                org = f[0][-4:]
                if re.fullmatch(r"[A-Z]{4}", org):
                    o["origin"] = org
                if re.fullmatch(r"[A-Z]{4}", f[1].strip()):
                    o["destination"] = f[1].strip()
            return o
    return out


def parse(label: str, text: str) -> dict:
    """Best-effort decoding of a message text.  Returns {} when nothing is recognised."""
    try:
        return _parse(label or "", text or "")
    except Exception:  # noqa: BLE001 - a parser must never break the receiver
        return {}


def _parse(label: str, text: str) -> dict:
    out: dict = {}
    t = text.strip()
    if not t:
        return out

    if label == "SQ":
        m = re.search(r"0(\d)X(\w)(\w{3})(\w{4})(\d)(\d+)([NS])(\d+)([EW])V(\d+)", t)
        if m and t[1:2] == "2":        # version 2 ("02XA..." or "V2AA...")
            lat = int(m.group(6)) / 100.0 * _sgn(m.group(7))
            lon = int(m.group(8)) / 100.0 * _sgn(m.group(9))
            if _ok(lat, lon):
                out.update(lat=lat, lon=lon, kind="ground_station", station=m.group(4),
                           vdl_freq_mhz=int(m.group(10)) / 1000.0, format="Ground station squitter")
        return out

    if label == "16" and t.startswith("POSA1"):
        f = t.split(",")
        c = f[0][5:]
        m = re.match(r"([NS])\s?(\d{5})([EW])\s?(\d{5,6})", c)
        if m:
            return _pos(out, _sgn(m.group(1)) * int(m.group(2)) / 1000.0,
                        _sgn(m.group(3)) * int(m.group(4)) / 1000.0, "POSA1",
                        _alt(f[3], 100) if len(f) > 3 else None)

    if label == "20" and t.startswith("POS"):
        m = re.match(r"POS([NS])(\d{5})([EW])\s?(\d{5,6})", t)
        if m:
            return _pos(out, _sgn(m.group(1)) * int(m.group(2)) / 1000.0,
                        _sgn(m.group(3)) * int(m.group(4)) / 1000.0, "POS (label 20)")

    if label == "21" and t.startswith("POS"):
        f = t[3:].split(",")
        m = re.match(r"([NS])\s*(\d+\.\d+)\s*([EW])\s*(\d+\.\d+)", f[0].strip())
        if m:
            return _pos(out, _sgn(m.group(1)) * float(m.group(2)), _sgn(m.group(3)) * float(m.group(4)),
                        "POS (label 21)", _alt(f[3]) if len(f) > 3 else None)

    if label == "22":
        f = t.split(",")
        m = re.match(r"^([NS])\s*(\d{6})\s*([EW])\s*(\d{6,7})$", f[0].strip())
        if m:
            la, lo = _dms(m.group(2)), _dms(m.group(4))
            if la is not None and lo is not None:
                return _pos(out, _sgn(m.group(1)) * la, _sgn(m.group(3)) * lo, "Position (label 22)",
                            _alt(f[3]) if len(f) > 3 else None)

    if label == "12" and t.startswith("POS"):
        d = t[3:].split(",")
        c = d[0]
        m = re.match(r"^([NS])([ \d]{3})(\d{2})(\d{2})([EW])([ \d]{3})(\d{2})(\d{2})$", c)
        if m:
            la = int(m.group(2)) + int(m.group(3)) / 60 + int(m.group(4)) / 3600
            lo = int(m.group(6)) + int(m.group(7)) / 60 + int(m.group(8)) / 3600
            return _pos(out, _sgn(m.group(1)) * la, _sgn(m.group(5)) * lo, "POS (label 12)",
                        _alt(d[3], 10) if len(d) > 3 else None)

    if label == "10" and t.startswith("POS"):
        p = t.split(",")
        if len(p) == 12:
            la, lo = p[1].strip(), p[2].strip()
            if la[:1] in ("N", "S") and lo[:1] in ("E", "W"):
                return _pos(out, _sgn(la[0]) * float(la[1:].strip()) / 100.0,
                            _sgn(lo[0]) * float(lo[1:].strip()) / 100.0, "POS (label 10)", _alt(p[7]))

    if label == "15" and t.startswith("(2") and t.endswith("(Z"):
        b = t[2:-2]
        m = re.match(r"([NS])(\d{5})\s?([EW])\s?(\d{5,6})", b[:13])
        if m:
            alt = None
            if len(b) == 25 and b[19:22] != "---":
                alt = _alt(b[19:22], 100)
            return _pos(out, _sgn(m.group(1)) * _dmm(m.group(2)), _sgn(m.group(3)) * _dmm(m.group(4)),
                        "Position (label 15)", alt)

    if label == "44":
        m = re.search(r"POS0\d,([NS])(\d{5})([EW])(\d{6}),(\d{3}|GRD|\*+),([A-Z]{4}),([A-Z]{4})", t)
        if m:
            alt = _alt(m.group(5), 100) if m.group(5).isdigit() else (0 if m.group(5) == "GRD" else None)
            o = _pos(out, _sgn(m.group(1)) * _dmm(m.group(2)), _sgn(m.group(3)) * _dmm(m.group(4)),
                     "POS (label 44)", alt)
            if o:
                o.update(origin=m.group(6), destination=m.group(7))
            return o

    if label == "83":
        f = t.split(",")
        if len(f) >= 6 and re.fullmatch(r"[A-Z]{4}", f[0]) and re.fullmatch(r"[A-Z]{4}", f[1]):
            o = _pos(out, _num(f[3]), _num(f[4]), "Position (label 83)", _alt(f[5]))
            if o:
                o.update(origin=f[0], destination=f[1])
            return o

    if label == "4N":
        f = t.split(",")
        if len(t) == 51:
            m = re.match(r"([NS])0?(\d{5})\s?([EW])\s?(\d{5,6})", t[30:45])
            if m:
                o = _pos(out, _sgn(m.group(1)) * _dmm(m.group(2)), _sgn(m.group(3)) * _dmm(m.group(4)),
                         "Position (label 4N)", _alt(t[48:51], 100))
                if o:
                    o.update(origin=t[8:11].strip(), destination=t[13:16].strip())
                return o
        elif len(f) == 33 and f[1] == "B":
            o = _pos(out, _num(f[4]), _num(f[5]), "Position (label 4N)", _alt(f[6]))
            if o:
                o.update(origin=f[8], destination=f[9])
            return o

    if label == "3L":
        m = re.match(r"^([NS])\s*(\d{1,2}\.\d+)\s*/\s*([EW])\s*(\d{1,3}\.\d+)", t)
        if m:
            return _pos(out, _sgn(m.group(1)) * float(m.group(2)), _sgn(m.group(3)) * float(m.group(4)),
                        "Position (label 3L)")

    if label.startswith("H1") or "POS" in t[:60] or "/PS" in t:
        o = _h1_pos(t)
        if o:
            return o

    # OOOI-style reports and others carrying N3336.6W11155.9 (QQ, 83 variant, ...)
    m = _RE_DEC_MIN.search(t)
    if m and (label.startswith("Q") or label in ("83", "80", "2Z", "5Z")):
        la = int(m.group(2)) + float(m.group(3)) / 60.0
        lo = int(m.group(5)) + float(m.group(6)) / 60.0
        _pos(out, _sgn(m.group(1)) * la, _sgn(m.group(4)) * lo, "Position (decimal minutes)")

    if label.startswith("Q"):
        m = _RE_AIRPORTS.match(t) or re.match(r"^([A-Z]{4})([A-Z]{4})", t)
        if m:
            out.setdefault("kind", "route")
            out.update(origin=m.group(1), destination=m.group(2))
    return out
