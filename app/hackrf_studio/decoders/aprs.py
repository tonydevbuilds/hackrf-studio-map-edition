"""APRS: AX.25 packets at 1200 baud (Bell 202 AFSK) on 144.390 MHz, with position parsing."""
from __future__ import annotations

import re

from .afsk import AfskDemod
from .common import Hdlc

MIC_E_STATUS = ["Emergency", "Priority", "Special", "Committed", "Returning", "In Service", "En Route", "Off Duty"]

SYMBOLS = {  # primary table, the common ones
    "!": "police", "#": "digipeater", "$": "phone", "&": "gateway", "'": "small aircraft", "-": "house",
    ".": "x", "/": "dot", "0": "circle", ">": "car", "<": "motorcycle", "=": "train", "?": "server",
    "[": "person", "^": "aircraft", "_": "weather station", "a": "ambulance", "b": "bicycle", "f": "fire truck",
    "j": "jeep", "k": "truck", "r": "repeater", "s": "boat", "u": "truck", "v": "van", "y": "yagi", "O": "balloon",
    "R": "RV", "U": "bus", "X": "helicopter", "Y": "yacht", "`": "dish antenna", "l": "laptop", "W": "NWS site",
}


# --------------------------------------------------------------------------
# AX.25
# --------------------------------------------------------------------------
def _addr(b: bytes) -> tuple[str, bool, bool]:
    call = "".join(chr(c >> 1) for c in b[:6]).strip()
    ssid = (b[6] >> 1) & 0xF
    return (f"{call}-{ssid}" if ssid else call), bool(b[6] & 1), bool(b[6] & 0x80)


def parse_ax25(frame: bytes) -> dict | None:
    if len(frame) < 16:
        return None
    addrs = []
    i = 0
    while True:
        if i + 7 > len(frame):
            return None
        call, last, h = _addr(frame[i:i + 7])
        if not re.fullmatch(r"[A-Z0-9]{1,6}(-\d{1,2})?", call):
            return None
        addrs.append((call, h))
        i += 7
        if last:
            break
        if len(addrs) > 10:
            return None
    if len(addrs) < 2 or i + 2 > len(frame):
        return None
    ctrl, pid = frame[i], frame[i + 1]
    if ctrl != 0x03 or pid != 0xF0:          # UI frames with no layer 3 only
        return None
    info = frame[i + 2:].decode("latin-1")
    path = [c + ("*" if h else "") for c, h in addrs[2:]]
    return {"dst": addrs[0][0], "src": addrs[1][0], "path": path, "info": info}


def encode_ax25(src: str, dst: str, path: list[str], info: str) -> bytes:
    def a(call, last):
        c, _, s = call.partition("-")
        b = bytes((ord(ch) << 1) for ch in c.ljust(6)[:6])
        return b + bytes([0x60 | ((int(s or 0) & 0xF) << 1) | (1 if last else 0)])
    calls = [dst, src] + path
    out = b"".join(a(c, i == len(calls) - 1) for i, c in enumerate(calls))
    return out + b"\x03\xf0" + info.encode("latin-1")


# --------------------------------------------------------------------------
# APRS
# --------------------------------------------------------------------------
_UNCOMP = re.compile(r"(\d{2})([\d ]{2}\.[\d ]{2})([NS])(.)(\d{3})([\d ]{2}\.[\d ]{2})([EW])(.)")


def _b91(s: str) -> int:
    v = 0
    for c in s:
        v = v * 91 + (ord(c) - 33)
    return v


def _position(s: str) -> tuple[dict, str] | None:
    """Parse an uncompressed or compressed position at the start of `s`."""
    m = _UNCOMP.match(s)
    if m:
        la = float(m.group(1)) + float(m.group(2).replace(" ", "0")) / 60
        lo = float(m.group(5)) + float(m.group(6).replace(" ", "0")) / 60
        if m.group(3) == "S":
            la = -la
        if m.group(7) == "W":
            lo = -lo
        return {"lat": la, "lon": lo, "table": m.group(4), "symbol": m.group(8)}, s[19:]
    if len(s) >= 13 and (s[0] in "/\\" or s[0].isalpha()) and all(33 <= ord(c) <= 124 for c in s[1:9]):
        la = 90 - _b91(s[1:5]) / 380926.0
        lo = -180 + _b91(s[5:9]) / 190463.0
        if not (-90 <= la <= 90 and -180 <= lo <= 180):
            return None
        d = {"lat": la, "lon": lo, "table": s[0], "symbol": s[9]}
        cs = s[10:12]
        if cs[0] != " " and (ord(s[12]) - 33) & 0x18 != 0x10 and "!" <= cs[0] <= "z":
            d["course"] = (ord(cs[0]) - 33) * 4
            d["speed_kt"] = round(1.08 ** (ord(cs[1]) - 33) - 1, 1)
        return d, s[13:]
    return None


def _mic_e(dst: str, info: str) -> dict | None:
    dst = dst.split("-")[0]
    if len(dst) != 6 or len(info) < 9:
        return None
    digits = ""
    msg = 0
    for i, c in enumerate(dst):
        if c.isdigit():
            digits += c
        elif "A" <= c <= "J":
            digits += str(ord(c) - 65)
            msg |= (1 << (2 - i)) if i < 3 else 0
        elif "P" <= c <= "Y":
            digits += str(ord(c) - 80)
            msg |= (1 << (2 - i)) if i < 3 else 0
        elif c in "KLZ":
            digits += "0"
            if c != "L" and i < 3:
                msg |= 1 << (2 - i)
        else:
            return None
    north = dst[3] >= "P" or dst[3] == "Z"
    lon_off = 100 if (dst[4] >= "P" or dst[4] == "Z") else 0
    west = dst[5] >= "P" or dst[5] == "Z"
    lat = int(digits[0:2]) + float(digits[2:4] + "." + digits[4:6]) / 60
    if not north:
        lat = -lat
    d = ord(info[1]) - 28 + lon_off
    if 180 <= d <= 189:
        d -= 80
    elif 190 <= d <= 199:
        d -= 190
    m = ord(info[2]) - 28
    if m >= 60:
        m -= 60
    h = ord(info[3]) - 28
    lon = d + (m + h / 100) / 60
    if west:
        lon = -lon
    sp, dc, se = ord(info[4]) - 28, ord(info[5]) - 28, ord(info[6]) - 28
    speed = sp * 10 + dc // 10
    if speed >= 800:
        speed -= 800
    course = (dc % 10) * 100 + se
    if course >= 400:
        course -= 400
    out = {"lat": lat, "lon": lon, "symbol": info[7], "table": info[8], "speed_kt": float(speed),
           "course": course, "status": MIC_E_STATUS[msg] if 0 <= msg < 8 else ""}
    rest = info[9:]
    m = re.match(r"^[>\]`' ]?([!-{]{3})\}", rest)
    if m:
        out["alt_m"] = _b91(m.group(1)) - 10000
        rest = rest[m.end():]
    out["comment"] = rest.strip()
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return out


def _weather(s: str) -> dict:
    """Weather fields: wind dir/speed, gust (mph), temp (F), rain (1/100 in), humidity, pressure."""
    wx = {}
    m = re.match(r"(\d{3}|\.{3})/(\d{3}|\.{3})", s)
    if m:
        if m.group(1).isdigit():
            wx["wind_dir"] = int(m.group(1))
        if m.group(2).isdigit():
            wx["wind_mph"] = int(m.group(2))
        s = s[7:]
    names = {"c": "wind_dir", "s": "wind_mph", "g": "gust_mph", "t": "temp_f", "r": "rain_1h_in",
             "p": "rain_24h_in", "P": "rain_midnight_in", "h": "humidity", "b": "pressure_mb"}
    widths = {"c": 3, "s": 3, "g": 3, "t": 3, "r": 3, "p": 3, "P": 3, "h": 2, "b": 5}
    i = 0
    while i < len(s) and s[i] in widths:
        k = s[i]
        w = widths[k]
        val = s[i + 1:i + 1 + w]
        i += 1 + w
        try:
            v = int(val)
        except ValueError:
            continue
        if k in "rpP":
            wx[names[k]] = v / 100
        elif k == "h":
            wx[names[k]] = 100 if v == 0 else v
        elif k == "b":
            wx[names[k]] = v / 10
        else:
            wx[names[k]] = v
    return wx


def parse_aprs(src: str, dst: str, info: str) -> dict:
    """Return a dict with at least 'type'; positions get lat/lon/symbol."""
    out: dict = {"type": "other", "text": info.strip()}
    if not info:
        return out
    dti = info[0]
    body = info[1:]
    if dti in "`'\x1c\x1d":
        p = _mic_e(dst, info)
        if p:
            out.update(p, type="position", text=p.get("comment", ""))
        return out
    if dti in "!=/@":
        if dti in "/@":
            body = body[7:]
        res = _position(body)
        if res:
            p, rest = res
            out.update(p, type="position")
            if p["symbol"] == "_":
                out["weather"] = _weather(rest)
                out["text"] = ""
            else:
                m = re.match(r"(\d{3})/(\d{3})", rest)
                if m and "course" not in p:
                    out["course"], out["speed_kt"] = int(m.group(1)), float(m.group(2))
                    rest = rest[7:]
                out["text"] = rest.strip()
            alt = re.search(r"/A=(-?\d{6})", rest)
            if alt:
                out["alt_m"] = round(int(alt.group(1)) * 0.3048)
        return out
    if dti in ";)":
        name = body[:9] if dti == ";" else re.split(r"[!_]", body, 1)[0]
        rest = body[10 + 7:] if dti == ";" else body[len(name) + 1:]
        res = _position(rest)
        if res:
            p, tail = res
            out.update(p, type="object", name=name.strip(), text=tail.strip())
        return out
    if dti == "_":
        out.update(type="weather", weather=_weather(body[8:]), text="")
        return out
    if dti == ">":
        out.update(type="status", text=body.strip())
        return out
    if dti == ":" and len(body) >= 10 and body[9] == ":":
        out.update(type="message", to=body[:9].strip(), text=body[10:].strip())
        return out
    if info.startswith("$GPRMC") or info.startswith("$GNRMC"):
        f = info.split(",")
        try:
            if f[2] == "A":
                la = int(f[3][:2]) + float(f[3][2:]) / 60
                lo = int(f[5][:3]) + float(f[5][3:]) / 60
                out.update(type="position", lat=-la if f[4] == "S" else la, lon=-lo if f[6] == "W" else lo,
                           table="/", symbol=">", text="")
        except (ValueError, IndexError):
            pass
        return out
    return out


def describe(pkt: dict) -> str:
    """One line for the decoder log."""
    a = pkt.get("aprs", {})
    line = f"{pkt['src']} > {pkt['dst']}"
    if pkt["path"]:
        line += "," + ",".join(pkt["path"])
    t = a.get("type")
    if t in ("position", "object"):
        line += f"  {a['lat']:.4f}, {a['lon']:.4f}"
        if a.get("name"):
            line += f"  object {a['name']}"
        sym = SYMBOLS.get(a.get("symbol", ""), "")
        if sym:
            line += f"  ({sym})"
        if a.get("speed_kt"):
            line += f"  {a['speed_kt'] * 1.15078:.0f} mph"
    wx = a.get("weather")
    if wx:
        bits = []
        if "temp_f" in wx:
            bits.append(f"{wx['temp_f']} F")
        if "humidity" in wx:
            bits.append(f"{wx['humidity']}%")
        if "wind_mph" in wx:
            bits.append(f"wind {wx.get('wind_dir', '?')} at {wx['wind_mph']} mph")
        if "pressure_mb" in wx:
            bits.append(f"{wx['pressure_mb']} mb")
        line += "  weather: " + ", ".join(bits)
    if t == "message":
        line += f"  message to {a['to']}: {a['text']}"
    elif a.get("text"):
        line += f"  {a['text']}"
    return line


class AprsDecoder:
    name = "APRS"

    def __init__(self, fs_in: float, emit=None):
        self.emit = emit or (lambda *a, **k: None)
        self.demod = AfskDemod(fs_in, 1200.0, 1200.0, 2200.0)
        self.hdlc = Hdlc(min_len=15, max_len=330)
        self.packets = 0

    def process(self, discr) -> None:
        for frame in self.hdlc.process(self.demod.process(discr)):
            pkt = parse_ax25(frame)
            if pkt is None:
                continue
            pkt["aprs"] = parse_aprs(pkt["src"], pkt["dst"], pkt["info"])
            self.packets += 1
            self.emit("APRS", describe(pkt), packet=pkt)
