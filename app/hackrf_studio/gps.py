"""Where am I? The receiver's position from a selectable source, updated live when mobile.

Sources:
  manual    the latitude/longitude typed on the Map tab (no updates)
  windows   Windows Location (Settings > Privacy > Location; Wi-Fi based on most PCs, GPS on
            some laptops and tablets) through Qt Positioning
  serial    a USB or serial GPS that sends NMEA sentences (most "GPS dongles"); pick its COM port
  network   NMEA over TCP, e.g. a phone app that shares its GPS on the local network (host:port)

`NmeaParser` is pure Python; `GpsManager` is a QObject that runs the source and emits
`fixChanged(GpsFix)` and `statusChanged(str)` on the GUI thread.
"""
from __future__ import annotations

import math
import queue
import socket
import threading
import time
from dataclasses import dataclass

from PySide6 import QtCore

SOURCES = [("manual", "Typed in (manual)"), ("windows", "Windows Location"),
           ("serial", "USB / serial GPS (NMEA)"), ("network", "NMEA over the network (TCP)")]
BAUD_RATES = [4800, 9600, 19200, 38400, 57600, 115200]
STALE_S = 10.0           # no fix for this long -> "no fix"
# Windows Location only reports when the position changes (Wi-Fi positions hardly ever do),
# so a quiet minute there is normal
STALE_WINDOWS_S = 600.0
NOT_NMEA_S = 6.0         # bytes arriving but no NMEA sentence this long -> probably the wrong baud rate


@dataclass
class GpsFix:
    lat: float
    lon: float
    alt: float | None = None       # metres above sea level
    acc_m: float | None = None     # horizontal accuracy estimate
    speed_ms: float | None = None
    course: float | None = None
    sats: int | None = None
    time: float = 0.0              # local monotonic-ish wall time when received (time.time())
    source: str = ""


def distance_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


# --------------------------------------------------------------------------- NMEA
def _checksum_ok(line: str) -> bool:
    if "*" not in line:
        return True                     # some devices leave it out
    body, _, cs = line[1:].partition("*")
    try:
        want = int(cs[:2], 16)
    except ValueError:
        return False
    got = 0
    for ch in body:
        got ^= ord(ch)
    return got == want


def _coord(val: str, hemi: str) -> float | None:
    if not val or not hemi:
        return None
    try:
        dot = val.index(".")
        deg = float(val[:dot - 2])
        minutes = float(val[dot - 2:])
    except ValueError:
        return None
    d = deg + minutes / 60.0
    return -d if hemi in ("S", "W") else d


class NmeaParser:
    """GGA (position, altitude, satellites, HDOP) + RMC (position, speed, course, validity)."""

    def __init__(self):
        self.fix: GpsFix | None = None
        self._alt = None
        self._sats = None
        self._hdop = None
        self.sentences = 0
        self.bad = 0

    def feed(self, line: str, now: float | None = None) -> GpsFix | None:
        line = line.strip()
        if not line.startswith("$") or len(line) < 7:
            return None
        if not _checksum_ok(line):
            self.bad += 1
            return None
        self.sentences += 1
        f = line.split("*", 1)[0].split(",")
        kind = f[0][3:]
        now = time.time() if now is None else now
        if kind == "GGA" and len(f) >= 10:
            quality = int(f[6]) if f[6].isdigit() else 0
            if quality == 0:
                return None
            lat, lon = _coord(f[2], f[3]), _coord(f[4], f[5])
            self._sats = int(f[7]) if f[7].isdigit() else None
            try:
                self._hdop = float(f[8])
            except ValueError:
                self._hdop = None
            try:
                self._alt = float(f[9])
            except ValueError:
                self._alt = None
            if lat is None or lon is None:
                return None
            return self._emit(lat, lon, now, None, None)
        if kind == "RMC" and len(f) >= 9:
            if f[2] != "A":
                return None
            lat, lon = _coord(f[3], f[4]), _coord(f[5], f[6])
            if lat is None or lon is None:
                return None
            try:
                spd = float(f[7]) * 0.514444
            except ValueError:
                spd = None
            try:
                crs = float(f[8])
            except ValueError:
                crs = None
            return self._emit(lat, lon, now, spd, crs)
        return None

    def _emit(self, lat, lon, now, spd, crs) -> GpsFix:
        old = self.fix
        acc = self._hdop * 5.0 if self._hdop else None      # rough: HDOP x ~5 m UERE
        fix = GpsFix(lat, lon, self._alt, acc,
                     spd if spd is not None else (old.speed_ms if old else None),
                     crs if crs is not None else (old.course if old else None),
                     self._sats, now, "")
        self.fix = fix
        return fix


# --------------------------------------------------------------------------- readers
class _LineReader(threading.Thread):
    """Reads NMEA lines from a serial port or a TCP socket into a queue (reconnects)."""

    def __init__(self, kind: str, target: str, baud: int, out: queue.Queue):
        super().__init__(daemon=True, name=f"gps-{kind}")
        self.kind, self.target, self.baud, self.out = kind, target, baud, out
        self.stop_evt = threading.Event()

    def stop(self):
        self.stop_evt.set()

    def _status(self, text):
        self.out.put(("status", text))

    def run(self):
        while not self.stop_evt.is_set():
            try:
                if self.kind == "serial":
                    self._run_serial()
                else:
                    self._run_tcp()
            except Exception as e:  # noqa: BLE001 - report and retry
                self._status(str(e) if type(e) is ConnectionError and str(e) else f"{type(e).__name__}: {e}")
            if self.stop_evt.wait(3.0):
                break

    def _run_serial(self):
        try:
            import serial  # pyserial
        except ImportError:
            self._status("USB GPS support (pyserial) isn't installed in this copy of the app.")
            self.stop_evt.set()
            return
        try:
            port = serial.Serial(self.target, self.baud, timeout=1.0)
        except serial.SerialException as e:
            text = str(e)
            if "denied" in text.lower() or "busy" in text.lower() or isinstance(e.__context__, PermissionError):
                raise ConnectionError(f"Can't open {self.target}: another program may be using it (close "
                                      "any other GPS or map software). Retrying…") from None
            if "FileNotFound" in text or "cannot find" in text.lower() or "No such file" in text:
                raise ConnectionError(f"{self.target} isn't there: is the GPS plugged in? Retrying…") from None
            raise
        with port:
            self._status(f"Connected to {self.target} at {self.baud} baud, waiting for a fix…")
            buf = b""
            got_bytes = None                  # when bytes first came without a sentence
            while not self.stop_evt.is_set():
                chunk = port.read(512)
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode("ascii", "replace")
                    if text.lstrip().startswith("$"):
                        got_bytes = -1.0      # NMEA is coming: the baud rate is right
                    self.out.put(("line", text))
                buf = buf[-4096:]
                if got_bytes is None:
                    got_bytes = time.monotonic()
                elif got_bytes > 0 and time.monotonic() - got_bytes > NOT_NMEA_S:
                    got_bytes = -1.0
                    self._status(f"Data is arriving on {self.target} but it isn't GPS (NMEA) text: "
                                 "try another baud rate (most USB GPS use 4800 or 9600).")

    def _run_tcp(self):
        host, _, port = self.target.strip().rpartition(":")
        if not host or not port.isdigit():
            host, port = self.target.strip(), "10110"
        host = host.strip("[]")                  # [::1]:10110
        with socket.create_connection((host, int(port)), timeout=5.0) as s:
            s.settimeout(1.0)
            self._status(f"Connected to {host}:{port}, waiting for a fix…")
            buf = b""
            while not self.stop_evt.is_set():
                try:
                    chunk = s.recv(4096)
                except TimeoutError:
                    continue
                if not chunk:
                    raise ConnectionError("the GPS server closed the connection")
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self.out.put(("line", line.decode("ascii", "replace")))
                buf = buf[-4096:]


def serial_ports() -> list[tuple[str, str]]:
    """[(device, description)] of the serial ports present (COM3, ...)."""
    try:
        from serial.tools import list_ports
        return [(p.device, p.description or p.device) for p in sorted(list_ports.comports(), key=lambda p: p.device)]
    except Exception:  # noqa: BLE001
        return []


class GpsManager(QtCore.QObject):
    fixChanged = QtCore.Signal(object)       # GpsFix
    statusChanged = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = "manual"
        self.fix: GpsFix | None = None
        self._reader: _LineReader | None = None
        self._q: queue.Queue = queue.Queue()
        self._parser = NmeaParser()
        self._qt_src = None
        self._last_emit = 0.0
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(250)
        self.status = "Location typed in."

    # ---- control ----------------------------------------------------------------
    def start(self, kind: str, target: str = "", baud: int = 4800):
        self.stop()
        self.kind = kind
        self.fix = None
        self._parser = NmeaParser()
        if kind == "manual":
            self._set_status("Location typed in.")
        elif kind == "windows":
            self._start_windows()
        elif kind in ("serial", "network"):
            if not target:
                self._set_status("Pick a COM port." if kind == "serial" else "Enter host:port.")
                return
            self._q = queue.Queue()
            self._reader = _LineReader(kind, target, int(baud), self._q)
            self._reader.start()
            self._set_status(f"Connecting to {target}…")

    def stop(self):
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        if self._qt_src is not None:
            try:
                self._qt_src.stopUpdates()
            except Exception:  # noqa: BLE001
                pass
            self._qt_src.deleteLater()
            self._qt_src = None

    def _set_status(self, text: str):
        if text != self.status:
            self.status = text
            self.statusChanged.emit(text)

    # ---- Windows Location (Qt Positioning) --------------------------------------
    def _start_windows(self):
        try:
            from PySide6 import QtPositioning
        except ImportError:
            self._set_status("Qt Positioning isn't available in this copy of the app.")
            return
        src = QtPositioning.QGeoPositionInfoSource.createDefaultSource(self)
        if src is None:
            self._set_status("Windows Location isn't available. Turn on Settings > Privacy & security > "
                             "Location (and \"Let desktop apps access your location\").")
            return
        self._qt_src = src
        src.setUpdateInterval(1000)
        src.positionUpdated.connect(self._on_qt_position)
        try:
            src.errorOccurred.connect(lambda err: self._set_status(
                f"Windows Location error ({err.name if hasattr(err, 'name') else err}). Is Location turned on "
                "in Windows Settings > Privacy & security?"))
        except Exception:  # noqa: BLE001
            pass
        src.startUpdates()
        self._set_status("Asking Windows for the location…")

    def _on_qt_position(self, info):
        c = info.coordinate()
        if not c.isValid():
            return
        from PySide6 import QtPositioning
        A = QtPositioning.QGeoPositionInfo.Attribute
        acc = info.attribute(A.HorizontalAccuracy) if info.hasAttribute(A.HorizontalAccuracy) else None
        spd = info.attribute(A.GroundSpeed) if info.hasAttribute(A.GroundSpeed) else None
        crs = info.attribute(A.Direction) if info.hasAttribute(A.Direction) else None
        alt = c.altitude()
        fix = GpsFix(c.latitude(), c.longitude(), None if math.isnan(alt) else alt, acc, spd, crs, None,
                     time.time(), "windows")
        self._new_fix(fix)

    # ---- polling ---------------------------------------------------------------
    def _poll(self):
        n = 0
        while n < 500:
            try:
                kind, val = self._q.get_nowait()
            except queue.Empty:
                break
            n += 1
            if kind == "status":
                self._set_status(val)
            else:
                fix = self._parser.feed(val)
                if fix is not None:
                    fix.source = self.kind
                    self._new_fix(fix)
        stale = STALE_WINDOWS_S if self.kind == "windows" else STALE_S
        if self.kind != "manual" and self.fix is not None and time.time() - self.fix.time > stale:
            self._set_status("No GPS fix right now (last one "
                             f"{int(time.time() - self.fix.time)} s ago).")

    def _new_fix(self, fix: GpsFix):
        self.fix = fix
        extra = []
        if fix.sats:
            extra.append(f"{fix.sats} satellites")
        if fix.acc_m:
            extra.append(f"±{fix.acc_m:.0f} m")
        if fix.speed_ms is not None and fix.speed_ms > 0.5:
            extra.append(f"{fix.speed_ms * 2.23694:.0f} mph")
        self._set_status(f"Fix: {fix.lat:.5f}, {fix.lon:.5f}" + (f" ({', '.join(extra)})" if extra else ""))
        self.fixChanged.emit(fix)
