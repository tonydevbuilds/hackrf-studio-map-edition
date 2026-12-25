"""Self-tests for the phone remote (web server, WebSocket, QR encoder, Qt tab, page).

    python -m pytest -q tests/test_webremote.py      or      python tests/test_webremote.py

QR references come from Nayuki's QR Code generator (the `qrcodegen` reference
library, byte mode, ECC M, boost off): one full version-1 matrix plus SHA-256
digests of larger symbols (versions 2, 4, 8 and 10, auto and fixed masks).
The page smoke test runs headless Chromium through Node's Playwright when it is
installed and is skipped otherwise.
"""
import base64
import hashlib
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hackrf_studio import webremote as W  # noqa: E402

PIN = "482915"


# ------------------------------------------------------------------ helpers
def make_server(**kw):
    kw.setdefault("pin", PIN)
    srv = W.RemoteServer(None, port=0, host="127.0.0.1", **kw)
    srv.start()
    return srv


def request(srv, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    h = {"Host": host or f"127.0.0.1:{srv.port}"}
    h.update(headers or {})
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    out = (r.status, {k.lower(): v for k, v in r.getheaders()}, data)
    c.close()
    return out


def raw_get(srv, path):
    s = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\nConnection: close\r\n\r\n".encode())
    data = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
    s.close()
    return int(data.split(b" ", 2)[1])


def login(srv, pin=PIN):
    st, h, body = request(srv, "POST", "/api/login", json.dumps({"pin": pin}),
                          {"Content-Type": "application/json"})
    return st, h, body


def cookie_of(srv):
    st, h, _ = login(srv)
    assert st == 200, st
    return h["set-cookie"].split(";", 1)[0]


class WS:
    def __init__(self, srv, cookie=None, origin="same", key=None):
        self.sock = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
        self.key = key or base64.b64encode(os.urandom(16)).decode()
        host = f"127.0.0.1:{srv.port}"
        lines = ["GET /ws HTTP/1.1", f"Host: {host}", "Upgrade: websocket", "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {self.key}", "Sec-WebSocket-Version: 13"]
        if origin == "same":
            lines.append(f"Origin: http://{host}")
        elif origin:
            lines.append(f"Origin: {origin}")
        if cookie:
            lines.append(f"Cookie: {cookie}")
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        self.buf = b""
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            self.buf += chunk
        head, _, self.buf = self.buf.partition(b"\r\n\r\n")
        self.head = head.decode("latin-1")
        self.status = int(self.head.split(" ", 2)[1])

    def send(self, opcode, payload=b"", fin=True, mask=True):
        if isinstance(payload, str):
            payload = payload.encode()
        n = len(payload)
        b0 = (0x80 if fin else 0) | opcode
        if n < 126:
            hdr = struct.pack("!BB", b0, (0x80 if mask else 0) | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", b0, (0x80 if mask else 0) | 126, n)
        else:
            hdr = struct.pack("!BBQ", b0, (0x80 if mask else 0) | 127, n)
        if mask:
            key = os.urandom(4)
            payload = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
            hdr += key
        self.sock.sendall(hdr + payload)

    def send_json(self, obj):
        self.send(1, json.dumps(obj))

    def _read(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self, timeout=3.0):
        self.sock.settimeout(timeout)
        b0, b1 = self._read(2)
        assert not b1 & 0x80, "server frames must not be masked"
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack("!H", self._read(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self._read(8))[0]
        return bool(b0 & 0x80), b0 & 0x0F, self._read(n)

    def recv_until(self, pred, timeout=3.0):
        end = time.time() + timeout
        while time.time() < end:
            fin, op, data = self.recv(max(0.05, end - time.time()))
            if pred(op, data):
                return op, data
        raise AssertionError("expected frame not received")

    def recv_json(self, typ, timeout=3.0):
        op, data = self.recv_until(lambda op, d: op == 1 and json.loads(d).get("type") == typ, timeout)
        return json.loads(data)

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


# ------------------------------------------------------------------ QR
QR_V1_HACKRF = ['1fc27f', '104741', '175e5d', '175b5d', '175f5d', '105141', '1fd57f', '001b00', '17c17c',
                '1f8525', '17769e', '0e1c3c', '15de91', '001fe5', '1fc96a', '1057fd', '175902', '175d30',
                '175688', '10443c', '1fd6aa']
QR_REFS = [   # (data, version, mask, expected version, sha256 of the row-major '0'/'1' string)
    (b"http://192.168.1.23:8765", None, None, 2, "946589e3d06bd1679af1152a9d1feb1a2b7a935761b737c1c5be69c0130acb1a"),
    (b"http://10.0.0.5:8765", None, None, 2, "0b52ac9f89a6591a9d32a9be094eaa6e6abd401d002fda1bb631cfe1e13eb101"),
    (("http://192.168.100.200:8765/?" + "x" * 120).encode(), None, None, 8,
     "75dbc21794c8c684673a941caaad858e1ab7bf03488aef0e5b2b60ef648e79a7"),
    (b"A" * 200, None, None, 10, "4b344a6fe1279f3ae09578d756ce0760d7ce203b56393f04d8411619d3f43f11"),
    (b"remote", 4, 5, 4, "4e5de9f25e7b60c8e544410ae8ddc33b61b35d2c9473d44d14481d442b9c6f98"),
    (b"http://[fe80::1]:8765", None, None, 2, "87ccc0a208f9661038406be8b32e5bb41928ea42cc6ae8da45f5888313be77be"),
]


def _bits(m):
    return "".join("1" if x else "0" for row in m for x in row)


def test_qr_reference_v1():
    m = W.qr_matrix("hackrf")
    assert len(m) == 21
    rows = [format(int("".join("1" if x else "0" for x in row), 2), "06x") for row in m]
    assert rows == QR_V1_HACKRF, rows


def test_qr_reference_digests():
    for data, v, mask, want_v, digest in QR_REFS:
        m = W.qr_matrix(data, version=v, mask=mask)
        assert len(m) == 17 + 4 * want_v, (data, len(m))
        assert hashlib.sha256(_bits(m).encode()).hexdigest() == digest, data


def test_qr_format_and_limits():
    assert W._qr_format_bits("M", 0) == 0x5412    # ISO 18004 table C.1: M, mask 0 -> 101010000010010
    assert W._qr_format_bits("L", 0) == 0x77C4    # L, mask 0 -> 111011111000100
    assert W._qr_format_bits("L", 4) == 0b110011000101111
    assert W._qr_format_bits("H", 7) == 0b000100000111011
    assert W._qr_version_bits(7) == 0x07C94       # ISO 18004 table D.1
    assert W._qr_version_bits(10) == 0x0A4D3
    try:
        W.qr_matrix(b"x" * 214)
    except ValueError:
        pass
    else:
        raise AssertionError("214 bytes must not fit version 10-M")
    assert len(W.qr_matrix(b"x" * 213)) == 57
    svg = W.qr_svg("http://192.168.1.2:8765")
    assert svg.startswith("<svg") and "path" in svg


# ------------------------------------------------------------------ HTTP / login
def test_login_wrong_and_right():
    srv = make_server()
    try:
        st, h, body = login(srv, "000000")
        assert st == 403 and "set-cookie" not in h
        st, h, body = login(srv)
        assert st == 200 and json.loads(body)["ok"] is True
        c = h["set-cookie"]
        assert "HttpOnly" in c and "SameSite=Strict" in c and "Path=/" in c, c
        tok = c.split(";", 1)[0].split("=", 1)[1]
        assert len(tok) == 32 and int(tok, 16) >= 0                 # 128 random bits, hex
        st, _, body = request(srv, "GET", "/api/session", headers={"Cookie": c.split(";", 1)[0]})
        assert st == 200 and json.loads(body)["control"] is True
        st, _, _ = request(srv, "POST", "/api/login", "not json", {"Content-Type": "application/json"})
        assert st == 400
        st, _, _ = request(srv, "POST", "/api/login", "x" * 5000)
        assert st == 413
        st, _, _ = request(srv, "POST", "/api/login", json.dumps({"pin": PIN}),
                           {"Origin": "http://evil.example"})
        assert st == 403
    finally:
        srv.stop()


def test_qr_pairing_code_logs_in_once():
    srv = make_server()
    try:
        code = srv.new_pair_code()
        st, h, body = request(srv, "POST", "/api/pair", json.dumps({"pair": code}),
                              {"Content-Type": "application/json"})
        assert st == 200 and json.loads(body)["ok"] and "set-cookie" in h
        st, h, _ = request(srv, "POST", "/api/pair", json.dumps({"pair": code}),
                           {"Content-Type": "application/json"})
        assert st == 403 and "set-cookie" not in h            # single use
        srv.new_pair_code()
        st, _, _ = request(srv, "POST", "/api/pair", json.dumps({"pair": code}),
                           {"Content-Type": "application/json"})
        assert st in (403, 429)                                # an old code never works
        srv._pair_code = ("abc", 0.0)                          # expired
        st, _, _ = request(srv, "POST", "/api/pair", json.dumps({"pair": "abc"}),
                           {"Content-Type": "application/json"})
        assert st in (403, 429)
    finally:
        srv.stop()


def test_login_rate_limit():
    srv = make_server()
    try:
        for _ in range(srv.LOGIN_MAX_FAILS):
            assert login(srv, "111111")[0] == 403
        st, h, body = login(srv)                     # locked: even the right PIN waits
        assert st == 429 and int(h["retry-after"]) >= 1, (st, h)
        assert json.loads(body)["retry"] > 0
        srv._lock_until.clear()                      # lock-out elapsed
        assert login(srv)[0] == 200
        assert srv._fails.get("127.0.0.1") is None   # success resets the count
    finally:
        srv.stop()


def test_cookie_required():
    srv = make_server()
    try:
        assert request(srv, "GET", "/api/session")[0] == 401
        assert request(srv, "GET", "/api/presets")[0] == 401
        assert request(srv, "GET", "/api/trackers")[0] == 401
        st, h, _ = request(srv, "GET", "/map")
        assert st == 303 and h["location"] == "/"
        assert request(srv, "GET", "/leaflet/leaflet.js")[0] == 401
        assert request(srv, "GET", "/api/session", headers={"Cookie": W.COOKIE + "=" + "ab" * 16})[0] == 401
        ck = cookie_of(srv)
        srv.push_presets([{"name": "Weather", "freq": 162.55e6, "mode": "NFM", "group": "WX"},
                          {"name": "bad", "freq": "x"}])
        st, _, body = request(srv, "GET", "/api/presets", headers={"Cookie": ck})
        assert st == 200 and json.loads(body) == [{"name": "Weather", "freq": 162.55e6, "mode": "NFM", "group": "WX"}]
        assert request(srv, "GET", "/map", headers={"Cookie": ck})[0] == 200
        assert request(srv, "GET", "/leaflet/leaflet.js", headers={"Cookie": ck})[0] == 200
        srv.push_trackers({"aircraft": [{"icao": "abc123", "lat": 40.0, "lon": -75.0, "altitude": float("nan")}]})
        st, _, body = request(srv, "GET", "/api/trackers", headers={"Cookie": ck})
        assert st == 200 and json.loads(body)["aircraft"][0]["altitude"] is None
        st, h, _ = request(srv, "POST", "/api/logout", "", {"Cookie": ck})
        assert st == 200 and "Max-Age=0" in h["set-cookie"]
        assert request(srv, "GET", "/api/session", headers={"Cookie": ck})[0] == 401
    finally:
        srv.stop()


def test_session_expiry():
    srv = make_server()
    try:
        ck = cookie_of(srv)
        tok = ck.split("=", 1)[1]
        srv._sessions[tok] = time.monotonic() - 1
        assert request(srv, "GET", "/api/session", headers={"Cookie": ck})[0] == 401
    finally:
        srv.stop()


def test_static_allowlist_and_headers():
    srv = make_server()
    try:
        st, h, body = request(srv, "GET", "/")
        assert st == 200 and b"<title>HackRF Studio Remote</title>" in body
        csp = h["content-security-policy"]
        assert "script-src 'self'" in csp and "default-src 'self'" in csp
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
        assert request(srv, "GET", "/remote.js")[0] == 200
        assert request(srv, "GET", "/remote.css")[0] == 200
        for p in ("/../webremote.py", "/%2e%2e/webremote.py", "/web/remote.html", "/remote.html",
                  "/leaflet/../../webremote.py", "/leaflet/images/../../../app.py", "/presets.json",
                  "//etc/passwd", "/map.html", "/..%2fwebremote.py", "/leaflet/", "/C:/Windows/win.ini"):
            assert raw_get(srv, p) == 404, p
        assert request(srv, "GET", "/", host="evil.example.com")[0] == 421     # DNS rebinding guard
        assert request(srv, "GET", "/", host="localhost.evil.com")[0] == 421
        assert request(srv, "GET", "/", host=f"localhost:{srv.port}")[0] == 200
        assert srv._host_ok(socket.gethostname().split(".")[0].lower() + ".local:8765")
    finally:
        srv.stop()


# ------------------------------------------------------------------ WebSocket
def test_ws_handshake():
    srv = make_server()
    try:
        ck = cookie_of(srv)
        ws = WS(srv)                                       # no cookie
        assert ws.status == 401
        ws.close()
        ws = WS(srv, ck, origin="http://evil.example")     # cross-site
        assert ws.status == 403
        ws.close()
        ws = WS(srv, ck, origin=None)                      # no Origin at all
        assert ws.status == 403
        ws.close()
        ws = WS(srv, ck, key="short")
        assert ws.status == 400
        ws.close()
        ws = WS(srv, ck)
        assert ws.status == 101, ws.head
        acc = base64.b64encode(hashlib.sha1(ws.key.encode() + W.WS_GUID).digest()).decode()
        assert f"Sec-WebSocket-Accept: {acc}" in ws.head
        ws.close()
        ws = WS(srv, ck, key="dGhlIHNhbXBsZSBub25jZQ==")   # RFC 6455 section 1.3 example
        assert "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in ws.head, ws.head
        hello = ws.recv_json("hello")
        assert hello["control"] is True and "NFM" in hello["modes"]
        assert srv.clients() == 1
        ws.close()
        t = time.time() + 3
        while srv.clients() and time.time() < t:
            time.sleep(0.02)
        assert srv.clients() == 0
    finally:
        srv.stop()


def test_ws_frames():
    srv = make_server()
    try:
        ck = cookie_of(srv)
        ws = WS(srv, ck)
        ws.recv_json("hello")
        # ping -> pong with the same payload
        ws.send(9, b"abc")
        op, data = ws.recv_until(lambda op, d: op == 10)
        assert data == b"abc"
        # fragmented text message (3 frames, a ping in between) -> one command
        msg = json.dumps({"cmd": "tune", "freq": 146.52e6}).encode()
        ws.send(1, msg[:5], fin=False)
        ws.send(9, b"x")
        ws.send(0, msg[5:12], fin=False)
        ws.send(0, msg[12:], fin=True)
        ws.recv_until(lambda op, d: op == 10)
        time.sleep(0.1)
        assert srv.take_commands() == [{"cmd": "tune", "freq": 146.52e6}]
        assert srv.take_commands() == []
        # application-level ping
        ws.send_json({"cmd": "ping", "t": 5})
        assert ws.recv_json("pong")["t"] == 5
        # close handshake: server echoes a close frame
        ws.send(8, struct.pack("!H", 1000))
        op, data = ws.recv_until(lambda op, d: op == 8)
        assert struct.unpack("!H", data[:2])[0] == 1000
        ws.close()
        # unmasked client frame -> protocol error 1002
        ws = WS(srv, ck)
        ws.recv_json("hello")
        ws.send(1, b'{"cmd":"ping"}', mask=False)
        op, data = ws.recv_until(lambda op, d: op == 8)
        assert struct.unpack("!H", data[:2])[0] == 1002
        ws.close()
        # oversize message -> 1009
        ws = WS(srv, ck)
        ws.recv_json("hello")
        ws.send(1, b"x" * 20000)
        op, data = ws.recv_until(lambda op, d: op == 8)
        assert struct.unpack("!H", data[:2])[0] == 1009
        ws.close()
        # continuation without a start -> 1002; invalid UTF-8 -> 1007
        ws = WS(srv, ck)
        ws.recv_json("hello")
        ws.send(0, b"abc")
        assert struct.unpack("!H", ws.recv_until(lambda op, d: op == 8)[1][:2])[0] == 1002
        ws.close()
        ws = WS(srv, ck)
        ws.recv_json("hello")
        ws.send(1, b"\xff\xfe")
        assert struct.unpack("!H", ws.recv_until(lambda op, d: op == 8)[1][:2])[0] == 1007
        ws.close()
    finally:
        srv.stop()


def test_ws_client_limit():
    srv = make_server(max_clients=2)
    try:
        ck = cookie_of(srv)
        a, b = WS(srv, ck), WS(srv, ck)
        assert a.status == 101 and b.status == 101
        c = WS(srv, ck)
        assert c.status == 503
        for w in (a, b, c):
            w.close()
    finally:
        srv.stop()


def test_spectrum_frames_throttled():
    srv = make_server(fps=10, bins=512)
    try:
        # cheap with nobody connected
        srv.push_spectrum(np.zeros(4096), 100e6, 10e6)
        ws = WS(srv, cookie_of(srv))
        ws.recv_json("hello")
        psd = np.full(4096, -100.0)
        psd[1000] = -20.0
        t0 = time.time()
        while time.time() - t0 < 1.0:
            srv.push_spectrum(psd, 100e6, 10e6)
            time.sleep(0.002)
        frames = []
        try:
            while True:
                op, data = ws.recv_until(lambda op, d: op == 2 and d[0] == 1, timeout=0.3)
                frames.append(data)
        except (AssertionError, socket.timeout, OSError):
            pass
        assert 7 <= len(frames) <= 12, len(frames)
        typ, ver, n, center, fs, off, step = struct.unpack("<BBHddff", frames[-1][:28])
        q = np.frombuffer(frames[-1][28:], np.uint8)
        assert (typ, ver, n, center, fs) == (1, 1, 512, 100e6, 10e6) and q.size == 512
        db = off + q * step
        assert abs(db.max() - -20.0) <= 0.5 and abs(np.median(db) - -100.0) <= 0.5
        assert int(np.argmax(db)) == 1000 // 8                         # peak-hold kept the spike
        ws.close()
    finally:
        srv.stop()


def test_encode_spectrum_edge_cases():
    f = W.encode_spectrum(np.array([-50.0, np.nan, np.inf, -60.0]), 1e6, 2e6, bins=1024)
    n = struct.unpack("<BBHddff", f[:28])[2]
    assert n == 4
    f = W.encode_spectrum(np.linspace(-200, 50, 3000), 1e6, 2e6, bins=1000)
    _, _, n, _, _, off, step, = struct.unpack("<BBHddff", f[:28])
    q = np.frombuffer(f[28:], np.uint8)
    assert n == 1000 and q.max() == 255 and abs(off + 255 * step - 50) < 1.5


def test_validate_command():
    v = W.validate_command
    recv = ("adsb", "ais")
    assert v({"cmd": "tune", "freq": 100e6}) == {"cmd": "tune", "freq": 100e6}
    for bad in ({"cmd": "tune", "freq": 0.5e6}, {"cmd": "tune", "freq": 7e9}, {"cmd": "tune", "freq": "1e8"},
                {"cmd": "tune", "freq": True}, {"cmd": "tune", "freq": float("nan")}, {"cmd": "tune"},
                {"cmd": "mode", "mode": "XYZ"}, {"cmd": "gain"}, {"cmd": "gain", "lna": 50},
                {"cmd": "gain", "amp": 1}, {"cmd": "radio", "on": "yes"}, {"cmd": "receiver", "name": "evil", "on": True},
                {"cmd": "receiver", "name": "adsb"}, {"cmd": "shell", "x": 1}, {"freq": 1e8}, [1, 2], "tune",
                {"cmd": "preset", "freq": 1e8, "mode": "BAD"}, {"cmd": "bw", "bw": 1e9}):
        assert v(bad, receivers=recv) is None, bad
    assert v({"cmd": "gain", "lna": 13, "vga": 21, "amp": True}) == {"cmd": "gain", "lna": 16, "vga": 22, "amp": True}
    assert v({"cmd": "mode", "mode": "USB"}) == {"cmd": "mode", "mode": "USB"}
    assert v({"cmd": "receiver", "name": "ais", "on": False}, receivers=recv) == {"cmd": "receiver", "name": "ais", "on": False}
    assert v({"cmd": "preset", "freq": 162.55e6, "mode": "NFM", "name": "x" * 500}) == \
        {"cmd": "preset", "freq": 162.55e6, "mode": "NFM", "name": "x" * 120}
    assert v({"cmd": "radio", "on": True, "extra": "ignored"}) == {"cmd": "radio", "on": True}


def test_commands_queued_and_validated_over_ws():
    srv = make_server()
    try:
        srv.push_state({"freq": 100e6, "receivers": {"adsb": False, "ais": True}, "modes": ["NFM", "AM"]})
        ws = WS(srv, cookie_of(srv))
        hello = ws.recv_json("hello")
        assert hello["modes"] == ["NFM", "AM"]
        ws.send_json({"cmd": "receiver", "name": "adsb", "on": True})
        ws.send_json({"cmd": "receiver", "name": "rm -rf", "on": True})
        assert ws.recv_json("error")["msg"]
        ws.send_json({"cmd": "mode", "mode": "WFM"})              # not in this app's list
        ws.recv_json("error")
        ws.send_json({"cmd": "mode", "mode": "AM"})
        ws.send(1, "not json")
        ws.send_json({"cmd": "gain", "vga": 30})
        time.sleep(0.2)
        assert srv.take_commands() == [{"cmd": "receiver", "name": "adsb", "on": True},
                                       {"cmd": "mode", "mode": "AM"}, {"cmd": "gain", "vga": 30}]
        # flood: the per-client token bucket caps the burst
        for _ in range(100):
            ws.send_json({"cmd": "tune", "freq": 100e6})
        time.sleep(0.3)
        n = len(srv.take_commands())
        assert 25 <= n <= 45, n
        ws.close()
    finally:
        srv.stop()


def test_view_only_blocks_commands():
    srv = make_server(allow_control=False)
    try:
        ck = cookie_of(srv)
        assert json.loads(request(srv, "GET", "/api/session", headers={"Cookie": ck})[2])["control"] is False
        ws = WS(srv, ck)
        assert ws.recv_json("hello")["control"] is False
        ws.send_json({"cmd": "tune", "freq": 100e6})
        assert "View only" in ws.recv_json("error")["msg"]
        ws.send_json({"cmd": "audio", "on": True})              # listening is fine
        time.sleep(0.1)
        assert srv.take_commands() == [] and srv.audio_listeners() == 1
        srv.set_allow_control(True)
        assert ws.recv_json("hello")["control"] is True
        ws.send_json({"cmd": "tune", "freq": 100e6})
        time.sleep(0.1)
        assert srv.take_commands() == [{"cmd": "tune", "freq": 100e6}]
        ws.close()
    finally:
        srv.stop()


def test_audio_frames():
    srv = make_server()
    try:
        ws = WS(srv, cookie_of(srv))
        ws.recv_json("hello")
        tone = (0.5 * np.sin(2 * np.pi * 1000 * np.arange(4800) / 48000)).astype(np.float32)
        srv.push_audio(tone, 48000)                            # nobody listening: dropped
        ws.send_json({"cmd": "audio", "on": True})
        t = time.time() + 2
        while srv.audio_listeners() == 0 and time.time() < t:
            time.sleep(0.01)
        for _ in range(3):
            srv.push_audio(tone, 48000)
        got = []
        for _ in range(3):
            op, data = ws.recv_until(lambda op, d: op == 2 and d[0] == 2)
            typ, ver, _, rate = struct.unpack("<BBHI", data[:8])
            assert (typ, ver, rate) == (2, 1, 16000)
            got.append(np.frombuffer(data[8:], "<i2"))
        assert all(len(g) == 1600 for g in got)
        pcm = np.concatenate(got)[200:] / 32768.0
        assert 0.45 < np.max(np.abs(pcm)) < 0.55
        spec = np.abs(np.fft.rfft(pcm * np.hanning(len(pcm))))
        assert abs(np.argmax(spec) * 16000 / len(pcm) - 1000) < 20
        ws.send_json({"cmd": "audio", "on": False})
        time.sleep(0.1)
        assert srv.audio_listeners() == 0
        ws.close()
    finally:
        srv.stop()


def test_state_push_and_pin_change():
    srv = make_server()
    try:
        ck = cookie_of(srv)
        ws = WS(srv, ck)
        ws.recv_json("hello")
        srv.push_state({"freq": 145.5e6, "mode": "NFM", "running": True, "status": "<b>hi</b>",
                        "level": np.float32(-40.5)})
        st = ws.recv_json("state")["state"]
        assert st["freq"] == 145.5e6 and st["status"] == "<b>hi</b>" and st["level"] == -40.5
        srv.push_state({"freq": 145.5e6})                           # unchanged: not resent
        srv.push_state({"mode": "AM"})
        st = ws.recv_json("state", timeout=1.0)["state"]
        assert st["mode"] == "AM" and st["freq"] == 145.5e6        # merged
        srv.set_pin("99887766")
        op, data = ws.recv_until(lambda op, d: op == 8)
        assert struct.unpack("!H", data[:2])[0] == 4001
        assert request(srv, "GET", "/api/session", headers={"Cookie": ck})[0] == 401
        assert login(srv, PIN)[0] == 403 and login(srv, "99887766")[0] == 200
        ws.close()
    finally:
        srv.stop()


def test_stop_and_restart_frees_port():
    srv = make_server()
    port = srv.port
    ws = WS(srv, cookie_of(srv))
    srv.stop()
    assert not srv.running
    srv2 = W.RemoteServer(None, port=port, host="127.0.0.1", pin=PIN)
    srv2.start()
    try:
        assert request(srv2, "GET", "/")[0] == 200
    finally:
        srv2.stop()
        ws.close()
    assert W.local_ipv4_addresses() is not None
    assert srv.urls() == [f"http://127.0.0.1:{port}"]


# ------------------------------------------------------------------ Qt tab
def test_remote_view_qt():
    from PySide6 import QtCore, QtWidgets
    from hackrf_studio.remote_view import RemoteView
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import tempfile
    d = tempfile.mkdtemp()
    try:
        s = QtCore.QSettings(os.path.join(d, "t.ini"), QtCore.QSettings.IniFormat)
        v = RemoteView(s)
        pin = s.value("remote/pin")
        assert pin and len(pin) == 6 and pin.isdigit()
        got = []
        v.startRequested.connect(lambda d: got.append(("start", d)))
        v.stopRequested.connect(lambda: got.append(("stop",)))
        v.pinChanged.connect(lambda p: got.append(("pin", p)))
        v.toggle.setChecked(True)
        assert got[0] == ("start", {"port": 8765, "host": "0.0.0.0", "pin": pin, "allow_control": True})
        v.set_running(True, ["http://192.168.1.23:8765"])
        assert v.url_list.count() == 1 and not v.qr.pixmap().isNull()
        assert not v.port.isEnabled()
        v.set_clients(2)
        assert "2" in v.clients_lbl.text()
        v.toggle.setChecked(False)
        assert got[-1] == ("stop",)
        v.set_running(False, [])
        v.pin_edit.setText("12")
        v.pin_edit.editingFinished.emit()
        assert s.value("remote/pin") == pin and v.pin_edit.text() == pin   # too short: refused
        v._regen_pin()
        assert s.value("remote/pin") == v.pin_edit.text() and len(v.pin_edit.text()) == 6
        v.allow.setChecked(False)
        assert s.value("remote/allow_control") == "false"
        v.set_error("Port 8765 is in use")
        assert not v.toggle.isChecked() and not v.error_lbl.isHidden()
        v2 = RemoteView(s)                                       # settings persisted
        assert v2.settings_dict()["allow_control"] is False and v2.settings_dict()["pin"] == s.value("remote/pin")
        v.deleteLater()
        v2.deleteLater()
        app.processEvents()
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ page in headless Chromium
_NODE_SCRIPT = r"""
const { chromium } = require('playwright');
(async () => {
  const base = 'http://127.0.0.1:' + process.env.PORT;
  const out = { errors: [] };
  const browser = await chromium.launch();
  try {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true });
    const page = await ctx.newPage();
    page.on('pageerror', (e) => out.errors.push('pageerror: ' + e.message));
    // the session probe (401) and the wrong-PIN try (403) are expected
    page.on('console', (m) => { if (m.type() === 'error' && !/status of 40[13]/.test(m.text())) out.errors.push('console: ' + m.text()); });
    page.on('request', (r) => { if (!r.url().startsWith(base)) out.errors.push('external request: ' + r.url()); });
    await page.goto(base + '/');
    await page.waitForSelector('#pin', { state: 'visible' });
    await page.fill('#pin', '000000');
    await page.click('#loginBtn');
    await page.waitForFunction(() => document.getElementById('loginMsg').textContent.length > 0);
    out.wrongMsg = await page.textContent('#loginMsg');
    await page.fill('#pin', process.env.PIN);
    await page.click('#loginBtn');
    await page.waitForSelector('#main:not(.hidden)');
    await page.waitForFunction(() => window.__remoteFrames >= 5, null, { timeout: 10000 });
    await page.waitForFunction(() => document.getElementById('freq').textContent.includes('145.500'));
    out.freq = await page.textContent('#freq');
    out.specInk = await page.evaluate(() => {
      const c = document.getElementById('spec'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 200 && d[i + 1] > 150) n++; return n;  // yellow trace
    });
    out.wfInk = await page.evaluate(() => {
      const c = document.getElementById('wf'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 60) n++; return n;
    });
    await page.click('[data-step="1"]');
    await page.fill('#freqIn', '162.55');
    await page.click('#freqForm button');
    const box = await page.locator('#spec').boundingBox();
    await page.mouse.click(box.x + box.width * 0.75, box.y + box.height / 2);
    await page.click('#modes button[data-mode="AM"]');
    await page.waitForSelector('#presets .item');
    out.presetText = await page.textContent('#presets');
    out.injected = await page.evaluate(() => document.querySelectorAll('#presets img, #receivers img').length);
    await page.fill('#search', 'weather');
    out.presetCount = await page.locator('#presets .item').count();
    await page.click('#presets .item');
    await page.waitForSelector('#receivers button');
    await page.click('#receivers button');
    await page.click('#audioBtn');
    await page.click('#snapBtn');
    await page.click('#mysteryBtn');
    await page.locator('#macros button').nth(1).click();
    await page.click('#nightBtn');
    out.extras = await page.evaluate(() => ['mystery', 'macros', 'nightText'].map((i) => document.getElementById(i).textContent));
    out.injected += await page.evaluate(() => document.querySelectorAll('#macros img').length);
    await page.waitForTimeout(600);
    out.audioBtn = await page.textContent('#audioBtn');
    const map = await ctx.newPage();
    map.on('pageerror', (e) => out.errors.push('map pageerror: ' + e.message));
    map.on('request', (r) => { if (!r.url().startsWith(base)) out.errors.push('external request: ' + r.url()); });
    await map.goto(base + '/map');
    await map.waitForFunction(() => document.getElementById('counts').textContent.includes('aircraft'));
    out.mapCounts = await map.textContent('#counts');
    out.mapLabel = await map.evaluate(() => Array.from(document.querySelectorAll('.lbl')).map((e) => e.textContent).join('|'));
    out.mapInjected = await map.evaluate(() => document.querySelectorAll('.lbl img').length);
    await page.waitForTimeout(300);
  } catch (e) {
    out.errors.push('exception: ' + e.message);
  } finally {
    await browser.close();
  }
  console.log(JSON.stringify(out));
})();
"""


def _have_playwright():
    if not shutil.which("node"):
        return False
    r = subprocess.run(["node", "-e", "require('playwright')"], capture_output=True, timeout=30)
    return r.returncode == 0


def test_page_in_headless_chromium():
    if not _have_playwright():
        print("skip  test_page_in_headless_chromium (no node/playwright)")
        return
    srv = make_server()
    stop = threading.Event()
    srv.push_state({"freq": 145.5e6, "mode": "NFM", "bw": 12.5e3, "lna": 16, "vga": 20, "amp": False,
                    "running": True, "status": "Listening", "receivers": {"adsb": False},
                    "macros": ["Quiet", "<img src=x>Night"], "mystery": "100.1000 MHz: probably radio",
                    "night": {"on": True, "until": "7:00 AM", "text": "Heard 6 aircraft."},
                    "receiver_labels": {"adsb": "ADS-B <img src=x onerror=alert(1)>"}})
    srv.push_presets([{"name": "NOAA weather <img src=x onerror=alert(1)>", "freq": 162.55e6, "mode": "NFM",
                       "group": "Weather"}, {"name": "2 m calling", "freq": 146.52e6, "mode": "NFM", "group": "Ham"}])
    srv.push_trackers({"aircraft": [{"icao": "a1b2c3", "callsign": "<img src=x>UAL1", "lat": 40.0, "lon": -75.0}],
                       "home": {"lat": 40.1, "lon": -75.1}})

    def feed():
        rng = np.random.default_rng(1)
        while not stop.is_set():
            psd = -100 + 3 * rng.standard_normal(2048)
            psd[1500:1510] = -40
            srv.push_spectrum(psd, 145.5e6, 2e6)
            srv.push_audio((0.2 * np.sin(np.arange(1600) * 0.2)).astype(np.float32), 16000)
            time.sleep(0.03)
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        env = dict(os.environ, PORT=str(srv.port), PIN=PIN)
        r = subprocess.run(["node", "-e", _NODE_SCRIPT], capture_output=True, text=True, timeout=90, env=env)
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert not out["errors"], out["errors"]
        assert out["wrongMsg"] == "Wrong PIN"
        assert "145.500" in out["freq"]
        assert out["specInk"] > 100 and out["wfInk"] > 1000, out
        assert "<img src=x onerror=alert(1)>" in out["presetText"] and out["injected"] == 0
        assert out["presetCount"] == 1
        assert "Stop listening" in out["audioBtn"]
        assert "1 aircraft" in out["mapCounts"] and "<img src=x>UAL1" in out["mapLabel"] and out["mapInjected"] == 0
        cmds = srv.take_commands()
        names = [c["cmd"] for c in cmds]
        assert {"cmd": "tune", "freq": 145.5125e6} in cmds, cmds        # + one 12.5 kHz step
        assert {"cmd": "tune", "freq": 162.55e6} in cmds, cmds
        taps = [c["freq"] for c in cmds if c["cmd"] == "tune" and c["freq"] not in (145.5125e6, 162.55e6)]
        assert taps and abs(taps[0] - 146.0e6) < 20e3, taps              # 3/4 across 144.5-146.5 MHz
        assert {"cmd": "mode", "mode": "AM"} in cmds
        assert any(c["cmd"] == "preset" and c["freq"] == 162.55e6 and c["mode"] == "NFM" for c in cmds)
        assert {"cmd": "receiver", "name": "adsb", "on": True} in cmds, names
        for c in ({"cmd": "snap"}, {"cmd": "mystery"}, {"cmd": "night", "on": False},
                  {"cmd": "macro", "index": 1, "name": "<img src=x>Night"}):
            assert c in cmds, (c, cmds)
        assert "probably radio" in out["extras"][0] and "Quiet" in out["extras"][1], out["extras"]
        assert out["extras"][2] == "Running until 7:00 AM. Heard 6 aircraft."
        assert srv.audio_listeners() == 0      # the browser closed
    finally:
        stop.set()
        t.join(1)
        srv.stop()


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t:.1f} s)")
    print(f"all passed in {time.time() - t0:.1f} s")
