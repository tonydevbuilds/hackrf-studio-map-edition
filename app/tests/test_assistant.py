"""The help assistant: the guide's answers, that every button it offers exists, the download and the small AI's server."""
import hashlib
import http.server
import io
import os
import re
import sys
import tempfile
import threading
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from hackrf_studio import localai, transmit, txlaw
from hackrf_studio.assistant import Context, Guide, words
from hackrf_studio.assistant_topics import CALLS, PAGES, TOPICS
from hackrf_studio.localai import Cancelled, LocalAIError, Part, Server, Store

G = Guide()
CTX = Context(462.5625e6, "NFM", True)


# ------------------------------------------------------------------------------ the guide
def test_common_questions_find_the_right_topic():
    want = {"how do I pick up weather fax": "wefax", "how do I see planes": "adsb", "how can I hear the cops": "police",
            "what's flying over my house": "adsb", "there's no sound": "nosound", "it keeps freezing": "stuck",
            "my radio isn't working": "notfound", "why is there a line in the middle": "spike",
            "decode pagers": "pagers", "how do I read my electric meter": "meters", "tire pressure": "sensors",
            "how do I clone my key fob": "fob", "make the text bigger": "looks", "truckers": "cb", "wifi": "hotspots",
            "how do I transmit": "transmit", "send my garage remote from a flipper file": "txremote",
            "find hidden cameras": "cameras", "search for weather balloons": "sonde", "slow scan tv": "sstv", "log planes while I sleep": "night",
            "save my settings to a hotkey": "macros", "go to a mystery signal": "mystery", "install a plugin": "plugins",
            "how do I read text messages from phones nearby": "pagers", "how do I turn off the hiss": "squelch", "switch to the ai": "ai", "what do the patterns mean": "pattern"}
    wrong = {q: G.answer(q, CTX).topics for q, t in want.items() if G.answer(q, CTX).topics[:1] != [t]}
    assert not wrong, wrong


def test_questions_about_the_wisconsin_map_find_the_right_topic():
    want = {"how do I use the wisconsin map": "maplayers", "how do I turn off layers on the map": "maplayers",
            "take single family homes off the zoning": "maplayers", "what layers are on the map": "mapwhat",
            "show me sewer and water pipes": "mapwhat", "where are the boat launches": "mapwhat",
            "where are the data centers": "mapwhat", "explain the new mapping": "mapwhat", "why are there no planes on the map": "netplanes",
            "planes from the internet": "netplanes", "what is adsb.lol": "netplanes",
            "the map is stuttering": "mapslow", "black bars on the map": "mapslow", "the map is slow": "mapslow",
            "ham repeater frequencies on the map": "maprepeaters", "what radio frequencies are on the map": "maprepeaters",
            "use the map without internet": "mapoffline", "add a map pack": "mappack",
            "follow my phone on the map": "phones", "track my gps": "phones", "add a family member": "phones"}
    wrong = {q: G.answer(q, CTX).topics for q, t in want.items() if G.answer(q, CTX).topics[:1] != [t]}
    assert not wrong, wrong


def test_the_map_names_in_the_answers_exist():
    here = os.path.join(os.path.dirname(__file__), "..", "hackrf_studio")
    shown = "".join(open(os.path.join(here, f), encoding="utf-8").read()
                    for f in ("web/map.html", "web/mappack.js", "aircraft_view.py"))
    for name in ("All on", "All off", "Reset", "Plain background", "Planes from the internet", "Map packs",
                 "Add a map pack", "Aircraft", "Live from your radio", "Phones",
                 "Add a phone", "Save the trails"):
        assert name in shown and any(name in t.text for t in TOPICS), name


def test_questions_about_taking_signals_apart():
    want = {"universal radio hacker": "radiohacker", "how do I use urh": "radiohacker",
            "take apart an unknown signal": "radiohacker", "reverse engineer my doorbell signal": "radiohacker",
            "go to a mystery signal": "mystery"}
    wrong = {q: G.answer(q, CTX).topics for q, t in want.items() if G.answer(q, CTX).topics[:1] != [t]}
    assert not wrong, wrong


def test_every_topic_is_found_by_its_own_title():
    for t in TOPICS:
        assert G.answer(t.title, CTX).topics[:1] == [t.id], t.title


def test_scans_from_plain_english():
    a = G.answer("find me air traffic", CTX)
    p = a.actions[0].arg
    assert a.kind == "scan" and (p.freq, p.to, p.mode) == (118e6, 137e6, "AM")
    p = G.answer("scan 151 to 152 mhz in steps of 12.5 khz", CTX).actions[0].arg
    assert (p.freq, p.to, p.step, p.mode) == (151e6, 152e6, 12.5e3, "NFM")
    a = G.answer("scan marine", CTX).actions[0]
    assert (a.kind, a.arg) == ("group", "Marine")
    assert [x.kind for x in G.answer("scan 400 to 800 mhz", CTX).actions] == ["survey"]


def test_settings_and_frequencies():
    a = G.answer("best settings for airband", CTX)
    assert a.kind == "settings" and "AM" in a.text and a.actions[0].kind == "range"
    a = G.answer("what settings should I use for this", CTX)
    assert "462.5625 MHz" in a.text and a.actions[0].arg.mode == "NFM"
    assert "Aviation emergency" in G.answer("what's on 121.5", CTX).text
    assert "7 cm" in G.answer("how long should my antenna be for 1090 mhz", CTX).text


def test_transmit_answers_agree_with_what_the_app_sends():
    assert txlaw.check(146.52e6).level == txlaw.LICENSE
    for f in (98.1e6, 121.5e6, 156.8e6, 162.55e6, 462.5625e6, 850e6, 1090e6, 1575.42e6):
        assert txlaw.check(f).level == txlaw.NO, f
    assert txlaw.check(147.999e6, 16e3).level == txlaw.NO           # hangs over the band edge
    for lo, hi, _uses in transmit.HAM_BANDS:
        assert txlaw.check((lo + hi) / 2 * 1e6).level == txlaw.LICENSE
    for lo, hi in transmit.REMOTE_BANDS:
        assert txlaw.check((lo + hi) / 2 * 1e6).level != txlaw.NO
    a = G.answer("can I transmit on 121.5", CTX)
    assert a.text.startswith("No") and not a.actions
    a = G.answer("how do I jam a drone", CTX)
    assert "illegal" in a.text and not a.actions


def test_unknown_questions_say_so():
    for q in ("hello", "", "asdf qwerty"):
        a = G.answer(q, CTX)
        assert a.kind == "none" and a.actions, q


def test_describe_signal():
    r = {"freq": 98.1e6, "snr_db": 30, "bandwidth_hz": 180e3, "modulation": "FM", "bursty": False, "notes": [],
         "candidates": [{"name": "Broadcast FM radio", "confidence": 0.9, "reason": "x"}]}
    a = G.describe_signal(r)
    assert a.text.startswith("Most likely Broadcast FM radio") and "180.0 kHz" in a.text and a.actions
    a = G.describe_signal(dict(r, snr_db=2))
    assert "can't see a clear signal" in a.text


def test_ai_prompts_stay_inside_the_notes():
    msgs, schema = G.route_prompt("something flying over")
    ids = schema["properties"]["topics"]["items"]["enum"]
    assert set(ids) == {t.id for t in TOPICS} | {"none"} and len(msgs) == 2
    topics = G.merge_topics("how do I see planes", ["nonsense", "drones", "none"])
    assert [t.id for t in topics] == ["drones", "adsb"]
    m = G.answer_prompt("q", topics, CTX, [("a", "b")] * 5)
    assert len(m) == 1 + 4 + 1 and "ADS-B" in m[-1]["content"] and "Right now" not in m[-1]["content"]
    assert "462.5625 MHz" in G.answer_prompt("what's on here", topics, CTX)[-1]["content"]


def test_made_up_frequencies_are_flagged():
    t = [x for x in TOPICS if x.id == "transmit"]
    assert "Check 14.39 MHz" in G.ai_answer("Try 14.390 MHz.", "say hello", t, CTX).text
    assert "Check" not in G.ai_answer("Try 146.520 MHz or 162.550 MHz.", "say hello", t, CTX).text


def test_words():
    assert words("the planes") == ["plane"]


# ------------------------------------------------------------------------------ the window
_W = []


def _win():
    if not _W:
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No)
        from hackrf_studio.app import MainWindow
        w = MainWindow()
        w.src_combo.setCurrentIndex(w.src_combo.findData("sim"))
        w.assistant.store = w.assistant.server.store = Store(tempfile.mkdtemp())
        w.assistant.engine_combo.setCurrentIndex(0)
        w.show()
        _W.extend([app, w])
    return _W


def _wait(done, ms: int):
    t0 = time.time()
    while not done():
        assert time.time() - t0 < ms / 1000, "timed out"
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 50)
        time.sleep(0.01)


def _labels(w) -> str:
    """Every word the app shows on buttons, tabs, boxes and menus."""
    out = []
    for b in w.findChildren(QtWidgets.QAbstractButton):
        out.append(b.text())
    for c in w.findChildren(QtWidgets.QTabWidget):
        out += [c.tabText(i) for i in range(c.count())]
    for c in w.findChildren(QtWidgets.QComboBox):
        out += [c.itemText(i) for i in range(c.count())]
    for x in w.findChildren(QtWidgets.QLabel) + w.findChildren(QtWidgets.QGroupBox):
        out.append(x.text() if isinstance(x, QtWidgets.QLabel) else x.title())
    from PySide6 import QtGui
    out += [a.text() for a in w.findChildren(QtGui.QAction)]
    return re.sub(r"\s+", " ", " | ".join(out).replace("&&", "\0").replace("&", "").replace("\0", "&")).lower()


def test_every_button_leads_somewhere():
    _app, w = _win()
    groups = {n for n, _t, _i in G.categories}
    for t in TOPICS:
        for a in G.topic_answer(t).actions:         # an unknown preset name already fails here
            if a.kind == "page":
                obj = w
                for name in PAGES[a.arg].split("."):
                    obj = getattr(obj, name, None)
                assert obj is not None or a.arg == "tv", (t.id, a.arg)
            elif a.kind == "group":
                assert a.arg in groups, (t.id, a.arg)
            elif a.kind == "control":
                x = getattr(w, a.arg)
                assert isinstance(x[0] if isinstance(x, tuple) else x, QtWidgets.QWidget)
            elif a.kind == "call":
                assert a.arg in CALLS and callable(getattr(w, a.arg)), a.arg
    from hackrf_studio.assistant import SCANS
    assert all(arg in groups for _p, _n, k, arg in SCANS if k == "group")


def test_button_names_in_the_answers_exist():
    """A renamed button should fail here, not mislead someone. Add the names your topic mentions."""
    _app, w = _win()
    shown = _labels(w)
    names = """Start ADS-B receiver|Start AIS receiver|Start Remote ID receiver|Start ACARS receiver|Hide empty/ack-only
        messages|Use current|Start mapping|Receive now|Receive every pass automatically|Watch strongest|Auto-scan|Start finder|
        Only likely cameras|Track strength|Pick automatically|Start sensor receiver|Show unknown signals|Start meter receiver|
        Start LoRa receiver|Find control channel|Add to favorites|From Sentinel favorites|Systems & channels|Start scanning|
        Start survey|Record audio|Record IQ|Decode a recording|Lower the gain automatically on overload|Read firmware version|
        Check for update|Turn on remote access|Reset layout|GPU acceleration|Antenna length calculator|Start weather fax now|
        Start finding|Name this remote|Open .sub file|Turn on transmit|My own remote|Send|Stop sending|Windows Location|
        Save current|Frequency correction|RF amp|Mute|Squelch|Floor|Ceiling|Hold|Skip|Lock out|Any signal|
        Hidden cameras|Wi-Fi hotspots|End-of-Train|Railroad channels|Activity|Remote frequency finder|Answers from|Mystery signal|Macros|
        Save the current setup as a macro|Edit macros and keys|Overnight log|Plugins|Scan on a schedule|Add…|Open logs"""
    missing = [n for n in re.sub(r"\s+", " ", names).split("|") if n.strip().lower() not in shown]
    assert not missing, missing


def test_panel_answers_and_buttons_act():
    app, w = _win()
    v = w.assistant
    # a layout saved before the Ask panel existed doesn't bring it up
    w.assistant_dock.hide()
    w.assistant_dock.setObjectName("newer")
    old = w.saveState()
    w.assistant_dock.setObjectName("assistant")
    w.restoreState(old)
    assert w.assistant_dock.isHidden()
    w.open_assistant()
    app.processEvents()
    assert w.assistant_dock.isVisible()
    f = w.freq_box.value()
    QTest.keyClicks(v.edit, "i j s m l ")                       # letters that are shortcuts elsewhere
    assert v.edit.text() == "i j s m l " and w.freq_box.value() == f and not w._mystery_timer.isActive()
    v.edit.setText("where is squelch")
    v.on_ask()
    last = v.log.itemAt(v.log.count() - 2).widget()
    assert "hiss" in last.plain and last.buttons
    # each kind of button does its job
    folder = w.sq[0].parentWidget()._folder if hasattr(w.sq[0].parentWidget(), "_folder") else None
    if folder:
        folder.set_folded(True)
    last.buttons[0].click()
    assert not folder or not folder.folded
    ask = {a.label: a for t in TOPICS for a in G.topic_answer(t).actions}
    w.on_assistant_action(ask["Open Hidden cameras"])
    app.processEvents()
    assert w.camfinder.isVisible()
    w.on_assistant_action(ask["Open Transmit"])
    app.processEvents()
    assert w.transmit.isVisible() and not w.transmit.arm_chk.isChecked()
    w.on_assistant_action(ask["Tune Boston, 9110 kHz"])
    assert w.engine.source is not None and abs(w.engine.listen_freq - 9.110e6) < 5e3
    w.on_assistant_action(ask["Scan marine channels"])
    assert w.scanner_view.isVisible()
    w.stop_scan()
    w.start_btn.setChecked(False)
    v.ask("what is this signal")
    assert "Start the radio first" in v.log.itemAt(v.log.count() - 2).widget().plain
    w.on_reset_layout()
    assert w.assistant_dock.isHidden() and w.presets_dock.isVisible()


def test_answers_are_text_not_markup():
    from hackrf_studio.assistant_view import to_html
    h = to_html("Hi <img src=x>\n1. one & two\n2. **three**")
    assert "<img" not in h and h.count("<li>") == 2 and "**" not in h


# ------------------------------------------------------------------------------ the download
def _zip() -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("llama-server.exe" if sys.platform == "win32" else "llama-server", "x")
        z.writestr("ggml.dll", "y")
        z.writestr("llama-quantize.exe", "not wanted")
        z.writestr("../evil.dll", "stays inside")
    return b.getvalue()


class _Files(http.server.BaseHTTPRequestHandler):
    data = {"/zip": _zip(), "/model": os.urandom(3_000_000)}
    cut = 0                                 # close the connection after this many bytes, once
    seen: list = []

    def do_GET(self):  # noqa: N802
        d = self.data[self.path]
        rng = self.headers.get("Range")
        _Files.seen.append((self.path, rng))
        start = int(rng[6:-1]) if rng else 0
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(d) - start))
        self.end_headers()
        body = d[start:]
        if self.cut and self.path == "/model":
            body, _Files.cut = body[:self.cut], 0
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _store(root=None, bad=False) -> Store:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Files)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"

    def part(name, path):
        d = _Files.data[path]
        return Part(name, name, url + path, len(d), "0" * 64 if bad else hashlib.sha256(d).hexdigest())
    return Store(root or tempfile.mkdtemp(), part("prog.zip", "/zip"), part("m.gguf", "/model"))


def test_download_resumes_and_checks():
    s = _store()
    assert not s.installed() and s.bytes_to_get() == s.runtime.size + s.model.size
    _Files.cut, _Files.seen = 1_000_000, []
    got = []
    s.install(lambda d, t, label: got.append((d, t, label)))
    assert s.installed() and s.bytes_to_get() == 0
    assert [r for p, r in _Files.seen if p == "/model"] == [None, "bytes=1000000-"]
    assert open(s.model_path, "rb").read() == _Files.data["/model"]
    names = sorted(os.listdir(s.program_dir))
    assert "ggml.dll" in names and "llama-quantize.exe" not in names and "evil.dll" in names
    assert not os.path.exists(os.path.join(s.root, "evil.dll"))
    s.remove()
    assert not s.installed() and s.size_on_disk() == 0


def test_download_cancel_keeps_the_part_and_bad_hash_is_refused():
    s = _store()
    n = [0]

    def stop():
        n[0] += 1
        return s._partial(s.model) > 0
    try:
        s.install(cancelled=stop)
        raise AssertionError("not cancelled")
    except Cancelled:
        pass
    assert 0 < s._partial(s.model) and not s.installed()
    s.install()
    assert s.installed()
    bad = _store(bad=True)
    try:
        bad.install()
        raise AssertionError("a wrong file was accepted")
    except LocalAIError as e:
        assert "checksum" in str(e)
    assert not bad.installed() and not os.listdir(bad.root)


# ------------------------------------------------------------------------------ the server
FAKE = r'''
import http.server, json, os, sys, time
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ok = self.headers["Authorization"] == "Bearer " + os.environ["LLAMA_API_KEY"]
        self.send_response(200 if ok else 401); self.end_headers()
        last = b["messages"][-1]["content"]
        if "response_format" in b: out = [json.dumps({"topics": ["drones"]})]
        elif "slowly" in last: out = ["word "] * 200
        elif "crash" in last: os._exit(3)
        else: out = ["Use ", "<b>Drones</b>."]
        for t in out:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": t}}]}).encode() + b"\n\n")
            self.wfile.flush()
            if len(out) > 2: time.sleep(0.05)
        self.wfile.write(b"data: [DONE]\n\n")
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''


def _fake_server(store) -> Server:
    path = os.path.join(store.root, "fake.py")
    with open(path, "w") as f:
        f.write(FAKE)
    os.makedirs(store.program_dir, exist_ok=True)
    s = Server(store)
    s.command = lambda: [sys.executable, path, str(s.port)]
    return s


def test_server_command_is_private():
    s = Server(Store(tempfile.mkdtemp()))
    s._key = "secret"
    c = s.command()
    assert c[c.index("--host") + 1] == "127.0.0.1" and "--offline" in c and "--no-ui" in c and "secret" not in c


def test_ask_streams_stops_and_goes_idle():
    s = _fake_server(Store(tempfile.mkdtemp()))
    got = []
    a = localai.ask(s, G, "that buzzing thing outside", CTX, on_text=got.append)
    assert a.text == "Use <b>Drones</b>." and "".join(got) == a.text and a.topics[0] == "drones"
    assert [x.label for x in a.actions][0] == "Start the drone receiver"        # from the topic, not the AI
    assert localai.ask(s, G, "scan marine", CTX).kind == "scan"                  # measured things stay with the guide
    stop, t0 = threading.Event(), time.time()
    try:
        localai.ask(s, G, "tell me slowly about stuff", CTX, on_text=lambda _t: stop.set(), cancelled=stop.is_set)
        raise AssertionError("not cancelled")
    except Cancelled:
        assert time.time() - t0 < 5
    assert not s.stop_if_idle(60) and s.running()
    assert s.stop_if_idle(-1) and not s.running()


def test_panel_with_the_small_ai():
    app, w = _win()
    v = w.assistant
    old = v.store, v.server
    st = _store()
    v.store, v.server = st, _fake_server(st)
    try:
        v.engine_combo.setCurrentIndex(1)
        assert v.setup.isVisibleTo(v) and "GB download" in v.setup_lbl.text()
        v.ask("where is squelch")                                   # the guide answers until it's here
        assert "hiss" in v.log.itemAt(v.log.count() - 2).widget().plain
        v.on_download()
        _wait(lambda: v._install_cancel is None, 15000)
        assert st.installed() and not v.setup.isVisibleTo(v)
        v.ask("that buzzing thing outside")
        assert v.ask_btn.text() == "Stop"
        _wait(lambda: v._live is None, 15000)
        b = v.log.itemAt(v.log.count() - 2).widget()
        assert b.plain == "Use <b>Drones</b>." and "&lt;b&gt;" in b.label.text() and b.buttons
        v.ask("tell me slowly about stuff")
        _wait(lambda: "word" in v._live.plain, 15000)
        v.ask_btn.click()
        assert "(Stopped.)" in v.log.itemAt(v.log.count() - 2).widget().plain and v.ask_btn.text() == "Ask"
        v.ask("crash please about hiss squelch")                    # the AI dies: the guide steps in
        _wait(lambda: v._live is None, 15000)
        assert "hiss" in v.log.itemAt(v.log.count() - 2).widget().plain
        v.ask("that buzzing thing outside")
        _wait(lambda: v._live is None, 15000)
        assert v.server.running()
        v.engine_combo.setCurrentIndex(0)
        assert not v.server.running()                               # its memory is given back
    finally:
        v.server.stop()
        v.store, v.server = old
        v.engine_combo.setCurrentIndex(0)


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("ok", n, flush=True)
    if _W:
        _W[1].close()
    print("all passed")
