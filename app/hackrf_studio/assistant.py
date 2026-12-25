"""The help assistant's brain, without any GUI: question in, Answer out.

Guide.answer() is the built-in guide. It works out what kind of question it is (scan request, "what is
this signal", "can I transmit", a frequency, settings, or how-to) and answers from assistant_topics.py,
the frequency list and the ⓘ notes. Nothing is generated, so it can't invent a control.

The small AI (localai.py) sits on top: route_prompt() lets it pick which topics fit a loosely worded
question, and answer_prompt() makes it answer from those notes only. The buttons always come from the
topics, never from the AI's text.

An answer never touches the radio by itself. Its Actions are buttons, and the app acts when one is pressed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import txlaw
from .antenna import lengths, telescopic_tip
from .assistant_topics import BY_ID, TOPICS, Topic
from .catalog import Preset, load_builtin

MODES = ("WFM", "NFM", "AM", "USB", "LSB", "CW")
MODE_WORDS = {"WFM": "WFM (broadcast FM)", "NFM": "NFM (two-way radio)", "AM": "AM", "USB": "USB (upper sideband)",
              "LSB": "LSB (lower sideband)", "CW": "CW (Morse)"}


@dataclass(frozen=True)
class Action:
    label: str
    kind: str                       # page, preset, group, range, survey, control, call, ask
    arg: object


@dataclass
class Answer:
    text: str
    actions: list = field(default_factory=list)
    topics: list = field(default_factory=list)      # ids of the topics it came from
    kind: str = "topic"             # topic, scan, identify, transmit, frequency, settings, none


@dataclass
class Context:
    """What the app is doing right now."""
    freq: float = 0.0               # Hz
    mode: str = ""
    running: bool = False
    overload: bool = False
    page: str = ""                  # name of the tab in front

    def line(self) -> str:
        if not self.freq:
            return "The radio is stopped."
        return (f"The radio is {'running' if self.running else 'stopped'}, tuned to {mhz(self.freq)} in {self.mode} mode"
                + (", with the OVERLOAD warning showing" if self.overload else "")
                + (f". The {self.page} tab is open." if self.page else "."))


def mhz(hz: float) -> str:
    return f"{hz / 1e6:.4f}".rstrip("0").rstrip(".") + " MHz"


# ------------------------------------------------------------------------------------ words
_STOP = set("a an the i me my we you your it its is are was be been do does did can could would should will to of in "
            "on at for from with and or if so that this these those there here what whats how where when why which "
            "who whom get got getting have has had want need like please tell show some any thing things make made "
            "using use into about just now up out app hackrf studio help know trying try im ive id s t re ll "
            "over my house near better best mean pick see hear listen listening watch read find setup set work works working".split())
_SAME = {"planes": "plane", "airplanes": "plane", "airplane": "plane", "aeroplane": "plane", "aircrafts": "aircraft",
         "televisions": "tv", "television": "tv", "telly": "tv", "tyres": "tire", "tyre": "tire", "tires": "tire",
         "cops": "police", "cop": "police", "colour": "color", "colours": "color", "colors": "color",
         "favourite": "favorite", "favourites": "favorite", "aerial": "antenna", "licence": "license",
         "freq": "frequency", "wx": "weather", "quadcopter": "drone", "uav": "drone", "audio": "sound",
         "wi-fi": "wifi", "vessels": "ship", "vessel": "ship", "trucker": "cb", "truckers": "cb",
         "amateur": "ham", "decoding": "decode", "scanning": "scan", "recording": "record", "frozen": "stuck",
         "brighter": "bright", "darker": "dark", "flying": "plane", "freezes": "stuck", "freezing": "stuck", "froze": "stuck", "stutters": "choppy", "stuttering": "choppy"}


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9.\-]*", text.lower().replace("'", "")):
        w = w.strip(".-")
        w = _SAME.get(w, w)
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        if w and w not in _STOP:
            out.append(w)
            if "-" in w:
                out += [p for p in w.split("-") if p and p not in _STOP]
    return out


def _freqs(q: str) -> list[float]:
    """Frequencies named in the question, Hz ("162.55", "7200 khz", "1.2 GHz")."""
    out = []
    for num, unit in re.findall(r"(?<![\w.])(\d{1,5}(?:\.\d+)?)\s*(ghz|mhz|megahertz|khz|kilohertz|gigahertz)?(?![\w.]*\d)",
                                q.lower()):
        v = float(num)
        if unit:
            hz = v * {"g": 1e9, "m": 1e6, "k": 1e3}[unit[0]]
        elif "." in num:
            hz = v * 1e6                # a bare decimal is MHz: "what's on 121.5"
        else:
            continue                    # a bare whole number is a count, a channel...
        if 0.1e6 <= hz <= 6e9:
            out.append(hz)
    return out


def _range(q: str):
    """(lo Hz, hi Hz) from "118 to 137", "between 400 and 406 MHz", or None."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(ghz|mhz|khz)?\s*(?:to|-|–|through|thru|and|until)\s*(\d+(?:\.\d+)?)\s*(ghz|mhz|khz)?",
                  q.lower())
    if not m:
        return None
    unit = m.group(4) or m.group(2) or "mhz"
    k = {"g": 1e9, "m": 1e6, "k": 1e3}
    lo, hi = float(m.group(1)) * k[(m.group(2) or unit)[0]], float(m.group(3)) * k[unit[0]]
    lo, hi = min(lo, hi), max(lo, hi)
    return (lo, hi) if 1e6 <= lo < hi <= 6e9 else None


# what to scan when someone says it in words: pattern -> (what it's called, "group"/"range"/"topic", arg)
SCANS = [
    (r"balloons?|sondes?|radiosondes?", "", "topic", "sonde"),
    (r"cameras?|bugs?\b", "", "topic", "cameras"),
    (r"wi-?fi|hotspots?", "", "topic", "hotspots"),
    (r"satellites?", "", "topic", "wxsat"),
    (r"air ?traffic|air ?band|aircraft|airport|tower|pilots?|atc|aviation|planes?", "the airband",
     "range", (118.0, 137.0, 25.0, "AM")),
    (r"noaa|weather", "the NOAA weather channels", "range", (162.4, 162.55, 25.0, "NFM")),
    (r"marine|boats?|ships?|coast ?guard|harbou?r", "marine channels", "group", "Marine"),
    (r"frs|gmrs|walkie[- ]?talkies?", "FRS and GMRS", "group", "FRS / GMRS walkie-talkies"),
    (r"\bcb\b|truckers?|citizens", "CB channels", "group", "CB radio (27 MHz)"),
    (r"murs|business", "MURS and business channels", "group", "MURS and business"),
    (r"\bham\b|amateur|repeaters?", "VHF and UHF ham", "group", "Amateur radio: VHF/UHF"),
    (r"rail\w*|trains?", "railroad channels", "range", (160.215, 161.565, 15.0, "NFM")),
    (r"interop", "public safety interop channels", "group", "Public safety interop"),
    (r"\bfm\b|music|radio stations?", "FM stations", "range", (88.1, 107.9, 200.0, "WFM")),
    (r"police|fire|ems|sheriff|public safety|trunk\w*|control channels?", "", "topic", "police"),
    (r"drones?|fpv", "", "topic", "drones"),
]


def _scan_step(lo: float, hi: float, mode: str) -> tuple[float, str]:
    """Channel step (kHz) and mode for a range typed by hand."""
    mid = (lo + hi) / 2e6
    if not mode:
        mode = ("WFM" if 87.5 <= mid <= 108 else "AM" if 108 < mid <= 137 or 26.9 <= mid <= 27.5 or mid < 1.8
                else "USB" if mid < 26 else "NFM")
    return {"WFM": 200.0, "AM": 25.0 if mid > 100 else 10.0 if mid > 20 else 5.0,
            "USB": 1.0, "LSB": 1.0, "CW": 0.5}.get(mode, 12.5), mode


HAM_METERS = {160: 1.9, 80: 3.75, 60: 5.35, 40: 7.15, 30: 10.12, 20: 14.2, 17: 18.1, 15: 21.2, 12: 24.94, 11: 27.2,
              10: 28.4, 6: 52.0, 2: 146.0}


def antenna_cm(hz: float) -> int:
    return round(lengths(hz)[0][1] * 100)       # quarter-wave whip


# ------------------------------------------------------------------------------------ the guide
class Guide:
    def __init__(self, topics: list[Topic] | None = None, categories=None, helps: dict | None = None):
        self.topics = TOPICS if topics is None else topics
        self.categories = load_builtin() if categories is None else categories
        self.presets = [p for _n, _t, items in self.categories for p in items]
        self.by_name = {p.name: p for p in self.presets}
        if helps is None:
            from .explain import HELP as helps
        self.helps = helps
        self._docs = []
        for t in self.topics:
            w: dict[str, float] = {}
            for text, k in ((t.text, 0.6), (t.keys, 2.0), (t.title, 3.0)):
                for x in words(text):
                    w[x] = max(w.get(x, 0.0), k)
            self._docs.append(w)
        n = len(self._docs)
        df: dict[str, int] = {}
        for d in self._docs:
            for x in d:
                df[x] = df.get(x, 0) + 1
        self._idf = {x: math.log(1 + n / c) for x, c in df.items()}

    # ---- searching
    def search(self, q: str, n: int = 4) -> list[tuple[float, Topic]]:
        qs = set(words(q))
        if not qs:
            return []
        out = []
        for t, d in zip(self.topics, self._docs):
            s = sum(d[x] * self._idf[x] for x in qs if x in d)
            if s > 0:
                out.append((s / (1 + 0.15 * len(qs)), t))
        out.sort(key=lambda r: -r[0])
        return out[:n]

    def find_presets(self, q: str, n: int = 3) -> list[Preset]:
        qs = set(words(q))
        out = []
        for p in self.presets:
            name = set(words(p.name))
            hit = qs & name
            if hit and len(hit) >= min(2, len(qs)):
                out.append((len(hit) / len(qs) + 0.2 * len(hit) / len(name), p))
        out.sort(key=lambda r: -r[0])
        return [p for _s, p in out[:n]]

    def near(self, hz: float) -> list[Preset]:
        """List entries on this frequency, closest first; then ranges that cover it."""
        one = sorted((abs(p.freq - hz), i, p) for i, p in enumerate(self.presets)
                     if not p.is_range and abs(p.freq - hz) <= max(6e3, (p.bw or 0) / 2))
        rng = sorted((p.to - p.freq, i, p) for i, p in enumerate(self.presets)
                     if p.is_range and p.freq <= hz <= p.to)
        return [r[2] for r in one + rng]

    # ---- answering
    def answer(self, q: str, ctx: Context | None = None) -> Answer:
        ctx = ctx or Context()
        q = q.strip()
        low = q.lower()
        if not words(q) and not re.search(r"what|this|that|signal", low):
            return self._welcome()
        exact = next((t for t in self.topics if t.title.lower() == low.rstrip("?. ")), None)
        if exact:                           # a topic's own title: the buttons that lead to another topic ask this
            return self.topic_answer(exact)
        for step in (self._transmit, self._antenna, self._identify, self._scan, self._settings, self._frequency):
            a = step(q, low, ctx)
            if a is not None:
                return a
        return self._howto(q)

    def topic_answer(self, t: Topic, also: list[Topic] = ()) -> Answer:
        acts = [self.action(*a) for a in t.actions]
        acts += [Action(o.title, "ask", o.title) for o in also]
        return Answer(t.text, acts, [t.id] + [o.id for o in also])

    def action(self, label: str, kind: str, arg) -> Action:
        if kind == "preset":
            arg = self.by_name[arg]
        elif kind == "range":
            lo, hi, step, mode = arg
            arg = Preset(lo * 1e6, mode, label, to=hi * 1e6, step=step * 1e3)
        return Action(label, kind, arg)

    def _welcome(self) -> Answer:
        return Answer("Ask me how to do something, or what you're looking at. For example:",
                      [Action(s, "ask", s) for s in ("How do I see planes?", "What is this signal?", "Scan marine",
                                                     "Best settings for the airband")], kind="none")

    def _howto(self, q: str) -> Answer:
        hits = self.search(q)
        best = hits[0][0] if hits else 0.0
        if best < 2.2:
            found = self.find_presets(q)
            if found:
                return self._from_presets(found)
            ctl = self._control(q)
            if ctl:
                return ctl
            a = self._welcome()
            a.text = ("I don't have an answer for that. Try other words, or one of these:")
            if best > 0:
                a.actions = [Action(t.title, "ask", t.title) for _s, t in hits[:3]]
            return a
        also = [t for s, t in hits[1:3] if s >= 0.7 * best]
        return self.topic_answer(hits[0][1], also)

    def _control(self, q: str) -> Answer | None:
        """A question about one control ("what does VGA do"): its ⓘ note."""
        qs = set(words(q))
        names = {"ppm_spin": "ppm correction", "sq": "squelch", "lo_slider": "floor", "hi_slider": "ceiling",
                 "avg_slider": "response", "fmt_combo": "iq format", "step_combo": "step", "vol": "volume",
                 "rate_combo": "sample rate", "auto_gain": "automatic overload", "meter": "channel level",
                 "speed_combo": "playback speed", "fft_combo": "fft", "bw_combo": "bandwidth", "mode_combo": "mode"}
        for attr, (what, when, watch) in self.helps.items():
            if qs & set(words(names.get(attr, attr.replace("_", " ")))):
                return Answer(" ".join(x for x in (what, when, watch) if x),
                              [Action("Show me", "control", attr)], kind="topic")
        return None

    def _from_presets(self, found: list[Preset]) -> Answer:
        lines = ["These are in the frequency list:"]
        for p in found:
            rng = f" to {mhz(p.to)}" if p.is_range else ""
            lines.append(f"1. {p.name}: {mhz(p.freq)}{rng}" + (f". {p.note}" if p.note else ""))
        return Answer(_renumber("\n".join(lines)), [self.open_preset(p) for p in found], kind="frequency")

    @staticmethod
    def open_preset(p: Preset) -> Action:
        if p.is_range:
            return Action(f"Scan {p.name.split('(')[0].strip()}", "range", p)
        return Action(f"Go to {p.name.split('(')[0].strip()}", "preset", p)

    # ---- kinds of question
    def _transmit(self, q, low, ctx):
        if not re.search(r"\btransmit\w*|\btx\b|\bkey up\b|\bbroadcast (on|from|at)\b|\btalk (on|back)\b|\bjam(ming|mer)?\b"
                         r"|\bsend (on|out|a signal|my)\b", low):
            return None
        if re.search(r"\bjam", low):
            return Answer("Jamming is illegal in the US on every frequency, and this app can't do it.", [], kind="transmit")
        open_tab = self.action("Open Transmit", "page", "transmit")
        fs = _freqs(q)
        if not fs and ctx.freq and re.search(r"\b(here|this|current|now)\b", low):
            fs = [ctx.freq]
        if not fs:
            own = re.search(r"\b(remote|fob|\.?sub|flipper|garage|gate)\b", low)
            return self.topic_answer(BY_ID["txremote" if own else "transmit"])
        v = txlaw.check(fs[0])
        return Answer(f"{v.headline} {v.why}\nThis is general US information, not legal advice.",
                      [open_tab] if v.level != txlaw.NO else [], ["transmit"], kind="transmit")

    def _antenna(self, q, low, ctx):
        """"How long should my antenna be for 1090 MHz / 2 meters / this"."""
        if not re.search(r"\b(antennas?|aerials?|whip)\b", low):
            return None
        fs = _freqs(q)
        band = re.search(r"\b(\d{1,4})[ -]?(?:m|met(?:er|re)s?)\b", low)
        if not fs and band and int(band.group(1)) in HAM_METERS:
            fs = [HAM_METERS[int(band.group(1))] * 1e6]
        if not fs and ctx.freq and re.search(r"\b(this|here|current|now|tuned)\b", low):
            fs = [ctx.freq]
        t = BY_ID["antenna"]
        if not fs:
            return self.topic_answer(t)
        long = lengths(fs[0])[0][1]
        if fs[0] < 30e6:
            text = (f"For {mhz(fs[0])}, use as long a wire as you can, 10 meters or more, outdoors if possible. A quarter "
                    f"wave would be {long:.1f} meters.")
        else:
            text = (f"For {mhz(fs[0])}, make the antenna about {long * 100:.0f} cm long ({long / 0.0254:.1f} inches). "
                    f"That's a quarter wave.\n{telescopic_tip(fs[0])}\n"
                    "Higher up and near a window helps as much as the exact length.")
        return Answer(text, [self.action(*a) for a in t.actions] + [Action(t.title, "ask", t.title)], [t.id])

    def _identify(self, q, low, ctx):
        if re.fullmatch(r"\W*(so |hey |ok |and )?(what('?s| is| are) (this|that|it|these|those)( one| thing| here)?"
                        r"|who('?s| is) (this|that|talking|it)( here| on this frequency)?|identify( (this|that|it))?)\W*", low):
            return Answer("", [], ["pattern"], kind="identify")
        here = re.search(r"\b(this|that|the|these|it|i'?m|am i|here)\b", low)
        ask = re.search(r"what('?s| is| are| am| kind| sort| type)|identify|explain|recogni[sz]e|decode", low)
        thing = re.search(r"signals?|looking at|seeing|hearing|noise|pattern|sound|line|shape|blip|buzz", low)
        if not (ask and here and thing) or _freqs(q):
            return None
        if re.search(r"patterns? mean|(cent(re|er)|middle)", low):
            return None                     # general questions: the topics cover them
        named = [r for r in self.search(q, 1) if r[0] >= 6 and r[1].id not in ("identify", "pattern")]
        if named:
            return None                     # "what is this adsb signal": answer about ADS-B
        return Answer("", [], ["pattern"], kind="identify")

    def _scan(self, q, low, ctx):
        verb = re.search(r"\b(scan|sweep|search|monitor)\b", low)
        soft = re.search(r"^\s*(please )?(can you )?(find me|find|look for|listen for|check for|hunt for)\b", low)
        if not (verb or soft) or re.search(r"^(how|what|why|where|can i|does)\b", low):
            return None
        r = _range(q)
        if r:
            m = re.search(r"\b(wfm|nfm|am|usb|lsb|cw|fm)\b", low)
            mode = m.group(1).upper() if m else ""
            mode = ("WFM" if 87e6 <= r[0] and r[1] <= 108.5e6 else "NFM") if mode == "FM" else mode
            m = re.search(r"(\d+(?:\.\d+)?)\s*khz\s*(?:steps?|spacing)|steps? of (\d+(?:\.\d+)?)\s*khz", low)
            step, mode = _scan_step(*r, mode)
            step = float(m.group(1) or m.group(2)) if m else step
            survey = Action("Sweep it in Band survey", "survey", r)
            name = f"{r[0] / 1e6:g} to {r[1] / 1e6:g} MHz"
            if step <= 0 or (r[1] - r[0]) / (step * 1e3) > 4000:
                return Answer(f"{name} is too wide to scan channel by channel. Band survey sweeps it in one go and "
                              "lists the strongest signals.", [survey], kind="scan")
            p = Preset(r[0], mode, f"Scan {name}", to=r[1], step=step * 1e3)
            return Answer(f"I can scan {name} in {mode}, {step:g} kHz apart. It stops on anything it hears.",
                          [Action("Start scanning", "range", p), survey], kind="scan")
        for pat, name, kind, arg in SCANS:
            if re.search(pat, low):
                if kind == "topic":
                    return self.topic_answer(BY_ID[arg])
                act = self.action("Start scanning", kind, arg)
                acts = [act]
                if name == "the airband":
                    acts.append(self.action("See planes on the map instead", "preset", "ADS-B aircraft map (1090 MHz)"))
                if kind == "group":
                    n = "every channel in that group"
                else:
                    n = f"{arg[0]:g} to {arg[1]:g} MHz, {arg[3]}, {arg[2]:g} kHz apart"
                return Answer(f"I can scan {name}: {n}. It stops on anything it hears.", acts, kind="scan")
        if verb and len(words(low)) <= 2:
            return self.topic_answer(BY_ID["scanner"])
        return None

    def _settings(self, q, low, ctx):
        if not re.search(r"\bsettings?\b|\bset ?up for\b|\bconfigure\b|\bbest (mode|gain|bandwidth)\b", low):
            return None
        fs = _freqs(q)
        here = re.search(r"\b(this|here|current|now|tuned)\b", low)
        if not fs and re.search(r"restore|default|reset", low):
            return None
        p = None
        if fs:
            p = self._preset_for(fs[0])
        elif here and ctx.freq:
            p = self._preset_for(ctx.freq)
        else:
            for pat, name, kind, arg in SCANS:
                if kind != "topic" and re.search(pat, low):
                    if kind == "range":
                        p = Preset(arg[0] * 1e6, arg[3], name, to=arg[1] * 1e6, step=arg[2] * 1e3)
                    else:
                        items = next(i for n, _t, i in self.categories if n == arg)
                        p = next(x for x in items if x.mode in MODES)
                    break
            if p is None:
                hits = self.search(re.sub(r"\b(best|settings?|configure)\b", " ", low), 1)
                if hits and hits[0][0] >= 2.2:
                    return self.topic_answer(hits[0][1])
                if ctx.freq:
                    p = self._preset_for(ctx.freq)
        return None if p is None else self.settings_answer(p)

    def _preset_for(self, hz: float) -> Preset:
        near = [p for p in self.near(hz) if p.mode in MODES]
        if near:
            return Preset(hz, near[0].mode, near[0].name, bw=near[0].bw)
        lo_mode = _scan_step(hz, hz, "")[1]
        if 1.8e6 < hz < 10e6:
            lo_mode = "LSB"
        return Preset(hz, lo_mode, mhz(hz))

    def settings_answer(self, p: Preset) -> Answer:
        default_bw = {"WFM": 200e3, "NFM": 12.5e3, "AM": 10e3, "USB": 3e3, "LSB": 3e3, "CW": 500.0}
        bw = p.bw or default_bw.get(p.mode, 12.5e3)
        name = "" if p.name == mhz(p.freq) else f" ({p.name})"
        rng = f"{mhz(p.freq)} to {mhz(p.to)}" if p.is_range else mhz(p.freq)
        mid = (p.freq + p.to) / 2 if p.is_range else p.freq
        lines = [f"For {rng}{name}, start with:",
                 f"1. Mode {MODE_WORDS.get(p.mode, p.mode)}, bandwidth {bw / 1e3:g} kHz.",
                 "2. Sample rate 8 to 10 Msps.",
                 "3. LNA 24 and VGA 20, RF amp off. Raise LNA if it's weak, lower it if OVERLOAD shows."]
        if mid < 30e6:
            lines.append("4. A long-wire antenna. The HackRF is weak this low.")
        else:
            lines.append(f"4. Antenna about {antenna_cm(mid)} cm long.")
        act = Action("Start scanning", "range", p) if p.is_range else Action("Tune with these", "preset", p)
        return Answer("\n".join(lines), [act, Action("Show me the gain", "control", "lna")], kind="settings")

    def _frequency(self, q, low, ctx):
        fs = _freqs(q)
        if not fs or len(words(re.sub(r"[\d.]+\s*(ghz|mhz|khz|megahertz)?", " ", low))) > 4:
            return None
        hz = fs[0]
        near = self.near(hz)
        go = self._preset_for(hz)
        if near and not near[0].is_range:
            p = near[0]
            text = f"{mhz(hz)} is {p.name}" + (f". {p.note}." if p.note else ".")
            return Answer(text.replace("..", "."), [self.open_preset(p)], kind="frequency")
        if near:
            text = f"{mhz(hz)} is in this part of the band: {near[0].name}."
        else:
            text = f"{mhz(hz)} isn't in the frequency list."
        text += f" Mode is usually {go.mode} there. Once you're tuned, ask me \"what is this signal?\"."
        return Answer(text, [Action(f"Tune to {mhz(hz)}", "preset", go)], kind="frequency")

    # ---- the signal under the cursor
    def describe_signal(self, res: dict) -> Answer:
        """sigid.identify()'s measurements in plain words, with what to do next."""
        snr, bw = float(res.get("snr_db") or 0), float(res.get("bandwidth_hz") or 0)
        cands = res.get("candidates") or []
        if snr < 6 or not cands:
            return Answer(f"I can't see a clear signal at {mhz(res.get('freq') or 0)} right now.\n"
                          "1. Press S to center on the nearest signal.\n"
                          "2. If it comes and goes, ask again while it's there.",
                          [Action("Show me Snap", "control", "snap_btn")], kind="identify")
        mod = res.get("modulation", "")
        shape = {"Carrier": "a bare carrier, a thin line with nothing on it", "AM": "AM, like aircraft voice",
                 "FM": "wide FM", "NFM": "narrow FM, usually voice on a two-way radio",
                 "2-FSK": "data that switches between two tones", "4-FSK": "data on four tones, typical of digital "
                 "two-way radio", "OOK": "data sent by switching on and off", "PSK": "a phase-modulated data signal",
                 "OFDM": "a solid block of digital data", "LoRa chirp": "LoRa chirps, short slanted lines",
                 "Noise-like": "noise-like, with no clear pattern"}.get(mod, mod)
        width = f"{bw / 1e6:.1f} MHz" if bw >= 1e6 else f"{bw / 1e3:.1f} kHz"
        c, conf = cands[0], float(cands[0]["confidence"])
        sure = "Most likely" if conf >= 0.7 else "Probably" if conf >= 0.5 else "My best guess, not a sure one:"
        lines = [f"{sure} {c['name']}.",
                 f"It's {width} wide, {'in short bursts' if res.get('bursty') else 'steady'}, and looks like {shape}."]
        others = [f"{x['name']} ({x['confidence'] * 100:.0f}%)" for x in cands[1:3]
                  if x["confidence"] >= 0.35 and "(scan" not in x["name"]]
        if others:
            lines.append("It could also be " + " or ".join(others) + ".")
        lines += [str(n).rstrip(".").capitalize() + "." for n in (res.get("notes") or [])[:1]]
        acts = []
        for pat, tid in SIGNAL_TOPICS:
            if re.search(pat, c["name"], re.I):
                t = BY_ID[tid]
                acts = [self.action(*a) for a in t.actions if a[1] != "call"][:2]
                acts.append(Action(t.title, "ask", t.title))
                break
        return Answer("\n".join(lines), acts, ["pattern"], kind="identify")

    # ---- prompts for the small AI
    def route_prompt(self, q: str, history: list[tuple[str, str]] = ()) -> tuple[list[dict], dict]:
        """(messages, json schema): which topics answer this question?"""
        ids = [t.id for t in self.topics]
        menu = "\n".join(f"{t.id}: {t.title}" for t in self.topics)
        sys = ("You sort questions about HackRF Studio, a Windows radio receiver app. Pick the 1 to 3 topics that best "
               "answer the question, best first. Pick \"none\" if no topic fits.\n\nTopics:\n" + menu)
        prev = f"Previous question: {history[-1][0]}\n" if history else ""
        schema = {"type": "object", "additionalProperties": False, "required": ["topics"],
                  "properties": {"topics": {"type": "array", "minItems": 1, "maxItems": 3,
                                            "items": {"type": "string", "enum": ids + ["none"]}}}}
        return [{"role": "system", "content": sys}, {"role": "user", "content": prev + "Question: " + q}], schema

    def merge_topics(self, q: str, picked: list[str]) -> list[Topic]:
        """The AI's picks, then the guide's own best hit when it's a strong one. At most 3."""
        out = [BY_ID[i] for i in dict.fromkeys(picked) if i in BY_ID][:2]
        hits = self.search(q, 1)
        if hits and hits[0][0] >= 5.0 and hits[0][1] not in out:      # the question used the topic's own words
            out.append(hits[0][1])
        return out

    def answer_prompt(self, q: str, topics: list[Topic], ctx: Context,
                      history: list[tuple[str, str]] = ()) -> list[dict]:
        notes = "\n\n".join(f"## {t.title}\n{t.text}" for t in topics) or "(no notes match this question)"
        msgs = [{"role": "system", "content": SYSTEM}]
        for a, b in list(history)[-2:]:
            msgs += [{"role": "user", "content": a}, {"role": "assistant", "content": b}]
        # only when it's about what is on now: a small model works the state into every answer otherwise
        now = f"Right now: {ctx.line()}\n\n" if re.search(r"\b(this|here|now|current(ly)?|tuned|it)\b", q.lower()) else ""
        msgs.append({"role": "user", "content": f"Notes from the app's guide:\n\n{notes}\n\n{now}Question: {q}"})
        return msgs

    def ai_answer(self, text: str, q: str, topics: list[Topic], ctx: Context) -> Answer:
        """The AI's text with buttons from the topics it was given, and a warning about frequencies it made up."""
        known = _freqs(" ".join(t.text for t in topics) + " " + q) + [ctx.freq]
        odd = [f for f in dict.fromkeys(_freqs(text)) if not any(abs(f - k) < 500 for k in known)
               and not any(abs(p.freq - f) < 500 for p in self.presets)]
        if odd:
            text += f"\nCheck {' and '.join(mhz(f) for f in odd)} before you use it: that isn't from the app's own notes."
        lists = [[self.action(*a) for a in t.actions] for t in topics]
        acts = [x[0] for x in lists if x] + [a for x in lists[:1] for a in x[1:]]
        seen: set = set()
        acts = [a for a in acts if not (a.label in seen or seen.add(a.label))]
        return Answer(text, acts[:4], [t.id for t in topics], "topic" if topics else "none")


SIGNAL_TOPICS = [
    (r"broadcast fm", "fm"), (r"aircraft voice", "airband"), (r"acars", "acars"), (r"ads-b", "adsb"),
    (r"\bais\b", "ais"), (r"aprs", "aprs"), (r"noaa weather radio", "noaa"), (r"frs", "frs"),
    (r"p25|dmr|nxdn", "police"), (r"railroad", "railroad"), (r"radiosonde", "sonde"), (r"pager", "pagers"),
    (r"ism sensor", "sensors"), (r"lora", "lora"), (r"wi-fi", "hotspots"), (r"fpv|video transmitter", "fpv"),
    (r"digital video link", "drones"), (r"rc control", "finder"), (r"cellular", "pagers"), (r"digital tv", "tv"),
    (r"lrpt|apt", "wxsat"), (r"cb radio", "cb"), (r"two-way radio", "scanner"), (r"carrier", "spike"),
]

SYSTEM = """You are the help assistant inside HackRF Studio, a Windows app for the HackRF One radio.
Rules:
- Answer the question directly, from the notes. Use the exact names of tabs, buttons and frequencies in the notes. Never invent a button, menu, tab, setting or frequency.
- If the notes don't answer the question, say so in one sentence, then add one sentence of general radio knowledge that starts with "In general,". Leave that out when the notes do answer it.
- Keep it under 100 words, in plain words for a beginner. For how-to answers, use numbered steps. No headings, tables, bold or closing notes.
- If asked to jam, copy or guess someone's remote code, break encryption, or read pagers, phone calls or texts: say the app doesn't do that.
- You can't press buttons or change settings yourself. Buttons for that are shown under your answer."""


def _renumber(text: str) -> str:
    n = 0
    out = []
    for line in text.split("\n"):
        if re.match(r"\d+\. ", line):
            n += 1
            line = f"{n}. " + line.split(". ", 1)[1]
        out.append(line)
    return "\n".join(out)
