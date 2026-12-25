"""My signals: signals the user has named, which the signal identifier learns to recognise.

"Save to My signals…" stores a *fingerprint* of an identify() result under a name: the shape of
the signal as it was measured (frequency, width, modulation, symbol rate, bursts or steady, and
numeric features such as how much the envelope varies). Saving again under the same name adds
another example, so each saved signal learns how much it varies from one time to the next.

identify() then compares every new result with the library. The distance to a saved signal is
measured in units of that signal's own spread (the spread of its examples, never smaller than a
floor that depends on the feature), so a signal that always looks the same must match closely
and one that varies is allowed to. A close match goes to the top of the guesses as
"Looks like your saved signal 'NAME'".

Only shape is kept. Nothing decoded is ever stored or shown: no key-fob codes, no toll-tag IDs,
no payload of any kind. A fingerprint is built from the fixed lists of fields below, so nothing
else in a result can slip into the file. Nothing here needs Qt, so it is easy to test.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os

FILE_NAME = "my_signals.json"
MAX_EXAMPLES = 40          # per saved signal; the oldest go first
MATCH_MIN = 0.6            # closeness at which a saved signal goes to the top of the guesses

# top-level result fields kept in a fingerprint
SHAPE_KEYS = ("freq", "bandwidth_hz", "bw_3db_hz", "modulation", "baud", "bursty", "duty", "burst_ms", "bursts",
              "snr_db", "level_dbfs")
# numeric features kept from result["features"] (all measurements of the waveform)
FEATURE_KEYS = ("envelope_cv", "freq_std_hz", "flatness_db", "line_m1", "line_m2", "line_m4", "line_m8",
                "tight_mass", "ook_low_frac", "ook_mid_frac", "cp_peak", "chirp_slope_hz_s", "lora_sf")
MOD_DETAILS = ("BPSK", "QPSK", "8PSK")      # the only words of the result's "detail" text that are kept

# how numeric fields are compared: weight, scale ("lin" or "log" = ratio), smallest spread
COMPARE = {
    "bandwidth_hz": (3.0, "log", math.log(1.35)),
    "bw_3db_hz": (0.5, "log", math.log(1.6)),
    "baud": (1.5, "log", math.log(1.06)),
    "duty": (0.5, "lin", 0.15),
    "burst_ms": (0.6, "log", math.log(1.8)),
    "envelope_cv": (0.7, "lin", 0.08),
    "freq_std_hz": (0.6, "log", math.log(1.5)),
    "flatness_db": (0.4, "lin", 1.5),
    "line_m1": (0.3, "lin", 0.15),
    "line_m2": (0.3, "lin", 0.15),
    "line_m4": (0.3, "lin", 0.15),
    "line_m8": (0.3, "lin", 0.15),
    "tight_mass": (0.3, "lin", 0.12),
    "ook_low_frac": (0.3, "lin", 0.12),
    "ook_mid_frac": (0.3, "lin", 0.12),
    "deviation_hz": (0.8, "log", math.log(1.3)),
    "levels": (0.5, "lin", 0.6),
    "cp_symbol_us": (0.8, "log", math.log(1.05)),
    "chirp_slope_hz_s": (0.5, "log", math.log(1.3)),
    "lora_sf": (1.0, "lin", 0.6),
}
FREQ_WEIGHT, MOD_WEIGHT, BURST_WEIGHT, BAUD_MISSING_Z = 4.0, 2.0, 1.0, 1.5
Z_CAP, FREQ_Z_CAP = 4.0, 5.0


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def can_save(res: dict) -> str:
    """"" if the result is a signal that can be saved, else why not."""
    if not res or not _num(res.get("bandwidth_hz")) or not _num(res.get("freq")):
        return "There's no signal in this result to save."
    cands = res.get("candidates") or []
    if cands and cands[0].get("name") == "Nothing / noise":
        return "No signal stood out of the noise, so there's nothing to save."
    return ""


def fingerprint(res: dict) -> dict:
    """The shape of an identify() result: only the fields listed in SHAPE_KEYS and FEATURE_KEYS
    (plus FSK deviation and levels, and the OFDM symbol time, worked out from the features)."""
    fp: dict = {}
    for k in SHAPE_KEYS:
        v = res.get(k)
        if k == "modulation":
            if isinstance(v, str) and v:
                fp[k] = v[:24]
        elif k == "bursty":
            if v is not None:
                fp[k] = bool(v)
        elif _num(v) is not None and not isinstance(v, bool):
            fp[k] = _num(v)
    detail = str(res.get("detail") or "")
    sub = next((d for d in MOD_DETAILS if detail == d), "GFSK" if detail.startswith("GFSK") else "")
    if sub:
        fp["subtype"] = sub
    f = res.get("features") or {}
    for k in FEATURE_KEYS:
        v = _num(f.get(k))
        if v is not None:
            fp[k] = v
    cl = f.get("clusters") or []
    try:
        cs = sorted(float(c[0]) for c in cl)
    except (TypeError, ValueError, IndexError):
        cs = []
    if len(cs) >= 2 and fp.get("modulation") in ("2-FSK", "4-FSK"):
        fp["deviation_hz"] = (cs[-1] - cs[0]) / 2
        fp["levels"] = float(len(cs))
    lag, fs_ch = _num(f.get("cp_lag")), _num(f.get("fs_channel"))
    if lag and fs_ch:
        fp["cp_symbol_us"] = lag / fs_ch * 1e6
    if "chirp_slope_hz_s" in fp and not fp["chirp_slope_hz_s"]:
        del fp["chirp_slope_hz_s"]
    return fp


def _mean_spread(vals: list[float], kind: str, floor: float) -> tuple[float, float]:
    """Average and spread of the examples (on a log scale for ratios), never below `floor`."""
    if kind == "log":
        vals = [math.log(abs(v)) for v in vals if v]
        if not vals:
            return 0.0, floor
    m = sum(vals) / len(vals)
    if len(vals) > 1:
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    else:
        sd = 0.0
    return m, max(floor, sd)


class Signal:
    """One saved signal: a name and its examples (fingerprints)."""

    def __init__(self, name: str, examples: list[dict] | None = None):
        self.name = name
        self.examples: list[dict] = list(examples or [])

    def to_json(self) -> dict:
        return {"name": self.name, "examples": self.examples}

    # what the examples have in common ----------------------------------------------------------
    def values(self, key: str) -> list:
        return [e[key] for e in self.examples if key in e]

    def _share(self, key: str, value) -> float:
        vals = self.values(key)
        return sum(1 for v in vals if v == value) / len(vals) if vals else 0.0

    def mean(self, key: str) -> float | None:
        vals = [v for v in self.values(key) if _num(v) is not None]
        return sum(vals) / len(vals) if vals else None

    def most_common(self, key: str):
        vals = self.values(key)
        return max(set(vals), key=vals.count) if vals else None

    def last_saved(self) -> str:
        return max((str(e.get("saved", "")) for e in self.examples), default="")

    def freq_spread(self) -> tuple[float, float]:
        """(average frequency, spread in Hz): the spread is at least half the signal's width, or
        25 ppm (crystal error of the radio and the transmitter), or 2 kHz."""
        f = [float(v) for v in self.values("freq")]
        m = sum(f) / len(f)
        sd = math.sqrt(sum((v - m) ** 2 for v in f) / (len(f) - 1)) if len(f) > 1 else 0.0
        bw = self.mean("bandwidth_hz") or 0.0
        return m, max(sd, 0.5 * bw, 25e-6 * m, 2e3)

    # comparing ------------------------------------------------------------------------------
    def compare(self, fp: dict) -> tuple[float, str]:
        """(closeness 0-1, a few words on how close) of a fingerprint to this signal."""
        if not self.examples or _num(fp.get("freq")) is None or not self.values("freq"):
            return 0.0, ""
        parts: list[tuple[float, float]] = []      # (weight, z)
        far: list[tuple[float, str]] = []
        fm, fsd = self.freq_spread()
        z = min(FREQ_Z_CAP, abs(fp["freq"] - fm) / fsd)
        parts.append((FREQ_WEIGHT, z))
        far.append((z, "frequency"))
        if "modulation" in fp and self.values("modulation"):
            z = 3.0 * (1.0 - self._share("modulation", fp["modulation"]))
            parts.append((MOD_WEIGHT, z))
            far.append((z, "modulation"))
        if "bursty" in fp and self.values("bursty"):
            z = 2.5 * (1.0 - self._share("bursty", fp["bursty"]))
            parts.append((BURST_WEIGHT, z))
            far.append((z, "bursts" if fp["bursty"] else "steady"))
        for key, (w, kind, floor) in COMPARE.items():
            vals = [v for v in self.values(key) if _num(v) is not None]
            mine = _num(fp.get(key))
            if key == "baud" and bool(vals) != (mine is not None):
                parts.append((w, BAUD_MISSING_Z))   # one has a symbol rate, the other none
                far.append((BAUD_MISSING_Z, "symbol rate"))
                continue
            if not vals or mine is None or (kind == "log" and not mine):
                continue
            m, sd = _mean_spread(vals, kind, floor)
            x = math.log(abs(mine)) if kind == "log" else mine
            z = min(Z_CAP, abs(x - m) / sd)
            if key == "chirp_slope_hz_s" and (mine > 0) != (sum(vals) > 0):
                z = Z_CAP                          # up-chirps against down-chirps
            parts.append((w, z))
            far.append((z, key))
        d2 = sum(w * z * z for w, z in parts) / sum(w for w, _z in parts)
        closeness = math.exp(-0.5 * d2)
        return closeness, self._why(fp, closeness, far, fm)

    def _why(self, fp: dict, closeness: float, far: list[tuple[float, str]], fm: float) -> str:
        n = len(self.examples)
        off = fp["freq"] - fm
        off_text = f"{off / 1e3:+.1f} kHz" if abs(off) < 1e6 else f"{off / 1e6:+.3f} MHz"
        bits = [fp.get("modulation", "?"), f"{fp['freq'] / 1e6:.4f} MHz ({off_text} off)"]
        if _num(fp.get("bandwidth_hz")):
            bits.append(f"{fp['bandwidth_hz'] / 1e3:.1f} kHz wide")
        if _num(fp.get("baud")):
            bits.append(f"{fp['baud']:g} Bd")
        text = f"{closeness:.0%} close to your {n} example{'s' if n != 1 else ''}: " + ", ".join(bits)
        worst = max(far, default=(0.0, ""))
        if worst[0] >= 2.0:
            text += f"; most different: {_NICE.get(worst[1], worst[1])}"
        return text


_NICE = {"bandwidth_hz": "width", "bw_3db_hz": "width", "baud": "symbol rate", "duty": "time on the air",
         "burst_ms": "burst length", "envelope_cv": "envelope", "freq_std_hz": "frequency swing",
         "flatness_db": "spectrum shape", "deviation_hz": "FSK deviation", "levels": "FSK levels",
         "cp_symbol_us": "OFDM symbol", "chirp_slope_hz_s": "chirp", "lora_sf": "spreading factor",
         "ook_low_frac": "on/off keying", "ook_mid_frac": "on/off keying", "tight_mass": "FSK levels",
         "line_m1": "carrier line", "line_m2": "PSK lines", "line_m4": "PSK lines", "line_m8": "PSK lines"}


def _key(name: str) -> str:
    return " ".join(str(name).split()).casefold()


class Library:
    """The saved signals, kept in a JSON file (my_signals.json next to my_frequencies.json)."""

    def __init__(self, path: str | None = None):
        self.path = path
        self.signals: list[Signal] = []
        if path:
            self.load()

    # file -----------------------------------------------------------------------------------
    def load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, TypeError):
            data = {}
        out = []
        for d in data.get("signals", []) if isinstance(data, dict) else []:
            try:
                name = " ".join(str(d["name"]).split())
                ex = [_clean(e) for e in d.get("examples", []) if isinstance(e, dict)]
                ex = [e for e in ex if "freq" in e]
                if name and ex:
                    out.append(Signal(name, ex[-MAX_EXAMPLES:]))
            except (KeyError, TypeError, AttributeError):
                continue
        self.signals = out

    def save(self) -> None:
        """Written to a temporary file first, so a crash or full disk can't leave half a library."""
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "signals": [s.to_json() for s in self.signals]}, f, indent=1,
                      ensure_ascii=False)
        os.replace(tmp, self.path)

    # editing ----------------------------------------------------------------------------------
    def names(self) -> list[str]:
        return [s.name for s in self.signals]

    def get(self, name: str) -> Signal | None:
        k = _key(name)
        return next((s for s in self.signals if _key(s.name) == k), None)

    def add(self, name: str, res: dict, when: _dt.datetime | None = None) -> Signal:
        """Save a result under `name`: a new signal, or one more example of the one with that name."""
        name = " ".join(str(name).split())
        if not name:
            raise ValueError("a saved signal needs a name")
        why = can_save(res)
        if why:
            raise ValueError(why)
        fp = fingerprint(res)
        fp["saved"] = (when or _dt.datetime.now()).isoformat(timespec="seconds")
        s = self.get(name)
        if s is None:
            s = Signal(name)
            self.signals.append(s)
            self.signals.sort(key=lambda x: _key(x.name))
        s.examples = (s.examples + [fp])[-MAX_EXAMPLES:]
        self.save()
        return s

    def rename(self, old: str, new: str) -> Signal:
        """Rename a saved signal. Renaming onto another saved name puts the examples together."""
        s = self.get(old)
        new = " ".join(str(new).split())
        if s is None or not new:
            raise ValueError("nothing to rename")
        other = self.get(new)
        if other is not None and other is not s:
            other.examples = (other.examples + s.examples)[-MAX_EXAMPLES:]
            self.signals.remove(s)
            s = other
        else:
            s.name = new
        self.signals.sort(key=lambda x: _key(x.name))
        self.save()
        return s

    def delete(self, name: str) -> bool:
        s = self.get(name)
        if s is None:
            return False
        self.signals.remove(s)
        self.save()
        return True

    def export(self, path: str) -> None:
        """A copy of the library: one row per example in a .csv, or the whole library as JSON."""
        if path.lower().endswith(".csv"):
            cols = ["name", "saved", "freq_mhz", "bandwidth_khz", "modulation", "subtype", "baud", "bursty"]
            extra = sorted({k for s in self.signals for e in s.examples for k in e} -
                           {"name", "saved", "freq", "bandwidth_hz", "modulation", "subtype", "baud", "bursty"})
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(cols + extra)
                for s in self.signals:
                    for e in s.examples:
                        w.writerow([s.name, e.get("saved", ""), f"{e['freq'] / 1e6:.6f}",
                                    f"{e.get('bandwidth_hz', 0) / 1e3:.3f}", e.get("modulation", ""),
                                    e.get("subtype", ""), e.get("baud", "") or "", e.get("bursty", "")]
                                   + [e.get(k, "") for k in extra])
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "signals": [s.to_json() for s in self.signals]}, f, indent=1,
                          ensure_ascii=False)

    # matching ---------------------------------------------------------------------------------
    def match(self, res: dict) -> list[tuple[float, Signal, str]]:
        """[(closeness, saved signal, how close)] for every saved signal, closest first."""
        if can_save(res):
            return []
        fp = fingerprint(res)
        out = []
        for s in self.signals:
            c, why = s.compare(fp)
            if c > 0:
                out.append((c, s, why))
        out.sort(key=lambda t: -t[0])
        return out

    def promote(self, res: dict, ranked: list[dict], limit: int = 8) -> list[dict]:
        """The identifier's ranked guesses with close saved signals on top. Sets res["my_signal"]
        to the closest one ({"name", "closeness", "examples"}) when there is one."""
        close = [m for m in self.match(res) if m[0] >= MATCH_MIN]
        if not close:
            return ranked
        top = max((c.get("confidence", 0.0) for c in ranked), default=0.0)
        mine = []
        for i, (c, s, why) in enumerate(close[:3]):
            conf = min(0.99, max(c, top + 0.01)) if i == 0 else round(c, 2)
            mine.append({"name": f"Looks like your saved signal '{s.name}'", "confidence": round(conf, 2),
                         "reason": why, "saved_name": s.name, "closeness": round(c, 3)})
        c0, s0, _w = close[0]
        res["my_signal"] = {"name": s0.name, "closeness": round(c0, 3), "examples": len(s0.examples)}
        rest = sorted(mine[1:] + ranked, key=lambda c: -c["confidence"])
        return ([mine[0]] + rest)[:limit]


def _clean(e: dict) -> dict:
    """An example read from the file, cut back to fingerprint fields (a hand-edited file can't
    smuggle anything else in, and an old one keeps working)."""
    keep = set(SHAPE_KEYS) | set(FEATURE_KEYS) | {"subtype", "deviation_hz", "levels", "cp_symbol_us"}
    out = {}
    for k, v in e.items():
        if k in keep:
            if k in ("modulation", "subtype"):
                if isinstance(v, str):
                    out[k] = v[:24]
            elif k == "bursty":
                out[k] = bool(v)
            elif _num(v) is not None and not isinstance(v, bool):
                out[k] = _num(v)
        elif k == "saved" and isinstance(v, str):
            out[k] = v[:19]
    return out
