"""Digital TV (ATSC 1.0, North America): channel plan and the GNU Radio receiver process.

HackRF Studio doesn't demodulate 8VSB itself: GNU Radio's gr-dtv does, in the library's
atsc_receiver.grc flowgraph, run headless from radioconda.  It sends the MPEG transport
stream to udp://127.0.0.1:1234 and the Digital TV tab plays it with Qt Multimedia (its
bundled LGPL FFmpeg decodes MPEG-2 video and AC-3 audio; both patents have expired).
Free over-the-air ATSC 1.0 only. ATSC 3.0 (HEVC / AC-4, often encrypted) is not supported.
"""
from __future__ import annotations

import math
import os
import shutil
import sys

UDP_PORT = 1234
STREAM_URL = f"udp://127.0.0.1:{UDP_PORT}"
FLOWGRAPH = os.path.join("02_radio_receivers", "atsc_receiver.grc")


def channel_low_edge(rf: int) -> float:
    """US RF channel -> lower edge in Hz (VHF-lo 2-6, VHF-hi 7-13, UHF 14-36 after the repack)."""
    if 2 <= rf <= 4:
        return (54 + 6 * (rf - 2)) * 1e6
    if 5 <= rf <= 6:
        return (76 + 6 * (rf - 5)) * 1e6
    if 7 <= rf <= 13:
        return (174 + 6 * (rf - 7)) * 1e6
    if 14 <= rf <= 36:
        return (470 + 6 * (rf - 14)) * 1e6
    raise ValueError(f"RF channel {rf} is not a US TV channel (2-36)")


def channel_center(rf: int) -> float:
    return channel_low_edge(rf) + 3e6


def pilot(rf: int) -> float:
    """The ATSC pilot carrier, 309.44 kHz above the lower edge: the easy thing to spot."""
    return channel_low_edge(rf) + 309.440559e3


CHANNELS = list(range(2, 37))


def flowgraph_path() -> str | None:
    from . import grc
    bundled = os.path.join(grc.BUNDLED, FLOWGRAPH)
    if os.path.exists(bundled):
        return grc.working_copy(bundled)          # replaces an outdated unedited copy
    mine = os.path.join(grc.user_folder(), FLOWGRAPH)
    return mine if os.path.exists(mine) else None


def tools(companion: str) -> tuple[str | None, str | None]:
    """python and grcc from the same install as gnuradio-companion."""
    d = os.path.dirname(companion)
    roots = [d, os.path.dirname(d), os.path.dirname(os.path.dirname(d))]
    py = grcc = None
    for r in roots:
        for cand in ("python.exe", "python3", "python", os.path.join("bin", "python3")):
            p = os.path.join(r, cand)
            if py is None and os.path.isfile(p):
                py = p
        for cand in ("grcc.exe", "grcc", os.path.join("Scripts", "grcc.exe"), os.path.join("bin", "grcc")):
            p = os.path.join(r, cand)
            if grcc is None and os.path.isfile(p):
                grcc = p
    if py is None and sys.platform != "win32":
        # (not on Windows: "python3" there may be the Microsoft Store stub or this app's own Python)
        py = shutil.which("python3")
    return py, grcc or shutil.which("grcc")


def receiver_command(companion: str, freq: float, gains=(0, 32, 24)) -> tuple[list[list[str]], str]:
    """Commands to compile and run the ATSC flowgraph, and the folder to run them in.
    gains = (rf, if, bb): any rf gain above 0 turns the HackRF amp (+14 dB) on."""
    from . import grc
    fg = flowgraph_path()
    if fg is None:
        raise FileNotFoundError("The GNU Radio library has no atsc_receiver.grc yet.")
    py, grcc = tools(companion)
    if not py or not grcc:
        raise FileNotFoundError("Couldn't find GNU Radio's python and grcc next to gnuradio-companion.")
    work = os.path.join(grc.user_folder(), "_run")
    os.makedirs(work, exist_ok=True)
    name = os.path.splitext(os.path.basename(fg))[0]
    rf, if_, bb = gains
    return ([[grcc, "-o", work, fg],
             [py, "-u", os.path.join(work, name + ".py"), "--freq", f"{freq:.0f}",
              "--rf-gain", str(rf), "--if-gain", str(if_), "--bb-gain", str(bb)]], work)



# ---- what the receiver prints ------------------------------------------------------------------
# GNU Radio on Windows prints this for nearly every block at start-up: harmless (Windows maps
# memory in 64 KiB steps), but it floods the log and hides the messages that matter.
_NOISE = ("buffer_double_mapped", "allocation granularity", "consider padding", "vmcircbuf")


def is_noise(line: str) -> bool:
    s = line.strip()
    return not s or s == "bytes." or any(n in s for n in _NOISE)


SAMPLE_RATE = 12e6          # the atsc_receiver flowgraph's rate


def parse_status(line: str) -> dict | None:
    """'TVSTATUS t=3.0 samples=36000000 agc=812 packets=0 bad=0' -> dict, else None."""
    s = line.strip()
    if not s.startswith("TVSTATUS"):
        return None
    out = {}
    for part in s.split()[1:]:
        k, _, v = part.partition("=")
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out if "t" in out else None


class LockMonitor:
    """Turns the receiver's once-a-second TVSTATUS lines into one plain sentence.

    state: 'starting', 'no_samples', 'slow', 'no_lock', 'weak', 'locked'."""

    def __init__(self, rf: int, rate: float = SAMPLE_RATE):
        self.rf = rf
        self.rate = rate
        self.prev: dict | None = None
        self.state = "starting"
        self.good_pct = 0.0
        self.msps = 0.0
        self.level_db = None
        self.no_lock_s = 0.0

    def feed(self, st: dict) -> str:
        p, self.prev = self.prev, st
        t = st.get("t", 0.0)
        if p is None:
            return self.say("starting", f"Receiver running ({t:.0f} s)… waiting for the radio.")
        dt = max(1e-3, t - p.get("t", 0.0))
        ds = st.get("samples", -1) - p.get("samples", -1)
        self.msps = max(0.0, ds / dt / 1e6) if st.get("samples", -1) >= 0 and p.get("samples", -1) >= 0 else 0.0
        agc = st.get("agc", -1)
        # the AGC brings the channel to a fixed level: its gain says how strong the channel came in
        self.level_db = -20 * math.log10(agc / 4.0) if agc and agc > 0 else None
        pk, bad = st.get("packets", 0), st.get("bad", 0)
        ppk, pbad = p.get("packets", 0), p.get("bad", 0)
        if pk < ppk:                              # decoder was restarted to lock on again
            ppk, pbad = 0, 0
        new, new_bad = pk - ppk, bad - pbad
        ch = f"RF channel {self.rf}"
        if self.msps < 0.5:
            if t < 8:
                return self.say("starting", f"Waiting for the HackRF ({t:.0f} s)…")
            return self.say("no_samples", "The HackRF isn't sending anything to the receiver. Check that it's "
                                          "plugged in and not in use by another program (SDR#, GNU Radio "
                                          "Companion), then press Stop and Watch again.")
        slow = self.msps < 0.9 * self.rate / 1e6
        lvl = "" if self.level_db is None else f", channel level {self.level_db:+.0f} dB"
        if new > 0:
            self.no_lock_s = 0.0
            self.good_pct = 100.0 * (new - new_bad) / new
            if self.good_pct >= 99:
                return self.say("locked", f"Locked on {ch}: {self.good_pct:.0f}% good packets{lvl}. "
                                          "The picture should appear within a few seconds.")
            if self.good_pct >= 50:
                return self.say("weak", f"Locked on {ch}, but only {self.good_pct:.0f}% good packets{lvl}: "
                                        "the picture will break up. Move or aim the antenna, or try a little "
                                        "more or less gain.")
            return self.say("weak", f"Barely locked on {ch} ({self.good_pct:.0f}% good packets{lvl}): too weak, "
                                    "or so strong it overloads. Try the amp off and lower gains first.")
        self.no_lock_s += dt
        if slow:
            return self.say("slow", f"Your PC is only keeping up with {self.msps:.1f} of {self.rate / 1e6:.0f} "
                                    "million samples a second, so the TV decoder can't lock. Close other "
                                    "programs or the app's own scans while watching TV.")
        if self.no_lock_s < 25:
            return self.say("no_lock", f"Radio OK ({self.msps:.1f} Msps){lvl}. Looking for the TV signal on "
                                       f"{ch} ({self.no_lock_s:.0f} s)…")
        return self.say("no_lock", f"No TV signal found on {ch} after {self.no_lock_s:.0f} s (radio OK{lvl}). "
                                   "Check that a station really broadcasts on this RF channel where you are "
                                   "(RF channel, not the number on the TV), look for its pilot line on the "
                                   "spectrum, and try more gain or the amp.")

    def say(self, state: str, text: str) -> str:
        self.state = state
        return text
