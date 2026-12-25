"""FPV auto-scan: sweep the video channels like a scanner and stop on live analog video.

The GUI thread drives it (about 30 times a second):

  scan   the radio thread measures channel power (rfmeter.ChannelPowerScan); as soon as
         a channel stands `THRESH_DB` over the noise it becomes a candidate
  try    the video decoder runs on the candidate; if the picture locks within TRY_S it is
         a feed (logged in `hits`), otherwise it's something else (Wi-Fi, a digital video
         link, radar...) and that channel is skipped for NOT_VIDEO_SKIP_S
  watch  stay while the picture is locked; when it's gone for LOST_S, scan again.
         With `cycle_s` set, move on after that long so several feeds take turns.

`next()` (the Next button) skips the current feed for a minute. Pure logic, no Qt.
"""
from __future__ import annotations

import time

THRESH_DB = 10.0          # carrier this far over the noise -> worth a look
TRY_S = 2.5               # time for the decoder to lock
LOST_S = 3.0              # picture gone this long -> back to scanning
NOT_VIDEO_SKIP_S = 60.0   # carrier but no picture: leave that channel alone for a while
LOST_SKIP_S = 5.0         # a feed that just ended: don't jump straight back onto its noise
NEXT_SKIP_S = 60.0        # skipped with Next
CYCLE_SKIP_S = 30.0       # moved on by the cycle timer: let the others have a turn
MIN_MEASURED = 6          # channels measured before the noise estimate is trusted mid-sweep


class FpvAutoScan:
    def __init__(self, channels: list[tuple[str, float]], cycle_s: float | None = None):
        self.channels = list(channels)            # [(label, Hz)]
        self.cycle_s = cycle_s
        self.state = "scan"
        self.skip: dict[float, float] = {}        # Hz -> skipped until (monotonic time)
        self.current: tuple[str, float, float] | None = None   # (label, Hz, dB over noise)
        self.since = 0.0                          # when the state began
        self.last_lock = 0.0
        self.hits: list[dict] = []                # feeds found, newest last
        self.sweeps = 0
        self._resume_after: float | None = None   # Hz the next sweep starts after

    # ---- scanning ---------------------------------------------------------------------
    def sweep_channels(self, now: float | None = None) -> list[tuple[str, float]]:
        """Channels for the next sweep: the ones not skipped, starting after the last feed."""
        now = time.monotonic() if now is None else now
        self.skip = {f: t for f, t in self.skip.items() if t > now}
        ring = list(self.channels)
        if self._resume_after is not None:        # carry on from the channel after the last feed
            k = next((i for i, c in enumerate(ring) if c[1] == self._resume_after), -1)
            ring = ring[k + 1:] + ring[:k + 1]
        chans = [c for c in ring if c[1] not in self.skip]
        if not chans:                             # everything skipped: look at all of them anyway
            chans = ring
        self.state, self.since = "scan", now
        return chans

    def pick(self, results, measured: int, done: bool, now: float | None = None):
        """results: [(label, Hz, dBFS, dB over noise)] from the running sweep.
        Returns the channel to try, or None to keep scanning."""
        now = time.monotonic() if now is None else now
        if measured < MIN_MEASURED and not done:
            return None
        best = None
        for lab, hz, _lv, above in results:
            if above < THRESH_DB or self.skip.get(hz, 0) > now:
                continue
            if best is None or above > best[2]:
                best = (lab, hz, above)
        if best is None and done:
            self.sweeps += 1
        return best

    # ---- trying / watching --------------------------------------------------------------
    def start_try(self, cand: tuple[str, float, float], now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self.current, self.state, self.since = cand, "try", now

    def on_stats(self, stats: dict | None, now: float | None = None) -> str | None:
        """Video decoder stats for the current channel. Returns "scan" when it's time to
        go back to scanning, otherwise None."""
        now = time.monotonic() if now is None else now
        if self.current is None:
            return "scan"
        locked = bool((stats or {}).get("locked"))
        lab, hz, above = self.current
        if self.state == "try":
            if locked:
                self.state, self.since, self.last_lock = "watch", now, now
                self.hits.append({"time": time.time(), "label": lab, "hz": hz, "above": above,
                                  "standard": (stats or {}).get("standard") or ""})
                del self.hits[:-200]
                return None
            if now - self.since > TRY_S:
                return self._leave(NOT_VIDEO_SKIP_S, now)
            return None
        if self.state == "watch":
            if locked:
                self.last_lock = now
                if self.cycle_s and now - self.since > self.cycle_s:
                    return self._leave(CYCLE_SKIP_S, now)
                return None
            if now - self.last_lock > LOST_S:
                return self._leave(LOST_SKIP_S, now)
        return None

    def next(self, now: float | None = None) -> str:
        """Skip the current channel (the Next button)."""
        now = time.monotonic() if now is None else now
        if self.current is None:
            return "scan"
        return self._leave(NEXT_SKIP_S, now)

    def _leave(self, skip_s: float, now: float) -> str:
        _lab, hz, _ab = self.current
        self.skip[hz] = now + skip_s
        self._resume_after = hz
        self.current = None
        self.state, self.since = "scan", now
        return "scan"

    def describe(self) -> str:
        if self.state == "scan":
            return "Auto-scan: sweeping for video…"
        lab, hz, above = self.current or ("", 0.0, 0.0)
        what = "checking" if self.state == "try" else "watching"
        return f"Auto-scan: {what} {lab} ({hz / 1e6:.0f} MHz, {above:+.0f} dB)"
