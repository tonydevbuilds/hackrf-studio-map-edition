# Writing a plugin

A plugin is one Python file that adds a decoder to the Decoders tab. It goes in `Documents\HackRF Studio\Plugins`
(**Tools > Plugins…** opens the folder and can put this example there).

```python
"""Example plugin: tells you when a steady 1750 Hz tone is on the channel."""
import numpy as np

NAME = "Tone 1750"                  # short name, shown in the log
LABEL = "1750 Hz tone (example)"    # next to the tick box in the Decoders tab
MODES = {"NFM"}                     # listening modes it works in: WFM NFM AM USB LSB CW
INPUT = "audio"                     # "audio": what you hear, 48000 samples a second
                                    # "fm": the FM signal before filtering (WFM and NFM only)
                                    # "iq": the tuned channel as complex samples


class Decoder:
    def __init__(self, rate, emit):
        self.rate = rate            # samples per second
        self.emit = emit            # emit("text") adds a line to the Decoders tab
        self.buf = np.zeros(0)
        self.on = False

    def process(self, samples):     # called with each new piece, on the radio's own thread
        self.buf = np.concatenate((self.buf, samples))
        n = int(self.rate // 4)
        while self.buf.size >= n:
            x, self.buf = self.buf[:n], self.buf[n:]
            tone = abs(np.dot(x, np.exp(-2j * np.pi * 1750 * np.arange(n) / self.rate))) / n
            on = tone > 0.5 * np.sqrt(np.mean(x ** 2) + 1e-12)
            if on and not self.on:
                self.emit("Tone heard")
            self.on = on
```

## The rules

- `Decoder` is the only thing a plugin must have. It is made anew each time the mode or bandwidth changes, so don't
  keep anything in it that has to last.
- `process(samples)` gets pieces of any length, one after the other. Keep what's left over for the next call.
- `INPUT` picks what you get: `"audio"` and `"fm"` are real numbers, `"iq"` is complex. `rate` says how many a second.
- `emit(text)` adds a line to the Decoders tab. It also goes into the overnight log and to the phone.
- The code runs on the radio's thread. If it needs more than half of real time, or raises an error, it is stopped and
  the log says why. Use numpy rather than loops over samples.
- You can import numpy, scipy and what comes with Python. The Windows app has nothing else, and leaves out parts of
  scipy and Python that it doesn't use itself.
- Don't decode pagers or phones, and don't break encryption: that's against US law, and we won't list such plugins.

## Safety

A plugin runs with all the rights of the app. HackRF Studio never runs a file from the folder until the user has
switched that exact file on, and asks again after any change to it. That is a check on *which* file runs, not on what
it does: read a plugin before you use it.
