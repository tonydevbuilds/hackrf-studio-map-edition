# Record and play back

Recordings go in a folder named `HackRF Recordings` inside your user folder, for example `C:\Users\you\HackRF Recordings`.
The radio recordings are SigMF files, 8 bits per sample. Each one is a pair: a big `.sigmf-data` file and a small `.sigmf-meta` file. Keep the pair together.
HackRF Studio uses the same folder, so the players here can also play its 8-bit recordings.

## Radio recorder

File: `iq_recorder.grc`

Records everything in a slice of spectrum, so you can tune around in it later.

1. Press Play and set the frequency and gains.
2. Pick a width. Wider makes bigger files.
3. Tick RECORD to start, untick it to stop.
4. The console at the bottom of GRC shows the file name and size.

Tip: At 2 MHz wide, one minute is about 240 MB. Changing the frequency while recording starts a new file.

## Recording player (look)

File: `iq_player.grc`

Replays a recording into a spectrum and waterfall. No radio needed.

1. Press Play. It loops your newest recording.
2. To play another, double-click the box named path and type the full path to a .sigmf-data file, like r'C:\Users\you\HackRF Recordings\name.sigmf-data'.

Tip: If you have no recordings yet, it makes a two-second test one named demo_fm_tone, so you can try it right away.

## Recording player (listen)

File: `iq_player_listen.grc`

Replays a recording and lets you tune to any signal inside it.

1. Press Play.
2. Read a signal's frequency off the picture and subtract the middle frequency. That is the number for Tune, in kHz.
3. Pick the type of signal. For the test recording use Narrow FM voice and 100 kHz: you will hear a tone sliding up and down.

## Voice logger

File: `voice_logger.grc`

Listens to one frequency and saves only the talking to a WAV file.

1. Type the frequency.
2. Press Play. A new WAV file starts each time.
3. Set squelch above the quiet level. Without squelch, hiss gets recorded too.
4. Close the window to finish the file.

Tip: Pauses are cut out, so an hour of a quiet channel may be a minute of audio.
