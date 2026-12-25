# Developing HackRF Studio 2

This repo is version 2.x (receives and transmits). The receive-only original, 0.x, is developed in
[tonydevbuilds/hackrf-studio](https://github.com/tonydevbuilds/hackrf-studio); don't mix their releases.

[← Back to the README](../README.md)

How to run from source is in the [README](../README.md#build-and-run-from-source).

## Publishing an update
1. Bump `__version__` in `hackrf_studio/__init__.py` (e.g. `2.0.1`), commit and push to `main`.
2. On GitHub: **Releases → Draft a new release**, tag `v2.0.1` (create it on `main`), add notes, **Publish**.
3. GitHub Actions (`.github/workflows/release.yml`) builds the Windows .exe, runs its self-check, and attaches `HackRF-Studio-2-Windows.zip` to that release (about 10 minutes). Installed copies offer it under **Help → Check for updates** (and check quietly once a day).

To build the .exe locally instead: run `tools\build_exe.bat` (after `setup_windows.bat`).

## Code layout
```
hackrf_studio/
  app.py            main window: controls, tuning logic, menus, start and stop
  app_*.py          the rest of the main window, by subject: look, gpu, updates, receivers, drones, sweeps, radio,
                    extras (mystery signal, macros, overnight log, plugins)
                    (mix-in classes; `self` is the window), and app_common.py for what they share
  transmit.py       what may be sent, the signals, and the sending thread; transmit_view.py is its tab.
                    Every limit is checked here: keep it that way
  edition.py        app name, settings and shortcuts of the standard and GPU editions
  engine.py         radio thread: source → recorders, ADS-B/AIS, scanner, Remote ID, FPV video, meters, spectrum,
                    demodulator → audio → decoders
  sources.py        HackRF (SoapySDR), file playback, simulator (with RDS, CTCSS, Morse, APRS, AIS, Remote ID and
                    FPV video test signals)
  dsp.py            mixer, polyphase decimators, FM/AM/SSB/CW demodulators, spectrum
  adsb.py           Mode S demodulator, CRC + 1-bit error fix, CPR position decoding, tracker
  decoders/         rds, aprs (AFSK + AX.25), ais (GMSK), same, tones (CTCSS/DCS/DTMF), morse, ft8, rtty, sstv, wefax, vor; hub.py runs them;
                    ism*.py (sensors), remotes.py (remote types, never codes);
                    remoteid (ASTM F3411 messages), ble (Bluetooth LE advertising), wifi (802.11 DSSS/OFDM beacons)
  drones.py         Remote ID receiver: listen plans (Bluetooth / Wi-Fi channels), routing into the drone tracker
  fpv.py            analog FPV video decoder (FM → NTSC/PAL picture) and the FPV channel tables; fpv_view.py is its tab
  dronefinder.py    drone-band sweep and signal guesses; finder_view.py + drones_view.py are the Drones tab
  rfmeter.py        channel power scan and the strength tracker (radio thread)
  avi.py            tiny Motion-JPEG .avi writer for video recordings
  scanner.py        scanner logic (runs on the radio thread); scanner_view.py is its tab
  survey.py         hackrf_sweep runner, sweep accumulator, peak finder; survey_view.py is its tab
  remotefinder.py   finds a remote's frequency; subfile.py + sub_view.py read Flipper .sub files
  antenna.py        antenna length calculator; sensormap.py puts weather sensors on the map
  autotune.py       Snap to signal / Jump to strongest (pure numpy, skips locked-out ranges)
  macros.py         saved setups with a key (macros.json); macros_view.py is their dialog
  nightlog.py       overnight log, taking turns, the summary; night_view.py has its windows
  plugins.py        other people's decoders, off until that exact file is allowed; plugins_view.py; see PLUGINS.md
  lockout.py        auto-tune lockout list (tagged, saved to lockouts.json); lockout_view.py is its dialog
  catalog.py        the frequency list without GUI code (used by the app, scanner and Excel builder)
  views.py          spectrum + waterfall widget
  aircraft_view.py  Leaflet map (aircraft, ships, APRS, drones) + tables
  netplanes.py      planes from the internet (adsb.lol), a layer that is off until switched on
  mappacks.py       map packs: checks, installs and removes the .zip files; web/mappack.js draws them
  decoders_view.py  Decoders tab
  assistant.py      the help assistant without GUI: question → answer and buttons; assistant_topics.py is what it knows
                    (add a Topic when you add a feature), txlaw.py answers "can I transmit on...?"
  localai.py        the optional small AI: pinned downloads, llama-server on 127.0.0.1, prompts
  assistant_view.py the Ask panel; app_assistant.py is its place in the main window
  presets_view.py   frequency list panel with right-click actions
  updater.py        GitHub Releases update check + self-install; checks on the next start that it worked
  presets.json      built-in frequency list (edit freely)
  web/              map page + bundled Leaflet 1.9.4
packaging/          PyInstaller spec + launcher for the standalone .exe
tools/              build_exe.bat, fix_qt_dll_conflict.py, make_presets.py (writes presets.json),
                    make_frequency_xlsx.py (writes the Excel file from it), make_icons.py
tests/              self-tests (no hardware): python -m pytest tests
```
