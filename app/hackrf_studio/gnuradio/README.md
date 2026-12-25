# GNU Radio library for the HackRF One

32 ready-made flowgraphs for GNU Radio Companion 3.10 (the version radioconda installs).
Everything here only receives. Nothing transmits.

New to GNU Radio? Do "First time" below, then come back for more.

## First time: hear an FM station

1. Unzip the whole folder into your Documents folder. Do not run it from inside the zip.
2. Screw an antenna onto the HackRF, then plug it into USB.
3. Close HackRF Studio and any other radio program. Only one program can use the HackRF at a time.
4. Open GNU Radio Companion from the Start menu.
5. Choose File > Open, go into `02_radio_receivers`, and pick `fm_radio.grc`.
6. Press the Play button in the toolbar, or F6. The first start can take several seconds.
7. A window opens. Type a local station into the Station box, for example 98.1, and press Enter.
8. If it is hissy, raise "IF gain" one step at a time. If it sounds rough or the picture fills up, lower it.
9. To stop, close that window.

A flowgraph is a drawing of a radio. Each box does one job, and the signal follows the arrows from left
to right. You can double-click any box to see its settings. If you change something and it breaks, close the
file without saving and open it again.

## The controls you will see everywhere

| Control | What it does |
| --- | --- |
| Frequency or Station | Where to listen, in MHz. Type a number or drag. |
| IF gain | Main sensitivity control, 0 to 40. Start here. |
| Baseband gain | Second sensitivity control, 0 to 62. Raise it after IF gain. |
| RF amp | Extra boost for very weak signals. Leave it off near strong transmitters. |
| Squelch | Mutes the hiss between voices. -100 means always open. |
| Volume | Sound level. |
| Fine tune | Slides the tuning a little if a signal sits off to one side. |

How to set squelch: wait until nobody is talking, look at the Signal level number, and set squelch about
5 higher than that. If the quiet level is -62, use -57.

## What is in each folder

| Folder | What it is for | Radio needed? |
| --- | --- | --- |
| `01_start_here` | See signals and check that the HackRF works | Yes |
| `02_radio_receivers` | Listen: FM, aircraft, weather, marine, walkie-talkies, CB, ham. Watch: digital TV | Yes |
| `03_record_and_play` | Record radio to disk and play it back | Only to record |
| `04_planes_ships_data` | Plane tracker, ship tracker, APRS, sensor bursts | Yes |
| `05_learn` | Eight short lessons on how radio works | Only lesson 8 |

## Every flowgraph

**01_start_here**

- `spectrum_waterfall.grc`: Shows every signal around one frequency, up to 20 MHz at once.
- `spectrum_osmocom.grc`: The same picture through the osmocom driver instead of Soapy.

**02_radio_receivers**

- `fm_radio.grc`: Ordinary FM stations, 87.9 to 107.9 MHz.
- `fm_radio_stereo.grc`: The same, with left and right sound.
- `fm_radio_rds.grc`: Also reads RDS, the hidden text with the station name and song.
- `noaa_weather_radio.grc`: Round-the-clock US weather broadcasts.
- `airband_receiver.grc`: Pilots and air traffic control, 118 to 137 MHz, AM.
- `nbfm_receiver.grc`: Two-way radio on any frequency from 25 to 1000 MHz.
- `am_receiver.grc`: AM on any frequency, including shortwave.
- `ssb_receiver.grc`: Ham radio voice on shortwave, and Morse code.
- `marine_vhf.grc`: Boats, harbors and the Coast Guard.
- `walkie_talkie.grc`: FRS, GMRS and MURS channels.
- `digital_tv.grc`: Watch over-the-air US digital TV in VLC, a free video player.
- `atsc_receiver.grc`: The same TV receiver without a window. HackRF Studio starts this one for you.
- `cb_radio.grc`: All 40 US CB channels, AM.

**03_record_and_play**

- `iq_recorder.grc`: Records everything in a slice of spectrum, so you can tune around in it later.
- `iq_player.grc`: Replays a recording into a spectrum and waterfall. No radio needed.
- `iq_player_listen.grc`: Replays a recording and lets you tune to any signal inside it.
- `voice_logger.grc`: Listens to one frequency and saves only the talking to a WAV file.

**04_planes_ships_data**

- `adsb_plane_tracker.grc`: A live table and simple map of planes around you, using the gr-adsb blocks that come with radioconda.
- `adsb_pulse_viewer.grc`: Shows the raw pulses of one plane message. Good for checking your antenna.
- `ais_ship_tracker.grc`: A live table and map of ships, from both AIS channels at once.
- `aprs_receiver.grc`: Ham radio positions, weather and short messages.
- `ism_burst_viewer.grc`: Catches the short bursts that weather sensors, tire sensors and other gadgets send.

**05_learn**

- `lesson1_signals.grc`: One signal seen two ways: over time, and sorted by frequency.
- `lesson2_sampling.grc`: What goes wrong when you sample too slowly.
- `lesson3_filters.grc`: Keep some frequencies and throw away the rest.
- `lesson4_am.grc`: Puts a tone on a carrier by changing its strength, then gets it back.
- `lesson5_fm.grc`: Puts a tone on a carrier by changing its frequency.
- `lesson6_tuning.grc`: Three pretend stations, at -70, 0 and +60 kHz.
- `lesson7_digital.grc`: Digital radio sends dots, and each dot stands for bits.
- `lesson8_center_spike.grc`: Uses the HackRF. Shows the false signal in the middle and two ways to deal with it.

Each folder has its own README.md with steps for every flowgraph in it.

## If something goes wrong

**"No devices found", or an error that mentions SoapySDR, hackrf or make.** The HackRF is unplugged or another
program is using it. Close HackRF Studio, unplug the HackRF, wait five seconds and plug it back in. If it still fails,
open "radioconda Prompt" from the Start menu and type `hackrf_info`. If that finds the HackRF, try
`01_start_here/spectrum_osmocom.grc`, which uses the other driver. If `hackrf_info` finds nothing, the USB driver is
not set up: the radioconda page explains it under "HackRF" (https://github.com/radioconda/radioconda-installer).

**"Unsupported sample rate".** Some versions of the HackRF driver only accept whole MHz. Every flowgraph here uses whole
MHz, so this means you have the first version of this library, or samp_rate was changed. Use the newest zip, and only
set samp_rate to whole MHz from 2 to 20.

**A box is red, or GRC says a block is missing.** Three flowgraphs use add-ons that come with radioconda:
`adsb_plane_tracker` (gr-adsb), `fm_radio_rds` (gr-rds) and `spectrum_osmocom` (gr-osmosdr). The others need only GNU Radio itself.

**Permission denied when you press Play.** GRC writes a small .py file next to the flowgraph, so the folder must be
one you can write to, such as Documents.

**The letters O, D or aO in the console.** The PC could not keep up. Choose a smaller width, or close other programs.

**There is a tall spike in the exact middle of the spectrum.** That is normal for the HackRF and is not a station.
Lesson 8 shows why.

**No sound.** Check that Windows is using the right speakers, that squelch is at -100, and that Volume is up.

## How these were checked

Every file was made and validated by GNU Radio 3.10.12 and compiled with `grcc`. The receivers and decoders were then
run with made-up test signals. Every flowgraph that uses the HackRF was also run through the real HackRF driver software,
versions 0.3.5 and 0.3.6, connected to a pretend HackRF. The TV receiver decoded a made-up TV channel with picture and
sound, but VLC itself was not part of that test. None of this is the same as a real HackRF on Windows, so the starting
gains are sensible guesses.

Listen responsibly: do not record or pass on private conversations. Radio rules vary by place.
