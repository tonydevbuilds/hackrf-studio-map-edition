# HackRF Studio 2

**A radio workbench for the HackRF One on Windows. Version 2 receives and transmits.** Watch the spectrum, listen, decode, map aircraft, ships and drones, scan trunked radio systems and much more, from one app, with no command line. It also runs on macOS and Linux from source.

[**⬇ Download the latest release**](https://github.com/tonydevbuilds/hackrf-studio-2/releases/latest) · [Step-by-step booklet (PDF)](docs/guide/HackRF-Studio-2-Guide.pdf) · [User guide](docs/USER_GUIDE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Developing](docs/DEVELOPING.md)

![HackRF Studio: live spectrum and waterfall on the FM band](docs/images/hero_spectrum_waterfall.jpg)

> **This version can transmit.** It is off every time the app opens, and you need a ham license for the ham bands. See [Transmitting and the law](#transmitting-and-the-law). The receive-only original is [HackRF Studio 0.x](https://github.com/tonydevbuilds/hackrf-studio).

## Which version is which?

| | **HackRF Studio 2** (this repo) | **HackRF Studio** (the original) |
|---|---|---|
| Repo | [tonydevbuilds/hackrf-studio-2](https://github.com/tonydevbuilds/hackrf-studio-2) | [tonydevbuilds/hackrf-studio](https://github.com/tonydevbuilds/hackrf-studio) |
| Version numbers | **2.0.0** and up | **0.x** |
| Radio | Receives **and transmits** (ham bands, and your own fixed-code remotes) | **Receives only** |
| Added in 2 | Transmit tab, FT8, RTTY, slow-scan TV, weather fax and VOR decoders, 43 more sensors, remote finder, `.sub` viewer, antenna calculator | |
| App name on your PC | HackRF Studio 2 / HackRF Studio 2 GPU | HackRF Studio / HackRF Studio GPU |
| Downloads | `HackRF-Studio-2-…zip` | `HackRF-Studio-…zip` |

They install side by side, and each updates only from its own repo. Version 2 starts with a copy of your 0.x settings and scanner favorites; your frequency list, lockouts and recordings are shared. Want an app that can't transmit at all? Use the original.

---

## What it does

### 📈 Spectrum, waterfall and listening
- **Live spectrum + waterfall** up to 20 MHz wide; click anywhere to tune, mouse-wheel to zoom, drag to pan
- **Fully adjustable display**: 13 waterfall colour sets, contrast, waterfall speed, averaging, peak/min/average traces with their own colours, line width and fill, all saved between runs
- **Scopes** beside the spectrum: oscilloscope, IQ constellation, persistence (density) spectrum and audio spectrum
- Opens on **FM radio** when a HackRF is plugged in, so there's something to see straight away
- **Listen** to wideband FM (broadcast), narrowband FM, AM, USB/LSB and CW, with squelch and volume
- **Auto tune**: *Snap to signal* (S) and *Jump to strongest* (J), plus a tagged, saved **lockout list** (L) of frequencies they should skip
- **Mystery signal** (I): goes to the strongest signal around and says what it probably is
- **Macros**: save a whole setup and bring it back with one key
- **Scheduled scans** with a daily log, and **My signals**: save a signal you know and the app recognizes it next time
- **Overnight log**: listens while you sleep and shows a morning summary of what it heard
- **819 built-in frequencies** in 24 groups (FM, airband, NOAA weather, marine, FRS/GMRS, MURS, CB, ham VHF/UHF and HF, satellites, public-safety interop, rail, IoT, TV, Wi-Fi, drones and FPV, cellular…), searchable, plus your own list (import/export Excel or CSV)
- **Scanner** for any group or custom range (hold, skip, lock out, CSV log) and a **band survey** from 1 MHz to 6 GHz with `hackrf_sweep`
- **Frequency correction** (ppm) for a radio whose crystal is a little off
- **Record** raw IQ (SigMF) and audio (WAV); **play back** recordings and decode them later
- **History**: scroll back through the last 10 minutes of waterfall, save a slice as IQ, or **Identify** what a signal probably is

### 📤 Transmit
- **Ham signals with your call sign in every transmission**: Morse, voice, slow-scan TV pictures, FT8, RTTY and an APRS status
- **Your own remote**: one press of a fixed-code remote from a Flipper `.sub` RAW recording. Rolling codes (most cars and garage doors) are refused
- Off at every start, asks before the first send, lowest power by default, a time limit, and a red sign while it sends
- **Practice**: with the simulator picked, everything runs but nothing is sent

![The Transmit tab, practicing with the simulator](docs/images/transmit.png)

### 🔤 Decoders
- **FT8**, **RTTY**, **slow-scan TV** pictures, **weather fax** charts, and **VOR** beacons (your bearing from the beacon)
- RDS (station name and song), CTCSS/DCS tone codes, DTMF, APRS, SAME weather alerts, Morse (5 to 40 WPM)
- ACARS aircraft text messages, LoRa / Meshtastic public channel, weather-balloon radiosondes, Meteor-M2 weather-satellite pictures

### 🗺 Aircraft, ships and drones on one map
- **Aircraft** from ADS-B (1090 MHz), **ships** from AIS, **APRS** stations, **weather balloons** and **drones with their pilots** (Remote ID over Bluetooth and Wi-Fi), with trails and tables
- **Drone signal finder**: sweeps the drone bands, guesses what each signal is and tracks one signal's strength for direction finding
- **Analog FPV video** on 900 MHz to 5.8 GHz, with auto-scan, snapshots and .avi recording
- **Alerts** when a drone comes close, a watched plane or ship appears, or a plane squawks an emergency
- **Signal heat map**: walk or drive and paint a signal's strength on the map

### 📟 Trunk scanner
- Works like a handheld digital scanner: favorites lists of systems, sites, departments and talkgroups; Scan, Hold, Lockout, Priority, Skip, Avoid encrypted; location-based sites
- Follows calls with audio for **P25 Phase 1** and analog systems (SmartNet, EDACS, LTR, MPT 1327, conventional FM); shows DMR, NXDN and TETRA calls without audio
- Imports Uniden Sentinel favorites and RadioReference CSVs, and **finds control channels by itself**
- Found control channels are saved in a list; one tap locks the scanner onto one
- **US list** built in: trunked public safety and business systems, railroad base stations, airports and ham repeaters near you, by state or by name. Pick a trunked system and the app finds its control channel
- Ready-to-scan lists: NOAA weather, marine, railroad, airband, FRS/GMRS, MURS, public safety interop and ham calling

### 🌡 Sensors, meters and rail
- **Sensors** on 433, 915 and 315 MHz: weather stations, thermometers, rain and wind gauges, tire-pressure (TPMS) sensors, 43 more kinds than 0.x; weather sensors can be placed on the map
- **Remote finder**: hold a remote's button near the antenna to find its frequency, and **name that remote** (its type only, never its code)
- **`.sub` viewer** for Flipper Zero Sub-GHz files, and an **antenna length calculator** in the Tools menu
- **Utility meters** on 910–920 MHz: electric, gas and water readings (Itron ERT SCM, SCM+, IDM, Neptune R900; unencrypted meters only)
- **Railroad**: End-of-Train / Head-of-Train telemetry, AAR channels with every defect-detector call saved as a clip, and activity-only views for PTC, toll tags and key fobs

### 📺 Digital TV
- Watch free over-the-air **ATSC 1.0** stations inside the app (GNU Radio demodulates, the built-in player shows the picture); plays .ts recordings too

### 📶 Wi-Fi hotspot locator and 📷 camera finder
- **Wi-Fi hotspots**: nearby networks from their beacons with signal strength, channel and security, and a meter to walk to one (detection only)
- **Camera finder**: finds analog video transmitters and Wi-Fi cameras nearby, with a strength meter (and tone) to walk to them

### 🧩 GNU Radio menu
- A library of ready-made HackRF flowgraphs: open any in GNU Radio Companion to see and edit the blocks, **run it on the radio**, or put back the original; your edited copies are kept under *My flowgraphs*

### 🎨 Looks: skins and styles
- **7 skins** (colour schemes): Midnight, Scanner LCD, Night vision (red), Tactical green, Deep ocean, Daylight and Starship
- **10 styles** (layouts): Standard, Dispatch console, Military, Hacker, Steampunk, Analog, three **vintage** receiver faceplates ('70s chrome, '80s brushed aluminum, walnut hi-fi with swing meters) and an original **Starship bridge console** design
- Text size from the *Text* menu

### 💬 Help assistant
- **Ask** (F1) in plain English: how to do something, what the tuned signal is, which settings to use, or to set up a scan. Buttons under each answer do the step for you
- **Two engines, your choice**: a built-in guide with no AI, or a small AI that runs on your PC (optional 2.5 GB download, works offline)

### 📱 Phone remote
- Use the app from your phone's browser on the same Wi-Fi: spectrum, tuning, presets, receivers, gains, the live map, macros, decoded messages, the overnight log and audio. The phone can't transmit. **Scan the QR code** to open it and log in (a one-time code, valid 10 minutes); a PIN keeps others out

### ⚡ GPU edition
- **HackRF Studio 2 GPU** moves the heavy work (waterfall, listening filters, the multi-channel filter bank behind trunking, ACARS, railroad and the trunk scanner, FPV video) to an NVIDIA graphics card, after timing each job on the card and on the processor and using the faster one
- Manual **Processor / GPU split** per task, a balance slider and a GPU memory cap, with live **CPU and GPU monitors** on the status bar
- Richer visuals: FFT up to 65536 points, faster waterfall, smooth GPU persistence and a **3D waterfall**

### 🧩 Plugins
- Add decoders other people wrote, or [write your own](docs/PLUGINS.md) in a few lines of Python. Each one is off until you allow it

### 🔌 Other radios and a simulator
- RTL-SDR, Airspy R2/Mini and HF+, SDRplay, LimeSDR, ADALM-Pluto and bladeRF work too; tabs a radio can't handle are greyed out
- A **simulator** source lets you try everything without a radio plugged in

---

## Screenshots

| | |
|---|---|
| ![Aircraft on the live map](docs/images/map_aircraft.jpg)<br>**Aircraft map** (ADS-B) | ![Drones and their pilots on the map](docs/images/map_drones.jpg)<br>**Drones and pilots** (Remote ID) |
| ![Trunk scanner](docs/images/trunk_scanner.jpg)<br>**Trunk scanner** | ![Decoders log](docs/images/decoders.jpg)<br>**Decoders** |
| ![Digital TV](docs/images/digital_tv.jpg)<br>**Digital TV** (ATSC) | ![Analog FPV video](docs/images/fpv_video.jpg)<br>**FPV video** |
| ![Sensors](docs/images/sensors.jpg)<br>**Sensors** (433/915/315 MHz) | ![Utility meters](docs/images/utility_meters.jpg)<br>**Utility meters** |
| ![Railroad channels](docs/images/railroad.jpg)<br>**Railroad & vehicles** | ![Band survey](docs/images/band_survey.jpg)<br>**Band survey** (1 MHz–6 GHz) |
| ![Wi-Fi hotspot locator](docs/images/wifi_hotspots.jpg)<br>**Wi-Fi hotspot locator** | ![Camera finder](docs/images/camera_finder.jpg)<br>**Camera finder** |
| ![Scanner](docs/images/scanner.jpg)<br>**Scanner** | ![GNU Radio menu](docs/images/gnuradio_menu.jpg)<br>**GNU Radio menu** |
| ![Phone remote with QR code](docs/images/phone_remote.jpg)<br>**Phone remote** with QR pairing | ![GPU acceleration dialog](docs/images/gpu_dialog.png)<br>**GPU edition**: per-job timings |
| ![Vintage walnut style](docs/images/style_vintage.jpg)<br>**Vintage walnut** style | ![Starship style](docs/images/style_starship.jpg)<br>**Starship** style and skin |
| ![All skins](docs/images/skins_overview.jpg)<br>**Skins** | ![Styles](docs/images/styles_overview.jpg)<br>**Styles** |

![Auto-tune lockout list](docs/images/autotune_lockouts.png)<br>
**Auto-tune lockouts**: lock out a frequency, tag it, and Snap / Jump skip it from then on.

---

## Download and install (Windows)

1. Go to the [**Releases page**](https://github.com/tonydevbuilds/hackrf-studio-2/releases/latest) and download one of the two zips:

   | Zip | Edition | For |
   |---|---|---|
   | `HackRF-Studio-2-Windows.zip` | **Standard** | Any Windows PC |
   | `HackRF-Studio-2-GPU-Windows.zip` | **GPU** | PCs with an NVIDIA graphics card (GTX 900 series or newer, driver from 2023 or newer) |

2. Unzip the whole folder somewhere to keep it, for example `%LOCALAPPDATA%\Programs\HackRF Studio 2` (right-click the zip → *Extract All*; don't run it from inside the zip), then run **HackRF Studio 2.exe** in that folder. Nothing else to install.
3. On the first start the app adds itself to the Start menu and asks whether you'd also like a **desktop icon**. Changed your mind later? *Tools → Create desktop icon*.
4. On a PC that has never used a HackRF, see *READ ME FIRST.txt* in the zip for the one-time USB driver step (Zadig → WinUSB).
5. Later versions: **Help → Check for updates** installs them with one click (the app also checks quietly once a day). If an update doesn't go through, the app says so on the next start and offers to try again. If you unzip a new version into a different folder instead, run it once from there: it offers to point your desktop icon and Start menu entry at the new copy.

**Standard or GPU?** Both are the same app. The GPU edition installs next to the standard one, in its own folder with its own shortcuts, settings and updates, so you can keep both and compare; the frequency list, lockouts and recordings are shared. Without a usable NVIDIA card it simply runs everything on the processor. *Tools → GPU acceleration* shows the card, each job's timing, an on/off switch and *Measure again*.

No HackRF yet? Choose **Simulator (no hardware)** as the device, or open a recording.

## Requirements

- **Windows 10 or 11**, 64-bit (macOS and Linux: run from source)
- A **HackRF One** (or another supported radio, see above) with the WinUSB driver on Windows
- A reasonably modern CPU: 8–10 Msps is the sweet spot; FPV video and Remote ID run at 20 Msps
- Internet only for map tiles, satellite orbit data and update checks; all decoding works offline
- Optional: an NVIDIA graphics card for the GPU edition; [radioconda](https://github.com/ryanvolz/radioconda) (GNU Radio) for Digital TV and the GNU Radio menu
- Antennas suited to what you listen to (the user guide gives lengths per band)

## Transmitting and the law

The Transmit tab is written for the United States. What it allows is checked in the code ([transmit.py](hackrf_studio/transmit.py)), not only in the window:

- **Ham bands need an amateur radio license.** The app checks that your call sign looks like a US one, the band and the kind of signal, but it can't check your license class: staying inside your own privileges is up to you. Only you are responsible for what you send.
- **Remotes**: only one press of a remote that is yours, from a recording with one fixed code, at low power, in the bands such remotes use. A HackRF is not a certified remote control, so the rules for sending this way are not as clear as for the remote itself: keep it to short tests on your own things.
- **Never possible**: jamming, guessing or stepping through codes, resending rolling codes, GPS or aircraft signals, or playing back arbitrary recordings.
- Use a dummy load or an antenna for the band. The HackRF's output isn't filtered, so it also sends weaker copies on multiples of the frequency: put a filter in line before you use a real antenna.
- The bundled GNU Radio flowgraphs all receive only.

The receiving side is built so that:

- **Pagers and cellular are not decoded.** They are left out on purpose (US law forbids intercepting them); cellular bands show only as spectrum.
- **Nothing encrypted is ever decrypted.** Encrypted trunked calls show as "encrypted", encrypted meters are only counted, and digital drone video and control links show only as signals. Meshtastic is read only on its public default channel (whose key is published), or on your own channel if you type in your own key; other private channels and direct messages stay private.
- **Key fobs are only shown as "pressed"** and **toll tags as activity**: time, channel and strength. Codes and tag IDs are never shown or kept.
- Remote ID is a public broadcast meant to be received by anyone; analog FPV video and the other decoded services are unencrypted broadcasts.

In the US, listening is generally legal, but don't share or act on private conversations you overhear. Check the rules where you live.

## Using it

The **[user guide](docs/USER_GUIDE.md)** walks through every tab: FM radio, the aircraft/ship/drone map, decoders, scanner, band survey, Remote ID, FPV video, weather satellites, LoRa/Meshtastic, transmit, alerts, sensors, utility meters, weather balloons, ACARS, phone remote, trunk scanner, trunking, railroad, camera finder, history, auto-tune lockouts, other radios, recordings, location, heat map, the frequency list, the Tools menu and the keyboard shortcuts, followed by tips and limits.

For numbered, step-by-step instructions with screenshots, there's a printable **[step-by-step booklet](docs/guide/HackRF-Studio-2-Guide.pdf)** (20 pages, letter size). Its text is also in [docs/guide/guide.md](docs/guide/guide.md).

Using transmit: see [Transmit](docs/USER_GUIDE.md#transmit) in the user guide.

Quick start: extend the antenna (about 75 cm for FM), pick *HackRF One* and *10 Msps*, press **▶ Start** (or Space), open *Broadcast FM radio* in the Frequencies panel and double-click a station.

Something not working? See **[Troubleshooting](docs/TROUBLESHOOTING.md)**.

## Build and run from source

### a) USB driver (skip if `hackrf_info` already finds your board)
Windows needs the **WinUSB** driver for the HackRF. Recent HackRF firmware usually gets it automatically. If not:
1. Plug in the HackRF, download **Zadig** from <https://zadig.akeo.ie/> and run it.
2. *Options → List All Devices*, pick **HackRF One**.
3. Make sure the target driver says **WinUSB**, click *Install/Replace Driver*.

### b) Install Miniforge (Python + conda-forge)
Download and run **Miniforge3-Windows-x86_64.exe** from <https://github.com/conda-forge/miniforge/releases/latest>. Defaults are fine ("Just me").

### c) Create the app's environment
Unzip this folder somewhere (for example `Documents\hackrf-studio`) and **double-click `setup_windows.bat`**.
It creates a conda environment called `hackrf-studio` with SoapySDR, the HackRF driver module, Qt and the rest, then runs `hackrf_info` to check that your HackRF is visible.

Doing it by hand instead, in the **Miniforge Prompt**:
```bat
cd %USERPROFILE%\Documents\hackrf-studio
conda env create -f environment.yml
conda activate hackrf-studio
hackrf_info
SoapySDRUtil --find="driver=hackrf"
```
Both commands should list your board's serial number.

**GPU edition from source**: `conda env create -f environment-gpu.yml` and set `HACKRF_STUDIO_EDITION=gpu`.

### d) Run it
Double-click **`run_windows.bat`**, or from the Miniforge Prompt:
```bat
conda activate hackrf-studio
python -m hackrf_studio          # add --sim to start in the simulator
```

### Tests
The self-tests need no hardware:
```bat
python -m pytest tests
```

Building the .exe, publishing a release and a map of the code are in **[docs/DEVELOPING.md](docs/DEVELOPING.md)**.

## Credits

HackRF Studio 2 stands on the shoulders of open-source radio work: [SoapySDR](https://github.com/pothosware/SoapySDR) and the HackRF tools (`hackrf_info`, `hackrf_sweep`) talk to the radio; [GNU Radio](https://www.gnuradio.org/) (radioconda) powers Digital TV and the flowgraph library; the map uses [Leaflet](https://leafletjs.com/) 1.9.4 with Esri and OpenStreetMap tiles; satellite orbits come from [CelesTrak](https://celestrak.org/); the US list is built from public [FCC license](https://www.fcc.gov/uls/transactions/daily-weekly) and [FAA airport](https://www.faa.gov/air_traffic/flight_info/aeronav/aero_data/) files and [HearHam](https://hearham.com/)'s open repeater list; the FT8 error-correction tables come from [ft8_lib](https://github.com/kgoba/ft8_lib) (MIT license, notice kept in the file); the sensor and remote decoders were written from formats described by [rtl_433](https://github.com/merbanan/rtl_433) and the [Flipper Zero firmware](https://github.com/flipperdevices/flipperzero-firmware); the utility-meter decoders were written from [rtlamr](https://github.com/bemasher/rtlamr)'s published packet formats; the optional small AI is [Qwen3 4B](https://github.com/QwenLM/Qwen3) (Apache 2.0) run by [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), both downloaded only when you ask for them. The GUI is [PySide6](https://doc.qt.io/qtforpython-6/) (Qt) with [pyqtgraph](https://www.pyqtgraph.org/) and [NumPy](https://numpy.org/). SDRplay's API is not bundled (its licence doesn't allow it); install it from sdrplay.com if you use an SDRplay radio.
