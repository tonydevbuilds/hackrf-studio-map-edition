# HackRF Studio 2 user guide

*For version 2.x, which receives and transmits. The original [HackRF Studio 0.x](https://github.com/tonydevbuilds/hackrf-studio) only receives and has its own guide.*

[← Back to the README](../README.md)

Contents: [Using each tab](#using-each-tab) · [Transmit](#transmit) · [Tips and limits](#tips-and-limits) · [Troubleshooting](TROUBLESHOOTING.md)

## Using each tab

**Listen to FM radio**
1. Extend the telescopic antenna (about 75 cm for FM).
2. Device = *HackRF One*, Sample rate = *10 Msps*, press **▶ Start** (or Space).
3. In the **Frequencies** panel on the right, open *Broadcast FM radio*, double-click an entry, then click any station hump in the waterfall. Use LNA/VGA gain until stations stand well above the floor without the red **OVERLOAD** warning (the app lowers the gain by itself when it overloads).

**Aircraft map (ADS-B)**
1. Collapse the antenna to about **7 cm** (a quarter wave at 1090 MHz). A 1090 MHz antenna by a window works much better.
2. Open the **🗺 Map** tab and type your receiver location (decimal degrees, e.g. `41.88`, `-87.63`) → *Set*. It's optional but adds range rings and distances, and places planes faster.
3. Press **✈ Start ADS-B receiver**. The app retunes to 1090 MHz at 4 Msps and turns on the RF amp (LNA 32, VGA 40). Planes appear as they're heard; click a row to jump to it on the map.
4. The map tiles (Esri Dark/Streets/Satellite, or OpenStreetMap, from the layer switcher at top right) need an internet connection and no API key; decoding works offline.

**Planes from the internet**: switch on *Planes from the internet (adsb.lol)* in the map's layer menu to also see planes that volunteers' receivers pick up. They are drawn smaller and paler than the planes your own radio hears, refresh about every 15 seconds and can have gaps. While it is on, the app sends adsb.lol the middle of the map (rounded to about 5 miles) and the size of the area shown.

**Map packs**: extra layers for one area, such as pipes, power lines, zoning, lakes and radio sites, drawn under your live planes, ships and drones.
1. On the Map tab press **🗺 Map packs → Add a map pack…** and choose the pack's `.zip` file.
2. Press **🗺 (name) layers** on the map to switch layers on and off. *All on*, *All off* and *Reset* change the whole pack at once; your live layers have their own switches in the same list.
3. Tap anything to see what it is. Some layers, such as ham repeater frequencies and lake depths, write their details on the map when you zoom in.
4. Tick *Plain background (works offline)* to use the map without internet.

Packs are kept in `Documents\HackRF Studio\Maps` and hold data only, never programs.

**Ships (AIS)**: on the Map tab press **⚓ Start AIS receiver** (or double-click *Marine → AIS ship map*). The app tunes 161.9 MHz at 2 Msps and decodes both AIS channels; ships, base stations and buoys appear with name, type, flag, speed and destination. Antenna about **46 cm**, as high as you can. You need to be within roughly 20 miles of a coast, big lake or river with traffic.

**APRS**: double-click *Amateur radio: VHF/UHF → APRS (North America)* (144.390 MHz). Packets show in the Decoders tab and stations with a position go on the map.

**Decoders tab**: with *Pick automatically* on, wideband FM runs RDS, narrowband FM runs tone codes (CTCSS/DCS) and DTMF, CW runs Morse, and list entries add their own (APRS, SAME on the NOAA weather channels, Morse on VOR beacons). Tick boxes to add more. Everything decoded is logged with a time stamp; *Save log…* writes it to a text file. A SAME weather alert turns the tab red.

**FT8, RTTY, slow-scan TV, weather fax and VOR** (Decoders tab): pick an entry in the frequency list (groups *Amateur radio: HF* and *Weather fax (shortwave charts)*, or a VOR under *Aircraft and aviation*) and the right decoder turns on; or tick it yourself. FT8 needs USB and a PC clock that is right within about a second. Pictures build up line by line in the tab and are saved to the recordings folder. VOR shows the bearing from the beacon to you. The US weather service has proposed ending its shortwave weather fax broadcasts, so those stations may go quiet.

**Remote finder and .sub files**: open *Remote frequency finder* (with the Sensors tab) and hold a remote's button about a foot from the antenna: it shows the frequency, and *Name this remote* listens there and says what type it is (never its code). *Open* on a Flipper `.sub` file in the Recordings tab shows what is in it. **Tools > Antenna length calculator** gives the length for any frequency.

**Auto tune and lockouts** (Tuning panel): **◎ Snap to signal** (S) moves onto the exact centre of the signal nearest the tuned frequency; **⚡ Jump to strongest** (J) jumps to the strongest signal on screen, and pressing it again within a few seconds walks on to the next strongest. **🔒 Lock out** (L) adds the tuned frequency to the lockout list, with the current bandwidth as its width and a tag taken from the frequency list (or from the last *Identify* result), which you can change before saving. Snap and Jump never land on a locked-out frequency. **Lockouts (N)…** opens the list: edit the tag, frequency or width, untick an entry to keep it without using it, *Tune to it*, or *Remove*. The list is saved in `lockouts.json` next to `my_frequencies.json` and is shared by the standard and GPU editions.

**❓ Mystery signal** (I, in the Tuning panel): goes to the strongest signal on screen, listens for a moment and says what it probably is and how sure it is. *Listen as…* switches to the right mode and *Next signal* moves on to the next strongest. It's a guess from the signal's shape and frequency, so treat anything under 50% as a hint. (**Tools > Identify the signal I'm tuned to** does the same without moving.)

**⌨ Macros** (Tools menu): *Save the current setup as a macro…* saves how the app is set right now (frequency, mode, bandwidth, gains, squelch, decoders, and the receiver that is running) under a name and a key, Ctrl+1 to Ctrl+9. Press the key and it's all back. *Edit macros and keys…* renames, removes and changes keys. A macro never transmits.

**🌙 Overnight log** (Tools menu): tick what to listen to (planes, ships, drones, sensors, balloons, ACARS, or a group of the frequency list), how long each turn lasts and when to stop. One radio does one job at a time, so they take turns. With nothing ticked it stays on what you're listening to. In the morning you get a summary: what was heard, when it was busiest, and anything new. It's saved with the full log (CSV) in the *Overnight* folder of your recordings. The PC is kept awake; a laptop still sleeps when you close its lid.

**🗓 Scan on a schedule** (Scanner tab): *Add…* a time, every day or on one date, and the group to scan. The app has to be open. Every hit goes into a daily CSV file (*Open logs*). It doesn't start during an update or while the overnight log runs.

**⭐ My signals**: once you know what a signal is, press *Save to My signals…* in the identify or mystery signal window. Next time it's recognized by its shape; saving more examples under the same name helps. *My signals…* in the History tab renames, deletes and exports them. No codes are kept.

**⛰ 3D waterfall** (GPU edition): under Display, set *Scope* to *3D waterfall*. Drag to turn it, wheel to zoom, *Orbit* to let it circle, ⛶ for a big window.

**🧩 Plugins** (Tools menu): decoders written by other people. Put the `.py` file in the plugins folder (*Open the folder*), then switch it on. **A plugin is a program and can do anything on your PC, so only use ones you trust.** Each one is off until you allow it, and off again if its file changes. One that crashes or is too slow is stopped. To write your own, see [PLUGINS.md](PLUGINS.md).

**Scanner tab**: pick a group of the frequency list (or *Custom range*), set how strong a signal must be (dB above the noise) and how long to wait after it stops, then **▶ Start scanning**. Channels that fit in the sample rate are checked together, so a higher sample rate (10 to 20 Msps) scans wide groups much faster. *Hold* stays, *Skip* ignores a channel for 10 s, *Lock out* ignores it until you restart. Double-click a hit to listen. You can also right-click a group or a range in the frequency list and choose *Scan*.

**Band survey tab**: choose a range (or *Everything*), a resolution and gains, then **▶ Start survey**. The radio view stops while `hackrf_sweep` sweeps the range again and again (about a second for 1 MHz to 6 GHz). You get the latest sweep, an average and a max-hold line, a waterfall of sweeps, and a table of the strongest signals with their band and the closest entry in the frequency list. Double-click a signal (in the table or the plot) to stop and listen to it.

**Drones tab → Remote ID**: press **🛸 Start Remote ID receiver** (also on the Map tab). Drones flying in the US must broadcast Remote ID: serial number, position, height, speed and the pilot's (or take-off) position. *Listen on: Auto* visits Bluetooth (one advertising channel at a time) and Wi-Fi channel 6 (2437 MHz) and 149 (5745 MHz) in turn; pick one to stay on it (DJI uses Wi-Fi beacons, most add-on modules Bluetooth). The app runs at 8 Msps on Bluetooth and 20 Msps on Wi-Fi, with LNA 32 / VGA 30 (lowered automatically if that overloads). Drones show on the map with a trail, their pilot as a yellow **P** and a dashed line between them; the table and the log list everything heard. Expect a few hundred metres of range with the stock antenna (a 2.4 GHz antenna helps a lot).

**FPV video tab**: pick a band (or *All 5.8 GHz channels* etc.), then **▶ Watch strongest** (it measures every channel and shows the strongest), double-click a channel, or type any frequency and press *Watch*. Standard (NTSC/PAL) and polarity are found automatically; there's an option for the 6.5/6.0/5.5 MHz audio subcarrier.
**📡 Auto-scan** works like a scanner: it sweeps the chosen band (*All bands* = every 900 MHz, 1.2–1.3, 2.4, 3.3 and 5.8 GHz channel) over and over, stops on any channel with a live picture and goes back to sweeping when the picture is gone. Carriers that aren't analog video (Wi-Fi, digital links) are skipped for a minute. *⏭ Next* skips the feed you're watching, *Take turns between feeds* moves on every 15 s when several are up, and *Feeds found* lists every feed with its time (double-click one to watch it). *🔍 Scan band* is still there for a one-off measurement. *📷 Snapshot* saves a PNG, *● Record video* an .avi (Motion-JPEG, plays in VLC) in the recordings folder. Use a 5.8 GHz (or 1.2 GHz…) antenna; the telescopic one is poor up there. Analog FPV video is an unencrypted broadcast; digital systems (DJI O3/O4, Walksnail, HDZero) are encrypted or proprietary and can't be watched.

**Drones tab → Signal finder**: tick the bands, press **▶ Start finder** (`hackrf_sweep` runs, the radio view pauses). Each band gets a strength bar and a best guess; the table lists every signal with its width, whether it's on all the time or in bursts, and what it probably is: analog FPV video (→ *📹 Watch video*), a digital video link (shown as a signal only), an RC control link hopping around 915 MHz or 2.4 GHz (ExpressLRS, Crossfire, FrSky…), or Wi-Fi. *🎯 Track strength* holds the HackRF on one signal with a big meter (and an optional tone whose pitch rises with strength): turn a directional antenna, or walk, until it peaks. These are guesses from the spectrum, not decodes.

**🛰 Weather satellites tab**: pictures from **Meteor-M2-4** on 137.1 MHz (the NOAA satellites were switched off in 2025). Enter your location (or set it on the Map tab) and the tab lists the next passes with their time, highest elevation and direction; orbit data comes from CelesTrak and is refreshed daily. Press **▶ Receive now** during a pass, or tick *Receive every pass automatically* and leave the app running: it starts at each pass above the chosen elevation (default 20°), follows the Doppler shift, and saves the colour picture and each channel as PNG in the recordings folder when the pass ends. Needs a 137 MHz antenna outdoors (a V-dipole: two 53 cm rods at 120°, lying flat).

**📡 LoRa / Meshtastic tab**: listens on the US 915 MHz band. Tick the Meshtastic presets to hear (*LongFast* on 906.875 MHz is the default network) or set any other LoRa channel. You get the public channel's chat, a node list (names, hardware, battery, SNR, hops) and a packet log; nodes that send their position appear on the map. Only the public default channel is readable: private channels and direct messages stay encrypted (you can enter your own channel's key). Other LoRa traffic, e.g. LoRaWAN sensors, shows as raw frames with their address and counter.

**🔔 Alerts tab**: get told (Windows pop-up and sound) when a drone appears or comes within a set distance, a plane on your watchlist (callsign or ICAO code, `*` wildcards) is heard, a plane squawks 7500/7600/7700, a plane flies low nearby, a watched ship shows up, or FPV auto-scan finds video. Alerts come from the receivers that are running; double-click one to see it on the map.

**🌡 Sensors tab**: listens on 433.92 MHz (or 915 / 315 MHz) and lists every sensor it hears: weather stations, thermometers, rain and wind gauges, pool and soil sensors, car tire-pressure (TPMS) sensors, with their readings, battery and a log. Most send every 15–60 seconds. *Show unknown signals* also lists bursts it can't name. Save the list or the log as CSV.

**🔌 Utility meters tab**: many electric, gas and water meters broadcast their reading every few seconds for drive-by reading. Press **▶ Start meter receiver**: on a HackRF the app listens to the whole 910–920 MHz band at 12.5 Msps (ERT meters hop around it; smaller radios listen around 912.6 MHz) and decodes Itron ERT **SCM**, **SCM+** and **IDM** messages and **Neptune R900** water meters, each only when its checksum is right. The table shows meter ID, type (electric / gas / water from the ERT type; R900 is water), latest reading, change since first seen, last heard, count, signal level and frequency, plus tamper, leak and backflow flags. Readings are the meter's own counter (the unit and decimal point depend on the meter). Everything is kept for the session and every reading is also written to *Meters\meters_<date>.csv* in the recordings folder (*Open log folder*). Tick *R900 readings are BCD* for Neptune meters that send decimal digits. Encrypted meters (most newer smart-grid and mesh meters) are never decoded: bursts that aren't a valid unencrypted meter message are only counted as *other 900 MHz meter traffic*. The decoders were written from rtlamr's published packet formats and tested on synthetic signals.

**🎈 Weather balloons tab**: the National Weather Service launches radiosondes twice a day (about 5–6 AM and 5–6 PM Central). *Search 400–406 MHz* finds them by themselves (Vaisala RS41 and Lockheed LMS6), or type a frequency; 1680 MHz finds the older LMS6/MK2A type. You get serial number, height, climb rate, temperature, humidity and the track on the map, plus a predicted landing spot while it comes down. Needs 8 Msps for the whole 400 MHz band; smaller radios search 402–404 MHz.

**✉ ACARS tab**: short text messages between airliners and their airlines on 129–137 MHz (the four busiest US channels by default, or all of them at 10 Msps): flight, registration, message type and text, with positions shown on the map when a message includes one. Save the log as text or CSV.

**📱 Phone remote tab**: **Turn on remote access** and open the address it shows on your phone (same Wi-Fi). You get the spectrum, tuning, presets, receivers on/off, gains and the live map, *Snap*, *Mystery signal*, your macros, decoded messages, the overnight log, and *Listen* plays the audio on the phone. A PIN keeps others out; untick *Allow control* to let the phone only watch. Windows may ask once to allow the app through the firewall (choose *Private networks*).

**📟 Trunk scanner tab**: build favorites lists in *Systems & channels* (system > site > department > channel), or import them: *Import from Sentinel* reads your Uniden Sentinel favorites folder (Documents\Uniden\<model>\favorites_lists, or the scanner's SD card) without changing it, and offers to re-sync when the files change; RadioReference talkgroup or frequency CSVs work too. Don't know your frequencies? **Find control channels** sweeps 150–174, 450–470, 763–776, 851–869 and 935–940 MHz, works out which kind of system each control channel is, and adds them as a new system. Then press **Scan**: it watches every control channel in range of your location (GPS, the Map tab's location or one you type), follows calls to their voice channel and plays them. *Hold* stays on the talkgroup, *Lockout* skips it (for now or for good), *Priority* jumps to it, *Avoid encrypted* skips encrypted calls. Tick *Record* on a channel (or *Record every call*) to save calls as WAV files in *Scanner*, and *Alert* to get a beep and pop-up. Every call is logged with date and time in *Trunking\scanner_calls_<date>.csv*. Audio: P25 Phase 1 and analog (SmartNet/SmartZone analog, EDACS analog, LTR, MPT 1327, conventional FM). DMR, NXDN, TETRA and P25 Phase 2 calls are shown with talkgroup and radio ID but no audio (their voice codecs are patented), and encrypted calls are never decoded. The radio watches up to 20 MHz at once on a HackRF; sites further apart are taken in turns.

**📻 Trunking tab**: type your county's P25 control-channel frequency (RadioReference.com lists them) and press Start. You get the system (WACN, system, site), every talkgroup that's active with its frequency and the radio ID that keyed up, and a call log. Import talkgroup names from a CSV or a RadioReference export, or double-click to name them. Encrypted talkgroups show only as "encrypted"; the app never tries to decrypt them. Listening to the voice itself isn't in yet.

**🔒 Control channels** (in the Trunk scanner tab): *Find* searches for control channels and saves every recognized one in this list. **Lock on** keeps the scanner on that one system until you press *Unlock*; *Name…* and *Remove* tidy the list, and *Add to favorites* puts it in a scan list.

**🇺🇸 US list** (in the Trunk scanner tab): stations near you, in a state or in the whole US, from public FCC and FAA records and HearHam's repeater list. Type a name, a city or a frequency to narrow it down. For a trunked system, press **Find control channel**: FCC licenses list a system's frequencies but not which one is the control channel, so the app checks just those, saves the one it hears under the system's name and locks on. *Tune* (or a double-click on a frequency) listens to it, and *Add to favorites* puts the selected stations in a list called *From the US list*. Not in it: federal systems, talkgroup names, and the frequencies of some statewide 700 MHz systems (their licenses don't give them; use *Find control channels* for those). A license doesn't prove that a station is on the air.

**Ready-to-scan lists**: the favorites start with nationwide lists (NOAA weather, marine, railroad, airband, FRS/GMRS, MURS, public safety interop, ham calling), all switched off. Tick the ones you want. NOAA weather never stops talking, so tick it only when you want to stay on it. Delete any you don't need; they don't come back.

**🚂 Railroad & vehicles tab**: *End-of-Train* decodes the box on the last car (457.9375 MHz) and the locomotive's commands (452.9375 MHz): unit number, brake-pipe pressure, motion, marker light, battery. *Railroad channels* watches the AAR channels (160.215–161.565 MHz) and saves each transmission, such as a defect detector's spoken report, as a WAV clip you can play. *Activity* shows only when PTC (220 MHz), toll-tag readers (915 MHz) or key fobs (315/433 MHz) transmit: time, channel and strength. It never shows or keeps tag IDs or fob codes.

**📷 Camera finder tab**: sweeps 900 MHz, 1.2, 2.4 and 5.8 GHz for analog video transmitters and listens on 2.4 GHz Wi-Fi for devices from camera makers or sending a steady video-like stream. Pick one and *Track* it: the meter (and tone) gets stronger as you get closer. It only detects; it doesn't show encrypted video. Many cameras use Wi-Fi modes this receiver can't read, so it can miss some.

**⏪ History tab**: the waterfall of the last 10 minutes; drag the slider back to see what you missed. Click a spot from the last 30 seconds to *Save IQ* there or *Identify* it. **Tools > Decode a recording…** runs a saved IQ file through every decoder that fits it (ADS-B, AIS, ACARS, sensors, balloons, LoRa, P25, End-of-Train). **Tools > Identify the signal I'm tuned to** guesses the modulation and what the signal probably is.

**Other radios**: pick yours under *Device*. The drivers for RTL-SDR, Airspy, Airspy HF+, LimeSDR, ADALM-Pluto and bladeRF come with the app (on Windows the RTL-SDR and Airspy still need the WinUSB driver from Zadig, like the HackRF). SDRplay radios need SDRplay's own API installed first (free from sdrplay.com; its licence doesn't let us bundle it) and the SoapySDRPlay3 module. Each radio offers only the sample rates it supports; tabs it can't use at all (e.g. FPV video and Remote ID on an RTL-SDR) are greyed out, and modes that need more than it can do say so when you start them. The gain sliders set the radio's overall gain.

**🎞 Recordings tab**: everything in the recordings folder (IQ, audio, video, snapshots, weather pictures, logs) with frequency, date, length and size. Double-click an IQ recording to play it back in the app; other files open in their usual program. Rename, delete (to the Recycle Bin) and show in folder from the buttons or the right-click menu.

**🔬 Universal Radio Hacker** takes an unknown signal apart: its pulses, bits and protocol. Record it with *● Record IQ*, then in *Recordings* pick the file and press *Radio Hacker*, or use *Tools > Universal Radio Hacker*. The radio stops here so the other program can use the HackRF. It gets a copy of the recording (in *Documents\HackRF Studio\Radio Hacker*), with the right sample rate and frequency already set. It is a separate program ([github.com/jopohl/urh](https://github.com/jopohl/urh), GPL-3.0), added by *START HERE*, which also puts a *Radio Hacker* icon on the desktop; from source, `pip install urh "PyQt6==6.10.*" "PyQt6-Qt6==6.10.*"` (with PyQt6 6.12 its waveform stays blank). It can transmit: replay only your own devices, and most bands need a license.

**📱 Phones** (Map tab): follow up to 8 phones on the map, each with a name, a color and a trail. On each phone, start an app that shares its GPS as *NMEA over TCP* (GPS Server for OpenCPN on Android, GPS2IP on iPhone), then *Phones > Add a phone…* and type the address it shows. The phones and the computer must be on the same network. Only add people who know and agree; they stop by closing the app. The names and addresses are saved on this computer, the trails only when you choose *Save the trails…* (GPX).

**📍 Your location** (Map tab, second row): *Typed in*, *Windows Location* (turn on Settings > Privacy & security > Location), a *USB / serial GPS* (pick its COM port; most use 4800 or 9600 baud), or *NMEA over the network* from a phone app that shares its GPS. With a live source the ⌂ follows you, and *Keep the map on me* pans the map along.

**🌡 Signal heat map** (Map tab, third row): enter a frequency (or *Use current*) and a width, then **● Start mapping** and walk or drive around with a live location. The app measures that signal from the live spectrum about twice a second, whatever mode is running (the frequency just has to be inside the band the radio shows), and paints coloured squares on the map, red = strongest. *Save…* writes the samples as CSV (opens in Excel) or the squares as GeoJSON (Google Earth, QGIS); *Open…* shows a saved one again.

**Frequency list**: the search box filters by name, MHz, mode or decoder. Double-click to listen (a range entry starts the scanner). Right-click for: listen, scan the range or the whole group, record audio or IQ there, add to *My frequencies*, rename/remove your own, copy the frequency or details, show the band around it in the survey, or look the signal up on the Signal Identification Wiki. *＋ Save current* stores what you're tuned to under *My frequencies* (kept in `%APPDATA%\HackRF Studio\my_frequencies.json`); *My list ▾* imports from or exports to Excel or CSV. Entries marked *View* are spectrum-only (Wi-Fi, cellular, TV). Groups such as *Railroad* (all 91 AAR channels, EOT/HOT, PTC), *Vehicles* (tire pressure, key fobs, toll tags), *Sensors*, *Video transmitters and hidden cameras*, weather balloons, ACARS, LoRa and GPS open the matching tab and start it on that frequency when you double-click them.
The same list is in `HackRF_Frequency_Database.xlsx` for browsing and filtering in Excel.

**💬 Ask** (top right, or F1): a help assistant that answers questions about the app in plain English. It can also say what the tuned signal probably is, suggest settings for a frequency or band, set up a scan ("scan 118 to 137 AM") and say whether US rules let you transmit on a frequency. The buttons under an answer do the step for you, only when you press them, and never transmit. *Answers from* picks the engine:
- *Built-in guide (no AI)*: written answers, instant, always there.
- *Small AI on this PC*: a small language model (Qwen3 4B) that understands looser questions and follow-ups. It is a one-time 2.5 GB download, kept in `%LOCALAPPDATA%\HackRF Studio\assistant` and shared by both editions, and needs about 4 GB of free memory while in use. It runs on the graphics card when it can, otherwise on the processor (slower). It works offline, starts with your first question, and stops after 10 minutes without one. It can be wrong. *⋯ > Remove the small AI from this PC* deletes it.

**Tools menu** (between File and Help):
- *⟲ Reset radio* (Ctrl+R, or the **⟲ Reset** button next to Start): closes and reopens the HackRF, puts the gains back to LNA 16 / VGA 20 / amp off, clears the warnings and carries on with what was running (ADS-B, AIS, Remote ID, video or auto-scan). Use it when the picture or the audio seems stuck.
- *Open the frequency database in Excel*: opens your own copy in `Documents\HackRF Studio` (app updates don't overwrite it). Add rows or change names there, save, then
- *Import frequencies from Excel or CSV…*: adds the rows that aren't in the app yet to *My frequencies*; rows the app already has are skipped, so you can import the whole database again after each edit. Columns: Frequency (MHz), Mode, Name, Notes, Bandwidth (kHz).
- *Export My frequencies to Excel or CSV…*
- *Reset layout*: puts the Controls and Frequencies panels, the tabs and the window size back where they start (handy when a panel got dragged off or closed). Nothing else changes.
- *Restore default settings…*: puts every setting (frequency, mode, sample rate, gains, volume, recordings folder, map location, decoder/scanner/survey/drone/video options, window layout) back to stock and restarts the app. My frequencies, your recordings and your copy of the database are kept. (*Reset radio* only touches the radio and the gains.)

**Recording and playback**
- *● Record IQ* saves the whole visible band as `iq_<date>_<MHz>.sigmf-data` + `.sigmf-meta` in the folder shown (default `HackRF Recordings` in your user folder). 8-bit IQ at 10 Msps is 20 MB per second, so keep captures short or lower the sample rate.
- *● Record audio* saves what you hear as a WAV.
- *Open recording…* plays a capture back in real time. You can click-tune within it, change mode, or start the ADS-B receiver if it was recorded at 1090 MHz (2/4/8 Msps). Raw `hackrf_transfer` files: pick format *ci8* and enter the rate and frequency you used.

**Keyboard**: Space = start/stop, Ctrl+R = reset the radio, M = mute, S = snap to signal, J = jump to strongest, I = mystery signal, Ctrl+1 to Ctrl+9 = your macros, L = lock out, Ctrl+O = open recording, arrow keys/mouse wheel on the frequency box step by the chosen step.

## Transmit

The **📤 Transmit** tab sends ham signals, or one press of your own fixed-code remote. It is off every time the app opens. You need a ham license for the ham bands.

1. **Practice first.** Pick *Simulator (no hardware)* under *Device*: everything works, the sign says PRACTICE and nothing is sent.
2. For real, pick the HackRF One under *Device* and connect a **dummy load** or an antenna for the band (with a filter: the HackRF also sends weaker copies on multiples of the frequency).
3. Tick **Turn on transmit** and type your **call sign**. It goes out with every ham transmission.
4. Pick the **Signal**: Morse code, Voice (press *Record*, talk, then send), Picture (slow-scan TV), FT8 message, RTTY, APRS status, or *My own remote*.
5. Check the **Frequency** and **Mode**. The app refuses a frequency where the US ham rules don't allow that kind of signal. It doesn't know your license class, so stay inside your own part of the band.
6. Leave **Power** at the lowest and raise it only as needed. **Stop after** is the longest a transmission may take.
7. Press **Send**. The first time in a session the app asks; for a remote it asks every time. Receiving stops while it sends, a red sign shows in the tab and at the bottom of the window, and **■ Stop sending** (or a click on the red sign) ends it at once.

**Your own remote**: choose a RAW `.sub` file you recorded from it with a Flipper Zero. The app works out the type, and sends one press at low power. Files with a rolling code (most cars and garage doors), more than one code, or no complete press are refused. Only use it on things that are yours.

FT8 messages wait for the next 15-second mark, so the PC's clock must be right (Windows Settings > Time & language > *Sync now*).

## Tips and limits
- **CPU**: 8–10 Msps is the sweet spot. At 16–20 Msps the spectrum is fine but audio may stutter on slower PCs.
- The HackRF has a spike at the exact centre frequency. The app keeps it just outside the channel you listen to; you'll see it in the waterfall, which is normal.
- **Protect the input**: max about −5 dBm. Keep the RF amp off near transmitters (e.g. your own walkie-talkie or a nearby broadcast tower).
- HackRF covers 1 MHz–6 GHz but is weak below ~10 MHz; shortwave/HF needs a long-wire antenna.
- Most police/fire systems are digital or trunked (P25, DMR); this app's analog modes can't decode those.
- Pagers and cell phones are left out on purpose: US law forbids intercepting them.
- Drones: Remote ID is a public broadcast meant to be received by anyone, and analog FPV video is unencrypted. Digital drone video and control links are encrypted or proprietary: the app only shows them as signals and never tries to decode them.
- In the US, listening is generally legal, but don't share or act on private conversations you overhear.
