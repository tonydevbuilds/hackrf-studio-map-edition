"""What the help assistant knows about the app, written as short how-tos.

Add a Topic when you add a feature: the built-in guide searches these, and the small AI is only
allowed to answer from them. test_assistant.py checks that every page, control, preset, scan group
and call named here exists, so a renamed tab fails a test instead of misleading someone.

Action kinds (label, kind, arg):
  page     open a tab; arg = a key of PAGES
  preset   tune in / start the receiver of a frequency list entry; arg = its exact name
  range    scan a range; arg = (from MHz, to MHz, step kHz, mode)
  group    scan a group of the frequency list; arg = its exact name
  control  unfold, scroll to and flash a control; arg = the main window's attribute name
  call     run one of CALLS; arg = the main window's method name
  ask      put another question to the assistant; arg = the question
"""
from __future__ import annotations

from dataclasses import dataclass, field

# page key -> dotted attribute on the main window
PAGES = {
    "spectrum": "view", "map": "aircraft", "fpv": "fpv_view", "drones": "drones_view", "decoders": "decoders",
    "scanner": "scanner_view", "survey": "survey", "weather": "weather", "lora": "lora", "alerts": "alerts",
    "recordings": "recordings", "sensors": "sensors", "meters": "meters", "sonde": "sonde", "acars": "acars",
    "remote": "remote_view", "trunkscan": "tscan", "p25": "trunk", "eot": "rail.eot", "rail": "rail.channels",
    "activity": "rail.activity", "finder": "finder", "cameras": "camfinder", "hotspots": "hotspots", "tv": "tv",
    "history": "history", "firmware": "firmware", "remotefinder": "remote_finder", "transmit": "transmit",
}
CALLS = ("on_reset_radio", "on_gpu_dialog", "on_reset_layout", "open_replay", "on_create_desktop_icon",
         "check_updates_now", "open_database", "on_antenna_calculator", "on_mystery", "on_new_macro",
         "on_macros", "on_night", "on_plugins", "assistant_identify", "on_my_signals", "on_3d_waterfall")


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    keys: str                       # extra words people use for it
    text: str                       # the answer: a sentence, then steps on lines starting "1. "
    actions: tuple = field(default=())


T = Topic
TOPICS: list[Topic] = [
    # ---------------------------------------------------------------- listening
    T("fm", "Listen to FM radio stations",
      "fm broadcast music station radio wfm rds song title stereo 88 108",
      "FM stations sit between 88 and 108 MHz.\n"
      "1. Pull the antenna out to about 75 cm.\n"
      "2. Press Start, then click any wide hump on the waterfall.\n"
      "3. Mode should be WFM and Bandwidth 200 kHz.\n"
      "The station name and song show in the Decoders tab (RDS).",
      (("Tune the FM band", "preset", "FM band bottom (88.1)"),
       ("Scan for stations", "preset", "Find FM stations (scan 88.1-107.9)"))),
    T("tune", "Tune to a frequency",
      "change set type enter frequency go to channel mhz step arrow wheel tuning",
      "1. Type the frequency in the big MHz box under Tuning and press Enter, or click a signal on the waterfall.\n"
      "2. Use the arrow keys or mouse wheel to move by one Step.\n"
      "3. Press S to land on the exact center of the nearest signal.",
      (("Show me the MHz box", "control", "freq_box"), ("Show me Snap", "control", "snap_btn"))),
    T("mode", "Pick the right mode and bandwidth",
      "mode wfm nfm am usb lsb cw ssb demodulator bandwidth filter garbled distorted voice donald duck",
      "The mode has to match how the station sends its sound. If voices sound garbled or like Donald Duck, the mode "
      "is wrong.\n"
      "1. WFM, 200 kHz: FM broadcast radio.\n"
      "2. NFM, 12.5 kHz: walkie-talkies, marine, ham VHF/UHF, NOAA weather, railroad.\n"
      "3. AM, 8 to 10 kHz: aircraft voice, CB, shortwave broadcast.\n"
      "4. USB or LSB, 3 kHz: long-distance ham voice (LSB below 10 MHz, USB above). CW is for Morse.\n"
      "Double-clicking an entry in the Frequencies list sets all of this for you.",
      (("Show me Mode", "control", "mode_combo"), ("Show me Bandwidth", "control", "bw_combo"))),
    T("squelch", "Stop the hiss between transmissions",
      "squelch hiss static noise mute quiet background noise silence",
      "Raise Squelch until the hiss just stops. If quiet stations get cut off, lower it a little. "
      "Far left turns it off.",
      (("Show me Squelch", "control", "sq"),)),
    T("gain", "Set the gain for the best reception",
      "gain lna vga amp amplifier weak faint signal stronger sensitivity settings boost reception",
      "1. Raise LNA first, until signals stand out from the background.\n"
      "2. Then raise VGA. Stop when the background rises along with the signal.\n"
      "3. Tick RF amp only for weak, far-away signals with no strong transmitter nearby.\n"
      "4. If the red OVERLOAD warning shows, go back down. More gain is not always better.",
      (("Show me LNA", "control", "lna"), ("Show me the RF amp", "control", "amp"))),
    T("antenna", "Which antenna, and how long",
      "antenna length whip telescopic dipole aerial cm inches size quarter wave calculator",
      "For a simple whip, make it a quarter wave long: 7125 divided by the frequency in MHz gives centimeters.\n"
      "1. FM radio (100 MHz): about 71 cm.\n"
      "2. Aircraft voice (125 MHz): about 57 cm.\n"
      "3. Marine, railroad, NOAA weather, AIS (160 MHz): about 45 cm.\n"
      "4. 433 MHz sensors: about 16 cm. 915 MHz: about 8 cm. ADS-B planes (1090 MHz): about 7 cm.\n"
      "Higher up and near a window beats almost any other change. Below about 10 MHz you need a long wire. "
      "Tools > Antenna length calculator works it out for any frequency.",
      (("Open the calculator", "call", "on_antenna_calculator"),)),
    T("snap", "Find and jump to signals quickly",
      "snap jump strongest auto tune find signals active shortcut lockout lock out skip birdie",
      "1. Press J to jump to the strongest signal on screen. Press it again for the next one.\n"
      "2. Press S to center on the signal nearest to where you are.\n"
      "3. Press L to lock out a frequency so S and J skip it.",
      (("Show me the buttons", "control", "strong_btn"), ("Show me Lock out", "control", "lockout_btn"))),
    T("presets", "Use the frequency list",
      "frequencies list preset presets database excel import export favorites save bookmark my frequencies",
      "The Frequencies panel on the right holds hundreds of entries in groups.\n"
      "1. Type in its search box, or open a group.\n"
      "2. Double-click an entry. It tunes there and opens the right tab.\n"
      "3. Right-click a group to scan it.\n"
      "4. Save current keeps what you're tuned to under My frequencies.\n"
      "Tools has the Excel import and export.",
      (("Open the list in Excel", "call", "open_database"),)),
    T("scanner", "Scan for active channels",
      "scan scanner scanning search channels hold skip active range",
      "1. Open Scanner and pick a group, or Custom range.\n"
      "2. Press Start scanning. It stops on anything it hears.\n"
      "3. Hold stays, Skip moves on, Lock out ignores that channel.\n"
      "A higher sample rate checks more channels at once. You can also ask me, for example "
      "\"scan marine\" or \"scan 118 to 137 AM\".",
      (("Open the Scanner", "page", "scanner"),)),
    T("schedule", "Scan on a schedule while you're away",
      "schedule scheduled timer time away later tonight every day daily automatic unattended log scan while i sleep",
      "The Scanner can start and stop by itself and write down every hit.\n"
      "1. Open Scanner and find Scan on a schedule.\n"
      "2. Press Add…, pick every day or one date, a from and to time, and the group to scan. A to time earlier "
      "than the from time runs overnight.\n"
      "3. Leave the app open. Every hit goes into a daily file: Open logs shows them.\n"
      "It never starts the radio during an update or while the overnight log is running.",
      (("Open the Scanner", "page", "scanner"),)),
    T("survey", "See what's on the air across a wide range",
      "survey sweep wide everything whole band what is around me near me spectrum analyzer strongest signals busy",
      "Band survey sweeps a big range and lists the strongest signals.\n"
      "1. Open Band survey and set the start and stop.\n"
      "2. Press Start survey. The normal radio view pauses while it runs.\n"
      "3. Double-click a peak to listen to it.",
      (("Open Band survey", "page", "survey"),)),
    T("history", "Go back to a signal you missed",
      "history rewind back missed earlier past ten minutes last scrub replay waterfall",
      "History keeps the last 10 minutes of the waterfall.\n"
      "1. Open History and drag the slider back.\n"
      "2. Click a spot from the last 30 seconds to identify it or save it.",
      (("Open History", "page", "history"),)),
    T("record", "Record audio or the raw signal",
      "record recording save capture wav iq audio file play playback open",
      "1. Under Record, press Record audio for what you hear, or Record IQ for the raw signal.\n"
      "2. Record IQ fills the disk fast: about 20 MB every second at 10 Msps.\n"
      "3. The Recordings tab lists everything. Double-click to play it back.\n"
      "4. Tools > Decode a recording runs a saved IQ file through the decoders.",
      (("Show me Record audio", "control", "rec_wav_btn"), ("Open Recordings", "page", "recordings"),
       ("Decode a recording", "call", "open_replay"))),
    T("identify", "Find out what a signal is",
      "identify unknown signal strange mystery what is this recognize",
      "Tune to the signal, then ask me \"what is this signal?\" with the radio running. I measure its width, "
      "whether it is steady or in bursts, and how it is modulated, and compare that with known signals. "
      "It is a good guess, not a certainty.",
      (("Identify what I'm tuned to", "call", "assistant_identify"),)),
    T("mysignals", "Teach the app a signal you know",
      "my signals library save signal teach learn remember recognise recognize name known garage doorbell my own",
      "Once you know what a signal is, save it, and next time it's the first answer: \"Looks like your saved "
      "signal …\".\n"
      "1. Identify the signal, or press Mystery signal.\n"
      "2. Press Save to My signals… and give it a name.\n"
      "3. Save it again another time under the same name. Each example teaches it how that signal varies.\n"
      "My signals… lists them to rename, delete or export. Only the signal's shape is kept, never a code.",
      (("Open My signals", "call", "on_my_signals"),)),
    T("radiohacker", "Take apart an unknown signal (Universal Radio Hacker)",
      "universal radio hacker urh take apart decode unknown signal bits protocol reverse engineer doorbell remote analyze",
      "Universal Radio Hacker shows a signal's pulses and works out its bits.\n"
      "1. Tune to the signal, press Record IQ, set the signal off, then stop. A few seconds is plenty.\n"
      "2. Open Recordings, pick that file and press Radio Hacker.\n"
      "3. The bits show under the waveform. If they look wrong, press Autodetect parameters or change Modulation.\n"
      "You can also open it from the Radio Hacker icon on your desktop. Press Start here again when you're done, as only one program can use the HackRF at a time. "
      "It can also transmit: replay only your own devices, and most bands need a license.",
      (("Open Recordings", "page", "recordings"),)),
    T("mystery", "Go to the strongest signal and name it",
      "mystery signal strongest around me what's out there surprise next guess",
      "Press Mystery signal under Tuning, or I. The app goes to the strongest signal on screen, listens for a moment and "
      "says what it probably is and how sure it is.\n"
      "Next signal moves on to the next strongest. Lock out a station to have it skipped.",
      (("Find a mystery signal", "call", "on_mystery"), ("Show me the button", "control", "mystery_btn"))),
    T("macros", "Save a whole setup under one key",
      "macro macros shortcut key hotkey ctrl setup save recall favorite quick switch",
      "1. Set the app the way you like it: frequency, mode, gains, decoders.\n"
      "2. Open Tools > Macros > Save the current setup as a macro, and give it a name.\n"
      "3. Press its key, Ctrl+1 to Ctrl+9, to bring it all back.\n"
      "Edit macros and keys renames or removes them. A macro never transmits.",
      (("Save this setup", "call", "on_new_macro"), ("Edit macros", "call", "on_macros"))),
    T("night", "Log what's on the air overnight",
      "overnight night log sleep morning summary unattended leave running while away turns",
      "1. Open Tools > Overnight log.\n"
      "2. Tick what to listen to. The radio takes turns between them.\n"
      "3. Set when to stop and press Start. Leave the app open. A laptop still sleeps if you close its lid.\n"
      "In the morning a summary shows what was heard, when it was busiest and what was new.",
      (("Open the overnight log", "call", "on_night"),)),
    # ---------------------------------------------------------------- maps and tracking
    T("adsb", "See planes on the map",
      "aircraft plane planes airplane flight adsb ads-b 1090 track radar helicopter jet map flights",
      "Planes broadcast their position on 1090 MHz.\n"
      "1. Shorten the antenna to about 7 cm and put it near a window.\n"
      "2. Open the Map and press Start ADS-B receiver.\n"
      "3. Planes appear as they're heard. Click a row to find one on the map.\n"
      "Type your location on the Map tab to get distances.",
      (("Start the plane receiver", "preset", "ADS-B aircraft map (1090 MHz)"), ("Open the Map", "page", "map"))),
    T("maplayers", "Switch parts of the Wisconsin map on and off",
      "wisconsin layer switch switches toggle turn off on hide show take zoning single family homes business industrial part",
      "The Wisconsin map has its own list of switches.\n"
      "1. Open the Map and press Wisconsin layers, at the top left of the map.\n"
      "2. Use a switch to put a layer on the map or take it off.\n"
      "3. When a layer is on, its parts show under it with their own switches, such as each zoning type.\n"
      "4. Tap anything on the map to see what it is.\n"
      "All on, All off and Reset change the whole list. Planes, ships and drones have switches under Live from your radio.",
      (("Open the Map", "page", "map"),)),
    T("mapwhat", "What layers are on the Wisconsin map",
      "what layers wisconsin map show sewer water pipes electric power lines gas railroad zoning lake lakes depth boat launch "
      "launches shipwreck shipwrecks explain new mapping maps mississippi river data center centers cell coverage cable house numbers cameras",
      "The layers cover:\n"
      "Utilities: sewer, water, electric, gas, cell and radio towers, radio frequencies, data centers, and internet and cell coverage.\n"
      "Getting around: highways, streets, house numbers, railroads, airports, buses, road work and traffic cameras.\n"
      "Land and water: zoning, lakes, lake depths, boat launches, shipwrecks, the Mississippi River, parks and dams.\n"
      "Pipes, house numbers and other fine detail appear when you zoom in. Some places are missing because they "
      "don't share their maps. Call 811 before you dig, and don't use it for navigation.",
      (("Open the Map", "page", "map"),)),
    T("netplanes", "See planes without an antenna (planes from the internet)",
      "no planes internet online adsb.lol adsblol lol volunteer network flightradar flightradar24 without antenna missing",
      "Volunteers' receivers share the planes they hear through adsb.lol.\n"
      "1. Open the Map and press Wisconsin layers.\n"
      "2. Turn on Planes from the internet. It starts off.\n"
      "3. Wait about 15 seconds. Tap a plane for its callsign, type, height and speed.\n"
      "Planes your own radio hears are under Aircraft and are drawn larger. There are gaps where nobody has a receiver. "
      "If the network is busy, the app waits and tries again. While it's on, adsb.lol is sent the rough middle of the map.",
      (("Open the Map", "page", "map"),)),
    T("phones", "Follow a phone on the map",
      "phone phones track tracking follow my gps android iphone family member members friend trail trails moving dot live location",
      "The map can follow up to 8 phones that share their GPS, each with a name, a color and a trail.\n"
      "1. On the phone, start an app that shares its GPS as NMEA over TCP, such as GPS Server for OpenCPN (Android) or GPS2IP (iPhone).\n"
      "2. Put the phone on the same Wi-Fi as this computer.\n"
      "3. Open the Map, press Phones, then Add a phone.\n"
      "4. Type a name and the address the phone app shows.\n"
      "Only add people who know and agree. They stop sharing by closing the app. Trails are kept until you close "
      "HackRF Studio, unless you press Save the trails.",
      (("Open the Map", "page", "map"),)),
    T("mapslow", "Fix a slow or stuttering map",
      "map stutter stuttering stutters lag laggy slow choppy refreshing refresh black bars smooth",
      "Every layer that is on has to be drawn, so fewer layers make a smoother map.\n"
      "1. Press Wisconsin layers, then All off.\n"
      "2. Turn on only the layers you need.\n"
      "3. Zoom in. The whole state with everything on is the slowest view.\n"
      "Planes from the internet move about every 15 seconds. That pause is normal.",
      (("Open the Map", "page", "map"),)),
    T("maprepeaters", "Find radio frequencies on the map",
      "ham repeater repeaters frequency frequencies on the map radio sites police fire tower tone offset licensed transmitter",
      "1. Open the Map, press Wisconsin layers and turn on Radio frequencies.\n"
      "2. Zoom in. Ham repeaters show their call sign and frequency.\n"
      "3. Tap a site for its frequencies. A repeater also shows its tone and the frequency you transmit on.\n"
      "4. To listen, type the frequency in the MHz box and press Enter.\n"
      "A license doesn't mean the channel is in use, and many police systems are encrypted. You need a ham license to use a repeater.",
      (("Open the Map", "page", "map"),)),
    T("mapoffline", "Use the map without internet",
      "map offline no internet without connection plain background field travel",
      "1. Open the Map and press Wisconsin layers.\n"
      "2. Turn on Plain background.\n"
      "The Wisconsin layers are stored on this computer, so they keep working. Street and satellite pictures and "
      "Planes from the internet need a connection. Planes your own antenna hears don't.",
      (("Open the Map", "page", "map"),)),
    T("mappack", "Add or remove a map pack",
      "map pack packs add remove install zip state wisconsin import",
      "A map pack is a .zip file with the layers for one area.\n"
      "1. Open the Map and press Map packs, then Add a map pack.\n"
      "2. Choose the .zip file. Leave it zipped.\n"
      "The same menu goes to a map or removes it.",
      (("Open the Map", "page", "map"),)),
    T("airband", "Listen to pilots and air traffic control",
      "airband tower atc air traffic control pilot pilots airport aviation voice approach aircraft radio 118 137",
      "Aircraft voice is AM, from 118 to 137 MHz.\n"
      "1. Set the antenna to about 60 cm.\n"
      "2. Scan the band, or type your airport's tower frequency.\n"
      "3. Pilots talk in short bursts, so give the scanner a few minutes.",
      (("Scan the airband", "range", (118.0, 137.0, 25.0, "AM")),)),
    T("ais", "See ships on the map",
      "ship ships boat boats vessel ais marine traffic harbor coast river lake",
      "Ships send their name and position on 162 MHz.\n"
      "1. Set the antenna to about 46 cm, as high as you can.\n"
      "2. Open the Map and press Start AIS receiver.\n"
      "It reaches roughly 20 miles from a coast, big lake or busy river.",
      (("Start the ship receiver", "preset", "AIS ship map (both channels)"),)),
    T("marine", "Listen to marine radio",
      "marine vhf boat boats channel 16 coast guard harbor bridge 156",
      "Marine voice is NFM around 156 to 162 MHz. Channel 16 (156.8 MHz) is the calling and distress channel.\n"
      "1. Set the antenna to about 46 cm.\n"
      "2. Scan the Marine group and it stops on any channel in use.",
      (("Scan marine channels", "group", "Marine"),)),
    T("aprs", "See ham stations on the map (APRS)",
      "aprs packet ham position 144.39 tracker digipeater",
      "1. Tune to 144.390 MHz.\n"
      "2. Packets show in the Decoders tab, and stations with a position go on the map.",
      (("Tune to APRS", "preset", "APRS (North America)"), ("Open the Map", "page", "map"))),
    T("drones", "Detect drones nearby (Remote ID)",
      "drone drones dji uav quadcopter remote id pilot location spying overhead",
      "Most drones in the US must broadcast their position and their pilot's position.\n"
      "1. Use a 2.4 GHz antenna if you have one.\n"
      "2. Open Drones and press Start Remote ID receiver.\n"
      "Expect a few hundred meters of range. A drone that doesn't send Remote ID won't show here, but "
      "Signal finder can still show its radio link.",
      (("Start the drone receiver", "preset", "Remote ID: auto (Bluetooth + Wi-Fi ch 6 + ch 149)"),
       ("Open Signal finder", "page", "finder"))),
    T("sonde", "Track weather balloons",
      "weather balloon balloons radiosonde sonde rs41 launch landing chase 403",
      "The weather service launches balloons twice a day, around 5 to 6 AM and PM Central.\n"
      "1. Open Weather balloons and choose Search 400 to 406 MHz.\n"
      "2. Press Start and wait for one in the air.\n"
      "You get height, temperature, the track and a predicted landing spot.",
      (("Open Weather balloons", "page", "sonde"),)),
    T("acars", "Read airliner text messages (ACARS)",
      "acars airline message messages text airliner datalink 131.55",
      "1. Open ACARS and press Start ACARS receiver.\n"
      "2. Messages show with the flight and registration.\n"
      "3. Tick Hide empty/ack-only messages for a cleaner list.",
      (("Open ACARS", "page", "acars"),)),
    T("heatmap", "Map how strong a signal is around town",
      "heat map heatmap coverage strength drive walk mapping survey location gps",
      "1. On the Map tab, set your location to Windows Location or a USB GPS.\n"
      "2. Under Heat map of, press Use current for the frequency you're tuned to.\n"
      "3. Press Start mapping and walk or drive. Red squares are strongest.",
      (("Open the Map", "page", "map"),)),
    T("location", "Set your location",
      "location latitude longitude lat lon gps position home where i am",
      "1. Open the Map tab.\n"
      "2. Type your lat and lon and press Set, or pick Windows Location or a USB GPS and press Connect.\n"
      "Distances, satellite passes and the near-me station list use it.",
      (("Open the Map", "page", "map"),)),
    # ---------------------------------------------------------------- weather
    T("noaa", "Hear NOAA weather radio",
      "noaa weather radio forecast tomorrow today rain 162.4 162.55 warning alert same storm tornado nws",
      "NOAA weather radio talks all day on one of seven channels near 162.5 MHz.\n"
      "1. Set the antenna to about 46 cm.\n"
      "2. Scan the seven channels and stay on the one you hear. Mode is NFM.\n"
      "Warning codes (SAME) show in the Decoders tab.",
      (("Scan the weather channels", "range", (162.4, 162.55, 25.0, "NFM")),
       ("Tune 162.400", "preset", "NOAA Weather Radio WX2"))),
    T("wxsat", "Get pictures from weather satellites",
      "weather satellite satellites meteor lrpt picture pictures image photo space pass 137 noaa apt",
      "Meteor-M satellites send color pictures on 137 MHz as they pass over.\n"
      "1. You need a 137 MHz antenna outdoors, such as a V-dipole with two 53 cm rods.\n"
      "2. Open Weather satellites and set your location.\n"
      "3. Press Receive now during a pass, or tick Receive every pass automatically.\n"
      "The old NOAA-15, 18 and 19 satellites were switched off in 2025.",
      (("Open Weather satellites", "page", "weather"),)),
    T("wefax", "Pick up weather fax",
      "weather fax wefax weatherfax hf fax chart charts shortwave map boston new orleans picture",
      "Weather fax sends weather charts by shortwave, and the app draws them.\n"
      "1. You need a long-wire antenna: the HackRF is weak this low.\n"
      "2. Pick a weather fax entry. It tunes in USB and turns the decoder on.\n"
      "3. The chart builds up line by line in the Decoders tab. If you joined in the middle, press Start weather "
      "fax now.\n"
      "The US stations may have gone quiet: the weather service proposed ending them in late 2026.",
      (("Tune Boston, 9110 kHz", "preset", "Boston, MA weather fax 9110 kHz"),
       ("Tune New Orleans, 8503.9 kHz", "preset", "New Orleans, LA weather fax 8503.9 kHz"),
       ("Open Decoders", "page", "decoders"))),
    # ---------------------------------------------------------------- video
    T("fpv", "Watch analog FPV drone video",
      "fpv video camera drone racing 5.8 picture goggles analog watch",
      "1. Fit a 5.8 GHz antenna. The telescopic one is poor up there.\n"
      "2. Open FPV video and press Watch strongest, or Auto-scan to keep looking.\n"
      "3. If the picture rolls, change Standard. If it looks like a negative, change Polarity.\n"
      "Digital video (DJI, Walksnail, HDZero) is encrypted or proprietary and can't be watched.",
      (("Open FPV video", "page", "fpv"),)),
    T("tv", "Watch over-the-air TV",
      "tv television digital atsc channel watch hdtv broadcast tv",
      "1. This needs GNU Radio (radioconda) installed once. GNU Radio > Where is GNU Radio? points the app to it.\n"
      "2. Open Digital TV, pick a channel and press Watch.\n"
      "3. Give it a few seconds to lock. Raise the gain if the picture stays black.",
      (("Open Digital TV", "page", "tv"),)),
    T("cameras", "Look for hidden cameras",
      "hidden camera cameras spy bug bugs airbnb hotel wireless camera finder detect",
      "1. Open Signal finder, then Hidden cameras, and press Start finder.\n"
      "2. Tick Only likely cameras.\n"
      "3. Pick one and press Track. The meter rises as you get closer.\n"
      "It can miss cameras that are off, wired, or on newer Wi-Fi, so finding nothing is not proof.",
      (("Open Hidden cameras", "page", "cameras"),)),
    T("hotspots", "Find Wi-Fi hotspots",
      "wifi wi-fi hotspot hotspots network networks router open free internet",
      "1. Open Signal finder, then Wi-Fi hotspots, and press Start.\n"
      "2. Open networks show in green.\n"
      "3. Pick one and press Find, then walk toward it as the strength rises.\n"
      "It only finds networks. It never connects.",
      (("Open Wi-Fi hotspots", "page", "hotspots"),)),
    T("finder", "Track down where a signal comes from",
      "locate find source direction transmitter track tone hunt closer interference foxhunt",
      "1. Open Signal finder and press Start finder.\n"
      "2. Pick the signal and press Track strength. Turn on the tone if you like.\n"
      "3. Turn a directional antenna, or walk, until the meter peaks. Lower the gain as you get close.",
      (("Open Signal finder", "page", "finder"),)),
    # ---------------------------------------------------------------- decoders
    T("decoders", "Turn on a decoder",
      "decoder decoders decode rds dtmf tones ctcss dcs morse cw same text",
      "Leave Pick automatically on in the Decoders tab and the right one starts for each mode: RDS on FM radio, "
      "tone codes on two-way radio, Morse on CW. Tick the boxes to add more. Save log keeps the text.",
      (("Open Decoders", "page", "decoders"),)),
    T("sensors", "Read weather stations, thermometers and tire sensors",
      "sensor sensors 433 315 915 thermometer temperature weather station tpms tire tyre pressure rtl_433 doorbell",
      "1. Open Sensors and pick 433.92 MHz (or 315 for US cars, 915 for some US sensors).\n"
      "2. Press Start sensor receiver.\n"
      "3. Most send every 15 to 60 seconds, so wait a minute or two.\n"
      "Tick Show unknown signals to see bursts it can't name. Weather sensors can go on the map.",
      (("Listen for sensors on 433.92", "preset", "433.92 MHz weather stations, thermometers, sensors"),
       ("Open Sensors", "page", "sensors"))),
    T("meters", "Read utility meters",
      "meter meters electric gas water utility ert smart meter usage reading r900",
      "Many electric, gas and water meters broadcast their reading around 912 MHz.\n"
      "1. Open Utility meters and press Start meter receiver.\n"
      "2. Match the meter ID to the number printed on yours.\n"
      "Encrypted meters, which most newer ones are, can't be read.",
      (("Open Utility meters", "page", "meters"),)),
    T("lora", "Receive Meshtastic and LoRa",
      "lora meshtastic mesh lorawan longfast node nodes 915 906.875",
      "1. Use a 915 MHz antenna (about 8 cm).\n"
      "2. Open LoRa / Meshtastic and press Start LoRa receiver. LongFast is the usual network.\n"
      "3. Nodes announce themselves every 15 minutes to a few hours, so leave it running.\n"
      "Private channels and direct messages stay private.",
      (("Open LoRa / Meshtastic", "page", "lora"),)),
    T("railroad", "Listen to trains",
      "train trains railroad rail railway locomotive defect detector eot end of train aar",
      "1. Railroad channels are NFM, 160 to 161.6 MHz. Set the antenna to about 46 cm.\n"
      "2. Railroad channels saves each call as a clip, including defect detectors.\n"
      "3. End-of-Train shows the box on the last car: number, brake pressure and motion.",
      (("Open Railroad channels", "page", "rail"), ("Open End-of-Train", "page", "eot"))),
    T("fob", "Check a key fob or remote, and find its frequency",
      "key fob fobs remote car garage door opener clicker battery button press 315 390 clone copy type name works",
      "1. Open Remote frequency finder and press Start finding.\n"
      "2. Hold the remote's button about a foot from the antenna. It shows the frequency.\n"
      "3. Name this remote says what type it is.\n"
      "It never shows, saves or copies the code. Car fobs and most garage doors use a rolling code, and those can't "
      "be copied or sent.",
      (("Open Remote frequency finder", "page", "remotefinder"), ("Watch for fob presses", "page", "activity"))),
    T("subfile", "Open a Flipper .sub file",
      "flipper zero sub file files subghz raw",
      "Open Recordings and press Open .sub file. It shows what kind of remote or signal is in it, never the code.",
      (("Open Recordings", "page", "recordings"),)),
    # ---------------------------------------------------------------- transmitting
    T("transmit", "Transmit a ham signal",
      "transmit transmitting send tx key up talk ham call sign license morse voice power dummy load practice broadcast",
      "The Transmit tab sends ham signals. You need a ham license, and it's off every time the app opens.\n"
      "1. Practice first: pick Simulator under Device and nothing goes on the air.\n"
      "2. For real, connect a dummy load, or an antenna and filter for that band.\n"
      "3. Tick Turn on transmit and type your call sign.\n"
      "4. Pick the Signal, such as Voice or Morse code. For FM voice, 146.520 MHz is the usual calling frequency.\n"
      "5. Leave Power at the lowest and press Send.\n"
      "Stop sending ends it at once. The app refuses frequencies outside the US ham bands. It doesn't know your "
      "license class, so stay in your own part of the band.",
      (("Open Transmit", "page", "transmit"),)),
    T("txremote", "Send one press of your own remote",
      "send press own remote sub flipper gate fan light fixed code replay",
      "This is for a fixed-code remote that belongs to you.\n"
      "1. Record it with a Flipper Zero as a RAW .sub file.\n"
      "2. Open Transmit and set Signal to My own remote.\n"
      "3. Choose the .sub file, then press Send. The app asks every time.\n"
      "Rolling codes (most cars and garage doors) and files with more than one code are refused.",
      (("Open Transmit", "page", "transmit"),)),
    # ---------------------------------------------------------------- two-way radio
    T("police", "Hear police, fire and EMS",
      "police fire ems sheriff public safety ambulance dispatch emergency cops scanner p25 trunk trunked trunking",
      "Most agencies use trunked digital radio, where calls hop between channels, so use the Trunk scanner.\n"
      "1. Open Trunk scanner, then the US list, and search your county.\n"
      "2. Pick the system and press Find control channel, then Add to favorites.\n"
      "3. Press Scan.\n"
      "P25 Phase 1 and analog calls play. Phase 2, DMR and NXDN show which group is talking, without sound. "
      "Encrypted calls can't be heard by anyone without the key.",
      (("Open the Trunk scanner", "page", "trunkscan"),
       ("Find police sites on the map", "ask", "Find radio frequencies on the map"))),
    T("cc", "Find a control channel",
      "control channel control channels lock find trunk system p25 smartnet edacs talkgroup talkgroups",
      "1. Open Trunk scanner and press Find control channels. It sweeps the usual bands.\n"
      "2. Those it finds are saved under Control channels.\n"
      "3. Pick one and press Lock onto selected to stay on that system.\n"
      "The P25 control channel monitor page shows its talkgroups in detail.",
      (("Open the Trunk scanner", "page", "trunkscan"), ("Open the P25 monitor", "page", "p25"))),
    T("sentinel", "Bring in Bearcat or Uniden favorites",
      "bearcat uniden sentinel favorites import scanner sd card bcd436hp sds100 radioreference csv",
      "1. Open Trunk scanner, then Systems & channels.\n"
      "2. Press Import, then From Sentinel favorites. It reads your Uniden folder or SD card and never changes it.\n"
      "RadioReference CSV files work too.",
      (("Open the Trunk scanner", "page", "trunkscan"),)),
    T("frs", "Hear walkie-talkies (FRS and GMRS)",
      "walkie talkie walkie-talkie frs gmrs handheld two-way two way kids family radio 462 privacy code",
      "Store-bought walkie-talkies use 462 and 467 MHz, NFM.\n"
      "1. Set the antenna to about 16 cm.\n"
      "2. Scan the FRS / GMRS group.\n"
      "Privacy codes don't hide a call. The code in use shows in Decoders.",
      (("Scan FRS and GMRS", "group", "FRS / GMRS walkie-talkies"),)),
    T("cb", "Hear CB radio",
      "cb citizens band trucker truckers channel 19 27",
      "CB is AM on 27 MHz. Truckers use channel 19 (27.185 MHz).\n"
      "1. Use the longest antenna you have. A long wire is much better.\n"
      "2. Scan the CB group.",
      (("Scan CB channels", "group", "CB radio (27 MHz)"),)),
    T("ham", "Hear ham radio",
      "ham amateur repeater hams 2 meter 70 cm 146.52 446 sideband ssb hf net",
      "1. Local hams: scan the VHF/UHF group (NFM). Repeaters are the busiest.\n"
      "2. Long distance: 14.150 to 14.350 MHz by day in USB, 7.175 to 7.300 at night in LSB. This needs a "
      "long-wire antenna.",
      (("Scan VHF and UHF ham", "group", "Amateur radio: VHF/UHF"),)),
    T("shortwave", "Listen to shortwave and AM",
      "numbers station stations spy shortwave sw hf world band am broadcast long distance wwv time signal international",
      "The HackRF is weak below about 10 MHz, so use a long wire (10 meters or more) or an upconverter.\n"
      "1. Try the WWV time signal first: 10 MHz by day, 5 MHz at night, AM.\n"
      "2. If you hear it ticking, the broadcast bands will work too.",
      (("Tune WWV on 10 MHz", "preset", "WWV time signal 10 MHz"),)),
    T("ft8", "Receive FT8 and RTTY",
      "ft8 ft4 wspr psk31 rtty digital mode wsjt teletype baudot",
      "1. You need a long-wire antenna for the shortwave bands.\n"
      "2. Pick an FT8 entry, such as 20 m (14.074 MHz, USB). The decoder turns on by itself.\n"
      "3. Messages show in the Decoders tab every 15 seconds.\n"
      "The PC's clock must be right within about a second. For RTTY, tick it in Decoders.",
      (("Tune 20 m FT8", "preset", "20 m FT8"), ("Open Decoders", "page", "decoders"))),
    T("sstv", "Receive slow-scan TV pictures",
      "sstv slow scan tv picture pictures ham image",
      "1. Pick an SSTV entry, such as 20 m (14.230 MHz, USB). It needs a long-wire antenna.\n"
      "2. Pictures build up line by line in the Decoders tab and are saved in the recordings folder.",
      (("Tune 20 m SSTV", "preset", "20 m SSTV"), ("Open Decoders", "page", "decoders"))),
    T("vor", "Get a bearing from a VOR beacon",
      "vor beacon navigation bearing direction aviation radial",
      "VOR beacons sit between 108 and 118 MHz, AM.\n"
      "1. Tune to a VOR near you, or scan for one.\n"
      "2. The Decoders tab shows its Morse name and the bearing from the beacon to you.",
      (("Scan for VOR beacons", "preset", "VOR beacons (scan, direction and name)"),)),
    T("iss", "Hear the space station",
      "iss space station astronaut astronauts satellite satellites amateur 145.8",
      "Astronauts talk on 145.800 MHz, NFM, but only while the station passes over you (about 10 minutes) and only "
      "when someone is on the air.\n"
      "1. Check a pass prediction site for your next pass.\n"
      "2. Tune to 145.800 MHz a few minutes early.\n"
      "Its data packets, which aren't voice, are on 145.825 MHz.",
      (("Tune ISS voice", "preset", "ISS voice downlink"), ("Tune ISS packets", "preset", "ISS APRS digipeater"))),
    # ---------------------------------------------------------------- what the waterfall shows
    T("pattern", "What waterfall patterns mean",
      "waterfall pattern patterns look like looks shape stripe stripes line lines vertical horizontal dots blob "
      "diagonal wavy read understand colors",
      "Left to right is frequency, and time runs up and down. Brighter is stronger.\n"
      "1. A thin line that never moves: a steady carrier, or interference from electronics.\n"
      "2. A thin line in the exact center: the HackRF itself. Ignore it.\n"
      "3. A wide fuzzy band about 200 kHz across: an FM station.\n"
      "4. Short dashes that come and go: people talking, or data bursts.\n"
      "5. Regular dots or ticks: sensors, meters or a control link.\n"
      "6. A solid block with sharp edges: digital TV, cellular or Wi-Fi.\n"
      "7. A slanted or curving line: a satellite or a drifting transmitter.\n"
      "8. A flash across the whole width: overload or an electrical spark.\n"
      "Tune onto one and ask \"what is this signal?\" for a measurement.",
      (("Identify what I'm tuned to", "call", "assistant_identify"),)),
    T("spike", "The line in the middle of the screen",
      "center middle spike line dc constant always there won't go away",
      "That thin line at the exact center is made by the HackRF itself. Every radio of this type has it. It isn't "
      "a station, and the app keeps it out of the channel you listen to."),
    T("wf3d", "See the waterfall in 3D",
      "3d three d landscape mountains terrain gpu graphics card fly orbit rotate big window",
      "The GPU edition draws the waterfall as a 3D landscape on the graphics card.\n"
      "1. Under Display, set Scope to 3D waterfall.\n"
      "2. Drag with the mouse to turn it, use the wheel to zoom, or tick Orbit.\n"
      "3. Detail and rows set how fine and how deep it is. Height sets the peaks.\n"
      "4. Press ⛶ to open it in its own big window.",
      (("Show the 3D waterfall", "call", "on_3d_waterfall"),)),
    T("display", "Make the waterfall clearer",
      "bright dim washed out waterfall display colors contrast brightness dark bright floor ceiling fft smooth see nothing blue "
      "3d palette",
      "1. Press Auto next to the colors. It sets Floor and Ceiling for you.\n"
      "2. If it's still too bright, raise Floor. If it's too dark, lower Ceiling.\n"
      "3. A bigger FFT size shows narrow signals more sharply.",
      (("Show me Floor", "control", "lo_slider"), ("Show me FFT size", "control", "fft_combo"))),
    # ---------------------------------------------------------------- fixing things
    T("notfound", "The radio isn't found",
      "hackrf not found no device detected usb plug connect missing driver zadig won't start doesn't connect "
      "radio not working",
      "1. Unplug the HackRF, wait 5 seconds, and plug it straight into the PC, not a hub.\n"
      "2. Close other radio programs. Only one can use the HackRF at a time.\n"
      "3. Check that Device says HackRF One, then press Start.\n"
      "4. Try another USB cable. Some only carry power.\n"
      "5. On a new PC, the WinUSB driver from Zadig is needed once.",
      (("Reset the radio", "call", "on_reset_radio"), ("Show me Device", "control", "src_combo"))),
    T("stuck", "The picture or sound is stuck",
      "stuck frozen freeze hang stopped static no waterfall reset crash not responding",
      "Press Reset (Ctrl+R). It closes and reopens the HackRF and carries on. If that doesn't help, unplug the "
      "HackRF for 5 seconds, plug it back in and press Start.",
      (("Reset the radio", "call", "on_reset_radio"),)),
    T("nosound", "There's no sound",
      "no sound audio silent can't hear nothing speaker volume mute quiet",
      "1. Check that Mute is off and Volume is up.\n"
      "2. Move Squelch far left. It may be cutting everything off.\n"
      "3. Check that Mode fits the signal.\n"
      "4. Check the default output in Windows sound settings.\n"
      "Some tabs, such as the plane map, use the whole radio and play no sound.",
      (("Show me Volume", "control", "vol"), ("Show me Squelch", "control", "sq"))),
    T("drops", "Choppy sound or the DROPPING SAMPLES warning",
      "choppy stutter stuttering dropping samples dropped slow lag cpu orange warning",
      "The PC isn't keeping up with the radio.\n"
      "1. Lower Sample rate to 8 or 10 Msps.\n"
      "2. Plug the HackRF straight into the PC, not a hub.\n"
      "3. Close other heavy programs. If the small AI is running, switch me back to the built-in guide.",
      (("Show me Sample rate", "control", "rate_combo"),)),
    T("overload", "The red OVERLOAD warning",
      "overload red clipping too strong distortion ghost fake signals",
      "Too much signal is reaching the HackRF, which creates signals that aren't real.\n"
      "1. Untick RF amp.\n"
      "2. Lower LNA, then VGA, until the warning goes.\n"
      "3. Leave Lower the gain automatically on overload ticked.\n"
      "Very strong signals can damage the input (the limit is about -5 dBm), so keep transmitters away from the "
      "antenna.",
      (("Show me the gain", "control", "lna"),)),
    T("ppm", "Stations show up slightly off frequency",
      "off frequency ppm correction calibrate calibration offset wrong slightly drift accuracy",
      "The HackRF's clock is usually a little off.\n"
      "1. Tune to a station whose exact frequency you know, such as NOAA weather radio.\n"
      "2. If it shows too low, raise Frequency correction. If too high, lower it.\n"
      "It's saved, so you only do this once.",
      (("Show me the correction", "control", "ppm_spin"),)),
    T("gpu", "Use the graphics card",
      "gpu graphics card nvidia cuda rtx acceleration faster",
      "The GPU edition speeds up the waterfall and decoders on an NVIDIA card.\n"
      "1. The bottom-right corner shows the card's name when it's in use.\n"
      "2. Tools > GPU acceleration lists each job and has Copy details if something fails.",
      (("Open GPU settings", "call", "on_gpu_dialog"),)),
    T("update", "Update the app",
      "update upgrade new version latest install download release",
      "Help > Check for updates downloads and installs the newest version. The radio stays off while it downloads.",
      (("Check now", "call", "check_updates_now"),)),
    T("firmware", "Update the HackRF's firmware",
      "firmware flash upgrade hackrf bricked dfu",
      "1. Open Firmware and press Read firmware version.\n"
      "2. Press Check for update.\n"
      "3. Only update if you need to. Don't unplug the radio while it writes.",
      (("Open Firmware", "page", "firmware"),)),
    # ---------------------------------------------------------------- tools and looks
    T("alerts", "Get told when something happens",
      "alert alerts notify notification pop-up sound warn squawk 7700 watchlist",
      "1. Open Alerts and press Add.\n"
      "2. Pick what to watch for: a drone, a certain plane or ship, an emergency squawk, a low plane.\n"
      "3. Keep the matching receiver running. Alerts only come from what's being received.",
      (("Open Alerts", "page", "alerts"),)),
    T("phone", "Control it from your phone",
      "phone mobile remote control tablet browser qr pin iphone android",
      "1. Open Phone remote and press Turn on remote access.\n"
      "2. Scan the QR code with your phone, on the same Wi-Fi.\n"
      "3. Type the PIN shown on the PC.",
      (("Open Phone remote", "page", "remote"),)),
    T("looks", "Change how the app looks",
      "skin skins style theme colors dark font text size bigger layout look",
      "Use the menus at the top: Style changes the layout, Skins the colors, Text the font and size. The app "
      "always opens in Professional."),
    T("layout", "A panel went missing",
      "panel missing lost disappeared layout reset window closed controls frequencies dock",
      "Tools > Reset layout puts every panel back. Click a heading in Controls to fold or unfold that part.",
      (("Reset the layout", "call", "on_reset_layout"),)),
    T("plugins", "Add a decoder somebody else wrote",
      "install plugin plugins extension add-on addon python script third party",
      "A plugin can do anything on your PC, so only use ones you trust.\n"
      "1. Open Tools > Plugins and open the folder. Put the plugin's .py file in it.\n"
      "2. Tick the plugin and say yes. It then has its own tick box in the Decoders tab.",
      (("Open Plugins", "call", "on_plugins"),)),
    T("gnuradio", "Use GNU Radio with the app",
      "gnu radio gnuradio flowgraph grc companion radioconda",
      "The GNU Radio menu holds ready-made flowgraphs you can edit or run on the radio. It needs radioconda "
      "installed. The radio is handed over while one runs."),
    T("otherradios", "Use a different radio",
      "rtl-sdr rtlsdr airspy sdrplay lime limesdr pluto bladerf other radio simulator without",
      "Pick it under Device. RTL-SDR, Airspy, LimeSDR, Pluto and bladeRF drivers come with the app. SDRplay needs "
      "its own driver first. Pick Simulator to try the app with no radio. Tabs a radio can't use are greyed out.",
      (("Show me Device", "control", "src_combo"),)),
    T("ai", "Switch between the built-in guide and the small AI",
      "assistant ai guide small local model switch download remove chat language model offline",
      "Use Answers from, at the top of this panel.\n"
      "1. Built-in guide: instant, always there, finds the closest written answer.\n"
      "2. Small AI on this PC: understands looser questions and follow-ups. It's a one-time 2.5 GB download, "
      "then works offline. It can be wrong, so trust the buttons over the wording.\n"
      "Nothing you ask leaves this PC with either one."),
    # ---------------------------------------------------------------- limits
    T("pagers", "Pagers, cell phones and private calls",
      "pager pagers pocsag flex cell phone phones cellular calls text texts messages read private sms intercept wiretap imsi",
      "The app leaves these out on purpose. US law forbids intercepting cell phone calls and most paging. "
      "You can see that the signals are there on the waterfall, and that's all."),
    T("encrypted", "Encrypted signals",
      "encrypted encryption decrypt crack break key scrambled unlock private",
      "Encrypted signals can't be decoded, and the app never tries. That covers encrypted police calls, DJI video, "
      "private Meshtastic channels and most smart meters. The app shows that they're there."),
    T("legal", "Is it legal to listen?",
      "legal law illegal allowed permitted fcc license license listen",
      "In the US, listening to most radio is legal without a license. Cell phones and most pagers are off limits, "
      "and you shouldn't share or use private conversations you overhear. Some states limit scanners in "
      "vehicles. Other countries differ. This is general information, not legal advice."),
]
BY_ID = {t.id: t for t in TOPICS}
