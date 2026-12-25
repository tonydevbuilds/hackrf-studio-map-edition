# 1. Install or update the app

This guide is for **HackRF Studio 2** (version 2.x), which receives and transmits. The original **HackRF Studio** (version 0.x) only receives and has its own guide. Both can be on the same PC: the title bar says which one you're in.

Version 2 has two editions. **HackRF Studio 2** runs everything on the processor. **HackRF Studio 2 GPU** also uses an NVIDIA graphics card.

**Update from inside the app (easiest)**

1. Open HackRF Studio 2.
2. Click **Help**, then **Check for updates…**.
3. When it asks "Download and install it now?", click **Yes**. The GPU edition is about 1.1 GB, so give it time. The radio stays off while it downloads.
4. When the download finishes, the app closes, installs the update and opens again by itself.
5. Check the title bar at the top of the window. It should say **HackRF Studio 2** (or **HackRF Studio 2 GPU**) and the new version.

**Install by hand (the first time, or if the update check fails)**

1. Close HackRF Studio 2 if it's open.
2. Go to github.com/tonydevbuilds/hackrf-studio-2/releases and download **HackRF-Studio-2-GPU-Windows.zip** (NVIDIA card) or **HackRF-Studio-2-Windows.zip**.
3. Right-click the zip and choose **Extract All…**.
4. The first time, put the extracted folder somewhere of its own, not over the original HackRF Studio. For an update, copy everything over your current HackRF Studio 2 folder and click **Replace** when Windows asks.
5. Open the app. The title bar should say HackRF Studio 2 and the version. The first time, it copies your settings and scanner favorites from the original app.

**First start**

1. Plug in the HackRF One before you open the app.
2. The app opens in the **Professional** look, every time.
3. If a HackRF is found, it starts on FM radio so there's something to see and hear right away.
4. The first time you open it, it asks once whether you want a desktop icon. The Start menu entry is always made.
5. If the radio isn't found, plug it in again and press **Start** in the Controls panel on the left. **Device** at the top of that panel shows which radio is in use.

# 2. Check the graphics card

The GPU edition makes the waterfall, the listening filter and the multi-channel decoders faster by sending that work to the NVIDIA card. Any GTX 900 series card or newer works.

**Check that the app uses the card**

![When the card is in use, the bottom-right corner shows it in green](gpu_ok.png)

1. Open HackRF Studio 2 GPU.
2. Look at the bottom-right corner. A yellow "GPU: not found, using the processor" means the card isn't in use.
3. Click **Tools**, then **GPU acceleration…**.
4. When the card works, the top line shows its name, cores and memory. Below that, a table lists each job and whether it runs on the **GPU** or the **processor**. The app times both and uses the faster one.
5. When it doesn't work, the window says so and shows the reason in small grey text. Click **Copy details** to copy it for a bug report.

**Update the NVIDIA driver (only if the card isn't found)**

1. Open the **NVIDIA app** from the Start menu.
2. Click **Drivers**.
3. Choose **NVIDIA Studio Driver**. The Game Ready driver works too, but Studio is tuned for steady work apps.
4. Install it, then restart the PC. The driver must be version **576 or newer**.

**Adjust the split (optional)**

1. In the GPU window, each job has a drop-down: **Automatic (measured)**, **Processor** or **GPU**.
2. **Balance** slides work toward the processor (left) or the card (right).
3. **GPU memory cap** limits how much of the card's memory this app holds, which leaves room for games.
4. **Reset to automatic** puts everything back.
5. **Measure again** re-times every job, which is useful after a driver update.

**Test every GPU part** tries the driver, every NVIDIA library and the card one at a time, and gives a pass/fail list to send.

# 3. Listen

The **Listen** section across the top holds Spectrum & waterfall, Scanner, Band survey, History and Recordings. The Controls panel on the left works with all of them.

![The Listen section: spectrum on top, waterfall below, Controls on the left, Frequencies on the right](spectrum.png)

**Tune and listen to a station**

1. Click **Listen**, then **Spectrum & waterfall**.
2. Press **Start** (or the space bar).
3. Type a frequency in the big MHz box under **Tuning** and press Enter, or click a signal on the waterfall.
4. Use the arrow keys or the mouse wheel to step. **Step** sets how far each press moves.
5. Under **Listen**, pick the **Mode** (WFM for FM radio, NFM for walkie-talkies and scanners, AM for aircraft) and the **Bandwidth**.
6. Set **Volume**, and raise **Squelch** until the hiss stops between transmissions. Press **M** to mute.

**Find signals fast**

| Key | Button | What it does |
| --- | --- | --- |
| S | Snap to signal | Moves to the centre of the nearest signal |
| J | Jump to strongest | Moves to the strongest signal on screen |
| L | Lock out | Hides this frequency from Jump and the scanner |

**Lockouts (n)…** opens the list, where you can tag or remove lockouts.

**Set the gain**

1. Under **RF gain**, raise **LNA** first, then **VGA**, until signals stand out without the noise floor jumping up.
2. Tick **RF amp** only for weak signals far away.
3. Keep **Lower the gain automatically on overload** ticked. It protects the picture when a strong station is nearby.

**Pick from the frequency list**

1. The **Frequencies** panel on the right has every preset, in groups.
2. Double-click a row to tune it. It opens the right tab when a decoder is needed.
3. **Save current** adds what you're tuned to under **My frequencies**.
4. Right-click a group to scan it, record it or survey it.

**Scanner**

1. Click **Scanner**, choose what to scan, then **Start scanning**.
2. It stops on each hit. **Hold** stays there, **Skip** moves on, **Lock out** never stops there again.
3. **Export CSV…** saves the hit list.

**Band survey**

1. Click **Band survey**, set the start and stop frequency, then **Start survey**.
2. It sweeps the whole range and lists the strongest peaks. **Reset max** clears the held peaks.

**History (go back in time)**

1. Click **History**. It keeps the last 10 minutes of waterfall in memory.
2. Drag the time slider back to see what you missed. Click the picture to pick a moment.
3. **Identify** tells you what kind of signal it was. **Save IQ** saves the last seconds of raw signal.

**Record and play back**

1. In the Controls panel under **Record**, pick the **IQ format** and **Folder**.
2. **Record IQ** saves the raw radio signal. **Record audio** saves what you hear.
3. The **Recordings** tab lists everything saved, with a preview. Double-click to play it.
4. **Tools > Decode a recording…** runs a recording through the decoders as if it were live.

# 4. Maps and tracking

The **Maps & tracking** section shows what's around you on a map: aircraft, ships, APRS stations, drones, weather balloons and airline text messages.

**Set your location (once)**

1. Click **Maps & tracking**, then **Map**.
2. Type your **lat** and **lon** and click **Set**, or pick **Location from** Windows Location or a USB GPS and click **Connect**.
3. Tick **Keep the map on me** so the map follows you.

**Aircraft, ships and drones**

1. On the Map tab, click **Start ADS-B receiver** for planes (1090 MHz), **Start AIS receiver** for ships, or **Start Remote ID receiver** for drones.
2. Each one appears on the map and in the table underneath (Aircraft, Ships, APRS stations, Drones, Meshtastic nodes).
3. Click a row to find it on the map. **Clear lists** empties the tables.
4. For APRS, tune 144.390 MHz in the Spectrum tab and the stations appear here.

**Signal heat map**

1. Under **Heat map of**, enter a frequency (or click **Use current**), the **width** and the **squares** size.
2. Click **Start mapping**, then walk or drive around. Each square is coloured by signal strength.
3. **Save…** keeps the map. **Open…** loads one back.

**Drones**

1. Click **Drones**. The **Remote ID** tab lists drones and their pilots' positions. **Show map** puts them on the map.
2. The **Signal finder** tab sweeps the drone bands. Pick a signal and click **Track** to follow its strength with a directional antenna. Tick **Tone** so the pitch rises as you get closer.
3. **Watch video** opens an analog drone video in the FPV tab.

**Weather balloons**

1. Click **Weather balloons**, then **Start**. The weather service launches them twice a day.
2. It shows altitude, climb, wind, temperature and the predicted landing spot.
3. **Show sonde on map** and **Show predicted landing** put them on the map.

**ACARS (airline text messages)**

1. Click **ACARS**, then **Start ACARS receiver**.
2. Messages between airliners and their airlines show with the flight and registration.
3. Tick **Hide empty/ack-only messages** for a cleaner list. **Save log…** keeps them.

# 5. Video and TV

The **Video & TV** section watches analog FPV drone video and free over-the-air TV, and looks for hidden wireless cameras. Digital drone video (DJI, Walksnail, HDZero) is encrypted and can't be watched.

![The FPV video tab: band and channel list on the left, the picture on the right](fpv.png)

**FPV video**

1. Click **Video & TV**, then **FPV video**.
2. Pick a **Band** (or All bands) and click **Scan band**. Channels with something on them get a higher **Strength**.
3. Click **Watch strongest**, or double-click a channel.
4. If the picture rolls or looks negative, change **Standard** (NTSC or PAL) or **Polarity** under **Picture**.
5. **Auto-scan** keeps sweeping like a scanner and lists every feed it finds. **Next** moves to the next one. Tick **Take turns between feeds** to cycle every 15 seconds.
6. **Snapshot** saves a still, **Record video** saves a clip, and **Stop video** ends it.

**Digital TV**

1. This needs GNU Radio (radioconda) installed once. **GNU Radio > Where is GNU Radio?…** points the app at it.
2. Click **Digital TV**, pick a channel, then click **Watch**.
3. Give it a few seconds to lock. The status line shows how many good packets come in.
4. Raise the gain boxes or tick **Amp (+14 dB)** if the picture stays black. A roof or window antenna helps a lot.
5. **Snapshot** saves a still. **Stop** ends it.

**Camera finder**

1. Click **Camera finder**, then **Start finder**. It sweeps the bands that wireless cameras use.
2. Tick **Only likely cameras** to hide everything else.
3. Pick a signal and click **Track**. Tick **Tone** and walk around: the pitch rises as you get closer.
4. **Open in FPV tab** tries to show the camera's picture if it's analog. **Back to sweeping** returns to the list.

# 6. Decoders

The **Decoders** section turns signals into text, pictures and readings. Each tab has its own **Start** button, and only one receiver runs at a time.

![The Decoders section, with its row of pages under the section tabs](decoders.png)

**Decoders tab (RDS, APRS, tones and more)**

1. Tune a station in **Listen**, then click **Decoders**.
2. Leave **Pick automatically for each mode and frequency** on, or tick the decoders you want: RDS (FM station names), APRS, AIS, SAME weather alerts, DTMF tones, CW (Morse).
3. Decoded lines appear in the list. **Save log…** keeps them.

**Weather satellites**

1. Click **Weather satellites**. It lists the next Meteor-M passes over your location.
2. Click **Receive now** during a pass, or tick **Receive every pass automatically**.
3. The picture builds up line by line. **Save images** keeps it.

**LoRa / Meshtastic**

1. Click **LoRa / Meshtastic**, pick the channel in **Listen on**, then **Start LoRa receiver**.
2. Messages on the public channel show under **Messages**, radios under **Nodes**, every frame under **Packets**.
3. Private channels and direct messages stay private. Only your own key can open yours.

**Sensors (433, 915 and 315 MHz)**

1. Click **Sensors**, then **Start sensor receiver**.
2. Weather stations, thermometers, tyre-pressure sensors and door sensors appear under **Devices**.
3. Tick **Show unknown signals** to see things it can't name yet.

**Utility meters**

1. Click **Utility meters**, then **Start meter receiver**.
2. Electric, gas and water meters that broadcast unencrypted readings show with their IDs and readings.
3. **Export meters…** saves the list.

**Railroad & vehicles**

1. Click **Railroad & vehicles**.
2. **End-of-Train**: click **Start EOT receiver** to see train rear-end units (457.9375 MHz) and locomotives (452.9375 MHz).
3. **Railroad channels**: **Start monitor** listens to the AAR railroad channels. **Start recorder** saves the calls.
4. **Activity**: shows PTC, toll-tag and key-fob activity. It shows that a fob was pressed, never its code.

**Wi-Fi hotspots**

1. Click **Wi-Fi hotspots**, then **Start**. Networks show by strength, and open ones are green.
2. Tick **Only open networks** to hide the rest.
3. Pick one and click **Find**, then walk toward it as the strength rises. It only finds networks and never connects.

**Ham signals, pictures and beacons (new in version 2)**

1. In the **Frequencies** panel, open **Amateur radio: HF** and double-click an FT8, RTTY or slow-scan TV entry. The right decoder turns on by itself. For weather charts use **Weather fax (shortwave charts)**; for VOR beacons, **Aircraft and aviation**.
2. FT8 needs the PC's clock right within about a second: Windows **Settings > Time & language > Date & time > Sync now**.
3. Pictures and charts build up line by line in the Decoders tab and are saved with your recordings.
4. Shortwave needs a long wire antenna. **Tools > Antenna length calculator…** gives the length.

**What remote is this? (new in version 2)**

1. Open the sensors page and click **Remote frequency finder**, then start it.
2. Wait a few seconds with nothing pressed, then hold the remote's button about a foot from the antenna.
3. Click **Name this remote** to see its type. The app never shows or keeps the code.

# 7. Trunking

The **Trunking** section follows trunked radio systems the way a Bearcat scanner does. Encrypted calls are skipped and never decoded.

![The Trunk scanner: the big "now playing" display, scan buttons, favourites and the activity log](tscan.png)

**Find your local systems (US list)**

1. Click **Trunking**, then **Trunk scanner**, then the **US list** tab.
2. Search near you, by state, or by name. It holds about 39,700 trunked sites from FCC licences.
3. Pick a system and click **Find control channel**. The app listens to each of its frequencies and finds the busy data one.
4. Click **Add to favorites** to keep it, or **Tune** to listen right away.

**Scan like a scanner**

1. In **Trunk scanner**, click **Scan**. The big display shows the system, talkgroup and radio on each call.
2. **Hold** stays on the current talkgroup. **Skip** moves on. **Priority** checks that one more often.
3. **Record** saves the current call. Tick **Record every call** to save them all.
4. Leave **Avoid encrypted** ticked.
5. **Activity log** lists every call with its time. **Being watched** shows held and priority talkgroups.

**Control channels**

1. **Find control channels…** searches for the data channels of a system you entered.
2. The **Control channels** tab saves the ones it finds automatically.
3. Pick one and click **Lock onto selected** so the scanner stays on it. **Unlock** lets it look again.

**Bring in your Bearcat favourites**

1. In **Systems & channels**, use the import button for Uniden Sentinel files.
2. The import only reads your Sentinel files. It never changes them.

**Trunking tab (P25 control channel detail)**

1. Click **Trunking**, then the **Trunking** page, then **Start trunking receiver**.
2. It shows the system's identity, which talkgroups are active, on which frequency, and from which radio.
3. **Import talkgroup names…** puts names on the numbers. **Save call log…** keeps the log. Daily logs also go to **Recordings\Trunking**.

# 8. Tools

The **Tools** section (the tab on the right) holds alerts, the phone remote and firmware updates. The Tools tab turns orange when an alert is waiting.

**Alerts**

1. Click **Tools**, then **Alerts**.
2. Click **Add** and pick what to be told about: a drone nearby, a watched plane or ship, an emergency squawk, a low plane, FPV video.
3. Tick **Pop-up notification** and **Sound** for how you want to hear about it. **Test alert** tries it.
4. Everything that happened is in the log. **Save log…** keeps it.

**Phone remote**

1. Click **Phone remote**, then **Turn on remote access**.
2. Scan the QR code with your phone. The phone must be on the same Wi-Fi.
3. Type the PIN shown on the PC. Your phone can now tune, listen and see the waterfall, use your macros and start the overnight log. It can't transmit.
4. **New PIN** changes the PIN. Tick **Turn on when HackRF Studio starts** to have it ready every time.

**Mystery signal**

1. While the radio runs, click **Mystery signal** under Tuning, or press **I**.
2. The app goes to the strongest signal, listens for a moment and says what it probably is and how sure it is.
3. **Next signal** moves on to the next strongest one.

**Macros: one key for a whole setup**

1. Set the app the way you like it: frequency, mode, gains, decoders.
2. Open the **Tools** menu at the top, then **Macros**, then **Save the current setup as a macro…**, and give it a name.
3. Press its key (Ctrl+1 for the first one) to bring it all back.

**Overnight log**

1. Open the **Tools** menu, then **Overnight log…**
2. Tick what to listen to. The radio takes turns between them.
3. Set when to stop, then click **Start**. Leave the app open. A laptop still sleeps if you close its lid.
4. In the morning a summary shows what was heard, when it was busiest and what was new. The full log is in the **Overnight** folder of your recordings.

**Scan on a schedule**

1. Open **Scanner** and find **Scan on a schedule**.
2. Click **Add…**. Pick every day or one date, the times, and the group to scan.
3. Leave the app open. Every hit goes into a daily file, and **Open logs** shows them.

**My signals: teach the app a signal**

1. When you know what a signal is, identify it or press **Mystery signal**, then click **Save to My signals…** and give it a name.
2. Next time, the app says it looks like your saved signal. It keeps only the signal's shape, never a code.

**3D waterfall (GPU edition)**

1. Under **Display**, set **Scope** to **3D waterfall**.
2. Drag to turn it and use the wheel to zoom. **⛶** opens it in its own big window.

**Plugins**

A plugin is a decoder somebody else wrote. It can do anything on your PC, so only use ones you trust.

1. Open the **Tools** menu, then **Plugins…**, then open the folder and put the plugin's file in it.
2. Tick the plugin and say yes. It then has its own tick box in the **Decoders** tab.

**Firmware updates**

Writing firmware can't be undone, so the app always asks first. Close other radio programs before you start. This tab hasn't been tried on a real radio yet, so go slowly.

![The Firmware tab: pick the radio, read its version, check for an update](firmware.png)

1. Click **Firmware** and pick your radio.
2. Click **Read firmware version** to see what's on it now.
3. For a HackRF, click **Check for update**. It compares your version with the newest from Great Scott Gadgets.
4. Click **Update firmware…**, read the box, and click **Yes** only if you're sure. Don't unplug the radio while it writes.
5. When it says done, press the HackRF's **RESET** button or unplug it and plug it back in.
6. For other radios (LimeSDR, bladeRF, Airspy, PlutoSDR, SDRplay), follow the steps shown in the tab, or click **Vendor's firmware page**.
7. If a HackRF won't start after an update, its recovery (DFU) steps are at hackrf.readthedocs.io, under "Updating firmware".

# 9. Transmit (new in version 2)

You need an amateur radio license to send on the ham bands. Transmit is off every time the app opens.

![The Transmit tab while practicing: the red sign shows here and at the bottom of the window](transmit.png)

**Practice without sending anything**

1. In the Controls panel, set **Device** to **Simulator (no hardware)**.
2. Click **Transmit**, tick **Turn on transmit** and type your **Call sign**.
3. Pick a **Signal**, fill in **Content** and press **Send**. The sign says PRACTICE, and nothing leaves the radio.

**Send a ham signal**

1. Connect a dummy load, or an antenna for the band with a filter. The HackRF also sends weaker copies on multiples of the frequency.
2. Set **Device** to your HackRF One, then tick **Turn on transmit**.
3. Pick the **Signal**: Morse code, Voice, Picture (slow-scan TV), FT8 message, Radioteletype (RTTY) or APRS status. For voice, press **Record**, talk, and stop.
4. Check **Frequency** and **Mode**. The app refuses frequencies the US ham rules don't allow for that signal. It doesn't know your license class, so stay in your own part of the band.
5. Leave **Power** at the lowest and raise it only if you need to. **Stop after** is the longest a transmission may take.
6. Press **Send** and answer the question. A red sign shows while it sends.
7. **Stop sending**, or a click on the red sign, ends it at once.

**Send one press of your own remote**

1. Record the remote with a Flipper Zero as **RAW** and copy the .sub file to the PC.
2. Pick **My own remote (.sub file)** and choose the file. The app shows its type.
3. Press **Send** and confirm that it's yours. It goes out once, at low power.
4. Rolling codes (most cars and garage doors) are refused, and so are files with more than one code.

# 10. Looks, panels and fixes

**Ask the assistant**

1. Click **💬 Ask** at the top right, or press **F1**.
2. Type a question in your own words, such as "how do I see planes", "what is this signal", "scan marine" or "can I transmit on 146.52".
3. The buttons under an answer do it for you: open the tab, tune, or start the scan. Nothing happens until you press one, and none of them transmits.
4. **Answers from** switches between two kinds of help. **Built-in guide (no AI)** is instant. **Small AI on this PC** understands looser questions, and needs one 2.5 GB download first. After that it works offline.
5. The small AI can be wrong. When it matters, trust the buttons and this guide.
6. The **⋯** button clears the chat or removes the small AI again.

**Change the look**

1. **Style** changes the layout and how controls are drawn: Professional, Standard, Dispatch console, Military, Hacker, Steampunk, Analog, three Vintage looks and Starship bridge console. The app always starts in Professional.
2. **Skins** changes only the colours. Any skin works with any style.
3. **Text** changes the font and its size.

**Tidy the panels**

1. Click a heading in the Controls panel (Source, Tuning, Listen…) to fold that part away. Click it again to open it. The app remembers which are folded.
2. Drag a panel by its title bar to move it, or drop it on the other side.
3. **Tools > Reset layout** puts every panel back where it started.

**Take a screenshot to send**

1. Press **Windows + Shift + S**.
2. Pick the full-screen icon in the bar at the top.
3. Click in the chat and press **Ctrl + V** to paste it.

**When something goes wrong**

| Problem | Try this |
| --- | --- |
| Static and no waterfall | Close the app, unplug the HackRF for 5 seconds, plug it back in, reopen |
| Radio not found | **Tools > Reset radio**, or plug it straight into the PC instead of a hub |
| Orange "dropped samples" warning | Lower the **Sample rate**, close other programs, use a USB port on the PC |
| Red overload warning | Lower LNA and VGA, or untick RF amp |
| GPU: not found | Update the NVIDIA driver (section 2), then send **Copy details** from the GPU window |
| Settings feel wrong | **Tools > Restore default settings…** |
| Update won't download | Install by hand from the releases page (section 1) |

For anything else, send a screenshot and a line about what you were doing.
