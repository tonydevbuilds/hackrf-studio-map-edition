# Troubleshooting

[← Back to the README](../README.md)

| Problem | Fix |
|---|---|
| "No HackRF found" | Re-plug, try another USB port/cable, re-run Zadig (WinUSB), close other SDR programs (SDR#, SDR++, GQRX can't share the radio). `hackrf_info` must work first. |
| "SoapySDR Python bindings are not installed" | You're not in the `hackrf-studio` environment. Use `run_windows.bat` or `conda activate hackrf-studio`. |
| No sound | Check the Windows default output device and the Volume/Mute controls; the status bar says if no audio device was found. |
| Choppy audio | Lower the sample rate (8 or 10 Msps) and FFT size. |
| Map is blank but planes are listed | No internet for map tiles, or a firewall blocks `server.arcgisonline.com`. Try the layer switcher (top right of the map). |
| No planes | Antenna length/position matters most; put it high, near a window. Check that the spectrum at 1090 MHz shows short bursts. "Strong bursts clip (fine for decoding)" near an airport is normal. Still nothing: press **⟲ Reset**. |
| No weather picture | It only works during a pass (see the pass list) and needs the satellite above ~20° and an outdoor 137 MHz antenna. "Orbit data couldn't update" means no internet to CelesTrak; the built-in copy works for a few weeks. |
| No Meshtastic nodes | Nodes announce themselves every 15 min to a few hours; leave it running. Use a 915 MHz antenna (8 cm quarter wave) and check which preset your local mesh uses (LongFast is the default). |
| GPS says no fix | USB GPS: check the COM port in Device Manager and try 9600 baud; give it a few minutes outdoors the first time. Windows Location: turn on Location and "Let desktop apps access your location" in Windows Settings. |
| Something seems stuck (no picture, no audio, frozen waterfall) | Press **⟲ Reset** (Ctrl+R). If that doesn't help, unplug the HackRF, plug it back in and press Start. |
| No ships | AIS only reaches about 20 miles from the water. Use a vertical antenna about 46 cm long, up high. |
| Band survey says hackrf_sweep wasn't found | It's in the Windows download. From source, it comes with the `hackrf` conda package (`conda install -c conda-forge hackrf`). |
| Band survey stops right away | Another program has the HackRF open (close SDR#/SDR++), or re-plug it. |
| No drones on the map | Remote ID range is short: get within a few hundred metres, use a 2.4 GHz antenna, try *Listen on* Wi-Fi channel 6 for DJI. Older drones without Remote ID (or with it switched off) can't be seen this way; the Signal finder still shows their radio links. |
| FPV picture rolls, tears or stays "No signal" | Raise the LNA/VGA gain until the carrier is well above the noise (but no OVERLOAD); make sure it's an analog transmitter; try Standard = NTSC or PAL and Polarity = Inverted. |
| Choppy FPV video | Video needs 20 Msps: close other programs; a faster PC gives more frames per second. |
| Red **OVERLOAD** | Too much signal for the HackRF's input. With *Lower the gain automatically on overload* ticked (RF gain panel) the app switches the RF amp off, then lowers LNA, then VGA until it stops; it never raises the gain, so turn it back up for weak signals. It only does this while you listen or watch video: ADS-B, AIS and Remote ID keep their gain, because a close plane or ship clipping for a moment doesn't hurt decoding. Modes that set their own gain put yours back when they stop. |
| Orange **DROPPING SAMPLES** | The PC isn't reading the HackRF fast enough. Lower the sample rate, close other programs, and plug the HackRF straight into a USB port on the PC (not a hub or front-panel port). Remote ID uses 8 Msps on Bluetooth and 20 Msps on Wi-Fi. |
