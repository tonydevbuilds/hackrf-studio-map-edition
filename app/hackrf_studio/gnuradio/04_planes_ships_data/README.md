# Planes, ships and data

These decode data and show it as a table, a map or text.

## ADS-B plane tracker

File: `adsb_plane_tracker.grc`

A live table and simple map of planes around you, using the gr-adsb blocks that come with radioconda.

1. Use a short antenna, about 7 cm (2.7 inches), standing upright near a window or outside.
2. Press Play. You do not need to tune, because every plane uses 1090 MHz.
3. Planes appear in the table. The callsign, height, speed and position fill in over several seconds.
4. If nothing shows up after a minute, lower Detect level to 9, then try the RF amp.

Tip: A plane needs two kinds of position message before it shows on the map. The map is a plain plot with north up, scaled to fit the planes. Planes leave the list after two minutes of silence.

## ADS-B pulse viewer

File: `adsb_pulse_viewer.grc`

Shows the raw pulses of one plane message. Good for checking your antenna.

1. Press Play.
2. Lower Trigger level until pulses appear.

Tip: The first four pulses are the same in every message. After those, each bit is one pulse, early for 1 and late for 0.

## AIS ship tracker

File: `ais_ship_tracker.grc`

A live table and map of ships, from both AIS channels at once.

1. You need to be within several miles of a port, coast or large river.
2. Press Play and wait. Moored ships only report every few minutes.

Tip: A marine VHF antenna, or a whip about 46 cm (18 inches) long, up high, works best.

## APRS packet receiver

File: `aprs_receiver.grc`

Ham radio positions, weather and short messages.

1. Press Play. 144.390 MHz is the North American channel.
2. Packets sound like a short burst of modem noise. Decoded ones show up as text.

Tip: In Europe use 144.800 MHz.

## ISM burst viewer

File: `ism_burst_viewer.grc`

Catches the short bursts that weather sensors, tire sensors and other gadgets send.

1. Press Play and pick a band.
2. Watch the waterfall for short dashes, and use Move to slide onto one.
3. Lower Trigger level until the top picture freezes on a burst.

Tip: It shows the shape of a burst but does not decode it. HackRF Studio's Sensors tab does the decoding.
