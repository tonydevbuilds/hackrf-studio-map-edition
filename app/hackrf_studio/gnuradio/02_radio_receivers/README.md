# Radio receivers

Press Play, pick a frequency, and listen.

## FM broadcast radio

File: `fm_radio.grc`

Ordinary FM stations, 87.9 to 107.9 MHz.

1. Press Play.
2. Type a local station into Station.
3. Raise IF gain if it is hissy.

Tip: Any antenna works for strong local stations. For whip antennas, about 75 cm (30 inches) long is best.

## FM broadcast radio, stereo

File: `fm_radio_stereo.grc`

The same, with left and right sound.

1. Use it like the FM radio.
2. Stereo needs a stronger signal. If it hisses, use the plain FM radio.

## FM radio with station name

File: `fm_radio_rds.grc`

Also reads RDS, the hidden text with the station name and song.

1. Press Play and tune a strong station.
2. Wait 5 to 20 seconds for the name to appear.

Tip: Not every station sends RDS.

## NOAA weather radio

File: `noaa_weather_radio.grc`

Round-the-clock US weather broadcasts.

1. Press Play.
2. Go through the Weather channel list until you hear a voice.
3. If the signal is off-center in "Just this channel", move Fine tune to center it.

Tip: This is the best first test for voice, because it never stops talking.

## Aircraft radio

File: `airband_receiver.grc`

Pilots and air traffic control, 118 to 137 MHz, AM.

1. Look up your nearest airport's ATIS and tower frequencies.
2. Press Play and type one into Frequency.
3. Set squelch as explained in the main README, so you only hear voices.

Tip: ATIS repeats all day, so try it first. An antenna near a window or outside helps a lot.

## Narrow FM voice receiver

File: `nbfm_receiver.grc`

Two-way radio on any frequency from 25 to 1000 MHz.

1. Press Play and type the frequency.
2. Pick Narrow for most business and public safety radio, Normal for ham and marine.
3. Set squelch as explained in the main README, so you only hear voices.

Tip: Digital radio sounds like buzzing here. That is normal: this flowgraph is for analog voice.

## AM voice receiver

File: `am_receiver.grc`

AM on any frequency, including shortwave.

1. Press Play. It starts on WWV, the US time signal, at 10 MHz.
2. Type any other frequency.

Tip: Below 30 MHz the HackRF is not very sensitive. Use a long wire antenna.

## Single sideband receiver

File: `ssb_receiver.grc`

Ham radio voice on shortwave, and Morse code.

1. Pick USB above 10 MHz, LSB below 10 MHz.
2. Tune near a voice. It will sound like a duck at first.
3. Move Fine tune slowly until the voice sounds natural.

Tip: Try 14.150 to 14.350 MHz in the daytime and 7.125 to 7.300 MHz at night, with a long wire antenna.

## Marine VHF radio

File: `marine_vhf.grc`

Boats, harbors and the Coast Guard.

1. Press Play and pick a channel.
2. Set squelch as explained in the main README, so you only hear voices.

Tip: Channel 16 is where boats call each other first. It only works near water.

## Walkie-talkies

File: `walkie_talkie.grc`

FRS, GMRS and MURS channels.

1. Press Play and pick a channel.
2. Key a walkie-talkie across the room to test.
3. Set squelch as explained in the main README, so you only hear voices.

Tip: If your own radio sits off-center in "Just this channel", move Fine tune.

## Digital TV receiver

File: `digital_tv.grc`

Watch over-the-air US digital TV in VLC, a free video player.

1. Install VLC once, from https://www.videolan.org. Click Download VLC, run the installer and accept the defaults.
2. Find a strong station near you at https://www.fcc.gov/media/engineering/dtvmaps. Write down its RF Channel. This is often not the channel number you know: "channel 7" may really be on RF 32.
3. Connect a TV antenna if you have one, using an adapter from the TV plug to the HackRF's small SMA socket. Place it by a window.
4. Close other programs, open this file and press Play.
5. Type the RF channel. A flat block 6 MHz wide should show in the picture, with a thin spike near its left edge.
6. Wait about five seconds and read the Good packets line. Change IF gain, then Baseband gain, until it says 99% or more.
7. Open VLC. Choose Media > Open Network Stream, type udp://@:1234 and press Play. If Windows asks about network access, allow it.
8. A channel often carries several programs. In VLC, choose Playback > Program to switch.
9. After you change the channel here, press Stop and then Play in VLC.

Tip: This is hard work for the PC. If the picture stutters while Good packets is near 100%, close other programs. If Good packets is low, the signal is the problem: move the antenna. It cannot play NextGen TV (ATSC 3.0) or encrypted channels, and it does not work with the TV systems used outside North America and South Korea.

## Digital TV receiver, no window

File: `atsc_receiver.grc`

The same TV receiver without a window. HackRF Studio starts this one for you.

1. Most people should use digital_tv.grc instead.
2. To run it by hand, set freq to the middle of the channel in Hz, press Play, and open udp://@:1234 in VLC.
3. From the radioconda Prompt, after GRC has made the .py file: python atsc_receiver.py --freq 473e6 --if-gain 32 --bb-gain 24

Tip: RF channel 14 is centered on 473 MHz, and each channel after that is 6 MHz higher.

## CB radio

File: `cb_radio.grc`

All 40 US CB channels, AM.

1. Press Play. It starts on 19, the truckers' channel.
2. Set squelch as explained in the main README, so you only hear voices.

Tip: Needs a long antenna. A CB antenna or a few meters of wire works.
