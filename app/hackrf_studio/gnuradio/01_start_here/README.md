# Start here

Use these to look around and to check that the HackRF works.

## Spectrum and waterfall viewer

File: `spectrum_waterfall.grc`

Shows every signal around one frequency, up to 20 MHz at once.

1. Open it and press Play.
2. Type a frequency into the Center frequency box. 98 is a good start, because FM stations are strong.
3. Tall humps in the top picture are signals. In the waterfall below, they are bright vertical stripes.
4. Use Width to show to see more or less at once. If the console prints O or aO, choose a smaller width.

Tip: The panel beside the spectrum has Max Hold, which keeps the highest level seen. It helps catch short signals.

## Spectrum viewer, other driver

File: `spectrum_osmocom.grc`

The same picture through the osmocom driver instead of Soapy.

1. Only needed if the other flowgraphs cannot find your HackRF.
2. Open it, press Play, and see whether signals show up.

Tip: If this one works and the others do not, the problem is the Soapy driver, not your HackRF.
