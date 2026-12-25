# Lessons

Short lessons to do in order. Lessons 1 to 7 need no radio. Their signals exist only inside the PC, and nothing is transmitted.
Start with the PC volume low, because these play test tones.

## Lesson 1: what a signal looks like

File: `lesson1_signals.grc`

One signal seen two ways: over time, and sorted by frequency.

1. Press Play and move Tone. The sound and both pictures change together.
2. Switch Shape to Square. New spikes appear, because a square wave is made of many tones.
3. Raise Noise until you can no longer see the wave in the top picture. The spike in the bottom picture still shows.

Tip: That last step is why radio people use a spectrum: it finds signals that are buried in noise.

## Lesson 2: sampling and aliasing

File: `lesson2_sampling.grc`

What goes wrong when you sample too slowly.

1. Press Play with Tone at 1000. Both sides agree.
2. Move Tone past 4000. The right side turns around and goes back down.

Tip: The right side takes 8000 samples a second, so it can only show up to 4000 Hz. This is why the HackRF's sample rate sets how much you can see.

## Lesson 3: filters

File: `lesson3_filters.grc`

Keep some frequencies and throw away the rest.

1. Press Play. Blue is hiss with every frequency in it, red is what gets through.
2. Move the edges and listen to the hiss change.

## Lesson 4: how AM works

File: `lesson4_am.grc`

Puts a tone on a carrier by changing its strength, then gets it back.

1. Press Play. The outline of the wave at the bottom left matches the tone at the bottom right.
2. Move AM depth past 1.0. The tone comes back distorted.
3. Raise Noise. AM lets it straight through.

## Lesson 5: how FM works

File: `lesson5_fm.grc`

Puts a tone on a carrier by changing its frequency.

1. Press Play and raise FM deviation. The signal gets wider.
2. Raise Noise slowly. The sound stays clean for a while, then breaks up.

Tip: That is why music stations use wide FM, and why FM is either clear or gone.

## Lesson 6: tuning in software

File: `lesson6_tuning.grc`

Three pretend stations, at -70, 0 and +60 kHz.

1. Press Play. You hear the one at 0.
2. Set Tune to 60, then -70. Each station has its own tone.
3. Widen the filter and watch more get in.

Tip: Every receiver in this library tunes this way. Look for the "Frequency Xlating FIR Filter" box.

## Lesson 7: digital signals

File: `lesson7_digital.grc`

Digital radio sends dots, and each dot stands for bits.

1. Press Play. The four dots each mean two bits.
2. Raise Noise until the clouds touch. That is when errors start.
3. Set Frequency error to 1. The dots spin, which is why receivers must lock on to a signal.

## Lesson 8: the HackRF center spike

File: `lesson8_center_spike.grc`

Uses the HackRF. Shows the false signal in the middle and two ways to deal with it.

1. Plug in the HackRF and press Play. Look for the spike in the middle of the top picture.
2. Tick "Tune off to one side". The spike leaves the picture.
3. The bottom picture shows the other fix, a DC blocker.

Tip: Most receivers in this library use the first fix. That is what their lo_offset box is for.
