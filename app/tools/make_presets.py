"""Generate hackrf_studio/presets.json, the built-in frequency list.

Edit the lists below and run:  python tools/make_presets.py
Then rebuild the Excel copy:    python tools/make_frequency_xlsx.py

Item format: [MHz, mode, name, note, {options}]
  mode     WFM NFM AM USB LSB CW  - listen (WFM also decodes RDS, NFM decodes CTCSS/DCS/DTMF tones)
           ADSB                   - aircraft map (1090 MHz)
           AIS                    - ship map (161.975 + 162.025 MHz)
           FPV                    - analog FPV video viewer (20 Msps)
           RID                    - drone Remote ID receiver (Bluetooth / Wi-Fi), to the map
           VIEW                   - spectrum/waterfall only
           SENSOR METER SONDE ACARS LORA WXSAT EOT RAIL PTC TOLL FOB TRUNK CAM
                                  - open that receiver's tab and start it on the frequency
           GPS                    - spectrum view of a satellite navigation signal
  options  bw    channel filter width, Hz
           rate  sample rate to use, samples/s
           to    makes the entry a range: scan from MHz to `to` MHz ...
           step  ... in steps of `step` kHz (the Scanner tab runs it)
           dec   extra decoder to switch on: APRS (AX.25 packets), CW (Morse), SAME (weather alerts), FT8, RTTY,
                 SSTV (slow-scan TV), FAX (weather fax), VOR (beacon direction)
           ext   other software that decodes it (shown in the Excel file)
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = []


def cat(name, items, note=""):
    C.append({"name": name, "note": note, "items": items})


def rng(lo, hi, step_khz, mode, name, note="", **kw):
    return [lo, mode, name, note, {"to": hi, "step": step_khz, **kw}]


W = 20e6   # sample rate for wide spectrum views

# ---------------------------------------------------------------------------
cat("Broadcast FM radio", [
    rng(88.1, 107.9, 200, "WFM", "Find FM stations (scan 88.1-107.9)", "The scanner stops on each station; RDS shows its name"),
    [88.1, "WFM", "FM band bottom (88.1)", "Scan up from here; click stations in the waterfall"],
    [91.5, "WFM", "FM 91.5", "Public/college radio usually sits 88-92 MHz"],
    [95.5, "WFM", "FM 95.5", ""],
    [98.7, "WFM", "FM 98.7", ""],
    [101.1, "WFM", "FM 101.1", ""],
    [104.3, "WFM", "FM 104.3", ""],
    [107.9, "WFM", "FM band top (107.9)", ""],
], "US stations sit on odd tenths (88.1, 88.3 ...). RDS (station name, song title) is decoded automatically.")

# ---------------------------------------------------------------------------
cat("AM, shortwave and time signals", [
    rng(1.0, 1.7, 10, "AM", "AM broadcast, upper part (scan 1.0-1.7)", "HackRF is very deaf here; needs a long wire", bw=10000),
    [2.5, "AM", "WWV time signal 2.5 MHz", "Fort Collins, CO (WWVH Hawaii shares it)"],
    [5.0, "AM", "WWV time signal 5 MHz", ""],
    [10.0, "AM", "WWV time signal 10 MHz", "Usually the strongest in daytime"],
    [15.0, "AM", "WWV time signal 15 MHz", ""],
    [20.0, "AM", "WWV time signal 20 MHz", ""],
    [3.33, "AM", "CHU Canada time signal 3.330", "Ottawa"],
    [7.85, "AM", "CHU Canada time signal 7.850", ""],
    [14.67, "AM", "CHU Canada time signal 14.670", ""],
    rng(2.3, 2.495, 5, "AM", "120 m tropical band (scan)", "Night only", bw=8000),
    rng(3.2, 3.4, 5, "AM", "90 m band (scan)", "Night only", bw=8000),
    rng(3.9, 4.0, 5, "AM", "75 m band (scan)", "", bw=8000),
    rng(4.75, 5.06, 5, "AM", "60 m band (scan)", "", bw=8000),
    rng(5.9, 6.2, 5, "AM", "49 m band (scan)", "Best at night", bw=8000),
    rng(7.2, 7.45, 5, "AM", "41 m band (scan)", "", bw=8000),
    rng(9.4, 9.9, 5, "AM", "31 m band (scan)", "Busiest band, evening", bw=8000),
    rng(11.6, 12.1, 5, "AM", "25 m band (scan)", "", bw=8000),
    rng(13.57, 13.87, 5, "AM", "22 m band (scan)", "", bw=8000),
    rng(15.1, 15.8, 5, "AM", "19 m band (scan)", "Best in daytime", bw=8000),
    rng(17.48, 17.9, 5, "AM", "16 m band (scan)", "Daytime", bw=8000),
    rng(18.9, 19.02, 5, "AM", "15 m band (scan)", "Daytime", bw=8000),
    rng(21.45, 21.85, 5, "AM", "13 m band (scan)", "Daytime", bw=8000),
    rng(25.67, 26.1, 5, "AM", "11 m band (scan)", "Daytime, few stations", bw=8000),
    [20.1, "AM", "Jupiter decametric bursts (radio astronomy)", "Needs a big dipole and luck; sounds like waves", {"bw": 10000}],
], "Shortwave schedules change each season, so these are bands to scan rather than stations. "
   "HackRF covers 1 MHz and up; below ~10 MHz it needs a long-wire antenna.")

# ---------------------------------------------------------------------------
cat("Aircraft and aviation", [
    [1090.0, "ADSB", "ADS-B aircraft map (1090 MHz)", "Opens the map and decodes nearby planes"],
    [978.0, "VIEW", "UAT (978 MHz, US general aviation ADS-B)", "Spectrum view only", {"rate": 4e6, "ext": "dump978"}],
    [1030.0, "VIEW", "Radar interrogations (1030 MHz)", "Pulses from secondary radars", {"rate": 4e6}],
    rng(118.0, 136.975, 25, "AM", "Airband scan (118-137 MHz)", "Tower, approach and center are all in here"),
    [121.5, "AM", "Aviation emergency (Guard)", "International distress frequency"],
    [243.0, "AM", "Military emergency (UHF Guard)", ""],
    [123.1, "AM", "Search and rescue (scene of action)", ""],
    [122.75, "AM", "Air-to-air (private fixed wing)", ""],
    [123.025, "AM", "Helicopter air-to-air", ""],
    [123.45, "AM", "Flight test (often used for air-to-air chat)", ""],
    [123.3, "AM", "Flight schools, gliders, balloons", ""],
    [123.5, "AM", "Flight schools, gliders, balloons", ""],
    [122.8, "AM", "UNICOM / CTAF (common)", "Non-towered airports"],
    [122.7, "AM", "UNICOM / CTAF", ""],
    [122.725, "AM", "UNICOM / CTAF", ""],
    [122.975, "AM", "UNICOM / CTAF", ""],
    [123.0, "AM", "UNICOM / CTAF", ""],
    [123.05, "AM", "UNICOM / CTAF (heliports)", ""],
    [123.075, "AM", "UNICOM / CTAF (heliports)", ""],
    [122.95, "AM", "UNICOM at towered airports", ""],
    [122.9, "AM", "MULTICOM", "Airports with no tower, FSS or UNICOM; SAR"],
    [122.925, "AM", "MULTICOM (forestry, firefighting)", ""],
    [122.2, "AM", "Flight Service Station (common)", ""],
    [131.55, "ACARS", "ACARS (primary US)", "Aircraft text messages; sounds like buzzing", {"ext": "acarsdec, airframes.io"}],
    [130.025, "ACARS", "ACARS (secondary US)", "", {"ext": "acarsdec"}],
    [129.125, "ACARS", "ACARS", "", {"ext": "acarsdec"}],
    [130.425, "ACARS", "ACARS", "", {"ext": "acarsdec"}],
    [130.45, "ACARS", "ACARS", "", {"ext": "acarsdec"}],
    [131.125, "ACARS", "ACARS", "", {"ext": "acarsdec"}],
    [136.975, "VIEW", "VDL Mode 2 (common signalling channel)", "Digital aircraft data", {"rate": 2e6, "ext": "dumpvdl2"}],
    [136.65, "VIEW", "VDL Mode 2", "", {"rate": 2e6, "ext": "dumpvdl2"}],
    [136.725, "VIEW", "VDL Mode 2", "", {"rate": 2e6, "ext": "dumpvdl2"}],
    [136.775, "VIEW", "VDL Mode 2", "", {"rate": 2e6, "ext": "dumpvdl2"}],
    [136.825, "VIEW", "VDL Mode 2", "", {"rate": 2e6, "ext": "dumpvdl2"}],
    [136.875, "VIEW", "VDL Mode 2", "", {"rate": 2e6, "ext": "dumpvdl2"}],
    rng(108.0, 117.95, 50, "AM", "VOR beacons (scan, direction and name)", "The Decoders tab shows which side of the beacon you are on. Not for navigation", dec="VOR", bw=25000),
    [75.0, "AM", "Marker beacons (75 MHz)", "Tones as planes pass over"],
    rng(225.0, 399.975, 25, "AM", "Military airband scan (225-400 MHz)", ""),
    [282.8, "AM", "Military search and rescue", ""],
    [255.4, "AM", "Military flight service", ""],
    [406.05, "VIEW", "406 MHz distress beacons (EPIRB/PLB/ELT)", "Short bursts every 50 s, rare", {"rate": 2e6}],
    [4.724, "USB", "US Air Force HFGCS 4724", "Military HF voice, often coded messages"],
    [8.992, "USB", "US Air Force HFGCS 8992", ""],
    [11.175, "USB", "US Air Force HFGCS 11175 (primary)", ""],
    [15.016, "USB", "US Air Force HFGCS 15016", ""],
    [6.604, "USB", "New York VOLMET 6604", "Airport weather read out around the clock"],
    [10.051, "USB", "New York VOLMET 10051", ""],
    [13.27, "USB", "New York VOLMET 13270", ""],
    [5.505, "USB", "Shannon VOLMET 5505", "Ireland"],
    [8.957, "USB", "Shannon VOLMET 8957", ""],
    [8.891, "USB", "North Atlantic oceanic ATC 8891", "Gander/Shanwick position reports"],
    [11.279, "USB", "North Atlantic oceanic ATC 11279", ""],
    [13.306, "USB", "North Atlantic oceanic ATC 13306", ""],
], "VHF airband is AM with 25 kHz (8.33 kHz in Europe) channels. Tower and approach frequencies are local.")

# ---------------------------------------------------------------------------
noaa = [(162.55, 1), (162.4, 2), (162.475, 3), (162.425, 4), (162.45, 5), (162.5, 6), (162.525, 7)]
cat("Weather", [
    *[[f, "NFM", f"NOAA Weather Radio WX{n}", "Decodes SAME alert headers" if n == 1 else "", {"dec": "SAME"}]
      for f, n in sorted(noaa)],
    [403.0, "SONDE", "Weather balloons: search 400-406 MHz", "Launched about 5-6 AM and 5-6 PM Central",
     {"ext": "radiosonde_auto_rx, SondeHub"}],
    [1680.0, "SONDE", "Weather balloons 1680 MHz (some NWS sites)", ""],
    [137.1, "WXSAT", "Meteor-M2-4 weather satellite pictures (LRPT)", "Satellite passes only", {"ext": "SatDump"}],
    [137.9, "VIEW", "Meteor-M LRPT (alternate frequency)", "", {"rate": 2e6, "ext": "SatDump"}],
    [1694.1, "VIEW", "GOES weather satellite HRIT", "Needs a dish and LNA", {"rate": 2e6, "ext": "SatDump, goestools"}],
    [1686.6, "VIEW", "GOES-R GRB", "Needs a big dish", {"rate": 20e6, "ext": "SatDump"}],
    [401.9, "VIEW", "GOES data collection platforms (uplinks)", "River gauges and weather stations reporting", {"rate": 2e6}],
    [4.2331, "USB", "Weather fax Boston NMF 4235", "May have ended: NWS proposed stopping HF fax in late 2026", {"ext": "fldigi (WEFAX)"}],
    [6.3386, "USB", "Weather fax Boston NMF 6340.5", "", {"ext": "fldigi (WEFAX)"}],
    [9.1081, "USB", "Weather fax Boston NMF 9110", "", {"ext": "fldigi (WEFAX)"}],
    [12.7481, "USB", "Weather fax Boston NMF 12750", "", {"ext": "fldigi (WEFAX)"}],
    [4.316, "USB", "Weather fax New Orleans NMG 4317.9", "", {"ext": "fldigi (WEFAX)"}],
    [8.502, "USB", "Weather fax New Orleans NMG 8503.9", "", {"ext": "fldigi (WEFAX)"}],
    [12.788, "USB", "Weather fax New Orleans NMG 12789.9", "", {"ext": "fldigi (WEFAX)"}],
], "NOAA Weather Radio: one of the 7 is your local station. The old NOAA-15/18/19 APT satellites were shut down in 2025.")

# ---------------------------------------------------------------------------
marine = [
    ("01A", 156.05, "Port operations / VTS"), ("03A", 156.15, "US government"), ("05A", 156.25, "Port operations / VTS"),
    ("06", 156.3, "Inter-ship safety"), ("07A", 156.35, "Commercial"), ("08", 156.4, "Commercial (ship-ship)"),
    ("09", 156.45, "Boater calling"), ("10", 156.5, "Commercial"), ("11", 156.55, "Commercial / VTS"),
    ("12", 156.6, "Port operations / VTS"), ("13", 156.65, "Bridge-to-bridge navigation"), ("14", 156.7, "Port operations / VTS"),
    ("15", 156.75, "Environmental (receive only)"), ("16", 156.8, "Distress, safety and calling"), ("17", 156.85, "State control"),
    ("18A", 156.9, "Commercial"), ("19A", 156.95, "Commercial"), ("20", 161.6, "Port operations (coast)"),
    ("20A", 157.0, "Port operations"), ("21A", 157.05, "US Coast Guard"), ("22A", 157.1, "Coast Guard liaison, safety broadcasts"),
    ("23A", 157.15, "US Coast Guard"), ("24", 161.8, "Marine operator (coast)"), ("25", 161.85, "Marine operator (coast)"),
    ("26", 161.9, "Marine operator (coast)"), ("27", 161.95, "Marine operator (coast)"), ("28", 162.0, "Marine operator (coast)"),
    ("63A", 156.175, "Port operations / VTS"), ("65A", 156.275, "Port operations"), ("66A", 156.325, "Port operations"),
    ("67", 156.375, "Commercial / bridge-to-bridge"), ("68", 156.425, "Non-commercial"), ("69", 156.475, "Non-commercial"),
    ("71", 156.575, "Non-commercial"), ("72", 156.625, "Non-commercial (ship-ship)"), ("73", 156.675, "Port operations"),
    ("74", 156.725, "Port operations"), ("77", 156.875, "Port operations (pilots)"), ("78A", 156.925, "Non-commercial"),
    ("79A", 156.975, "Commercial"), ("80A", 157.025, "Commercial"), ("81A", 157.075, "US government"),
    ("82A", 157.125, "US government"), ("83A", 157.175, "US Coast Guard"), ("84", 161.825, "Marine operator (coast)"),
    ("85", 161.875, "Marine operator (coast)"), ("86", 161.925, "Marine operator (coast)"), ("88A", 157.425, "Commercial fishing"),
]
cat("Marine", [
    [162.0, "AIS", "AIS ship map (both channels)", "Decodes ship positions and names onto the map"],
    [161.975, "AIS", "AIS 1 (ch 87B)", ""],
    [162.025, "AIS", "AIS 2 (ch 88B)", ""],
    [156.525, "NFM", "Ch 70 DSC (digital distress calling)", "Data bursts", {"ext": "YaDDNet"}],
    *[[f, "NFM", f"Ch {ch} {use}", ""] for ch, f, use in sorted(marine, key=lambda m: m[1])],
    [2.182, "USB", "HF 2182 kHz distress and calling", ""],
    [4.125, "USB", "HF 4125 distress and safety", ""],
    [6.215, "USB", "HF 6215 distress and safety", ""],
    [8.291, "USB", "HF 8291 distress and safety", ""],
    [12.29, "USB", "HF 12290 distress and safety", ""],
    [16.42, "USB", "HF 16420 distress and safety", ""],
    [4.426, "USB", "Coast Guard HF weather (NMN) 4426", "Voice marine forecasts"],
    [6.501, "USB", "Coast Guard HF weather (NMN) 6501", ""],
    [8.764, "USB", "Coast Guard HF weather (NMN) 8764", ""],
    [13.089, "USB", "Coast Guard HF weather (NMN) 13089", ""],
], "US VHF marine channels. Duplex channels are listed at the coast-station frequency, which is the side you hear.")

# ---------------------------------------------------------------------------
frs = [462.5625, 462.5875, 462.6125, 462.6375, 462.6625, 462.6875, 462.7125,
       467.5625, 467.5875, 467.6125, 467.6375, 467.6625, 467.6875, 467.7125,
       462.55, 462.575, 462.6, 462.625, 462.65, 462.675, 462.7, 462.725]
cat("FRS / GMRS walkie-talkies", [
    *[[f, "NFM", f"FRS/GMRS ch {i + 1}", "Tone codes (CTCSS/DCS) show while someone talks" if i == 0 else ""]
      for i, f in enumerate(frs)],
    *[[round(f + 5.0, 4), "NFM", f"GMRS repeater input (pairs with ch {i + 15})", "Talk-in side of a repeater"]
      for i, f in enumerate(frs[14:])],
], "Licence-free FRS radios and GMRS. Privacy codes don't make a channel private; the app shows which code is used.")

# ---------------------------------------------------------------------------
cat("MURS and business", [
    [151.82, "NFM", "MURS 1", "Licence-free"],
    [151.88, "NFM", "MURS 2", ""],
    [151.94, "NFM", "MURS 3", ""],
    [154.57, "NFM", "MURS 4 (Blue Dot)", ""],
    [154.6, "NFM", "MURS 5 (Green Dot)", ""],
    [151.625, "NFM", "Business itinerant (Red Dot)", "Stores, events"],
    [151.955, "NFM", "Business itinerant (Purple Dot)", ""],
    [464.5, "NFM", "Business itinerant (Brown Dot)", ""],
    [464.55, "NFM", "Business itinerant (Yellow Dot)", ""],
    [467.7625, "NFM", "Business itinerant (J Dot)", ""],
    [467.8125, "NFM", "Business itinerant (K Dot)", ""],
    [467.85, "NFM", "Business (Silver Star)", ""],
    [467.875, "NFM", "Business (Gold Star)", ""],
    [467.9, "NFM", "Business (Red Star)", ""],
    [467.925, "NFM", "Business (Blue Star)", ""],
    rng(450.0, 470.0, 12.5, "NFM", "UHF business and public safety (scan 450-470)", "Busy; many systems are digital"),
])

# ---------------------------------------------------------------------------
cb = [26.965, 26.975, 26.985, 27.005, 27.015, 27.025, 27.035, 27.055, 27.065, 27.075,
      27.085, 27.105, 27.115, 27.125, 27.135, 27.155, 27.165, 27.175, 27.185, 27.205,
      27.215, 27.225, 27.255, 27.235, 27.245, 27.265, 27.275, 27.285, 27.295, 27.305,
      27.315, 27.325, 27.335, 27.345, 27.355, 27.365, 27.375, 27.385, 27.395, 27.405]
names = {9: " (emergency)", 19: " (highway/truckers)", 38: " (LSB calling)"}
cat("CB radio (27 MHz)", [[f, "LSB" if i + 1 == 38 else "AM", f"CB ch {i + 1}{names.get(i + 1, '')}", "",
                           {"bw": 3000 if i + 1 == 38 else 10000}] for i, f in enumerate(cb)],
    "HackRF below ~30 MHz needs a long-wire antenna. Right-click the category to scan all 40.")

# ---------------------------------------------------------------------------
cat("Amateur radio: VHF/UHF", [
    [144.39, "NFM", "APRS (North America)", "Decodes position packets onto the map", {"dec": "APRS"}],
    [145.01, "NFM", "Packet radio 145.01", "AX.25 packets", {"dec": "APRS"}],
    [145.05, "NFM", "Packet radio 145.05", "", {"dec": "APRS"}],
    [145.09, "NFM", "Packet radio 145.09", "", {"dec": "APRS"}],
    [146.52, "NFM", "2 m national simplex calling", ""],
    [146.55, "NFM", "2 m simplex", ""],
    [146.58, "NFM", "2 m simplex", ""],
    [147.42, "NFM", "2 m simplex", ""],
    [147.45, "NFM", "2 m simplex", ""],
    [147.48, "NFM", "2 m simplex", ""],
    [147.51, "NFM", "2 m simplex", ""],
    [147.54, "NFM", "2 m simplex", ""],
    [147.57, "NFM", "2 m simplex", ""],
    rng(145.11, 145.49, 20, "NFM", "2 m repeaters, low (scan 145.11-145.49)", "Repeater tone shows while they talk"),
    rng(146.61, 147.39, 15, "NFM", "2 m repeaters, high (scan 146.61-147.39)", ""),
    [147.555, "NFM", "W1AW code practice (2 m)", "Morse practice from ARRL HQ, Connecticut area", {"dec": "CW"}],
    [144.2, "USB", "2 m SSB calling", ""],
    [144.174, "USB", "2 m FT8", "Digital", {"dec": "FT8"}],
    [144.489, "USB", "2 m WSPR", "Digital beacons", {"ext": "WSJT-X"}],
    [223.5, "NFM", "1.25 m simplex calling", ""],
    rng(223.85, 224.98, 20, "NFM", "1.25 m repeaters (scan)", ""),
    [446.0, "NFM", "70 cm simplex calling", ""],
    [446.5, "NFM", "70 cm simplex", ""],
    [432.1, "USB", "70 cm SSB calling", ""],
    rng(442.0, 445.0, 25, "NFM", "70 cm repeaters (scan 442-445)", ""),
    rng(447.0, 450.0, 25, "NFM", "70 cm repeaters (scan 447-450)", ""),
    [52.525, "NFM", "6 m FM calling", ""],
    [50.125, "USB", "6 m SSB calling", ""],
    [50.313, "USB", "6 m FT8", "Digital", {"dec": "FT8"}],
    [50.318, "USB", "6 m FT4", "Digital", {"ext": "WSJT-X"}],
    [50.293, "USB", "6 m WSPR", "", {"ext": "WSJT-X"}],
    [1294.5, "NFM", "23 cm FM calling", ""],
    [1296.1, "USB", "23 cm SSB calling", ""],
    [2304.1, "USB", "13 cm SSB calling", ""],
], "Repeaters and nets are local; look yours up on RepeaterBook.")

# ---------------------------------------------------------------------------
hf = [
    [1.9, "LSB", "160 m phone", "Night"],
    [3.9, "LSB", "80 m phone", "Night"],
    [7.2, "LSB", "40 m phone", ""],
    [14.2, "USB", "20 m phone", ""],
    [14.3, "USB", "20 m Maritime Mobile Service Net", ""],
    [18.13, "USB", "17 m phone", ""],
    [21.3, "USB", "15 m phone", ""],
    [24.95, "USB", "12 m phone", ""],
    [28.4, "USB", "10 m phone", ""],
    [29.6, "NFM", "10 m FM calling", ""],
    *[[f, "USB", f"60 m channel {f * 1000:g} kHz", "Shared with government"] for f in (5.3305, 5.3465, 5.357, 5.3715, 5.4035)],
    *[[f, "CW", f"W1AW code practice {f * 1000:g} kHz", "Morse practice and bulletins from ARRL HQ", {"dec": "CW"}]
      for f in (1.8025, 3.5815, 7.0475, 14.0475, 18.0975, 21.0675, 28.0675, 50.35)],
    *[[f, "CW", f"{b} CW (QRP calling {f * 1000:g})", "Morse", {"dec": "CW"}]
      for b, f in (("80 m", 3.56), ("40 m", 7.03), ("20 m", 14.06), ("15 m", 21.06), ("10 m", 28.06))],
    *[[f, "USB", f"{b} FT8", "Digital", {"dec": "FT8"}] for b, f in
      (("160 m", 1.84), ("80 m", 3.573), ("60 m", 5.357), ("40 m", 7.074), ("30 m", 10.136), ("20 m", 14.074),
       ("17 m", 18.1), ("15 m", 21.074), ("12 m", 24.915), ("10 m", 28.074))],
    *[[f, "USB", f"{b} FT4", "Digital", {"ext": "WSJT-X"}] for b, f in
      (("80 m", 3.575), ("40 m", 7.0475), ("30 m", 10.14), ("20 m", 14.08), ("17 m", 18.104), ("15 m", 21.14),
       ("12 m", 24.919), ("10 m", 28.18))],
    *[[f, "USB", f"{b} WSPR", "Digital beacons", {"ext": "WSJT-X"}] for b, f in
      (("160 m", 1.8366), ("80 m", 3.5686), ("40 m", 7.0386), ("30 m", 10.1387), ("20 m", 14.0956),
       ("17 m", 18.1046), ("15 m", 21.0946), ("12 m", 24.9246), ("10 m", 28.1246))],
    *[[f, "USB", f"{b} PSK31", "Digital", {"ext": "fldigi"}] for b, f in
      (("80 m", 3.58), ("40 m", 7.07), ("20 m", 14.07), ("15 m", 21.07), ("10 m", 28.12))],
    # the dial sits 1.5 kHz above the signal, so its tones land mid-channel
    *[[round(f + 0.0015, 4), "LSB", f"W1AW digital bulletins {f * 1000:g} kHz",
       "Radioteletype, on days that aren't PSK31 or MFSK16", {"dec": "RTTY"}]
      for f in (3.5975, 7.095, 14.095, 18.1025, 21.095, 28.095)],
    [14.085, "LSB", "20 m RTTY (contests)", "Radioteletype, around 14.080 to 14.100", {"dec": "RTTY"}],
    [14.23, "USB", "20 m SSTV", "Slow-scan TV pictures", {"dec": "SSTV"}],
    [14.233, "USB", "20 m SSTV (alt)", "", {"dec": "SSTV"}],
    [7.171, "LSB", "40 m SSTV", "", {"dec": "SSTV"}],
    [21.34, "USB", "15 m SSTV", "", {"dec": "SSTV"}],
    [28.68, "USB", "10 m SSTV", "", {"dec": "SSTV"}],
]
cat("Amateur radio: HF", sorted(hf, key=lambda x: x[0]),
    "HF needs a long-wire antenna; HackRF is weak below 10 MHz. FT8/FT4/WSPR/PSK frequencies are USB dial settings.")

# ---------------------------------------------------------------------------
# weather.gov/marine/uscg_broadcasts; in USB the dial sits 1.9 kHz below the published frequency
fax = [("Boston, MA", (4.235, 6.3405, 9.11, 12.75)), ("New Orleans, LA", (4.3179, 8.5039, 12.7899, 17.1464)),
       ("Point Reyes, CA", (4.346, 8.682, 12.786, 17.1512, 22.527)), ("Kodiak, AK", (2.054, 4.298, 8.459, 12.4125)),
       ("Honolulu, HI", (9.9825, 11.09, 16.135))]
cat("Weather fax (shortwave charts)", [
    [round(f - 0.0019, 4), "USB", f"{place} weather fax {f * 1000:g} kHz", "Charts for ships; saved as pictures",
     {"dec": "FAX"}] for place, fs in fax for f in fs],
    "Needs a long-wire antenna. The Weather Service proposed ending these broadcasts near the end of 2026.")

# ---------------------------------------------------------------------------
cat("Satellites and space", [
    [145.8, "NFM", "ISS voice downlink", "During ISS passes"],
    [145.8, "NFM", "ISS slow-scan TV pictures", "Only during announced events, a few times a year",
     {"dec": "SSTV", "bw": 25000}],
    [145.825, "NFM", "ISS APRS digipeater", "Packets relayed by the space station", {"dec": "APRS"}],
    [437.8, "NFM", "ISS cross-band repeater downlink", "Not always on"],
    [436.795, "NFM", "SO-50 FM satellite downlink", "Ham satellite; Doppler shifts it +-10 kHz"],
    [145.96, "NFM", "AO-91 FM satellite downlink", "Only in sunlight (dead battery)"],
    [137.5, "VIEW", "ORBCOMM satellites (137.2-137.8)", "", {"rate": 2e6}],
    [1420.405751, "VIEW", "Hydrogen line (radio astronomy)", "Needs dish + LNA", {"rate": 2e6}],
    [1575.42, "GPS", "GPS L1 / Galileo E1", "Below the noise; you'll see nothing obvious", {"rate": 4e6, "ext": "GNSS-SDR"}],
    [1227.6, "GPS", "GPS L2", "", {"rate": 4e6}],
    [1176.45, "GPS", "GPS L5 / Galileo E5a", "", {"rate": 20e6}],
    [1602.0, "GPS", "GLONASS L1", "", {"rate": 10e6}],
    [1561.098, "GPS", "BeiDou B1I", "", {"rate": 4e6}],
    [1626.0, "VIEW", "Iridium satellites (1616-1626.5)", "Short bursts in the waterfall", {"rate": 10e6, "ext": "gr-iridium"}],
    [1545.0, "VIEW", "Inmarsat L-band (aero)", "Needs a patch antenna", {"rate": 4e6, "ext": "JAERO, SatDump"}],
    [1537.7, "VIEW", "Inmarsat STD-C", "", {"rate": 2e6, "ext": "SatDump"}],
    [2332.5, "VIEW", "SiriusXM satellite radio (2320-2345)", "", {"rate": 20e6}],
    [2491.0, "VIEW", "Globalstar downlink (2483-2500)", "", {"rate": 20e6}],
], "Amateur satellite status changes often; check AMSAT before relying on these.")

# ---------------------------------------------------------------------------
cat("Public safety interop", [
    [155.7525, "NFM", "VCALL10 national calling", "Most local agencies are digital/trunked"],
    [151.1375, "NFM", "VTAC11", ""],
    [154.4525, "NFM", "VTAC12", ""],
    [158.7375, "NFM", "VTAC13", ""],
    [159.4725, "NFM", "VTAC14", ""],
    [154.28, "NFM", "VFIRE21 (fire mutual aid)", ""],
    [154.265, "NFM", "VFIRE22", ""],
    [154.295, "NFM", "VFIRE23", ""],
    [154.2725, "NFM", "VFIRE24", ""],
    [154.2875, "NFM", "VFIRE25", ""],
    [154.3025, "NFM", "VFIRE26", ""],
    [155.34, "NFM", "VMED28 (hospital/EMS)", ""],
    [155.3475, "NFM", "VMED29", ""],
    [155.475, "NFM", "VLAW31 (law enforcement)", ""],
    [155.4825, "NFM", "VLAW32", ""],
    [155.16, "NFM", "Search and rescue (common)", ""],
    [453.2125, "NFM", "UCALL40 national calling", ""],
    [453.4625, "NFM", "UTAC41", ""],
    [453.7125, "NFM", "UTAC42", ""],
    [453.8625, "NFM", "UTAC43", ""],
    *[[f, "NFM", f"EMS MED {i + 1}", "Ambulance to hospital" if i == 0 else ""]
      for i, f in enumerate((463.0, 463.025, 463.05, 463.075, 463.1, 463.125, 463.15, 463.175, 462.95, 462.975))],
    [769.24375, "NFM", "7CALL50 (700 MHz, digital)", "P25 digital", {"ext": "SDRTrunk, DSD+"}],
    [769.14375, "NFM", "7TAC51 (700 MHz, digital)", "", {"ext": "SDRTrunk, DSD+"}],
    [769.64375, "NFM", "7TAC52", "", {"ext": "SDRTrunk, DSD+"}],
    [770.14375, "NFM", "7TAC53", "", {"ext": "SDRTrunk, DSD+"}],
    [770.64375, "NFM", "7TAC54", "", {"ext": "SDRTrunk, DSD+"}],
    [851.0125, "NFM", "8CALL90 (800 MHz)", ""],
    [851.5125, "NFM", "8TAC91", ""],
    [852.0125, "NFM", "8TAC92", ""],
    [852.5125, "NFM", "8TAC93", ""],
    [853.0125, "NFM", "8TAC94", ""],
    # the rest of the nationwide channels in CISA's National Interoperability Field Operations Guide 2.01
    [39.46, "NFM", "LLAW1 (law enforcement, VHF low)", ""],
    [39.48, "NFM", "LFIRE2 (fire, VHF low)", ""],
    [45.86, "NFM", "LLAW3 (law enforcement, VHF low)", ""],
    [45.88, "NFM", "LFIRE4 (fire, VHF low)", ""],
    [161.85, "NFM", "VTAC17", "Inland counties only; a marine channel near water"],
    *[[f, "NFM", f"{n} (700 MHz, {use})", "", {"ext": "SDRTrunk, DSD+"}] for n, f, use in (
        ("7TAC55", 769.74375, "digital"), ("7TAC56", 770.24375, "digital"), ("7GTAC57", 770.99375, "other public safety"),
        ("7MOB59", 770.89375, "mobile repeater"), ("7LAW61", 770.39375, "law"), ("7LAW62", 770.49375, "law"),
        ("7FIRE63", 769.89375, "fire"), ("7FIRE64", 769.99375, "fire"), ("7MED65", 769.39375, "EMS"),
        ("7MED66", 769.49375, "EMS"), ("7DATA69", 770.74375, "data"), ("7CALL70", 773.25625, "calling"),
        ("7TAC71", 773.10625, "digital"), ("7TAC72", 773.60625, "digital"), ("7TAC73", 774.10625, "digital"),
        ("7TAC74", 774.60625, "digital"), ("7TAC75", 773.75625, "digital"), ("7TAC76", 774.25625, "digital"),
        ("7GTAC77", 774.85625, "other public safety"), ("7MOB79", 774.50625, "mobile repeater"),
        ("7LAW81", 774.00625, "law"), ("7LAW82", 774.35625, "law"), ("7FIRE83", 773.50625, "fire"),
        ("7FIRE84", 773.85625, "fire"), ("7MED86", 773.00625, "EMS"), ("7MED87", 773.35625, "EMS"),
        ("7DATA89", 774.75625, "data"))],
    rng(150.8, 162.0, 7.5, "NFM", "VHF-high scan (150.8-162 MHz)", "Business, fire, EMS, utilities"),
], "Nationwide interoperability channels. Most agencies now use digital trunked radio (P25), which needs SDRTrunk or DSD+.")

# ---------------------------------------------------------------------------
cat("Railroad", [
    rng(160.215, 161.565, 15, "NFM", "Railroad radio scan (AAR channels 07-97)", "Channel = (MHz - 160.110) / 0.015"),
    [457.9375, "EOT", "End-of-Train device (EOT): brake pressure, motion", "1200 baud data bursts", {"ext": "SoftEOT, pyEOT"}],
    [452.9375, "EOT", "Head-of-Train device (HOT): locomotive commands", "", {"ext": "SoftEOT, pyEOT"}],
    [220.5125, "PTC", "PTC (Positive Train Control) 220-222 MHz activity", "Data only: shows when it transmits"],
    *[[round(160.110 + 0.015 * n, 3), "RAIL", f"AAR {n:02d}" + {
        8: " (BNSF/UP road, common)", 16: " (common yard)", 32: " (common road)", 36: " (common road)",
        46: " (common road)", 52: " (common road)", 54: " (common road)", 60: " (common road)",
        64: " (common road)", 66: " (common road)", 74: " (common road)", 82: " (common road)",
        96: " (common defect detector)"}.get(n, ""),
       "Records each transmission (defect detectors announce here)" if n == 7 else ""]
      for n in range(7, 98)],
], "Road and yard channels differ by railroad and subdivision; double-click a channel to record its traffic, or "
   "use the scan to find the active ones near you. Labels marked 'common' are only typical, not guaranteed.")

# ---------------------------------------------------------------------------
cat("Vehicles", [
    [315.0, "SENSOR", "Tire pressure sensors (TPMS), US cars 315 MHz", "Sent while driving; parked cars rarely",
     {"ext": "rtl_433"}],
    [433.92, "SENSOR", "Tire pressure sensors (TPMS), 433.92 MHz (EU cars, some US)", "", {"ext": "rtl_433"}],
    [315.0, "FOB", "Key fob presses 315 MHz (US cars, garage doors)", "Shows only that a fob was pressed"],
    [433.92, "FOB", "Key fob presses 433.92 MHz", "Shows only that a fob was pressed"],
    [915.75, "TOLL", "Toll tag readers (E-ZPass, I-PASS) 915 MHz", "Activity only, never tag IDs"],
    [457.9375, "EOT", "Train End-of-Train device (at crossings)", ""],
], "Cars and roads. For listening: the app never keeps fob codes or toll tag IDs.")

# ---------------------------------------------------------------------------
cat("Sensors", [
    [433.92, "SENSOR", "433.92 MHz weather stations, thermometers, sensors", "Most send every 15-60 s", {"ext": "rtl_433"}],
    [915.0, "SENSOR", "915 MHz weather stations (Ambient, La Crosse)", "", {"ext": "rtl_433"}],
    [315.0, "SENSOR", "315 MHz sensors and TPMS", "", {"ext": "rtl_433"}],
    [345.0, "SENSOR", "345 MHz home security sensors (Honeywell)", "", {"ext": "rtl_433"}],
    [319.5, "SENSOR", "319.5 MHz security sensors (Interlogix/GE)", "", {"ext": "rtl_433"}],
    [906.875, "LORA", "Meshtastic LoRa (US default LongFast)", "Local meshes may use another slot"],
], "Opens the Sensors tab and decodes what it hears.")

# ---------------------------------------------------------------------------
cat("Utility meters", [
    [912.6, "METER", "Itron ERT meters (SCM, SCM+, IDM): electric, gas, water", "Hop across 910-920 MHz; 912.6 MHz "
     "is a common listening spot", {"ext": "rtlamr"}],
    [912.38, "METER", "Neptune R900 water meters", "", {"ext": "rtlamr"}],
    [915.0, "METER", "Utility meters, whole 910-920 MHz band", "Needs 12.5 Msps (HackRF)", {"ext": "rtlamr"}],
], "Opens the Utility meters tab: unencrypted meter readings only; encrypted smart meters are only counted.")

# ---------------------------------------------------------------------------
cat("Video transmitters and hidden cameras", [
    [2437.0, "CAM", "Camera finder: video transmitters + Wi-Fi cameras", "Sweeps 900 MHz, 1.2, 2.4 and 5.8 GHz"],
    [910.0, "FPV", "900 MHz analog video transmitter", "Old wireless cameras"],
    [1280.0, "FPV", "1.2 GHz analog video transmitter (1280 MHz)", ""],
    [1240.0, "FPV", "1.2 GHz analog video transmitter (1240 MHz)", ""],
    [2414.0, "FPV", "2.4 GHz analog wireless camera (ch 1, 2414 MHz)", "Old 4-channel cameras"],
    [2432.0, "FPV", "2.4 GHz analog wireless camera (ch 2, 2432 MHz)", ""],
    [2450.0, "FPV", "2.4 GHz analog wireless camera (ch 3, 2450 MHz)", ""],
    [2468.0, "FPV", "2.4 GHz analog wireless camera (ch 4, 2468 MHz)", ""],
    [5800.0, "FPV", "5.8 GHz analog video (5800 MHz)", "FPV drones and spy cams"],
], "Analog video opens the video viewer; the camera finder lists cameras on Wi-Fi too (detection only).")

# ---------------------------------------------------------------------------
cat("Trunked radio bands", [
    [155.0, "VIEW", "VHF public safety (150-174 MHz)", "Use the Trunk scanner's 'Find control channels'", {"rate": 20e6}],
    [460.0, "VIEW", "UHF public safety (450-470 MHz)", "", {"rate": 20e6}],
    [770.0, "VIEW", "700 MHz public safety (763-776 MHz)", "P25 systems", {"rate": 16e6}],
    [860.0, "VIEW", "800 MHz trunking (851-869 MHz)", "P25, SmartNet, EDACS", {"rate": 20e6}],
    [937.5, "VIEW", "900 MHz trunking (935-940 MHz)", "", {"rate": 10e6}],
], "Your county's control channels are on RadioReference.com; add them in the Trunking or Trunk scanner tab.")

# ---------------------------------------------------------------------------
cat("Remotes, sensors and IoT", [
    [315.0, "AM", "315 MHz key fobs, garage doors, TPMS (US): listen", "Short bursts", {"bw": 15000, "ext": "rtl_433"}],
    [433.92, "AM", "433.92 MHz weather stations, sensors: listen", "", {"bw": 15000, "ext": "rtl_433"}],
    [390.0, "AM", "390 MHz garage door openers", "", {"bw": 15000, "ext": "rtl_433"}],
    [345.0, "AM", "345 MHz home security sensors", "", {"bw": 15000, "ext": "rtl_433"}],
    [319.5, "AM", "319.5 MHz security sensors", "", {"bw": 15000, "ext": "rtl_433"}],
    [915.0, "VIEW", "902-928 MHz ISM band (LoRa, meters, sensors)", "", {"rate": 20e6, "ext": "rtl_433"}],
    [906.875, "LORA", "Meshtastic LoRa (US default LongFast)", "Local meshes may use another slot"],
    [904.6, "VIEW", "LoRaWAN US915 uplinks (sub-band 2)", "", {"rate": 2e6}],
    [908.42, "VIEW", "Z-Wave home automation", "", {"rate": 2e6}],
    [915.0, "AM", "915 MHz weather sensors (Ambient, La Crosse)", "FSK bursts", {"bw": 25000, "ext": "rtl_433"}],
    [914.0, "VIEW", "Utility meters (AMR, 910-920)", "", {"rate": 20e6, "ext": "rtl_433"}],
    [2440.0, "VIEW", "Zigbee (2405-2480)", "", {"rate": W}],
    [929.5, "VIEW", "Pager transmitters (929-932 MHz)", "Spectrum only", {"rate": 4e6}],
    [152.48, "VIEW", "Pager transmitter (VHF)", "Spectrum only", {"rate": 2e6}],
    *[[f, "NFM", f"Baby monitors / old cordless {f:g}", ""] for f in (49.83, 49.845, 49.86, 49.875, 49.89)],
    *[[f, "AM", f"27 MHz RC toys {f:g}", "", {"bw": 10000}] for f in (26.995, 27.045, 27.095, 27.145, 27.195, 27.255)],
    rng(72.01, 72.99, 20, "NFM", "72 MHz RC aircraft (scan)", "Older radio-control gear"),
    rng(75.41, 75.99, 20, "NFM", "75 MHz RC cars (scan)", ""),
    [540.0, "VIEW", "Wireless microphones (470-608 MHz)", "Between TV channels", {"rate": W}],
    [1924.0, "VIEW", "DECT 6.0 cordless phones (1920-1930)", "", {"rate": W}],
], "rtl_433 (works with HackRF through SoapySDR) decodes hundreds of these sensors.")

# ---------------------------------------------------------------------------
tv = [(2, 57), (3, 63), (4, 69), (5, 79), (6, 85)] + [(c, 177 + 6 * (c - 7)) for c in range(7, 14)] + \
     [(c, 473 + 6 * (c - 14)) for c in range(14, 37)]
cat("TV channels", [[f, "VIEW", f"TV RF channel {c}", "ATSC digital TV, 6 MHz wide" if c == 2 else "", {"rate": 8e6}]
                    for c, f in tv],
    "Over-the-air digital TV by RF channel (the virtual channel number on your TV can differ).")

# ---------------------------------------------------------------------------
wifi5 = [36, 40, 44, 48, 52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144,
         149, 153, 157, 161, 165]
cat("Wi-Fi and Bluetooth", [
    *[[2407.0 + 5 * n, "VIEW", f"Wi-Fi 2.4 GHz ch {n}", "", {"rate": W}] for n in range(1, 12)],
    *[[5000.0 + 5 * n, "VIEW", f"Wi-Fi 5 GHz ch {n}", "", {"rate": W}] for n in wifi5],
    [2441.0, "VIEW", "Bluetooth band (2402-2480)", "Hopping bursts", {"rate": W}],
    [2450.0, "VIEW", "Microwave ovens (2.45 GHz)", "Run one and watch the waterfall", {"rate": W}],
])

# ---------------------------------------------------------------------------
# Analog FPV video channels (MHz). 5.8 GHz table: oscarliang.com/fpv-channels; 1.2-1.3 GHz:
# oscarliang.com/1-2ghz-fpv-guide; 900 MHz and 2.4 GHz: flitetest.com Video TX/RX Frequency Chart;
# 3.3 GHz: common 3.3G VTX channel plans (ElectrifyRC Finch bands A/B, 20 MHz-step 8-channel VTXs).
FPV = [
    ("5.8 GHz band A", "A", (5865, 5845, 5825, 5805, 5785, 5765, 5745, 5725)),
    ("5.8 GHz band B", "B", (5733, 5752, 5771, 5790, 5809, 5828, 5847, 5866)),
    ("5.8 GHz band E", "E", (5705, 5685, 5665, 5645, 5885, 5905, 5925, 5945)),
    ("5.8 GHz band F (Fatshark/ImmersionRC)", "F", (5740, 5760, 5780, 5800, 5820, 5840, 5860, 5880)),
    ("5.8 GHz Raceband", "R", (5658, 5695, 5732, 5769, 5806, 5843, 5880, 5917)),
    ("5.8 GHz Lowband", "L", (5333, 5373, 5413, 5453, 5493, 5533, 5573, 5613)),
    ("3.3 GHz band A", "3.3A", (3320, 3345, 3370, 3395, 3420, 3445, 3470, 3495)),
    ("3.3 GHz band B", "3.3B", (3310, 3330, 3355, 3380, 3405, 3430, 3455, 3480)),
    ("3.3 GHz 20 MHz steps", "3.3", (3330, 3350, 3370, 3390, 3410, 3430, 3450, 3470)),
    ("2.4 GHz 4-channel", "2.4", (2414, 2432, 2450, 2468)),
    ("2.4 GHz 8-channel", "2.4", (2370, 2390, 2410, 2430, 2450, 2470, 2490, 2510)),
    ("1.2-1.3 GHz", "1.2", (1010, 1040, 1080, 1100, 1120, 1140, 1160, 1200, 1240, 1258, 1280, 1320, 1360)),
    ("900 MHz", "0.9", (910, 980)),
]
fpv_items = []
for band, short, chans in FPV:
    for i, f in enumerate(chans):
        name = f"FPV {short}{i + 1} ({f} MHz)" if len(short) == 1 else f"FPV {band} ch {i + 1} ({f} MHz)"
        fpv_items.append([float(f), "FPV", name, band if i == 0 else ""])
cat("Drones and FPV", [
    [2437.0, "RID", "Remote ID: auto (Bluetooth + Wi-Fi ch 6 + ch 149)",
     "Drone serial, position, height, speed and pilot location onto the map"],
    [2402.0, "RID", "Remote ID: Bluetooth ch 37 (2402)", "Most add-on Remote ID modules"],
    [2426.0, "RID", "Remote ID: Bluetooth ch 38 (2426)", ""],
    [2480.0, "RID", "Remote ID: Bluetooth ch 39 (2480)", ""],
    [2437.0, "RID", "Remote ID: Wi-Fi beacon ch 6 (2437)", "DJI and most built-in Remote ID in the US"],
    [5745.0, "RID", "Remote ID: Wi-Fi beacon ch 149 (5745)", ""],
    [915.0, "VIEW", "RC control links 902-928 (ExpressLRS 900, TBS Crossfire)", "Frequency-hopping bursts",
     {"rate": W}],
    [2440.0, "VIEW", "RC control links 2.4 GHz (ExpressLRS 2.4, FrSky, Spektrum)", "Frequency-hopping bursts",
     {"rate": W}],
    [5787.5, "VIEW", "Digital FPV video 5.8 GHz (DJI O3/O4, Walksnail, HDZero)", "Encrypted: spectrum only",
     {"rate": W}],
    [5210.0, "VIEW", "DJI O4 / digital video 5.1 GHz (5170-5250)", "Encrypted: spectrum only", {"rate": W}],
    *fpv_items,
], "Remote ID entries open the drone map; FPV entries open the video viewer (analog FPV video is unencrypted). "
   "Digital video links are only shown as signals. Drones tab > Signal finder sweeps all these bands.")

# ---------------------------------------------------------------------------
cat("Cellular, radar and other wide signals", [
    [634.5, "VIEW", "Band 71 downlink (600 MHz)", "", {"rate": W}],
    [737.5, "VIEW", "LTE band 12/17 downlink (700 MHz)", "", {"rate": W}],
    [751.0, "VIEW", "LTE band 13 downlink (Verizon 700)", "", {"rate": W}],
    [763.0, "VIEW", "Band 14 FirstNet downlink", "", {"rate": W}],
    [881.5, "VIEW", "Cellular 850 downlink (band 5)", "", {"rate": W}],
    [1962.5, "VIEW", "PCS 1900 downlink (band 2/25)", "", {"rate": W}],
    [2155.0, "VIEW", "AWS downlink (band 4/66)", "", {"rate": W}],
    [2355.0, "VIEW", "WCS downlink (band 30)", "", {"rate": W}],
    [2593.0, "VIEW", "2.5 GHz (band 41 / n41)", "", {"rate": W}],
    [3625.0, "VIEW", "CBRS (3550-3700)", "", {"rate": W}],
    [3840.0, "VIEW", "5G C-band (n77)", "", {"rate": W}],
    [2850.0, "VIEW", "NEXRAD weather radar / airport radar (2.7-3.0 GHz)", "Pulses as the dish sweeps past", {"rate": W}],
    [5625.0, "VIEW", "Terminal Doppler weather radar (5.6 GHz)", "Near big airports", {"rate": W}],
], "Spectrum only: these are digital or radar signals.")

# ---------------------------------------------------------------------------
out = os.path.join(ROOT, "hackrf_studio", "presets.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump({"version": 2, "categories": C}, f, indent=1)
n = sum(len(c["items"]) for c in C)
print(n, "presets in", len(C), "categories")
