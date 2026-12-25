"""Rebuild HackRF_Frequency_Database.xlsx from hackrf_studio/presets.json (needs: pip install openpyxl).

Formula cells get their values when Excel opens the file."""
import sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter
from hackrf_studio.catalog import MODE_TEXT, load_builtin
from hackrf_studio.dsp import MODES

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "HackRF_Frequency_Database.xlsx")
F = "Arial"
wb = Workbook()
ws = wb.active
ws.title = "Frequencies"

cats = load_builtin()
headers = ["ID", "Frequency (MHz)", "Range end (MHz)", "Scan step (kHz)", "Name / use", "Category", "Radio band",
           "Mode in app", "Mode (description)", "Built-in decoder / tool", "Other software",
           "Channel bandwidth (kHz)", "Sample rate (Msps)", "1/4-wave antenna (cm)", "Notes", "Category notes"]
ws.append(headers)
r = 1
for cname, cnote, items in cats:
    for p in items:
        bw = p.bw
        if bw is None and p.mode in MODES:
            bw = MODES[p.mode][1]
        rate = p.rate
        if p.mode == "ADSB":
            rate = 4e6
        elif p.mode == "AIS":
            rate = 2e6
        elif p.mode in ("FPV", "RID", "CAM"):
            rate = 20e6
        r += 1
        ws.append([
            r - 1, p.freq / 1e6,
            None if p.to is None else p.to / 1e6,
            None if p.step is None else p.step / 1e3,
            p.name, cname,
            f'=IF(B{r}<3,"MF",IF(B{r}<30,"HF",IF(B{r}<300,"VHF",IF(B{r}<3000,"UHF","SHF"))))',
            p.mode, MODE_TEXT[p.mode], p.tool_text(), p.ext or None,
            None if bw is None else bw / 1000,
            None if rate is None else rate / 1e6,
            f"=ROUND(7494.8/B{r},1)",
            p.note or None, cnote or None,
        ])
last = r

font = Font(name=F, size=10)
hfont = Font(name=F, size=10, bold=True, color="FFFFFF")
WRAP = (5, 10, 11, 15, 16)
for row in ws.iter_rows(min_row=1, max_row=last):
    for cell in row:
        cell.font = hfont if cell.row == 1 else font
        cell.alignment = Alignment(vertical="center", wrap_text=cell.column in WRAP and cell.row > 1)
for row in range(2, last + 1):
    ws.cell(row, 2).number_format = "0.000###"
    ws.cell(row, 3).number_format = "0.000###"
    ws.cell(row, 4).number_format = "0.##"
    ws.cell(row, 12).number_format = "0.##"
    ws.cell(row, 13).number_format = "0.##"
    ws.cell(row, 14).number_format = "0.0"
widths = [6, 13, 12, 10, 40, 28, 9, 9, 24, 34, 22, 12, 11, 12, 36, 40]
for i, w in enumerate(widths, 1):
    ws.column_dimensions[get_column_letter(i)].width = w
ws.row_dimensions[1].height = 30
for cell in ws[1]:
    cell.alignment = Alignment(vertical="center", wrap_text=True)
tab = Table(displayName="Frequencies", ref=f"A1:{get_column_letter(len(headers))}{last}")
tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
ws.add_table(tab)
ws.freeze_panes = "C2"

# ---- Summary sheet --------------------------------------------------------------
FR = f"Frequencies!$B$2:$B${last}"
TO = f"Frequencies!$C$2:$C${last}"
CA = f"Frequencies!$F$2:$F${last}"
ss = wb.create_sheet("Summary")
ss.append(["Category", "Entries", "Lowest (MHz)", "Highest (MHz)"])
names = [c[0] for c in cats]
for i, name in enumerate(names, start=2):
    ss.append([name, f'=COUNTIF({CA},A{i})',
               f'=_xlfn.MINIFS({FR},{CA},A{i})',
               f'=MAX(_xlfn.MAXIFS({FR},{CA},A{i}),_xlfn.MAXIFS({TO},{CA},A{i}))'])
tot = len(names) + 2
ss.append(["Total", f"=SUM(B2:B{tot-1})", f"=MIN({FR})", f"=MAX(MAX({FR}),MAX({TO}))"])
ss.append([])
ss.append(["By radio band", "Entries"])
band_hdr = tot + 2
for j, b in enumerate(["MF", "HF", "VHF", "UHF", "SHF"]):
    rr = band_hdr + 1 + j
    ss.append([b, f'=COUNTIF(Frequencies!$G$2:$G${last},A{rr})'])
ss.append([])
ss.append(["By mode", "Entries"])
mode_hdr = band_hdr + 7
modes = ["WFM", "NFM", "AM", "USB", "LSB", "CW", "ADSB", "AIS", "FPV", "RID", "VIEW",
         "SENSOR", "METER", "SONDE", "ACARS", "LORA", "WXSAT", "EOT", "RAIL", "PTC", "TOLL", "FOB", "TRUNK", "CAM", "GPS"]
for j, m in enumerate(modes):
    rr = mode_hdr + 1 + j
    ss.append([m, f'=COUNTIF(Frequencies!$H$2:$H${last},A{rr})'])
ss.append([])
ss.append(["By built-in decoder / tool", "Entries"])
dec_hdr = mode_hdr + len(modes) + 2
tools = [("Scanner (range)", "Scanner*"), ("RDS", "*RDS*"), ("Tone codes", "*Tone codes*"),
         ("Morse code", "*Morse*"), ("APRS / AX.25", "*APRS*"), ("SAME weather alerts", "*SAME*"),
         ("ADS-B", "*ADS-B*"), ("AIS", "*AIS ships*"), ("FPV video", "*FPV video*"),
         ("Drone Remote ID", "*Remote ID*"), ("Spectrum view", "*Spectrum view*")]
for j, (label, pat) in enumerate(tools):
    ss.append([label, f'=COUNTIF(Frequencies!$J$2:$J${last},"{pat}")'])
for row in ss.iter_rows():
    for cell in row:
        cell.font = font
for rr in (1, band_hdr, mode_hdr, dec_hdr):
    for cell in ss[rr]:
        cell.font = Font(name=F, size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
for cell in ss[tot]:
    cell.font = Font(name=F, size=10, bold=True)
    cell.border = Border(top=Side(style="thin"))
for rr in range(2, tot + 1):
    ss.cell(rr, 3).number_format = "0.000###"
    ss.cell(rr, 4).number_format = "0.000###"
ss.column_dimensions["A"].width = 38
for col in "BCD":
    ss.column_dimensions[col].width = 15

# ---- About sheet ----------------------------------------------------------------
ab = wb.create_sheet("About")
lines = [
    ("HackRF frequency database", True),
    ("Same list as the Frequencies panel in HackRF Studio (hackrf_studio/presets.json). US-focused.", False),
    ("", False),
    ("Columns", True),
    ("Frequency (MHz): centre frequency to tune. Radio band and 1/4-wave antenna are formulas from it.", False),
    ("Range end / Scan step: filled for range entries; double-click one in the app and the Scanner sweeps the range.", False),
    ("Mode in app: WFM, NFM, AM, USB, LSB, CW (Morse); ADSB, AIS and RID (drone Remote ID) open the map; "
     "FPV opens the analog video viewer; VIEW is spectrum/waterfall only. SENSOR, METER, SONDE, ACARS, LORA, WXSAT, EOT, "
     "RAIL, PTC, TOLL, FOB, TRUNK and CAM open that receiver's tab and start it on the frequency; GPS is a view.", False),
    ("Built-in decoder / tool: what HackRF Studio decodes there. FM decodes RDS, narrowband FM shows CTCSS/DCS/DTMF tones.", False),
    ("Other software: free programs that decode signals the app only shows (most work with HackRF).", False),
    ("Channel bandwidth (kHz): the app's listening filter for that entry (the mode's default unless noted).", False),
    ("Sample rate (Msps): only for entries that need a specific span (e.g. Wi-Fi at 20 Msps, ADS-B at 4 Msps).", False),
    ("1/4-wave antenna (cm): length of a simple quarter-wave whip (7494.8 / MHz), handy for the telescopic antenna.", False),
    ("", False),
    ("Adding your own", True),
    ("Type a new row directly under the table; Excel extends it and fills the formula columns. Example: "
     "162.55 | (blank) | (blank) | NOAA Weather Radio WX1 | Weather | (formula) | NFM | Narrowband FM", False),
    ("To bring rows into the app: Frequencies panel > My list > Import from Excel or CSV (it reads the Frequencies sheet;", False),
    ("save a copy with only the rows you want). Export there writes your own list back out.", False),
    ("", False),
    ("Caveats", True),
    ("Tower, approach, repeater, police and fire frequencies are local; look yours up (e.g. RadioReference).", False),
    ("Many public-safety systems are digital or trunked; the app's analog modes can't decode them.", False),
    ("Satellite frequencies (Meteor-M, ISS, ham satellites) change over time; check before relying on them.", False),
    ("NOAA-15/18/19 (APT pictures) were shut down in 2025. NWS proposed ending HF weather fax in late 2026.", False),
    ("HackRF covers 1 MHz to 6 GHz; below ~10 MHz it needs a long-wire antenna and is weak.", False),
    ("A list for listening. In the US, don't share or act on private communications you overhear.", False),
]
for text, bold in lines:
    ab.append([text])
    ab.cell(ab.max_row, 1).font = Font(name=F, size=12 if ab.max_row == 1 else 10, bold=bold)
ab.column_dimensions["A"].width = 120
wb.move_sheet("About", offset=-2)
wb.active = 1
wb.save(OUT)
print("rows", last - 1)
