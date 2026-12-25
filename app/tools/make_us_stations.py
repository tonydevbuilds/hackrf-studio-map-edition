"""Rebuild hackrf_studio/us_stations.json.gz: US trunked radio sites, railroad base stations,
airport frequencies and ham repeaters, for the trunk scanner's "US list" tab.

    python tools/make_us_stations.py CACHE_FOLDER [YYYY-MM-DD]

The files are downloaded into CACHE_FOLDER when they aren't there yet (about 0.5 GB; delete them
to get fresh ones).  The date is the FAA cycle (every 28 days, see the NASR page on faa.gov).

Sources, all free to use:
* FCC Universal Licensing System, weekly public files (US government data).  Licences don't say
  which frequency is the control channel; federal systems aren't in it.
* FAA NASR 28-day subscription (US government data).
* HearHam repeater list: "Free to use and free to use in your application" (hearham.com/repeaters).
Not used: RadioReference and RepeaterBook, whose terms don't allow bundling their lists.

Left out on purpose: contact names, addresses, phone numbers and emails, and the names of licensees
who are private individuals.  Standard library only.
"""
import collections
import csv
import datetime
import gzip
import io
import json
import os
import re
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "hackrf_studio", "us_stations.json.gz")
ULS = "https://data.fcc.gov/download/pub/uls/complete/"
FAA = "https://nfdc.faa.gov/webContent/28DaySub/extra/"
HAM = "https://hearham.com/api/repeaters/v1"

SAFETY = {"YE", "YF", "YP", "YW", "SY"}                                # trunked radio services
BUSINESS = {"YB", "YG", "YI", "YJ", "YK", "YM", "YO", "YS", "YU", "YX"}
MIXED = {"YW", "YG", "YK"}              # below 512 MHz: class FB8 is trunked, the others may not be
STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
             "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR VI GU AS MP".split())
STATE_NAMES = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
               "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
               "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
               "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
               "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
               "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
               "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
               "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
               "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
               "Wisconsin": "WI", "Wyoming": "WY"}
KEEP_UPPER = {"LLC", "LP", "USA", "US", "II", "III", "IV", "BNSF", "CSX", "PD", "EMS", "UHF", "VHF"}


def fetch(folder: str, name: str, url: str) -> str:
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        print("downloading", url)
        req = urllib.request.Request(url, headers={"User-Agent": "frequency-list-builder"})
        with urllib.request.urlopen(req, timeout=600) as r, open(path + ".part", "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(path + ".part", path)
    return path


def records(path: str, table: str):
    with zipfile.ZipFile(path) as z, z.open(table + ".dat") as h:
        for line in io.TextIOWrapper(h, "latin-1", newline="\n"):
            yield line.rstrip("\r\n").split("|")


def title(s: str) -> str:
    """'ST. LOUIS COUNTY OF' -> 'St. Louis County Of'"""
    s = " ".join((s or "").split())
    if s != s.upper():
        return s
    return " ".join(w if w.strip(",.()") in KEEP_UPPER else w[:1] + w[1:].lower() for w in s.split(" "))


def coord(r, i):
    try:
        v = float(r[i] or 0) + float(r[i + 1] or 0) / 60 + float(r[i + 2] or 0) / 3600
    except ValueError:
        return None
    return round(-v if r[i + 3] in ("S", "W") else v, 4) if v else None


def tech(designators) -> str:
    """Likely system types from the emission designators on the licence."""
    out = []
    for name, pat in (("P25", r"(8K10F|8K70D|9K80D|9K70D)"), ("DMR", r"7K60F"), ("NXDN", r"(4K00F|8K30F)")):
        if any(re.match(pat, d) for d in designators):
            out.append(name)
    return ", ".join(out)


def fcc(paths) -> tuple[list, list]:
    trunk, rail = {}, {}
    for path in paths:
        lic = {r[1]: r[6] for r in records(path, "HD") if len(r) > 6 and r[5] == "A"}
        trunked = {i for i, s in lic.items() if s in SAFETY | BUSINESS}
        base = collections.defaultdict(lambda: collections.defaultdict(set))   # (licence, location) -> class -> MHz
        for r in records(path, "FR"):
            if r[1] not in lic or not r[8].startswith("FB") or r[8].endswith("T"):
                continue
            try:
                f = round(float(r[10]), 6)
            except ValueError:
                continue
            if r[1] in trunked and 30 < f < 941:
                base[r[1], r[6]][r[8][:3].rstrip("C")].add(f)
            elif 160.2 < f < 161.57 and abs((f - 160.215) / 0.0075 - round((f - 160.215) / 0.0075)) < 0.01:
                base[r[1], r[6]]["rail"].add(f)
        fb8 = {i for (i, _l), c in base.items() if "FB8" in c}
        used = {i for i, _l in base}
        names = {}
        for r in records(path, "EN"):
            if r[1] in used and r[5] == "L":
                names[r[1]] = "Private licensee" if len(r) > 23 and r[23] == "I" else title(r[7]) or "Unknown"
        emis = collections.defaultdict(set)
        for r in records(path, "EM"):
            if (r[1], r[5]) in base:
                emis[r[1], r[5]].add(r[9])
        for r in records(path, "LO"):
            key = (r[1], r[8])
            if key not in base or r[14] not in STATES:
                continue
            la, lo = coord(r, 19), coord(r, 23)
            if la is None or lo is None:
                continue
            cls, svc = base[key], lic[r[1]]
            place = title(r[12]) if r[12] and r[12] != "N/A" else (title(r[13]) + " County" if r[13] else "")
            if svc in SAFETY | BUSINESS:
                if svc in MIXED and r[1] in fb8:
                    freqs = cls.get("FB8", set())
                else:
                    freqs = set().union(*(cls.get(c, set()) for c in ("FB2", "FB6", "FB7", "FB8")))
                table, kind = trunk, "S" if svc in SAFETY else "B"
            else:
                freqs, table, kind = cls.get("rail", set()), rail, "R"
            if not freqs:
                continue
            k = (names.get(r[1], "Unknown"), r[14], round(la, 2), round(lo, 2), kind)
            e = table.setdefault(k, {"place": place, "la": la, "lo": lo, "f": set(), "em": set()})
            e["f"] |= freqs
            e["em"] |= emis[key]

    def rows(table, types):
        return [[name, e["place"], st, e["la"], e["lo"], sorted(e["f"]), (kind, tech(e["em"])) if types else ""]
                for (name, st, _a, _b, kind), e in sorted(table.items())]
    return rows(trunk, True), rows(rail, False)


USES = [("LCL", "Tower"), ("GND", "Ground"), ("CD", "Clearance"), ("D-ATIS", "ATIS"), ("ATIS", "ATIS"), ("CTAF", "CTAF"),
        ("UNICOM", "UNICOM"), ("APCH", "Approach"), ("DEP", "Departure"), ("RAMP", "Ramp"), ("FINAL", "Final approach"),
        ("PTD", "Pilot to dispatcher"), ("PMSV", "Weather to pilots"), ("COMD POST", "Command post"),
        ("CLASS", "Approach"), ("TRSA", "Approach")]


def faa(path: str) -> list:
    out = {}
    with zipfile.ZipFile(path) as z, z.open("FRQ.csv") as h:
        for r in csv.DictReader(io.TextIOWrapper(h, "latin-1")):
            m = re.match(r"\d+(\.\d+)?", r["FREQ"])
            use, typ = r["FREQ_USE"].strip(), r["FACILITY_TYPE"]
            if not m or r["SERVICED_COUNTRY"] not in ("US", "") or typ == "NAVAID" or use == "EMERG":
                continue
            f = float(m.group())
            if not (118 <= f < 137 or 225 <= f < 400) or not r["LAT_DECIMAL"] or r["SERVICED_STATE"] not in STATES:
                continue
            if typ == "ASOS_AWOS":
                label = "Automated weather"
            elif typ == "RCAG":
                label = f"{title(r['ARTCC_OR_FSS_ID'])} en-route center".strip()
            else:
                label = next((t for k, t in USES if use.startswith(k)), None)
                if label is None and use.endswith("OPS"):
                    label = "Operations"
                if label is None:
                    continue                                      # procedure names repeat approach frequencies
            k = (r["SERVICED_FACILITY"] or r["FACILITY"], r["SERVICED_STATE"])
            e = out.setdefault(k, [f"{title(r['SERVICED_FAC_NAME'] or r['FAC_NAME'])} ({k[0]})", title(r["SERVICED_CITY"]),
                                   k[1], round(float(r["LAT_DECIMAL"]), 4), round(float(r["LONG_DECIMAL"]), 4), {}])
            e[5].setdefault(f, label)
    return [[*e[:5], sorted(e[5]), [e[5][f] for f in sorted(e[5])]] for _k, e in sorted(out.items())]


def ham(path: str) -> list:
    with open(path, encoding="utf-8") as h:
        data = json.load(h)
    out = {}
    for r in data:
        try:
            la, lo, f = float(r["latitude"]), float(r["longitude"]), float(r["frequency"]) / 1e6
        except (TypeError, ValueError, KeyError):
            continue
        if str(r.get("operational")) != "1" or not 28 < f < 1300:
            continue
        call = str(r.get("callsign") or "").strip().upper()
        if not re.match(r"[AKNW][A-Z]?\d[A-Z]{1,3}\b", call):         # US call signs
            continue
        city = " ".join(str(r.get("city") or "").split())
        m = re.search(r",\s*([A-Z]{2})\b", city)
        state = m.group(1) if m and m.group(1) in STATES else STATE_NAMES.get(city.rsplit(",", 1)[-1].strip(), "")
        mode = str(r.get("mode") or "FM").strip().upper()
        tone = str(r.get("encode") or "").strip()
        note = mode + (f", tone {tone}" if re.fullmatch(r"\d+(\.\d+)?", tone) and float(tone) > 60 else "")
        out[call, round(f, 4), round(la, 1), round(lo, 1)] = [
            call, city.split(",")[0] if state else city, state,
            round(la, 4), round(lo, 4), [round(f, 6)], note]
    return [v for _k, v in sorted(out.items())]


def main():
    folder = sys.argv[1]
    os.makedirs(folder, exist_ok=True)
    cycle = datetime.date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else datetime.date(2026, 12, 24)
    uls = [fetch(folder, n, ULS + n) for n in ("l_LMpriv.zip", "l_LMcomm.zip")]
    with zipfile.ZipFile(uls[0]) as z:
        fcc_date = "%04d-%02d-%02d" % z.getinfo("HD.dat").date_time[:3]
    trunk, rail = fcc(uls)
    air = faa(fetch(folder, "FRQ.zip", f"{FAA}{cycle:%d_%b_%Y}_FRQ_CSV.zip"))
    hams = ham(fetch(folder, "hh.json", HAM))
    d = {"format": 1, "sources": {"FCC licenses": fcc_date, "FAA airports": cycle.isoformat(),
                                  "HearHam repeaters": datetime.date.today().isoformat()},
         "trunk": trunk, "rail": rail, "air": air, "ham": hams}
    raw = json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode()
    with open(OUT, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, compresslevel=9, mtime=0) as g:
        g.write(raw)
    print({k: len(v) for k, v in d.items() if isinstance(v, list)}, f"{os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
