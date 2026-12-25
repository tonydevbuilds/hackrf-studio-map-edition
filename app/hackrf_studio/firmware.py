"""Firmware updates for the radios HackRF Studio supports.

Each radio gets one plan: how to read its firmware version, where new firmware comes from, and how
it is written. Only the vendors' own tools and files are used:

  HackRF One / Pro  hackrf_info + hackrf_spiflash -w <board>_usb.bin from Great Scott Gadgets'
                    latest GitHub release (downloaded and unpacked by the app)
  LimeSDR           LimeUtil --update (Lime's tool fetches and writes the matching firmware itself)
  bladeRF           bladeRF-cli --flash-firmware <file.img> (file from Nuand, picked by the user)
  Airspy R2 / Mini  airspy_spiflash -w <file.bin> (file from Airspy, picked by the user)
  Airspy HF+        Airspy's own Windows updater (link)
  ADALM-Pluto       copy pluto.frm onto the Pluto's USB drive and eject it (steps + link)
  RTL-SDR           no firmware to update
  SDRplay           firmware lives in SDRplay's API: install its newest version (link)

Writing firmware can't be undone from inside the app, so the tab always asks first, keeps the radio
off while it runs, and says how to recover (HackRF: DFU mode) if it fails.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass, field

HACKRF_RELEASES_API = "https://api.github.com/repos/greatscottgadgets/hackrf/releases/latest"
HACKRF_RELEASES_PAGE = "https://github.com/greatscottgadgets/hackrf/releases/latest"
HACKRF_DFU_HELP = "https://hackrf.readthedocs.io/en/latest/updating_firmware.html"

# hackrf_info "Board ID Number: 2 (HackRF One)" -> firmware file in the release's firmware-bin folder
HACKRF_BOARD_FILES = {"HackRF One": "hackrf_one_usb.bin", "HackRF Pro": "hackrf_pro_usb.bin",
                      "rad1o": "rad1o_usb.bin"}


@dataclass
class Plan:
    driver: str
    name: str
    how: str                          # "auto" (app downloads + writes), "file" (user picks file), "steps", "none"
    tool: str = ""                    # vendor tool that writes it
    page: str = ""                    # where new firmware is published
    steps: list[str] = field(default_factory=list)


PLANS: dict[str, Plan] = {p.driver: p for p in [
    Plan("hackrf", "HackRF One / Pro", "auto", "hackrf_spiflash", HACKRF_RELEASES_PAGE,
         ["The app reads the firmware version with hackrf_info.",
          "Check for update compares it with Great Scott Gadgets' latest release.",
          "Update downloads that release, writes the right .bin with hackrf_spiflash, then asks you to "
          "press RESET or unplug and replug the HackRF."]),
    Plan("lime", "LimeSDR", "auto", "LimeUtil", "https://github.com/myriadrf/LimeSuite/releases",
         ["Update runs Lime's own tool (LimeUtil --update), which downloads and writes the firmware "
          "and gateware that match the bundled LimeSuite."]),
    Plan("bladerf", "bladeRF", "file", "bladeRF-cli", "https://www.nuand.com/fx3_images/",
         ["Download the newest FX3 firmware (.img) from Nuand's page.",
          "Press Update and pick that .img file: the app writes it with bladeRF-cli --flash-firmware.",
          "Unplug and replug the bladeRF. (Its FPGA image loads by itself each time; nothing to flash.)"]),
    Plan("airspy", "Airspy R2 / Mini", "file", "airspy_spiflash", "https://github.com/airspy/airspyone_firmware/releases",
         ["Download the newest firmware .bin for your model from Airspy's release page.",
          "Press Update and pick that .bin: the app writes it with airspy_spiflash -w.",
          "Unplug and replug the Airspy."]),
    Plan("airspyhf", "Airspy HF+", "steps", "", "https://airspy.com/download/",
         ["Close HackRF Studio's radio (it is stopped while this tab is open).",
          "Download the HF+ firmware upgrade package from airspy.com (Downloads page).",
          "Run Airspy's updater with the HF+ plugged in, then unplug and replug it."]),
    Plan("plutosdr", "ADALM-Pluto", "steps", "", "https://github.com/analogdevicesinc/plutosdr-fw/releases",
         ["Download the newest plutosdr-fw zip from Analog Devices' release page and unzip it.",
          "Plug in the Pluto: it shows up as a USB drive called PlutoSDR.",
          "Copy pluto.frm onto that drive, then use 'Eject' (don't just unplug).",
          "The LED blinks fast for a few minutes while it writes; wait until it blinks slowly again.",
          "Your 70 MHz - 6 GHz unlock setting survives the update."]),
    Plan("rtlsdr", "RTL-SDR", "none", "", "",
         ["RTL-SDR dongles have no updatable firmware: the driver does all the work. "
          "Keep the WinUSB driver (Zadig) current instead."]),
    Plan("sdrplay", "SDRplay", "steps", "", "https://www.sdrplay.com/api/",
         ["SDRplay radios load their firmware from SDRplay's API on every start.",
          "To update it, install the newest SDRplay API for Windows from sdrplay.com and restart the app."]),
]}


# ---- tools ------------------------------------------------------------------------------------
def find_tool(name: str) -> str | None:
    """A vendor command-line tool, bundled (tools/ or beside the exe) or from the conda env / PATH."""
    exe = name + (".exe" if sys.platform == "win32" else "")
    here = []
    if getattr(sys, "frozen", False):
        for b in (getattr(sys, "_MEIPASS", ""), os.path.dirname(sys.executable)):
            here += [b, os.path.join(b, "tools")]
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    here += [os.path.join(prefix, "Library", "bin"), os.path.join(prefix, "bin")]
    for d in here:
        p = os.path.join(d, exe)
        if d and os.path.isfile(p):
            return p
    return shutil.which(exe)


def no_window() -> dict:
    """subprocess kwargs that keep a console window from flashing up on Windows."""
    if sys.platform == "win32":
        import subprocess
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


# ---- HackRF -----------------------------------------------------------------------------------
@dataclass
class HackrfInfo:
    found: bool = False
    board: str = ""                  # "HackRF One"
    firmware: str = ""               # "2026.01.3"
    api: str = ""
    serial: str = ""
    error: str = ""


def parse_hackrf_info(text: str) -> HackrfInfo:
    i = HackrfInfo()
    m = re.search(r"Board ID Number:\s*\d+\s*\(([^)]+)\)", text)
    if m:
        i.found, i.board = True, m.group(1).strip()
    m = re.search(r"Firmware Version:\s*(\S+)(?:\s*\(API:?\s*([\d.]+)\))?", text)
    if m:
        i.found, i.firmware, i.api = True, m.group(1).strip(), (m.group(2) or "")
    m = re.search(r"Serial number:\s*(\S+)", text)
    if m:
        i.serial = m.group(1)
    if not i.found:
        if "No HackRF boards found" in text:
            i.error = "No HackRF found. Plug it in (and close other programs using it)."
        elif text.strip():
            i.error = text.strip().splitlines()[-1][:200]
    return i


def read_hackrf(timeout: float = 15) -> HackrfInfo:
    import subprocess
    tool = find_tool("hackrf_info")
    if not tool:
        return HackrfInfo(error="hackrf_info isn't installed with the app.")
    try:
        r = subprocess.run([tool], capture_output=True, text=True, timeout=timeout, **no_window())
    except Exception as e:  # noqa: BLE001
        return HackrfInfo(error=f"hackrf_info failed: {e}")
    return parse_hackrf_info((r.stdout or "") + "\n" + (r.stderr or ""))


def version_key(v: str) -> tuple:
    """'v2024.02.1' / '2026.01.3' / 'git-1a2b3c' -> comparable tuple (non-release builds sort lowest)."""
    nums = re.findall(r"\d+", v.split("-")[0] if v.startswith(("v", "2", "1")) else "")
    return tuple(int(n) for n in nums) if nums else (0,)


def is_newer(latest: str, installed: str) -> bool:
    return version_key(latest) > version_key(installed)


@dataclass
class HackrfRelease:
    version: str
    url: str                          # the .tar.xz (or .zip) release package
    size: int
    page: str


def pick_release_asset(data: dict) -> HackrfRelease | None:
    tag = str(data.get("tag_name", "")).lstrip("v")
    best = None
    for a in data.get("assets", []):
        n = a.get("name", "")
        if n.startswith("hackrf-") and n.endswith((".tar.xz", ".zip")):
            if best is None or n.endswith(".tar.xz"):
                best = a
    if not tag or best is None:
        return None
    return HackrfRelease(tag, best["browser_download_url"], int(best.get("size", 0)),
                         data.get("html_url", HACKRF_RELEASES_PAGE))


def latest_hackrf(timeout: float = 15) -> HackrfRelease:
    req = urllib.request.Request(HACKRF_RELEASES_API, headers={"Accept": "application/vnd.github+json",
                                                               "User-Agent": "HackRF-Studio"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        rel = pick_release_asset(json.load(r))
    if rel is None:
        raise RuntimeError("Great Scott Gadgets' latest release has no firmware package.")
    return rel


def extract_firmware(package: str, board: str, dest_dir: str) -> str:
    """Pull firmware-bin/<board file> out of a release package; returns its path."""
    want = HACKRF_BOARD_FILES.get(board)
    if not want:
        raise RuntimeError(f"No firmware file is known for '{board}'. Update it by hand: {HACKRF_DFU_HELP}")
    out = os.path.join(dest_dir, want)
    if package.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(package) as z:
            names = [n for n in z.namelist() if n.endswith("firmware-bin/" + want)]
            if not names:
                raise RuntimeError(f"The release package has no firmware-bin/{want}.")
            with z.open(names[0]) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    else:
        with tarfile.open(package) as t:
            members = [m for m in t.getmembers() if m.isfile() and m.name.endswith("firmware-bin/" + want)]
            if not members:
                raise RuntimeError(f"The release package has no firmware-bin/{want}.")
            src = t.extractfile(members[0])
            with open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    size = os.path.getsize(out)
    if not 16_000 <= size <= 1_048_576:           # the SPI flash is 1 MB; real images are ~30-60 kB
        raise RuntimeError(f"{want} looks wrong ({size} bytes); not writing it.")
    return out


def download(url: str, dest: str, progress=None) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "HackRF-Studio"})
    with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if total and done != total:
        raise RuntimeError("The download was cut short; try again.")


def prepare_hackrf_update(rel: HackrfRelease, board: str, progress=None) -> str:
    """Download the release package and return the path of the firmware .bin to write."""
    work = tempfile.mkdtemp(prefix="hackrf_fw_")
    pkg = os.path.join(work, rel.url.rsplit("/", 1)[-1])
    download(rel.url, pkg, progress)
    return extract_firmware(pkg, board, work)


# ---- the write commands -----------------------------------------------------------------------
def write_command(driver: str, firmware_file: str | None = None) -> list[str]:
    """The vendor command that writes the firmware (raises if the tool is missing)."""
    plan = PLANS[driver]
    tool = find_tool(plan.tool) if plan.tool else None
    if not tool:
        raise RuntimeError(f"{plan.tool or 'The vendor tool'} isn't installed with the app.")
    if driver == "hackrf":
        return [tool, "-w", firmware_file]
    if driver == "lime":
        return [tool, "--update"]
    if driver == "bladerf":
        return [tool, "--flash-firmware", firmware_file]
    if driver == "airspy":
        return [tool, "-w", firmware_file]
    raise RuntimeError(f"{plan.name} is updated by hand: see the steps.")


def version_command(driver: str) -> list[str] | None:
    """A read-only command that prints the radio's firmware version, where the vendor has one."""
    cmds = {"hackrf": ("hackrf_info", []), "lime": ("LimeUtil", ["--info"]),
            "bladerf": ("bladeRF-cli", ["-e", "version"]), "airspy": ("airspy_info", []),
            "airspyhf": ("airspyhf_info", [])}
    if driver not in cmds:
        return None
    name, args = cmds[driver]
    tool = find_tool(name)
    return [tool, *args] if tool else None
