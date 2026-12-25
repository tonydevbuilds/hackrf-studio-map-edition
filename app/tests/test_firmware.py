"""Firmware tab logic (no radio needed)."""
import io
import os
import sys
import tarfile
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hackrf_studio import firmware as fw  # noqa: E402

INFO = """hackrf_info version: 2024.02.1
libhackrf version: 2024.02.1 (0.9)
Found HackRF
Index: 0
Serial number: 0000000000000000a06063c8234e925f
Board ID Number: 2 (HackRF One)
Firmware Version: 2024.02.1 (API:1.08)
Part ID Number: 0xa000cb3c 0x004f4762
Hardware Revision: r9
"""


def test_parse_hackrf_info():
    i = fw.parse_hackrf_info(INFO)
    assert i.found and i.board == "HackRF One" and i.firmware == "2024.02.1" and i.api == "1.08"
    assert i.serial.endswith("925f")
    assert not fw.parse_hackrf_info("hackrf_info version: x\nNo HackRF boards found.").found
    assert "No HackRF" in fw.parse_hackrf_info("No HackRF boards found.").error


def test_versions():
    assert fw.is_newer("v2026.01.3", "2024.02.1")
    assert not fw.is_newer("2024.02.1", "2024.02.1")
    assert fw.is_newer("2024.02.1", "git-1a2b3c4")          # a home-built firmware sorts lowest


def test_pick_asset_and_extract():
    data = {"tag_name": "v2026.01.3", "html_url": "u", "assets": [
        {"name": "hackrf-2026.01.3.zip", "browser_download_url": "z", "size": 1},
        {"name": "hackrf-2026.01.3.tar.xz", "browser_download_url": "x", "size": 2}]}
    r = fw.pick_release_asset(data)
    assert r.version == "2026.01.3" and r.url == "x"
    assert fw.pick_release_asset({"tag_name": "v1", "assets": []}) is None
    d = tempfile.mkdtemp()
    pkg = os.path.join(d, "hackrf-2026.01.3.tar.xz")
    with tarfile.open(pkg, "w:xz") as t:
        for name, size in (("hackrf_one_usb.bin", 40000), ("hackrf_pro_usb.bin", 50000), ("tiny_usb.bin", 10)):
            ti = tarfile.TarInfo(f"hackrf-2026.01.3/firmware-bin/{name}")
            ti.size = size
            t.addfile(ti, io.BytesIO(b"\x01" * size))
    out = fw.extract_firmware(pkg, "HackRF One", d)
    assert os.path.basename(out) == "hackrf_one_usb.bin" and os.path.getsize(out) == 40000
    assert os.path.basename(fw.extract_firmware(pkg, "HackRF Pro", d)) == "hackrf_pro_usb.bin"
    for bad in ("Jawbreaker", "rad1o"):
        try:
            fw.extract_firmware(pkg, bad, d)
            raise AssertionError("should refuse")
        except RuntimeError:
            pass


def test_every_radio_has_a_plan():
    from hackrf_studio import radios
    for r in radios.RADIOS:
        assert r.driver in fw.PLANS, r.driver
        p = fw.PLANS[r.driver]
        assert p.steps and p.how in ("auto", "file", "steps", "none")


def test_write_commands(monkeypatch=None):
    real = fw.find_tool
    fw.find_tool = lambda name: f"/x/{name}"
    try:
        assert fw.write_command("hackrf", "f.bin") == ["/x/hackrf_spiflash", "-w", "f.bin"]
        assert fw.write_command("lime") == ["/x/LimeUtil", "--update"]
        assert fw.write_command("bladerf", "a.img") == ["/x/bladeRF-cli", "--flash-firmware", "a.img"]
        assert fw.write_command("airspy", "a.bin") == ["/x/airspy_spiflash", "-w", "a.bin"]
        for manual in ("plutosdr", "rtlsdr", "sdrplay", "airspyhf"):
            try:
                fw.write_command(manual)
                raise AssertionError(manual)
            except RuntimeError:
                pass
    finally:
        fw.find_tool = real


def test_tab_builds():
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from hackrf_studio.firmware_view import FirmwareView
    v = FirmwareView()
    for i in range(v.radio.count()):
        v.radio.setCurrentIndex(i)
        app.processEvents()
    v.radio.setCurrentIndex(v.radio.findData("rtlsdr"))
    assert "Nothing to update" in v.status.text() and not v.btn_update.isEnabled()
    busy = []
    v.busyChanged.connect(busy.append)
    v._on_done("check", "HackRF One: firmware 2024.02.1 is up to date")
    assert busy == [False] and "up to date" in v.status.text()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("all passed")
