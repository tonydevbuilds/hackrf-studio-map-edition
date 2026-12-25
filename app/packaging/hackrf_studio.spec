# PyInstaller spec for a portable, one-folder Windows build of HackRF Studio.
# Build from the repo root inside the hackrf-studio conda env:
#     pyinstaller --noconfirm --clean packaging\hackrf_studio.spec
# (tools\build_exe.bat does all of this.)
import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
prefix = sys.prefix
lib_bin = os.path.join(prefix, "Library", "bin")          # conda on Windows
lib_dir = os.path.join(prefix, "Library", "lib")
if not os.path.isdir(lib_bin):                              # conda on Linux/macOS
    lib_bin = os.path.join(prefix, "lib")
    lib_dir = os.path.join(prefix, "lib")

binaries = []
# SoapySDR plugin modules (HackRFSupport) keep their relative folder so the
# launcher can point SOAPY_SDR_PLUGIN_PATH at them.
for mod_dir in glob.glob(os.path.join(lib_dir, "SoapySDR", "modules*")):
    for f in glob.glob(os.path.join(mod_dir, "*")):
        if f.lower().endswith((".dll", ".so", ".dylib")):
            binaries.append((f, os.path.join("lib", "SoapySDR", os.path.basename(mod_dir))))
# Libraries the HackRF module needs (PyInstaller also follows DLL imports).
for pattern in ("SoapySDR*.dll", "hackrf*.dll", "libusb-1.0*.dll", "libwinpthread*.dll", "pthread*.dll",
                "fftw3*.dll", "libfftw3*.dll",
                # other radios' driver libraries (0.6)
                "rtlsdr*.dll", "librtlsdr*.dll", "airspy*.dll", "libairspy*.dll", "airspyhf*.dll",
                "libairspyhf*.dll", "LimeSuite*.dll", "libLimeSuite*.dll", "libiio*.dll", "iio*.dll",
                "libad9361*.dll", "ad9361*.dll", "bladeRF*.dll", "libbladeRF*.dll", "libxml2*.dll",
                "libserialport*.dll", "zlib*.dll", "libiconv*.dll", "charset*.dll"):
    for f in glob.glob(os.path.join(lib_bin, pattern)):
        binaries.append((f, "."))
# hackrf_info.exe is handy for checking the radio on a new PC.
# Firmware tab: the vendors' own tools read and write radio firmware (whichever the conda env has).
for tool in ("hackrf_info.exe", "hackrf_spiflash.exe", "LimeUtil.exe", "bladeRF-cli.exe",
             "airspy_info.exe", "airspy_spiflash.exe", "airspyhf_info.exe"):
    p = os.path.join(lib_bin, tool)
    if os.path.exists(p):
        binaries.append((p, "tools"))
# hackrf_sweep runs the Band survey; it sits next to the DLLs it needs.
for tool in ("hackrf_sweep.exe", "hackrf_sweep"):
    p = os.path.join(lib_bin, tool)
    if os.path.exists(p):
        binaries.append((p, "."))

datas = [
    (os.path.join(ROOT, "hackrf_studio", "presets.json"), "hackrf_studio"),
    (os.path.join(ROOT, "hackrf_studio", "us_stations.json.gz"), "hackrf_studio"),
    (os.path.join(ROOT, "hackrf_studio", "web"), os.path.join("hackrf_studio", "web")),
    (os.path.join(ROOT, "hackrf_studio", "gnuradio"), os.path.join("hackrf_studio", "gnuradio")),
]

# ---- GPU edition (HACKRF_EDITION=gpu): CuPy + the CUDA libraries it needs ----------------
GPU = os.environ.get("HACKRF_EDITION", "").lower() == "gpu"
APP = "HackRF Studio 2 GPU" if GPU else "HackRF Studio 2"
gpu_hidden = []
if GPU:
    import json
    from PyInstaller.utils.hooks import collect_all
    # nvmath: conda-forge's CuPy 14.3+ does its FFTs through nvmath-python's cuFFT bindings
    # (0.10.0 shipped without it: "No module named 'nvmath.bindings.cycufft'"), and CuPy/nvmath import
    # cuda.core, whose _build_info extension 0.11.0 shipped without ("This cuda.core has not been built").
    # OpenGL (PyOpenGL): the 3D waterfall is drawn by the graphics card (wf3d.py); without it the app
    # fell back to a flat 2.5D drawing on every PC (0.9-2.1).
    for pkg in ("cupy", "cupyx", "cupy_backends", "fastrlock", "cuda.bindings", "cuda.pathfinder", "cuda.core", "nvmath",
                "OpenGL"):
        try:
            d, b, h = collect_all(pkg)
        except Exception as e:  # noqa: BLE001
            print("collect_all", pkg, "failed:", e)
            continue
        datas += d
        binaries += b
        gpu_hidden += h
    gpu_hidden += ["graphlib"]          # stdlib module CuPy imports lazily
    gpu_hidden += ["pyqtgraph.opengl", "hackrf_studio.wf3d"]   # the 3D waterfall
    # Modules CuPy's compiled code imports by name (nvmath.*, cuda.bindings.*): bundle them and list
    # them for the bundle's --self-test, so a missing one fails the build instead of the user's PC.
    import re, importlib, importlib.util
    lazy = set()
    try:
        import cupy as _cp
        roots = [os.path.dirname(_cp.__file__)]
        # cuda.core too (0.11.0 lacked its _build_info). Not all of nvmath: its device/sparse/linalg parts
        # load libraries (mathdx, cuBLASLt) this app never bundles or uses.
        for extra in ("cuda.core",):
            try:
                roots.append(os.path.dirname(importlib.import_module(extra).__file__))
            except Exception as e:  # noqa: BLE001
                print("lazy-import scan: can't import", extra, e)
        for dp, _dn, fns in (w for r in roots for w in os.walk(r)):
            for fn in fns:
                if fn.endswith((".py", ".pyd", ".so")):
                    with open(os.path.join(dp, fn), "rb") as f:
                        data = f.read()
                    for m in re.findall(rb"(?:nvmath|cuda\.(?:bindings|core|pathfinder))(?:\.[A-Za-z_]\w*)*", data):
                        name = m.decode()
                        try:
                            if importlib.util.find_spec(name) is not None:
                                lazy.add(name)
                        except Exception:  # noqa: BLE001 - parent package missing, or not a module
                            pass
    except Exception as e:  # noqa: BLE001
        print("lazy-import scan failed:", e)
    print("CuPy lazy imports:", sorted(lazy))
    gpu_hidden += sorted(lazy)
    lazy_txt = os.path.join(ROOT, "build", "gpu_modules.txt")
    os.makedirs(os.path.dirname(lazy_txt), exist_ok=True)
    with open(lazy_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(lazy)) + "\n")
    datas.append((lazy_txt, "."))
    gpu_hidden += ["pynvml"]            # nvidia-ml-py: the status bar's GPU load monitor (optional)
    # CUDA runtime, cuFFT, NVRTC (+ nvJitLink) DLLs into cuda/bin, their headers into cuda/include
    # (CuPy compiles its GPU kernels at run time and needs the headers for that).
    cuda_pkgs = ("cuda-nvrtc", "libcufft", "cuda-cudart", "libnvjitlink", "cuda-cudart-dev", "cuda-crt-dev",
                 "cuda-cudart_", "cuda-cudart-dev_", "cuda-crt-dev_", "cuda-cccl")
    for meta in glob.glob(os.path.join(prefix, "conda-meta", "*.json")):
        name = os.path.basename(meta).rsplit("-", 2)[0]
        if not any(name == p or name.startswith(p) for p in cuda_pkgs):
            continue
        with open(meta, encoding="utf-8") as f:
            files = json.load(f).get("files", [])
        for rel in files:
            src = os.path.join(prefix, rel)
            r = rel.replace("\\", "/")
            if r.lower().startswith("library/bin/") and r.lower().endswith(".dll"):
                binaries.append((src, os.path.join("cuda", "bin")))
            elif r.lower().startswith("library/include/") and os.path.isfile(src):
                sub = os.path.dirname(r[len("library/include/"):])
                datas.append((src, os.path.join("cuda", "include", sub)))
    edition_txt = os.path.join(ROOT, "build", "edition.txt")
    os.makedirs(os.path.dirname(edition_txt), exist_ok=True)
    with open(edition_txt, "w", encoding="utf-8") as f:
        f.write("gpu\n")
    datas.append((edition_txt, "."))

a = Analysis(
    [os.path.join(ROOT, "packaging", "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=["encodings.utf_16_le", "encodings.utf_16", "encodings.utf_32_le", "SoapySDR", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineCore",
                   "sounddevice", "scipy.signal", "scipy.special", "scipy.ndimage", "openpyxl",
                   "hackrf_studio.fpv", "hackrf_studio.decoders.ble", "hackrf_studio.decoders.wifi",
                   "hackrf_studio.decoders.remoteid", "hackrf_studio.firmware", "hackrf_studio.firmware_view", "hackrf_studio.drones", "hackrf_studio.avi",
                   "hackrf_studio.fpvscan", "hackrf_studio.decoders.lrpt", "hackrf_studio.decoders.lrpt_demod",
                   "hackrf_studio.decoders.lrpt_fec", "hackrf_studio.decoders.lrpt_jpeg",
                   "hackrf_studio.decoders.lrpt_link", "hackrf_studio.decoders.lora",
                   "hackrf_studio.decoders.meshtastic", "hackrf_studio.weather_view", "hackrf_studio.satpass",
                   "hackrf_studio.lora_view", "hackrf_studio.alerts", "hackrf_studio.alerts_view",
                   "hackrf_studio.recordings_view", "hackrf_studio.gps", "hackrf_studio.heatmap",
                   "sgp4.api", "sgp4.model", "serial", "serial.tools.list_ports", "PySide6.QtPositioning",
                   "hackrf_studio.radios", "hackrf_studio.decoders.ism", "hackrf_studio.decoders.ism_proto",
                   "hackrf_studio.decoders.ism_tx", "hackrf_studio.sensors_view", "hackrf_studio.decoders.sonde",
                   "hackrf_studio.decoders.sonde_fec", "hackrf_studio.decoders.sonde_rs41",
                   "hackrf_studio.decoders.sonde_lms6", "hackrf_studio.sonde_view", "hackrf_studio.decoders.acars",
                   "hackrf_studio.decoders.acars_labels", "hackrf_studio.acars_view", "hackrf_studio.webremote",
                   "hackrf_studio.remote_view", "hackrf_studio.decoders.p25", "hackrf_studio.trunk_view",
                   "hackrf_studio.decoders.eot", "hackrf_studio.decoders.activity", "hackrf_studio.decoders.rxqueue",
                   "hackrf_studio.railroad", "hackrf_studio.rail_view", "hackrf_studio.camfinder",
                   "hackrf_studio.camfinder_view", "hackrf_studio.replay", "hackrf_studio.scrubback",
                   "hackrf_studio.sigid", "hackrf_studio.decoders.trunk_fsk", "hackrf_studio.decoders.smartnet",
                   "hackrf_studio.decoders.edacs", "hackrf_studio.decoders.ltr", "hackrf_studio.decoders.mpt1327",
                   "hackrf_studio.decoders.dmr", "hackrf_studio.decoders.nxdn", "hackrf_studio.decoders.tetra",
                   "hackrf_studio.decoders.imbe", "hackrf_studio.decoders.imbe_tables",
                   "hackrf_studio.decoders.p25_voice", "hackrf_studio.scanlib", "hackrf_studio.sentinel_import",
                   "hackrf_studio.trunkscan", "hackrf_studio.trunkscan_view", "hackrf_studio.accel",
                   "hackrf_studio.edition", "hackrf_studio.decoders.meters", "hackrf_studio.meters_view",
                   "hackrf_studio.sysmon", "hackrf_studio.monitor_view", "psutil"] + gpu_hidden,
    excludes=["tkinter", "matplotlib", "PyQt5", "PyQt6", "IPython", "pytest"],
    noarchive=False,
)
# Drop Qt modules the app never uses (3D, charts, QML controls...).
# QtWebEngine still needs Qml/Quick/QmlModels, WebChannel, Positioning and Network, and the
# Digital TV player needs Multimedia (with its FFmpeg backend).
_UNUSED_QT = (
    "3d", "quick3d", "charts", "datavisualization", "graphs", "spatialaudio",
    "location", "pdf", "labs", "designer", "sensors", "serialport", "serialbus", "bluetooth",
    "nfc", "remoteobjects", "scxml", "statemachine", "texttospeech", "virtualkeyboard",
    "quickcontrols2", "quicktest", "quickdialogs", "quicklayouts", "quicktimeline",
    "quickeffects", "quickparticles", "quickshapes", "quickvectorimage",
    "shadertools", "httpserver", "protobuf", "grpc", "uitools", "help", "sql", "test",
    "qmllocalstorage", "qmlxmllistmodel", "qmlnetwork", "qmldesignsupport", "lottie",
    "wayland", "eglfs", "webview", "networkauth", "concurrent", "xml",
)


def _keep(dest: str) -> bool:
    d = dest.replace("\\", "/").lower()
    if "pyside6" not in d:
        return True
    name = d.rsplit("/", 1)[-1]
    if "/qml/" in d:          # QML import plugins: WebEngine widgets need none
        return False
    if "/translations/" in d:  # keep English only (Chromium falls back to en-US)
        return "en-us" in name or name.startswith("qtwebengine_en") or name.endswith("_en.qm")
    stem = name.replace("libqt6", "").replace("qt6", "").replace("qt", "", 1)
    return not any(stem.startswith(u) for u in _UNUSED_QT)


a.binaries = [b for b in a.binaries if _keep(b[0])]
a.datas = [d for d in a.datas if _keep(d[0])]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP,
    icon=os.path.join(ROOT, "packaging", "hackrf_studio.ico"),
    console=False,
    disable_windowed_traceback=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=APP)
