"""Entry point for the standalone (PyInstaller) build of HackRF Studio 2."""
import os
import sys
import traceback


def _setup_frozen_paths():
    # The windowed .exe has no console: sys.stdout/stderr are None, and a library that writes
    # to them directly (sys.stderr.write, faulthandler, logging) would raise.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    # Make SoapySDR load the HackRF module bundled with the app, not one from
    # wherever it was built.
    mod_dirs = []
    soapy_lib = os.path.join(base, "lib", "SoapySDR")
    if os.path.isdir(soapy_lib):
        mod_dirs = [os.path.join(soapy_lib, d) for d in os.listdir(soapy_lib)
                    if d.startswith("modules")]
    os.environ["SOAPY_SDR_ROOT"] = base
    if mod_dirs:
        os.environ["SOAPY_SDR_PLUGIN_PATH"] = os.pathsep.join(mod_dirs)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(base)
    os.environ["PATH"] = base + os.pathsep + os.environ.get("PATH", "")
    # GPU edition: CuPy finds the bundled CUDA libraries and headers through CUDA_PATH
    cuda = os.path.join(base, "cuda")
    if os.path.isdir(cuda):
        os.environ["CUDA_PATH"] = cuda
        os.environ.pop("CONDA_PREFIX", None)        # never the build machine's CUDA
        cbin = os.path.join(cuda, "bin")
        if hasattr(os, "add_dll_directory") and os.path.isdir(cbin):
            os.add_dll_directory(cbin)
        os.environ["PATH"] = cbin + os.pathsep + os.environ["PATH"]
        # compiled GPU kernels are kept between runs
        os.environ.setdefault("CUPY_CACHE_DIR", os.path.join(
            os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "HackRF Studio", "cupy_cache"))


def _is_gpu_edition() -> bool:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    try:
        with open(os.path.join(base, "edition.txt"), encoding="utf-8") as f:
            return f.read().strip().lower() == "gpu"
    except OSError:
        return False


def _report_crash():
    text = traceback.format_exc()
    advice = ""
    try:                             # a half-copied update is the likeliest reason not to start
        from hackrf_studio import updater
        r = updater.check_last_update()
        if r is not None and r.status != "ok":
            advice = "\n\n" + updater.describe_problem(r) + "\n" + updater.RELEASES_PAGE
    except Exception:  # noqa: BLE001 - the update code may be what's broken
        pass
    try:
        d = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "HackRF Studio")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "crash-2-gpu.log" if _is_gpu_edition() else "crash-2.log"), "w",
                  encoding="utf-8") as f:
            f.write(text)
    except OSError:
        pass
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text[-1500:] + advice, "HackRF Studio 2 failed to start", 0x10)
    elif sys.stderr is not None:
        sys.stderr.write(text)


def _self_test(out_path: str) -> int:
    """Checks the bundle has everything (used by the release build). Writes a report."""
    lines, ok = [], True
    # written as it goes, so a hard crash (a bad DLL) still shows which check it was in
    import faulthandler
    live = open(out_path + ".progress", "w", encoding="utf-8")
    faulthandler.enable(live)

    def check(name, fn, required=True):
        nonlocal ok
        live.write(f"...  {name}\n")
        live.flush()
        try:
            lines.append(f"ok   {name}: {fn()}")
        except Exception as e:  # noqa: BLE001
            if required:
                ok = False
            lines.append(f"{'FAIL' if required else 'WARN'} {name}: {type(e).__name__}: {e}")
        live.write(lines[-1] + "\n")
        live.flush()

    def soapy():
        import SoapySDR
        mods = SoapySDR.listModules()
        hack = [m for m in mods if "hackrf" in os.path.basename(m).lower()]
        if not hack:
            raise RuntimeError(f"HackRF module not found in {mods}")
        err = SoapySDR.loadModule(hack[0])
        if err:
            raise RuntimeError(err)
        SoapySDR.Device.enumerate("driver=hackrf")  # no device needed, must not raise
        return hack[0]

    def adsb():
        from hackrf_studio import adsb as a
        t = a.AdsbTracker()
        t.handle(bytes.fromhex("8D4840D6202CC371C32CE0576098"), 0)
        cs = t.snapshot(now=0)[0]["callsign"]
        assert cs == "KLM1023", cs
        return cs

    def decoders():
        import importlib
        for m in ("aprs", "morse", "rds", "same", "tones"):
            importlib.import_module(f"hackrf_studio.decoders.{m}")
        from hackrf_studio.decoders import ais
        from hackrf_studio.decoders.hub import DecoderHub
        DecoderHub()
        m = ais.parse_ais(ais.encode_static(366123456, "SELF TEST", "W1AW", 70, "HOME"))
        assert m["name"] == "SELF TEST", m
        return "RDS, APRS, AIS, SAME, tones, Morse"

    def drones():
        from hackrf_studio.decoders import ble, remoteid, wifi
        from hackrf_studio import avi, drones as dr, fpv, fpvscan
        assert fpvscan.FpvAutoScan([("F4", 5800e6)]).sweep_channels() == [("F4", 5800e6)]
        msg = remoteid.encode_basic_id("SELFTEST0001")
        got = remoteid.from_ble_adv_data(remoteid.ble_adv_data(msg))
        assert got and got[0]["uas_id"] == "SELFTEST0001", got
        dr.RemoteIdReceiver()
        assert ble.ADV_CHANNELS and hasattr(wifi, "WifiReceiver") and fpv.BANDS and avi.MjpegAviWriter
        return f"Remote ID, Bluetooth, Wi-Fi, FPV video ({sum(len(c) for c in fpv.BANDS.values())} channels)"

    def v05():
        import numpy as np
        from hackrf_studio import satpass
        from hackrf_studio.decoders import lora, lrpt, meshtastic as M
        from hackrf_studio.heatmap import HeatLogger
        from hackrf_studio.gps import NmeaParser
        assert satpass.have_sgp4(), "sgp4 missing"
        ch = {64: np.full((8, 1568), 100, np.uint8)}
        assert lrpt.lrpt_modulate(ch, 2e6, snr_db=None, lead_s=0.1, tail_s=0.1).size > 0
        raw = M.build_packet(1, 0xFFFFFFFF, 7, 1, b"hi")
        assert M.decode_packet(raw)["text"] == "hi"
        assert lora.LoraReceiver(2e6, [{"freq_offset": 3e5, "sf": 11, "bw": 250e3, "label": "t"}], threaded=False)
        assert NmeaParser().feed("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47")
        HeatLogger(1e8, 2e5).add(1.0, 2.0, -40.0)
        try:
            import serial
            gps = f"pyserial {serial.VERSION}"
        except ImportError:
            gps = "no pyserial"
        return f"weather satellites, LoRa/Meshtastic, GPS ({gps}), heat map"

    def radios():
        import SoapySDR
        mods = " ".join(SoapySDR.listModules()).lower()
        want = {"rtlsdr": "RTL-SDR", "airspysupport": "Airspy", "airspyhf": "Airspy HF+", "lms7": "LimeSDR",
                "plutosdr": "Pluto", "bladerf": "bladeRF"}
        have = [name for key, name in want.items() if key in mods]
        missing = [name for key, name in want.items() if key not in mods]
        for drv in ("rtlsdr", "airspy", "plutosdr"):
            SoapySDR.Device.enumerate(f"driver={drv}")   # no device needed, must not raise
        if missing:
            raise RuntimeError(f"have {have}, missing {missing}")
        return ", ".join(have)

    def v06():
        from hackrf_studio import radios as R, webremote
        from hackrf_studio.decoders import acars, ism, sonde
        assert ism.demo_burst(1e6, 0).size > 0
        c, fs, ch = sonde.plan_tuning([{"type": "search", "band": "400"}])
        assert (c, fs) == (403e6, 8e6), (c, fs)
        acars.AcarsTracker()
        assert R.tab_reason(R.BY_DRIVER["rtlsdr"], "fpv")
        base = os.path.dirname(webremote.__file__)
        for f in ("remote.html", "remote.js", "remote.css", "remote_map.html", "remote_map.js"):
            if not os.path.exists(os.path.join(base, "web", f)):
                raise FileNotFoundError(f)
        return "433/915 MHz sensors, weather balloons, ACARS, phone remote, other radios"

    def v07():
        import numpy as np
        from hackrf_studio import camfinder, railroad, replay, scrubback, sigid
        from hackrf_studio.decoders import activity, eot, p25
        assert p25.parse_tsbk(p25.tsbk_group_grant(1001, 7, p25.channel_id(1, 2)))["talkgroup"] == 1001
        assert eot.sim_burst(48e3, 0).size and railroad.aar_freq(53) == 160.905e6
        assert activity.KINDS and camfinder.oui_lookup is not None and replay.DECODERS
        from hackrf_studio import autotune, grc, hotspots
        assert len(grc.library()) >= 2, "GNU Radio flowgraphs not bundled"
        from PySide6 import QtMultimedia
        assert QtMultimedia.QMediaFormat().supportedFileFormats(QtMultimedia.QMediaFormat.Decode), \
            "Qt Multimedia has no FFmpeg backend (Digital TV player)"
        assert hotspots.security(b"", 0)["open"] and hotspots.channel_freq(36) == 5180e6
        assert autotune.strongest(np.r_[np.full(300, -100.0), np.full(20, -50.0), np.full(700, -100.0)],
                                  100e6, 2e6) is not None
        b = scrubback.ScrubBuffer(minutes=1, iq_seconds=1)
        b.push(np.full(256, -80.0), 100e6, 2e6)
        t = np.arange(20000) / 2e6
        r = sigid.identify(np.exp(2j * np.pi * 1e4 * t).astype(np.complex64), 2e6, 100e6)
        return f"P25 trunking, EOT/railroad, activity, camera finder, replay, history, identifier ({r['modulation']})"

    def v08():
        from hackrf_studio import scanlib, sentinel_import, trunkscan
        from hackrf_studio.decoders import imbe, p25_voice
        assert scanlib.ScanDatabase and sentinel_import.parse_hpd and p25_voice.P25VoiceReceiver
        names = trunkscan.available_protocols()
        assert len(imbe.ImbeDecoder().decode(imbe.silence_frame())) == 160
        from hackrf_studio import usdata
        assert len(usdata.Stations().rows) > 50000 and usdata.ready_lists()
        return "trunk scanner, US list, P25 voice, protocols: " + ", ".join(str(n) for n in names)

    def meters():
        from hackrf_studio.decoders import meters as M
        msg = M.parse_scm(M.encode_scm(12345678, 7, 4321))
        assert msg and msg["id"] == 12345678 and msg["consumption"] == 4321
        assert M.parse_r900_digits(M.encode_r900(1524662813, 77))["consumption"] == 77
        c, fs, _ch = M.plan_tuning([2e6, 10e6, 12.5e6])
        assert (c, fs) == (915e6, 12.5e6), (c, fs)
        M.MeterReceiver(fs, c, threaded=False).close()
        return "utility meters (ERT SCM/SCM+/IDM, Neptune R900)"

    def sweep():
        from hackrf_studio.survey import find_hackrf_sweep
        p = find_hackrf_sweep()
        if not p:
            raise FileNotFoundError("hackrf_sweep")
        return p

    def data():
        import hackrf_studio
        base = os.path.dirname(hackrf_studio.__file__)
        for rel in ("presets.json", "us_stations.json.gz", os.path.join("web", "map.html"), os.path.join("web", "mappack.js"),
                    os.path.join("web", "app_icon.png"),
                    os.path.join("web", "leaflet", "leaflet.js")):
            if not os.path.exists(os.path.join(base, rel)):
                raise FileNotFoundError(rel)
        return base

    check("numpy/scipy", lambda: __import__("scipy.signal").__version__)
    check("sounddevice", lambda: __import__("sounddevice").__version__)
    check("SoapySDR + HackRF module", soapy)
    check("Qt WebEngine", lambda: __import__("PySide6.QtWebEngineWidgets").__version__)
    check("ADS-B decoder", adsb)
    check("decoders", decoders)
    check("drones and FPV video", drones)
    check("0.5 features", v05)
    check("other radios' drivers", radios, required=False)
    check("0.6 features", v06)
    check("0.7 features", v07)
    check("0.8 trunk scanner", v08)
    check("utility meters", meters)
    check("hackrf_sweep (band survey)", sweep, required=False)
    check("openpyxl (Excel import/export)", lambda: __import__("openpyxl").__version__)
    check("data files", data)

    def gpu_paths():
        # every GPU code path, run on numpy, must match the processor's results
        from hackrf_studio import accel
        import numpy as np
        from hackrf_studio import dsp
        from hackrf_studio.decoders.acars import Channelizer
        accel.use_fake_gpu(True)
        try:
            rng = np.random.default_rng(0)
            x = (rng.standard_normal(400384) + 1j * rng.standard_normal(400384)).astype(np.complex64)
            a, b = Channelizer(20e6, [1e6, -3e6], force="cpu"), Channelizer(20e6, [1e6, -3e6], force="gpu")
            ya, yb = a.process(x), b.process(x)
            err = float(np.max(np.abs(ya - yb)) / np.max(np.abs(ya)))
            d1, d2 = dsp.Demodulator(20e6, "WFM", 2e6, force="cpu"), dsp.Demodulator(20e6, "WFM", 2e6, force="gpu")
            e2 = float(np.max(np.abs(d1.process(x) - d2.process(x))))
            if err > 1e-4 or e2 > 2e-2:
                raise RuntimeError(f"mismatch {err:.2g} {e2:.2g}")
            return f"match ({err:.1g}, {e2:.1g})"
        finally:
            accel.use_fake_gpu(False)
    check("GPU code paths", gpu_paths)

    def monitors_and_shortcuts():
        # status-bar load monitors and the desktop-icon script (nothing is created here)
        from hackrf_studio import edition, sysmon
        m = sysmon.CpuMonitor()
        m.sample()
        script = edition.shortcut_script(desktop=True)
        "x".encode("utf-16-le")        # the shortcut script is sent to PowerShell in UTF-16 (0.12.0 lacked it)
        if "GetFolderPath('Desktop')" not in script or edition.APP_NAME + ".lnk" not in script:
            raise RuntimeError("bad shortcut script")
        return f"CPU monitor via {m.source}, shortcuts for {edition.APP_NAME}"
    check("status-bar monitors, desktop icon", monitors_and_shortcuts)

    if _is_gpu_edition():
        def cuda_bundle():
            base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
            import glob
            cb = os.path.join(base, "cuda", "bin")
            need = ("cufft64_*.dll", "nvrtc64_*.dll", "cudart64_*.dll")
            missing = [n for n in need if not glob.glob(os.path.join(cb, n))]
            if missing:
                raise RuntimeError(f"missing in cuda/bin: {missing}")
            if not os.path.isfile(os.path.join(base, "cuda", "include", "cuda_runtime.h")):
                raise RuntimeError("CUDA headers missing")
            import cupy
            import importlib
            import importlib.util
            # every module CuPy imports by name at run time (listed when the bundle was built)
            mods = ["cupy.fft", "cupy.cuda.cufft", "cuda.core"]
            lst = os.path.join(base, "gpu_modules.txt")
            if os.path.isfile(lst):
                with open(lst, encoding="utf-8") as f:
                    mods += [ln.strip() for ln in f if ln.strip()]
            gone = []
            for m in mods:
                try:
                    if importlib.util.find_spec(m) is None:
                        gone.append(m)
                except ModuleNotFoundError:
                    gone.append(m)
                except Exception as e:  # noqa: BLE001 - a parent package that loads an unbundled library
                    gone.append(f"{m} ({type(e).__name__}: {str(e)[:120]})")
            if gone:
                raise RuntimeError(f"modules missing from the bundle: {gone}")
            # A module can be present but broken (0.11.0: cuda.core without its _build_info
            # extension), so really import the ones CuPy's FFT path needs. The build server has
            # no NVIDIA driver, so an error about the driver itself is expected and allowed.
            broken = []
            for m in ("cupy.fft", "cuda.core", "nvmath.bindings.cycufft", "nvmath.fft"):
                try:
                    importlib.import_module(m)
                except Exception as e:  # noqa: BLE001
                    msg = f"{type(e).__name__}: {e}"
                    if not any(k in msg.lower() for k in ("nvcuda", "driver", "libcuda")):
                        broken.append(f"{m} ({msg[:200]})")
            if broken:
                raise RuntimeError(f"modules that don't import: {broken}")
            return f"CuPy {cupy.__version__}, CUDA libraries and {len(mods)} lazy modules bundled"
        check("CuPy and CUDA libraries", cuda_bundle)

        def gl_bundle():
            import OpenGL
            from OpenGL import GL  # noqa: F401 - loads opengl32.dll; no context is needed for that
            from hackrf_studio import wf3d
            if not wf3d.HAVE_GL:
                raise RuntimeError("hackrf_studio.wf3d couldn't load OpenGL")
            return f"PyOpenGL {OpenGL.__version__} (3D waterfall on the graphics card)"
        check("OpenGL for the 3D waterfall", gl_bundle)

        def gpu_device():
            from hackrf_studio import accel
            i = accel.info()
            if not i.ok:
                raise RuntimeError(i.reason)
            return f"{i.name}, {i.cores} cores, CUDA {i.cuda}"
        check("NVIDIA card (none on the build server)", gpu_device, required=False)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        _setup_frozen_paths()
    else:  # running from source: make the package importable
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if "--self-test" in sys.argv:
        i = sys.argv.index("--self-test")
        out = sys.argv[i + 1] if i + 1 < len(sys.argv) else "self-test.txt"
        sys.exit(_self_test(out))
    if "--gpu-benchmark" in sys.argv:
        # times every job on the GPU and the processor and writes what it picked
        i = sys.argv.index("--gpu-benchmark")
        out = sys.argv[i + 1] if i + 1 < len(sys.argv) else "gpu-benchmark.txt"
        from hackrf_studio import accel
        inf = accel.info()
        t = accel.Tuner(use_cache=False)
        t.run()
        with open(out, "w", encoding="utf-8") as f:
            f.write(f"{inf}\n{accel.summary()}\n" + "\n".join(t.log) + "\n")
        sys.exit(0)
    try:
        from hackrf_studio.app import main
        main()
    except SystemExit:
        raise
    except Exception:
        _report_crash()
        sys.exit(1)
