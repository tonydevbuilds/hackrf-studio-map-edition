"""What the desktop icons run (with pythonw, so there is no black window). See hackrf_studio/launch.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from hackrf_studio.launch import run
    code = run(sys.argv[1:])
except Exception:  # noqa: BLE001 - there is no window to print to, so say it in a box
    import ctypes
    import traceback
    ctypes.windll.user32.MessageBoxW(None, "It could not start. Send Claude a picture of this box.\n\n"
                                     + traceback.format_exc()[-1200:], "HackRF Studio Map Edition", 0x10)
    code = 1
sys.exit(code)
