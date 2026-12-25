"""Run by Universal Radio Hacker's own Python: start it with a recording already open, at its real sample rate.

Its command line takes no file, so this adds one once its window exists. Only urh and the standard library here.
"""
import sys


def main():
    path, rate, freq = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    sys.argv = sys.argv[:1]
    from urh.util import util
    util.set_shared_library_path()
    from PyQt6.QtCore import QTimer
    from urh import main as urh_main
    from urh.controller.MainController import MainController

    build = MainController.__init__

    def build_then_open(self, *args, **kwargs):
        build(self, *args, **kwargs)

        def open_it():
            try:
                conf = self.project_manager.device_conf
                if rate:
                    conf["sample_rate"] = rate
                if freq:
                    conf["frequency"] = freq
                if path:
                    self.add_files([path], enforce_sample_rate=rate or None)
            finally:
                if sys.stdout:
                    print("RADIOHACKER-READY", flush=True)          # the window is up: HackRF Studio stops waiting
        QTimer.singleShot(0, open_it)

    MainController.__init__ = build_then_open
    urh_main.main()


if __name__ == "__main__":
    main()
