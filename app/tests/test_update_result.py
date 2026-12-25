"""A failed or misplaced update is never silent: the result is checked on the next start."""
import base64
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")

from hackrf_studio import edition, updater  # noqa: E402


class Patch:
    """Sets attributes and environment variables, and puts them back."""
    def __init__(self):
        self.undo = []

    def set(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def __enter__(self):
        self.env = dict(os.environ)
        self.tmp = tempfile.mkdtemp(prefix="hrs_test_")
        os.environ["APPDATA"] = os.path.join(self.tmp, "Zoë & Łukasz 山田", "AppData")
        self.dst = os.path.join(self.tmp, "Zoë & Łukasz 山田", "HackRF Studio")
        self.new = os.path.join(self.tmp, "unpacked", "HackRF Studio")
        for d in (self.dst, self.new):
            os.makedirs(d)
        self.set(updater, "app_dir", lambda: self.dst)
        return self

    def __exit__(self, *exc):
        for obj, name, value in reversed(self.undo):
            setattr(obj, name, value)
        os.environ.clear()
        os.environ.update(self.env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def finished(self, code, expected="9.1.0", folder=None):
        """An update was started and robocopy ended with `code` (None: it never ended)."""
        updater.record_pending_update(expected, folder or self.dst, self.new)
        if code is not None:
            with open(updater._result_path(), "w", encoding="ascii") as f:
                f.write(f"{code}\n")

    def status(self, running):
        r = updater.check_last_update(running)
        return r and r.status


def test_no_update():
    with Patch() as p:
        assert p.status("9.1.0") is None
        p.finished(0)
        with open(updater._pending_path(), "w") as f:
            f.write("[half a fi")
        assert p.status("9.1.0") is None


def test_successful_copy():
    with Patch() as p:
        for code in (0, 1, 3, 7):                    # robocopy: below 8 = copied
            p.finished(code)
            assert p.status("9.1.0") == "ok"
        assert p.status("9.2.0") == "ok"             # a newer one was installed by hand since
        updater.clear_pending_update()
        assert p.status("9.1.0") is None


def test_failed_copy():
    with Patch() as p:
        for code in (8, 16):
            p.finished(code)
            r = updater.check_last_update("9.0.0")
            assert r.status == "failed" and r.code == code
            text = updater.describe_problem(r, "9.0.0")
            assert "9.1.0 failed" in text and "still running 9.0.0" in text and p.dst in text
        # the new .exe got through but files beside it didn't: the version alone looks fine
        assert p.status("9.1.0") == "incomplete"
        assert not r.can_retry_from_disk()
        open(os.path.join(p.new, updater.EXE_NAME), "w").close()
        assert r.can_retry_from_disk()


def test_version_mismatch():
    with Patch() as p:
        p.finished(1)
        assert p.status("9.0.0") == "mismatch"
        p.finished(1, folder=os.path.join(p.tmp, "other folder"))
        r = updater.check_last_update("9.0.0")
        assert r.status == "other_copy" and "other folder" in updater.describe_problem(r, "9.0.0")
        p.finished(None)                             # also clears the earlier result
        assert p.status("9.0.0") == p.status("9.1.0") == "unfinished"


def test_installer_records_the_update():
    with Patch() as p:
        ran = []
        p.set(updater.subprocess, "Popen", lambda cmd, **kw: ran.append((cmd, kw)))
        updater.launch_installer_and_quit(p.new, "9.1.0")
        (cmd, kw), = ran
        assert kw["env"]["HRS_RESULT"] == updater._result_path()
        with open(cmd[-1], encoding="ascii") as f:
            script = f.read()
        assert script.index("robocopy") < script.index('>"%HRS_RESULT%" echo %RC%') < script.index("start ")
        r = updater.check_last_update("9.0.0")
        assert (r.status, r.expected, r.folder, r.new_dir) == ("unfinished", "9.1.0", p.dst, p.new)

        def refuse(*a, **k):
            raise OSError("blocked")
        p.set(updater.subprocess, "Popen", refuse)
        try:
            updater.launch_installer_and_quit(p.new, "9.1.0")
            raise AssertionError("no error")
        except OSError:
            assert updater.check_last_update("9.0.0") is None


def test_real_script_on_windows():
    """Runs the real script: cmd, robocopy and the restart."""
    if os.name != "nt":
        return
    gone = subprocess.Popen(["cmd", "/c", "exit"])   # stands in for the app that has closed
    gone.wait()
    tool = os.path.join(os.environ["SystemRoot"], "System32", "whoami.exe")      # and this for the app
    for code_ok in (True, False):
        with Patch() as p:
            p.set(updater.os, "getpid", lambda: gone.pid)
            shutil.copy(tool, os.path.join(p.dst, updater.EXE_NAME))
            shutil.copy(tool, os.path.join(p.new, updater.EXE_NAME))
            with open(os.path.join(p.new, "new file.txt"), "w") as f:
                f.write("new")
            source = p.new if code_ok else p.new + " missing"
            updater.launch_installer_and_quit(source, "9.1.0")
            for _ in range(300):
                r = updater.check_last_update("9.1.0" if code_ok else "9.0.0")
                if r.code is not None:
                    break
                time.sleep(0.1)
            assert r.status == ("ok" if code_ok else "failed"), r
            assert os.path.exists(os.path.join(p.dst, "new file.txt")) == code_ok
            time.sleep(1)                            # let the restarted "app" and the script end


class FakeSettings(dict):
    def value(self, k, default=None, type=None):  # noqa: A002 - QSettings' name
        return self.get(k, default)

    def setValue(self, k, v):  # noqa: N802
        self[k] = v


def test_shortcut_to_another_copy():
    exe = "C:\\Apps\\Zoë 山田\\0.13\\" + edition.EXE_NAME
    old = "C:\\Apps\\0.10\\" + edition.EXE_NAME
    links = [("C:\\D\\a.lnk", old), ("C:\\D\\b.lnk", exe.upper()), ("C:\\D\\c.lnk", "C:\\Apps\\??\\x.exe")]
    out = "\r\n".join(" ".join(base64.b64encode(t.encode()).decode() for t in ln) for ln in links) + "\r\n"
    found = edition.shortcuts_elsewhere(edition.parse_shortcuts(out), exe)
    assert found == [edition.Shortcut("C:\\D\\a.lnk", old)]      # same copy and unreadable: left alone
    s = edition.repoint_script(["C:\\D\\Tom's.lnk"], exe)
    assert "'C:\\D\\Tom''s.lnk'" in s and f"$l.TargetPath='{exe}'" in s
    st = FakeSettings()
    assert not edition.was_declined(st, found)
    edition.decline(st, found)
    assert edition.was_declined(st, found)
    assert not edition.was_declined(st, [edition.Shortcut("C:\\D\\a.lnk", "C:\\Apps\\0.11\\x.exe")])
    edition.remember_copy(st, old, "0.10.0")
    assert edition.copy_version(st, old.lower()) == "0.10.0" and edition.copy_version(st, exe) == ""


def test_powershell_errors_are_readable():
    xml = ('#< CLIXML\r\n<Objs Version="1.1.0.1"><Obj S="progress"><AV>Preparing modules</AV></Obj>'
           '<S S="Error">Can\'t save &lt;x&gt;_x000D__x000A_</S><S S="Error">At line:1 char:5_x000D__x000A_</S></Objs>')
    r = subprocess.CompletedProcess([], 1, b"", xml.encode())
    assert edition._error_text(r) == "Can't save <x>"
    assert edition._error_text(subprocess.CompletedProcess([], 1, b"", b"plain\r\n")) == "plain"


def test_shortcut_scripts_on_windows():
    if os.name != "nt":
        return
    with Patch() as p:
        lnk = os.path.join(p.tmp, "x.lnk")
        exe = os.path.join(p.tmp, edition.EXE_NAME)
        shutil.copy(os.path.join(os.environ["SystemRoot"], "System32", "whoami.exe"), exe)
        r = edition._run_powershell(edition.repoint_script([lnk], exe))
        assert r.returncode == 0 and os.path.isfile(lnk), edition._decode(r.stderr)
        r = edition._run_powershell(edition.find_shortcuts_script().replace(
            "[Environment]::GetFolderPath('Desktop')", edition._ps(p.tmp)))
        assert r.returncode == 0, edition._decode(r.stderr)
        assert any(os.path.samefile(s.target, exe) for s in edition.parse_shortcuts(edition._decode(r.stdout))
                   if os.path.exists(s.target))
        # a path the shortcut can't hold: it keeps opening what it did before
        r = edition._run_powershell(edition.repoint_script([lnk], os.path.join(p.tmp, "gone", edition.EXE_NAME)))
        assert r.returncode != 0
        assert edition._error_text(r) == "Windows did not keep the new path", edition._decode(r.stderr)
        r = edition._run_powershell(edition.find_shortcuts_script().replace(
            "[Environment]::GetFolderPath('Desktop')", edition._ps(p.tmp)))
        assert any(os.path.samefile(s.target, exe) for s in edition.parse_shortcuts(edition._decode(r.stdout))
                   if os.path.exists(s.target))


def test_app_reports_and_retries():
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    from hackrf_studio import app as A, app_updates
    with Patch() as p:
        os.environ["HACKRF_STUDIO_NO_SHORTCUTS"] = "1"
        p.set(A.edition, "settings", FakeSettingsForWindow)
        w = A.MainWindow()
        real_ask = w._ask_update_problem
        try:
            asked, opened, installed, downloads = [], [], [], []
            answer = "later"
            w._ask_update_problem = lambda text: asked.append(text) or answer
            w._install_and_quit = lambda d, v: installed.append((d, v))
            w._start_download = lambda rel: downloads.append(rel.version)
            w.check_updates = lambda quiet: None
            p.set(A.QtGui.QDesktopServices, "openUrl", lambda u: opened.append(u.toString()))
            p.set(updater, "is_frozen", lambda: True)
            p.set(app_updates, "os", FakeWindowsOs())
            now = updater.__version__

            p.finished(1, now)
            assert w._report_last_update() is False and not asked
            assert updater.check_last_update() is None           # it worked: forgotten

            p.finished(8, "99.0.0")
            w._report_last_update()
            assert len(asked) == 1 and "99.0.0 failed" in asked[0]
            assert updater.check_last_update() is None
            p.finished(8, now)                                   # half installed: keeps coming back
            w._report_last_update()
            w._report_last_update()
            assert len(asked) == 3

            answer = "retry"
            assert w._report_last_update() is True and w._reinstall and not installed
            rel = updater.Release(now, "", "https://x/y.zip", 1, "")
            w._on_update_found(rel, quiet=False)                 # the same version again
            assert downloads == [now] and not w._reinstall
            open(os.path.join(p.new, updater.EXE_NAME), "w").close()
            assert w._report_last_update() is True and installed == [(p.new, now)]

            answer = "page"
            w._report_last_update()
            assert opened == [updater.RELEASES_PAGE] and updater.check_last_update() is None

            # the shortcut question: repoint, or leave it and don't ask again
            old = edition.Shortcut("C:\\D\\a.lnk", "C:\\Apps\\0.10\\" + edition.EXE_NAME)
            questions, reply, moved = [], QtWidgets.QMessageBox.Yes, []
            p.set(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: questions.append(a[2]) or reply))
            p.set(edition, "repoint_shortcuts", lambda paths: moved.append(paths) or "done")
            w._run_shortcuts = lambda work: work()
            w._on_shortcuts_found([old])
            assert old.target in questions[0] and moved == [[old.path]]
            reply = QtWidgets.QMessageBox.No
            w._on_shortcuts_found([old])
            w._on_shortcuts_found([old])
            assert len(questions) == 2 and len(moved) == 1
            # this is the older copy: never point the icon back at it
            newer = edition.Shortcut("C:\\D\\a.lnk", "C:\\Apps\\99\\" + edition.EXE_NAME)
            edition.remember_copy(w.settings, newer.target, "99.0.0")
            w._on_shortcuts_found([newer])
            assert len(questions) == 2

            # the real message box and its buttons
            for text, want in (("Try again", "retry"), ("Open the releases page", "page"), ("Not now", "later")):
                def click(box, text=text):
                    next(b for b in box.buttons() if b.text() == text).click()
                p.set(QtWidgets.QMessageBox, "exec", click)
                assert real_ask("x") == want
        finally:
            w.close()


class FakeWindowsOs:
    """The os module, saying it's Windows, for app_updates.py only."""
    name = "nt"

    def __getattr__(self, k):
        return getattr(os, k)


def FakeSettingsForWindow():  # noqa: N802
    from PySide6 import QtCore
    s = QtCore.QSettings(os.path.join(os.environ["APPDATA"], "test.ini"), QtCore.QSettings.IniFormat)
    s.setValue("last_update_check", time.time())
    return s


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
