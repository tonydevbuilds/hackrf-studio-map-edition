"""GNU Radio menu: open the bundled HackRF flowgraph library in GNU Radio Companion.

The app lets go of the HackRF first (only one program can use it at a time). GNU Radio
itself is not bundled: on Windows it comes from radioconda, found here in the usual
install places, on PATH, or wherever the user pointed Settings at.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys

GROUPS = {"01_start_here": "Start here", "02_radio_receivers": "Radio receivers",
          "03_record_and_play": "Record and play", "04_planes_ships_data": "Planes, ships and data",
          "05_learn": "Learn how it works"}
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED = os.path.join(HERE, "gnuradio")


def user_folder() -> str:
    return os.path.join(os.path.expanduser("~"), "Documents", "HackRF Studio", "GNU Radio")


def _field(text: str, name: str) -> str:
    m = re.search(rf"^\s+{name}:\s*(.+)$", text, re.M)
    return m.group(1).strip().strip("'\"") if m else ""


def flowgraph_info(path: str) -> dict:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(4000)
    except OSError:
        head = ""
    name = os.path.splitext(os.path.basename(path))[0]
    bundled = os.path.abspath(path).startswith(os.path.abspath(BUNDLED) + os.sep)
    folder = os.path.basename(os.path.dirname(path)) if bundled and os.path.dirname(path) != BUNDLED else ""
    group = GROUPS.get(folder) or re.sub(r"^\d+_", "", folder).replace("_", " ").capitalize()
    return {"path": path, "title": _field(head, "title") or name.replace("_", " ").capitalize(),
            "description": _field(head, "description"), "bundled": bundled, "group": group}


def library(extra: list[str] | None = None) -> list[dict]:
    """Bundled flowgraphs (by folder), then the user's own (Documents\\HackRF Studio\\GNU Radio), by title."""
    out = []
    bundled_rel = {os.path.relpath(p, BUNDLED).lower()
                   for p in glob.glob(os.path.join(BUNDLED, "**", "*.grc"), recursive=True)}
    for folder in [BUNDLED, user_folder()] + list(extra or []):
        if os.path.isdir(folder):
            files = sorted(glob.glob(os.path.join(folder, "**", "*.grc"), recursive=True))
            if folder == user_folder():
                # a copy of a library flowgraph shows under "My flowgraphs" once it has been edited
                files = [p for p in files if "_run" not in os.path.relpath(p, folder).split(os.sep)
                         and (os.path.relpath(p, folder).lower() not in bundled_rel or is_edited(p))]
            out += sorted((flowgraph_info(p) for p in files),
                          key=lambda d: (os.path.dirname(d["path"]), d["title"].lower()))
    return out


def bundled_twin(path: str) -> str | None:
    rel = os.path.relpath(path, user_folder())
    twin = os.path.join(BUNDLED, rel)
    return twin if not rel.startswith("..") and os.path.exists(twin) else None


def is_edited(path: str) -> bool:
    twin = bundled_twin(path)
    if twin is None:
        return True
    try:
        with open(path, "rb") as a, open(twin, "rb") as b:
            return a.read() != b.read()
    except OSError:
        return False


def _sha(path: str) -> str:
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _manifest_path() -> str:
    return os.path.join(user_folder(), ".originals.json")


def _manifest() -> dict:
    import json
    try:
        with open(_manifest_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_manifest(m: dict) -> None:
    import json
    try:
        os.makedirs(user_folder(), exist_ok=True)
        with open(_manifest_path(), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=1)
    except OSError:
        pass


def working_copy(flowgraph: str) -> str:
    """The user's editable copy (Documents\\HackRF Studio\\GNU Radio\\...) of a library flowgraph;
    made on first use so the originals stay untouched.  Other paths are returned as they are.

    When the app brings a newer version of a library flowgraph, an unedited copy is replaced
    with it; an edited one is kept, and the new original is put beside it as "<name> (new).grc".
    Copies made before this check existed (no record of what they were copied from) are
    kept as "<name> (old copy).grc" and replaced, so a fixed flowgraph always runs."""
    if not os.path.abspath(flowgraph).startswith(os.path.abspath(BUNDLED) + os.sep):
        return flowgraph
    rel = os.path.relpath(flowgraph, BUNDLED)
    dst = os.path.join(user_folder(), rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    man = _manifest()
    key = rel.replace(os.sep, "/")
    new_sha = _sha(flowgraph)
    if not os.path.exists(dst):
        shutil.copy2(flowgraph, dst)
    elif man.get(key) != new_sha:
        cur = _sha(dst)
        stem, ext = os.path.splitext(dst)
        if cur == new_sha:
            pass                                            # already the current version
        elif key in man and cur == man[key]:
            shutil.copy2(flowgraph, dst)                    # unedited copy of an older version
        elif key in man:
            shutil.copy2(flowgraph, stem + " (new)" + ext)  # edited: keep theirs, offer the new one
            new_sha = man[key]
        else:
            try:
                os.replace(dst, stem + " (old copy)" + ext)
            except OSError:
                pass
            shutil.copy2(flowgraph, dst)
    man[key] = new_sha
    _save_manifest(man)
    readme = os.path.join(os.path.dirname(flowgraph), "README.md")
    if os.path.exists(readme):
        shutil.copy2(readme, os.path.dirname(dst))
    return dst


def run_commands(companion: str, flowgraph: str) -> tuple[list[list[str]], str]:
    """grcc + python commands that run a flowgraph (the user's copy) on the radio, and the work folder."""
    from .tv import tools
    fg = working_copy(flowgraph)
    py, grcc = tools(companion)
    if not py or not grcc:
        raise FileNotFoundError("Couldn't find GNU Radio's python and grcc next to gnuradio-companion.")
    work = os.path.join(user_folder(), "_run")
    os.makedirs(work, exist_ok=True)
    with open(fg, encoding="utf-8", errors="replace") as f:
        fid = _field(f.read(4000), "id") or os.path.splitext(os.path.basename(fg))[0]
    return [[grcc, "-o", work, fg], [py, "-u", os.path.join(work, fid + ".py")]], work


def candidates() -> list[str]:
    """Where gnuradio-companion usually is."""
    names = ["gnuradio-companion.exe", "gnuradio-companion.bat", "gnuradio-companion.cmd", "gnuradio-companion"]
    roots = []
    if sys.platform == "win32":
        for base in (os.path.expanduser("~"), os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramData", ""),
                     os.environ.get("ProgramFiles", ""), "C:\\"):
            if base:
                for d in ("radioconda", "miniforge3", "Miniforge3", "mambaforge", "GNURadio-3.10", "gnuradio"):
                    roots += [os.path.join(base, d, "Scripts"), os.path.join(base, d, "Library", "bin"),
                              os.path.join(base, d, "bin")]
        # GNU Radio installed into a conda environment (e.g. "mamba create -n gnuradio gnuradio")
        for base in (os.path.expanduser("~"), os.environ.get("ProgramData", "")):
            for d in ("radioconda", "miniforge3", "Miniforge3", "mambaforge", "miniconda3", "anaconda3"):
                for env in sorted(glob.glob(os.path.join(base, d, "envs", "*"))):
                    roots += [os.path.join(env, "Scripts"), os.path.join(env, "Library", "bin")]
    else:
        roots += [os.path.expanduser("~/radioconda/bin"), "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin"]
    return [os.path.join(r, n) for r in roots for n in names]


def env_root(companion: str) -> str | None:
    """The conda environment that holds gnuradio-companion (in its Scripts, Library/bin or bin folder)."""
    d = os.path.dirname(os.path.abspath(companion))
    for root in (os.path.dirname(d), os.path.dirname(os.path.dirname(d))):
        if os.path.isdir(os.path.join(root, "conda-meta")):
            return root
    return None


# variables from HackRF Studio's own Python / Qt / bundle that would make GNU Radio load the wrong DLLs
_STRIP = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE", "QT_PLUGIN_PATH",
          "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH", "QTWEBENGINE_CHROMIUM_FLAGS",
          "QTWEBENGINEPROCESS_PATH", "SSL_CERT_FILE", "GDK_PIXBUF_MODULE_FILE", "GI_TYPELIB_PATH",
          "GTK_PATH", "GTK_DATA_PREFIX", "XDG_DATA_DIRS", "TCL_LIBRARY", "TK_LIBRARY", "CUDA_PATH",
          "CUPY_CACHE_DIR", "SOAPY_SDR_PLUGIN_PATH", "SOAPY_SDR_ROOT", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
          "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "_MEIPASS2", "HACKRF_STUDIO_EDITION")


def clean_env(companion: str) -> dict:
    """The environment GNU Radio needs: its own conda environment activated, none of ours."""
    env = {k: v for k, v in os.environ.items() if k.upper() not in _STRIP and not k.upper().startswith("CONDA_PREFIX_")}
    root = env_root(companion)
    path = env.get("PATH", "").split(os.pathsep)
    # drop our own environment's folders (the app may run from a different conda env or a bundle)
    ours = {os.path.normcase(os.path.abspath(p)) for p in (sys.prefix, getattr(sys, "_MEIPASS", sys.prefix))}

    def is_ours(folder: str) -> bool:
        f = os.path.normcase(os.path.abspath(folder))
        return any(f == o or f.startswith(o.rstrip(os.sep) + os.sep) for o in ours)
    path = [p for p in path if p and not is_ours(p)]
    if root:
        if sys.platform == "win32":
            add = [root, os.path.join(root, "Library", "mingw-w64", "bin"), os.path.join(root, "Library", "usr", "bin"),
                   os.path.join(root, "Library", "bin"), os.path.join(root, "Scripts"), os.path.join(root, "bin")]
        else:
            add = [os.path.join(root, "bin")]
        path = add + path
        env["CONDA_PREFIX"] = root
        env["CONDA_DEFAULT_ENV"] = os.path.basename(root)
        env["CONDA_SHLVL"] = "1"
    env["PATH"] = os.pathsep.join(path)
    return env


def log_path() -> str:
    return os.path.join(user_folder(), "gnuradio-companion.log")


def find_companion(configured: str = "") -> str | None:
    if configured and os.path.isfile(configured):
        return configured
    for n in ("gnuradio-companion", "gnuradio-companion.exe"):
        p = shutil.which(n)
        if p:
            return p
    return next((c for c in candidates() if os.path.isfile(c)), None)


def launch(companion: str, flowgraph: str | None = None) -> subprocess.Popen:
    """Open GRC (optionally with a flowgraph).  A copy of a bundled flowgraph is opened from the
    user's folder so edits and GRC's generated .py files don't land inside the app."""
    args = [companion]
    if flowgraph:
        flowgraph = working_copy(flowgraph)
        args.append(flowgraph)
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = 0x08000000 | 0x00000200          # CREATE_NO_WINDOW | NEW_PROCESS_GROUP
    if companion.lower().endswith((".bat", ".cmd")):
        args = ["cmd", "/c"] + args
    os.makedirs(user_folder(), exist_ok=True)
    log = open(log_path(), "w", encoding="utf-8", errors="replace")
    log.write("$ " + " ".join(args) + "\n")
    log.flush()
    try:
        return subprocess.Popen(args, cwd=os.path.dirname(flowgraph) if flowgraph else None, env=clean_env(companion),
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    finally:
        log.close()


def read_log(limit: int = 3000) -> str:
    try:
        with open(log_path(), encoding="utf-8", errors="replace") as f:
            return f.read()[-limit:]
    except OSError:
        return ""
