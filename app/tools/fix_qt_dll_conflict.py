"""Windows fix: stop conda's ICU DLLs from shadowing the ones PySide6 needs.

The pip PySide6 wheel's Qt6Core.dll loads Windows' own icuuc.dll. A conda env
can also hold unversioned icuuc.dll / icuin.dll / ... in Library\\bin (from
conda-forge's icu package), and those get found first, giving
"DLL load failed while importing QtCore: The specified procedure could not be found".
Conda packages link the versioned names (icuuc79.dll etc.), so the unversioned
copies can be moved aside safely. Run inside the env:  python tools\\fix_qt_dll_conflict.py
"""
import glob
import os
import re
import shutil
import sys

if os.name != "nt":
    sys.exit(0)

lib = os.path.join(sys.prefix, "Library", "bin")
dest = os.path.join(sys.prefix, "icu-unversioned-moved")
moved = []
for path in glob.glob(os.path.join(lib, "icu*.dll")):
    name = os.path.basename(path)
    if re.fullmatch(r"icu[a-z]+\.dll", name, re.IGNORECASE):  # unversioned only
        os.makedirs(dest, exist_ok=True)
        target = os.path.join(dest, name)
        if os.path.exists(target):
            os.remove(target)
        shutil.move(path, target)
        moved.append(name)
if moved and "-q" not in sys.argv:
    print("Moved conflicting ICU DLLs to", dest, ":", ", ".join(moved))
