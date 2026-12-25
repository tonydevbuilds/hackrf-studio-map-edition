"""Windows shortcuts (.lnk), made through the shell's own COM interface with nothing but ctypes."""
from __future__ import annotations

import ctypes
import uuid
from ctypes import c_int, c_void_p, c_wchar_p
from ctypes.wintypes import BOOL, DWORD

DESKTOP = "B4BFCC3A-DB2C-424C-B029-7FE99A87C641"       # Windows' own answer, so a Desktop in OneDrive is found
PROGRAMS = "A77F5D77-2E2B-44C3-A6A2-ABA601054A51"      # the Start menu
_SHELL_LINK = "00021401-0000-0000-C000-000000000046"
_ISHELLLINKW = "000214F9-0000-0000-C000-000000000046"
_IPERSISTFILE = "0000010B-0000-0000-C000-000000000046"


def _guid(s: str):
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)


def folder(known: str) -> str:
    out = c_void_p()
    get = ctypes.windll.shell32.SHGetKnownFolderPath
    get.argtypes, get.restype = [c_void_p, DWORD, c_void_p, ctypes.POINTER(c_void_p)], ctypes.HRESULT
    get(_guid(known), 0, None, ctypes.byref(out))
    try:
        return ctypes.wstring_at(out)
    finally:
        free = ctypes.windll.ole32.CoTaskMemFree
        free.argtypes = [c_void_p]
        free(out)


def _method(obj, index: int, *argtypes, restype=ctypes.HRESULT):
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(c_void_p)))[0]
    return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(table[index])


class _Link:
    def __enter__(self):
        ctypes.windll.ole32.CoInitialize(None)
        make = ctypes.windll.ole32.CoCreateInstance
        make.argtypes = [c_void_p, c_void_p, DWORD, c_void_p, ctypes.POINTER(c_void_p)]
        make.restype = ctypes.HRESULT
        self.link, self.file = c_void_p(), c_void_p()
        make(_guid(_SHELL_LINK), None, 1, _guid(_ISHELLLINKW), ctypes.byref(self.link))
        _method(self.link, 0, c_void_p, ctypes.POINTER(c_void_p))(self.link, _guid(_IPERSISTFILE),
                                                                  ctypes.byref(self.file))
        return self

    def __exit__(self, *_):
        for obj in (self.file, self.link):
            if obj:
                _method(obj, 2, restype=DWORD)(obj)


def create(path: str, target: str, args: str = "", workdir: str = "", icon: str = "", description: str = "") -> None:
    with _Link() as s:
        # IShellLinkW: SetDescription 7, SetWorkingDirectory 9, SetArguments 11, SetIconLocation 17, SetPath 20
        for index, value in ((20, target), (11, args), (9, workdir), (7, description)):
            _method(s.link, index, c_wchar_p)(s.link, value)
        if icon:
            _method(s.link, 17, c_wchar_p, c_int)(s.link, icon, 0)
        _method(s.file, 6, c_wchar_p, BOOL)(s.file, path, True)                         # IPersistFile.Save


def read(path: str) -> dict:
    """What a shortcut points at, for checking one."""
    with _Link() as s:
        _method(s.file, 5, c_wchar_p, DWORD)(s.file, path, 0)                           # IPersistFile.Load
        text = [ctypes.create_unicode_buffer(2048) for _ in range(4)]
        _method(s.link, 3, c_wchar_p, c_int, c_void_p, DWORD)(s.link, text[0], 2048, None, 4)     # GetPath
        _method(s.link, 10, c_wchar_p, c_int)(s.link, text[1], 2048)                    # GetArguments
        _method(s.link, 8, c_wchar_p, c_int)(s.link, text[2], 2048)                     # GetWorkingDirectory
        _method(s.link, 16, c_wchar_p, c_int, ctypes.POINTER(c_int))(s.link, text[3], 2048, ctypes.byref(c_int()))
        return dict(zip(("target", "args", "workdir", "icon"), (t.value for t in text)))
