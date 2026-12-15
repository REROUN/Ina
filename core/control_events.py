"""Small local Windows command channel. No network server or text payloads."""

import ctypes
from ctypes import wintypes

from core.desktop_runtime import mutex_name

COMMANDS = ("wake", "pause", "resume", "stop", "demo", "visual", "chat")


def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateEventW.restype = wintypes.HANDLE
    kernel.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenEventW.restype = wintypes.HANDLE
    kernel.SetEvent.argtypes = [wintypes.HANDLE]
    kernel.SetEvent.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


def signal(project, command):
    if command not in COMMANDS:
        raise ValueError("Unknown Ina command")
    kernel = _kernel()
    handle = kernel.OpenEventW(0x0002, False, mutex_name(project) + "_" + command)
    if not handle:
        return False
    try:
        if not kernel.SetEvent(handle):
            raise ctypes.WinError(ctypes.get_last_error())
        return True
    finally:
        kernel.CloseHandle(handle)


class CommandEvents:
    def __init__(self, project):
        self.kernel = _kernel()
        self.handles = {}
        try:
            for name in COMMANDS:
                handle = self.kernel.CreateEventW(None, False, False, mutex_name(project) + "_" + name)
                if not handle:
                    raise ctypes.WinError(ctypes.get_last_error())
                self.handles[name] = handle
        except BaseException:
            self.close()
            raise

    def poll(self):
        return [name for name, handle in self.handles.items()
                if self.kernel.WaitForSingleObject(handle, 0) == 0]

    def close(self):
        for handle in self.handles.values():
            self.kernel.CloseHandle(handle)
        self.handles.clear()
