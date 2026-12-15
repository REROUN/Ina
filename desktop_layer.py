"""Non-interactive Windows desktop overlay helpers for a translucent QWidget.

Call these functions on the Qt GUI thread after creating the native window.
Only windows owned by this process are changed. Wallpaper settings and Explorer
windows are never changed, hidden, or reparented. No native calls run on import.

WorkerW is an undocumented Explorer implementation detail. Instead of forcing
its creation or using cross-process SetParent (which can reset DPI awareness),
this module uses a top-level overlay immediately above the desktop icon host
and below ordinary application windows. Thus this is not a true wallpaper and
is not guaranteed to draw behind desktop icons; it is mouse-transparent.

Sources:
https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-setwindowpos
https://learn.microsoft.com/windows/win32/winmsg/window-features#layered-windows
https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-setparent
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from functools import lru_cache
import os


GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_CHILD = 0x40000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
_MANAGED_STYLES = (WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_APPWINDOW
                   | WS_EX_LAYERED | WS_EX_NOACTIVATE)
_REQUIRED_STYLES = (WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
                    | WS_EX_LAYERED | WS_EX_NOACTIVATE)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_NOOWNERZORDER = 0x0200
_POSITION_FLAGS = SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOOWNERZORDER
HWND_TOP = 0
HWND_BOTTOM = 1
GW_HWNDNEXT = 2
GW_HWNDPREV = 3
DWMWA_CLOAKED = 14
SW_SHOWNOACTIVATE = 4

_original_exstyles: dict[int, int] = {}


@lru_cache(maxsize=1)
def _api():
    if os.name != "nt":
        raise RuntimeError("The Ina desktop layer requires Windows.")
    user = ctypes.WinDLL("user32", use_last_error=True)
    signatures = {
        "IsWindow": ([wintypes.HWND], wintypes.BOOL),
        "IsWindowVisible": ([wintypes.HWND], wintypes.BOOL),
        "IsIconic": ([wintypes.HWND], wintypes.BOOL),
        "ShowWindow": ([wintypes.HWND, ctypes.c_int], wintypes.BOOL),
        "GetShellWindow": ([], wintypes.HWND),
        "GetTopWindow": ([wintypes.HWND], wintypes.HWND),
        "GetWindowRect": ([wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
        "GetWindow": ([wintypes.HWND, wintypes.UINT], wintypes.HWND),
        "GetWindowThreadProcessId": (
            [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
        "GetClassNameW": ([wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
        "FindWindowExW": (
            [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR], wintypes.HWND),
        "SetWindowPos": (
            [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_int, wintypes.UINT], wintypes.BOOL),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(user, name)
        function.argtypes = arguments
        function.restype = result
    suffix = "LongPtrW" if ctypes.sizeof(ctypes.c_void_p) == 8 else "LongW"
    user.get_long = getattr(user, "GetWindow" + suffix)
    user.get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    user.get_long.restype = ctypes.c_ssize_t
    user.set_long = getattr(user, "SetWindow" + suffix)
    user.set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    user.set_long.restype = ctypes.c_ssize_t
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = [callback, wintypes.LPARAM]
    user.EnumWindows.restype = wintypes.BOOL
    user.cloaked = ctypes.WinDLL("dwmapi").DwmGetWindowAttribute
    user.cloaked.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    user.cloaked.restype = ctypes.c_long
    return user


def _pid(user, hwnd: int) -> int:
    process = wintypes.DWORD()
    if not user.GetWindowThreadProcessId(hwnd, ctypes.byref(process)):
        return 0
    return process.value


def _owned_window(hwnd):
    handle = int(getattr(hwnd, "value", hwnd) or 0)
    user = _api()
    if not handle or not user.IsWindow(handle):
        raise ValueError("Ina's native window is not available.")
    if _pid(user, handle) != os.getpid():
        raise ValueError("Refusing to change a window owned by another process.")
    if user.get_long(handle, GWL_STYLE) & WS_CHILD:
        raise ValueError("The desktop layer must be a top-level QWidget.")
    return user, handle


def _set_exstyle(user, hwnd, value):
    ctypes.set_last_error(0)
    previous = user.set_long(hwnd, GWL_EXSTYLE, value)
    error = ctypes.get_last_error()
    if previous == 0 and error:
        raise ctypes.WinError(error)
    if not user.SetWindowPos(hwnd, None, 0, 0, 0, 0,
                             _POSITION_FLAGS | SWP_NOZORDER | SWP_FRAMECHANGED):
        raise ctypes.WinError(ctypes.get_last_error())


def _class_name(user, hwnd):
    name = ctypes.create_unicode_buffer(256)
    user.GetClassNameW(hwnd, name, len(name))
    return name.value


def _desktop_host(user):
    """Find a visible icon host belonging to the actual Windows shell process."""
    shell = user.GetShellWindow()
    if not shell or not user.IsWindow(shell):
        return None
    shell_pid = _pid(user, shell)
    if not shell_pid:
        return None

    def is_icon_host(hwnd):
        return (user.IsWindowVisible(hwnd)
                and _pid(user, hwnd) == shell_pid
                and _class_name(user, hwnd) in ("Progman", "WorkerW")
                and user.FindWindowExW(hwnd, None, "SHELLDLL_DefView", None))

    if is_icon_host(shell):
        return shell
    matches = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @callback_type
    def visit(hwnd, _):
        if is_icon_host(hwnd):
            matches.append(hwnd)
            return False
        return True

    user.EnumWindows(visit, 0)
    if matches:
        return matches[0]
    # Hiding desktop icons can remove the DefView child. The shell window itself
    # is still a safer positioning anchor than an arbitrary WorkerW by name.
    if user.IsWindowVisible(shell) and _class_name(user, shell) == "Progman":
        return shell
    return None


def ensure_clickthrough(hwnd) -> bool:
    """Keep QWidget's per-pixel alpha; let mouse input reach windows underneath."""
    user, handle = _owned_window(hwnd)
    current = int(user.get_long(handle, GWL_EXSTYLE))
    _original_exstyles.setdefault(handle, current)
    desired = (current | _REQUIRED_STYLES) & ~WS_EX_APPWINDOW
    if desired != current:
        _set_exstyle(user, handle, desired)
    # Do not call SetLayeredWindowAttributes: Qt uses UpdateLayeredWindow, and
    # those two APIs must not be mixed for the same layered surface.
    return True


def keep_at_bottom(hwnd, *, restore: bool = True) -> bool:
    """Refresh only our overlay after Win+D or normal application Z-order changes.

    Call periodically only while the orb is meant to be visible. Set restore=False
    when arranging an intentionally hidden window. Returns whether a shell anchor
    was found; otherwise the conservative HWND_BOTTOM placement is retained.
    """
    user, handle = _owned_window(hwnd)
    if restore and (user.IsIconic(handle) or not user.IsWindowVisible(handle)):
        user.ShowWindow(handle, SW_SHOWNOACTIVATE)
    host = _desktop_host(user)
    if host and host != handle and user.GetWindow(host, GW_HWNDPREV) == handle:
        return True     # already directly above the desktop; leave the order alone
    # This also clears accidental topmost status without activating the widget.
    if not user.SetWindowPos(handle, HWND_BOTTOM, 0, 0, 0, 0, _POSITION_FLAGS):
        raise ctypes.WinError(ctypes.get_last_error())
    if not host or host == handle:
        return False
    # HWND_BOTTOM alone could hide us behind Progman's opaque wallpaper. Insert
    # immediately above the icon host instead; applications stay above the orb.
    previous = user.GetWindow(host, GW_HWNDPREV)
    if previous == handle:
        previous = user.GetWindow(handle, GW_HWNDPREV)
    # Inserting after a topmost window can make our window topmost too.
    # HWND_TOP preserves our already non-topmost group in that case.
    if not previous or user.get_long(previous, GWL_EXSTYLE) & WS_EX_TOPMOST:
        previous = HWND_TOP
    if not user.SetWindowPos(handle, previous, 0, 0, 0, 0, _POSITION_FLAGS):
        raise ctypes.WinError(ctypes.get_last_error())
    return True


def is_covered(hwnd) -> bool:
    """Whether one ordinary window hides our whole overlay, e.g. a maximized app.

    Only certain cases count: minimized, cloaked (another virtual desktop),
    layered (possibly see-through) and click-through windows never do.
    """
    user, handle = _owned_window(hwnd)
    ours, rect, cloaked = wintypes.RECT(), wintypes.RECT(), wintypes.DWORD()
    if not user.GetWindowRect(handle, ctypes.byref(ours)):
        return False
    window = user.GetTopWindow(None)
    for _ in range(2000):       # the order can change while it is being walked
        if not window or window == handle:
            return False
        if (user.IsWindowVisible(window) and not user.IsIconic(window)
                and user.GetWindowRect(window, ctypes.byref(rect))
                and rect.left <= ours.left and rect.top <= ours.top
                and rect.right >= ours.right and rect.bottom >= ours.bottom
                and not user.get_long(window, GWL_EXSTYLE) & (WS_EX_LAYERED | WS_EX_TRANSPARENT)):
            cloaked.value = 0
            if user.cloaked(window, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0 and not cloaked.value:
                return True
        window = user.GetWindow(window, GW_HWNDNEXT)
    return False


def attach_to_desktop(hwnd) -> bool:
    """Configure the safe overlay; False means it is not reparented into Explorer."""
    ensure_clickthrough(hwnd)
    keep_at_bottom(hwnd)
    return False


def detach_from_desktop(hwnd) -> bool:
    """Restore only style bits managed here; the original parent was never changed."""
    handle = int(getattr(hwnd, "value", hwnd) or 0)
    original = _original_exstyles.get(handle)
    if original is None:
        return False
    user = _api()
    if not user.IsWindow(handle):
        _original_exstyles.pop(handle, None)
        return False
    user, handle = _owned_window(handle)
    current = int(user.get_long(handle, GWL_EXSTYLE))
    restored = (current & ~_MANAGED_STYLES) | (original & _MANAGED_STYLES)
    _set_exstyle(user, handle, restored)
    _original_exstyles.pop(handle, None)
    return True
