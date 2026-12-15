"""On-demand Windows window metadata/capture and five fixed window actions.

No files, clipboard, network, keyboard or mouse input are used. Screenshots stay
in memory. Caption/app guards are not a general-purpose sensitive-content OCR.
Importing this module does not enumerate or capture the desktop.
"""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import io
import os
from pathlib import PureWindowsPath
import re
import sys
import threading
import time


MAX_ENUMERATED = 256
MAX_RAW_HANDLES = 4096
MAX_SNAPSHOT_SECONDS = 1.0
MAX_LISTED = 80
MAX_CAPTURE_PIXELS = 24_000_000
MAX_PNG_BYTES = 10 * 1024 * 1024
WINDOW_CAPTURE_TIMEOUT = 2.0
_CAPTURE_SLOT = threading.Lock()
# Ina's own always-on-top chat window must not stop work in the app under it. A
# click that would land on it is still refused by the point check.
OWN_PROCESSES = {os.getpid()}
WINDOW_ACTIONS = frozenset(('activate', 'minimize', 'maximize', 'restore', 'close'))
_ID = re.compile(r'\Ahwnd:([0-9a-fA-F]{1,16}):([1-9][0-9]{0,9})\Z')
_PROTECTED_APPS = frozenset((
    'codex.exe', 'chatgpt.exe', '1password.exe', 'bitwarden.exe', 'keepass.exe',
    'keepassxc.exe', 'lastpass.exe', 'keeper.exe', 'dashlane.exe', 'credentialuibroker.exe',
    'logonui.exe', 'consent.exe', 'sechealthui.exe', 'securityhealthhost.exe',
    'windowsterminal.exe', 'openconsole.exe', 'conhost.exe', 'cmd.exe', 'powershell.exe',
    'pwsh.exe', 'mintty.exe', 'putty.exe', 'wezterm-gui.exe', 'alacritty.exe',
))
_PROTECTED_CLASSES = frozenset(('consolewindowclass', 'cascadia_hosting_window_class'))
_SENSITIVE_TITLE = re.compile(
    r'(?i)(?:\bcodex\b|\bchatgpt\b|\b1password\b|\bbitwarden\b|\bkeepass(?:xc)?\b|'
    r'\blastpass\b|\bdashlane\b|\bpassword\b|\bpasskey\b|\bsign[ -]?in\b|\blog[ -]?in\b|'
    r'windows security|credential manager|user account control|'
    r'비밀번호|암호 관리자|패스워드|로그인|Windows 보안|자격 증명|사용자 계정 컨트롤|'
    r'(?:^|[\s/\\:])\.env(?:[.\s-]|$)|\bapi[ _-]?keys?\b|\bcredentials?\b|\bprivate[ _-]?key\b)')


class DesktopAccessError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _window_id(row):
    return f"hwnd:{row['hwnd']:x}:{row['pid']}"


def _parse_id(window_id):
    match = _ID.fullmatch(window_id) if isinstance(window_id, str) else None
    if match is None:
        raise DesktopAccessError('invalid_window_id')
    handle, pid = int(match[1], 16), int(match[2])
    if not handle or pid > 0xffffffff:
        raise DesktopAccessError('invalid_window_id')
    return handle, pid


def _protected_reason(row):
    if not row.get('app'):
        return 'app_identity_unavailable'
    if (row['app'].casefold() in _PROTECTED_APPS
            or row.get('class_name', '').casefold() in _PROTECTED_CLASSES
            or _SENSITIVE_TITLE.search(row.get('title', ''))):
        return 'protected_window'
    return None


def _intersects(first, second):
    return (first['left'] < second['right'] and first['right'] > second['left']
            and first['top'] < second['bottom'] and first['bottom'] > second['top'])


def _capture_reason(row, snapshot, *, window_scoped=False, for_input=False):
    reason = _protected_reason(row)
    if reason:
        return reason
    if row.get('minimized'):
        return 'window_minimized'
    if not row.get('visible') or row.get('cloaked'):
        return 'window_not_visible'
    if row['hwnd'] != snapshot['foreground']:
        return 'window_not_foreground'
    rect, screen = row['rect'], snapshot['virtual_rect']
    width, height = rect['right'] - rect['left'], rect['bottom'] - rect['top']
    if width <= 0 or height <= 0:
        return 'invalid_window_bounds'
    if width * height > MAX_CAPTURE_PIXELS:
        return 'window_too_large'
    # The window itself is rendered, and a click is checked at its own point, so
    # an edge beyond the screen matters only when the screen is what is read.
    if (not _intersects(rect, screen) or not (window_scoped or for_input)
            and (rect['left'] < screen['left'] or rect['top'] < screen['top']
                 or rect['right'] > screen['right'] or rect['bottom'] > screen['bottom'])):
        return 'window_partly_offscreen'
    if snapshot.get('truncated') or not snapshot.get('z_order_complete', False):
        return 'window_visibility_unconfirmed'
    above = set(snapshot.get('above_foreground', ()))
    if above - {other['hwnd'] for other in snapshot['windows']}:
        return 'window_visibility_unconfirmed'
    if not window_scoped and any(other['hwnd'] in above and other.get('visible') and not other.get('minimized')
           and not other.get('cloaked') and _intersects(rect, other['rect'])
           and other['pid'] not in OWN_PROCESSES
           and not (for_input and other.get('input_passthrough') is True)
           # A window's own popup (ad strip, tool window) always sits above it.
           # Clicks landing on the popup are still rejected by the point check.
           and not (for_input and other.get('owner') == row['hwnd'])
           for other in snapshot['windows']):
        return 'window_occluded'
    return None


def _public(row, snapshot):
    reason = _capture_reason(row, snapshot, window_scoped=True)
    return {'id': _window_id(row), 'pid': row['pid'], 'title': row['title'][:240],
            'app': row['app'][:100], 'rect': dict(row['rect']),
            'foreground': row['hwnd'] == snapshot['foreground'],
            'minimized': bool(row['minimized']), 'maximized': bool(row.get('maximized')),
            'capture_allowed': reason is None, 'capture_reason': reason}


def _listed(snapshot):
    return [row for row in snapshot['windows'] if row.get('visible') and not row.get('cloaked')
            and (row.get('title') or row['hwnd'] == snapshot['foreground'])
            and row.get('class_name') not in ('Progman', 'WorkerW', 'Shell_TrayWnd', 'Shell_SecondaryTrayWnd')]


def _select(snapshot, window_id=None):
    if window_id is None:
        handle, pid = snapshot['foreground'], None
        if not handle:
            raise DesktopAccessError('no_active_window')
    else:
        handle, pid = _parse_id(window_id)
    row = next((item for item in _listed(snapshot) if item['hwnd'] == handle), None)
    if row is None or (pid is not None and row['pid'] != pid):
        raise DesktopAccessError('stale_window')
    return row


class _NativeDesktop:
    def __init__(self):
        if sys.platform != 'win32':
            raise DesktopAccessError('windows_required')
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.dwm = ctypes.WinDLL('dwmapi')
        self.callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        signatures = {
            'EnumWindows': ([self.callback_type, wintypes.LPARAM], wintypes.BOOL),
            'GetForegroundWindow': ([], wintypes.HWND),
            'GetWindow': ([wintypes.HWND, wintypes.UINT], wintypes.HWND),
            'GetWindowThreadProcessId': ([wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            'GetWindowTextW': ([wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            'GetClassNameW': ([wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            'GetWindowRect': ([wintypes.HWND, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
            'GetSystemMetrics': ([ctypes.c_int], ctypes.c_int),
            'IsWindow': ([wintypes.HWND], wintypes.BOOL),
            'IsWindowVisible': ([wintypes.HWND], wintypes.BOOL),
            'IsIconic': ([wintypes.HWND], wintypes.BOOL),
            'IsZoomed': ([wintypes.HWND], wintypes.BOOL),
            'SetForegroundWindow': ([wintypes.HWND], wintypes.BOOL),
            'ShowWindowAsync': ([wintypes.HWND, ctypes.c_int], wintypes.BOOL),
            'PostMessageW': ([wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            method = getattr(self.user, name)
            method.argtypes, method.restype = arguments, result
        self.dwm.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        self.dwm.DwmGetWindowAttribute.restype = ctypes.c_long
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        self.kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self._get_long = getattr(self.user, 'GetWindowLongPtrW', None) or self.user.GetWindowLongW
        self._get_long.argtypes, self._get_long.restype = [wintypes.HWND, ctypes.c_int], ctypes.c_ssize_t
        self._apps = {}

    @contextmanager
    def physical_pixels(self):
        setter = getattr(self.user, 'SetThreadDpiAwarenessContext', None)
        previous = None
        if setter is not None:
            setter.argtypes, setter.restype = [ctypes.c_void_p], ctypes.c_void_p
            previous = setter(ctypes.c_void_p(-4))
        try:
            yield
        finally:
            if previous:
                setter(previous)

    def foreground(self):
        return int(self.user.GetForegroundWindow() or 0)

    def _app(self, pid):
        if pid in self._apps:
            return self._apps[pid]
        app = ''
        handle = self.kernel.OpenProcess(0x1000, False, pid)
        if handle:
            try:
                buffer, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
                if self.kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                    app = PureWindowsPath(buffer.value).name
            finally:
                self.kernel.CloseHandle(handle)
        self._apps[pid] = app
        return app

    def window(self, handle):
        if not self.user.IsWindow(handle):
            return None
        pid = wintypes.DWORD()
        self.user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        title, classname = ctypes.create_unicode_buffer(512), ctypes.create_unicode_buffer(128)
        self.user.GetWindowTextW(handle, title, len(title))
        self.user.GetClassNameW(handle, classname, len(classname))
        rect, cloaked = wintypes.RECT(), wintypes.DWORD()
        if self.dwm.DwmGetWindowAttribute(handle, 9, ctypes.byref(rect), ctypes.sizeof(rect)) < 0:
            if not self.user.GetWindowRect(handle, ctypes.byref(rect)):
                return None
        self.dwm.DwmGetWindowAttribute(handle, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        ex_style = self._get_long(handle, -20)
        return {'hwnd': int(handle), 'pid': int(pid.value), 'title': title.value,
                'class_name': classname.value, 'app': self._app(pid.value),
                'rect': dict(left=rect.left, top=rect.top, right=rect.right, bottom=rect.bottom),
                'visible': bool(self.user.IsWindowVisible(handle)), 'minimized': bool(self.user.IsIconic(handle)),
                'maximized': bool(self.user.IsZoomed(handle)), 'cloaked': bool(cloaked.value),
                # Layered + transparent passes mouse input to underlying windows;
                # additionally require NOACTIVATE before treating it as an overlay.
                'input_passthrough': ex_style & 0x08080020 == 0x08080020,
                'owner': int(self.user.GetWindow(handle, 4) or 0)}  # GW_OWNER

    def render_window(self, expected):
        """Ask this HWND to render to an empty DIB. Never copy desktop pixels."""
        from PIL import Image
        with self.physical_pixels():
            current = self.window(expected['hwnd'])
            if (current is None or current['pid'] != expected['pid']
                    or current['rect'] != expected['rect'] or current['title'] != expected['title']
                    or current['app'] != expected['app'] or self.foreground() != expected['hwnd']
                    or _protected_reason(current) or current.get('minimized') or not current.get('visible')):
                raise DesktopAccessError('window_changed_during_capture')
            # PrintWindow waits for the app; one that hangs would also hold up
            # the capture of every other window.
            self.user.IsHungAppWindow.argtypes = [wintypes.HWND]
            if self.user.IsHungAppWindow(expected['hwnd']):
                raise DesktopAccessError('window_not_responding')
            outer = wintypes.RECT()
            if not self.user.GetWindowRect(expected['hwnd'], ctypes.byref(outer)):
                raise DesktopAccessError('window_capture_failed')
            width, height = outer.right - outer.left, outer.bottom - outer.top
            rect = expected['rect']
            crop = (rect['left'] - outer.left, rect['top'] - outer.top,
                    rect['right'] - outer.left, rect['bottom'] - outer.top)
            if (width <= 0 or height <= 0 or width * height > MAX_CAPTURE_PIXELS
                    or not 0 <= crop[0] < crop[2] <= width or not 0 <= crop[1] < crop[3] <= height):
                raise DesktopAccessError('capture_bounds_mismatch')
            gdi = ctypes.WinDLL('gdi32', use_last_error=True)
            gdi.CreateCompatibleDC.argtypes, gdi.CreateCompatibleDC.restype = [wintypes.HDC], wintypes.HDC
            gdi.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                           ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
            gdi.CreateDIBSection.restype = wintypes.HANDLE
            gdi.SelectObject.argtypes, gdi.SelectObject.restype = [wintypes.HDC, wintypes.HANDLE], wintypes.HANDLE
            gdi.DeleteObject.argtypes, gdi.DeleteObject.restype = [wintypes.HANDLE], wintypes.BOOL
            gdi.DeleteDC.argtypes, gdi.DeleteDC.restype = [wintypes.HDC], wintypes.BOOL
            self.user.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
            self.user.PrintWindow.restype = wintypes.BOOL
            dc, bitmap, previous, image = None, None, None, None
            try:
                dc = gdi.CreateCompatibleDC(None)
                if not dc:
                    raise DesktopAccessError('window_capture_failed')
                info = _BitmapInfo()
                info.header.size, info.header.width, info.header.height = 40, width, -height
                info.header.planes, info.header.bit_count = 1, 32
                bits = ctypes.c_void_p()
                bitmap = gdi.CreateDIBSection(dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
                if not bitmap or not bits.value:
                    raise DesktopAccessError('window_capture_failed')
                previous = gdi.SelectObject(dc, bitmap)
                if not previous or previous == ctypes.c_void_p(-1).value:
                    raise DesktopAccessError('window_capture_failed')
                # PW_RENDERFULLCONTENT (Windows 8.1+) asks for compositor content.
                # It still renders only this HWND; there is no BitBlt/desktop fallback.
                ctypes.memset(bits, 0, width * height * 4)
                if not self.user.PrintWindow(expected['hwnd'], dc, 2):
                    raise DesktopAccessError('window_capture_unsupported')
                image = Image.frombytes('RGB', (width, height), ctypes.string_at(bits, width * height * 4),
                                        'raw', 'BGRX', width * 4, 1)
                return image.crop(crop)
            finally:
                if image is not None:
                    image.close()
                if previous and previous != ctypes.c_void_p(-1).value:
                    gdi.SelectObject(dc, previous)
                if bitmap:
                    gdi.DeleteObject(bitmap)
                if dc:
                    gdi.DeleteDC(dc)

    def snapshot(self):
        rows, truncated, failed, traversed = [], [False], [False], [0]
        started = time.monotonic()
        def collect(handle, data):
            if traversed[0] >= MAX_RAW_HANDLES or time.monotonic() - started >= MAX_SNAPSHOT_SECONDS:
                truncated[0] = True
                return False
            traversed[0] += 1
            try:
                # Hundreds of invisible helper windows are normal on Windows.
                # They neither occlude the capture nor need title/process/DWM
                # queries. Keep a separate raw traversal bound nonetheless.
                if not self.user.IsWindowVisible(handle):
                    return True
                if len(rows) >= MAX_ENUMERATED:
                    truncated[0] = True
                    return False
                row = self.window(handle)
            except Exception:
                failed[0] = True
                return False
            if row is not None and row.get('visible'):
                rows.append(row)
            return True
        callback = self.callback_type(collect)
        enumerated = self.user.EnumWindows(callback, 0)
        if failed[0] or (not enumerated and not truncated[0]):
            raise DesktopAccessError('window_enumeration_failed')
        foreground = self.foreground()
        above, seen = [], set()
        handle = self.user.GetWindow(foreground, 3) if foreground else 0  # GW_HWNDPREV
        while handle and len(seen) < MAX_RAW_HANDLES and handle not in seen:
            if time.monotonic() - started >= MAX_SNAPSHOT_SECONDS:
                break
            seen.add(handle)
            # Match the enumeration filter. A newly visible window missing
            # from rows still fails _capture_reason's completeness check.
            if self.user.IsWindowVisible(handle):
                above.append(int(handle))
            handle = self.user.GetWindow(handle, 3)
        x, y = self.user.GetSystemMetrics(76), self.user.GetSystemMetrics(77)
        return {'foreground': foreground, 'windows': rows, 'truncated': truncated[0],
                'above_foreground': above, 'z_order_complete': not bool(handle),
                'virtual_rect': {'left': x, 'top': y, 'right': x + self.user.GetSystemMetrics(78),
                                 'bottom': y + self.user.GetSystemMetrics(79)}}

    def perform(self, handle, action):
        if action == 'activate':
            if self.user.IsIconic(handle):
                self.user.ShowWindowAsync(handle, 9)
            return bool(self.user.SetForegroundWindow(handle))
        if action == 'close':
            return bool(self.user.PostMessageW(handle, 0x0010, 0, 0))  # WM_CLOSE, never process termination
        return bool(self.user.ShowWindowAsync(handle, {'minimize': 6, 'maximize': 3, 'restore': 9}[action]))


def desktop_windows():
    native = _NativeDesktop()
    with native.physical_pixels():
        snapshot = native.snapshot()
        rows = sorted(_listed(snapshot), key=lambda row: row['hwnd'] != snapshot['foreground'])
        foreground = next((row for row in rows if row['hwnd'] == snapshot['foreground']), None)
        return {'ok': True, 'foreground_id': _window_id(foreground) if foreground else None,
                'windows': [_public(row, snapshot) for row in rows[:MAX_LISTED]],
                'truncated': snapshot['truncated'] or len(rows) > MAX_LISTED}


class _BitmapHeader(ctypes.Structure):
    _fields_ = [('size', ctypes.c_uint32), ('width', ctypes.c_int32), ('height', ctypes.c_int32),
                ('planes', ctypes.c_uint16), ('bit_count', ctypes.c_uint16), ('compression', ctypes.c_uint32),
                ('image_size', ctypes.c_uint32), ('x_pixels', ctypes.c_int32), ('y_pixels', ctypes.c_int32),
                ('colors_used', ctypes.c_uint32), ('colors_important', ctypes.c_uint32)]


class _BitmapInfo(ctypes.Structure):
    _fields_ = [('header', _BitmapHeader), ('colors', ctypes.c_uint32 * 3)]


def _render_window_bounded(row, cancelled=None):
    cancelled = cancelled or (lambda: False)
    if cancelled():
        raise DesktopAccessError('cancelled')
    if not _CAPTURE_SLOT.acquire(blocking=False):
        raise DesktopAccessError('window_capture_busy')
    done, state_lock = threading.Event(), threading.Lock()
    state = {'abandoned': False}

    def render():
        image, error = None, None
        try:
            image = _NativeDesktop().render_window(row)
        except DesktopAccessError as failure:
            error = failure.code
        except Exception:
            error = 'window_capture_failed'
        finally:
            try:
                with state_lock:
                    if state['abandoned']:
                        if image is not None:
                            image.close()
                    else:
                        state.update(image=image, error=error)
            finally:
                _CAPTURE_SLOT.release()
                done.set()

    try:
        threading.Thread(target=render, name='ina-window-capture', daemon=True).start()
    except Exception:
        _CAPTURE_SLOT.release()
        raise DesktopAccessError('window_capture_failed') from None
    deadline = time.monotonic() + WINDOW_CAPTURE_TIMEOUT
    while not done.wait(.025):
        if cancelled() or time.monotonic() >= deadline:
            with state_lock:
                state['abandoned'] = True
                image = state.pop('image', None)
                if image is not None:
                    image.close()
            raise DesktopAccessError('cancelled' if cancelled() else 'window_capture_timeout')
    with state_lock:
        image = state.get('image')
        if cancelled():
            if image is not None:
                image.close()
            raise DesktopAccessError('cancelled')
        if state.get('error') or image is None:
            raise DesktopAccessError(state.get('error') or 'window_capture_failed')
        return image


def capture_active_window(window_id=None, cancelled=None):
    cancelled = cancelled or (lambda: False)
    if cancelled():
        raise DesktopAccessError('cancelled')
    native = _NativeDesktop()
    image = None
    with native.physical_pixels():
        before = native.snapshot()
        row = _select(before, window_id)
        reason = _capture_reason(row, before, window_scoped=True)
        if reason:
            raise DesktopAccessError(reason)
        try:
            from PIL import Image
            rect = row['rect']
            image = _render_window_bounded(row, cancelled=cancelled)
            after = native.snapshot()
            current = _select(after, _window_id(row))
            if (_capture_reason(current, after, window_scoped=True) or current['rect'] != rect
                    or current['title'] != row['title'] or current['app'] != row['app']):
                raise DesktopAccessError('window_changed_during_capture')
            if image.size != (rect['right'] - rect['left'], rect['bottom'] - rect['top']):
                raise DesktopAccessError('capture_bounds_mismatch')
            if image.mode != 'RGB' or all(low == high for low, high in image.getextrema()):
                raise DesktopAccessError('window_capture_blank')
            image.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
            with io.BytesIO() as output:
                image.save(output, format='PNG')
                png = output.getvalue()
            if len(png) > MAX_PNG_BYTES:
                raise DesktopAccessError('capture_too_large')
            if cancelled():
                raise DesktopAccessError('cancelled')
            return {'image_png': png, 'width': image.width, 'height': image.height,
                    'window': _public(current, after), 'capture_scope': 'window', 'capture_method': 'PrintWindow'}
        except DesktopAccessError:
            raise
        except Exception:
            raise DesktopAccessError('capture_failed') from None
        finally:
            if image is not None:
                try:
                    image.close()
                except Exception:
                    pass


def control_window(window_id, action, cancelled=None):
    cancelled = cancelled or (lambda: False)
    if not isinstance(action, str) or action not in WINDOW_ACTIONS:
        raise DesktopAccessError('invalid_window_action')
    _parse_id(window_id)
    if cancelled():
        raise DesktopAccessError('cancelled')
    native = _NativeDesktop()
    with native.physical_pixels():
        snapshot = native.snapshot()
        row = _select(snapshot, window_id)
        reason = _protected_reason(row)
        if reason:
            raise DesktopAccessError(reason)
        if cancelled():
            raise DesktopAccessError('cancelled')
        live = native.window(row['hwnd'])
        if live is None or live['pid'] != row['pid']:
            raise DesktopAccessError('stale_window')
        reason = _protected_reason(live)
        if reason:
            raise DesktopAccessError(reason)
        if not live.get('visible') or live.get('cloaked'):
            raise DesktopAccessError('window_not_visible')
        row = live
        if not native.perform(row['hwnd'], action):
            return {'ok': False, 'status': 'requires_user', 'action': action,
                    'reason': 'window_action_denied', 'window': _public(row, snapshot)}
        deadline = time.monotonic() + 2
        while True:
            if cancelled():
                raise DesktopAccessError('cancelled_after_action')
            current = native.window(row['hwnd'])
            gone = current is None or current['pid'] != row['pid']
            confirmed = (gone if action == 'close' else not gone and (
                native.foreground() == row['hwnd'] if action == 'activate' else
                current['minimized'] if action == 'minimize' else
                current['maximized'] and not current['minimized'] if action == 'maximize' else
                # SW_RESTORE returns a window minimized from the maximized
                # state to maximized, which is a successful restore.
                not current['minimized'] if row.get('minimized') else
                not current['maximized'] and not current['minimized']))
            if confirmed:
                latest = dict(snapshot, foreground=native.foreground())
                observed = _public(row if action == 'close' else current, latest)
                if action == 'close':
                    observed.update(capture_allowed=False, capture_reason='window_closed')
                return {'ok': True, 'status': 'closed' if action == 'close' else action + 'd',
                        'action': action, 'window': observed}
            if gone or time.monotonic() >= deadline:
                return {'ok': False, 'status': 'requires_user', 'action': action,
                        'reason': 'close_unconfirmed_or_save_prompt' if action == 'close' else 'window_state_unconfirmed',
                        'window': _public(current or row, snapshot)}
            time.sleep(.05)
