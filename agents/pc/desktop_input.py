"""Bounded SendInput driver for an already observed foreground window.

Coordinates are relative to the captured image when ``capture_size`` is given,
otherwise to the physical window rectangle. This module never launches an app,
reads the clipboard, captures a screen, or performs network/file operations.
``input_sent`` confirms OS insertion only; the caller must observe the result
and enforce semantic approvals for sending, payment and other consequential UI.
"""

import ctypes
from ctypes import wintypes
import math
import re
import sys
import threading
import time
import unicodedata

from agents.pc.desktop_access import (
    DesktopAccessError, _NativeDesktop, _capture_reason, _parse_id, _select,
)


MAX_TEXT_CHARS = 4000
MAX_ACTION_SECONDS = 8
TYPING_RATE = 200       # characters per second a busy desktop still manages
INPUT_ACK_SECONDS = .5
INPUT_STAMP_SECONDS = .1
DRAG_SECONDS = .3
_LOCK = threading.Lock()
_RECT_KEYS = ('left', 'top', 'right', 'bottom')
_RUN_TITLE = re.compile(r'(?i)\A(?:run|실행)(?:\s*[-–—].*)?\Z')
_MODIFIERS = {'CTRL': 0x11, 'SHIFT': 0x10, 'ALT': 0x12}
_KEYS = {'ENTER': 0x0d, 'TAB': 0x09, 'ESCAPE': 0x1b, 'SPACE': 0x20,
         'BACKSPACE': 0x08, 'DELETE': 0x2e, 'HOME': 0x24, 'END': 0x23,
         'PAGEUP': 0x21, 'PAGEDOWN': 0x22, 'LEFT': 0x25, 'UP': 0x26,
         'RIGHT': 0x27, 'DOWN': 0x28, 'F2': 0x71, 'F3': 0x72, 'F5': 0x74, 'F6': 0x75}
_ALIASES = {'CONTROL': 'CTRL', 'ESC': 'ESCAPE', 'RETURN': 'ENTER',
            'PGUP': 'PAGEUP', 'PGDN': 'PAGEDOWN', 'DEL': 'DELETE'}
_EXTENDED = frozenset(('DELETE', 'HOME', 'END', 'PAGEUP', 'PAGEDOWN', 'LEFT', 'UP', 'RIGHT', 'DOWN'))
_CTRL_KEYS = frozenset(('A', 'F', 'L', 'T', 'W', 'Z', 'Y', 'S', 'B', 'I', 'U',
                        'K', 'N', 'O', 'P', 'G', 'H', 'D', 'E', 'R',
                        'HOME', 'END', 'LEFT', 'RIGHT', 'BACKSPACE', 'DELETE', 'ENTER', 'TAB'))
_SHIFT_KEYS = frozenset(('TAB', 'ENTER', 'HOME', 'END', 'PAGEUP', 'PAGEDOWN', 'LEFT', 'RIGHT', 'UP', 'DOWN'))
_BROWSER_APPS = frozenset(('chrome.exe', 'msedge.exe', 'firefox.exe', 'brave.exe', 'opera.exe', 'vivaldi.exe'))
_EDITOR_APPS = frozenset(('code.exe', 'code - insiders.exe', 'cursor.exe', 'windsurf.exe',
                          'sublime_text.exe', 'devenv.exe'))
_SYSTEM_PRINT_APPS = frozenset(('chrome.exe', 'msedge.exe', 'brave.exe', 'opera.exe', 'vivaldi.exe',
                               'winword.exe', 'excel.exe', 'powerpnt.exe', 'notepad.exe',
                               'acrobat.exe', 'acrord32.exe'))


class DesktopInputError(DesktopAccessError):
    input_sent = False  # True once Windows accepted any event of the action


class _LastInputInfo(ctypes.Structure):
    _fields_ = [('cbSize', ctypes.c_uint32), ('dwTime', ctypes.c_uint32)]


def input_activity_token():
    """Read the current Windows session's last input tick, without injecting input.

    This DWORD is an equality token, not a timestamp to subtract or order: it
    can wrap, and Windows does not guarantee strictly increasing values.
    """
    if sys.platform != 'win32':
        raise DesktopInputError('windows_required')
    try:
        user = ctypes.WinDLL('user32', use_last_error=True)
        method = user.GetLastInputInfo
        method.argtypes, method.restype = [ctypes.POINTER(_LastInputInfo)], wintypes.BOOL
        info = _LastInputInfo(ctypes.sizeof(_LastInputInfo), 0)
        if not method(ctypes.byref(info)):
            raise DesktopInputError('input_activity_unavailable')
        return int(info.dwTime)
    except DesktopInputError:
        raise
    except Exception:
        raise DesktopInputError('input_activity_unavailable') from None


def _input_tick():
    """Windows boot tick used explicitly in INPUT.time (zero means automatic)."""
    try:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetTickCount.argtypes, kernel.GetTickCount.restype = [], ctypes.c_uint32
        return int(kernel.GetTickCount())
    except Exception:
        raise DesktopInputError('input_stamp_unavailable') from None


# Fixed-width Win32 fields keep structure layout correct on 32- and 64-bit
# Python, including platforms used for tests where ctypes.c_long is 64 bits.
class _MouseInput(ctypes.Structure):
    _fields_ = [('dx', ctypes.c_int32), ('dy', ctypes.c_int32),
                ('mouseData', ctypes.c_uint32), ('dwFlags', ctypes.c_uint32),
                ('time', ctypes.c_uint32), ('dwExtraInfo', ctypes.c_size_t)]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [('wVk', ctypes.c_uint16), ('wScan', ctypes.c_uint16),
                ('dwFlags', ctypes.c_uint32), ('time', ctypes.c_uint32),
                ('dwExtraInfo', ctypes.c_size_t)]


class _HardwareInput(ctypes.Structure):
    _fields_ = [('uMsg', ctypes.c_uint32), ('wParamL', ctypes.c_uint16), ('wParamH', ctypes.c_uint16)]


class _InputUnion(ctypes.Union):
    _fields_ = [('mi', _MouseInput), ('ki', _KeyboardInput), ('hi', _HardwareInput)]


class _Input(ctypes.Structure):
    _anonymous_ = ('data',)
    _fields_ = [('type', ctypes.c_uint32), ('data', _InputUnion)]


class _GuiThreadInfo(ctypes.Structure):
    _fields_ = [('cbSize', wintypes.DWORD), ('flags', wintypes.DWORD),
                ('hwndActive', wintypes.HWND), ('hwndFocus', wintypes.HWND),
                ('hwndCapture', wintypes.HWND), ('hwndMenuOwner', wintypes.HWND),
                ('hwndMoveSize', wintypes.HWND), ('hwndCaret', wintypes.HWND),
                ('rcCaret', wintypes.RECT)]


def _key(vk=0, *, scan=0, flags=0):
    return {'kind': 'key', 'vk': vk, 'scan': scan, 'flags': flags}


def _mouse(flags, *, dx=0, dy=0, data=0):
    return {'kind': 'mouse', 'flags': flags, 'dx': dx, 'dy': dy, 'data': data}


def _native_inputs(events):
    values = (_Input * len(events))()
    for result, event in zip(values, events):
        if event['kind'] == 'key':
            result.type = 1
            result.ki = _KeyboardInput(event['vk'], event['scan'], event['flags'], event.get('time', 0), 0)
        else:
            result.type = 0
            result.mi = _MouseInput(event['dx'], event['dy'], event['data'] & 0xffffffff,
                                   event['flags'], event.get('time', 0), 0)
    return values


class _NativeInput(_NativeDesktop):
    def __init__(self):
        super().__init__()
        signatures = {
            'SendInput': ([wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int], wintypes.UINT),
            'GetAsyncKeyState': ([ctypes.c_int], ctypes.c_short),
            'WindowFromPoint': ([wintypes.POINT], wintypes.HWND),
            'GetAncestor': ([wintypes.HWND, wintypes.UINT], wintypes.HWND),
            'GetGUIThreadInfo': ([wintypes.DWORD, ctypes.POINTER(_GuiThreadInfo)], wintypes.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            method = getattr(self.user, name)
            method.argtypes, method.restype = arguments, result

    def send(self, events):
        values = _native_inputs(events)
        return int(self.user.SendInput(len(values), values, ctypes.sizeof(_Input)))

    def input_conflict(self, held_mouse=False):
        # Never release or alter physical user modifiers to make automation work.
        keys = (0x10, 0x11, 0x12, 0x5b, 0x5c, 0x02, 0x04, 0x05, 0x06)
        if not held_mouse:
            keys += (0x01,)
        return any(self.user.GetAsyncKeyState(key) & 0x8000 for key in keys)

    def point_matches(self, handle, x, y):
        hit = self.user.WindowFromPoint(wintypes.POINT(x, y))
        return bool(hit) and int(self.user.GetAncestor(hit, 2) or hit) == handle  # GA_ROOT

    def password_focused(self, handle):
        pid = wintypes.DWORD()
        thread = self.user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        info = _GuiThreadInfo()
        info.cbSize = ctypes.sizeof(info)
        if not thread or not self.user.GetGUIThreadInfo(thread, ctypes.byref(info)):
            raise DesktopInputError('focus_unconfirmed')
        if not info.hwndFocus:
            return False
        name = ctypes.create_unicode_buffer(128)
        self.user.GetClassNameW(info.hwndFocus, name, len(name))
        return ('edit' in name.value.casefold()
                and bool(self._get_long(info.hwndFocus, -16) & 0x20))  # ES_PASSWORD


def _rect(value):
    if (not isinstance(value, dict) or set(value) != set(_RECT_KEYS)
            or any(type(value[key]) is not int or abs(value[key]) > 1_000_000 for key in _RECT_KEYS)
            or value['right'] <= value['left'] or value['bottom'] <= value['top']):
        raise DesktopInputError('invalid_expected_rect')
    return dict(value)


def _dimensions(rect, capture_size):
    if capture_size is None:
        return rect['right'] - rect['left'], rect['bottom'] - rect['top']
    if (not isinstance(capture_size, (list, tuple)) or len(capture_size) != 2
            or any(type(n) is not int or not 1 <= n <= 30000 for n in capture_size)):
        raise DesktopInputError('invalid_capture_size')
    return tuple(capture_size)


def _point(action, x_name, y_name, rect, size):
    x, y = action.get(x_name), action.get(y_name)
    if (type(x) not in (int, float) or type(y) not in (int, float)
            or not math.isfinite(x) or not math.isfinite(y)
            or not 0 <= x < size[0] or not 0 <= y < size[1]):
        raise DesktopInputError('invalid_coordinates')
    width, height = rect['right'] - rect['left'], rect['bottom'] - rect['top']
    return (rect['left'] + min(width - 1, int((x + .5) * width / size[0])),
            rect['top'] + min(height - 1, int((y + .5) * height / size[1])))


def _keys(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 3 or any(not isinstance(k, str) for k in value):
        raise DesktopInputError('invalid_key_chord')
    names = [_ALIASES.get(k.upper(), k.upper()) for k in value]
    if len(set(names)) != len(names):
        raise DesktopInputError('invalid_key_chord')
    mods = frozenset(name for name in names if name in _MODIFIERS)
    primary = [name for name in names if name not in _MODIFIERS]
    if len(primary) != 1:
        raise DesktopInputError('key_chord_not_allowed')
    key = primary[0]
    allowed = (not mods and key in _KEYS
               or mods == {'CTRL'} and key in _CTRL_KEYS
               or mods == {'SHIFT'} and key in _SHIFT_KEYS
               or mods == {'CTRL', 'SHIFT'} and key in ('Z', 'K', 'N', 'O', 'P', 'HOME', 'END', 'LEFT', 'RIGHT', 'TAB')
               or mods == {'ALT'} and key in ('F', 'E', 'V', 'H', 'LEFT', 'RIGHT'))
    if not allowed:
        raise DesktopInputError('key_chord_not_allowed')
    events = [_key(_MODIFIERS[name]) for name in ('CTRL', 'SHIFT', 'ALT') if name in mods]
    vk = _KEYS[key] if key in _KEYS else ord(key)
    events.append(_key(vk, flags=1 if key in _EXTENDED else 0))
    return events + [dict(event, flags=event['flags'] | 2) for event in reversed(events)]


def _check_key_context(events, row):
    """The same shortcut can be navigation in one app and a console in another."""
    keys = frozenset(event['vk'] for event in events if not event['flags'] & 2)
    app = row.get('app', '').casefold()
    if (keys == {0x11, 0x10, ord('K')} and app != 'slack.exe'
            or keys == {0x11, 0x10, ord('N')} and app in _BROWSER_APPS
            or keys == {0x11, 0x10, ord('P')} and app not in _SYSTEM_PRINT_APPS
            or keys == {0x74} and app in _EDITOR_APPS):
        raise DesktopInputError('key_chord_not_allowed_for_app')


def _validate_action(action, rect, size):
    if not isinstance(action, dict) or not isinstance(action.get('type'), str):
        raise DesktopInputError('invalid_input_action')
    kind = action['type']
    fields = {'click': {'type', 'x', 'y', 'button'}, 'double_click': {'type', 'x', 'y', 'button'},
              'type_text': {'type', 'text'}, 'key': {'type', 'keys'},
              'scroll': {'type', 'x', 'y', 'delta'},
              'drag': {'type', 'x', 'y', 'to_x', 'to_y'}}
    if kind not in fields or set(action) - fields[kind]:
        raise DesktopInputError('invalid_input_action')
    result = {'type': kind}
    if kind in ('click', 'double_click', 'scroll', 'drag'):
        result['point'] = _point(action, 'x', 'y', rect, size)
    if kind in ('click', 'double_click'):
        button = action.get('button', 'left')
        if button not in ('left', 'right'):
            raise DesktopInputError('invalid_mouse_button')
        result['button'] = button
    elif kind == 'scroll':
        delta = action.get('delta')
        if type(delta) is not int or not -1200 <= delta <= 1200 or delta == 0:
            raise DesktopInputError('invalid_scroll_delta')
        result['delta'] = delta
    elif kind == 'drag':
        result['destination'] = _point(action, 'to_x', 'to_y', rect, size)
    elif kind == 'type_text':
        text = action.get('text')
        if (not isinstance(text, str) or not 1 <= len(text) <= MAX_TEXT_CHARS
                or any(unicodedata.category(char) in ('Cc', 'Cs') for char in text)):
            raise DesktopInputError('invalid_text')
        result['text'] = text
    else:
        result['events'] = _keys(action.get('keys'))
    return result


def _release(event):
    if event['kind'] == 'key' and not event['flags'] & 2:
        return dict(event, flags=event['flags'] | 2)
    if event['kind'] == 'mouse' and event['flags'] in (2, 8):
        return dict(event, flags=event['flags'] * 2)
    return None


def _held_after(events):
    held = []
    for event in events:
        release = _release(event)
        if release is not None:
            held.append(release)
        else:
            # Down/up events deliberately have different acknowledgement
            # stamps. Timing is not part of the key/button identity.
            identity = {key: value for key, value in event.items() if key != 'time'}
            match = next((item for item in held
                          if {key: value for key, value in item.items() if key != 'time'} == identity), None)
            if match is not None:
                held.remove(match)
    return list(reversed(held))


def _possible_releases(events):
    releases = []
    for event in reversed(events):
        release = _release(event)
        if release is not None and release not in releases:
            releases.append(release)
    return releases


def _cleanup_releases(native, releases):
    """Bounded retries for releases only; never repeat an uncertain action."""
    complete = True
    for event in releases:
        released = False
        for _ in range(2):
            try:
                if native.send([event]) == 1:
                    released = True
                    break
            except Exception:
                pass
        complete = complete and released
    return complete


def _move(point, screen):
    width, height = screen['right'] - screen['left'], screen['bottom'] - screen['top']
    if width <= 1 or height <= 1:
        raise DesktopInputError('invalid_screen_bounds')
    return _mouse(0x0001 | 0x8000 | 0x4000,
                  dx=round((point[0] - screen['left']) * 65535 / (width - 1)),
                  dy=round((point[1] - screen['top']) * 65535 / (height - 1)))


def perform_input(window_id, expected_rect, action, *, capture_size=None, cancelled=None,
                  expected_activity=None):
    """Insert one bounded action, or raise a safe-code DesktopInputError.

    ``scroll.delta`` is native wheel units (120 = one notch, positive up).
    ``drag`` uses x/y and to_x/to_y.
    Text must contain 1–4000 printable characters; Enter/Tab are separate keys.
    ``expected_activity`` binds the first insertion to an observed last-input
    tick. Each SendInput batch's last event carries an explicit nonzero boot
    tick; preceding events have a different pending tick. The driver waits for
    that final tick to appear in GetLastInputInfo. Unfamiliar input
    during this bounded wait is never adopted. The returned
    ``input_activity_token`` is the acknowledged tick, not a later sample.
    Without expected_activity, the legacy insertion-only API is preserved.
    No visual success claim is made; inspect again after each submitted action.
    """
    try:
        target_handle, target_pid = _parse_id(window_id)
    except DesktopAccessError as error:
        raise DesktopInputError(error.code) from None
    rect = _rect(expected_rect)
    request = _validate_action(action, rect, _dimensions(rect, capture_size))
    if expected_activity is not None and (type(expected_activity) is not int
                                          or not 0 <= expected_activity <= 0xffffffff):
        raise DesktopInputError('invalid_expected_activity')
    cancelled = cancelled or (lambda: False)
    if cancelled():
        raise DesktopInputError('cancelled')
    if not _LOCK.acquire(blocking=False):
        raise DesktopInputError('input_busy')
    sent = 0
    held_drag = False
    native = None
    deadline = time.monotonic() + MAX_ACTION_SECONDS + len(request.get('text') or '') / TYPING_RATE
    try:
        native = _NativeInput()
        with native.physical_pixels():
            baseline = None
            acknowledged_activity = expected_activity

            def guard(point=None):
                nonlocal baseline
                if cancelled():
                    raise DesktopInputError('cancelled_after_input' if sent else 'cancelled')
                if time.monotonic() >= deadline:
                    raise DesktopInputError('input_timeout')
                if acknowledged_activity is not None and input_activity_token() != acknowledged_activity:
                    raise DesktopInputError('user_interrupted')
                snapshot = native.snapshot()
                row = _select(snapshot, window_id)
                reason = _capture_reason(row, snapshot, for_input=True)
                if reason:
                    raise DesktopInputError(reason)
                if row['rect'] != rect:
                    raise DesktopInputError('window_bounds_changed')
                if row.get('class_name') == '#32770' and _RUN_TITLE.fullmatch(row.get('title', '')):
                    raise DesktopInputError('protected_window')
                if request['type'] == 'key':
                    _check_key_context(request['events'], row)
                # Editors commonly add an unsaved marker to the title after
                # the first chunk. The protected-title guard still runs above.
                identity = (row.get('app'), row.get('class_name'))
                if baseline is not None and identity != baseline:
                    raise DesktopInputError('window_changed')
                baseline = identity
                if native.input_conflict(held_mouse=held_drag):
                    raise DesktopInputError('physical_input_active')
                if native.password_focused(row['hwnd']):
                    raise DesktopInputError('protected_input')
                if point is not None and not native.point_matches(row['hwnd'], *point):
                    raise DesktopInputError('point_not_in_target_window')
                # A snapshot/metadata query is not an atomic foreground lock.
                # Narrow the unavoidable Win32 race immediately before insertion.
                live = native.window(row['hwnd'])
                if (native.foreground() != row['hwnd'] or live is None
                        or live['pid'] != row['pid'] or live['rect'] != rect
                        or (live.get('app'), live.get('class_name')) != identity
                        or live.get('title') != row.get('title')):
                    raise DesktopInputError('window_changed')
                if cancelled():
                    raise DesktopInputError('cancelled_after_input' if sent else 'cancelled')
                if time.monotonic() >= deadline:
                    raise DesktopInputError('input_timeout')
                if acknowledged_activity is not None and input_activity_token() != acknowledged_activity:
                    raise DesktopInputError('user_interrupted')
                return snapshot['virtual_rect']

            def acknowledgement_guard(*, check_modifiers):
                # A double-click can legitimately open a new same-process
                # window. Do not demand that the original HWND remain focused,
                # but never acknowledge input after an unrelated app takes over.
                if cancelled():
                    raise DesktopInputError('cancelled_after_input')
                if time.monotonic() >= deadline:
                    raise DesktopInputError('input_timeout')
                snapshot = native.snapshot()
                row = next((item for item in snapshot['windows']
                            if item['hwnd'] == snapshot['foreground']), None)
                if (row is None or row['pid'] != target_pid or not baseline
                        or row.get('app') != baseline[0]):
                    raise DesktopInputError('window_changed')
                reason = _capture_reason(row, snapshot, for_input=True)
                if reason:
                    raise DesktopInputError(reason)
                if row['hwnd'] == target_handle and row['rect'] != rect:
                    raise DesktopInputError('window_bounds_changed')
                if check_modifiers and native.input_conflict(held_mouse=held_drag):
                    raise DesktopInputError('physical_input_active')
                live = native.window(row['hwnd'])
                if (live is None or native.foreground() != row['hwnd']
                        or live['pid'] != row['pid'] or live['rect'] != row['rect']
                        or live.get('app') != row.get('app')):
                    raise DesktopInputError('window_changed')

            def prepare_stamp():
                stamp_deadline = min(deadline, time.monotonic() + INPUT_STAMP_SECONDS)
                while True:
                    guard()
                    stamp = _input_tick()
                    if type(stamp) is not int or not 0 <= stamp <= 0xffffffff:
                        raise DesktopInputError('input_stamp_unavailable')
                    if stamp and stamp != acknowledged_activity:
                        if input_activity_token() != acknowledged_activity:
                            raise DesktopInputError('user_interrupted')
                        return stamp
                    if time.monotonic() >= stamp_deadline:
                        raise DesktopInputError('input_stamp_unavailable')
                    time.sleep(.005)

            def acknowledge(stamp, pending_stamp):
                nonlocal acknowledged_activity
                ack_deadline = min(deadline, time.monotonic() + INPUT_ACK_SECONDS)
                while True:
                    observed = input_activity_token()
                    if observed not in (acknowledged_activity, pending_stamp, stamp):
                        raise DesktopInputError('user_interrupted')
                    # Pending events can include our own modifier/button down.
                    # All identity/protection/cancellation checks still run;
                    # physical modifiers are mandatory after the final event.
                    acknowledgement_guard(check_modifiers=False)
                    # Check again after native queries; never hide a user event
                    # that arrived during those queries behind our own stamp.
                    after = input_activity_token()
                    if after not in (acknowledged_activity, pending_stamp, stamp):
                        raise DesktopInputError('user_interrupted')
                    if after == stamp:
                        acknowledgement_guard(check_modifiers=True)
                        if input_activity_token() != stamp:
                            raise DesktopInputError('user_interrupted')
                        acknowledged_activity = stamp
                        return
                    if time.monotonic() >= ack_deadline:
                        raise DesktopInputError('input_ack_timeout')
                    time.sleep(.005)

            def send(events):
                nonlocal sent
                stamp = prepare_stamp() if acknowledged_activity is not None else None
                if stamp is not None:
                    pending_stamp = stamp - 1 if stamp > 1 else 0xffffffff
                    events = [dict(event, time=pending_stamp) for event in events[:-1]] + [dict(events[-1], time=stamp)]
                try:
                    count = native.send(events)
                except Exception:
                    # Exception text may include private application data, and
                    # it is unknown whether Windows took any of the events.
                    released = _cleanup_releases(native, _possible_releases(events))
                    failure = DesktopInputError('input_delivery_failed' if released else 'input_release_failed')
                    failure.input_sent = True
                    raise failure from None
                if type(count) is not int or not 0 <= count <= len(events):
                    count = 0
                sent += count
                if count != len(events):
                    releases = _held_after(events[:count])
                    released = _cleanup_releases(native, releases)
                    raise DesktopInputError('input_delivery_failed' if released else 'input_release_failed')
                if stamp is not None:
                    acknowledge(stamp, pending_stamp)

            kind = request['type']
            if kind in ('click', 'double_click'):
                screen = guard(request['point'])
                down = 2 if request['button'] == 'left' else 8
                events = [_move(request['point'], screen), _mouse(down), _mouse(down * 2)]
                if kind == 'double_click':
                    events += [_mouse(down), _mouse(down * 2)]
                send(events)
            elif kind == 'scroll':
                screen = guard(request['point'])
                send([_move(request['point'], screen), _mouse(0x0800, data=request['delta'])])
            elif kind == 'key':
                guard()
                send(request['events'])
            elif kind == 'type_text':
                # A short chunk bounds how much can arrive before a focus change
                # or cancellation is noticed. Never split a surrogate pair.
                for offset in range(0, len(request['text']), 16):
                    guard()
                    data = request['text'][offset:offset + 16].encode('utf-16-le')
                    events = []
                    for index in range(0, len(data), 2):
                        unit = int.from_bytes(data[index:index + 2], 'little')
                        events.extend((_key(scan=unit, flags=4), _key(scan=unit, flags=6)))
                    send(events)
            else:  # drag: only left button, every point remains inside target.
                screen = guard(request['point'])
                # ACK checks must know that this action owns the held button.
                held_drag = True
                try:
                    send([_move(request['point'], screen), _mouse(2)])
                    steps = 10
                    for step in range(1, steps + 1):
                        time.sleep(DRAG_SECONDS / steps)
                        point = tuple(round(start + (end - start) * step / steps)
                                      for start, end in zip(request['point'], request['destination']))
                        screen = guard(point)
                        send([_move(point, screen)])
                    send([_mouse(4)])
                    held_drag = False
                finally:
                    # Release even after cancellation, focus loss or a failed
                    # move. Do not stamp/ACK error cleanup or mask the error.
                    if held_drag:
                        _cleanup_releases(native, [_mouse(4)])
                        held_drag = False
            if cancelled():
                raise DesktopInputError('cancelled_after_input')
            result = {'ok': True, 'status': 'input_sent', 'action': kind,
                      'window_id': window_id, 'events_sent': sent}
            if acknowledged_activity is not None:
                result.update(input_activity_token=acknowledged_activity, input_acknowledged=True)
            return result
    except Exception as error:
        failure = (error if isinstance(error, DesktopInputError) else
                   DesktopInputError(error.code if isinstance(error, DesktopAccessError) else 'input_failed'))
        failure.input_sent = failure.input_sent or bool(sent)
        raise failure from None
    finally:
        if held_drag and native is not None:
            _cleanup_releases(native, [_mouse(4)])
        _LOCK.release()
