"""Optional, bounded Windows UI Automation observation of one foreground app.

Only accessibility names and control metadata are read, never control values,
TextPattern document ranges, clipboard content, or passwords. A short-lived
Python helper bounds unresponsive providers. Importing starts no helper or UIA.
All rectangles use physical desktop pixels; element IDs last for one snapshot.
"""

from collections import deque
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

from desktop_access import (
    OWN_PROCESSES, DesktopAccessError, _NativeDesktop, _capture_reason, _parse_id, _select,
)

ROOT = Path(__file__).resolve().parent
MAX_OUTPUT_BYTES = 160_000
MAX_NAME_LENGTH = 300
MAX_TEXT_CHARS = 12_000
MAX_ELEMENTS = 100
MAX_DEPTH = 7
HELPER_SECONDS = 3.0
TREE_SECONDS = 1.5
CONTROL_TYPES = {
    50000: 'Button', 50001: 'Calendar', 50002: 'CheckBox', 50003: 'ComboBox',
    50004: 'Edit', 50005: 'Hyperlink', 50006: 'Image', 50007: 'ListItem',
    50008: 'List', 50009: 'Menu', 50010: 'MenuBar', 50011: 'MenuItem',
    50012: 'ProgressBar', 50013: 'RadioButton', 50014: 'ScrollBar',
    50015: 'Slider', 50016: 'Spinner', 50017: 'StatusBar', 50018: 'Tab',
    50019: 'TabItem', 50020: 'Text', 50021: 'ToolBar', 50022: 'ToolTip',
    50023: 'Tree', 50024: 'TreeItem', 50025: 'Custom', 50026: 'Group',
    50027: 'Thumb', 50028: 'DataGrid', 50029: 'DataItem', 50030: 'Document',
    50031: 'SplitButton', 50032: 'Window', 50033: 'Pane', 50034: 'Header',
    50035: 'HeaderItem', 50036: 'Table', 50037: 'TitleBar',
    50038: 'Separator', 50039: 'SemanticZoom', 50040: 'AppBar',
}


def _unavailable(reason):
    return {'ok': False, 'available': False, 'reason': reason, 'elements': [],
            'focused_element': None, 'focus_confirmed': False, 'untrusted_data': True}


def _guard(native, window_id, expected_rect=None):
    snapshot = native.snapshot()
    row = _select(snapshot, window_id)
    reason = _capture_reason(row, snapshot, for_input=True)
    if reason:
        raise DesktopAccessError(reason)
    if expected_rect is not None and row['rect'] != expected_rect:
        raise DesktopAccessError('window_changed_during_observation')
    return row


def _run_helper(payload, cancelled):
    process = None
    try:
        process = subprocess.Popen(
            [sys.executable, '-s', '-B', str(Path(__file__).resolve()),
             '--snapshot', json.dumps(payload, separators=(',', ':'))],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), cwd=str(ROOT),
        )
        deadline = time.monotonic() + HELPER_SECONDS
        while True:
            if cancelled():
                return _unavailable('cancelled')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _unavailable('uia_timeout')
            try:
                output, _ = process.communicate(timeout=min(.05, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        if process.returncode != 0 or not output or len(output) > MAX_OUTPUT_BYTES:
            return _unavailable('uia_unavailable')
        result = json.loads(output.decode('utf-8'))
        if not isinstance(result, dict):
            return _unavailable('uia_invalid_result')
        return result
    except (OSError, ValueError, UnicodeError):
        return _unavailable('uia_unavailable')
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
            try:
                process.communicate(timeout=.5)
            except (subprocess.TimeoutExpired, OSError):
                pass


def _clean_result(result, window_id):
    if result.get('ok') is not True:
        reason = result.get('reason')
        return _unavailable(reason if reason in {
            'cancelled', 'uia_timeout', 'uia_dependency_missing', 'uia_invalid_result',
            'uia_unavailable', 'window_changed_during_observation', 'stale_window',
            'window_not_foreground', 'protected_window',
        } else 'uia_unavailable')
    if not isinstance(result.get('elements'), list) or len(result['elements']) > MAX_ELEMENTS:
        return _unavailable('uia_invalid_result')
    remaining = MAX_TEXT_CHARS

    def clean(row):
        nonlocal remaining
        if not isinstance(row, dict):
            raise ValueError('Invalid element')
        control_id = row.get('control_type_id')
        rect = row.get('rect')
        if (type(control_id) is not int or not isinstance(rect, dict)
                or set(rect) != {'left', 'top', 'right', 'bottom'}
                or any(type(value) is not int or abs(value) > 1_000_000 for value in rect.values())
                or rect['right'] <= rect['left'] or rect['bottom'] <= rect['top']):
            raise ValueError('Invalid element bounds')
        password = row.get('is_password') is True
        name = '' if password else str(row.get('name', ''))[:min(MAX_NAME_LENGTH, remaining)]
        remaining -= len(name)
        identifier = row.get('id')
        if not isinstance(identifier, str) or not identifier.startswith('uia:') or len(identifier) > 32:
            raise ValueError('Invalid element ID')
        return {'id': identifier, 'name': name,
                'control_type': CONTROL_TYPES.get(control_id, 'Unknown'),
                'control_type_id': control_id, 'rect': dict(rect),
                'enabled': row.get('enabled') is True, 'focused': row.get('focused') is True,
                'is_password': password, 'keyboard_focusable': row.get('keyboard_focusable') is True}

    try:
        rows = [clean(row) for row in result['elements']]
        focus_confirmed = result.get('focus_confirmed') is True
        focused = clean(result['focused_element']) if focus_confirmed and result.get('focused_element') else None
    except (ValueError, TypeError):
        return _unavailable('uia_invalid_result')
    return {'ok': True, 'available': bool(rows or focused), 'window_id': window_id,
            'elements': rows, 'focused_element': focused,
            'focus_confirmed': focus_confirmed and focused is not None,
            'truncated': result.get('truncated') is True or remaining <= 0,
            'coordinate_space': 'physical_desktop_pixels', 'untrusted_data': True}


def observe_window(window_id, expected_rect=None, cancelled=None):
    """Observe a known foreground window; unsupported/hung UIA is a clean fallback."""
    cancelled = cancelled or (lambda: False)
    try:
        _parse_id(window_id)
        if cancelled():
            return _unavailable('cancelled')
        if sys.platform != 'win32':
            return _unavailable('windows_required')
        if importlib.util.find_spec('comtypes') is None:
            return _unavailable('uia_dependency_missing')
        native = _NativeDesktop()
        with native.physical_pixels():
            before = _guard(native, window_id, expected_rect)
            result = _run_helper({'window_id': window_id, 'rect': before['rect']}, cancelled)
            if cancelled():
                return _unavailable('cancelled')
            after = _guard(native, window_id, before['rect'])
            if before['title'] != after['title'] or before['app'] != after['app']:
                return _unavailable('window_changed_during_observation')
            return _clean_result(result, window_id)
    except DesktopAccessError as error:
        return _unavailable(error.code)
    except Exception:
        return _unavailable('uia_unavailable')


def _backend():
    # MTA and a separate process prevent provider callbacks blocking Ina's UI.
    sys.coinit_flags = 0
    cache = ROOT / '.cache' / 'uia-com'
    cache.mkdir(parents=True, exist_ok=True)
    import comtypes
    # Select our ignored local cache before importing client; otherwise its
    # import-time cache discovery can write to site-packages or AppData.
    try:
        import comtypes.gen
    except ImportError:
        package = types.ModuleType('comtypes.gen')
        package.__path__ = []
        sys.modules['comtypes.gen'] = package
        comtypes.gen = package
    comtypes.gen.__path__ = [str(cache)] + [
        path for path in comtypes.gen.__path__ if path != str(cache)]
    import comtypes.client
    comtypes.client.gen_dir = str(cache)
    system_directory = ctypes.create_unicode_buffer(32768)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetSystemDirectoryW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
    kernel.GetSystemDirectoryW.restype = ctypes.c_uint
    size = kernel.GetSystemDirectoryW(system_directory, len(system_directory))
    if not 0 < size < len(system_directory):
        raise RuntimeError('System directory unavailable')
    library = comtypes.client.GetModule(str(Path(system_directory.value) / 'UIAutomationCore.dll'))
    return comtypes.client.CreateObject(library.CUIAutomation, interface=library.IUIAutomation)


def _element(element, identifier, bounds, text_budget, *, force_password=False):
    # IsPassword is checked before reading Name, even for an unusual provider
    # which exposes password text through its accessibility name.
    password = force_password or bool(element.CurrentIsPassword)
    if bool(element.CurrentIsOffscreen):
        return None
    box = element.CurrentBoundingRectangle
    rect = {'left': max(int(box.left), bounds['left']), 'top': max(int(box.top), bounds['top']),
            'right': min(int(box.right), bounds['right']), 'bottom': min(int(box.bottom), bounds['bottom'])}
    if rect['right'] <= rect['left'] or rect['bottom'] <= rect['top']:
        return None
    name = '' if password else str(element.CurrentName or '')[:min(MAX_NAME_LENGTH, text_budget)]
    return {'id': identifier, 'name': name, 'control_type_id': int(element.CurrentControlType),
            'rect': rect, 'enabled': bool(element.CurrentIsEnabled),
            'focused': bool(element.CurrentHasKeyboardFocus), 'is_password': password,
            'keyboard_focusable': bool(element.CurrentIsKeyboardFocusable)}


def _collect(automation, root, bounds, maximum, max_depth, seconds):
    walker = automation.ControlViewWalker
    deadline = time.monotonic() + seconds
    queue = deque([(root, 0)])
    rows, remaining, visited, truncated = [], MAX_TEXT_CHARS, 0, False
    focused = None
    # Focus is queried first so a large tree cannot starve the input-safety check.
    try:
        candidate = automation.GetFocusedElement()
        ancestor = candidate
        protected_ancestor = False
        for _ in range(32):
            if not ancestor or time.monotonic() >= deadline:
                break
            protected_ancestor = protected_ancestor or bool(ancestor.CurrentIsPassword)
            if automation.CompareElements(ancestor, root):
                focused = _element(candidate, 'uia:focused', bounds, remaining,
                                   force_password=protected_ancestor)
                if focused:
                    remaining -= len(focused['name'])
                break
            ancestor = walker.GetParentElement(ancestor)
    except Exception:
        pass
    while queue and len(rows) < maximum and visited < maximum * 3:
        if time.monotonic() >= deadline:
            truncated = True
            break
        element, depth = queue.popleft()
        visited += 1
        try:
            row = _element(element, f'uia:{visited}', bounds, remaining)
            if row:
                rows.append(row)
                remaining -= len(row['name'])
            # Never walk password subtrees, even if a faulty provider exposes
            # descendants as ordinary text controls.
            if bool(element.CurrentIsPassword):
                continue
            if depth >= max_depth:
                truncated = True
                continue
            child = walker.GetFirstChildElement(element)
            while child:
                if len(queue) + visited >= maximum * 3 or time.monotonic() >= deadline:
                    truncated = True
                    break
                queue.append((child, depth + 1))
                child = walker.GetNextSiblingElement(child)
        except Exception:
            truncated = True
    return {'ok': True, 'elements': rows, 'focused_element': focused,
            'focus_confirmed': focused is not None, 'truncated': truncated or bool(queue)}


def _helper(payload):
    try:
        native = _NativeDesktop()
        with native.physical_pixels():
            row = _guard(native, payload['window_id'], payload['rect'])
            automation = _backend()
            root = automation.ElementFromHandle(row['hwnd'])
            if (not root or int(root.CurrentProcessId) != row['pid']
                    or int(root.CurrentNativeWindowHandle) != row['hwnd']):
                return _unavailable('stale_window')
            result = _collect(automation, root, row['rect'], MAX_ELEMENTS, MAX_DEPTH, TREE_SECONDS)
            _guard(native, payload['window_id'], row['rect'])
            return result
    except ImportError:
        return _unavailable('uia_dependency_missing')
    except DesktopAccessError as error:
        return _unavailable(error.code)
    except Exception:
        return _unavailable('uia_unavailable')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--snapshot':
        # This short process works for Ina, whose chat window may lie on top.
        OWN_PROCESSES.add(os.getppid())
        try:
            print(json.dumps(_helper(json.loads(sys.argv[2])), ensure_ascii=True))
        except Exception:
            print('{"ok":false,"reason":"uia_invalid_request"}')
