"""Windows master audio and hardware brightness, with isolated bounded helpers.

Importing this module performs no I/O. Native monitor calls run in disposable
processes because a broken DDC/CI driver can block a thread indefinitely.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid


class WindowsControlError(RuntimeError):
    def __init__(self, code, *, outcome_unknown=False):
        self.code = code
        self.outcome_unknown = outcome_unknown
        super().__init__(code + (': outcome_unknown' if outcome_unknown else ''))


def _number(value, lower, upper, name):
    if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value):
        raise WindowsControlError('invalid_' + name)
    return float(value)


def _change(percent, delta, mute=None, *, volume=False):
    if percent is not None:
        _number(percent, 0, 100, 'percent')
    if delta is not None:
        _number(delta, -100, 100, 'delta')
    if percent is not None and delta is not None:
        raise WindowsControlError('percent_and_delta_are_exclusive')
    if mute is not None and (not volume or type(mute) is not bool):
        raise WindowsControlError('invalid_mute')
    if percent is None and delta is None and mute is None:
        raise WindowsControlError('missing_change')


def _target(current, percent, delta):
    return max(0.0, min(100.0, float(percent) if percent is not None else current + float(delta or 0)))


def _volume_operation(action, request, read, write_level, write_mute):
    before, _ = read()
    desired = None
    if action == 'volume_set':
        _change(request.get('percent'), request.get('delta'), request.get('mute'), volume=True)
        if request.get('percent') is not None or request.get('delta') is not None:
            desired = _target(before, request.get('percent'), request.get('delta'))
            write_level(desired)
        if request.get('mute') is not None:
            write_mute(request['mute'])
    level, mute = read()
    confirmed = ((desired is None or abs(level - desired) <= .1)
                 and (request.get('mute') is None or mute == request['mute']))
    # previous_percent lets the completion audit confirm a relative change.
    return {'ok': confirmed, 'level_percent': level, 'mute': mute, 'previous_percent': before,
            'endpoint': 'default_multimedia_output', 'requested_percent': desired,
            'error': None if confirmed else 'readback_mismatch'}


def _ddc_operation(request, read, write):
    _change(request.get('percent'), request.get('delta'))
    current, maximum = read()
    desired = _target(current / maximum * 100, request.get('percent'), request.get('delta'))
    raw_target = round(desired / 100 * maximum)
    if not write(raw_target):
        raise WindowsControlError('brightness_write_failed')
    actual, actual_maximum = read()
    confirmed = actual_maximum == maximum and actual == raw_target
    return {'ok': confirmed, 'level_percent': round(actual / actual_maximum * 100, 2),
            'requested_percent': desired, 'target_percent': round(raw_target / maximum * 100, 2),
            'error': None if confirmed else 'readback_mismatch'}


def _display_id(prefix, identity, index=None):
    digest = hashlib.sha256(identity.casefold().encode('utf-8')).hexdigest()[:20]
    return prefix + ':' + digest + (':' + str(index) if index is not None else '')


def _monitor_key(identity):
    value = str(identity).casefold().removeprefix('\\\\?\\')
    if '#' in value:
        value = '\\'.join(value.split('#')[:3])
    return re.sub(r'_\d+$', '', value)


WMI_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
try {
    $request = [Console]::In.ReadToEnd() | ConvertFrom-Json
    $rows = @(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness | Where-Object Active)
    if ($request.action -eq 'list') {
        $result = @($rows | ForEach-Object {
            @{instance_id=[string]$_.InstanceName; level_percent=[int]$_.CurrentBrightness; levels=@($_.Level)}
        })
        @{ok=$true; displays=$result} | ConvertTo-Json -Depth 5 -Compress
    } elseif ($request.action -eq 'set') {
        $row = @($rows | Where-Object { $_.InstanceName -ceq $request.instance_id })
        if ($row.Count -ne 1) { throw 'display_not_found' }
        $methods = @(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods |
            Where-Object { $_.InstanceName -ceq $request.instance_id })
        if ($methods.Count -ne 1) { throw 'brightness_unsupported' }
        $desired = if ($null -ne $request.percent) { [double]$request.percent } else {
            [double]$row[0].CurrentBrightness + [double]$request.delta
        }
        $desired = [Math]::Min(100, [Math]::Max(0, $desired))
        $level = [int][Math]::Round($desired)
        $levels = @($row[0].Level)
        if ($levels.Count -gt 0) {
            $level = [int]($levels | Sort-Object { [Math]::Abs([double]$_ - $desired) } | Select-Object -First 1)
        }
        $answer = Invoke-CimMethod -InputObject $methods[0] -MethodName WmiSetBrightness -Arguments @{
            Timeout=[uint32]0; Brightness=[byte]$level
        }
        if ([int]$answer.ReturnValue -ne 0) { throw 'brightness_write_failed' }
        $actual = @(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness |
            Where-Object { $_.InstanceName -ceq $request.instance_id })
        if ($actual.Count -ne 1) { throw 'brightness_readback_failed' }
        $confirmed = [int]$actual[0].CurrentBrightness -eq $level
        @{ok=$confirmed; level_percent=[int]$actual[0].CurrentBrightness;
          requested_percent=$desired; target_percent=$level;
          error=$(if ($confirmed) {$null} else {'readback_mismatch'})} | ConvertTo-Json -Compress
    } else { throw 'invalid_action' }
} catch {
    $known = @('display_not_found','brightness_unsupported','brightness_write_failed','brightness_readback_failed')
    $code = if ($known -contains $_.Exception.Message) { $_.Exception.Message } else { 'wmi_unavailable' }
    @{ok=$false; error=$code} | ConvertTo-Json -Compress
}
'''


class WindowsControls:
    def __init__(self, cancelled=None):
        self.cancelled = cancelled or (lambda: False)

    def _run(self, action, payload=None, *, wmi=False, mutation=False):
        if self.cancelled():
            raise WindowsControlError('cancelled')
        if sys.platform != 'win32':
            raise WindowsControlError('windows_required')
        request = dict(payload or {}, action=action)
        if wmi:
            system_root = os.environ.get('SystemRoot', r'C:\Windows')
            command = [str(Path(system_root) / 'System32/WindowsPowerShell/v1.0/powershell.exe'),
                       '-NoProfile', '-NonInteractive', '-Command', WMI_SCRIPT]
        else:
            command = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--worker']
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except OSError:
            raise WindowsControlError('helper_start_failed') from None
        deadline = time.monotonic() + (6 if wmi else 4)
        pending = json.dumps(request, ensure_ascii=True)
        try:
            while True:
                if self.cancelled():
                    raise WindowsControlError('cancelled', outcome_unknown=mutation)
                if time.monotonic() >= deadline:
                    raise WindowsControlError('helper_timeout', outcome_unknown=mutation)
                try:
                    output, _ = process.communicate(input=pending, timeout=.05)
                    break
                except subprocess.TimeoutExpired:
                    pending = None
            if self.cancelled():
                raise WindowsControlError('cancelled', outcome_unknown=mutation)
            try:
                if process.returncode or len(output) > 65536:
                    raise ValueError('invalid helper output')
                result = json.loads(output.lstrip('\ufeff'))
                if not isinstance(result, dict) or type(result.get('ok')) is not bool:
                    raise ValueError('invalid helper result')
            except (ValueError, TypeError):
                raise WindowsControlError('helper_failed', outcome_unknown=mutation) from None
            if not result['ok'] and 'level_percent' not in result:
                raise WindowsControlError(result.get('error', 'control_failed'), outcome_unknown=mutation)
            return result
        finally:
            if process.poll() is None:
                process.kill()
            try:
                process.communicate(timeout=.5)
            except subprocess.TimeoutExpired:
                pass

    def get_volume(self):
        return self._run('volume_get')

    def set_volume(self, percent=None, delta=None, mute=None):
        _change(percent, delta, mute, volume=True)
        return self._run('volume_set', {'percent': percent, 'delta': delta, 'mute': mute}, mutation=True)

    def _brightness_inventory(self):
        monitors = self._run('monitors')['monitors']
        warnings = []
        try:
            internal = self._run('list', wmi=True)['displays']
        except WindowsControlError as error:
            if error.code == 'cancelled':
                raise
            internal = []
            warnings.append({'backend': 'wmi', 'error': error.code})
        panels = {_monitor_key(entry['instance_id']): entry for entry in internal}

        def lookup(monitor):
            panel = panels.get(_monitor_key(monitor['identity']))
            return [self._internal_display(panel, monitor)] if panel else self._external_displays(monitor)

        # Each external monitor answers over its own slow DDC/CI line.
        with ThreadPoolExecutor(4, thread_name_prefix='ina-brightness') as pool:
            displays = [row for rows in pool.map(lookup, monitors) for row in rows]
        seen = {_monitor_key(monitor['identity']) for monitor in monitors}
        displays.extend(self._internal_display(entry, {}) for key, entry in panels.items() if key not in seen)
        return displays, warnings

    def _external_displays(self, monitor):
        try:
            rows = self._run('ddc_get', {'identity': monitor['identity']})['displays']
            return [dict(row, primary=monitor['primary'], internal=False,
                         device_name=monitor['device_name'], _identity=monitor['identity']) for row in rows]
        except WindowsControlError as error:
            if error.code == 'cancelled':
                raise
            return [{'display_id': _display_id('ddc', monitor['identity'], 0),
                     'name': monitor['name'], 'primary': monitor['primary'], 'internal': False,
                     'level_percent': None, 'supported': False, 'error': error.code,
                     'backend': 'ddc', 'device_name': monitor['device_name']}]

    @staticmethod
    def _internal_display(entry, monitor):
        return {'display_id': _display_id('wmi', entry['instance_id']),
                'name': monitor.get('name', 'Internal display'), 'primary': monitor.get('primary', False),
                'internal': True, 'level_percent': entry['level_percent'], 'supported': True, 'error': None,
                'backend': 'wmi', 'device_name': monitor.get('device_name'), '_instance_id': entry['instance_id']}

    @staticmethod
    def _public_display(display):
        return {key: value for key, value in display.items() if not key.startswith('_')}

    def get_brightness(self):
        displays, warnings = self._brightness_inventory()
        return {'ok': True, 'displays': [self._public_display(row) for row in displays], 'warnings': warnings}

    def set_brightness(self, percent=None, delta=None, display_id=None):
        _change(percent, delta)
        if display_id is not None and (not isinstance(display_id, str) or not display_id or len(display_id) > 128):
            raise WindowsControlError('invalid_display_id')
        displays, warnings = self._brightness_inventory()
        if display_id is not None:
            candidates = [row for row in displays if row['display_id'] == display_id]
            if not candidates:
                raise WindowsControlError('display_not_found')
            if not candidates[0]['supported']:
                raise WindowsControlError('brightness_unsupported')
        else:
            if not any(row['supported'] for row in displays):
                raise WindowsControlError('brightness_unsupported')
            candidates = [row for row in displays if row['supported'] and row['primary']]
            if not candidates:
                candidates = [row for row in displays if row['supported'] and row['internal']]
            if len(candidates) != 1:
                raise WindowsControlError('display_selection_required')
        target = candidates[0]
        if self.cancelled():
            raise WindowsControlError('cancelled')
        try:
            if target['backend'] == 'wmi':
                actual = self._run('set', {'instance_id': target['_instance_id'], 'percent': percent, 'delta': delta},
                                   wmi=True, mutation=True)
            else:
                actual = self._run('ddc_set', {'identity': target['_identity'], 'index': target['_index'],
                                              'percent': percent, 'delta': delta}, mutation=True)
            result = dict(self._public_display(target), **actual)
        except WindowsControlError as error:
            if error.code == 'cancelled':
                raise
            result = dict(self._public_display(target), ok=False, level_percent=None,
                          error=error.code, outcome_unknown=error.outcome_unknown)
        return {'ok': result['ok'], 'displays': [result], 'warnings': warnings}


def _volume(action, request):
    class GUID(ctypes.Structure):
        _fields_ = [('data', ctypes.c_ubyte * 16)]
        def __init__(self, value):
            super().__init__()
            self.data[:] = uuid.UUID(value).bytes_le
    ole = ctypes.OleDLL('ole32')
    ole.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    ole.CoInitializeEx.restype = ctypes.c_long
    ole.CoCreateInstance.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, wintypes.DWORD,
                                    ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    ole.CoCreateInstance.restype = ctypes.c_long
    ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    def check(hr):
        if hr < 0:
            raise WindowsControlError('coreaudio_hresult_' + format(hr & 0xffffffff, '08x'))
    def invoke(pointer, index, argtypes, *args):
        table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[index])(pointer, *args)
    check(ole.CoInitializeEx(None, 0))
    enumerator, endpoint, volume = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    try:
        check(ole.CoCreateInstance(ctypes.byref(GUID('bcde0395-e52f-467c-8e3d-c4579291692e')), None, 23,
            ctypes.byref(GUID('a95664d2-9614-4f35-a746-de8db63617e6')), ctypes.byref(enumerator)))
        check(invoke(enumerator, 4, [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)],
                     0, 1, ctypes.byref(endpoint)))
        check(invoke(endpoint, 3, [ctypes.POINTER(GUID), wintypes.DWORD, ctypes.c_void_p,
                                  ctypes.POINTER(ctypes.c_void_p)],
                     ctypes.byref(GUID('5cdf2c82-841e-4546-9722-0cf74078229a')), 23, None, ctypes.byref(volume)))
        def read():
            scalar, muted = ctypes.c_float(), wintypes.BOOL()
            check(invoke(volume, 9, [ctypes.POINTER(ctypes.c_float)], ctypes.byref(scalar)))
            check(invoke(volume, 15, [ctypes.POINTER(wintypes.BOOL)], ctypes.byref(muted)))
            return round(scalar.value * 100, 2), bool(muted.value)
        return _volume_operation(action, request, read,
            lambda desired: check(invoke(volume, 7, [ctypes.c_float, ctypes.c_void_p], desired / 100, None)),
            lambda desired: check(invoke(volume, 14, [wintypes.BOOL, ctypes.c_void_p], desired, None)))
    finally:
        for pointer in (volume, endpoint, enumerator):
            if pointer:
                invoke(pointer, 2, [])
        ole.CoUninitialize()


def _monitors():
    user = ctypes.WinDLL('user32', use_last_error=True)
    class MonitorInfo(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('rect', wintypes.RECT), ('work', wintypes.RECT),
                    ('flags', wintypes.DWORD), ('device', wintypes.WCHAR * 32)]
    class DisplayDevice(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('name', wintypes.WCHAR * 32), ('description', wintypes.WCHAR * 128),
                    ('flags', wintypes.DWORD), ('identity', wintypes.WCHAR * 128), ('key', wintypes.WCHAR * 128)]
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HANDLE, wintypes.HDC,
                                      ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    user.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
    user.GetMonitorInfoW.restype = wintypes.BOOL
    user.EnumDisplayDevicesW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(DisplayDevice), wintypes.DWORD]
    user.EnumDisplayDevicesW.restype = wintypes.BOOL
    user.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), callback_type, wintypes.LPARAM]
    user.EnumDisplayMonitors.restype = wintypes.BOOL
    result = []
    def callback(handle, dc, rect, data):
        info, device = MonitorInfo(), DisplayDevice()
        info.size, device.size = ctypes.sizeof(info), ctypes.sizeof(device)
        if not user.GetMonitorInfoW(handle, ctypes.byref(info)):
            return True
        found = user.EnumDisplayDevicesW(info.device, 0, ctypes.byref(device), 1)
        result.append({'identity': device.identity if found and device.identity else info.device,
                       'name': device.description if found and device.description else info.device,
                       'device_name': info.device, 'primary': bool(info.flags & 1), '_handle': handle})
        return len(result) < 16
    if not user.EnumDisplayMonitors(None, None, callback_type(callback), 0):
        raise WindowsControlError('monitor_enumeration_failed')
    return result


def _ddc(action, request):
    monitors = [row for row in _monitors() if row['identity'] == request.get('identity')]
    if len(monitors) != 1:
        raise WindowsControlError('display_not_found')
    monitor = monitors[0]
    dll = ctypes.WinDLL('dxva2', use_last_error=True)
    class PhysicalMonitor(ctypes.Structure):
        _fields_ = [('handle', wintypes.HANDLE), ('description', wintypes.WCHAR * 128)]
    dll.GetNumberOfPhysicalMonitorsFromHMONITOR.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    dll.GetPhysicalMonitorsFromHMONITOR.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(PhysicalMonitor)]
    dll.DestroyPhysicalMonitors.argtypes = [wintypes.DWORD, ctypes.POINTER(PhysicalMonitor)]
    dll.GetVCPFeatureAndVCPFeatureReply.argtypes = [wintypes.HANDLE, ctypes.c_ubyte, ctypes.c_void_p,
                                                 ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD)]
    dll.SetVCPFeature.argtypes = [wintypes.HANDLE, ctypes.c_ubyte, wintypes.DWORD]
    count = wintypes.DWORD()
    if not dll.GetNumberOfPhysicalMonitorsFromHMONITOR(monitor['_handle'], ctypes.byref(count)) or not 1 <= count.value <= 8:
        raise WindowsControlError('physical_monitor_unavailable')
    handles = (PhysicalMonitor * count.value)()
    if not dll.GetPhysicalMonitorsFromHMONITOR(monitor['_handle'], count.value, handles):
        raise WindowsControlError('physical_monitor_unavailable')
    try:
        def read(handle):
            current, maximum = wintypes.DWORD(), wintypes.DWORD()
            if (not dll.GetVCPFeatureAndVCPFeatureReply(handle, 0x10, None, ctypes.byref(current), ctypes.byref(maximum))
                    or maximum.value == 0 or current.value > maximum.value):
                raise WindowsControlError('ddcci_brightness_unsupported')
            return current.value, maximum.value
        if action == 'ddc_set':
            index = request.get('index')
            if type(index) is not int or not 0 <= index < count.value:
                raise WindowsControlError('display_not_found')
            return _ddc_operation(request, lambda: read(handles[index].handle),
                                  lambda desired: dll.SetVCPFeature(handles[index].handle, 0x10, desired))
        rows = []
        for index, physical in enumerate(handles):
            row = {'display_id': _display_id('ddc', monitor['identity'], index),
                   'name': physical.description or monitor['name'], 'backend': 'ddc', '_index': index}
            try:
                current, maximum = read(physical.handle)
                row.update(level_percent=round(current / maximum * 100, 2), supported=True, error=None)
            except WindowsControlError as error:
                row.update(level_percent=None, supported=False, error=error.code)
            rows.append(row)
        return {'ok': True, 'displays': rows}
    finally:
        dll.DestroyPhysicalMonitors(count.value, handles)


def _worker_main():
    try:
        request = json.loads(sys.stdin.read(8193))
        if not isinstance(request, dict):
            raise WindowsControlError('invalid_request')
        action = request.get('action')
        if action in ('volume_get', 'volume_set'):
            result = _volume(action, request)
        elif action == 'monitors':
            result = {'ok': True, 'monitors': [{key: value for key, value in row.items() if key != '_handle'}
                                              for row in _monitors()]}
        elif action in ('ddc_get', 'ddc_set'):
            result = _ddc(action, request)
        else:
            raise WindowsControlError('invalid_action')
    except WindowsControlError as error:
        result = {'ok': False, 'error': error.code}
    except Exception:
        result = {'ok': False, 'error': 'native_control_failed'}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    _worker_main()
