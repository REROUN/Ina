"""On-demand Windows WinRT location with a memory-only cache and cancellation.

No IP-location service, persistent coordinates, or permission changes are used.
Windows PowerShell supplies the built-in WinRT/.NET adapter; no package is needed.
"""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

_CACHE_SECONDS = 300.0
_PROCESS_SECONDS = 13.0
_cache = None
_cached_at = 0.0
_cache_ttl = _CACHE_SECONDS
_lock = threading.Lock()

# RequestAccessAsync requires a foreground UI; this hidden helper honours
# existing Windows access and reports denial without opening a permission dialog.
# https://learn.microsoft.com/uwp/api/windows.devices.geolocation.geolocator.getgeopositionasync
_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$locator = $null
$operation = $null
$task = $null
$phase = 'initializing'
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    [void][Windows.Devices.Geolocation.Geolocator,Windows.Devices.Geolocation,ContentType=WindowsRuntime]
    [void][Windows.Devices.Geolocation.Geoposition,Windows.Devices.Geolocation,ContentType=WindowsRuntime]
    [void][Windows.Devices.Geolocation.PositionAccuracy,Windows.Devices.Geolocation,ContentType=WindowsRuntime]
    $adapter = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
        $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    if ($null -eq $adapter) { throw [NotSupportedException]::new('WinRT adapter unavailable') }
    $locator = [Windows.Devices.Geolocation.Geolocator]::new()
    $locator.DesiredAccuracy = [Windows.Devices.Geolocation.PositionAccuracy]::Default
    $phase = 'locating'
    $operation = $locator.GetGeopositionAsync([TimeSpan]::FromMinutes(5), [TimeSpan]::FromSeconds(10))
    $task = $adapter.MakeGenericMethod([Windows.Devices.Geolocation.Geoposition]).Invoke($null, @($operation))
    if (-not $task.Wait(10000)) { throw [TimeoutException]::new('Location timeout') }
    $coordinate = $task.Result.Coordinate
    $point = $coordinate.Point.Position
    @{latitude=$point.Latitude; longitude=$point.Longitude;
      accuracy_m=$coordinate.Accuracy;
      timestamp=$coordinate.Timestamp.ToUniversalTime().ToString('o');
      position_source=$coordinate.PositionSource.ToString();
      status=$locator.LocationStatus.ToString(); permission='Granted';
      source='Windows location service'; provider='WinRT Geolocator'} | ConvertTo-Json -Compress
} catch {
    $failure = $_.Exception
    while ($null -ne $failure.InnerException) { $failure = $failure.InnerException }
    $hresult = '{0:X8}' -f $failure.HResult
    $status = 'Unknown'
    if ($null -ne $locator) {
        try { $status = $locator.LocationStatus.ToString() } catch {}
    }
    $code = 'location_provider_failed'
    if ($failure -is [UnauthorizedAccessException] -or $hresult -eq '80070005') {
        $code = 'location_permission_denied'
    } elseif ($status -eq 'Disabled') {
        $code = 'location_service_disabled'
    } elseif ($status -eq 'NotAvailable') {
        $code = 'location_not_supported'
    } elseif ($status -eq 'NoData') {
        $code = 'location_no_data'
    } elseif ($failure -is [TimeoutException] -or $hresult -in @('800705B4','80070102')) {
        $code = 'location_timeout'
    } elseif ($phase -eq 'initializing') {
        $code = 'location_provider_unavailable'
    }
    @{error=$code; status=$status; hresult=$hresult; provider='WinRT Geolocator'} | ConvertTo-Json -Compress
} finally {
    if ($null -ne $operation) {
        if ($null -eq $task -or -not $task.IsCompleted) {
            try { $operation.Cancel() } catch {}
        }
        try { $operation.Close() } catch {}
    }
}
exit 0
'''

_MESSAGES = {
    'cancelled': '현재 위치 조회가 취소되었습니다.',
    'location_permission_denied': 'Windows가 위치 접근을 거부했습니다. 설정 > 개인정보 및 보안 > 위치에서 위치 서비스와 앱의 위치 접근을 확인해 주세요.',
    'location_service_disabled': 'Windows 위치 서비스가 꺼져 있거나 정책으로 비활성화되어 있습니다. 설정 > 개인정보 및 보안 > 위치를 확인해 주세요.',
    'location_no_data': 'Windows 위치 서비스에 연결했지만 현재 위치 신호를 받지 못했습니다. 권한 거부와는 다른 문제입니다. Wi-Fi를 켜고 잠시 뒤 다시 시도하거나 이번 조회에 사용할 지역을 알려 주세요.',
    'location_not_supported': '이 PC에서 Windows 위치 제공자를 사용할 수 없습니다. 이번 날씨 조회에 사용할 지역을 알려 주세요.',
    'location_timeout': 'Windows 현재 위치 조회가 제한 시간 안에 완료되지 않았습니다. 잠시 뒤 다시 시도하거나 이번 조회에 사용할 지역을 알려 주세요.',
    'location_provider_unavailable': 'Windows 위치 API를 초기화하지 못했습니다. Windows PowerShell과 위치 서비스 사용 가능 여부를 확인해야 합니다.',
    'location_provider_failed': 'Windows 위치 제공자가 오류를 반환했습니다. 위치를 확인한 것처럼 말하거나 임의의 도시로 대체하지 마세요.',
    'location_process_failed': 'Windows 위치 조회 도우미를 실행하지 못했습니다. 위치 권한이 거부된 것으로 단정하지 마세요.',
    'location_invalid_response': 'Windows 위치 응답이 올바르지 않거나 오래되었습니다. 위치를 추측하지 마세요.',
    'location_unavailable': 'Windows 현재 위치를 확인하지 못했습니다. 임의의 도시로 대체하지 마세요.',
}


def _error(code, **details):
    if not isinstance(code, str) or code not in _MESSAGES:
        code = 'location_unavailable'
    allowed = {key: value for key, value in details.items()
               if key in ('status', 'permission', 'provider', 'hresult')
               and isinstance(value, str) and len(value) <= 64}
    return {'error': code, 'message': _MESSAGES[code], **allowed}


def _utcnow():
    return datetime.now(timezone.utc)


def _stop_process(process):
    try:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_provider(cancelled):
    executable = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    try:
        process = subprocess.Popen(
            [str(executable), '-NoProfile', '-NonInteractive', '-Command', _SCRIPT],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding='utf-8', errors='replace',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except OSError:
        return _error('location_process_failed')
    deadline = time.monotonic() + _PROCESS_SECONDS
    try:
        while True:
            if cancelled():
                return _error('cancelled')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _error('location_timeout')
            try:
                output, _ = process.communicate(timeout=min(0.1, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        if cancelled():
            return _error('cancelled')
        if process.returncode != 0:
            return _error('location_process_failed')
        if not isinstance(output, str) or len(output) > 16 * 1024:
            return _error('location_invalid_response')
        try:
            result = json.loads(output.lstrip('\ufeff'))
        except ValueError:
            return _error('location_invalid_response')
        return result if isinstance(result, dict) else _error('location_invalid_response')
    except OSError:
        return _error('location_process_failed')
    finally:
        if process.poll() is None:
            _stop_process(process)


def _validated(data):
    if data.get('error'):
        return _error(data['error'], **{key: data.get(key) for key in ('status', 'permission', 'provider', 'hresult')}), 0
    try:
        if isinstance(data.get('latitude'), bool) or isinstance(data.get('longitude'), bool):
            raise ValueError('Invalid coordinates')
        lat, lon = float(data['latitude']), float(data['longitude'])
        if not math.isfinite(lat) or not math.isfinite(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError('Invalid coordinates')
        stamp = datetime.fromisoformat(data['timestamp'].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            raise ValueError('Missing location timezone')
        age = (_utcnow() - stamp.astimezone(timezone.utc)).total_seconds()
        if age > _CACHE_SECONDS or age < -60:
            raise ValueError('Stale location')
    except (KeyError, ValueError, TypeError, AttributeError):
        return _error('location_invalid_response'), 0
    try:
        accuracy = float(data.get('accuracy_m'))
        if isinstance(data.get('accuracy_m'), bool) or not math.isfinite(accuracy) or accuracy < 0:
            accuracy = None
    except (ValueError, TypeError):
        accuracy = None
    result = {
        'latitude': round(lat, 3), 'longitude': round(lon, 3), 'accuracy_m': accuracy,
        'timestamp': stamp.isoformat(), 'source': 'Windows location service',
        'provider': 'WinRT Geolocator', 'cached': False,
    }
    for field in ('position_source', 'status', 'permission'):
        if isinstance(data.get(field), str) and len(data[field]) <= 64:
            result[field] = data[field]
    return result, max(0.0, _CACHE_SECONDS - max(0.0, age))


def locate(cancelled=None):
    """Return a position or a distinct failure; cancellation also stops the helper."""
    global _cache, _cached_at, _cache_ttl
    cancelled = cancelled or (lambda: False)
    while not _lock.acquire(timeout=0.1):
        if cancelled():
            return _error('cancelled')
    try:
        if cancelled():
            return _error('cancelled')
        if _cache is not None and time.monotonic() - _cached_at < _cache_ttl:
            return {**_cache, 'cached': True}
        if os.name != 'nt':
            return _error('location_not_supported')
        data = _run_provider(cancelled)
        if cancelled():
            return _error('cancelled')
        result, ttl = _validated(data)
        if 'error' not in result:
            _cache, _cached_at, _cache_ttl = dict(result), time.monotonic(), ttl
        return result
    finally:
        _lock.release()
