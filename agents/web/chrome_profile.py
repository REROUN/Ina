"""Identify and attach to an existing Chrome profile without copying its data.

Only profile display names and directory names are read from Local State. The
debugging endpoint is the user-approved Chrome 144+ endpoint; no debug flags or
new user data directory are created. Importing this module does no I/O.
"""

from dataclasses import dataclass
import json
import ntpath
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import unicodedata
from urllib.parse import urlsplit


class ChromeProfileError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ChromeProfile:
    executable: Path
    user_data_dir: Path
    directory: str
    name: str
    gaia_name: str

    @property
    def profile_path(self):
        return self.user_data_dir / self.directory


def default_chrome_user_data_dir():
    # LOCALAPPDATA can refer to a sandbox's redirected location. The real user's
    # home identifies the existing Chrome profile, rather than an empty sandbox.
    return Path.home() / 'AppData' / 'Local' / 'Google' / 'Chrome' / 'User Data'


def _name(value):
    return unicodedata.normalize('NFKC', value).strip() if isinstance(value, str) else ''


def _directory(value):
    if not isinstance(value, str) or not re.fullmatch(r'Default|Profile [0-9]+', value):
        raise ChromeProfileError('chrome_profile_directory_invalid')
    return value


def _chrome_executable():
    candidates = [
        Path(os.environ.get('PROGRAMFILES', r'C:\Program Files')) / 'Google/Chrome/Application/chrome.exe',
        Path(os.environ.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)')) / 'Google/Chrome/Application/chrome.exe',
        Path.home() / 'AppData/Local/Google/Chrome/Application/chrome.exe',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ChromeProfileError('chrome_not_installed')


def find_chrome_profile(name='이근', user_data_dir=None):
    """Return one exact display-name/account-name match, or fail closed."""
    wanted = _name(name)
    if not wanted:
        raise ChromeProfileError('chrome_profile_name_invalid')
    root = Path(user_data_dir) if user_data_dir is not None else default_chrome_user_data_dir()
    try:
        state_file = root / 'Local State'
        if state_file.stat().st_size > 8 * 1024 * 1024:
            raise ChromeProfileError('chrome_profile_state_invalid')
        state = json.loads(state_file.read_text(encoding='utf-8'))
        cache = state['profile']['info_cache']
        if not isinstance(cache, dict):
            raise ValueError('invalid cache')
    except ChromeProfileError:
        raise
    except (OSError, ValueError, KeyError, TypeError):
        raise ChromeProfileError('chrome_profile_state_unavailable') from None
    matches = []
    for directory, metadata in cache.items():
        if not isinstance(metadata, dict):
            continue
        display_name, gaia_name = _name(metadata.get('name')), _name(metadata.get('gaia_name'))
        if wanted in (display_name, gaia_name):
            matches.append((_directory(directory), display_name, gaia_name))
    if not matches:
        raise ChromeProfileError('chrome_profile_not_found')
    if len(matches) != 1:
        raise ChromeProfileError('chrome_profile_ambiguous')
    directory, display_name, gaia_name = matches[0]
    if not (root / directory).is_dir():
        raise ChromeProfileError('chrome_profile_directory_missing')
    return ChromeProfile(_chrome_executable(), root, directory, display_name, gaia_name)


def chrome_cdp_endpoint(profile):
    """Resolve only Chrome's local approved endpoint; do not log its value."""
    try:
        endpoint_file = profile.user_data_dir / 'DevToolsActivePort'
        if endpoint_file.stat().st_size > 512:
            raise ValueError('endpoint too large')
        lines = endpoint_file.read_text(encoding='utf-8').strip().splitlines()
        if not 1 <= len(lines) <= 2 or not re.fullmatch(r'[0-9]{1,5}', lines[0]):
            raise ValueError('invalid port')
        port = int(lines[0])
        path = lines[1].strip() if len(lines) == 2 else '/devtools/browser'
        if not 1 <= port <= 65535 or not re.fullmatch(r'/devtools/browser(?:/[A-Za-z0-9_-]{1,128})?', path):
            raise ValueError('invalid endpoint')
    except (OSError, ValueError, UnicodeError):
        raise ChromeProfileError('chrome_remote_debugging_required') from None
    return f'ws://127.0.0.1:{port}{path}'


def _cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise ChromeProfileError('cancelled')


def chrome_endpoint_is_listening(endpoint):
    """Probe only an already resolved loopback port, without a CDP request."""
    try:
        parsed = urlsplit(endpoint)
        if (parsed.scheme != 'ws' or parsed.hostname != '127.0.0.1' or
                parsed.username is not None or parsed.password is not None or
                parsed.query or parsed.fragment or not parsed.port or
                not re.fullmatch(r'/devtools/browser(?:/[A-Za-z0-9_-]{1,128})?', parsed.path)):
            raise ValueError('invalid local endpoint')
        with socket.create_connection(('127.0.0.1', parsed.port), timeout=.15):
            return True
    except OSError:
        return False
    except (TypeError, ValueError):
        raise ChromeProfileError('chrome_remote_debugging_required') from None


def wait_for_chrome_endpoint(profile, timeout=8, cancelled=None):
    """Wait for the approved endpoint after an explicit normal Chrome launch.

    This does not enable debugging or approve a connection. Missing/stale files
    and a closed port remain unavailable until Chrome itself publishes one.
    """
    deadline = time.monotonic() + max(0, min(float(timeout), 15))
    while True:
        _cancelled(cancelled)
        try:
            endpoint = chrome_cdp_endpoint(profile)
            if chrome_endpoint_is_listening(endpoint):
                _cancelled(cancelled)
                return endpoint
        except ChromeProfileError as error:
            if error.code != 'chrome_remote_debugging_required':
                raise
        if time.monotonic() >= deadline:
            raise ChromeProfileError('chrome_remote_debugging_required')
        time.sleep(min(.1, max(0, deadline - time.monotonic())))


def verify_context_profile(context, profile, cancelled=None, timeout_ms=10000):
    """Verify the actual attached profile using one owned tab only, and return it.

    Call before installing page policies or creating task tabs. The verified
    probe becomes an about:blank task tab, which avoids closing the last Chrome
    window between verification and task creation. It does not enumerate/read
    existing tabs, cookies, command lines, or storage.
    """
    _cancelled(cancelled)
    page = None
    kept = False
    try:
        page = context.new_page()
        _cancelled(cancelled)
        page.goto('chrome://version/', wait_until='domcontentloaded', timeout=timeout_ms)
        _cancelled(cancelled)
        # Chrome fills the path asynchronously through its WebUI backend.
        page.wait_for_function("() => Boolean(document.querySelector('#profile_path')?.textContent.trim())",
                               timeout=timeout_ms)
        actual = page.locator('#profile_path').inner_text(timeout=timeout_ms).strip()
        _cancelled(cancelled)
        expected = str(profile.profile_path)
        if not actual or ntpath.normcase(ntpath.normpath(actual)) != ntpath.normcase(ntpath.normpath(expected)):
            raise ChromeProfileError('chrome_profile_mismatch')
        page.goto('about:blank', wait_until='domcontentloaded', timeout=timeout_ms)
        _cancelled(cancelled)
        kept = True
        return page
    except ChromeProfileError:
        raise
    except Exception:
        raise ChromeProfileError('chrome_profile_verification_failed') from None
    finally:
        if page is not None and not kept:
            try:
                page.close()
            except Exception:
                pass


def launch_chrome_profile(profile, url='chrome://inspect/#remote-debugging', cancelled=None):
    """Explicitly open the observed existing profile for user setup.

    This never enables debugging or accepts Chrome's permission dialog. Only
    fixed setup pages are allowed here; task URLs belong to BrowserRuntime.
    """
    if url not in ('chrome://inspect/#remote-debugging', 'chrome://version/', 'about:blank'):
        raise ChromeProfileError('chrome_setup_url_invalid')
    return _launch(profile, url, cancelled)


def profile_from_settings(settings):
    settings = settings or {}
    profile = find_chrome_profile(settings.get('browser_profile_name', '이근'),
                                  settings.get('browser_user_data_dir'))
    expected_directory = settings.get('browser_profile_directory')
    if expected_directory is not None and expected_directory != profile.directory:
        raise ChromeProfileError('chrome_profile_mismatch')
    return profile


def open_chrome(settings, *, cancelled=None):
    """Open Chrome itself in the configured profile, never its profile chooser."""
    _launch(profile_from_settings(settings), None, cancelled)
    return True


def open_chrome_url(settings, url, *, cancelled=None):
    """Request a public URL in the exact existing profile, with no CDP needed."""
    from agents.web.browser_safety import BrowserSafetyError, validate_public_url
    _cancelled(cancelled)
    try:
        destination = validate_public_url(url)
    except BrowserSafetyError:
        raise ChromeProfileError('chrome_url_invalid') from None
    _launch(profile_from_settings(settings), destination, cancelled)
    # This confirms launch requested, not page loaded or task completion.
    return True


def open_chrome_pdf(settings, path, *, cancelled=None):
    """Request an existing local PDF in the exact profile, without CDP.

    Callers restrict which directories the user authorized. This helper accepts
    filesystem paths only, never arbitrary file URLs or shell commands, and
    confirms a launch request rather than claiming that the document rendered.
    """
    _cancelled(cancelled)
    try:
        destination = Path(path)
        if not destination.is_absolute() or ':' in destination.name:
            raise ValueError('absolute path required')
        destination = destination.resolve(strict=True)
        if destination.suffix.lower() != '.pdf' or not destination.is_file():
            raise ValueError('pdf required')
        with destination.open('rb') as stream:
            if stream.read(5) != b'%PDF-':
                raise ValueError('invalid pdf header')
    except (OSError, ValueError, TypeError):
        raise ChromeProfileError('chrome_pdf_invalid') from None
    _cancelled(cancelled)
    _launch(profile_from_settings(settings), destination.as_uri(), cancelled)
    return True


def _launch(profile, url, cancelled):
    _directory(profile.directory)
    if not profile.executable.is_file() or not profile.profile_path.is_dir():
        raise ChromeProfileError('chrome_profile_directory_missing')
    _cancelled(cancelled)
    try:
        return subprocess.Popen(
            [str(profile.executable), f'--user-data-dir={profile.user_data_dir}',
             f'--profile-directory={profile.directory}', *([url] if url else [])],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            shell=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except OSError:
        raise ChromeProfileError('chrome_launch_failed') from None
