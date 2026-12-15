"""Profile-bound, encrypted credentials and the bundled Playwright relay.

No browser, credential, or filesystem access occurs at import. Python passes a
token only through the relay child's environment. The official relay builds its
own transient extension connection URL, so its raw output is never surfaced.
Stored credentials are encrypted and application errors contain only safe codes.
"""

import base64
import ctypes
from ctypes import wintypes
import hashlib
import json
import ntpath
import os
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import threading
import time

from agents.web.chrome_profile import ChromeProfileError
from core.paths import ROOT as PROJECT_DIR

EXTENSION_ID = 'mmlmfjhmonkocbjadbfplnigmagldckm'
EXTENSION_URL = 'https://chromewebstore.google.com/detail/playwright-extension/' + EXTENSION_ID
_TOKEN_VARIABLE = 'PLAYWRIGHT_MCP_EXTENSION_TOKEN'


def _token(value):
    if not isinstance(value, str):
        raise ChromeProfileError('chrome_extension_token_invalid')
    value = value.strip()
    if (not 16 <= len(value) <= 2048 or not re.fullmatch(r'[A-Za-z0-9_+/\-]+=*', value)
            or value.startswith('sk-')):
        raise ChromeProfileError('chrome_extension_token_invalid')
    return value


def normalize_token_input(value):
    """Accept the official Copy button's assignment without evaluating code.

    UI input may contain its variable name or a small env JSON snippet; stored
    credentials and the child environment must contain only the opaque value.
    """
    if not isinstance(value, str) or not 1 <= len(value) <= 8192:
        raise ChromeProfileError('chrome_extension_token_invalid')
    value = value.strip()

    def unquote(text):
        if len(text) >= 2 and text[0] in ('"', "'") and text[-1] == text[0]:
            return text[1:-1]
        return text

    if value.startswith('{'):
        def unique_pairs(pairs):
            result = {}
            for key, item in pairs:
                if key in result:
                    raise ValueError('duplicate key')
                result[key] = item
            return result

        try:
            data = json.loads(value, object_pairs_hook=unique_pairs)
            if isinstance(data, dict) and set(data) == {'env'}:
                data = data['env']
            if not isinstance(data, dict) or set(data) != {_TOKEN_VARIABLE}:
                raise ValueError('unexpected input')
            return _token(data[_TOKEN_VARIABLE])
        except (ValueError, TypeError, KeyError):
            raise ChromeProfileError('chrome_extension_token_invalid') from None

    value = unquote(value)
    assignment = re.fullmatch(
        r'(?:export[ \t]+|\$env:)?' + _TOKEN_VARIABLE + r'[ \t]*=[ \t]*(.*)', value)
    if assignment:
        value = assignment.group(1).strip()
        if value.endswith(';'):
            value = value[:-1].rstrip()
        value = unquote(value)
    return _token(value)


def _profile_key(profile):
    path = ntpath.normcase(ntpath.normpath(str(profile.profile_path)))
    return hashlib.sha256(path.encode('utf-8')).hexdigest()


def _credential_path(root):
    return Path(root) / 'runtime' / 'browser-extension' / 'credentials.dat'


def _dpapi(data, entropy, *, decrypt=False):
    if os.name != 'nt':
        raise ChromeProfileError('chrome_extension_secure_store_unavailable')

    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    source = ctypes.create_string_buffer(data)
    salt = ctypes.create_string_buffer(entropy)
    source_blob = Blob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    salt_blob = Blob(len(entropy), ctypes.cast(salt, ctypes.POINTER(ctypes.c_ubyte)))
    output = Blob()
    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    function = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob),
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    if not function(ctypes.byref(source_blob), None, ctypes.byref(salt_blob), None, None, 1,
                    ctypes.byref(output)):
        raise ChromeProfileError('chrome_extension_secure_store_unavailable')
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel.LocalFree(output.data)


def save_extension_token(profile, token, root=PROJECT_DIR):
    token = _token(token)
    key = _profile_key(profile)
    protected = _dpapi(token.encode('utf-8'), key.encode('ascii'))
    data = json.dumps({'schema': 1, 'profile': key,
                       'protected': base64.b64encode(protected).decode('ascii')}).encode('ascii')
    target = _credential_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.credentials-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except OSError:
        raise ChromeProfileError('chrome_extension_token_save_failed') from None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink(missing_ok=True)


def load_extension_token(profile, root=PROJECT_DIR):
    target = _credential_path(root)
    try:
        if target.stat().st_size > 32768:
            raise ValueError('invalid record')
        record = json.loads(target.read_text(encoding='ascii'))
        if not isinstance(record, dict):
            raise ValueError('invalid record')
        key = _profile_key(profile)
        if record.get('schema') != 1 or record.get('profile') != key:
            raise ChromeProfileError('chrome_extension_profile_mismatch')
        protected = base64.b64decode(record['protected'], validate=True)
        return _token(_dpapi(protected, key.encode('ascii'), decrypt=True).decode('utf-8'))
    except FileNotFoundError:
        raise ChromeProfileError('chrome_extension_setup_required') from None
    except ChromeProfileError:
        raise
    except (OSError, ValueError, KeyError, TypeError, UnicodeError):
        raise ChromeProfileError('chrome_extension_credentials_invalid') from None


def extension_installed(profile):
    # Only check the official extension's directory; do not read Preferences,
    # cookies, tokens, or unrelated extension records.
    return (profile.profile_path / 'Extensions' / EXTENSION_ID).is_dir()


def _sdk_paths():
    import playwright
    driver = Path(playwright.__file__).resolve().parent / 'driver'
    package = driver / 'package'
    node = driver / ('node.exe' if os.name == 'nt' else 'node')
    try:
        version = json.loads((package / 'package.json').read_text(encoding='utf-8'))['version']
        if not version.startswith('1.65.') or not node.is_file():
            raise ValueError('unsupported adapter API')
    except (OSError, ValueError, KeyError):
        raise ChromeProfileError('chrome_extension_sdk_unsupported') from None
    return node, package


class ExtensionBridge:
    """One official relay child; no CDP fallback and no secret-bearing output."""
    def __init__(self, profile, root=PROJECT_DIR, *, token=None, background=False):
        self.profile, self.root = profile, Path(root)
        self._token_override = token
        self.background = background is True
        self._process = None
        self._reader = None
        self._messages = queue.Queue(maxsize=2)

    def start(self, cancelled=None, timeout=35):
        def check():
            if cancelled is not None and cancelled():
                raise ChromeProfileError('cancelled')

        check()
        if self._process is not None:
            raise ChromeProfileError('chrome_extension_already_connected')
        self._messages = queue.Queue(maxsize=2)
        if not extension_installed(self.profile):
            raise ChromeProfileError('chrome_extension_not_installed')
        token = _token(self._token_override) if self._token_override is not None else load_extension_token(self.profile, self.root)
        self._token_override = None
        node, package = _sdk_paths()
        allowed = {'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'USERPROFILE', 'USERNAME',
                   'LOCALAPPDATA', 'APPDATA', 'PROGRAMFILES', 'PROGRAMFILES(X86)'}
        env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
        env['PLAYWRIGHT_MCP_EXTENSION_TOKEN'] = token
        config = {'packagePath': str(package), 'userDataDir': str(self.profile.user_data_dir),
                  'profileDirectory': self.profile.directory, 'executablePath': str(self.profile.executable),
                  'workspaceDir': str(self.root), 'background': self.background}
        check()
        try:
            self._process = subprocess.Popen(
                [str(node), str(Path(__file__).with_name('browser_extension_bridge.cjs'))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding='utf-8', env=env, shell=False,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            self._process.stdin.write(json.dumps(config) + '\n')
            self._process.stdin.flush()
            self._reader = threading.Thread(target=self._read_ready,
                args=(self._process, self._messages), name='ina-extension-ready', daemon=True)
            self._reader.start()
            deadline = time.monotonic() + min(35, max(0, timeout))
            while True:
                check()
                if time.monotonic() >= deadline:
                    raise ChromeProfileError('chrome_extension_connection_failed')
                try:
                    message = self._messages.get(timeout=.05)
                except queue.Empty:
                    if self._process.poll() is not None:
                        raise ChromeProfileError('chrome_extension_connection_failed')
                    continue
                endpoint = message.get('endpoint') if isinstance(message, dict) else None
                if (message.get('ready') is True and isinstance(endpoint, str) and
                        re.fullmatch(r'\\\\\.\\pipe\\pw-[a-f0-9]{8}-browser-[A-Za-z0-9_@-]{1,80}', endpoint)):
                    check()
                    return endpoint
                raise ChromeProfileError('chrome_extension_connection_failed')
        except ChromeProfileError:
            self.stop()
            raise
        except Exception:
            self.stop()
            raise ChromeProfileError('chrome_extension_connection_failed') from None
        finally:
            env.pop('PLAYWRIGHT_MCP_EXTENSION_TOKEN', None)
            token = None

    def _read_ready(self, process, messages):
        try:
            line = process.stdout.readline(8193)
            message = json.loads(line) if len(line) <= 8192 else {}
        except Exception:
            message = {}
        try:
            messages.put_nowait(message)
        except queue.Full:
            pass

    def kill(self):
        """End the relay at once, from any thread; its owner still calls stop()."""
        process = self._process
        if process is not None:
            try:
                process.kill()
            except OSError:
                pass

    def stop(self):
        process, self._process = self._process, None
        if process is not None:
            try:
                process.stdin.close()
            except Exception:
                pass
            try:
                process.wait(timeout=1)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=1)
                except Exception:
                    pass
            try:
                process.stdout.close()
            except Exception:
                pass
        if (self._reader is not None and self._reader.ident is not None and
                self._reader is not threading.current_thread()):
            self._reader.join(timeout=1)
        self._reader = None

