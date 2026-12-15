"""Windows process lifetime and status logging; importing this starts nothing."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import sys


def mutex_name(project_dir: str | Path) -> str:
    identity = os.path.normcase(str(Path(project_dir).resolve()))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return rf"Local\InaAssistant_{digest}"


def _kernel32():
    if os.name != "nt":
        raise RuntimeError("Ina desktop mode requires Windows.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


class SingleInstance:
    """Hold a session-local named mutex while this project is running.

    Check ``acquired`` inside the context; a second instance gets False.
    The mutex is not thread-owned, so shutdown may close it on another thread.
    """

    def __init__(self, project_dir: str | Path):
        self.name = mutex_name(project_dir)
        self.acquired = False
        self._handle = None
        self._kernel = None

    def acquire(self) -> bool:
        if self._handle is not None:
            return self.acquired
        self._kernel = _kernel32()
        ctypes.set_last_error(0)
        handle = self._kernel.CreateMutexW(None, False, self.name)
        error = ctypes.get_last_error()
        if not handle:
            raise ctypes.WinError(error)
        if error == 183:  # ERROR_ALREADY_EXISTS
            self._kernel.CloseHandle(handle)
            return False
        self._handle = handle
        self.acquired = True
        return True

    def close(self) -> None:
        if self._handle is not None:
            self._kernel.CloseHandle(self._handle)
            self._handle = None
        self.acquired = False

    def __enter__(self) -> "SingleInstance":
        self.acquire()
        return self

    def __exit__(self, *args) -> None:
        self.close()


def is_running(project_dir: str | Path) -> bool:
    """Check the current Windows session without starting or stopping Ina."""
    kernel = _kernel32()
    ctypes.set_last_error(0)
    handle = kernel.OpenMutexW(0x00100000, False, mutex_name(project_dir))
    if handle:
        kernel.CloseHandle(handle)
        return True
    error = ctypes.get_last_error()
    if error == 2:  # ERROR_FILE_NOT_FOUND
        return False
    raise ctypes.WinError(error)


def run_at_full_speed() -> bool:
    """Opt this process out of Windows power throttling (EcoQoS).

    Windows may treat a windowless background process as low priority work and
    keep it on slow, efficient cores. Measured on this PC, that made local
    speech synthesis about four times slower until the throttle was lifted.
    Returns False where the call is unavailable; nothing else changes.
    """
    if os.name != "nt":
        return False

    class _PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetProcessInformation.restype = wintypes.BOOL
        # ProcessPowerThrottling = 4; control EXECUTION_SPEED (1) with state 0 = never throttle.
        state = _PowerThrottling(1, 1, 0)
        return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
    except (AttributeError, OSError):
        return False


class _StatusFormatter(logging.Formatter):
    def formatException(self, exc_info):
        # API exception strings/tracebacks may contain request data.
        return exc_info[0].__name__

    def format(self, record):
        text = super().format(record)
        text = re.sub(r"sk-[A-Za-z0-9_-]+", "<redacted>", text)
        return re.sub(r"(?i)\bbearer\s+\S+", "Bearer <redacted>", text)


def setup_logging(project_dir: str | Path, background: bool = False) -> logging.Logger:
    """Create bounded status/error logs, not a transcript or stdout recorder.

    Callers should log fixed status labels and exception type names only.
    Audio, video, messages, API requests/responses and credentials must not be logged.
    """
    directory = Path(project_dir).resolve() / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ina")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_ina_runtime_handler", False):
            logger.removeHandler(handler)
            handler.close()
    formatter = _StatusFormatter("%(asctime)s %(levelname)s %(message)s")
    handlers = [RotatingFileHandler(directory / "ina.log", maxBytes=1_048_576,
                                    backupCount=2, encoding="utf-8")]
    if not background and sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    for handler in handlers:
        handler._ina_runtime_handler = True
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def log_exception(logger: logging.Logger, context: str, error: BaseException) -> None:
    """Record a fixed context label and exception class, never its payload."""
    logger.error("%s (%s)", context, type(error).__name__)
