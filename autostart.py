"""Opt-in, per-user Windows login startup. Importing this changes nothing."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys

try:
    import winreg
except ImportError:  # Allows pure command-building tests on other platforms.
    winreg = None


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "InaAssistant"
PROJECT_DIR = Path(__file__).resolve().parent


class StartupConflictError(RuntimeError):
    pass


@dataclass(frozen=True)
class StartupStatus:
    state: str
    command: str | None
    expected_command: str


def build_command(project_dir: str | Path | None = None,
                  python_executable: str | Path | None = None,
                  *, validate: bool = False) -> str:
    """Use this environment's pythonw.exe and absolute script path."""
    project = Path(project_dir or PROJECT_DIR).resolve()
    executable = Path(python_executable or sys.executable).resolve().with_name("pythonw.exe")
    script = project / "ina.py"
    if validate:
        if not executable.is_file():
            raise FileNotFoundError(f"pythonw.exe not found: {executable}")
        if not script.is_file():
            raise FileNotFoundError(f"Ina entry point not found: {script}")
    command = subprocess.list2cmdline([str(executable), "-s", str(script), "--background"])
    if len(command) > 260:
        raise ValueError("Windows Run entries require a command of at most 260 characters.")
    return command


def _registry():
    if winreg is None:
        raise RuntimeError("Windows login startup is only available on Windows.")
    return winreg


def _read_value(registry, key):
    try:
        return registry.QueryValueEx(key, VALUE_NAME)
    except FileNotFoundError:
        return None


def status(project_dir: str | Path | None = None,
           python_executable: str | Path | None = None) -> StartupStatus:
    registry = _registry()
    expected = build_command(project_dir, python_executable)
    try:
        with registry.OpenKey(registry.HKEY_CURRENT_USER, RUN_KEY, 0,
                              registry.KEY_QUERY_VALUE) as key:
            existing = _read_value(registry, key)
    except FileNotFoundError:
        existing = None
    if existing is None:
        return StartupStatus("disabled", None, expected)
    command, value_type = existing
    matching = value_type == registry.REG_SZ and command == expected
    return StartupStatus("enabled" if matching else "conflict", command, expected)


def enable(project_dir: str | Path | None = None,
           python_executable: str | Path | None = None) -> bool:
    """Register this exact installation; refuse to replace another command."""
    registry = _registry()
    expected = build_command(project_dir, python_executable, validate=True)
    access = registry.KEY_QUERY_VALUE | registry.KEY_SET_VALUE
    with registry.CreateKeyEx(registry.HKEY_CURRENT_USER, RUN_KEY, 0, access) as key:
        existing = _read_value(registry, key)
        if existing is not None:
            if existing != (expected, registry.REG_SZ):
                raise StartupConflictError(
                    "InaAssistant already refers to another startup command; nothing was changed."
                )
            return False
        registry.SetValueEx(key, VALUE_NAME, 0, registry.REG_SZ, expected)
    return True


def disable(project_dir: str | Path | None = None,
            python_executable: str | Path | None = None) -> bool:
    """Remove only the entry belonging to this exact installation."""
    registry = _registry()
    expected = build_command(project_dir, python_executable)
    access = registry.KEY_QUERY_VALUE | registry.KEY_SET_VALUE
    try:
        key = registry.OpenKey(registry.HKEY_CURRENT_USER, RUN_KEY, 0, access)
    except FileNotFoundError:
        return False
    with key:
        existing = _read_value(registry, key)
        if existing is None:
            return False
        if existing != (expected, registry.REG_SZ):
            raise StartupConflictError(
                "InaAssistant belongs to another startup command; it was not removed."
            )
        registry.DeleteValue(key, VALUE_NAME)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Manage Ina at Windows user login.")
    parser.add_argument("action", choices=("enable", "disable", "status"))
    args = parser.parse_args(argv)
    try:
        if args.action == "enable":
            changed = enable()
            print("Ina login startup enabled." if changed else "Ina login startup was already enabled.")
        elif args.action == "disable":
            changed = disable()
            print("Ina login startup disabled." if changed else "Ina login startup was already disabled.")
        print(json.dumps(asdict(status()), ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Startup setup failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
