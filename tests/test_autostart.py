import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from setup import autostart
from core import desktop_runtime


class FakeKey:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class FakeRegistry:
    HKEY_CURRENT_USER = "current-user"
    KEY_QUERY_VALUE = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self):
        self.values = {"UnrelatedApplication": ("leave-this-alone", self.REG_SZ)}
        self.writes = 0
        self.deletes = 0

    def OpenKey(self, root, name, reserved, access):
        assert root == self.HKEY_CURRENT_USER and name == autostart.RUN_KEY
        return FakeKey()

    CreateKeyEx = OpenKey

    def QueryValueEx(self, key, name):
        if name not in self.values:
            raise FileNotFoundError
        return self.values[name]

    def SetValueEx(self, key, name, reserved, value_type, value):
        self.values[name] = (value, value_type)
        self.writes += 1

    def DeleteValue(self, key, name):
        del self.values[name]
        self.deletes += 1


class StartupTests(unittest.TestCase):
    def setUp(self):
        # The tool runner's temp root can itself be very long; these fixtures
        # must stay under the Windows Run command length limit being tested.
        self.temp = tempfile.TemporaryDirectory(
            prefix=".startup-", dir=Path(__file__).resolve().parents[1]
        )
        self.root = Path(self.temp.name)
        self.project = self.root / "이나 프로젝트"
        self.project.mkdir()
        (self.project / "ina.py").write_text("", encoding="utf-8")
        self.python = self.root / "python.exe"
        self.python.touch()
        self.python.with_name("pythonw.exe").touch()
        self.registry = FakeRegistry()
        self.patch = patch.object(autostart, "winreg", self.registry)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.temp.cleanup)

    def test_quotes_paths_and_uses_hidden_interpreter(self):
        expected = subprocess.list2cmdline([
            str(self.python.with_name("pythonw.exe")), "-s",
            str(self.project / "ina.py"), "--background",
        ])
        self.assertEqual(autostart.build_command(self.project, self.python, validate=True), expected)
        self.assertIn('"', expected)

    def test_status_is_read_only_and_enable_disable_are_idempotent(self):
        self.assertEqual(autostart.status(self.project, self.python).state, "disabled")
        self.assertEqual(self.registry.writes, 0)
        self.assertTrue(autostart.enable(self.project, self.python))
        self.assertFalse(autostart.enable(self.project, self.python))
        self.assertEqual(autostart.status(self.project, self.python).state, "enabled")
        self.assertEqual(self.registry.writes, 1)
        self.assertTrue(autostart.disable(self.project, self.python))
        self.assertFalse(autostart.disable(self.project, self.python))
        self.assertEqual(self.registry.deletes, 1)
        self.assertEqual(self.registry.values["UnrelatedApplication"][0], "leave-this-alone")

    def test_does_not_overwrite_or_delete_another_installation(self):
        original = (r'"C:\another\pythonw.exe" "C:\another\ina.py" --background', 1)
        self.registry.values[autostart.VALUE_NAME] = original
        self.assertEqual(autostart.status(self.project, self.python).state, "conflict")
        for action in (autostart.enable, autostart.disable):
            with self.assertRaises(autostart.StartupConflictError):
                action(self.project, self.python)
        self.assertEqual(self.registry.values[autostart.VALUE_NAME], original)
        self.assertEqual((self.registry.writes, self.registry.deletes), (0, 0))

    def test_missing_interpreter_blocks_registration_but_not_removal(self):
        autostart.enable(self.project, self.python)
        self.python.with_name("pythonw.exe").unlink()
        with self.assertRaises(FileNotFoundError):
            autostart.enable(self.project, self.python)
        self.assertTrue(autostart.disable(self.project, self.python))

    def test_run_key_length_limit(self):
        with self.assertRaises(ValueError):
            autostart.build_command(self.root / ("a" * 260), self.python)


class FakeKernel:
    def __init__(self):
        self.handles = {}
        self.next_handle = 1

    def _open(self, name):
        handle = self.next_handle
        self.next_handle += 1
        self.handles[handle] = name
        return handle

    def CreateMutexW(self, security, owner, name):
        ctypes.set_last_error(183 if name in self.handles.values() else 0)
        return self._open(name)

    def OpenMutexW(self, access, inherit, name):
        if name in self.handles.values():
            return self._open(name)
        ctypes.set_last_error(2)
        return None

    def CloseHandle(self, handle):
        del self.handles[handle]
        return True


class RuntimeTests(unittest.TestCase):
    def test_second_instance_cannot_start_and_handle_is_released(self):
        kernel = FakeKernel()
        with patch.object(desktop_runtime, "_kernel32", return_value=kernel):
            self.assertFalse(desktop_runtime.is_running("."))
            with desktop_runtime.SingleInstance(".") as first:
                self.assertTrue(first.acquired)
                self.assertTrue(desktop_runtime.is_running("."))
                with desktop_runtime.SingleInstance(".") as second:
                    self.assertFalse(second.acquired)
                self.assertTrue(first.acquired)
            self.assertFalse(desktop_runtime.is_running("."))
            self.assertFalse(kernel.handles)

    def test_logs_are_bounded_and_exception_payloads_are_not_recorded(self):
        with tempfile.TemporaryDirectory(prefix="ina status logs ") as directory:
            logger = desktop_runtime.setup_logging(directory, background=True)
            try:
                desktop_runtime.log_exception(logger, "voice request failed", RuntimeError("private transcript"))
                logger.info("credential sk-not-a-real-key Bearer test-secret")
                try:
                    raise RuntimeError("another private transcript")
                except RuntimeError:
                    logger.exception("worker failed")
                self.assertEqual(len(logger.handlers), 1)
                self.assertEqual(logger.handlers[0].maxBytes, 1_048_576)
                self.assertEqual(logger.handlers[0].backupCount, 2)
                content = (Path(directory) / "logs" / "ina.log").read_text(encoding="utf-8")
                self.assertNotIn("private transcript", content)
                self.assertNotIn("sk-not-a-real-key", content)
                self.assertNotIn("test-secret", content)
                self.assertIn("RuntimeError", content)
            finally:
                for handler in list(logger.handlers):
                    logger.removeHandler(handler)
                    handler.close()


if __name__ == "__main__":
    unittest.main()
