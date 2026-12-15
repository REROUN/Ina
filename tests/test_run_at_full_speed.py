import ctypes
from ctypes import wintypes
import os
import unittest

from core.desktop_runtime import run_at_full_speed


class _State(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


@unittest.skipUnless(os.name == "nt", "Windows power throttling only")
class RunAtFullSpeedTests(unittest.TestCase):
    def test_process_is_explicitly_exempt_from_execution_speed_throttling(self):
        self.assertTrue(run_at_full_speed())
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.GetProcessInformation.restype = wintypes.BOOL
        state = _State(1, 0, 0)
        self.assertTrue(kernel.GetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
        # Control bit set with the state bit clear means "never throttle"; 0/0 would leave it to Windows.
        self.assertEqual((state.ControlMask & 1, state.StateMask & 1), (1, 0))


if __name__ == "__main__":
    unittest.main()
