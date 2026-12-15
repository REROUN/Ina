"""Windows location contract tested with invented coordinates and mocked processes."""

import contextlib
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from agents.research import current_location


def synthetic_location(**overrides):
    # Invented ocean coordinates; never a reading from the user's device.
    return {"latitude": 0.1234567, "longitude": 0.9876543, "accuracy_m": 250,
            "timestamp": "2026-01-01T00:00:00Z", "source": "Windows location service", **overrides}


class CurrentLocationTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(current_location, "_cache", None))
        self.stack.enter_context(patch.object(current_location, "_cached_at", 0.0))
        self.stack.enter_context(patch.object(current_location, "_cache_ttl", 300.0))
        self.stack.enter_context(patch.object(current_location, "_utcnow",
            return_value=datetime(2026, 1, 1, tzinfo=timezone.utc)))
        self.clock = self.stack.enter_context(patch.object(current_location.time, "monotonic", return_value=100.0))
        self.run = self.stack.enter_context(patch.object(current_location.subprocess, "Popen"))
        self.stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")))
        self.payload(synthetic_location())

    def payload(self, data, returncode=0):
        self.run.side_effect = None
        self.process = NS(returncode=returncode, poll=Mock(return_value=returncode),
                          communicate=Mock(return_value=(json.dumps(data), None)), kill=Mock())
        self.run.return_value = self.process

    def test_valid_location_is_rounded_and_cached_as_a_defensive_copy(self):
        first = current_location.locate()
        self.assertEqual(first["latitude"], 0.123)
        self.assertEqual(first["longitude"], 0.988)
        self.assertEqual(first["accuracy_m"], 250)
        self.assertFalse(first["cached"])
        first["latitude"] = 77
        cached = current_location.locate()
        self.assertEqual(cached["latitude"], 0.123)
        self.assertTrue(cached["cached"])
        cached["longitude"] = 88
        self.assertEqual(current_location.locate()["longitude"], 0.988)
        self.run.assert_called_once()

    def test_cache_expires_after_five_minutes_and_refreshes_provider(self):
        current_location.locate()
        self.clock.return_value = 399.9
        current_location.locate()
        self.run.assert_called_once()
        self.payload(synthetic_location(latitude=0.222222))
        self.clock.return_value = 400.0
        self.assertEqual(current_location.locate()["latitude"], 0.222)
        self.assertEqual(self.run.call_count, 2)

    def test_permission_denied_has_no_coordinates_and_is_not_cached(self):
        self.payload({"error": "location_permission_denied"})
        for _ in range(2):
            result = current_location.locate()
            self.assertEqual(result["error"], "location_permission_denied")
            self.assertNotIn("latitude", result)
            self.assertNotIn("longitude", result)
            self.assertIn("위치", result["message"])
        self.assertEqual(self.run.call_count, 2)

    def test_unknown_position_is_not_replaced_by_a_default_city(self):
        self.payload({"error": "location_no_data", "status": "NoData", "permission": "Granted"})
        result = current_location.locate()
        self.assertEqual(result["error"], "location_no_data")
        self.assertEqual(result["status"], "NoData")
        self.assertIn("신호", result["message"])
        self.assertNotIn("latitude", result)
        self.assertNotIn("longitude", result)
        self.assertIsNone(current_location._cache)

    def test_process_and_json_failures_are_distinct_and_never_expose_output(self):
        self.run.side_effect = OSError("PRIVATE process details")
        self.assertEqual(current_location.locate()["error"], "location_process_failed")
        self.payload(synthetic_location(), returncode=1)
        self.assertEqual(current_location.locate()["error"], "location_process_failed")
        self.payload({})
        self.process.communicate.return_value = ("{not-json PRIVATE details", None)
        result = current_location.locate()
        self.assertEqual(result["error"], "location_invalid_response")
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertIsNone(current_location._cache)

    def test_malformed_json_shapes_return_unavailable_without_raising(self):
        for data in (None, 123, True, [], ["error"], "error", {}):
            with self.subTest(data=data):
                self.payload(data)
                result = current_location.locate()
                self.assertEqual(result["error"], "location_invalid_response")
                self.assertNotIn("latitude", result)
                self.assertIsNone(current_location._cache)

    def test_invalid_or_out_of_bounds_coordinates_are_rejected(self):
        values = [{"latitude": None}, {"longitude": "invalid"}, {"latitude": True},
                  {"longitude": False}, {"latitude": 90.001}, {"latitude": -90.001},
                  {"longitude": 180.001}, {"longitude": -180.001},
                  {"latitude": float("nan")}, {"longitude": float("inf")}]
        for invalid in values:
            with self.subTest(invalid=invalid):
                self.payload(synthetic_location(**invalid))
                result = current_location.locate()
                self.assertEqual(result["error"], "location_invalid_response")
                self.assertIsNone(current_location._cache)

    def test_unknown_or_invalid_accuracy_is_not_claimed_as_precise(self):
        for accuracy in (float("nan"), float("inf"), -1, None, True, "invalid"):
            with self.subTest(accuracy=accuracy):
                current_location._cache = None
                self.payload(synthetic_location(accuracy_m=accuracy))
                result = current_location.locate()
                self.assertNotIn("error", result)
                self.assertIsNone(result["accuracy_m"])

    def test_location_subprocess_uses_fixed_hidden_winrt_script_with_bounded_wait(self):
        current_location.locate()
        args, options = self.run.call_args
        command = args[0]
        self.assertTrue(Path(command[0]).is_absolute())
        self.assertEqual(command[1:4], ["-NoProfile", "-NonInteractive", "-Command"])
        self.assertEqual(command[4], current_location._SCRIPT)
        self.assertFalse(options.get("shell", False))
        self.assertEqual(options["stdin"], subprocess.DEVNULL)
        self.assertEqual(options["stderr"], subprocess.DEVNULL)
        self.assertEqual(options["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.assertIn("finally", command[4])
        self.assertIn("Geolocator", command[4])
        self.assertIn("PositionAccuracy]::Default", command[4])
        self.assertIn("FromMinutes(5)", command[4])
        self.assertIn("FromSeconds(10)", command[4])
        self.assertIn("$operation.Cancel()", command[4])
        self.assertIn("$operation.Close()", command[4])
        self.assertTrue(command[4].strip().endswith("exit 0"))
        self.assertNotIn("GeoCoordinateWatcher", command[4])
        self.assertNotIn("http", command[4].lower())

    def test_unknown_error_shapes_are_sanitized_without_coordinates(self):
        for code in ("PRIVATE error", ["bad error"], {"bad": "error"}):
            with self.subTest(code=code):
                self.payload({"error": code, "latitude": 0.123, "longitude": 0.456})
                result = current_location.locate()
                self.assertEqual(result["error"], "location_unavailable")
                self.assertNotIn("latitude", result)
                self.assertNotIn("PRIVATE", json.dumps(result))

    def test_error_codes_and_safe_provider_diagnostics_are_preserved(self):
        for code in ("location_permission_denied", "location_service_disabled", "location_no_data",
                     "location_timeout", "location_not_supported", "location_provider_unavailable",
                     "location_provider_failed"):
            with self.subTest(code=code):
                self.payload({"error": code, "status": "NoData", "provider": "WinRT Geolocator",
                              "hresult": "800705B4", "latitude": 0.123, "stderr": "PRIVATE"})
                result = current_location.locate()
                self.assertEqual(result["error"], code)
                self.assertEqual(result["hresult"], "800705B4")
                self.assertNotIn("latitude", result)
                self.assertNotIn("PRIVATE", json.dumps(result))
                self.assertIsNone(current_location._cache)

    def test_cache_age_includes_age_of_windows_cached_position(self):
        self.payload(synthetic_location(timestamp="2025-12-31T23:56:00Z"))
        current_location.locate()
        self.clock.return_value = 159.9
        self.assertTrue(current_location.locate()["cached"])
        self.run.assert_called_once()
        self.clock.return_value = 160.0
        current_location.locate()
        self.assertEqual(self.run.call_count, 2)

    def test_stale_future_or_timezone_missing_positions_are_rejected(self):
        for stamp in ("2025-12-31T23:54:59Z", "2026-01-01T00:01:01Z",
                      "2026-01-01T00:00:00", "bad timestamp", None):
            with self.subTest(timestamp=stamp):
                self.payload(synthetic_location(timestamp=stamp))
                self.assertEqual(current_location.locate()["error"], "location_invalid_response")
                self.assertIsNone(current_location._cache)

    def test_cancel_before_lookup_does_not_start_helper_even_with_cache(self):
        current_location.locate()
        self.run.reset_mock()
        self.assertEqual(current_location.locate(cancelled=lambda: True)["error"], "cancelled")
        self.run.assert_not_called()

    def test_cancel_during_lookup_kills_and_reaps_helper(self):
        cancelled = threading.Event()
        self.process.returncode = None
        self.process.poll.side_effect = lambda: self.process.returncode
        def communicate(timeout):
            if self.process.returncode is None:
                cancelled.set()
                raise subprocess.TimeoutExpired("fixed helper", timeout)
            return "", None
        self.process.communicate.side_effect = communicate
        self.process.kill.side_effect = lambda: setattr(self.process, "returncode", -9)
        result = current_location.locate(cancelled=cancelled.is_set)
        self.assertEqual(result["error"], "cancelled")
        self.process.kill.assert_called_once_with()
        self.assertEqual(self.process.communicate.call_count, 2)
        self.assertIsNone(current_location._cache)

    def test_process_deadline_kills_helper_and_reports_timeout(self):
        self.process.returncode = None
        self.process.poll.side_effect = lambda: self.process.returncode
        self.process.kill.side_effect = lambda: setattr(self.process, "returncode", -9)
        self.clock.side_effect = [100.0, 114.0]
        self.assertEqual(current_location.locate()["error"], "location_timeout")
        self.process.kill.assert_called_once_with()
        self.process.communicate.assert_called_once_with(timeout=1)

    def test_cancel_during_lock_wait_never_starts_another_helper(self):
        with current_location._lock:
            result = current_location.locate(cancelled=lambda: True)
        self.assertEqual(result["error"], "cancelled")
        self.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
