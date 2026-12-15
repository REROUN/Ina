"""No actual volume, monitor, subprocess, or WMI mutation in these tests."""

import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from agents.pc import windows_controls as controls


def display(identifier, *, primary=False, internal=False, supported=True, backend='ddc'):
    return {'display_id': identifier, 'name': identifier, 'primary': primary, 'internal': internal,
            'supported': supported, 'backend': backend, 'level_percent': 40, 'error': None,
            '_identity': 'identity-' + identifier, '_index': 0, '_instance_id': 'instance-' + identifier}


class WindowsControlsTests(unittest.TestCase):
    def setUp(self):
        self.control = controls.WindowsControls()

    def test_invalid_values_never_launch_a_helper(self):
        with patch.object(self.control, '_run') as run:
            for options in ({'percent': True}, {'percent': -1}, {'percent': 101}, {'percent': float('nan')},
                            {'percent': 10 ** 400},
                            {'delta': False}, {'delta': 101}, {'delta': float('inf')},
                            {'percent': 40, 'delta': 5}, {'mute': 1}, {}):
                with self.subTest(options=options), self.assertRaises(controls.WindowsControlError):
                    self.control.set_volume(**options)
            for options in ({'percent': '50'}, {'percent': 50, 'display_id': True},
                            {'delta': 5, 'display_id': ''}, {}):
                with self.subTest(options=options), self.assertRaises(controls.WindowsControlError):
                    self.control.set_brightness(**options)
        run.assert_not_called()

    def test_relative_volume_clamps_and_preserves_mute_unless_explicit(self):
        for before, delta, target in ((95, 10, 100), (5, -10, 0), (35, 10, 45)):
            read = Mock(side_effect=[(before, True), (target, True)])
            level, mute = Mock(), Mock()
            result = controls._volume_operation('volume_set', {'delta': delta}, read, level, mute)
            self.assertTrue(result['ok'])
            self.assertEqual(result['level_percent'], target)
            self.assertTrue(result['mute'])
            level.assert_called_once_with(target)
            mute.assert_not_called()

    def test_mute_only_does_not_write_volume_and_readback_mismatch_is_visible(self):
        level, mute = Mock(), Mock()
        result = controls._volume_operation('volume_set', {'mute': True},
                    Mock(side_effect=[(35, False), (35, True)]), level, mute)
        self.assertTrue(result['ok'])
        level.assert_not_called()
        mute.assert_called_once_with(True)
        result = controls._volume_operation('volume_set', {'percent': 60, 'mute': False},
                    Mock(side_effect=[(35, False), (42, True)]), Mock(), Mock())
        self.assertFalse(result['ok'])
        self.assertEqual(result['error'], 'readback_mismatch')
        self.assertEqual(result['level_percent'], 42)
        self.assertTrue(result['mute'])

    def test_volume_read_failure_is_not_reported_as_success(self):
        read = Mock(side_effect=[(35, False), controls.WindowsControlError('endpoint_disconnected')])
        with self.assertRaises(controls.WindowsControlError) as caught:
            controls._volume_operation('volume_set', {'percent': 50}, read, Mock(), Mock())
        self.assertEqual(caught.exception.code, 'endpoint_disconnected')

    def test_ddc_relative_change_uses_native_range_and_confirms_readback(self):
        write = Mock(return_value=True)
        result = controls._ddc_operation({'delta': 20}, Mock(side_effect=[(180, 200), (200, 200)]), write)
        self.assertTrue(result['ok'])
        self.assertEqual(result['level_percent'], 100)
        write.assert_called_once_with(200)
        result = controls._ddc_operation({'percent': 50}, Mock(side_effect=[(180, 200), (70, 200)]),
                                         Mock(return_value=True))
        self.assertFalse(result['ok'])
        self.assertEqual(result['level_percent'], 35)
        self.assertEqual(result['target_percent'], 50)

    def test_ddc_failed_write_and_failed_readback_are_visible(self):
        with self.assertRaises(controls.WindowsControlError) as caught:
            controls._ddc_operation({'percent': 50}, Mock(return_value=(80, 100)), Mock(return_value=False))
        self.assertEqual(caught.exception.code, 'brightness_write_failed')
        with self.assertRaises(controls.WindowsControlError):
            controls._ddc_operation({'percent': 50}, Mock(side_effect=[(80, 100),
                controls.WindowsControlError('ddcci_brightness_unsupported')]), Mock(return_value=True))

    def test_default_brightness_prefers_supported_primary_then_unique_internal(self):
        primary = display('primary', primary=True)
        internal = display('internal', internal=True, backend='wmi')
        with patch.object(self.control, '_brightness_inventory', return_value=([internal, primary], [])), \
             patch.object(self.control, '_run', return_value={'ok': True, 'level_percent': 65}) as run:
            result = self.control.set_brightness(percent=65)
        self.assertTrue(result['ok'])
        self.assertEqual(result['displays'][0]['display_id'], 'primary')
        self.assertEqual(run.call_args.args[0], 'ddc_set')
        primary['supported'] = False
        with patch.object(self.control, '_brightness_inventory', return_value=([primary, internal], [])), \
             patch.object(self.control, '_run', return_value={'ok': True, 'level_percent': 50}) as run:
            self.control.set_brightness(delta=10)
        self.assertEqual(run.call_args.args[0], 'set')
        self.assertTrue(run.call_args.kwargs['wmi'])
        self.assertEqual(run.call_args.args[1]['delta'], 10)

    def test_ambiguous_external_displays_are_not_guessed_and_explicit_id_is_honored(self):
        rows = [display('first'), display('second')]
        with patch.object(self.control, '_brightness_inventory', return_value=(rows, [])), \
             patch.object(self.control, '_run', return_value={'ok': True, 'level_percent': 20}) as run:
            with self.assertRaises(controls.WindowsControlError) as caught:
                self.control.set_brightness(percent=20)
            self.assertEqual(caught.exception.code, 'display_selection_required')
            run.assert_not_called()
            result = self.control.set_brightness(percent=20, display_id='second')
            self.assertEqual(result['displays'][0]['display_id'], 'second')

    def test_unknown_and_unsupported_display_never_receive_a_write(self):
        with patch.object(self.control, '_brightness_inventory', return_value=([display('off', supported=False)], [])), \
             patch.object(self.control, '_run') as run:
            for identifier, code in (('missing', 'display_not_found'), ('off', 'brightness_unsupported')):
                with self.assertRaises(controls.WindowsControlError) as caught:
                    self.control.set_brightness(percent=20, display_id=identifier)
                self.assertEqual(caught.exception.code, code)
        run.assert_not_called()

    def test_no_supported_displays_is_unsupported_not_ambiguous(self):
        with patch.object(self.control, '_brightness_inventory', return_value=([display('off', supported=False)], [])), \
             patch.object(self.control, '_run') as run:
            with self.assertRaises(controls.WindowsControlError) as caught:
                self.control.set_brightness(percent=20)
        self.assertEqual(caught.exception.code, 'brightness_unsupported')
        run.assert_not_called()

    def test_brightness_timeout_reports_uncertain_outcome_without_stale_readback(self):
        with patch.object(self.control, '_brightness_inventory', return_value=([display('one', primary=True)], [])), \
             patch.object(self.control, '_run', side_effect=controls.WindowsControlError('helper_timeout', outcome_unknown=True)):
            result = self.control.set_brightness(percent=60)
        self.assertFalse(result['ok'])
        self.assertIsNone(result['displays'][0]['level_percent'])
        self.assertTrue(result['displays'][0]['outcome_unknown'])
        self.assertNotIn('_identity', result['displays'][0])

    def test_cancellation_after_inventory_prevents_mutation(self):
        cancelled = [False]
        self.control.cancelled = lambda: cancelled[0]
        def inventory():
            cancelled[0] = True
            return [display('one', primary=True)], []
        with patch.object(self.control, '_brightness_inventory', side_effect=inventory), \
             patch.object(self.control, '_run') as run:
            with self.assertRaises(controls.WindowsControlError) as caught:
                self.control.set_brightness(percent=50)
        self.assertEqual(caught.exception.code, 'cancelled')
        run.assert_not_called()

    def test_wmi_monitor_mapping_avoids_duplicate_ddc_probe_and_ids_are_stable(self):
        monitor = {'identity': r'\\?\DISPLAY#ABC123#4&INSTANCE#{GUID}', 'name': 'Laptop',
                   'device_name': r'\\.\DISPLAY1', 'primary': True}
        internal = {'instance_id': r'DISPLAY\ABC123\4&INSTANCE_0', 'level_percent': 70, 'levels': [0, 50, 100]}
        with patch.object(self.control, '_run', side_effect=[{'ok': True, 'monitors': [monitor]},
             {'ok': True, 'displays': [internal]}]) as run:
            result = self.control.get_brightness()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(len(result['displays']), 1)
        self.assertTrue(result['displays'][0]['internal'])
        self.assertTrue(result['displays'][0]['primary'])
        self.assertEqual(result['displays'][0]['level_percent'], 70)
        self.assertEqual(controls._display_id('wmi', internal['instance_id']),
                         controls._display_id('wmi', internal['instance_id'].lower()))

    def test_unsupported_monitors_and_wmi_errors_remain_visible(self):
        monitor = {'identity': 'external', 'name': 'External', 'device_name': 'DISPLAY2', 'primary': True}
        with patch.object(self.control, '_run', side_effect=[{'ok': True, 'monitors': [monitor]},
             controls.WindowsControlError('wmi_unavailable'), controls.WindowsControlError('helper_timeout')]):
            result = self.control.get_brightness()
        self.assertTrue(result['ok'])
        self.assertFalse(result['displays'][0]['supported'])
        self.assertEqual(result['displays'][0]['error'], 'helper_timeout')
        self.assertEqual(result['warnings'], [{'backend': 'wmi', 'error': 'wmi_unavailable'}])

    def test_helper_is_hidden_without_shell_interpolation_and_returns_real_fields(self):
        process = Mock(returncode=0)
        process.communicate.return_value = (json.dumps({'ok': True, 'level_percent': 37, 'mute': False}), None)
        process.poll.return_value = 0
        with patch.object(controls.subprocess, 'Popen', return_value=process) as launch, \
             patch.object(controls.sys, 'platform', 'win32'):
            result = self.control.set_volume(percent=37)
        self.assertEqual(result['level_percent'], 37)
        self.assertEqual(json.loads(process.communicate.call_args_list[0].kwargs['input'])['percent'], 37)
        self.assertNotIn('shell', launch.call_args.kwargs)
        self.assertEqual(launch.call_args.kwargs['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.assertIn('--worker', launch.call_args.args[0])

    def test_timeout_kills_isolated_native_helper_and_marks_mutation_unknown(self):
        process = Mock(returncode=None)
        process.poll.return_value = None
        process.communicate.side_effect = [subprocess.TimeoutExpired('helper', .05), ('', None)]
        with patch.object(controls.subprocess, 'Popen', return_value=process), \
             patch.object(controls.sys, 'platform', 'win32'), \
             patch.object(controls.time, 'monotonic', side_effect=[0, 0, 5]):
            with self.assertRaises(controls.WindowsControlError) as caught:
                self.control.set_volume(percent=37)
        self.assertEqual(caught.exception.code, 'helper_timeout')
        self.assertTrue(caught.exception.outcome_unknown)
        process.kill.assert_called_once_with()

    def test_initial_cancel_and_non_windows_never_spawn(self):
        with patch.object(controls.subprocess, 'Popen') as launch:
            with self.assertRaises(controls.WindowsControlError):
                controls.WindowsControls(cancelled=lambda: True).get_volume()
            with patch.object(controls.sys, 'platform', 'linux'):
                with self.assertRaises(controls.WindowsControlError):
                    self.control.get_volume()
        launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
