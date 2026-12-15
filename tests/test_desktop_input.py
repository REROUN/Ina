"""Synthetic desktop and SendInput buffers; never operate a real window."""

from contextlib import nullcontext
from copy import deepcopy
import ctypes
import itertools
import unittest
from unittest.mock import Mock, patch

from agents.pc import desktop_input as desktop
from tests.test_desktop_access import snapshot, window


WINDOW_ID = 'hwnd:64:500'
RECT = {'left': 100, 'top': 100, 'right': 900, 'bottom': 700}


class DesktopInputTests(unittest.TestCase):
    def setUp(self):
        self.current = snapshot()
        self.native = Mock()
        self.native.physical_pixels.side_effect = nullcontext
        self.native.snapshot.side_effect = lambda: deepcopy(self.current)
        self.native.foreground.side_effect = lambda: self.current['foreground']
        self.native.window.side_effect = lambda handle: deepcopy(next(
            (row for row in self.current['windows'] if row['hwnd'] == handle), None))
        self.native.input_conflict.return_value = False
        self.native.password_focused.return_value = False
        self.native.point_matches.return_value = True
        self.events = []
        self.after_send = None

        def send(events):
            self.events.extend(deepcopy(events))
            if events[-1].get('time'):
                self.activity.return_value = events[-1]['time']
            if self.after_send:
                self.after_send(events)
            return len(events)

        self.native.send.side_effect = send
        self.factory = self.enterContext(patch.object(desktop, '_NativeInput', return_value=self.native))
        self.activity = self.enterContext(patch.object(desktop, 'input_activity_token', return_value=123))
        self.tick = self.enterContext(patch.object(desktop, '_input_tick', side_effect=itertools.count(1000)))
        self.sleep = self.enterContext(patch.object(desktop.time, 'sleep', return_value=None))

    def perform(self, action, **kwargs):
        return desktop.perform_input(WINDOW_ID, RECT, action, **kwargs)

    def assert_code(self, code, callback):
        with self.assertRaises(desktop.DesktopInputError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)

    def test_click_maps_scaled_capture_to_physical_virtual_desktop(self):
        result = self.perform({'type': 'click', 'x': 100, 'y': 50}, capture_size=(400, 300))
        self.assertEqual(result, {'ok': True, 'status': 'input_sent', 'action': 'click',
                                 'window_id': WINDOW_ID, 'events_sent': 3})
        self.native.point_matches.assert_called_once_with(100, 301, 201)
        move = self.events[0]
        self.assertEqual(move['flags'], 0xC001)
        self.assertEqual(move['dx'], round((301 + 1920) * 65535 / 3839))
        self.assertEqual(move['dy'], round(201 * 65535 / 1079))
        self.assertEqual([e['flags'] for e in self.events[1:]], [2, 4])

    def test_right_double_click_has_balanced_button_events(self):
        self.perform({'type': 'double_click', 'x': 799, 'y': 599, 'button': 'right'})
        self.native.point_matches.assert_called_once_with(100, 899, 699)
        self.assertEqual([e['flags'] for e in self.events[1:]], [8, 16, 8, 16])
        self.assertEqual(desktop._held_after(self.events), [])

    def test_negative_monitor_coordinates_map_without_wrapping(self):
        rect = {'left': -1800, 'top': 50, 'right': -1000, 'bottom': 650}
        self.current = snapshot([window(rect=rect)])
        desktop.perform_input(WINDOW_ID, rect, {'type': 'click', 'x': 0, 'y': 0})
        self.native.point_matches.assert_called_once_with(100, -1800, 50)
        self.assertGreaterEqual(self.events[0]['dx'], 0)
        self.assertLess(self.events[0]['dx'], 65535)

    def test_unicode_korean_and_emoji_use_utf16_packets_not_clipboard(self):
        self.perform({'type': 'type_text', 'text': '한글 😀'})
        units = [event['scan'] for event in self.events if event['flags'] == 4]
        data = b''.join(unit.to_bytes(2, 'little') for unit in units)
        self.assertEqual(data.decode('utf-16-le'), '한글 😀')
        self.assertTrue(all(e['vk'] == 0 for e in self.events))
        self.assertEqual([e['flags'] for e in self.events], [4, 6] * len(units))

    def test_typing_rechecks_window_between_short_chunks_and_stops_on_focus_loss(self):
        self.after_send = lambda events: self.current.update(foreground=101)
        self.assert_code('window_not_foreground', lambda: self.perform({'type': 'type_text', 'text': 'a' * 40}))
        self.assertEqual(len(self.events), 16 * 2)
        self.assertEqual(desktop._held_after(self.events), [])

    def test_typing_cancellation_does_not_send_remaining_characters(self):
        stop = [False]
        self.after_send = lambda events: stop.__setitem__(0, True)
        self.assert_code('cancelled_after_input', lambda: self.perform(
            {'type': 'type_text', 'text': 'a' * 40}, cancelled=lambda: stop[0]))
        self.assertEqual(len(self.events), 32)

    def test_editor_unsaved_title_change_allows_remaining_text_but_protected_title_does_not(self):
        self.after_send = lambda events: self.current['windows'][0].update(title='*Example document')
        self.assertTrue(self.perform({'type': 'type_text', 'text': 'a' * 40})['ok'])
        self.assertEqual(len(self.events), 80)
        self.events.clear()
        self.after_send = lambda events: self.current['windows'][0].update(title='.env - Notepad')
        self.assert_code('protected_window', lambda: self.perform({'type': 'type_text', 'text': 'b' * 40}))
        self.assertEqual(len(self.events), 32)

    def test_bounded_action_timeout_stops_remaining_text(self):
        with patch.object(desktop.time, 'monotonic', side_effect=[0, 0, 0, 9]):
            self.assert_code('input_timeout', lambda: self.perform({'type': 'type_text', 'text': 'a' * 40}))
        self.assertEqual(len(self.events), 32)

    def test_unicode_surrogate_pair_is_not_split_across_send_batches(self):
        self.perform({'type': 'type_text', 'text': 'a' * 15 + '😀' + 'b'})
        packets = [call.args[0] for call in self.native.send.call_args_list]
        for events in packets:
            data = b''.join(event['scan'].to_bytes(2, 'little') for event in events if event['flags'] == 4)
            data.decode('utf-16-le')
        self.assertEqual(len(packets), 2)

    def test_allowed_chord_orders_modifiers_and_releases_in_reverse(self):
        self.perform({'type': 'key', 'keys': ['Z', 'Control', 'Shift']})
        self.assertEqual([(e['vk'], e['flags']) for e in self.events],
                         [(0x11, 0), (0x10, 0), (ord('Z'), 0),
                          (ord('Z'), 2), (0x10, 2), (0x11, 2)])

    def test_navigation_keys_include_extended_flag_and_escape_is_allowed(self):
        self.perform({'type': 'key', 'keys': ['LEFT']})
        self.assertEqual([e['flags'] for e in self.events], [1, 3])
        self.events.clear()
        self.perform({'type': 'key', 'keys': ['Esc']})
        self.assertEqual([e['vk'] for e in self.events], [0x1b, 0x1b])

    def test_windows_launcher_shell_and_clipboard_shortcuts_are_not_allowed(self):
        for keys in (['WIN', 'R'], ['WIN'], ['CTRL', 'ESCAPE'], ['ALT', 'F2'],
                     ['CTRL', 'SHIFT', 'ESCAPE'], ['CTRL', 'V'], ['CTRL', 'C'],
                     ['CTRL', 'X'], ['CTRL', 'SHIFT', 'V'], ['CTRL', 'SHIFT', 'I'],
                     ['CTRL', 'SHIFT', 'J'], ['CTRL', 'SHIFT', 'C'], ['F12'],
                     ['CTRL', 'ALT', 'DELETE'], ['CTRL', 'CTRL', 'A']):
            with self.subTest(keys=keys):
                with self.assertRaises(desktop.DesktopInputError):
                    self.perform({'type': 'key', 'keys': keys})
        self.factory.assert_not_called()

    def test_common_app_shortcuts_are_available_and_balanced(self):
        combinations = [['CTRL', key] for key in ('K', 'N', 'O', 'P', 'G', 'H', 'D', 'E', 'R')]
        combinations += [[key] for key in ('F2', 'F3', 'F6')]
        combinations += [['ALT', key] for key in ('F', 'E', 'V', 'H')]
        combinations += [['CTRL', 'SHIFT', 'O']]
        for keys in combinations:
            with self.subTest(keys=keys):
                self.events.clear()
                self.assertTrue(self.perform({'type': 'key', 'keys': keys})['ok'])
                self.assertEqual(desktop._held_after(self.events), [])

    def test_slack_shortcuts_work_without_enabling_browser_console(self):
        self.current = snapshot([window(app='slack.exe')])
        for keys in (['CTRL', 'K'], ['CTRL', 'SHIFT', 'K']):
            self.assertTrue(self.perform({'type': 'key', 'keys': keys})['ok'])
        self.current = snapshot([window(app='firefox.exe')])
        self.assert_code('key_chord_not_allowed_for_app', lambda: self.perform(
            {'type': 'key', 'keys': ['CTRL', 'SHIFT', 'K']}))

    def test_shift_n_allows_explorer_folder_but_not_private_browser_session(self):
        self.current = snapshot([window(app='explorer.exe')])
        self.assertTrue(self.perform({'type': 'key', 'keys': ['CTRL', 'SHIFT', 'N']})['ok'])
        for app in ('chrome.exe', 'msedge.exe', 'firefox.exe'):
            self.current = snapshot([window(app=app)])
            self.assert_code('key_chord_not_allowed_for_app', lambda: self.perform(
                {'type': 'key', 'keys': ['CTRL', 'SHIFT', 'N']}))

    def test_system_print_chord_does_not_enable_editor_palette_or_firefox_private_window(self):
        self.current = snapshot([window(app='chrome.exe')])
        self.assertTrue(self.perform({'type': 'key', 'keys': ['CTRL', 'SHIFT', 'P']})['ok'])
        for app in ('Code.exe', 'firefox.exe', 'slack.exe'):
            self.current = snapshot([window(app=app)])
            self.assert_code('key_chord_not_allowed_for_app', lambda: self.perform(
                {'type': 'key', 'keys': ['CTRL', 'SHIFT', 'P']}))

    def test_f5_refresh_does_not_start_editor_debugger(self):
        self.current = snapshot([window(app='chrome.exe')])
        self.assertTrue(self.perform({'type': 'key', 'keys': ['F5']})['ok'])
        self.current = snapshot([window(app='Code.exe')])
        self.assert_code('key_chord_not_allowed_for_app', lambda: self.perform({'type': 'key', 'keys': ['F5']}))

    def test_text_control_characters_and_excessive_payload_fail_before_native(self):
        for text in ('', 'a' * 4001, 'line\nnext', 'line\rnext', 'a\tb', '\x00', '\x1b', '\ud800'):
            with self.subTest(length=len(text)):
                self.assert_code('invalid_text', lambda: self.perform({'type': 'type_text', 'text': text}))
        self.factory.assert_not_called()

    def test_scroll_uses_bounded_native_wheel_delta_and_current_point(self):
        self.perform({'type': 'scroll', 'x': 200, 'y': 100, 'delta': -240})
        self.assertEqual(self.events[-1], desktop._mouse(0x800, data=-240))
        encoded = desktop._native_inputs([self.events[-1]])
        self.assertEqual(encoded[0].mi.mouseData, 0xffffff10)
        self.assertFalse(any(desktop._release(e) for e in self.events))

    def test_drag_has_bounded_steps_and_releases_button_on_success(self):
        result = self.perform({'type': 'drag', 'x': 10, 'y': 20, 'to_x': 100, 'to_y': 150})
        self.assertTrue(result['ok'])
        self.assertEqual(result['events_sent'], 13)
        self.assertEqual(self.events[1]['flags'], 2)
        self.assertEqual(self.events[-1]['flags'], 4)
        self.assertEqual(self.native.point_matches.call_count, 11)
        self.assertEqual(desktop._held_after(self.events), [])
        self.assertTrue(any(call.kwargs['held_mouse'] for call in self.native.input_conflict.call_args_list))

    def test_drag_cancel_after_mouse_down_always_releases_without_moving(self):
        stop = [False]
        self.after_send = lambda events: stop.__setitem__(0, True)
        self.assert_code('cancelled_after_input', lambda: self.perform(
            {'type': 'drag', 'x': 10, 'y': 20, 'to_x': 100, 'to_y': 150}, cancelled=lambda: stop[0]))
        self.assertEqual([event['flags'] for event in self.events], [0xC001, 2, 4])

    def test_drag_occluding_popup_releases_without_more_movement(self):
        self.after_send = lambda events: self.native.point_matches.__setattr__('return_value', False)
        self.assert_code('point_not_in_target_window', lambda: self.perform(
            {'type': 'drag', 'x': 10, 'y': 20, 'to_x': 100, 'to_y': 150}))
        self.assertEqual([event['flags'] for event in self.events], [0xC001, 2, 4])

    def test_drag_release_failure_retries_release_but_never_claims_success(self):
        calls = [0]
        def send(events):
            calls[0] += 1
            self.events.extend(events)
            return 0 if calls[0] == 12 else len(events)
        self.native.send.side_effect = send
        self.assert_code('input_delivery_failed', lambda: self.perform(
            {'type': 'drag', 'x': 10, 'y': 20, 'to_x': 100, 'to_y': 150}))
        self.assertEqual([event['flags'] for event in self.events[-2:]], [4, 4])

    def test_long_text_is_given_time_to_arrive(self):
        self.assertGreaterEqual(desktop.MAX_ACTION_SECONDS + desktop.MAX_TEXT_CHARS / desktop.TYPING_RATE, 25)

    def test_partial_chord_insertion_releases_only_inserted_modifiers(self):
        self.native.send.side_effect = [2, 1, 1]
        self.assert_code('input_delivery_failed', lambda: self.perform(
            {'type': 'key', 'keys': ['CTRL', 'SHIFT', 'Z']}))
        cleanup = [call.args[0][0] for call in self.native.send.call_args_list[1:]]
        self.assertEqual([(e['vk'], e['flags']) for e in cleanup], [(0x10, 2), (0x11, 2)])

    def test_partial_chord_release_is_retried_without_repeating_key_down(self):
        self.native.send.side_effect = [1, 0, 1]
        self.assert_code('input_delivery_failed', lambda: self.perform({'type': 'key', 'keys': ['CTRL', 'A']}))
        cleanup = [call.args[0][0] for call in self.native.send.call_args_list[1:]]
        self.assertEqual(cleanup, [desktop._key(17, flags=2), desktop._key(17, flags=2)])

    def test_unreleased_modifier_reports_specific_failure(self):
        self.native.send.side_effect = [1, 0, 0]
        self.assert_code('input_release_failed', lambda: self.perform({'type': 'key', 'keys': ['CTRL', 'A']}))

    def test_partial_click_insertion_releases_inserted_button(self):
        self.native.send.side_effect = [2, 1]
        self.assert_code('input_delivery_failed', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))
        self.assertEqual(self.native.send.call_args_list[1].args[0], [desktop._mouse(4)])

    def test_send_exception_cleanup_does_not_expose_private_error(self):
        self.native.send.side_effect = [RuntimeError('private text'), 1, 1]
        self.assert_code('input_delivery_failed', lambda: self.perform({'type': 'key', 'keys': ['CTRL', 'A']}))
        releases = [call.args[0][0] for call in self.native.send.call_args_list[1:]]
        self.assertEqual([(e['vk'], e['flags']) for e in releases], [(65, 2), (17, 2)])

    def test_zero_insertion_does_not_claim_uipi_cause_or_attempt_bypass(self):
        self.native.send.return_value = 0
        self.native.send.side_effect = None
        self.assert_code('input_delivery_failed', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))
        self.native.send.assert_called_once()

    def test_protected_shell_sensitive_and_password_controls_reject_input(self):
        for row in (window(app='Codex.exe'), window(app='powershell.exe'),
                    window(title='Run', class_name='#32770', app='explorer.exe'),
                    window(title='실행', class_name='#32770', app='explorer.exe'),
                    window(title='API keys - Browser'), window(app='')):
            with self.subTest(app=row['app'], title=row['title']):
                self.current = snapshot([row])
                with self.assertRaises(desktop.DesktopInputError):
                    self.perform({'type': 'key', 'keys': ['ENTER']})
        self.current = snapshot()
        self.native.password_focused.return_value = True
        self.assert_code('protected_input', lambda: self.perform({'type': 'type_text', 'text': 'example'}))
        self.native.send.assert_not_called()

    def test_window_identity_bounds_occlusion_and_foreground_checks(self):
        cases = [('stale_window', snapshot([window(pid=501)])),
                 ('window_bounds_changed', snapshot([window(rect=dict(RECT, left=101))])),
                 ('window_not_foreground', snapshot(foreground=101)),
                 ('window_minimized', snapshot([window(minimized=True)])),
                 ('window_occluded', snapshot([window(), window(101, 501)], above_foreground=[101])),
                 ('window_visibility_unconfirmed', snapshot(truncated=True))]
        for code, state in cases:
            with self.subTest(code=code):
                self.current = state
                self.assert_code(code, lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))
        self.native.send.assert_not_called()

    def test_last_moment_identity_change_prevents_insertion(self):
        self.native.window.side_effect = lambda handle: window(title='Different page')
        self.assert_code('window_changed', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))
        self.native.send.assert_not_called()

    def test_point_overlay_and_user_modifiers_do_not_get_forcibly_cleared(self):
        self.native.point_matches.return_value = False
        self.assert_code('point_not_in_target_window', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))
        self.native.point_matches.return_value = True
        self.native.input_conflict.return_value = True
        self.assert_code('physical_input_active', lambda: self.perform({'type': 'key', 'keys': ['ENTER']}))
        self.native.send.assert_not_called()

    def test_clickthrough_overlay_requires_explicit_native_flags_and_actual_point_target(self):
        self.current = snapshot([window(), window(101, 501, input_passthrough=True)], above_foreground=[101])
        self.assertTrue(self.perform({'type': 'click', 'x': 1, 'y': 1})['ok'])
        self.native.point_matches.return_value = False
        self.assert_code('point_not_in_target_window', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))
        self.native.point_matches.return_value = True
        self.current['windows'][1]['input_passthrough'] = False
        self.assert_code('window_occluded', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}))

    def test_initial_cancel_and_invalid_requests_never_construct_backend(self):
        self.assert_code('cancelled', lambda: self.perform({'type': 'click', 'x': 1, 'y': 1}, cancelled=lambda: True))
        cases = [{'type': 'click', 'x': -1, 'y': 0}, {'type': 'click', 'x': 800, 'y': 0},
                 {'type': 'click', 'x': True, 'y': 0}, {'type': 'click', 'x': float('nan'), 'y': 0},
                 {'type': 'click', 'x': 1, 'y': 1, 'shell': 'cmd'},
                 {'type': 'scroll', 'x': 0, 'y': 0, 'delta': True},
                 {'type': 'scroll', 'x': 0, 'y': 0, 'delta': 1201},
                 {'type': 'drag', 'x': 0, 'y': 0, 'to_x': 800, 'to_y': 0},
                 {'type': 'drag', 'x': 0, 'y': 0, 'to_x': 1, 'to_y': 1, 'duration': 5},
                 {'type': 'shell', 'text': 'anything'}]
        for action in cases:
            with self.subTest(action=action):
                with self.assertRaises(desktop.DesktopInputError):
                    self.perform(action)
        self.assert_code('invalid_window_id', lambda: desktop.perform_input(None, RECT, {'type': 'key', 'keys': ['ENTER']}))
        self.assert_code('invalid_expected_rect', lambda: desktop.perform_input(WINDOW_ID, {}, {'type': 'key', 'keys': ['ENTER']}))
        self.assert_code('invalid_capture_size', lambda: self.perform({'type': 'key', 'keys': ['ENTER']}, capture_size=(True, 300)))
        self.factory.assert_not_called()

    def test_concurrent_input_fails_without_wait_or_interleaving(self):
        desktop._LOCK.acquire()
        try:
            self.assert_code('input_busy', lambda: self.perform({'type': 'key', 'keys': ['ENTER']}))
        finally:
            desktop._LOCK.release()
        self.factory.assert_not_called()

    def test_user_input_during_planning_blocks_all_insertion(self):
        self.activity.return_value = 124
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'click', 'x': 1, 'y': 1}, expected_activity=123))
        self.native.send.assert_not_called()

    def test_last_moment_user_activity_change_also_blocks_insertion(self):
        self.activity.side_effect = [123, 124]
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'key', 'keys': ['CTRL', 'K']}, expected_activity=123))
        self.native.send.assert_not_called()

    def test_own_input_does_not_invalidate_following_text_chunks(self):
        result = self.perform({'type': 'type_text', 'text': 'a' * 40}, expected_activity=123)
        self.assertTrue(result['ok'])
        self.assertEqual(len(self.events), 80)
        self.assertEqual(result['input_activity_token'], 1002)
        self.assertTrue(result['input_acknowledged'])
        self.assertEqual([call.args[0][-1]['time'] for call in self.native.send.call_args_list], [1000, 1001, 1002])

    def test_own_drag_updates_do_not_trigger_activity_cancellation(self):
        result = self.perform({'type': 'drag', 'x': 10, 'y': 10, 'to_x': 100, 'to_y': 100}, expected_activity=123)
        self.assertTrue(result['ok'])
        self.assertEqual(result['input_activity_token'], 1011)
        self.assertEqual(self.events[-1]['flags'], 4)

    def test_optional_activity_token_zero_and_dword_wrap_are_compared_by_equality(self):
        self.perform({'type': 'key', 'keys': ['ESCAPE']})
        self.activity.assert_not_called()
        for token in (0, 0xffffffff):
            self.activity.return_value = token
            self.assertTrue(self.perform({'type': 'key', 'keys': ['ESCAPE']}, expected_activity=token)['ok'])
        self.activity.return_value = 0
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'key', 'keys': ['ESCAPE']}, expected_activity=0xffffffff))

    def test_invalid_or_unavailable_activity_token_fails_closed(self):
        for token in (True, -1, 0x100000000, 1.0, '123'):
            self.assert_code('invalid_expected_activity', lambda: self.perform(
                {'type': 'key', 'keys': ['ESCAPE']}, expected_activity=token))
        self.factory.assert_not_called()
        self.activity.side_effect = desktop.DesktopInputError('input_activity_unavailable')
        self.assert_code('input_activity_unavailable', lambda: self.perform(
            {'type': 'key', 'keys': ['ESCAPE']}, expected_activity=123))
        self.native.send.assert_not_called()

    def test_delayed_own_click_tick_is_acknowledged_without_adopting_arbitrary_activity(self):
        pending = []
        def delayed(events):
            pending.append(events[-1]['time'])
            self.activity.return_value = 123
        self.after_send = delayed
        self.sleep.side_effect = lambda _seconds: setattr(self.activity, 'return_value', pending[-1])
        result = self.perform({'type': 'click', 'x': 20, 'y': 30}, expected_activity=123)
        self.assertEqual(result['input_activity_token'], 1000)
        self.assertTrue(result['input_acknowledged'])
        self.assertEqual(len(self.events), 3)
        self.assertEqual([event['time'] for event in self.events], [999, 999, 1000])
        self.sleep.assert_called_once_with(.005)

    def test_unknown_tick_during_ack_is_never_adopted(self):
        self.after_send = lambda events: setattr(self.activity, 'return_value', 777)
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'click', 'x': 20, 'y': 30}, expected_activity=123))
        self.assertEqual(len(self.events), 3)

    def test_user_activity_during_ack_native_queries_is_not_hidden(self):
        def inspected():
            if self.events:
                self.activity.return_value = 777
            return deepcopy(self.current)
        self.native.snapshot.side_effect = inspected
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'click', 'x': 20, 'y': 30}, expected_activity=123))
        self.assertEqual(len(self.events), 3)

    def test_user_input_between_text_batches_stops_before_next_insertion(self):
        def tick():
            if self.events:
                self.activity.return_value = 777
            return 1000 + len(self.events)
        self.tick.side_effect = tick
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'type_text', 'text': 'a' * 40}, expected_activity=123))
        self.assertEqual(len(self.events), 32)

    def test_ack_timeout_is_bounded_and_does_not_retry_input(self):
        self.after_send = lambda events: setattr(self.activity, 'return_value', 123)
        with patch.object(desktop.time, 'monotonic', side_effect=itertools.count(0, .02)):
            self.assert_code('input_ack_timeout', lambda: self.perform(
                {'type': 'click', 'x': 20, 'y': 30}, expected_activity=123))
        self.assertEqual(self.native.send.call_count, 1)
        self.assertLess(self.sleep.call_count, 30)

    def test_cancellation_during_ack_stops_without_another_action(self):
        stop = [False]
        self.after_send = lambda events: setattr(self.activity, 'return_value', 123)
        self.sleep.side_effect = lambda _seconds: stop.__setitem__(0, True)
        self.assert_code('cancelled_after_input', lambda: self.perform(
            {'type': 'click', 'x': 20, 'y': 30}, expected_activity=123, cancelled=lambda: stop[0]))
        self.assertEqual(self.native.send.call_count, 1)

    def test_double_click_can_open_new_same_process_foreground_before_ack(self):
        def opened(events):
            self.current['windows'].append(window(101, 500, title='Synthetic conversation'))
            self.current['foreground'] = 101
        self.after_send = opened
        result = self.perform({'type': 'double_click', 'x': 20, 'y': 30}, expected_activity=123)
        self.assertEqual(result['input_activity_token'], 1000)
        self.assertEqual(result['events_sent'], 5)

    def test_unrelated_foreground_during_ack_fails_closed(self):
        def switched(events):
            self.current['windows'].append(window(101, 501))
            self.current['foreground'] = 101
        self.after_send = switched
        self.assert_code('window_changed', lambda: self.perform(
            {'type': 'double_click', 'x': 20, 'y': 30}, expected_activity=123))
        self.assertEqual(self.native.send.call_count, 1)

    def test_physical_modifiers_during_ack_are_not_cleared_or_ignored(self):
        self.after_send = lambda events: setattr(self.native.input_conflict, 'return_value', True)
        self.assert_code('physical_input_active', lambda: self.perform(
            {'type': 'click', 'x': 20, 'y': 30}, expected_activity=123))
        self.assertEqual(self.native.send.call_count, 1)

    def test_zero_and_previous_stamp_wait_for_distinct_nonzero_boot_tick(self):
        self.tick.side_effect = [0, 123, 1000]
        result = self.perform({'type': 'key', 'keys': ['ESCAPE']}, expected_activity=123)
        self.assertEqual(result['input_activity_token'], 1000)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertEqual([event['time'] for event in self.events], [999, 1000])

    def test_stalled_boot_tick_fails_without_inserting_input(self):
        self.tick.side_effect = None
        self.tick.return_value = 123
        with patch.object(desktop.time, 'monotonic', side_effect=itertools.count(0, .01)):
            self.assert_code('input_stamp_unavailable', lambda: self.perform(
                {'type': 'key', 'keys': ['ESCAPE']}, expected_activity=123))
        self.native.send.assert_not_called()

    def test_drag_ack_cancellation_releases_button_without_retrying_move(self):
        stop = [False]
        self.after_send = lambda events: stop.__setitem__(0, True)
        self.assert_code('cancelled_after_input', lambda: self.perform(
            {'type': 'drag', 'x': 10, 'y': 10, 'to_x': 100, 'to_y': 100},
            expected_activity=123, cancelled=lambda: stop[0]))
        self.assertEqual([event['flags'] for event in self.events], [0xC001, 2, 4])
        self.assertNotIn('time', self.events[-1])

    def test_ack_stamped_native_buffers_preserve_exact_timestamp(self):
        values = desktop._native_inputs([
            dict(desktop._key(scan=0xd55c, flags=4), time=0xffffffff),
            dict(desktop._mouse(4), time=5678),
        ])
        self.assertEqual(values[0].ki.time, 0xffffffff)
        self.assertEqual(values[1].mi.time, 5678)

    def test_pending_click_down_is_not_final_ack_or_physical_user_conflict(self):
        def started(events):
            self.activity.return_value = events[1]['time']
            self.native.input_conflict.return_value = True  # own left-down
        def finished(_seconds):
            self.activity.return_value = self.events[-1]['time']
            self.native.input_conflict.return_value = False
        self.after_send = started
        self.sleep.side_effect = finished
        result = self.perform({'type': 'click', 'x': 20, 'y': 30}, expected_activity=123)
        self.sleep.assert_called_once_with(.005)
        self.assertEqual([event['time'] for event in self.events], [999, 999, 1000])
        self.assertEqual(result['input_activity_token'], 1000)

    def test_pending_keyboard_modifier_is_waited_for_until_last_keyup(self):
        def started(events):
            self.activity.return_value = events[0]['time']
            self.native.input_conflict.return_value = True  # own Ctrl-down
        def finished(_seconds):
            self.activity.return_value = self.events[-1]['time']
            self.native.input_conflict.return_value = False
        self.after_send = started
        self.sleep.side_effect = finished
        result = self.perform({'type': 'key', 'keys': ['CTRL', 'K']}, expected_activity=123)
        self.assertEqual([event['time'] for event in self.events], [999, 999, 999, 1000])
        self.assertEqual(self.events[-1]['vk'], 0x11)
        self.assertEqual(self.events[-1]['flags'], 2)
        self.assertEqual(result['input_activity_token'], 1000)
        self.sleep.assert_called_once_with(.005)

    def test_pending_stamp_without_final_event_times_out_instead_of_succeeding(self):
        def pending(events):
            self.activity.return_value = events[0]['time']
            self.native.input_conflict.return_value = True
        self.after_send = pending
        with patch.object(desktop.time, 'monotonic', side_effect=itertools.count(0, .02)):
            self.assert_code('input_ack_timeout', lambda: self.perform(
                {'type': 'click', 'x': 20, 'y': 30}, expected_activity=123))
        self.assertEqual(self.native.send.call_count, 1)

    def test_unknown_user_tick_while_pending_stops_before_final_ack(self):
        self.after_send = lambda events: setattr(self.activity, 'return_value', events[0]['time'])
        self.sleep.side_effect = lambda _seconds: setattr(self.activity, 'return_value', 777)
        self.assert_code('user_interrupted', lambda: self.perform(
            {'type': 'key', 'keys': ['CTRL', 'K']}, expected_activity=123))
        self.assertEqual(self.native.send.call_count, 1)

    def test_time_difference_does_not_leave_released_keys_or_buttons_marked_held(self):
        key_down = dict(desktop._key(0x11), time=999)
        key_up = dict(desktop._key(0x11, flags=2), time=1000)
        mouse_down = dict(desktop._mouse(2), time=999)
        mouse_up = dict(desktop._mouse(4), time=1000)
        self.assertEqual(desktop._held_after([key_down, key_up]), [])
        self.assertEqual(desktop._held_after([mouse_down, mouse_up]), [])
        self.assertEqual(desktop._held_after([key_down]), [dict(key_down, flags=2)])

    def test_wrap_boundary_pending_stamp_is_never_automatic_zero(self):
        self.tick.side_effect = [1]
        result = self.perform({'type': 'key', 'keys': ['ESCAPE']}, expected_activity=123)
        self.assertEqual([event['time'] for event in self.events], [0xffffffff, 1])
        self.assertEqual(result['input_activity_token'], 1)

    def test_native_input_structure_layout_and_unicode_flags(self):
        self.assertEqual(ctypes.sizeof(desktop._Input), 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
        values = desktop._native_inputs([desktop._key(scan=0xd55c, flags=4), desktop._mouse(0xC001, dx=123, dy=456)])
        self.assertEqual((values[0].type, values[0].ki.wVk, values[0].ki.wScan, values[0].ki.dwFlags), (1, 0, 0xd55c, 4))
        self.assertEqual((values[1].type, values[1].mi.dx, values[1].mi.dy), (0, 123, 456))


class ActivityTokenTests(unittest.TestCase):
    def test_native_read_returns_exact_dword_without_sendinput(self):
        user = Mock()
        def read(pointer):
            info = pointer._obj
            self.assertEqual(info.cbSize, 8)
            info.dwTime = 0xffffffff
            return True
        user.GetLastInputInfo.side_effect = read
        with patch.object(desktop.sys, 'platform', 'win32'), patch.object(desktop.ctypes, 'WinDLL', return_value=user, create=True):
            self.assertEqual(desktop.input_activity_token(), 0xffffffff)
        user.SendInput.assert_not_called()

    def test_failed_native_read_returns_safe_error_without_private_details(self):
        for outcome in (False, RuntimeError('private OS details')):
            user = Mock()
            if isinstance(outcome, Exception):
                user.GetLastInputInfo.side_effect = outcome
            else:
                user.GetLastInputInfo.return_value = outcome
            with patch.object(desktop.sys, 'platform', 'win32'), patch.object(desktop.ctypes, 'WinDLL', return_value=user, create=True):
                with self.assertRaises(desktop.DesktopInputError) as caught:
                    desktop.input_activity_token()
            self.assertEqual(caught.exception.code, 'input_activity_unavailable')
            user.SendInput.assert_not_called()


if __name__ == '__main__':
    unittest.main()
