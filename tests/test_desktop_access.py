"""Desktop boundaries with synthetic windows and in-memory generated pixels only."""

from contextlib import nullcontext
from copy import deepcopy
import ctypes
import io
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from agents.pc import desktop_access as desktop


def window(handle=100, pid=500, **changes):
    return dict({'hwnd': handle, 'pid': pid, 'title': 'Example document', 'app': 'notepad.exe',
                 'class_name': 'Notepad', 'rect': {'left': 100, 'top': 100, 'right': 900, 'bottom': 700},
                 'visible': True, 'minimized': False, 'maximized': False, 'cloaked': False}, **changes)


def snapshot(rows=None, **changes):
    return dict({'foreground': 100, 'windows': rows or [window()], 'truncated': False,
                 'above_foreground': [], 'z_order_complete': True,
                 'virtual_rect': {'left': -1920, 'top': 0, 'right': 1920, 'bottom': 1080}}, **changes)


class DesktopAccessTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.physical_pixels.side_effect = nullcontext
        self.current = snapshot()
        self.native.snapshot.side_effect = lambda: deepcopy(self.current)
        self.native.foreground.side_effect = lambda: self.current['foreground']
        self.native.window.side_effect = lambda handle: deepcopy(next(
            (row for row in self.current['windows'] if row['hwnd'] == handle), None))
        self.factory = self.enterContext(patch.object(desktop, '_NativeDesktop', return_value=self.native))
        self.grab = self.enterContext(patch('PIL.ImageGrab.grab', side_effect=AssertionError('Real screenshots forbidden')))
        self.render = self.enterContext(patch.object(desktop, '_render_window_bounded', side_effect=AssertionError('Real window rendering forbidden')))

    def assert_code(self, expected, callback):
        with self.assertRaises(desktop.DesktopAccessError) as caught:
            callback()
        self.assertEqual(caught.exception.code, expected)

    def capture_pixels(self, width=800, height=600):
        def image(*args, **kwargs):
            result = Image.new('RGB', (width, height), '#123456')
            result.putpixel((width - 1, height - 1), (255, 255, 255))
            return result
        self.render.side_effect = image

    def test_list_has_safe_metadata_and_foreground_first_without_capture(self):
        self.current['windows'] = [window(101, 501, title='Background'), window(),
                                   window(102, 502, title='Invisible', visible=False)]
        result = desktop.desktop_windows()
        self.assertTrue(result['ok'])
        self.assertEqual(result['foreground_id'], 'hwnd:64:500')
        self.assertEqual([row['pid'] for row in result['windows']], [500, 501])
        self.assertTrue(result['windows'][0]['capture_allowed'])
        self.assertEqual(result['windows'][1]['capture_reason'], 'window_not_foreground')
        self.assertNotIn('class_name', result['windows'][0])
        self.grab.assert_not_called()

    def test_success_captures_only_active_bounds_and_returns_png_in_memory(self):
        self.capture_pixels()
        result = desktop.capture_active_window()
        self.assertEqual((result['width'], result['height']), (800, 600))
        self.assertTrue(result['image_png'].startswith(b'\x89PNG'))
        self.assertEqual(result['window']['id'], 'hwnd:64:500')
        self.render.assert_called_once()
        self.assertEqual(self.render.call_args.args[0]['hwnd'], 100)
        self.assertEqual(result['capture_scope'], 'window')
        self.grab.assert_not_called()
        with Image.open(io.BytesIO(result['image_png'])) as image:
            self.assertEqual(image.getpixel((0, 0)), (18, 52, 86))

    def test_capture_rejects_nonforeground_minimized_occluded_or_offscreen(self):
        scenarios = [
            ('window_not_foreground', snapshot([window(), window(101, 501)], foreground=101)),
            ('window_minimized', snapshot([window(minimized=True)])),
            ('window_partly_offscreen', snapshot([window(rect={'left': 9000, 'top': 0, 'right': 9300, 'bottom': 100})])),
            ('window_visibility_unconfirmed', snapshot(above_foreground=[999])),
            ('window_visibility_unconfirmed', snapshot(truncated=True)),
        ]
        for code, state in scenarios:
            with self.subTest(code=code):
                self.current = state
                self.assert_code(code, lambda: desktop.capture_active_window('hwnd:64:500'))
        self.grab.assert_not_called()

    def test_an_edge_beyond_the_screen_matters_only_when_the_screen_is_read(self):
        state = snapshot([window(rect={'left': 1800, 'top': 0, 'right': 2100, 'bottom': 100})])
        row = state['windows'][0]
        self.assertIsNone(desktop._capture_reason(row, state, window_scoped=True))
        self.assertIsNone(desktop._capture_reason(row, state, for_input=True))
        self.assertEqual(desktop._capture_reason(row, state), 'window_partly_offscreen')

    def test_sensitive_apps_and_titles_cannot_be_captured_or_controlled(self):
        cases = [window(app='Codex.exe'), window(app='1Password.exe'), window(app='WindowsTerminal.exe'),
                 window(app='CredentialUIBroker.exe'), window(title='.env - Visual Studio Code', app='Code.exe'),
                 window(title='API keys - OpenAI', app='chrome.exe'), window(title='Windows 보안'),
                 window(class_name='ConsoleWindowClass', app='python.exe'), window(app='')]
        for row in cases:
            with self.subTest(row=row['app'], title=row['title']):
                self.current = snapshot([row])
                reason = 'app_identity_unavailable' if not row['app'] else 'protected_window'
                self.assert_code(reason, desktop.capture_active_window)
                self.assert_code(reason, lambda: desktop.control_window('hwnd:64:500', 'close'))
        self.grab.assert_not_called()
        self.native.perform.assert_not_called()

    def test_invalid_and_reused_ids_fail_before_capture_or_action(self):
        for identifier in ('hwnd:64', 'hwnd:0:500', 'hwnd:64:0', 'hwnd:64:500 trailing', 100, None):
            with self.subTest(identifier=identifier):
                self.assert_code('invalid_window_id', lambda: desktop.control_window(identifier, 'activate'))
        self.assert_code('stale_window', lambda: desktop.capture_active_window('hwnd:64:999'))
        self.native.window.return_value = None
        self.native.window.side_effect = lambda handle: window(pid=999)
        self.assert_code('stale_window', lambda: desktop.control_window('hwnd:64:500', 'close'))
        self.grab.assert_not_called()
        self.native.perform.assert_not_called()

    def test_foreground_or_sensitive_title_changed_during_capture_discards_pixels(self):
        for change in (snapshot(foreground=101, rows=[window(), window(101, 501)]),
                       snapshot([window(title='.env - Notepad')]),
                       snapshot([window(rect={'left': 110, 'top': 100, 'right': 910, 'bottom': 700})])):
            with self.subTest(change=change):
                self.native.snapshot.side_effect = [snapshot(), change]
                self.capture_pixels()
                self.assert_code('window_changed_during_capture', desktop.capture_active_window)

    def test_image_size_is_checked_and_output_is_bounded(self):
        self.capture_pixels(700, 600)
        self.assert_code('capture_bounds_mismatch', desktop.capture_active_window)
        self.current = snapshot([window(rect={'left': -1800, 'top': 0, 'right': 1200, 'bottom': 1000})])
        self.capture_pixels(3000, 1000)
        result = desktop.capture_active_window()
        self.assertEqual(result['width'], 1920)
        self.assertLessEqual(result['height'], 1080)

    def test_native_capture_errors_do_not_include_private_exception_text(self):
        self.render.side_effect = RuntimeError('private details')
        self.assert_code('capture_failed', desktop.capture_active_window)

    def test_true_window_render_ignores_occlusion_without_screen_fallback(self):
        self.current = snapshot([window(), window(101, 501, title='Opaque overlay')], above_foreground=[101])
        self.capture_pixels()
        result = desktop.capture_active_window()
        self.assertTrue(result['window']['capture_allowed'])
        self.assertEqual(result['capture_method'], 'PrintWindow')
        self.assertEqual(desktop._capture_reason(self.current['windows'][0], self.current, for_input=True), 'window_occluded')
        self.grab.assert_not_called()

    def test_missing_blank_corrupt_or_unsupported_window_render_never_falls_back(self):
        for outcome, code in ((None, 'capture_failed'), (Image.new('RGB', (800, 600), 'black'), 'window_capture_blank'),
                              (Image.new('RGB', (800, 600), 'white'), 'window_capture_blank'),
                              (b'invalid', 'capture_failed')):
            with self.subTest(code=code):
                self.render.side_effect = None
                self.render.return_value = outcome
                self.assert_code(code, desktop.capture_active_window)
        self.render.side_effect = desktop.DesktopAccessError('window_capture_unsupported')
        self.assert_code('window_capture_unsupported', desktop.capture_active_window)
        self.grab.assert_not_called()

    def test_cancelled_capture_never_returns_image_bytes(self):
        self.assert_code('cancelled', lambda: desktop.capture_active_window(cancelled=lambda: True))
        self.render.assert_not_called()
        stop = [False]
        def render(*args, **kwargs):
            stop[0] = True
            result = Image.new('RGB', (800, 600), 'blue')
            result.putpixel((0, 0), (255, 255, 255))
            return result
        self.render.side_effect = render
        self.assert_code('cancelled', lambda: desktop.capture_active_window(cancelled=lambda: stop[0]))

    def test_all_fixed_actions_require_observed_state_change(self):
        for action in ('activate', 'minimize', 'maximize', 'restore', 'close'):
            with self.subTest(action=action):
                self.current = snapshot([window(minimized=action in ('activate', 'restore'), maximized=action == 'restore')],
                                        foreground=0 if action == 'activate' else 100)

                def perform(handle, requested):
                    self.assertEqual((handle, requested), (100, action))
                    row = self.current['windows'][0]
                    if requested == 'close':
                        self.current['windows'] = []
                    elif requested == 'activate':
                        row['minimized'] = False
                        self.current['foreground'] = handle
                    else:
                        row['minimized'] = requested == 'minimize'
                        row['maximized'] = requested == 'maximize'
                    return True

                self.native.perform.side_effect = perform
                result = desktop.control_window('hwnd:64:500', action)
                self.assertTrue(result['ok'])
                self.assertEqual(result['action'], action)
        self.grab.assert_not_called()

    def test_save_prompt_or_refused_close_requires_user_without_dismissing(self):
        self.native.perform.return_value = True
        with patch.object(desktop.time, 'monotonic', side_effect=[0, 3]):
            result = desktop.control_window('hwnd:64:500', 'close')
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'requires_user')
        self.assertEqual(result['reason'], 'close_unconfirmed_or_save_prompt')
        self.native.perform.assert_called_once_with(100, 'close')

    def test_cancel_before_action_never_creates_native_backend(self):
        self.assert_code('cancelled', lambda: desktop.control_window('hwnd:64:500', 'close', cancelled=lambda: True))
        self.factory.assert_not_called()
        self.assert_code('invalid_window_action', lambda: desktop.control_window('hwnd:64:500', 'type_password'))
        self.factory.assert_not_called()

    def test_cancel_after_action_does_not_retry_or_claim_success(self):
        cancelled = [False]
        def perform(*args):
            cancelled[0] = True
            return True
        self.native.perform.side_effect = perform
        self.assert_code('cancelled_after_action', lambda: desktop.control_window(
            'hwnd:64:500', 'close', cancelled=lambda: cancelled[0]))
        self.native.perform.assert_called_once()

    def test_close_readback_never_reports_reused_handle_as_the_closed_target(self):
        def perform(*args):
            self.current['windows'] = [window(pid=999, title='Different window')]
            return True
        self.native.perform.side_effect = perform
        result = desktop.control_window('hwnd:64:500', 'close')
        self.assertTrue(result['ok'])
        self.assertEqual(result['window']['id'], 'hwnd:64:500')
        self.assertFalse(result['window']['capture_allowed'])
        self.assertEqual(result['window']['capture_reason'], 'window_closed')


class NativeSnapshotTests(unittest.TestCase):
    """Exercise the native enumeration algorithm with no WinDLL or real HWNDs."""

    def setUp(self):
        self.enterContext(patch.object(desktop.time, 'monotonic', return_value=0))

    def native(self, handles, rows, above=()):
        native = object.__new__(desktop._NativeDesktop)
        native.user = Mock()
        native.callback_type = lambda callback: callback
        native.foreground = lambda: 100
        native.window = Mock(side_effect=lambda handle: deepcopy(rows.get(handle)))
        native.user.IsWindowVisible.side_effect = lambda handle: bool(rows.get(handle, {}).get('visible'))
        native.visited = []

        def enumerate_windows(callback, data):
            for handle in handles:
                native.visited.append(handle)
                if not callback(handle, data):
                    return False
            return True

        native.user.EnumWindows.side_effect = enumerate_windows
        chain = [100, *above, 0]
        previous = dict(zip(chain, chain[1:]))
        native.user.GetWindow.side_effect = lambda handle, mode: previous.get(handle, 0)
        metrics = {76: -1920, 77: 0, 78: 3840, 79: 1080}
        native.user.GetSystemMetrics.side_effect = metrics.__getitem__
        return native

    def test_hundreds_of_hidden_windows_do_not_consume_visible_budget_or_metadata_queries(self):
        hidden = list(range(1000, 1600))
        rows = {100: window(), 101: window(101, 501, title='Other')}
        native = self.native([*hidden, 100, 101], rows, above=hidden)
        state = native.snapshot()
        self.assertFalse(state['truncated'])
        self.assertTrue(state['z_order_complete'])
        self.assertEqual(state['above_foreground'], [])
        self.assertEqual([call.args[0] for call in native.window.call_args_list], [100, 101])
        self.assertIsNone(desktop._capture_reason(rows[100], state))

    def test_visible_cap_still_rejects_incomplete_inventory(self):
        rows = {handle: window(handle, handle + 500) for handle in (100, 101, 102)}
        native = self.native([100, 101, *range(1000, 1500), 102], rows)
        with patch.object(desktop, 'MAX_ENUMERATED', 2):
            state = native.snapshot()
        self.assertTrue(state['truncated'])
        self.assertEqual(len(state['windows']), 2)
        self.assertEqual(native.window.call_count, 2)
        self.assertEqual(desktop._capture_reason(rows[100], state), 'window_visibility_unconfirmed')

    def test_exact_visible_cap_followed_only_by_hidden_windows_is_complete(self):
        rows = {100: window(), 101: window(101, 501)}
        native = self.native([100, 101, *range(1000, 1500)], rows)
        with patch.object(desktop, 'MAX_ENUMERATED', 2):
            state = native.snapshot()
        self.assertFalse(state['truncated'])
        self.assertEqual(native.window.call_count, 2)

    def test_raw_hidden_handle_count_remains_bounded(self):
        native = self.native([100, *range(1000, 2000)], {100: window()})
        with patch.object(desktop, 'MAX_RAW_HANDLES', 8):
            state = native.snapshot()
        self.assertTrue(state['truncated'])
        self.assertEqual(len(native.visited), 9)  # ninth callback stops before native metadata
        native.window.assert_called_once_with(100)

    def test_time_budget_remains_a_capture_blocker(self):
        native = self.native([100, 1000, 1001], {100: window()})
        with patch.object(desktop.time, 'monotonic', side_effect=[0, .1, 1.1]):
            state = native.snapshot()
        self.assertTrue(state['truncated'])
        self.assertEqual(len(native.visited), 2)

    def test_cloaked_and_minimized_visible_windows_keep_metadata_but_do_not_occlude(self):
        rows = {100: window(), 101: window(101, 501, cloaked=True),
                102: window(102, 502, minimized=True)}
        native = self.native([100, 101, 102], rows, above=[101, 102])
        state = native.snapshot()
        self.assertEqual(state['above_foreground'], [101, 102])
        self.assertTrue(state['windows'][1]['cloaked'])
        self.assertTrue(state['windows'][2]['minimized'])
        self.assertIsNone(desktop._capture_reason(rows[100], state))

    def test_newly_visible_missing_window_still_fails_completeness_guard(self):
        rows = {100: window()}
        native = self.native([100, 101], rows, above=[101])
        checks = []

        def visible(handle):
            checks.append(handle)
            return handle == 100 or checks.count(101) > 1

        native.user.IsWindowVisible.side_effect = visible
        state = native.snapshot()
        self.assertEqual(state['above_foreground'], [101])
        self.assertEqual(desktop._capture_reason(rows[100], state), 'window_visibility_unconfirmed')

    def test_hidden_z_order_cycles_and_raw_chain_limits_remain_incomplete(self):
        native = self.native([100], {100: window()})
        native.user.GetWindow.side_effect = lambda handle, mode: {100: 1000, 1000: 1001, 1001: 1000}[handle]
        state = native.snapshot()
        self.assertFalse(state['z_order_complete'])
        self.assertEqual(state['above_foreground'], [])
        self.assertEqual(native.user.GetWindow.call_count, 3)
        native.user.GetWindow.reset_mock()
        native.user.GetWindow.side_effect = lambda handle, mode: 1000 if handle == 100 else handle + 1
        with patch.object(desktop, 'MAX_RAW_HANDLES', 4):
            state = native.snapshot()
        self.assertFalse(state['z_order_complete'])
        self.assertEqual(native.user.GetWindow.call_count, 5)


class WindowRenderTests(unittest.TestCase):
    def test_timeout_allows_only_one_outstanding_worker_and_discards_late_image(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        image = Image.new('RGB', (8, 8), 'blue')
        backend = Mock()
        def render(row):
            started.set()
            release.wait(2)
            return image
        backend.render_window.side_effect = render
        original_close = image.close
        def close():
            original_close()
            finished.set()
        image.close = close
        try:
            with patch.object(desktop, '_NativeDesktop', return_value=backend), patch.object(desktop, 'WINDOW_CAPTURE_TIMEOUT', .01):
                with self.assertRaises(desktop.DesktopAccessError) as caught:
                    desktop._render_window_bounded(window())
                self.assertEqual(caught.exception.code, 'window_capture_timeout')
                self.assertTrue(started.is_set())
                with self.assertRaises(desktop.DesktopAccessError) as busy:
                    desktop._render_window_bounded(window())
                self.assertEqual(busy.exception.code, 'window_capture_busy')
                self.assertEqual(backend.render_window.call_count, 1)
        finally:
            release.set()
            self.assertTrue(finished.wait(1))
            self.assertTrue(desktop._CAPTURE_SLOT.acquire(timeout=1))
            desktop._CAPTURE_SLOT.release()

    def test_worker_failure_and_cancellation_never_return_pixels(self):
        backend = Mock()
        backend.render_window.side_effect = desktop.DesktopAccessError('window_capture_unsupported')
        with patch.object(desktop, '_NativeDesktop', return_value=backend):
            with self.assertRaises(desktop.DesktopAccessError) as caught:
                desktop._render_window_bounded(window())
        self.assertEqual(caught.exception.code, 'window_capture_unsupported')
        image = Image.new('RGB', (8, 8), 'blue')
        stop = [False]
        def render(row):
            stop[0] = True
            return image
        backend.render_window.side_effect = render
        with patch.object(desktop, '_NativeDesktop', return_value=backend):
            with self.assertRaises(desktop.DesktopAccessError) as caught:
                desktop._render_window_bounded(window(), cancelled=lambda: stop[0])
        self.assertEqual(caught.exception.code, 'cancelled')
        with self.assertRaises(ValueError):
            image.getpixel((0, 0))

    def test_native_printwindow_uses_empty_dib_and_crops_frame_without_bitblt(self):
        native = object.__new__(desktop._NativeDesktop)
        native.user = Mock()
        native.window = Mock(return_value=window())
        native.foreground = lambda: 100
        native.physical_pixels = nullcontext
        def bounds(handle, pointer):
            pointer._obj.left, pointer._obj.top = 90, 90
            pointer._obj.right, pointer._obj.bottom = 910, 710
            return True
        native.user.GetWindowRect.side_effect = bounds
        # A frozen app is refused before PrintWindow could wait for it.
        native.user.IsHungAppWindow.return_value = True
        with self.assertRaises(desktop.DesktopAccessError) as caught:
            native.render_window(window())
        self.assertEqual(caught.exception.code, 'window_not_responding')
        native.user.PrintWindow.assert_not_called()
        native.user.IsHungAppWindow.return_value = False
        gdi, buffers = Mock(), []
        gdi.CreateCompatibleDC.return_value = 5
        gdi.SelectObject.return_value = 7
        def dib(dc, info, usage, pointer, section, offset):
            self.assertEqual((info._obj.header.width, info._obj.header.height, info._obj.header.bit_count), (820, -620, 32))
            data = ctypes.create_string_buffer(820 * 620 * 4)
            buffers.append(data)
            pointer._obj.value = ctypes.addressof(data)
            return 6
        gdi.CreateDIBSection.side_effect = dib
        def print_window(handle, dc, flags):
            self.assertEqual((handle, dc, flags), (100, 5, 2))
            self.assertEqual(bytes(buffers[0][:8]), b'\x00' * 8)
            ctypes.memset(buffers[0], 127, 820 * 620 * 4)
            return True
        native.user.PrintWindow.side_effect = print_window
        with patch.object(desktop.ctypes, 'WinDLL', return_value=gdi):
            image = native.render_window(window())
        self.assertEqual(image.size, (800, 600))
        self.assertEqual(image.getpixel((0, 0)), (127, 127, 127))
        image.close()
        gdi.BitBlt.assert_not_called()
        native.user.GetDC.assert_not_called()
        gdi.DeleteObject.assert_called_once_with(6)
        gdi.DeleteDC.assert_called_once_with(5)


if __name__ == '__main__':
    unittest.main()
