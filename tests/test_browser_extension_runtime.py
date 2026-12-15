"""Official extension lifecycle contract; no browser, tokens, or profile reads."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agents.web.browser_runtime import BrowserRuntime, BrowserRuntimeError
from agents.web.chrome_profile import ChromeProfile, ChromeProfileError


class Page:
    def __init__(self, url='about:blank'):
        self.url = url
        self.closed = False
        self.handlers = {}
        self.frames = []
        self.on = Mock(side_effect=lambda event, fn: self.handlers.__setitem__(event, fn))
        self.title = Mock(return_value='Synthetic blank')
        self.route = Mock()
        self.route_web_socket = Mock()
        self.set_default_timeout = Mock()
        self.set_default_navigation_timeout = Mock()
        self.wait_for_timeout = Mock()
        self.close = Mock(side_effect=self._close)

    def is_closed(self):
        return self.closed

    def _close(self):
        self.closed = True
        if 'close' in self.handlers:
            self.handlers['close']()


class Context:
    def __init__(self, pages):
        self.pages = pages
        self.on = Mock()
        self.close = Mock()
        self.route = Mock()
        self.route_web_socket = Mock()
        self.new_page = Mock(side_effect=self._new_page)

    def _new_page(self):
        page = Page()
        self.pages.append(page)
        return page


class BrowserExtensionRuntimeTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent))
        self.root = Path(root)
        self.enterContext(patch('agents.web.browser_runtime.PROJECT_DIR', self.root))
        self.profile = ChromeProfile(self.root/'chrome.exe', self.root/'Synthetic Chrome',
                                     'Default', 'Synthetic user', '')
        self.profile_lookup = self.enterContext(patch('agents.web.browser_runtime.profile_from_settings', return_value=self.profile))
        self.blank, self.personal = Page(), Page('https://example.com/personal')
        self.context = Context([self.personal, self.blank])
        self.browser = Mock(contexts=[self.context])
        self.browser.is_connected.return_value = True
        self.manager = Mock()
        self.manager.chromium.connect.return_value = self.browser
        self.factory = self.enterContext(patch('playwright.sync_api.sync_playwright'))
        self.factory.return_value.start.return_value = self.manager
        self.bridge = Mock()
        self.endpoint = r'\\.\pipe\ina-synthetic-extension'
        self.bridge.start.return_value = self.endpoint
        self.bridge_factory = self.enterContext(patch('agents.web.browser_runtime.ExtensionBridge', return_value=self.bridge))
        self.forbidden = [self.enterContext(patch('agents.web.browser_runtime.'+name)) for name in
                          ('verify_context_profile', 'launch_chrome_profile', 'chrome_cdp_endpoint',
                           'wait_for_chrome_endpoint')]
        self.settings = {'browser_mode': 'chrome_extension', 'browser_extension_background': True}
        self.runtime = BrowserRuntime(self.settings)
        self.addCleanup(self.runtime.close)

    def assert_no_cdp_or_fallback(self):
        self.manager.chromium.connect_over_cdp.assert_not_called()
        self.manager.chromium.launch_persistent_context.assert_not_called()
        for method in self.forbidden:
            method.assert_not_called()

    def assert_personal_untouched(self):
        for method in (self.personal.close, self.personal.title, self.personal.on, self.personal.route,
                       self.personal.route_web_socket, self.personal.wait_for_timeout,
                       self.context.close, self.context.route, self.context.route_web_socket, self.browser.close):
            method.assert_not_called()

    def test_read_only_operations_never_start_extension_or_browser(self):
        self.assertEqual(self.runtime.snapshot()['status'], 'no_target')
        for action in ('pause_media', 'resume_media', 'close_tab', 'get_media_volume'):
            self.assertEqual(self.runtime.control(action, 'youtube')['status'], 'no_target')
        self.assertEqual(self.runtime.control('set_media_volume', 'youtube', percent=30)['status'], 'no_target')
        self.bridge_factory.assert_not_called()
        self.factory.assert_not_called()
        self.profile_lookup.assert_not_called()
        self.assert_no_cdp_or_fallback()

    def test_explicit_task_uses_extension_connect_and_reuses_owned_blank(self):
        snapshot = self.runtime.snapshot(create=True)
        self.assertEqual(snapshot['status'], 'ready')
        self.bridge_factory.assert_called_once_with(self.profile, root=self.root, background=True)
        callback = self.bridge.start.call_args.kwargs['cancelled']
        self.assertTrue(callable(callback))
        self.assertFalse(callback())
        self.manager.chromium.connect.assert_called_once_with(self.endpoint, timeout=5000)
        self.context.new_page.assert_not_called()
        self.assertEqual(self.runtime._owned_pages, {self.blank})
        self.assertEqual(self.runtime._page, self.blank)
        self.assertFalse(self.runtime.profile_dir.exists())
        self.assert_no_cdp_or_fallback()
        self.assert_personal_untouched()
        self.assertTrue(self.runtime.close())
        self.blank.close.assert_called_once()
        self.manager.stop.assert_called_once()
        self.bridge.stop.assert_called_once()
        self.assert_personal_untouched()

    def test_default_background_is_false_and_nonblank_tabs_are_not_adopted(self):
        self.runtime.settings.pop('browser_extension_background')
        self.context.pages.remove(self.blank)
        self.runtime.snapshot(create=True)
        self.bridge_factory.assert_called_once_with(self.profile, root=self.root, background=False)
        self.context.new_page.assert_called_once()
        owned = self.context.pages[-1]
        self.assertEqual(self.runtime._owned_pages, {owned})
        self.runtime.close()
        owned.close.assert_called_once()
        self.assert_personal_untouched()

    def test_missing_token_or_extension_preserves_error_and_never_falls_back(self):
        for code in ('chrome_extension_token_missing', 'chrome_extension_not_installed',
                     'chrome_extension_token_invalid'):
            with self.subTest(code=code):
                self.bridge.start.side_effect = ChromeProfileError(code)
                with self.assertRaises(BrowserRuntimeError) as error:
                    self.runtime.snapshot(create=True)
                self.assertEqual(error.exception.code, code)
                self.assertIsNone(self.runtime._extension_bridge)
                self.assert_no_cdp_or_fallback()
        self.factory.assert_not_called()
        self.manager.chromium.connect.assert_not_called()
        self.assertEqual(self.bridge.stop.call_count, 3)
        self.assert_personal_untouched()

    def test_connect_failure_stops_bridge_and_manager_without_closing_user_browser(self):
        self.manager.chromium.connect.side_effect = RuntimeError('synthetic driver failure')
        with self.assertRaises(BrowserRuntimeError) as error:
            self.runtime.snapshot(create=True)
        self.assertEqual(error.exception.code, 'browser_unavailable')
        self.bridge.stop.assert_called_once()
        self.manager.stop.assert_called_once()
        self.assert_no_cdp_or_fallback()
        self.assert_personal_untouched()

    def test_cancelled_request_starts_nothing(self):
        with self.assertRaises(BrowserRuntimeError) as error:
            self.runtime.snapshot(create=True, cancelled=lambda: True)
        self.assertEqual(error.exception.code, 'cancelled')
        self.bridge_factory.assert_not_called()
        self.factory.assert_not_called()

    def test_disconnect_is_read_only_until_explicit_task_and_uses_new_bridge(self):
        self.runtime.snapshot(create=True)
        self.browser.is_connected.return_value = False
        self.assertEqual(self.runtime.snapshot()['status'], 'no_target')
        self.assertEqual(self.runtime.control('pause_media', 'all_media')['status'], 'no_target')
        self.bridge_factory.assert_called_once()
        replacement_page = Page()
        replacement_context = Context([self.personal, replacement_page])
        replacement_browser = Mock(contexts=[replacement_context])
        replacement_browser.is_connected.return_value = True
        replacement_bridge = Mock()
        replacement_bridge.start.return_value = r'\\.\pipe\ina-synthetic-reconnected'
        self.bridge_factory.return_value = replacement_bridge
        self.manager.chromium.connect.return_value = replacement_browser
        self.assertEqual(self.runtime.snapshot(create=True)['status'], 'ready')
        self.assertEqual(self.bridge_factory.call_count, 2)
        self.bridge.stop.assert_called_once()
        self.assertEqual(self.runtime._owned_pages, {replacement_page})
        self.runtime.close()
        replacement_page.close.assert_called_once()
        replacement_bridge.stop.assert_called_once()
        replacement_context.close.assert_not_called()
        replacement_browser.close.assert_not_called()
        self.assertEqual(self.manager.stop.call_count, 2)
        self.assert_no_cdp_or_fallback()
        self.assert_personal_untouched()

    def test_manual_owned_tab_close_does_not_reconnect_or_adopt_personal_tab(self):
        self.runtime.snapshot(create=True)
        self.blank.close()
        self.assertEqual(self.runtime.snapshot()['status'], 'no_target')
        self.assertEqual(self.runtime.control('resume_media', 'youtube')['status'], 'no_target')
        self.context.new_page.assert_not_called()
        self.runtime.snapshot(create=True)
        self.context.new_page.assert_called_once()
        self.bridge_factory.assert_called_once()
        self.assert_personal_untouched()

    def test_owned_popup_cleanup_leaves_unrelated_pages_open(self):
        self.runtime.snapshot(create=True)
        popup = Page()
        self.context.pages.append(popup)
        self.blank.handlers['popup'](popup)
        self.assertEqual(self.runtime._owned_pages, {self.blank, popup})
        self.runtime.close()
        self.blank.close.assert_called_once()
        popup.close.assert_called_once()
        self.assert_personal_untouched()


if __name__ == '__main__':
    unittest.main()
