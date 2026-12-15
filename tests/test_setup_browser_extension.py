"""Masked setup transaction tests with synthetic encrypted bytes only."""

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from agents.web.chrome_profile import ChromeProfile, ChromeProfileError
from setup import setup_browser_extension as setup


class BrowserExtensionSetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        self.settings_path = self.root/'ina_settings.json'
        self.original_settings = b'{"browser_mode":"chrome_profile","other_setting":true}\n'
        self.settings_path.write_bytes(self.original_settings)
        self.credentials = self.root/'runtime'/'browser-extension'/'credentials.dat'
        self.credentials.parent.mkdir(parents=True)
        self.original_credentials = b'SYNTHETIC-OLD-ENCRYPTED-BYTES'
        self.credentials.write_bytes(self.original_credentials)
        self.profile = ChromeProfile(self.root/'chrome.exe', self.root/'Synthetic Chrome',
                                     'Default', 'Synthetic user', '')
        self.profile_lookup = self.enterContext(patch.object(setup, 'profile_from_settings', return_value=self.profile))
        self.bridge = Mock()
        self.endpoint = r'\\.\pipe\ina-synthetic-setup'
        self.bridge.start.return_value = self.endpoint
        self.bridge_factory = self.enterContext(patch.object(setup, 'ExtensionBridge', return_value=self.bridge))
        self.page = Mock()
        self.page.url = 'about:blank'
        self.page.is_closed.return_value = False
        self.context = Mock()
        self.context.pages = [self.page]
        self.context.new_page.return_value = self.page
        self.browser = Mock(contexts=[self.context])
        self.manager = Mock()
        self.manager.chromium.connect.return_value = self.browser
        self.factory = self.enterContext(patch('playwright.sync_api.sync_playwright'))
        self.factory.return_value.start.return_value = self.manager
        self.save = self.enterContext(patch.object(setup, 'save_extension_token', side_effect=self.save_synthetic))
        self.token = 'synthetic-test-token-not-a-secret'

    def save_synthetic(self, profile, token, root):
        self.assertIs(profile, self.profile)
        self.assertEqual(token, self.token)
        self.assertEqual(root, self.root)
        self.assertEqual(self.settings_path.read_bytes(), self.original_settings)
        self.manager.chromium.connect.assert_called_once_with(self.endpoint, timeout=5000)
        self.page.goto.assert_called_once_with('about:blank', wait_until='domcontentloaded', timeout=5000)
        self.page.close.assert_called_once()
        self.credentials.write_bytes(b'SYNTHETIC-NEW-ENCRYPTED-BYTES')

    def assert_preserved(self):
        self.assertEqual(self.settings_path.read_bytes(), self.original_settings)
        self.assertEqual(self.credentials.read_bytes(), self.original_credentials)
        self.assertEqual(list(self.root.glob('.browser-settings-*')), [])
        self.assertEqual(list(self.credentials.parent.glob('.credentials-rollback-*')), [])

    def assert_browser_not_closed(self):
        self.browser.close.assert_not_called()
        self.context.close.assert_not_called()
        self.manager.chromium.connect_over_cdp.assert_not_called()
        self.manager.chromium.launch_persistent_context.assert_not_called()

    def test_success_saves_only_after_verified_connection_and_activates_last(self):
        cancel = lambda: False
        setup.verify_and_enable(self.profile, self.token, self.root, cancelled=cancel)
        self.bridge_factory.assert_called_once_with(self.profile, root=self.root, token=self.token)
        self.bridge.start.assert_called_once_with(cancelled=cancel)
        self.save.assert_called_once_with(self.profile, self.token, self.root)
        self.context.new_page.assert_not_called()
        settings = json.loads(self.settings_path.read_text(encoding='utf-8'))
        self.assertEqual(settings, {'browser_mode': 'chrome_extension', 'other_setting': True})
        self.assertEqual(self.credentials.read_bytes(), b'SYNTHETIC-NEW-ENCRYPTED-BYTES')
        self.assertEqual(list(self.root.glob('.browser-settings-*')), [])
        self.manager.stop.assert_called_once()
        self.bridge.stop.assert_called_once()
        self.assert_browser_not_closed()

    def test_invalid_connection_never_saves_token_or_settings(self):
        self.manager.chromium.connect.side_effect = RuntimeError('synthetic failure')
        with self.assertRaises(ChromeProfileError) as error:
            setup.verify_and_enable(self.profile, self.token, self.root)
        self.assertEqual(error.exception.code, 'chrome_extension_connection_failed')
        self.save.assert_not_called()
        self.assert_preserved()
        self.manager.stop.assert_called_once()
        self.bridge.stop.assert_called_once()
        self.assert_browser_not_closed()

    def test_no_relay_blank_creates_and_closes_only_owned_probe(self):
        personal = Mock(url='https://example.com/personal')
        personal.is_closed.return_value = False
        self.context.pages = [personal]
        setup.verify_and_enable(self.profile, self.token, self.root)
        self.context.new_page.assert_called_once()
        self.page.close.assert_called_once()
        personal.goto.assert_not_called()
        personal.close.assert_not_called()
        personal.title.assert_not_called()

    def test_bridge_specific_error_is_preserved_without_connect(self):
        self.bridge.start.side_effect = ChromeProfileError('chrome_extension_token_invalid')
        with self.assertRaises(ChromeProfileError) as error:
            setup.verify_and_enable(self.profile, self.token, self.root)
        self.assertEqual(error.exception.code, 'chrome_extension_token_invalid')
        self.factory.assert_not_called()
        self.save.assert_not_called()
        self.assert_preserved()
        self.bridge.stop.assert_called_once()

    def test_empty_contexts_or_failed_blank_probe_never_activates(self):
        for empty in (True, False):
            with self.subTest(empty_contexts=empty):
                self.browser.contexts = [] if empty else [self.context]
                self.page.goto.side_effect = RuntimeError('synthetic probe error')
                with self.assertRaises(ChromeProfileError):
                    setup.verify_and_enable(self.profile, self.token, self.root)
                self.save.assert_not_called()
                self.assert_preserved()
        self.page.close.assert_called_once()

    def test_cancellation_after_probe_preserves_credentials_and_settings(self):
        cancelled = threading.Event()
        self.page.goto.side_effect = lambda *args, **kwargs: cancelled.set()
        with self.assertRaises(ChromeProfileError) as error:
            setup.verify_and_enable(self.profile, self.token, self.root, cancelled.is_set)
        self.assertEqual(error.exception.code, 'cancelled')
        self.save.assert_not_called()
        self.page.close.assert_called_once()
        self.assert_preserved()
        self.manager.stop.assert_called_once()
        self.bridge.stop.assert_called_once()

    def test_cancellation_after_temp_flush_still_saves_nothing(self):
        cancelled = threading.Event()
        with patch.object(setup.os, 'fsync', side_effect=lambda fd: cancelled.set()):
            with self.assertRaises(ChromeProfileError) as error:
                setup.verify_and_enable(self.profile, self.token, self.root, cancelled.is_set)
        self.assertEqual(error.exception.code, 'cancelled')
        self.save.assert_not_called()
        self.assert_preserved()

    def test_selected_profile_changed_during_setup_preserves_original(self):
        self.profile_lookup.return_value = ChromeProfile(self.profile.executable, self.profile.user_data_dir,
                                                        'Profile 1', 'Different synthetic user', '')
        with self.assertRaises(ChromeProfileError) as error:
            setup.verify_and_enable(self.profile, self.token, self.root)
        self.assertEqual(error.exception.code, 'chrome_extension_profile_mismatch')
        self.save.assert_not_called()
        self.assert_preserved()

    def test_settings_replace_failure_rolls_back_previous_encrypted_bytes(self):
        real_replace = os.replace

        def fail_only_settings(source, target):
            if Path(target) == self.settings_path:
                raise OSError('synthetic settings write error')
            return real_replace(source, target)

        with patch.object(setup.os, 'replace', side_effect=fail_only_settings):
            with self.assertRaises(ChromeProfileError) as error:
                setup.verify_and_enable(self.profile, self.token, self.root)
        self.assertEqual(error.exception.code, 'chrome_extension_connection_failed')
        self.save.assert_called_once()
        self.assert_preserved()
        self.assert_browser_not_closed()

    def test_settings_failure_removes_only_new_credential_when_none_existed(self):
        self.credentials.unlink()
        with patch.object(setup.os, 'replace', side_effect=OSError('synthetic settings error')):
            with self.assertRaises(ChromeProfileError):
                setup.verify_and_enable(self.profile, self.token, self.root)
        self.assertFalse(self.credentials.exists())
        self.assertEqual(self.settings_path.read_bytes(), self.original_settings)
        self.assertEqual(list(self.root.glob('.browser-settings-*')), [])

    def test_token_save_failure_preserves_original_settings(self):
        self.save.side_effect = ChromeProfileError('chrome_extension_token_save_failed')
        with self.assertRaises(ChromeProfileError) as error:
            setup.verify_and_enable(self.profile, self.token, self.root)
        self.assertEqual(error.exception.code, 'chrome_extension_token_save_failed')
        self.assert_preserved()


if __name__ == '__main__':
    unittest.main()
