"""Existing-profile metadata and attachment checks, without launching Chrome."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from agents.web import chrome_profile as chrome


class ChromeProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'Default').mkdir()
        (self.root / 'Profile 2').mkdir()
        self.executable = self.root / 'chrome.exe'
        self.executable.write_bytes(b'not executable')
        self.profile = chrome.ChromeProfile(self.executable, self.root, 'Default', 'Work', '이근')
        self.write_state({'Default': {'name': 'Work', 'gaia_name': '이근',
                                     'user_name': 'private@example.invalid'},
                          'Profile 2': {'name': 'Work', 'gaia_name': 'Another Person'}})

    def write_state(self, cache):
        (self.root / 'Local State').write_text(json.dumps({'profile': {'info_cache': cache}}), encoding='utf-8')

    def test_exact_gaia_name_selects_existing_default_without_email(self):
        with patch.object(chrome, '_chrome_executable', return_value=self.executable):
            result = chrome.find_chrome_profile('이근', self.root)
        self.assertEqual(result.directory, 'Default')
        self.assertEqual(result.profile_path, self.root / 'Default')
        self.assertNotIn('private@', repr(result))

    def test_duplicate_names_missing_partial_and_invalid_directory_reject(self):
        for name, code in [('Work', 'chrome_profile_ambiguous'), ('근', 'chrome_profile_not_found')]:
            with self.subTest(name=name), self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.find_chrome_profile(name, self.root)
            self.assertEqual(caught.exception.code, code)
        self.write_state({'../elsewhere': {'gaia_name': '이근'}})
        with self.assertRaises(chrome.ChromeProfileError) as caught:
            chrome.find_chrome_profile('이근', self.root)
        self.assertEqual(caught.exception.code, 'chrome_profile_directory_invalid')

    def test_malformed_state_does_not_leak_contents(self):
        (self.root / 'Local State').write_text('private-invalid-json', encoding='utf-8')
        with self.assertRaises(chrome.ChromeProfileError) as caught:
            chrome.find_chrome_profile('이근', self.root)
        self.assertNotIn('private', str(caught.exception))

    def test_endpoint_is_local_and_strictly_parsed(self):
        path = self.root / 'DevToolsActivePort'
        path.write_text('54321\n/devtools/browser/abc-123\n', encoding='utf-8')
        self.assertEqual(chrome.chrome_cdp_endpoint(self.profile), 'ws://127.0.0.1:54321/devtools/browser/abc-123')
        for text in ('65536\n/devtools/browser', '12x\n/devtools/browser',
                     '80\n//evil.invalid', '80\n/devtools/browser/a?token=private',
                     '80\n/devtools/browser\nextra', 'x' * 600):
            path.write_text(text, encoding='utf-8')
            with self.subTest(text=text[:30]), self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.chrome_cdp_endpoint(self.profile)
            self.assertEqual(caught.exception.code, 'chrome_remote_debugging_required')

    def test_wrong_profile_and_probe_errors_close_without_fallback(self):
        for value in (str(self.root / 'Profile 2'), '', RuntimeError('private-detail')):
            context = Mock()
            page = context.new_page.return_value
            if isinstance(value, Exception):
                page.locator.return_value.inner_text.side_effect = value
            else:
                page.locator.return_value.inner_text.return_value = value
            with self.subTest(value=type(value).__name__), self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.verify_context_profile(context, self.profile)
            self.assertNotIn('private-detail', str(caught.exception))
            page.close.assert_called_once()
            context.new_page.assert_called_once()

    def test_verified_probe_can_become_task_tab_without_zero_tab_gap(self):
        context = Mock()
        page = context.new_page.return_value
        page.locator.return_value.inner_text.return_value = str(self.profile.profile_path)
        self.assertIs(chrome.verify_context_profile(context, self.profile), page)
        page.locator.assert_called_once_with('#profile_path')
        context.close.assert_not_called()
        context.new_page.assert_called_once()
        page.close.assert_not_called()
        self.assertEqual([call.args[0] for call in page.goto.call_args_list], ['chrome://version/', 'about:blank'])

    def test_keep_probe_still_closes_on_mismatch_or_cancel(self):
        for mismatch in (True, False):
            context = Mock()
            page = context.new_page.return_value
            page.locator.return_value.inner_text.return_value = str(
                self.root / 'Profile 2' if mismatch else self.profile.profile_path)
            cancelled = None if mismatch else Mock(side_effect=[False, False, False, False, True])
            with self.assertRaises(chrome.ChromeProfileError):
                chrome.verify_context_profile(context, self.profile, cancelled=cancelled)
            page.close.assert_called_once()

    def test_cancel_before_or_during_probe_has_no_inherited_tab_effect(self):
        context = Mock()
        with self.assertRaises(chrome.ChromeProfileError):
            chrome.verify_context_profile(context, self.profile, cancelled=lambda: True)
        context.new_page.assert_not_called()
        with self.assertRaises(chrome.ChromeProfileError):
            chrome.verify_context_profile(context, self.profile, cancelled=Mock(side_effect=[False, True]))
        context.new_page.return_value.close.assert_called_once()
        context.new_page.return_value.goto.assert_not_called()

    def test_opening_chrome_itself_names_the_profile(self):
        with (patch.object(chrome.subprocess, 'Popen') as popen,
              patch.object(chrome, 'profile_from_settings', return_value=self.profile)):
            self.assertTrue(chrome.open_chrome({}))
        self.assertEqual(popen.call_args.args[0], [str(self.executable), f'--user-data-dir={self.root}',
                                                   '--profile-directory=Default'])

    def test_launcher_uses_existing_directory_no_debug_flags_or_shell(self):
        with patch.object(chrome.subprocess, 'Popen') as popen:
            chrome.launch_chrome_profile(self.profile)
        args, kwargs = popen.call_args
        self.assertEqual(args[0], [str(self.executable), f'--user-data-dir={self.root}',
                                  '--profile-directory=Default', 'chrome://inspect/#remote-debugging'])
        self.assertFalse(kwargs['shell'])
        self.assertFalse(any(arg.startswith('--remote-debugging') for arg in args[0]))

    def test_launcher_rejects_arbitrary_url_or_cancel_without_process(self):
        with patch.object(chrome.subprocess, 'Popen') as popen:
            with self.assertRaises(chrome.ChromeProfileError):
                chrome.launch_chrome_profile(self.profile, 'file:///private')
            with self.assertRaises(chrome.ChromeProfileError):
                chrome.launch_chrome_profile(self.profile, cancelled=lambda: True)
        popen.assert_not_called()

    def test_configured_directory_cannot_select_a_different_profile(self):
        with patch.object(chrome, 'find_chrome_profile', return_value=self.profile):
            with self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.profile_from_settings({'browser_profile_directory': 'Profile 2'})
        self.assertEqual(caught.exception.code, 'chrome_profile_mismatch')

    def test_public_url_fallback_requests_exact_profile_without_claiming_load(self):
        with patch.object(chrome, 'profile_from_settings', return_value=self.profile), \
             patch('agents.web.browser_safety.validate_public_url', return_value='https://example.com/search?q=test'), \
             patch.object(chrome.subprocess, 'Popen') as popen:
            self.assertTrue(chrome.open_chrome_url({}, 'https://example.com/search?q=test'))
        self.assertEqual(popen.call_args.args[0][-1], 'https://example.com/search?q=test')
        self.assertIn('--profile-directory=Default', popen.call_args.args[0])

    def test_local_pdf_uses_encoded_file_uri_and_exact_profile_without_cdp(self):
        target = self.root / '한글 보고서 #1.pdf'
        target.write_bytes(b'%PDF-1.7\nfixture')
        with patch.object(chrome, 'profile_from_settings', return_value=self.profile), \
             patch.object(chrome.subprocess, 'Popen') as popen:
            self.assertTrue(chrome.open_chrome_pdf({}, target))
        arguments = popen.call_args.args[0]
        self.assertEqual(arguments[-1], target.resolve().as_uri())
        self.assertIn('%20', arguments[-1])
        self.assertIn('%23', arguments[-1])
        self.assertIn('--profile-directory=Default', arguments)
        self.assertFalse(popen.call_args.kwargs['shell'])

    def test_pdf_launcher_rejects_fake_header_protocol_and_cancel_without_process(self):
        target = self.root / 'fake.pdf'
        target.write_bytes(b'not pdf')
        with patch.object(chrome.subprocess, 'Popen') as popen:
            for value in (target, 'file:///C:/private.pdf', 'relative.pdf', self.root / 'missing.pdf', True):
                with self.subTest(value=value), self.assertRaises(chrome.ChromeProfileError) as caught:
                    chrome.open_chrome_pdf({}, value)
                self.assertEqual(caught.exception.code, 'chrome_pdf_invalid')
            with self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.open_chrome_pdf({}, target, cancelled=lambda: True)
            self.assertEqual(caught.exception.code, 'cancelled')
        popen.assert_not_called()

    def test_endpoint_probe_rejects_nonloopback_without_network(self):
        with patch.object(chrome.socket, 'create_connection') as connect:
            for endpoint in ('ws://example.com:123/devtools/browser',
                             'ws://127.0.0.1:123/devtools/browser?token=private',
                             'ws://name@127.0.0.1:123/devtools/browser',
                             'ws://127.0.0.1:123/other'):
                with self.subTest(endpoint=endpoint), self.assertRaises(chrome.ChromeProfileError):
                    chrome.chrome_endpoint_is_listening(endpoint)
        connect.assert_not_called()

    def test_endpoint_probe_is_bounded_and_closed_port_is_false(self):
        endpoint = 'ws://127.0.0.1:54321/devtools/browser/abc-123'
        with patch.object(chrome.socket, 'create_connection', side_effect=ConnectionRefusedError) as connect:
            self.assertFalse(chrome.chrome_endpoint_is_listening(endpoint))
        connect.assert_called_once_with(('127.0.0.1', 54321), timeout=.15)

    def test_wait_for_endpoint_handles_missing_stale_then_ready_without_launch(self):
        endpoint = 'ws://127.0.0.1:54321/devtools/browser/abc-123'
        with patch.object(chrome, 'chrome_cdp_endpoint', side_effect=[
                chrome.ChromeProfileError('chrome_remote_debugging_required'), endpoint, endpoint]), \
             patch.object(chrome, 'chrome_endpoint_is_listening', side_effect=[False, True]), \
             patch.object(chrome.time, 'sleep') as sleep, \
             patch.object(chrome, 'launch_chrome_profile') as launch:
            self.assertEqual(chrome.wait_for_chrome_endpoint(self.profile), endpoint)
        self.assertEqual(sleep.call_count, 2)
        launch.assert_not_called()

    def test_wait_for_endpoint_timeout_and_cancellation_preserve_reason(self):
        with patch.object(chrome, 'chrome_cdp_endpoint',
                          side_effect=chrome.ChromeProfileError('chrome_remote_debugging_required')):
            with self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.wait_for_chrome_endpoint(self.profile, timeout=0)
            self.assertEqual(caught.exception.code, 'chrome_remote_debugging_required')
        with patch.object(chrome, 'chrome_cdp_endpoint', return_value='unused'), \
             patch.object(chrome, 'chrome_endpoint_is_listening', return_value=True):
            with self.assertRaises(chrome.ChromeProfileError) as caught:
                chrome.wait_for_chrome_endpoint(self.profile, cancelled=Mock(side_effect=[False, True]))
            self.assertEqual(caught.exception.code, 'cancelled')


if __name__ == '__main__':
    unittest.main()
