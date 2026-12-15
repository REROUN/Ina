"""Synthetic pasted token formats; no clipboard, real token, or browser access."""

import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import Mock, patch

from agents.web import browser_extension as extension
from agents.web.chrome_profile import ChromeProfile, ChromeProfileError
from setup import setup_browser_extension as setup


KEY = 'PLAYWRIGHT_MCP_EXTENSION_TOKEN'
TOKEN = 'Synthetic_Case+plus/slash-0123456789=='


class ExtensionTokenInputTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')))
        self.output = self.enterContext(patch('builtins.print'))

    def assert_invalid(self, value):
        with self.assertRaises(ChromeProfileError) as caught:
            extension.normalize_token_input(value)
        self.assertEqual(caught.exception.code, 'chrome_extension_token_invalid')
        self.assertNotIn(TOKEN, str(caught.exception))
        self.assertNotIn(TOKEN, repr(caught.exception))

    def test_raw_or_one_outer_quote_pair_preserves_opaque_token(self):
        for value in (TOKEN, ' \r\n'+TOKEN+'\r\n ', '"'+TOKEN+'"', "'"+TOKEN+"'",
                      '  "'+TOKEN+'"  ', "  '"+TOKEN+"'  "):
            with self.subTest(format=value[:4]):
                self.assertEqual(extension.normalize_token_input(value), TOKEN)
        self.output.assert_not_called()

    def test_assignment_export_and_powershell_formats_extract_only_value(self):
        for value in (
            KEY+'='+TOKEN,
            KEY+' = '+TOKEN,
            KEY+'="'+TOKEN+'"',
            KEY+" = '"+TOKEN+"'",
            'export '+KEY+'='+TOKEN,
            'export '+KEY+'="'+TOKEN+'"',
            '$env:'+KEY+'='+TOKEN,
            '$env:'+KEY+" = '"+TOKEN+"'",
            '$env:'+KEY+' = "'+TOKEN+'";',
            '  '+KEY+' = "'+TOKEN+'" ;  ',
        ):
            with self.subTest(prefix=value.split('=')[0]):
                self.assertEqual(extension.normalize_token_input(value), TOKEN)
        self.output.assert_not_called()

    def test_narrow_json_token_or_env_object_is_supported(self):
        for value in (json.dumps({KEY: TOKEN}), json.dumps({'env': {KEY: TOKEN}}),
                      json.dumps({'env': {KEY: TOKEN}}, indent=2)):
            with self.subTest(nested='env' in value):
                self.assertEqual(extension.normalize_token_input(value), TOKEN)

    def test_ambiguous_json_and_wrong_keys_fail_closed(self):
        values = (
            '{}', '[]', 'null', 'true',
            json.dumps({'OTHER_TOKEN': TOKEN}),
            json.dumps({KEY: TOKEN, 'OTHER_TOKEN': 'other'}),
            json.dumps({'env': {KEY: TOKEN, 'OTHER_TOKEN': 'other'}}),
            json.dumps({'env': {KEY: TOKEN}, 'command': 'anything'}),
            json.dumps({'mcpServers': {'playwright': {'env': {KEY: TOKEN}}}}),
            json.dumps({KEY: {'token': TOKEN}}),
            json.dumps({'env': {KEY: None}}),
            '{"'+KEY+'":"'+TOKEN+'","'+KEY+'":"'+TOKEN+'"}',
            '{"env":{"'+KEY+'":"'+TOKEN+'","'+KEY+'":"'+TOKEN+'"}}',
            '{"env":{"'+KEY+'":"'+TOKEN+'"},"env":{"'+KEY+'":"'+TOKEN+'"}}',
        )
        for value in values:
            with self.subTest(shape=value[:16]):
                self.assert_invalid(value)

    def test_invalid_quotes_suffix_commands_and_non_token_characters_are_rejected(self):
        values = (
            None, 42, True, [], {}, '', 'x'*15, 'x'*2049,
            '"'+TOKEN+"'", "'"+TOKEN+'"', '"'+TOKEN, TOKEN+'"',
            '"\''+TOKEN+'\'"', '“'+TOKEN+'”',
            '"'+TOKEN+'";',
            KEY+'='+TOKEN+'; echo should-not-run',
            KEY+'='+TOKEN+' && other-command',
            KEY+'='+TOKEN+'\nOTHER_TOKEN=another-value',
            '$env:'+KEY+' = "'+TOKEN+'";;',
            'export OTHER_TOKEN='+TOKEN,
            'prefix '+KEY+'='+TOKEN,
            KEY+'=', KEY+'=""',
            TOKEN[:10]+' '+TOKEN[10:], TOKEN[:10]+'\t'+TOKEN[10:],
            TOKEN[:10]+'\n'+TOKEN[10:], TOKEN+'\x00', '한글'*16,
            'x'*16+'=suffix', '$(Write-Host '+TOKEN+')',
            'sk-synthetic-openai-key-1234567890',
            KEY+'=sk-proj-synthetic-openai-key-1234567890',
        )
        for value in values:
            with self.subTest(value_type=type(value).__name__, length=len(value) if isinstance(value, str) else None):
                self.assert_invalid(value)
        self.output.assert_not_called()

    def test_documented_length_boundaries_and_base64_padding_are_preserved(self):
        for value in ('A'*16, 'x'*2048, 'AbCd_0123456789-+/', 'AbCd_0123456789-+/=', 'AbCd_0123456789-+/=='):
            with self.subTest(length=len(value)):
                self.assertEqual(extension.normalize_token_input(value), value)

    def test_verification_boundary_sends_and_saves_normalized_value_only(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        (root/'ina_settings.json').write_text(json.dumps({'browser_mode': 'chrome_profile'}), encoding='utf-8')
        profile = ChromeProfile(root/'chrome.exe', root/'Chrome User Data', 'Default', 'Synthetic profile', '')
        page = Mock(url='about:blank')
        page.is_closed.return_value = False
        context = Mock(pages=[page])
        browser = Mock(contexts=[context])
        manager = Mock()
        manager.chromium.connect.return_value = browser
        with patch.object(setup, 'ExtensionBridge') as factory, patch(
                'playwright.sync_api.sync_playwright') as playwright, patch.object(
                setup, 'save_extension_token') as save, patch.object(
                setup, 'profile_from_settings', return_value=profile):
            factory.return_value.start.return_value = r'\\.\pipe\synthetic-test-endpoint'
            playwright.return_value.start.return_value = manager
            setup.verify_and_enable(profile, '$env:'+KEY+'="'+TOKEN+'";', root=root)
            factory.assert_called_once_with(profile, root=root, token=TOKEN)
            save.assert_called_once_with(profile, TOKEN, root)
            page.goto.assert_called_once_with('about:blank', wait_until='domcontentloaded', timeout=5000)
            page.close.assert_called_once()
            factory.return_value.stop.assert_called_once()
            manager.stop.assert_called_once()
        self.assertEqual(json.loads((root/'ina_settings.json').read_text())['browser_mode'], 'chrome_extension')
        self.output.assert_not_called()

    def test_invalid_verification_input_never_creates_bridge_or_reads_profile(self):
        with patch.object(setup, 'ExtensionBridge') as factory, patch(
                'playwright.sync_api.sync_playwright') as playwright, patch.object(
                setup, 'save_extension_token') as save, patch.object(setup, 'profile_from_settings') as profile:
            with self.assertRaises(ChromeProfileError) as caught:
                setup.verify_and_enable(Mock(), KEY+'="'+TOKEN+'" trailing-command')
            self.assertEqual(caught.exception.code, 'chrome_extension_token_invalid')
            factory.assert_not_called()
            playwright.assert_not_called()
            save.assert_not_called()
            profile.assert_not_called()


if __name__ == '__main__':
    unittest.main()
