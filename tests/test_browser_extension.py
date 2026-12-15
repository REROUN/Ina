"""Synthetic credentials and mocked relay processes; no real token or browser."""

import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from agents.web import browser_extension as extension
from agents.web.chrome_profile import ChromeProfile, ChromeProfileError


TOKEN = 'synthetic-not-a-real-token-123456789'
ENDPOINT = r'\\.\pipe\pw-1234abcd-browser-browser@abc123'


class FakeProcess:
    def __init__(self, response=None, on_flush=None):
        class Input(io.StringIO):
            def flush(self):
                if on_flush:
                    on_flush()
                return super().flush()

        self.stdin = Input()
        self.stdout = io.StringIO(response if response is not None else json.dumps({
            'ready': True, 'endpoint': ENDPOINT})+'\n')
        self.poll = Mock(return_value=None)
        self.wait = Mock(return_value=0)
        self.kill = Mock()


class BrowserExtensionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        self.profile = ChromeProfile(self.root/'chrome.exe', self.root/'Chrome User Data',
                                     'Default', 'Synthetic profile', '')
        self.path = self.root/'runtime'/'browser-extension'/'credentials.dat'
        self.vault = {}

        def protect(data, entropy, *, decrypt=False):
            if decrypt:
                original, expected = self.vault[data]
                self.assertEqual(entropy, expected)
                return original
            protected = b'fake-cipher:'+hashlib.sha256(entropy+data).digest()
            self.vault[protected] = (data, entropy)
            return protected

        self.dpapi = self.enterContext(patch.object(extension, '_dpapi', side_effect=protect))
        self.installed = self.enterContext(patch.object(extension, 'extension_installed', return_value=True))
        self.sdk = self.enterContext(patch.object(extension, '_sdk_paths',
            return_value=(self.root/'node.exe', self.root/'playwright-package')))
        self.enterContext(patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')))
        self.spawns = []
        self.process = FakeProcess()

        def spawn(arguments, **kwargs):
            self.spawns.append((list(arguments), {**kwargs, 'env': dict(kwargs['env'])}))
            return self.process

        self.popen = self.enterContext(patch.object(extension.subprocess, 'Popen', side_effect=spawn))

    def assert_code(self, code, callback):
        with self.assertRaises(ChromeProfileError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)
        self.assertNotIn(TOKEN, str(caught.exception))

    def bridge(self, **kwargs):
        bridge = extension.ExtensionBridge(self.profile, self.root, **kwargs)
        self.addCleanup(bridge.stop)
        return bridge

    def test_encrypted_token_roundtrip_is_bound_to_profile(self):
        extension.save_extension_token(self.profile, TOKEN, self.root)
        stored = self.path.read_bytes()
        self.assertNotIn(TOKEN.encode(), stored)
        self.assertNotIn(str(self.profile.profile_path).encode(), stored)
        self.assertEqual(extension.load_extension_token(self.profile, self.root), TOKEN)
        other = ChromeProfile(self.profile.executable, self.profile.user_data_dir, 'Profile 2', 'Other profile', '')
        before = self.dpapi.call_count
        self.assert_code('chrome_extension_profile_mismatch', lambda: extension.load_extension_token(other, self.root))
        self.assertEqual(self.dpapi.call_count, before)
        self.assertEqual(self.path.read_bytes(), stored)
        self.popen.assert_not_called()

    def test_missing_setup_or_extension_does_not_start_a_process(self):
        self.assert_code('chrome_extension_setup_required', lambda: self.bridge().start())
        self.installed.return_value = False
        self.assert_code('chrome_extension_not_installed', lambda: self.bridge(token=TOKEN).start())
        self.dpapi.assert_not_called()
        self.popen.assert_not_called()

    def test_invalid_tokens_never_replace_existing_credentials(self):
        extension.save_extension_token(self.profile, TOKEN, self.root)
        stored = self.path.read_bytes()
        for token in (None, 42, '', 'short', 'x'*2049, 'abc defghijklmnopqrstuvwxyz',
                      'abcdefghijk\nlmnopqrstuvwxyz', '한글'*16):
            with self.subTest(token_type=type(token).__name__):
                self.assert_code('chrome_extension_token_invalid',
                                 lambda: extension.save_extension_token(self.profile, token, self.root))
                self.assertEqual(self.path.read_bytes(), stored)
        self.assertEqual(list(self.path.parent.glob('.credentials-*')), [])

    def test_atomic_replace_failure_preserves_previous_token_and_cleans_temporary_file(self):
        extension.save_extension_token(self.profile, TOKEN, self.root)
        stored = self.path.read_bytes()
        with patch.object(extension.os, 'replace', side_effect=OSError('synthetic write failure')):
            self.assert_code('chrome_extension_token_save_failed', lambda: extension.save_extension_token(
                self.profile, 'second-synthetic-token-123456789', self.root))
        self.assertEqual(self.path.read_bytes(), stored)
        self.assertEqual(list(self.path.parent.glob('.credentials-*')), [])
        self.assertEqual(extension.load_extension_token(self.profile, self.root), TOKEN)

    def test_malformed_or_oversized_credentials_fail_closed_without_decryption(self):
        self.path.parent.mkdir(parents=True)
        for data in (b'[]', b'null', b'"text"', b'{broken', b'x'*32769):
            with self.subTest(size=len(data)):
                self.path.write_bytes(data)
                self.assert_code('chrome_extension_credentials_invalid',
                                 lambda: extension.load_extension_token(self.profile, self.root))
        self.dpapi.assert_not_called()
        self.popen.assert_not_called()

    def test_valid_bridge_uses_secret_only_in_restricted_child_environment(self):
        bridge = self.bridge(token=TOKEN, background=True)
        with patch.dict(extension.os.environ, {'SYSTEMROOT': r'C:\Windows',
                'OPENAI_API_KEY': 'synthetic-other-secret', 'DEBUG': 'pw:*', 'PWDEBUG': '1'}, clear=True):
            endpoint = bridge.start()
        self.assertEqual(endpoint, ENDPOINT)
        arguments, options = self.spawns[0]
        self.assertNotIn(TOKEN, repr(arguments))
        self.assertEqual(len(arguments), 2)
        self.assertEqual(options['env']['PLAYWRIGHT_MCP_EXTENSION_TOKEN'], TOKEN)
        self.assertNotIn('OPENAI_API_KEY', options['env'])
        self.assertNotIn('DEBUG', options['env'])
        self.assertNotIn('PWDEBUG', options['env'])
        self.assertIs(options['shell'], False)
        self.assertEqual(options['stderr'], subprocess.DEVNULL)
        config = json.loads(self.process.stdin.getvalue())
        self.assertEqual(config['profileDirectory'], 'Default')
        self.assertEqual(config['userDataDir'], str(self.profile.user_data_dir))
        self.assertTrue(config['background'])
        self.assertNotIn(TOKEN, json.dumps(config))
        self.assertNotIn('PLAYWRIGHT_MCP_EXTENSION_TOKEN', self.popen.call_args.kwargs['env'])
        bridge.stop()
        bridge.stop()
        self.process.wait.assert_called_once()
        self.process.kill.assert_not_called()
        self.assertTrue(self.process.stdin.closed and self.process.stdout.closed)
        self.assertIsNone(bridge._process)
        self.assertIsNone(bridge._reader)

    def test_stored_token_is_loaded_without_exposing_it_in_process_arguments(self):
        extension.save_extension_token(self.profile, TOKEN, self.root)
        self.assertEqual(self.bridge().start(), ENDPOINT)
        self.assertEqual(self.spawns[0][1]['env']['PLAYWRIGHT_MCP_EXTENSION_TOKEN'], TOKEN)
        self.assertNotIn(TOKEN, repr(self.spawns[0][0]))

    def test_precancelled_bridge_does_not_read_credentials_or_spawn(self):
        self.assert_code('cancelled', lambda: self.bridge(token=TOKEN).start(cancelled=lambda: True))
        self.installed.assert_not_called()
        self.dpapi.assert_not_called()
        self.sdk.assert_not_called()
        self.popen.assert_not_called()

    def test_cancellation_after_spawn_kills_unresponsive_child_and_closes_streams(self):
        stopped = threading.Event()
        self.process = FakeProcess(on_flush=stopped.set)
        self.process.wait.side_effect = [subprocess.TimeoutExpired('synthetic child', 1), 0]
        bridge = self.bridge(token=TOKEN)
        self.assert_code('cancelled', lambda: bridge.start(cancelled=stopped.is_set))
        self.process.kill.assert_called_once()
        self.assertEqual(self.process.wait.call_count, 2)
        self.assertTrue(self.process.stdin.closed and self.process.stdout.closed)
        self.assertIsNone(bridge._process)
        self.assertIsNone(bridge._reader)

    def test_timeout_stops_child_and_restart_cannot_reuse_stale_ready_endpoint(self):
        extension.save_extension_token(self.profile, TOKEN, self.root)
        bridge = self.bridge()
        first = self.process
        self.assert_code('chrome_extension_connection_failed', lambda: bridge.start(timeout=0))
        self.assertTrue(first.stdin.closed and first.stdout.closed)
        new_endpoint = r'\\.\pipe\pw-8765abcd-browser-browser@def456'
        self.process = FakeProcess(json.dumps({'ready': True, 'endpoint': new_endpoint})+'\n')
        self.assertEqual(bridge.start(), new_endpoint)
        self.assertEqual(self.popen.call_count, 2)

    def test_invalid_child_output_never_returns_remote_endpoint_or_leaks_payload(self):
        for message in ('not JSON '+TOKEN, json.dumps({'ready': True, 'endpoint': 'ws://evil.example/'+TOKEN}),
                        json.dumps({'ready': True, 'endpoint': r'\\evil\pipe\pw-1234abcd-browser-x'}),
                        json.dumps({'ready': False, 'error': TOKEN}), '[]', 'null', 'x'*8193):
            with self.subTest(size=len(message)):
                self.process = FakeProcess(message+'\n')
                bridge = self.bridge(token=TOKEN)
                self.assert_code('chrome_extension_connection_failed', bridge.start)
                self.assertTrue(self.process.stdin.closed and self.process.stdout.closed)
                self.assertIsNone(bridge._process)

    def test_spawn_failure_returns_only_fixed_error_code(self):
        self.popen.side_effect = OSError('command contained '+TOKEN)
        self.assert_code('chrome_extension_connection_failed', self.bridge(token=TOKEN).start)


if __name__ == '__main__':
    unittest.main()
