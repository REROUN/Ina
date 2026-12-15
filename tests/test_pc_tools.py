"""PC tool boundaries using temporary projects and mocked OS/browser actions."""

import contextlib
import json
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from agents.pc import pc_tools


class PCToolsTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        temporary = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = temporary / "project"
        self.root.mkdir()
        self.outside = temporary / "outside.py"
        self.outside.write_text("outside data", encoding="utf-8")
        self.tools = pc_tools.PCTools({"project_root": str(self.root)})
        # The app list is shared between instances; each test starts without one.
        self.stack.enter_context(patch.multiple(pc_tools.PCTools, _apps={}, _apps_at=None))
        self.run = self.stack.enter_context(patch.object(
            pc_tools.subprocess, "run", side_effect=AssertionError("Real OS command forbidden")))
        self.popen = self.stack.enter_context(patch.object(
            pc_tools.subprocess, "Popen", side_effect=AssertionError("Real application launch forbidden")))
        self.browser = self.stack.enter_context(patch.object(
            pc_tools, "open_chrome_url", side_effect=AssertionError("Real browser launch forbidden")))
        self.dns = self.stack.enter_context(patch.object(
            pc_tools.socket, "getaddrinfo", side_effect=AssertionError("Real DNS forbidden")))
        self.stack.enter_context(patch.object(
            socket.socket, "connect", side_effect=AssertionError("Network forbidden")))

    def call(self, name, **arguments):
        return json.loads(self.tools.execute(name, json.dumps(arguments)))

    def inventory(self, rows):
        self.run.side_effect = None
        self.run.return_value = NS(stdout=json.dumps(rows))

    def public_dns(self):
        self.dns.side_effect = None
        self.dns.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        self.browser.side_effect = None
        self.browser.return_value = True

    def test_system_controls_are_lazy_and_return_verified_state(self):
        with patch.object(pc_tools, 'WindowsControls') as factory:
            factory.assert_not_called()
            backend = factory.return_value
            backend.get_volume.return_value = {'ok': True, 'level_percent': 35, 'mute': False}
            self.assertEqual(self.call('get_system_volume')['level_percent'], 35)
            backend.set_volume.return_value = {'ok': True, 'level_percent': 24.9, 'mute': False}
            result = self.call('set_system_volume', mode='change', value=-10)
            self.assertEqual(result['level_percent'], 24.9)
            backend.set_volume.assert_called_once_with(delta=-10)
            factory.assert_called_once()
            backend.set_volume.reset_mock()
            self.call('set_system_volume', mode='set', value=20.5)
            backend.set_volume.assert_called_once_with(percent=20.5)
            backend.set_volume.reset_mock()
            self.call('set_system_volume', mode='mute', value=0)
            self.call('set_system_volume', mode='unmute', value=0)
            self.assertEqual([c.kwargs for c in backend.set_volume.call_args_list], [{'mute': True}, {'mute': False}])

    def test_brightness_target_and_readback_failures_are_preserved(self):
        with patch.object(pc_tools, 'WindowsControls') as factory:
            backend = factory.return_value
            backend.get_brightness.return_value = {'ok': True, 'displays': [
                {'display_id': 'ddc:example:0', 'supported': True, 'level_percent': 50}]}
            display = self.call('get_screen_brightness')['displays'][0]
            backend.set_brightness.return_value = {'ok': False, 'displays': [
                {'display_id': display['display_id'], 'level_percent': 50, 'error': 'readback_mismatch'}]}
            result = self.call('set_screen_brightness', mode='set', value=40, display_id=display['display_id'])
            backend.set_brightness.assert_called_once_with(percent=40, display_id='ddc:example:0')
            self.assertFalse(result['ok'])
            self.assertEqual(result['displays'][0]['level_percent'], 50)

    def test_invalid_system_arguments_never_reach_windows(self):
        with patch.object(pc_tools, 'WindowsControls') as factory:
            for arguments in ({'mode': 'set', 'value': True}, {'mode': 'set', 'value': '20'},
                              {'mode': 'set', 'value': None}, {'mode': 'set', 'value': -1},
                              {'mode': 'set', 'value': 101}, {'mode': 'set', 'value': float('nan')},
                              {'mode': 'change', 'value': float('inf')}, {'mode': 'change', 'value': -101},
                              {'mode': 'set', 'value': 10**400}, {'mode': 'louder', 'value': 10},
                              {'mode': 'set'}, {'value': 10}, {'delta': -10},
                              {'mode': 'set', 'value': 10, 'command': 'anything'}):
                with self.subTest(arguments=arguments):
                    result = self.call('set_system_volume', **arguments)
                    self.assertFalse(result['ok'])
                    self.assertEqual(result['reason'], 'invalid_arguments')
            for value in ('x' * 129, 1, True, None, []):
                with self.subTest(display_id=value):
                    self.assertFalse(self.call('set_screen_brightness', mode='set', value=40, display_id=value)['ok'])
            self.assertFalse(self.call('get_system_volume', percent=40)['ok'])
            factory.assert_not_called()

    def test_empty_brightness_display_means_default_display(self):
        with patch.object(pc_tools, 'WindowsControls') as factory:
            factory.return_value.set_brightness.return_value = {'ok': True, 'displays': []}
            self.assertTrue(self.call('set_screen_brightness', mode='change', value=-10, display_id='')['ok'])
            factory.return_value.set_brightness.assert_called_once_with(delta=-10)

    def test_control_errors_preserve_unknown_outcome_for_followup_readback(self):
        with patch.object(pc_tools, 'WindowsControls') as factory:
            factory.return_value.set_volume.side_effect = pc_tools.WindowsControlError(
                'helper_timeout', outcome_unknown=True)
            result = self.call('set_system_volume', mode='change', value=-10)
            self.assertFalse(result['ok'])
            self.assertEqual(result['error_code'], 'helper_timeout')
            self.assertTrue(result['outcome_unknown'])

    def test_controls_observe_current_cancellation_and_do_not_start_when_cancelled(self):
        with patch.object(pc_tools, 'WindowsControls') as factory:
            self.tools.cancelled = lambda: True
            self.assertFalse(self.call('set_system_volume', mode='change', value=-10)['ok'])
            factory.assert_not_called()
            self.tools.cancelled = lambda: False
            factory.return_value.get_volume.return_value = {'ok': True, 'level_percent': 35, 'mute': False}
            self.assertTrue(self.call('get_system_volume')['ok'])
            callback = factory.call_args.kwargs['cancelled']
            self.assertFalse(callback())
            self.tools.cancelled = lambda: True
            self.assertTrue(callback())

    def test_app_search_keeps_query_out_of_constant_hidden_powershell_command(self):
        self.inventory([{"Name": "Visual Studio Code", "AppID": "Example.Code"}])
        result = self.call("find_apps", query="studio")
        self.assertEqual(result["apps"], [{"name": "Visual Studio Code", "app_id": "Example.Code"}])
        args, options = self.run.call_args
        self.assertEqual(args[0], [pc_tools.POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", pc_tools.APP_COMMAND])
        self.assertTrue(Path(args[0][0]).is_absolute())
        self.assertFalse(options.get("shell", False))
        self.assertIn("creationflags", options)
        self.assertEqual(options["timeout"], 10)
        self.call("find_apps", query="'; Start-Process malicious; '")
        self.run.assert_called_once()
        self.popen.assert_not_called()

    def test_launch_requires_exact_installed_id_and_uses_argument_list(self):
        self.inventory({"Name": "메모장", "AppID": "Vendor.Notepad!App"})
        self.popen.side_effect = None
        result = self.call("launch_app", app_id="Vendor.Notepad!App")
        self.assertTrue(result["ok"])
        self.assertEqual(self.popen.call_args.args[0], [pc_tools.EXPLORER, "shell:AppsFolder\\Vendor.Notepad!App"])
        self.assertFalse(self.popen.call_args.kwargs.get("shell", False))
        self.popen.reset_mock()
        result = self.call("launch_app", app_id="Vendor.Notepad!App & calc.exe")
        self.assertFalse(result["ok"])
        self.popen.assert_not_called()

    def test_chrome_opens_in_the_configured_profile_not_the_chooser(self):
        self.inventory({"Name": "Google Chrome", "AppID": "Chrome"})
        with patch.object(pc_tools, "open_chrome", return_value=True) as opened:
            self.assertTrue(self.call("launch_app", app_id="Chrome")["ok"])
            self.assertIs(opened.call_args.args[0], self.tools.settings)
            # Another profile only when it is named, and only for that call.
            self.assertTrue(self.call("launch_app", app_id="Chrome", chrome_profile="Admin Rovoroad")["ok"])
            self.assertEqual(opened.call_args.args[0]["browser_profile_name"], "Admin Rovoroad")
            self.assertIsNone(opened.call_args.args[0]["browser_profile_directory"])
            self.assertTrue(self.call("launch_app", app_id="Chrome", chrome_profile="")["ok"])
            self.assertIs(opened.call_args.args[0], self.tools.settings)
            self.assertFalse(self.call("launch_app", app_id="Chrome", chrome_profile="Profile 3")["ok"])
        self.popen.assert_not_called()

    def test_website_in_a_named_profile_does_not_use_inas_own_tabs(self):
        self.tools.browser_open = Mock(return_value=True)
        with (patch.object(pc_tools, "open_chrome_url", return_value=True) as opened,
              patch.object(pc_tools.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))])):
            self.assertTrue(self.call("open_website", url="https://example.com/", chrome_profile="Admin Rovoroad")["ok"])
            self.assertEqual(opened.call_args.args[0]["browser_profile_name"], "Admin Rovoroad")
            self.tools.browser_open.assert_not_called()
            self.assertTrue(self.call("open_website", url="https://example.com/")["ok"])
            opened.assert_called_once()
        self.tools.browser_open.assert_called_once_with("https://example.com/")

    def test_app_search_normalizes_unicode_spacing_and_punctuation_without_changing_ids(self):
        self.inventory([{'Name': 'Foo–Studio', 'AppID': 'Vendor.FooStudio!Main'},
                        {'Name': '메모 편집기', 'AppID': 'Vendor.Note!App'},
                        {'Name': 'Café Viewer', 'AppID': 'Vendor.Cafe!App'}])
        for query, expected in (('ＦＯＯ　ＳＴＵＤＩＯ', 'Vendor.FooStudio!Main'),
                                ('foo_studio', 'Vendor.FooStudio!Main'),
                                ('메모편집기', 'Vendor.Note!App'),
                                ('cafe\u0301-viewer', 'Vendor.Cafe!App')):
            with self.subTest(query=query):
                result = self.call('find_apps', query=query)
                self.assertEqual([row['app_id'] for row in result['apps']], [expected])
        self.run.assert_called_once()
        self.popen.assert_not_called()

    def test_app_search_uses_observed_id_for_localized_app_without_inventing_aliases(self):
        self.inventory([{'Name': '계산기', 'AppID': 'Vendor.Calculator_ABC!App'}])
        result = self.call('find_apps', query='calculator')
        self.assertEqual(result['apps'], [{'name': '계산기', 'app_id': 'Vendor.Calculator_ABC!App'}])
        result = self.call('find_apps', query='vendor calculator abc app')
        self.assertEqual(len(result['apps']), 1)
        self.assertEqual(self.call('find_apps', query='unknown localized nickname')['apps'], [])
        # Normalized search input is never accepted as a substitute launch ID.
        self.assertFalse(self.call('launch_app', app_id='vendorcalculatorabcapp')['ok'])
        self.popen.assert_not_called()

    def test_app_search_ranks_display_names_then_id_matches_and_all_query_tokens(self):
        self.inventory([{'Name': 'Unrelated Display', 'AppID': 'studio'},
                        {'Name': 'Studio Editor', 'AppID': 'app.prefix'},
                        {'Name': 'Audio Studio', 'AppID': 'app.contains'},
                        {'Name': 'Studio', 'AppID': 'app.exact'},
                        {'Name': 'Photo Professional Editor', 'AppID': 'app.tokens'},
                        {'Name': 'Other', 'AppID': 'Vendor.Editor.Photo!App'}])
        result = self.call('find_apps', query='studio')
        self.assertEqual([row['app_id'] for row in result['apps']],
                         ['app.exact', 'app.prefix', 'app.contains', 'studio'])
        result = self.call('find_apps', query='editor photo')
        self.assertEqual([row['app_id'] for row in result['apps']], ['app.tokens', 'Vendor.Editor.Photo!App'])

    def test_app_search_ranks_before_bounding_and_does_not_expand_punctuation_to_inventory(self):
        rows = [{'Name': f'Tool {index:03}', 'AppID': f'app.{index}'} for index in range(70)]
        rows.append({'Name': 'Tool', 'AppID': 'Exact.Tool'})
        self.inventory(rows)
        result = self.call('find_apps', query='tool')
        self.assertEqual(len(result['apps']), 40)
        self.assertEqual(result['apps'][0]['app_id'], 'Exact.Tool')
        self.assertTrue(result['truncated'])
        self.assertEqual(self.call('find_apps', query=' !_- ')['apps'], [])
        self.assertEqual(len(self.call('find_apps', query='')['apps']), 40)

    def test_app_results_bounded_and_stale_inventory_refreshed_before_launch(self):
        self.inventory([{"Name": f"App {index:03}", "AppID": f"app.{index}"} for index in range(70)])
        result = self.call("find_apps", query="")
        self.assertEqual(len(result["apps"]), 40)
        self.assertTrue(result["truncated"])
        pc_tools.PCTools._apps_at = -1000
        self.inventory([])
        self.assertFalse(self.call("launch_app", app_id="app.1")["ok"])
        self.assertEqual(self.run.call_count, 2)
        self.popen.assert_not_called()

    def test_app_list_is_shared_and_read_again_only_when_a_name_is_missing(self):
        self.inventory([{"Name": "메모장", "AppID": "notepad"}])
        self.call("find_apps", query="메모장")
        pc_tools.PCTools._apps_at -= 60
        self.tools = pc_tools.PCTools({"project_root": str(self.root)})
        self.assertEqual(len(self.call("find_apps", query="메모장")["apps"]), 1)
        self.run.assert_called_once()
        self.inventory([{"Name": "새 앱", "AppID": "new"}])
        self.assertEqual(self.call("find_apps", query="새 앱")["apps"][0]["app_id"], "new")
        self.assertEqual(self.run.call_count, 2)
        refused = self.call("launch_app", app_id="unknown")
        self.assertEqual((refused["reason"], refused["action_executed"]), ("invalid_arguments", False))

    def test_unknown_website_name_can_be_corrected(self):
        self.dns.side_effect = socket.gaierror()
        self.assertEqual(self.call("open_website", url="https://no-such-name.example.com")["reason"], "invalid_arguments")
        self.browser.assert_not_called()

    def test_public_website_is_opened_in_browser_after_public_dns_check(self):
        self.public_dns()
        result = self.call("open_website", url="https://example.com/music?q=hello%20world")
        self.assertTrue(result["ok"])
        self.dns.assert_called_once_with("example.com", 443, type=socket.SOCK_STREAM)
        self.browser.assert_called_once_with(self.tools.settings, "https://example.com/music?q=hello%20world")

    def test_unsafe_url_forms_never_open_browser_or_resolve_dns(self):
        urls = ["file:///C:/Windows/System32", "javascript:alert(1)", "https://user:pass@example.com",
                "https://@example.com", "http://localhost", "http://thing.localhost",
                "http://home.local", "http://intranet", "http://127.0.0.1", "http://10.0.0.1",
                "http://192.168.1.10", "http://169.254.169.254", "http://[::1]", "http://[fc00::1]",
                "https://example.com\n", "https://example.com\\@127.0.0.1", "http://2130706433",
                "http://0x7f000001", "https://example.com:invalid", "https://%6cocalhost"]
        for url in urls:
            with self.subTest(url=url):
                self.assertFalse(self.call("open_website", url=url)["ok"])
        self.browser.assert_not_called()
        self.dns.assert_not_called()

    def test_public_looking_hostname_resolving_to_private_address_is_blocked(self):
        self.public_dns()
        self.dns.return_value.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)))
        self.assertFalse(self.call("open_website", url="https://example.com")["ok"])
        self.browser.assert_not_called()

    def test_cancel_after_validation_prevents_browser_action(self):
        stopped = {"value": False}
        self.tools.cancelled = lambda: stopped["value"]
        def resolve(*args, **kwargs):
            stopped["value"] = True
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        self.dns.side_effect = resolve
        self.assertFalse(self.call("open_website", url="https://example.com")["ok"])
        self.browser.assert_not_called()

    def test_browser_search_defaults_to_naver_results_without_claiming_page_contents(self):
        self.public_dns()
        result = self.call("search_web_in_browser", query="  제주 항공권  ")
        self.assertTrue(result["ok"])
        self.assertEqual(result["engine"], "naver")
        self.assertEqual(result["query"], "제주 항공권")
        self.assertEqual(result["status"], "browser_open_requested")
        self.assertFalse(result["content_read"])
        self.assertNotIn("results", result)
        self.assertNotIn("content", result)
        parsed = urlsplit(result["url"])
        self.assertEqual((parsed.scheme, parsed.netloc, parsed.path),
                         ("https", "search.naver.com", "/search.naver"))
        self.assertEqual(parse_qs(parsed.query), {"query": ["제주 항공권"]})
        self.browser.assert_called_once_with(self.tools.settings, result["url"])
        self.dns.assert_called_once_with("search.naver.com", 443, type=socket.SOCK_STREAM)

    def test_each_engine_uses_fixed_results_endpoint_and_encodes_query_as_data(self):
        self.public_dns()
        query = "서울 항공권 ✈️ C++ &engine=evil #fragment? = + 100% http://127.0.0.1"
        endpoints = {
            "naver": ("search.naver.com", "/search.naver", "query"),
            "google": ("www.google.com", "/search", "q"),
            "bing": ("www.bing.com", "/search", "q"),
            "youtube": ("www.youtube.com", "/results", "search_query"),
        }
        for engine, (host, path, parameter) in endpoints.items():
            with self.subTest(engine=engine):
                self.browser.reset_mock()
                result = self.call("search_web_in_browser", query=query, engine=engine)
                self.assertTrue(result["ok"])
                parsed = urlsplit(result["url"])
                self.assertEqual((parsed.scheme, parsed.netloc, parsed.path), ("https", host, path))
                self.assertEqual(parse_qs(parsed.query), {parameter: [query]})
                self.assertEqual(parsed.fragment, "")
                self.assertTrue(result["url"].isascii())
                self.browser.assert_called_once_with(self.tools.settings, result["url"])
        self.run.assert_not_called()
        self.popen.assert_not_called()

    def test_invalid_search_arguments_never_resolve_or_open_anything(self):
        arguments = [
            {}, {"query": ""}, {"query": "   "}, {"query": None}, {"query": 3},
            {"query": True}, {"query": ["서울"]}, {"query": "a" * 301},
            {"query": "서울\n날씨"}, {"query": "\t서울"}, {"query": "a\x7f"},
            {"query": "서울", "engine": None}, {"query": "서울", "engine": []},
            {"query": "서울", "engine": "https://evil.example/search"},
            {"query": "서울", "engine": "unsupported"},
            {"query": "서울", "url": "http://127.0.0.1"},
        ]
        for values in arguments:
            with self.subTest(values=values):
                self.assertFalse(self.call("search_web_in_browser", **values)["ok"])
        self.dns.assert_not_called()
        self.browser.assert_not_called()

    def test_maximum_unicode_query_still_fits_existing_website_url_limit(self):
        self.public_dns()
        query = "😀" * 300
        result = self.call("search_web_in_browser", query=query, engine="google")
        self.assertTrue(result["ok"])
        self.assertLessEqual(len(result["url"]), 4096)
        self.assertEqual(parse_qs(urlsplit(result["url"]).query), {"q": [query]})

    def test_browser_search_preserves_public_dns_protection(self):
        self.public_dns()
        self.dns.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        result = self.call("search_web_in_browser", query="서울", engine="naver")
        self.assertFalse(result["ok"])
        self.browser.assert_not_called()

    def test_browser_search_reports_launch_failure_without_success_status(self):
        self.public_dns()
        self.browser.return_value = False
        result = self.call("search_web_in_browser", query="서울", engine="bing")
        self.assertFalse(result["ok"])
        self.assertNotIn("status", result)
        self.assertIn("could not open", result["error"])

    def test_browser_search_cancelled_before_or_after_dns_never_launches(self):
        self.tools.cancelled = lambda: True
        self.assertFalse(self.call("search_web_in_browser", query="서울")["ok"])
        self.dns.assert_not_called()
        self.public_dns()
        stopped = {"value": False}
        self.tools.cancelled = lambda: stopped["value"]

        def resolve(*args, **kwargs):
            stopped["value"] = True
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        self.dns.side_effect = resolve
        self.assertFalse(self.call("search_web_in_browser", query="서울")["ok"])
        self.browser.assert_not_called()

    def test_directory_listing_is_nonrecursive_bounded_and_excludes_protected_files(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "inner.py").write_text("pass", encoding="utf-8")
        for name in (".env", ".env.example", "credentials.json", "tokens.txt", "private_key.pem", "picture.png"):
            (self.root / name).write_text("hidden", encoding="utf-8")
        (self.root / ".git").mkdir()
        for index in range(85):
            (self.root / f"code_{index:03}.py").write_text("pass", encoding="utf-8")
        result = self.call("list_project_files")
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["entries"]), 80)
        self.assertTrue(result["truncated"])
        self.assertTrue(result["untrusted_data"])
        self.assertEqual(result["entries"][0], {"name": "src", "path": "src", "kind": "directory"})
        self.assertTrue(all(entry["name"] == "src" or entry["name"].startswith("code_") for entry in result["entries"]))

    def test_utf8_source_read_is_bounded_without_broken_unicode(self):
        (self.root / "large.py").write_text("x" + "한" * 10000, encoding="utf-8")
        result = self.call("read_project_file", path="large.py")
        self.assertTrue(result["ok"])
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["content"].encode("utf-8")), 24 * 1024)
        self.assertEqual(result["content"], "x" + "한" * 8191)
        self.assertTrue(result["untrusted_data"])

    def test_traversal_absolute_and_protected_paths_never_reveal_content(self):
        for name in (".env", ".env.local", "credentials.json", "refresh_token.txt", "id_rsa", "key.pem"):
            (self.root / name).write_text("sensitive fixture", encoding="utf-8")
        paths = ["../outside.py", str(self.outside), ".env", ".env.local", "credentials.json",
                 "refresh_token.txt", "id_rsa", "key.pem", ".git/config", ".aws/config", "a.py:stream"]
        for path in paths:
            with self.subTest(path=path):
                result = self.call("read_project_file", path=path)
                self.assertFalse(result["ok"])
                self.assertNotIn("content", result)

    def test_resolved_symlink_target_cannot_escape_root_or_alias_a_secret(self):
        alias = self.root / "alias.py"
        alias.write_text("not used", encoding="utf-8")
        secret = self.root / ".env"
        secret.write_text("sensitive fixture", encoding="utf-8")
        original_resolve = Path.resolve
        for target in (self.outside, secret):
            def resolved(path, *args, **kwargs):
                return target if path == alias else original_resolve(path, *args, **kwargs)
            with self.subTest(target=target), patch.object(Path, "resolve", resolved):
                self.assertFalse(self.call("read_project_file", path="alias.py")["ok"])
                self.assertEqual(self.call("list_project_files")["entries"], [])

    def test_embedded_credentials_binary_and_non_utf8_files_are_not_returned(self):
        samples = [b"api_key = 'sk-proj-" + b"A" * 35 + b"'", b"-----BEGIN PRIVATE KEY-----",
                   b'{"password": "test-password-value"}', b"hello\x00world", b"\xff\xfe"]
        for sample in samples:
            with self.subTest(sample=sample):
                (self.root / "config.py").write_bytes(sample)
                result = self.call("read_project_file", path="config.py")
                self.assertFalse(result["ok"])
                self.assertNotIn("content", result)

    def test_malformed_arguments_unknown_tools_and_cancelled_calls_have_no_side_effect(self):
        for name, arguments in (("find_apps", "[]"), ("find_apps", "{"), ("find_apps", "{}"),
                                ("find_apps", '{"query": 1}'), ("launch_app", '{"app_id":"x","shell":true}'),
                                ("shell", '{"command":"anything"}')):
            with self.subTest(name=name, arguments=arguments):
                self.assertFalse(json.loads(self.tools.execute(name, arguments))["ok"])
        self.tools.cancelled = lambda: True
        self.assertFalse(self.call("find_apps", query="app")["ok"])
        self.run.assert_not_called()
        self.popen.assert_not_called()
        self.browser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
