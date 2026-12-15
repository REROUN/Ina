"""New-tab lifecycle contracts with fake pages; no browser, profiles, or API."""

from copy import deepcopy
import json
import socket
import threading
import unittest
from unittest.mock import Mock, patch

from agents.web.browser_runtime import BrowserRuntime, BrowserRuntimeError
from agents.web.browser_tools import BrowserTools
from tests.test_browser_runtime import FakeContext, FakePage


class BrowserNewTabRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('socket.getaddrinfo', return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443))]))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('No network')))
        self.context = FakeContext()
        self.initial = self.context.pages[0]
        self.initial.bring_to_front = Mock()
        self.personal = FakePage(self.context)
        self.personal.url = 'https://example.com/personal-tab'
        self.personal.close = Mock(side_effect=AssertionError('Personal tab must stay open'))
        self.personal.title = Mock(side_effect=AssertionError('Personal tab must not be read'))
        self.personal.goto = Mock(side_effect=AssertionError('Personal tab must not navigate'))
        self.personal.on = Mock(side_effect=AssertionError('Personal tab must not be owned'))
        self.context.pages.append(self.personal)
        self.created = []

        def new_page():
            page = FakeContext.new_page(self.context)
            page.bring_to_front = Mock()
            self.created.append(page)
            return page

        self.context.new_page = Mock(side_effect=new_page)
        self.context.close = Mock(side_effect=AssertionError('Shared context must stay open'))
        self.context.route = Mock(side_effect=AssertionError('No shared routing'))
        self.context.set_default_timeout = Mock(side_effect=AssertionError('No shared defaults'))
        self.browser = Mock(contexts=[self.context])
        self.browser.is_connected.return_value = True
        self.manager = Mock()
        self.manager.chromium.connect.return_value = self.browser
        self.factory = self.enterContext(patch('playwright.sync_api.sync_playwright'))
        self.factory.return_value.start.return_value = self.manager
        self.profile = object()
        self.profile_lookup = self.enterContext(patch('agents.web.browser_runtime.profile_from_settings',
                                                     return_value=self.profile))
        self.bridge_factory = self.enterContext(patch('agents.web.browser_runtime.ExtensionBridge'))
        self.bridge = self.bridge_factory.return_value
        self.bridge.start.return_value = 'synthetic-extension-endpoint'
        self.runtime = BrowserRuntime({'browser_mode': 'chrome_extension'})
        self.addCleanup(self.runtime.close)

    def assert_code(self, expected, callback):
        with self.assertRaises(BrowserRuntimeError) as caught:
            callback()
        self.assertEqual(caught.exception.code, expected)

    def assert_personal_untouched(self):
        self.assertFalse(self.personal.closed)
        self.assertEqual(self.personal.observations, 0)
        for method in ('close', 'title', 'goto', 'on'):
            getattr(self.personal, method).assert_not_called()

    def test_fresh_extension_reuses_relay_blank_and_closes_only_owned_page(self):
        result = self.runtime.new_tab()
        self.assertTrue(result['ok'])
        self.assertEqual(result['status'], 'tab_opened')
        self.assertEqual(result['url'], 'about:blank')
        self.assertTrue(result['page_id'])
        self.assertTrue(result['snapshot_id'])
        self.assertIn('controls', result)
        self.context.new_page.assert_not_called()
        self.initial.bring_to_front.assert_called_once_with()
        self.assertEqual(self.runtime._owned_pages, {self.initial})
        self.assert_personal_untouched()
        self.assertTrue(self.runtime.close())
        self.assertTrue(self.initial.closed)
        self.assert_personal_untouched()
        self.browser.close.assert_not_called()
        self.context.close.assert_not_called()
        self.bridge.stop.assert_called_once_with()

    def test_all_explicit_blank_forms_create_distinct_tabs_after_first_connect(self):
        first = self.runtime.new_tab()
        identifiers = {first['page_id']}
        for value in (None, '', 'about:blank'):
            with self.subTest(value=value):
                result = self.runtime.new_tab(value)
                self.assertEqual(result['status'], 'tab_opened')
                self.assertEqual(result['url'], 'about:blank')
                self.assertNotIn(result['page_id'], identifiers)
                identifiers.add(result['page_id'])
        self.assertEqual(self.context.new_page.call_count, 3)
        self.assertEqual(len(self.runtime._owned_pages), 4)
        self.assertFalse(self.initial.closed)
        self.assertTrue(all(not page.closed for page in self.created))
        self.assert_personal_untouched()
        self.bridge.start.assert_called_once()

    def test_public_url_opens_in_new_tab_preserving_previous_page_and_identity(self):
        previous = self.runtime.navigate('https://example.com/old')
        old_observations = self.initial.observations
        result = self.runtime.new_tab('https://example.com/search?q=ina')
        self.assertEqual(result['status'], 'tab_opened')
        self.assertEqual(result['url'], 'https://example.com/search?q=ina')
        self.assertNotEqual(result['page_id'], previous['page_id'])
        self.assertEqual(self.initial.url, 'https://example.com/old')
        self.assertEqual(self.initial.observations, old_observations)
        self.assertFalse(self.initial.closed)
        self.assertEqual(self.runtime._page_ids[self.initial], previous['page_id'])
        self.created[-1].bring_to_front.assert_called_once_with()
        self.assert_personal_untouched()

    def test_invalid_private_and_commit_destinations_never_connect_or_create(self):
        cases = [(False, 'invalid_request'), (7, 'invalid_request'),
                 ({'url': 'https://example.com/'}, 'invalid_request'),
                 ('file:///C:/private.txt', 'denied'), ('javascript:alert(1)', 'denied'),
                 ('http://127.0.0.1/', 'denied'), ('http://192.168.1.1/', 'denied'),
                 ('https://user:password@example.com/', 'denied'),
                 ('https://example.com/checkout', 'manual_required'),
                 ('https://example.com/?action=delete', 'manual_required')]
        for value, code in cases:
            with self.subTest(value=value):
                self.assert_code(code, lambda: self.runtime.new_tab(value))
        self.factory.assert_not_called()
        self.profile_lookup.assert_not_called()
        self.bridge_factory.assert_not_called()
        self.context.new_page.assert_not_called()
        self.assert_personal_untouched()

    def test_denied_destination_preserves_connected_task_and_snapshot(self):
        previous = self.runtime.new_tab()
        self.assert_code('manual_required', lambda: self.runtime.new_tab('https://example.com/purchase'))
        self.context.new_page.assert_not_called()
        self.assertIs(self.runtime._page, self.initial)
        self.assertEqual(self.runtime._last_snapshot['snapshot_id'], previous['snapshot_id'])
        self.assertFalse(self.initial.closed)

    def test_cancel_before_request_never_connects(self):
        self.assert_code('cancelled', lambda: self.runtime.new_tab(cancelled=lambda: True))
        self.factory.assert_not_called()
        self.bridge_factory.assert_not_called()
        self.context.new_page.assert_not_called()

    def test_cancel_after_creation_closes_new_only_and_restores_previous(self):
        previous = self.runtime.navigate('https://example.com/old')
        cancelled = threading.Event()
        make_page = self.context.new_page.side_effect

        def create_then_cancel():
            page = make_page()
            page.bring_to_front.side_effect = cancelled.set
            return page

        self.context.new_page.side_effect = create_then_cancel
        self.assert_code('cancelled', lambda: self.runtime.new_tab(cancelled=cancelled.is_set))
        # A queued observation is also a worker barrier for cancellation cleanup.
        current = self.runtime.snapshot()
        self.assertEqual(current['page_id'], previous['page_id'])
        self.assertEqual(current['url'], previous['url'])
        self.assertTrue(self.created[-1].closed)
        self.assertFalse(self.initial.closed)
        self.assertEqual(self.runtime._owned_pages, {self.initial})
        self.initial.bring_to_front.assert_called_once_with()
        self.assertNotEqual(current['snapshot_id'], previous['snapshot_id'])
        self.assert_personal_untouched()

    def test_failed_navigation_rolls_back_new_page_without_replaying_previous(self):
        previous = self.runtime.navigate('https://example.com/old')
        make_page = self.context.new_page.side_effect

        def create_broken_page():
            page = make_page()
            page.goto = Mock(side_effect=RuntimeError('Synthetic navigation failure'))
            return page

        self.context.new_page.side_effect = create_broken_page
        self.assert_code('browser_error', lambda: self.runtime.new_tab('https://example.com/new'))
        current = self.runtime.snapshot()
        self.assertEqual(current['page_id'], previous['page_id'])
        self.assertEqual(current['url'], 'https://example.com/old')
        self.assertTrue(self.created[-1].closed)
        self.assertFalse(self.initial.closed)
        self.assertEqual(self.runtime._owned_pages, {self.initial})
        self.assert_personal_untouched()

    def fill_tabs(self, playing):
        """24 Ina tabs; `playing` says which of them (by number) play something."""
        def read(page):
            def evaluate(script, options, timeout=None):
                number = ([self.initial] + self.created).index(page)
                return {'media_levels': [{'paused': not playing(number)}]}
            return evaluate

        for _ in range(24):
            current = self.runtime.new_tab()
        for page in [self.initial] + self.created:
            frame = Mock()
            frame.locator.return_value.evaluate.side_effect = read(page)
            page.idle_frames = [frame]
        return current

    def test_a_new_job_replaces_the_oldest_silent_tab_at_the_limit(self):
        self.fill_tabs(playing=lambda number: number == 0)
        for page in [self.initial] + self.created:
            page.frames = page.idle_frames
        self.assertEqual(self.runtime.new_tab()['status'], 'tab_opened')
        self.assertFalse(self.initial.closed)                   # the music goes on
        self.assertEqual([page.closed for page in self.created[:3]], [True, False, False])
        self.assertEqual(len(self.runtime._owned_pages), 24)
        self.assert_personal_untouched()

    def test_tab_limit_counts_only_owned_tabs_and_retains_current_page(self):
        current = self.fill_tabs(playing=lambda number: True)
        for page in [self.initial] + self.created[:-1]:
            page.frames = page.idle_frames
        self.assertEqual(len(self.runtime._owned_pages), 24)
        self.assertEqual(self.context.new_page.call_count, 23)
        self.assert_code('tab_limit', lambda: self.runtime.new_tab())
        self.assertEqual(self.context.new_page.call_count, 23)
        self.assertEqual(self.runtime.snapshot()['page_id'], current['page_id'])
        self.assert_personal_untouched()


class BrowserNewTabToolTests(unittest.TestCase):
    def setUp(self):
        self.runtime, self.client = Mock(), Mock()
        self.browser = BrowserTools(self.client, {}, runtime=self.runtime, gate=Mock())
        self.result = dict(ok=True, status='tab_opened', page_id='new-task-tab',
                           snapshot_id='new-snapshot', url='about:blank', title='', text='', controls=[])
        self.runtime.new_tab.return_value = self.result
        self.browser._opened = True
        self.browser._page_id = 'previous-tab'
        self.browser._page_url = 'https://example.com/previous'
        self.browser._task = 'previous task'
        self.browser._steps = [{'type': 'click', 'label': 'old button'}]
        self.browser._approved_commit = True
        self.browser._last = {'status': 'needs_user'}

    def execute(self, data, **kwargs):
        return json.loads(self.browser.execute('browser_new_tab', json.dumps(data), **kwargs))

    def test_optional_url_dispatches_directly_and_clears_old_task_only_on_success(self):
        for data in ({}, {'url': None}, {'url': ''}, {'url': 'about:blank'}, {'url': 'https://example.com/'}):
            with self.subTest(data=data):
                self.runtime.new_tab.reset_mock()
                self.result['url'] = data.get('url') or 'about:blank'
                result = self.execute(data)
                self.assertTrue(result['ok'])
                self.assertEqual(result['status'], 'tab_opened')
                self.assertEqual(result['page_id'], 'new-task-tab')
                self.assertEqual(result['page']['url'], self.result['url'])
                args, kwargs = self.runtime.new_tab.call_args
                self.assertEqual(args, (data.get('url'),))
                self.assertTrue(callable(kwargs['cancelled']))
        self.assertEqual(self.browser._task, '')
        self.assertEqual(self.browser._steps, [])
        self.assertFalse(self.browser._approved_commit)
        self.assertEqual(self.browser._last['status'], 'tab_opened')
        self.runtime.snapshot.assert_not_called()
        self.runtime.navigate.assert_not_called()
        self.client.responses.create.assert_not_called()

    def test_invalid_json_fields_rejected_before_runtime(self):
        for data in ({'url': 5}, {'url': False}, {'url': []},
                     {'url': {}}, {'url': '', 'approved': True}, {'target': 'current'}):
            with self.subTest(data=data):
                result = self.execute(data)
                self.assertFalse(result['ok'])
                self.assertEqual(result['status'], 'invalid_request')
        self.runtime.new_tab.assert_not_called()
        self.assertEqual(self.browser._task, 'previous task')

    def test_second_blank_tab_accepts_null_url_and_matches_nullable_schema(self):
        spec = next(item for item in BrowserTools.specs if item['name'] == 'browser_new_tab')
        self.assertEqual(spec['parameters']['properties']['url']['type'], ['string', 'null'])
        first = self.execute({'url': 'about:blank'})
        self.result = dict(self.result, page_id='second-tab', snapshot_id='second-snapshot')
        self.runtime.new_tab.return_value = self.result
        second = self.execute({'url': None})
        self.assertTrue(first['ok'] and second['ok'])
        self.assertNotEqual(first['page_id'], second['page_id'])
        self.assertEqual([item.args for item in self.runtime.new_tab.call_args_list], [('about:blank',), (None,)])

    def test_invalid_new_tab_guidance_is_bounded_and_never_echoes_arguments(self):
        result = self.execute({'url': 'https://example.com/?private=synthetic-value',
                               'extra': 'synthetic-private-payload'})
        self.assertEqual(result['status'], 'invalid_request')
        self.assertIn('url만', result['message'])
        self.assertIn('{"url":null}', result['message'])
        self.assertIn('별도 호출', result['message'])
        self.assertLess(len(result['message']), 300)
        self.assertNotIn('synthetic', json.dumps(result))
        self.runtime.new_tab.assert_not_called()

    def test_denial_or_unverified_result_keeps_old_history_and_never_claims_success(self):
        previous = deepcopy((self.browser._task, self.browser._steps, self.browser._last))
        self.runtime.new_tab.side_effect = BrowserRuntimeError('manual_required')
        denied = self.execute({'url': 'https://example.com/checkout'})
        self.assertFalse(denied['ok'])
        self.assertEqual(denied['reason'], 'manual_required')
        self.runtime.new_tab.side_effect = None
        for invalid in (dict(self.result, ok=False), dict(self.result, status='ready'),
                        dict(self.result, page_id=None), dict(self.result, page_id='')):
            with self.subTest(invalid=invalid):
                self.runtime.new_tab.return_value = invalid
                result = self.execute({})
                self.assertFalse(result['ok'])
                self.assertEqual(result['reason'], 'tab_not_verified')
        self.assertEqual((self.browser._task, self.browser._steps, self.browser._last), previous)
        self.assertTrue(self.browser._approved_commit)

    def test_cancelled_tool_request_has_no_runtime_or_model_call(self):
        result = self.execute({}, cancelled=lambda: True)
        self.assertEqual(result['status'], 'cancelled')
        self.assertFalse(result['ok'])
        self.runtime.new_tab.assert_not_called()
        self.client.responses.create.assert_not_called()


if __name__ == '__main__':
    unittest.main()
