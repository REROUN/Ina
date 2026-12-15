"""Shared transport lifetime and isolated browser jobs; no real browser/API."""

import json
import threading
import unittest
from unittest.mock import Mock, patch

from agents.web import browser_task_pool as pools
from agents.web.browser_runtime import BrowserRuntimeError
from agents.web.chrome_profile import ChromeProfileError


class Runtime:
    def __init__(self, settings, approval_gate=None):
        self.approval_gate = approval_gate
        self.pages = []
        self.current = None
        self.events = []
        self.close = Mock(return_value=True)
        self.wait_idle = Mock(return_value=True)
        self.close_blank_tab, self.close_replaced_players = Mock(), Mock()

    def snapshot(self, cancelled=None, create=False):
        self.events.append(('snapshot', create))
        if self.current is None:
            return {'status': 'no_target', 'url': '', 'title': '', 'text': '', 'controls': []}
        return {'ok': True, 'status': 'ready', 'page_id': self.current['id'],
                'snapshot_id': self.current['id'] + '-snapshot', 'url': self.current['url'],
                'title': 'Example', 'text': 'Observed content', 'controls': []}

    def new_tab(self, url=None, cancelled=None):
        if cancelled and cancelled():
            raise BrowserRuntimeError('cancelled')
        if url and not url.startswith(('https://', 'http://', 'about:blank')):
            raise BrowserRuntimeError('denied')
        self.current = {'id': f'tab-{len(self.pages) + 1}', 'url': url or 'about:blank', 'playing': False}
        self.pages.append(self.current)
        self.events.append(('new_tab', self.current['url']))
        return dict(self.snapshot(), status='tab_opened')

    def navigate(self, url, cancelled=None):
        if self.current is None:
            self.new_tab(cancelled=cancelled)
        self.events.append(('navigate', self.current['id'], url))
        self.current.update(url=url, playing=False)
        return self.snapshot()

    def control(self, action, target='current', cancelled=None, **changes):
        self.events.append(('control', action, target))
        targets = [page for page in self.pages if 'youtube.com' in page['url']] if target == 'youtube' else self.pages
        for page in targets:
            page['playing'] = action == 'resume_media'
        return {'ok': bool(targets), 'status': ('media_paused' if action == 'pause_media' else 'media_playing') if targets else 'no_target',
                'action': action, 'target': target, 'remaining_tabs': len(self.pages), 'verified': len(targets)}


class BrowserTaskPoolTests(unittest.TestCase):
    def setUp(self):
        self.factory = self.enterContext(patch.object(pools, 'BrowserRuntime', side_effect=Runtime))
        self.reviewer = self.enterContext(patch.object(pools, 'review_action', side_effect=AssertionError('No real review UI')))
        self.pool = pools.BrowserTaskPool({})
        self.client = Mock()
        self.addCleanup(self.pool.close)

    def run_task(self, facade, instruction='Read the requested site'):
        # Exercise orchestration but no model API or real browser action.
        def run(text, cancelled, progress):
            snapshot = facade.runtime.snapshot(cancelled=cancelled, create=True)
            facade._observe_page(snapshot)
            facade._task = text
            return facade._json('completed', 'Observed', page_id=snapshot['page_id'])
        facade._run = Mock(side_effect=run)
        return json.loads(facade.execute('browser_task', json.dumps({'instruction': instruction})))

    def test_acquire_is_lazy_and_all_facades_share_exact_runtime_and_gate(self):
        first, second = self.pool.acquire(self.client), self.pool.acquire(Mock())
        self.factory.assert_called_once()
        self.assertIs(first.runtime, second.runtime)
        self.assertIs(first.gate, second.gate)
        self.assertIs(first.gate, self.pool.runtime.approval_gate)
        self.assertEqual(self.pool.runtime.events, [])
        self.assertIs(first.specs, pools.BrowserTools.specs)

    def test_release_keeps_previous_music_and_new_job_uses_a_new_tab(self):
        first = self.pool.acquire(self.client)
        self.assertTrue(first.open_url('https://www.youtube.com/watch?v=example'))
        music = self.pool.runtime.current
        music['playing'] = True
        first._task, first._last, first._steps, first._approved_commit = 'Previous private task', {'old': True}, [{'old': True}], True
        self.pool.release(first)
        self.pool.runtime.close.assert_not_called()
        self.assertTrue(music['playing'])
        second = self.pool.acquire(self.client)
        self.assertEqual((second._task, second._last, second._steps, second._approved_commit), ('', None, [], False))
        self.assertTrue(second.open_url('https://example.com/search'))
        self.assertEqual(len(self.pool.runtime.pages), 2)
        self.assertEqual(music['url'], 'https://www.youtube.com/watch?v=example')
        self.assertTrue(music['playing'])
        self.assertFalse(any(event[0] == 'navigate' for event in self.pool.runtime.events))

    def test_later_job_media_control_routes_prior_owned_tabs_without_new_tab_or_planning(self):
        first = self.pool.acquire(self.client)
        first.open_url('https://www.youtube.com/watch?v=example')
        self.pool.runtime.current['playing'] = True
        self.pool.release(first)
        facade = self.pool.acquire(self.client)
        result = json.loads(facade.execute('browser_control', '{"action":"pause_media","target":"youtube"}'))
        self.assertTrue(result['ok'])
        self.assertEqual(result['verified'], 1)
        self.assertFalse(self.pool.runtime.pages[0]['playing'])
        self.assertEqual(len(self.pool.runtime.pages), 1)
        self.client.responses.create.assert_not_called()

    def test_status_is_read_only_and_explicitly_adopts_observed_current_page(self):
        first = self.pool.acquire(self.client)
        first.open_url('https://example.com/current')
        self.pool.release(first)
        facade = self.pool.acquire(self.client)
        result = json.loads(facade.execute('browser_status', '{}'))
        self.assertEqual(result['status'], 'observed')
        self.assertIn(('snapshot', False), self.pool.runtime.events)
        self.assertEqual(self.run_task(facade)['page_id'], 'tab-1')
        self.assertEqual(len(self.pool.runtime.pages), 1)

    def test_status_and_control_without_existing_browser_never_create_a_tab(self):
        facade = self.pool.acquire(self.client)
        self.assertEqual(json.loads(facade.execute('browser_status', '{}'))['status'], 'not_started')
        self.assertEqual(json.loads(facade.execute('browser_control', '{"action":"pause_media"}'))['status'], 'no_target')
        self.assertEqual(self.pool.runtime.pages, [])

    def test_each_independent_task_gets_one_lazy_tab_and_same_job_followup_keeps_it(self):
        first = self.pool.acquire(self.client)
        self.assertEqual(self.run_task(first)['page_id'], 'tab-1')
        self.assertEqual(self.run_task(first, 'Continue this job')['page_id'], 'tab-1')
        self.pool.release(first)
        second = self.pool.acquire(self.client)
        self.assertEqual(self.run_task(second)['page_id'], 'tab-2')
        self.assertEqual(len(self.pool.runtime.pages), 2)

    def test_explicit_new_tab_is_used_by_the_following_task(self):
        first = self.pool.acquire(self.client)
        result = json.loads(first.execute('browser_new_tab', '{}'))
        self.assertEqual(result['status'], 'tab_opened')
        self.assertEqual(self.run_task(first)['page_id'], 'tab-1')
        self.assertEqual(len(self.pool.runtime.pages), 1)
        self.pool.release(first)
        self.pool.runtime.close_blank_tab.assert_not_called()

    def test_empty_tab_made_for_a_task_is_tidied_after_it(self):
        first = self.pool.acquire(self.client)
        self.run_task(first)
        self.pool.release(first)
        self.pool.runtime.close_blank_tab.assert_called_once_with()

    def test_opened_video_replaces_the_previous_player_but_search_results_do_not(self):
        for url, calls in (('https://www.youtube.com/results?search_query=x', 0), ('https://www.youtube.com/watch?v=b', 1)):
            facade = self.pool.acquire(self.client)
            self.assertTrue(facade.open_url(url))
            self.assertEqual(self.pool.runtime.close_replaced_players.call_count, calls)
            self.pool.release(facade)

    def test_missing_chrome_connection_is_reported_to_the_caller(self):
        facade = self.pool.acquire(self.client)
        with patch.object(self.pool.runtime, 'new_tab', side_effect=BrowserRuntimeError('chrome_extension_not_installed')):
            with self.assertRaises(ChromeProfileError) as caught:
                facade.open_url('https://example.com')
        self.assertEqual(caught.exception.code, 'chrome_extension_not_installed')

    def test_invalid_or_cancelled_first_action_does_not_make_tabs(self):
        facade = self.pool.acquire(self.client)
        for args in ('{}', '{"instruction":null}', '{"instruction":""}', '{"instruction":"x","extra":true}', '{'):
            self.assertEqual(json.loads(facade.execute('browser_task', args))['status'], 'invalid_request')
        for url in (None, '', 'about:blank', 'file:///private'):
            self.assertFalse(facade.open_url(url))
        self.assertFalse(facade.open_url('https://example.com', cancelled=lambda: True))
        self.assertEqual(json.loads(facade.execute('browser_task', '{"instruction":"Read"}', cancelled=lambda: True))['status'], 'cancelled')
        self.assertEqual(self.pool.runtime.pages, [])

    def test_tab_limit_or_open_failure_stops_before_planning(self):
        facade = self.pool.acquire(self.client)
        facade._run = Mock(side_effect=AssertionError('Must not plan without a job tab'))
        with patch.object(self.pool.runtime, 'new_tab', side_effect=BrowserRuntimeError('tab_limit')):
            result = json.loads(facade.execute('browser_task', '{"instruction":"Read"}'))
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['reason'], 'tab_limit')
        facade._run.assert_not_called()
        # Opening a site says why it failed too.
        from agents.pc.pc_tools import PCTools
        with patch.object(self.pool.runtime, 'new_tab', side_effect=BrowserRuntimeError('tab_limit')), patch(
                'socket.getaddrinfo', return_value=[(0, 0, 0, '', ('93.184.216.34', 443))]):
            opened = json.loads(PCTools({}, browser_open=facade.open_url).execute('open_website', '{"url":"https://example.com/"}'))
        self.assertEqual((opened['ok'], opened['reason']), (False, 'tab_limit'))
        self.assertIn('탭', opened['error'])

    def test_release_is_idempotent_and_does_not_close_client_or_runtime(self):
        facade = self.pool.acquire(self.client)
        self.pool.release(facade)
        self.pool.release(facade)
        self.assertEqual(json.loads(facade.execute('browser_status', '{}'))['status'], 'cancelled')
        self.assertFalse(facade.open_url('https://example.com'))
        self.pool.runtime.close.assert_not_called()
        self.client.close.assert_not_called()

    def test_release_waits_for_native_drain_before_returning_without_closing_tabs(self):
        facade = self.pool.acquire(self.client)
        entered, native_done, released = threading.Event(), threading.Event(), threading.Event()

        def wait_idle(timeout):
            self.assertEqual(timeout, pools.DRAIN_TIMEOUT)
            entered.set()
            return native_done.wait(1)

        self.pool.runtime.wait_idle.side_effect = wait_idle
        thread = threading.Thread(target=lambda: (self.pool.release(facade), released.set()))
        thread.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(facade._closed)
            self.assertFalse(released.is_set())
            self.pool.runtime.close.assert_not_called()
        finally:
            native_done.set()
            thread.join(2)
        self.assertTrue(released.is_set())

    def test_drain_timeout_clears_facade_and_exposes_readonly_quarantine_readiness(self):
        facade = self.pool.acquire(self.client)
        facade._task, facade._steps = 'old authorization', [{'old': True}]
        self.pool.runtime.wait_idle.return_value = False
        with self.assertRaises(pools.BrowserDrainPending) as caught:
            self.pool.release(facade)
        self.assertEqual(caught.exception.code, 'browser_drain_pending')
        self.assertTrue(facade._closed)
        self.assertEqual((facade._task, facade._steps), ('', []))
        self.assertNotIn(facade, self.pool._facades)
        self.pool.runtime.wait_idle.assert_called_once_with(timeout=pools.DRAIN_TIMEOUT)
        self.assertFalse(caught.exception.ready())
        self.pool.runtime.wait_idle.assert_called_with(timeout=0)
        self.pool.runtime.wait_idle.return_value = True
        self.assertTrue(caught.exception.ready())
        self.pool.runtime.close.assert_not_called()
        self.assertEqual(self.pool.runtime.events, [])

    def test_shutdown_marks_all_facades_closed_and_closes_runtime_once(self):
        first, second = self.pool.acquire(self.client), self.pool.acquire(self.client)
        self.assertTrue(self.pool.close())
        self.assertTrue(self.pool.close())
        self.pool.runtime.close.assert_called_once()
        self.assertTrue(first._closed and second._closed)
        with self.assertRaises(BrowserRuntimeError) as caught:
            self.pool.acquire(self.client)
        self.assertEqual(caught.exception.code, 'closed')
        self.client.close.assert_not_called()

    def test_foreign_facades_and_active_facade_overflow_are_rejected(self):
        with self.assertRaises(ValueError):
            self.pool.release(Mock())
        with patch.object(pools, 'MAX_ACTIVE_FACADES', 1):
            first = self.pool.acquire(self.client)
            with self.assertRaises(BrowserRuntimeError) as caught:
                self.pool.acquire(self.client)
            self.assertEqual(caught.exception.code, 'busy')
            self.pool.release(first)
            self.pool.acquire(self.client)


if __name__ == '__main__':
    unittest.main()
