"""Worker/browser contract tests; no browser, network, API or user profile."""

from copy import deepcopy
from pathlib import Path
import importlib.util
import json
import queue
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from agents.web.browser_runtime import BrowserRuntime, BrowserRuntimeError, _public_value_allowed, MEDIA_CONTROL_SCRIPT
from agents.web.browser_safety import ApprovalGate
from agents.web.chrome_profile import ChromeProfile, ChromeProfileError


def control(**changes):
    result = dict(role="textbox", text="", label="Search", tag="input", type="search",
                href="", form_method="get", form_action="https://example.com/search",
                form_role="search", form_label="Search", autocomplete="", name="q",
                placeholder="Search", download=False, disabled=False, options=[])
    result.update(changes)
    return result


class FakeRoute:
    def __init__(self, url, navigation=True):
        self.request = Mock(url=url)
        self.request.is_navigation_request.return_value = navigation
        self.abort = Mock()
        self.continue_ = Mock()


class FakeLocator:
    def __init__(self, frame, index):
        self.frame, self.index = frame, index

    def count(self):
        self.frame.page.log()
        return 1

    def evaluate(self, script, **kwargs):
        self.frame.page.log()
        return deepcopy(self.frame.page.controls[self.index])

    def click(self, **kwargs):
        self.frame.page.action("click", self.index)

    def fill(self, value, **kwargs):
        self.frame.page.action("fill", self.index, value)

    def select_option(self, value, **kwargs):
        self.frame.page.action("select", self.index, value)


class FakeFrame:
    def __init__(self, page):
        self.page, self.refs = page, {}
        self.media = []
        self.after_media = None

    @property
    def url(self):
        return self.page.url

    def evaluate(self, script, args):
        self.page.log()
        if isinstance(args, list):
            values = {}
            for item in args:
                index = self.refs[item['id']]
                if item['expected'] == self.page.controls[index]:
                    self.page.value_reads.append(index)
                    values[item['id']] = self.page.field_values.get(index, '')[:512]
            return values
        self.page.observations += 1
        controls = []
        for index, item in enumerate(self.page.controls[:args["limit"]]):
            identifier = args["prefix"]+"-"+str(index)
            controls.append({"id": identifier, **deepcopy(item)})
            self.refs[identifier] = index
        return {"text": self.page.text[:args["textLimit"]], "controls": controls}

    def locator(self, selector):
        self.page.log()
        if selector == 'html':
            frame = self
            class MediaLocator:
                def evaluate(self, script, options, **kwargs):
                    assert script == MEDIA_CONTROL_SCRIPT
                    frame.page.log()
                    paused = options['action'] == 'pause_media'
                    chosen = frame.media[:options['limit']]
                    if options['action'] in ('get_media_volume', 'set_media_volume'):
                        levels = []
                        for index, item in enumerate(chosen):
                            desired = None
                            if options['action'] == 'set_media_volume':
                                desired = max(0, min(100, options.get('percent', item.get('percent', 100) + options.get('delta', 0))))
                                if not item.get('fails'):
                                    item['percent'] = desired
                                    item['muted'] = options.get('mute', item.get('muted', False))
                            levels.append({'media_index': index, 'percent': item.get('percent', 100),
                                           'muted': item.get('muted', False), 'paused': item['paused'],
                                           'requested_percent': desired, 'verified': not item.get('fails', False)})
                        if frame.after_media:
                            frame.after_media()
                        return {'media_count': len(chosen), 'verified': sum(level['verified'] for level in levels),
                                'changed': 0, 'failed': sum(not level['verified'] for level in levels),
                                'truncated': len(frame.media) > len(chosen), 'media_levels': levels}
                    failed, changed = 0, 0
                    for item in chosen:
                        if item['paused'] != paused:
                            if item.get('fails'):
                                failed += 1
                            else:
                                item['paused'] = paused
                                changed += 1
                    if frame.after_media:
                        frame.after_media()
                    return {'media_count': len(chosen), 'verified': sum(item['paused'] == paused for item in chosen),
                            'changed': changed, 'failed': failed, 'truncated': len(frame.media) > len(chosen)}
            return MediaLocator()
        prefix, suffix = '[data-ina-ref="', '"]'
        assert selector.startswith(prefix) and selector.endswith(suffix)
        identifier = selector[len(prefix):-len(suffix)]
        return FakeLocator(self, self.refs[identifier])


class FakePage:
    def __init__(self, context):
        self.context, self.url = context, "about:blank"
        self.handlers, self.controls = {}, [control()]
        self.text, self.page_title = "Example search page", "Example"
        self.closed, self.observations, self.pumps = False, 0, 0
        self.actions, self.after_goto, self.after_action = [], None, None
        self.field_values, self.value_reads = {}, []
        self.main_frame = FakeFrame(self)
        self.frames = [self.main_frame]
        self.mouse = Mock()
        self.mouse.wheel.side_effect = lambda x, y: self.action("wheel", x, y)

    def log(self):
        self.context.threads.append(threading.get_ident())

    def is_closed(self):
        self.log()
        return self.closed

    def on(self, name, callback):
        self.log()
        self.handlers[name] = callback

    def set_default_timeout(self, value):
        self.log()

    set_default_navigation_timeout = set_default_timeout

    def route(self, pattern, handler):
        self.log()
        self.route_handler = handler

    def route_web_socket(self, pattern, handler):
        self.log()
        self.websocket_handler = handler

    def title(self):
        self.log()
        return self.page_title

    def goto(self, url, **kwargs):
        self.log()
        route = FakeRoute(url)
        handler = getattr(self, 'route_handler', None) or self.context.route_handler
        handler(route)
        if route.abort.called:
            raise RuntimeError("blocked navigation")
        self.url = url
        self.handlers["framenavigated"](self.main_frame)
        if self.after_goto:
            self.after_goto()

    def action(self, *arguments):
        self.log()
        self.actions.append(arguments)
        if arguments[0] in ('fill', 'select'):
            self.field_values[arguments[1]] = arguments[2]
        if self.after_action:
            self.after_action()

    def go_back(self, **kwargs):
        self.action("back")

    def wait_for_timeout(self, milliseconds):
        self.log()
        self.pumps += 1
        time.sleep(min(milliseconds / 1000, .002))

    def close(self, **kwargs):
        self.log()
        self.closed = True
        if 'close' in self.handlers:
            self.handlers['close']()


class FakeContext:
    def __init__(self):
        self.threads, self.handlers = [], {}
        self.pages = [FakePage(self)]
        self.closed = False

    def set_default_timeout(self, value):
        self.threads.append(threading.get_ident())

    set_default_navigation_timeout = set_default_timeout

    def route(self, pattern, handler):
        self.threads.append(threading.get_ident())
        self.route_handler = handler

    def route_web_socket(self, pattern, handler):
        self.websocket_handler = handler

    def on(self, name, callback):
        self.handlers[name] = callback

    def new_page(self):
        page = FakePage(self)
        self.pages.append(page)
        if "page" in self.handlers:
            self.handlers["page"](page)
        return page

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed = True
        if 'close' in self.handlers:
            self.handlers['close']()


class BrowserRuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("agents.web.browser_runtime.PROJECT_DIR", Path(directory)))
        self.enterContext(patch("socket.getaddrinfo", return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]))
        self.context = FakeContext()
        self.page = self.context.pages[0]
        self.manager = Mock()
        self.manager.chromium.launch_persistent_context.return_value = self.context
        self.factory = self.enterContext(patch("playwright.sync_api.sync_playwright"))
        self.factory.return_value.start.return_value = self.manager
        self.reviewer = Mock(side_effect=lambda payload, **kwargs: {"approved": True, "token": payload["token"]})
        self.gate = ApprovalGate(self.reviewer)
        self.runtime = BrowserRuntime({'browser_mode': 'isolated'}, approval_gate=self.gate)
        self.addCleanup(self.runtime.close)

    def observe(self):
        return self.runtime.navigate("https://example.com/")

    def action(self, snapshot, kind="fill", index=0, **values):
        result = {"type": kind, "snapshot_id": snapshot["snapshot_id"], **values}
        if kind in ("click", "fill", "select"):
            result["id"] = snapshot["controls"][index]["id"]
        return result

    def assert_code(self, code, callback):
        with self.assertRaises(BrowserRuntimeError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)

    def commit_button(self):
        self.page.controls[0].update(tag="button", role="button", type="submit", label="Pay now",
                                     form_method="post", form_role="", form_label="Checkout",
                                     form_action="https://example.com/purchase")

    def test_media_control_never_starts_browser_when_no_context_exists(self):
        for action, target in (('pause_media', 'all_media'), ('resume_media', 'current'), ('close_tab', 'youtube')):
            result = self.runtime.control(action, target)
            self.assertFalse(result['ok'])
            self.assertEqual(result['status'], 'no_target')
        self.factory.assert_not_called()
        self.assertFalse(self.runtime.profile_dir.exists())

    def test_media_volume_reads_actual_levels_without_playback_or_mute_change(self):
        self.observe()
        self.page.url = 'https://www.youtube.com/watch?v=test'
        self.page.main_frame.media = [{'paused': True, 'percent': 37, 'muted': True}]
        original = deepcopy(self.page.main_frame.media)
        result = self.runtime.control('get_media_volume', 'youtube')
        self.assertTrue(result['ok'])
        self.assertEqual(result['status'], 'media_volume_observed')
        self.assertEqual(result['media_levels'][0]['percent'], 37)
        self.assertTrue(result['media_levels'][0]['muted'])
        self.assertEqual(self.page.main_frame.media, original)

    def test_media_volume_set_uses_per_element_relative_values_and_preserves_pause(self):
        self.observe()
        self.page.main_frame.media = [{'paused': True, 'percent': 96, 'muted': True},
                                      {'paused': False, 'percent': 40, 'muted': False}]
        result = self.runtime.control('set_media_volume', delta=10)
        self.assertTrue(result['ok'])
        self.assertEqual(result['status'], 'media_volume_set')
        self.assertEqual([item['percent'] for item in result['media_levels']], [100, 50])
        self.assertEqual([item['paused'] for item in result['media_levels']], [True, False])
        self.assertEqual([item['muted'] for item in result['media_levels']], [True, False])
        self.runtime.control('set_media_volume', mute=False)
        self.assertEqual([item['percent'] for item in self.page.main_frame.media], [100, 50])
        self.assertFalse(any(item['muted'] for item in self.page.main_frame.media))

    def test_volume_target_ownership_invalid_values_and_failed_readback_are_preserved(self):
        for action, target, changes in (
                ('set_media_volume', 'all_media', {'percent': 40}),
                ('set_media_volume', 'current', {}), ('set_media_volume', 'current', {'percent': 5, 'delta': 1}),
                ('set_media_volume', 'current', {'percent': True}), ('set_media_volume', 'current', {'mute': 1}),
                ('set_media_volume', 'current', {'percent': -1}), ('set_media_volume', 'current', {'delta': 101}),
                ('set_media_volume', 'current', {'percent': float('nan')}),
                ('set_media_volume', 'current', {'percent': 10**400}),
                ('get_media_volume', 'current', {'mute': False}), ('pause_media', 'current', {'delta': 10})):
            with self.subTest(action=action, changes=changes):
                self.assert_code('invalid_control', lambda: self.runtime.control(action, target, **changes))
        self.factory.assert_not_called()
        self.assertEqual(self.runtime.control('get_media_volume', 'youtube')['status'], 'no_target')
        self.factory.assert_not_called()
        self.observe()
        self.page.url = 'https://youtube.com/watch?v=owned'
        self.page.main_frame.media = [{'paused': True, 'percent': 30, 'muted': False, 'fails': True}]
        foreign = FakePage(self.context)
        foreign.url = 'https://youtube.com/watch?v=personal'
        foreign.main_frame.media = [{'paused': False, 'percent': 70}]
        self.context.pages.append(foreign)
        self.runtime._owned_pages = {self.page}
        result = self.runtime.control('set_media_volume', 'youtube', percent=55)
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'control_failed')
        self.assertEqual(result['media_levels'][0]['percent'], 30)
        self.assertEqual(foreign.main_frame.media[0]['percent'], 70)

    def test_media_control_pauses_and_resumes_frames_with_verified_state(self):
        self.observe()
        second = FakeFrame(self.page)
        self.page.frames.append(second)
        self.page.main_frame.media = [{'paused': False}, {'paused': True}]
        second.media = [{'paused': False}]
        paused = self.runtime.control('pause_media')
        self.assertEqual((paused['ok'], paused['status'], paused['media_count'], paused['verified']),
                         (True, 'media_paused', 3, 3))
        resumed = self.runtime.control('resume_media')
        self.assertEqual((resumed['ok'], resumed['status'], resumed['verified']), (True, 'media_playing', 3))
        self.assertEqual(len(set(self.context.threads)), 1)

    def test_youtube_close_matches_only_exact_domain_or_subdomain_and_never_opens_replacement(self):
        self.observe()
        self.page.url = 'https://www.youtube.com/watch?v=one'
        music, evil, unrelated = (FakePage(self.context) for _ in range(3))
        music.url, evil.url, unrelated.url = ('https://music.youtube.com/', 'https://youtube.com.evil.example/',
                                             'https://example.com/')
        self.context.pages.extend([music, evil, unrelated])
        result = self.runtime.control('close_tab', 'youtube')
        self.assertEqual((result['ok'], result['status'], result['verified']), (True, 'tabs_closed', 2))
        self.assertTrue(self.page.closed and music.closed)
        self.assertFalse(evil.closed or unrelated.closed or self.context.closed)
        self.assertEqual(len(self.context.pages), 4)
        self.assertIs(self.runtime._page, unrelated)  # the tab opened last

    def test_explicit_owned_pages_prevent_touching_existing_personal_tabs(self):
        self.observe()
        self.page.url = 'https://youtube.com/'
        self.page.main_frame.media = [{'paused': False}]
        personal = FakePage(self.context)
        personal.url = 'https://www.youtube.com/'
        personal.main_frame.media = [{'paused': False}]
        self.context.pages.append(personal)
        self.runtime._owned_pages = {self.page}
        paused = self.runtime.control('pause_media', 'all_media')
        self.assertTrue(paused['ok'])
        self.assertTrue(self.page.main_frame.media[0]['paused'])
        self.assertFalse(personal.main_frame.media[0]['paused'])
        self.assertTrue(self.runtime.control('close_tab', 'youtube')['ok'])
        self.assertFalse(personal.closed)
        self.assertEqual(self.runtime.control('close_tab')['status'], 'no_target')

    def test_missing_media_and_resume_failure_are_not_success(self):
        self.observe()
        self.assertEqual(self.runtime.control('pause_media')['status'], 'no_target')
        self.page.main_frame.media = [{'paused': True, 'fails': True}]
        failed = self.runtime.control('resume_media')
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['status'], 'control_failed')
        self.assertTrue(self.page.main_frame.media[0]['paused'])

    def test_current_media_is_found_in_an_older_tab(self):
        self.observe()
        self.page.main_frame.media = [{'paused': False}]
        later = self.context.new_page()
        later.url = 'https://example.com/search'
        self.assertIs(self.runtime._page, later)
        result = self.runtime.control('pause_media')
        self.assertEqual((result['status'], result['matched_tabs'], result['affected_tabs']), ('media_paused', 1, 1))
        self.assertTrue(self.page.main_frame.media[0]['paused'])

    def test_pause_passes_over_a_silent_video_and_a_broken_tab(self):
        self.observe()
        self.page.main_frame.media = [{'paused': False}]
        silent, broken = self.context.new_page(), self.context.new_page()
        silent.url = broken.url = 'https://example.com/search'
        silent.main_frame.media = [{'paused': True}]
        broken.main_frame.locator = Mock(side_effect=RuntimeError('crashed'))
        result = self.runtime.control('pause_media')
        self.assertEqual((result['ok'], result['status'], result['media_count']), (True, 'media_paused', 1))
        self.assertTrue(self.page.main_frame.media[0]['paused'])
        again = self.runtime.control('pause_media')
        self.assertEqual((again['ok'], again['status'], again['failed']), (True, 'media_paused', 0))

    def test_failed_lookup_keeps_the_tab_but_a_local_page_is_closed(self):
        self.observe()
        with patch('agents.web.browser_runtime.socket.getaddrinfo', side_effect=socket.gaierror()) as lookup:
            self.page.url = 'https://unknown.example.com/next'
            for _ in range(5):
                self.page.handlers['framenavigated'](self.page.main_frame)
            self.assertFalse(self.page.closed)
            self.assertEqual(lookup.call_count, 1)
        self.page.url = 'file:///C:/private.txt'
        self.page.handlers['framenavigated'](self.page.main_frame)
        self.assertTrue(self.page.closed)

    def test_frozen_page_is_released_by_ending_the_relay(self):
        self.observe()
        freed, bridge = threading.Event(), Mock()
        bridge.kill.side_effect = freed.set
        self.runtime._extension_bridge = bridge
        self.page.main_frame.evaluate = lambda *args: freed.wait(5) and (_ for _ in ()).throw(RuntimeError('closed'))
        started = time.monotonic()
        with patch('agents.web.browser_runtime.STUCK_SECONDS', .2), self.assertLogs('ina', 'WARNING'):
            with self.assertRaises(BrowserRuntimeError):
                self.runtime.snapshot(cancelled=lambda: time.monotonic() - started > .1)
            self.assertTrue(self.runtime.wait_idle(3))
        bridge.kill.assert_called_once()

    def test_media_limits_never_claim_all_targets_completed(self):
        self.observe()
        self.page.main_frame.media = [{'paused': False} for _ in range(65)]
        result = self.runtime.control('pause_media')
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'partial')
        self.assertTrue(result['truncated'])
        self.assertFalse(self.page.main_frame.media[-1]['paused'])

    def test_control_cancellation_prevents_later_frames_and_invalid_actions_never_launch(self):
        self.assert_code('invalid_control', lambda: self.runtime.control('close_tab', 'all_media'))
        self.assert_code('invalid_control', lambda: self.runtime.control('resume_media', 'all_media'))
        self.assert_code('invalid_control', lambda: self.runtime.control('shell', 'current'))
        self.assert_code('cancelled', lambda: self.runtime.control('pause_media', cancelled=lambda: True))
        self.factory.assert_not_called()
        self.observe()
        stopped = threading.Event()
        second = FakeFrame(self.page)
        second.media = [{'paused': False}]
        self.page.frames.append(second)
        self.page.main_frame.media = [{'paused': False}]
        self.page.main_frame.after_media = stopped.set
        self.assert_code('cancelled', lambda: self.runtime.control('pause_media', cancelled=stopped.is_set))
        self.assertFalse(second.media[0]['paused'])

    def test_lazy_headed_isolated_profile_one_worker_and_owned_cleanup(self):
        self.factory.assert_not_called()
        self.observe()
        self.runtime.snapshot()
        self.assertEqual(self.manager.chromium.launch_persistent_context.call_count, 1)
        options = self.manager.chromium.launch_persistent_context.call_args.kwargs
        self.assertEqual(options["channel"], "chrome")
        self.assertIs(options["headless"], False)
        self.assertEqual(Path(options["user_data_dir"]), self.runtime.profile_dir)
        self.assertEqual(self.runtime.profile_dir.parts[-2:], ("runtime", "browser-profile"))
        self.assertIs(options["accept_downloads"], False)
        self.assertEqual(options["service_workers"], "block")
        self.assertTrue(self.runtime.close())
        self.assertTrue(self.context.closed)
        self.manager.stop.assert_called_once()
        self.assertEqual(len(set(self.context.threads)), 1)
        self.assertNotIn(threading.get_ident(), self.context.threads)
        self.assert_code("closed", self.runtime.snapshot)

    def test_observed_fill_refreshes_ids_and_rejects_stale_or_invented_selectors(self):
        initial = self.observe()
        action = self.action(initial, value="OpenAI docs")
        updated = self.runtime.act(action)
        self.assertEqual(self.page.actions, [("fill", 0, "OpenAI docs")])
        self.assertNotEqual(initial["snapshot_id"], updated["snapshot_id"])
        self.assert_code("stale", lambda: self.runtime.act(action))
        self.assert_code("denied", lambda: self.runtime.act(self.action(updated, value="x", selector="input")))
        invented = self.action(updated, value="x")
        invented["id"] = 'evil"] input'
        self.assert_code("stale", lambda: self.runtime.act(invented))

    def test_caller_cannot_mutate_trusted_observation(self):
        self.commit_button()
        snapshot = self.observe()
        snapshot["controls"][0]["label"] = "Search"
        snapshot["controls"][0]["form_role"] = "search"
        self.assert_code("approval_required", lambda: self.runtime.act(self.action(snapshot, "click")))
        self.assertEqual(self.page.actions, [])

    def test_changed_target_or_disabled_control_is_stale(self):
        snapshot = self.observe()
        self.page.controls[0]["label"] = "Pay now"
        self.assert_code("stale", lambda: self.runtime.act(self.action(snapshot, value="query")))
        snapshot = self.runtime.snapshot()
        self.page.controls[0]["disabled"] = True
        self.assert_code("stale", lambda: self.runtime.act(self.action(snapshot, value="query")))

    def test_select_only_accepts_observed_enabled_option(self):
        self.page.controls[0].update(tag="select", role="combobox", type="select-one", label="Sort",
                                    options=[{"label": "Price", "value": "price", "disabled": False}])
        snapshot = self.observe()
        self.assert_code("stale", lambda: self.runtime.act(self.action(snapshot, "select", value="invented")))
        self.runtime.act(self.action(snapshot, "select", value="price"))
        self.assertEqual(self.page.actions, [("select", 0, "price")])

    def test_commit_requires_digest_bound_token_and_no_model_boolean(self):
        self.commit_button()
        snapshot = self.observe()
        action = self.action(snapshot, "click")
        self.assert_code("approval_required", lambda: self.runtime.act(action))
        self.assert_code("denied", lambda: self.runtime.act({**action, "allow_commit": True}))
        token = self.gate.request("Approve this test purchase", snapshot, action)
        self.assertIsNotNone(token)
        self.runtime.act(action, approval_token=token)
        self.assertEqual(self.page.actions, [("click", 0)])
        self.assert_code("stale", lambda: self.runtime.act(action, approval_token=token))

    def test_changed_price_after_review_requires_new_observation_and_approval(self):
        self.commit_button()
        self.page.text = "Flight ABC. Total USD 20."
        snapshot = self.observe()
        action = self.action(snapshot, "click")
        token = self.gate.request("Approve this test purchase", snapshot, action)
        self.page.text = "Flight ABC. Total USD 200."
        self.assert_code("stale", lambda: self.runtime.act(action, approval_token=token))
        self.assertEqual(self.page.actions, [])
        self.assert_code("stale", lambda: self.runtime.act(action, approval_token=token))

    def test_sensitive_input_requires_manual_handoff(self):
        self.page.controls[0].update(type="password", label="Password")
        snapshot = self.observe()
        self.assert_code("manual_required", lambda: self.runtime.act(self.action(snapshot, value="never-filled")))
        self.assertEqual(self.page.actions, [])

    def test_private_and_direct_commit_navigation_are_blocked_before_launch(self):
        self.assert_code("denied", lambda: self.runtime.navigate("http://127.0.0.1/private"))
        self.assert_code("manual_required", lambda: self.runtime.navigate("https://example.com/purchase?confirm=true"))
        self.factory.assert_not_called()

    def test_routes_reject_private_redirects_and_unapproved_commit_navigation(self):
        self.observe()
        private = FakeRoute("http://192.168.1.1/")
        self.runtime._route(private)
        private.abort.assert_called_once_with("blockedbyclient")
        private.continue_.assert_not_called()
        self.runtime._agent_navigation = True
        commit = FakeRoute("https://example.com/purchase?confirm=true")
        self.runtime._route(commit)
        commit.abort.assert_called_once_with("blockedbyclient")
        public = FakeRoute("https://example.com/search?q=docs")
        self.runtime._route(public)
        public.continue_.assert_called_once()
        self.runtime._agent_navigation = False

    def paused(self, url, *, redirected=True, kind="Document", frame="main"):
        session = Mock()
        event = {"requestId": "r1", "request": {"url": url}, "resourceType": kind, "frameId": frame}
        if redirected:
            event["redirectedRequestId"] = "r0"
        self.runtime._redirect_paused(session, "main", event)
        session.send.assert_called_once()
        return session.send.call_args.args

    def test_redirect_hops_are_validated_before_they_are_sent(self):
        self.observe()
        fail = ("Fetch.failRequest", {"requestId": "r1", "errorReason": "BlockedByClient"})
        proceed = ("Fetch.continueRequest", {"requestId": "r1"})
        # First hops belong to _route; only redirect hops are judged here.
        self.assertEqual(self.paused("http://192.168.1.1/", redirected=False), proceed)
        self.assertEqual(self.paused("https://example.com/next"), proceed)
        self.assertEqual(self.paused("http://192.168.1.1/pixel", kind="Image"), fail)
        self.assertEqual(self.paused("http://192.168.1.1/ad", frame="child"), fail)
        self.assertFalse(self.runtime._blocked_navigation)
        self.assertEqual(self.paused("http://192.168.1.1/apply?reboot=1"), fail)
        self.assertTrue(self.runtime._blocked_navigation)
        self.runtime._blocked_navigation = False
        commit = "https://example.com/purchase?confirm=true"
        self.assertEqual(self.paused(commit), proceed)  # The user's own manual browsing.
        self.runtime._agent_navigation = True
        self.assertEqual(self.paused(commit), fail)
        self.runtime._commit_navigation_origins.add(("https", "example.com"))
        self.assertEqual(self.paused(commit), proceed)
        self.runtime._agent_navigation = False
        self.assertEqual(self.paused(None), fail)

    def test_redirect_guard_attaches_per_page_and_tolerates_unsupported_transport(self):
        session = Mock()
        session.send.side_effect = lambda method, *args: (
            {"frameTree": {"frame": {"id": "main"}}} if method == "Page.getFrameTree" else {})
        page = Mock()
        page.context.new_cdp_session.return_value = session
        self.runtime._guard_redirects(page)
        self.runtime._guard_redirects(page)
        page.context.new_cdp_session.assert_called_once_with(page)
        self.assertEqual(session.send.call_args.args, ("Fetch.enable", {"patterns": [{"urlPattern": "*"}]}))
        self.assertIs(self.runtime._redirect_guards[page], session)
        broken = Mock()
        broken.context.new_cdp_session.side_effect = RuntimeError("unsupported")
        self.runtime._guard_redirects(broken)
        self.assertNotIn(broken, self.runtime._redirect_guards)
        # Without a second session, hops are watched and a bad one blocks reading.
        observer = broken.on.call_args.args[1]
        self.assertEqual(broken.on.call_args.args[0], "request")

        def hop(url, redirected=True, navigation=True):
            request = Mock(url=url, frame=broken.main_frame,
                           redirected_from=Mock() if redirected else None)
            request.is_navigation_request.return_value = navigation
            observer(request)
            return self.runtime._blocked_navigation

        self.assertFalse(hop("http://192.168.1.1/", redirected=False))
        self.assertFalse(hop("http://192.168.1.1/pixel", navigation=False))
        self.assertFalse(hop("https://example.com/next"))
        self.assertTrue(hop("http://192.168.1.1/apply"))
        self.runtime._blocked_navigation = False
        self.runtime._agent_navigation = True
        self.assertTrue(hop("https://example.com/purchase?confirm=true"))
        self.runtime._agent_navigation = False
        self.runtime._blocked_navigation = False

    def test_long_public_script_url_is_allowed_but_navigation_cannot_reuse_resource_cache(self):
        url = 'https://www.gstatic.com/bundled.js?modules='+'x'*9000
        script = FakeRoute(url, navigation=False)
        self.runtime._route(script)
        script.continue_.assert_called_once()
        script.abort.assert_not_called()
        navigation = FakeRoute(url, navigation=True)
        self.runtime._route(navigation)
        navigation.abort.assert_called_once_with('blockedbyclient')
        navigation.continue_.assert_not_called()

    def test_long_resource_exemption_keeps_public_network_and_protocol_restrictions(self):
        urls = ['http://127.0.0.1/script?q=', 'https://user:password@example.com/script?q=',
                'file:///C:/private.js?q=', 'https://example.com/script\n?q=']
        for prefix in urls:
            with self.subTest(prefix=prefix):
                route = FakeRoute(prefix+'x'*3500, navigation=False)
                self.runtime._route(route)
                route.abort.assert_called_once_with('blockedbyclient')
                route.continue_.assert_not_called()
        route = FakeRoute('https://example.com/script?q='+'x'*66000, navigation=False)
        self.runtime._route(route)
        route.abort.assert_called_once_with('blockedbyclient')

    def test_approved_action_can_navigate_commit_origin_only_during_action(self):
        self.commit_button()
        snapshot = self.observe()
        action = self.action(snapshot, "click")
        token = self.gate.request("Approve this test purchase", snapshot, action)
        commit = FakeRoute("https://example.com/purchase?confirm=true")
        self.page.after_action = lambda: self.runtime._route(commit)
        self.runtime.act(action, approval_token=token)
        commit.continue_.assert_called_once()
        self.assertFalse(self.runtime._agent_navigation)
        # The click's own delayed navigation stays approved for a short window,
        # while an unapproved commit navigation in that window is blocked.
        delayed = FakeRoute("https://example.com/purchase?confirm=true")
        self.runtime._route(delayed)
        delayed.continue_.assert_called_once()
        other = FakeRoute("https://shop.example.org/order/confirm?confirm=true")
        self.runtime._route(other)
        other.abort.assert_called_once_with("blockedbyclient")
        self.runtime._blocked_navigation = False
        # Once the window lapses the approval is gone and manual browsing is free.
        self.runtime._agent_navigation_until = 0.0
        late = FakeRoute("https://example.com/purchase?confirm=true")
        self.runtime._route(late)
        late.continue_.assert_called_once()
        self.assertEqual(self.runtime._commit_navigation_origins, set())

    def test_cancel_during_navigation_keeps_browser_for_next_turn(self):
        cancelled = threading.Event()
        self.page.after_goto = cancelled.set
        self.assert_code("cancelled", lambda: self.runtime.navigate("https://example.com/", cancelled=cancelled.is_set))
        self.assertFalse(self.context.closed)
        self.assertEqual(self.page.observations, 0)
        self.page.after_goto = None
        self.runtime.snapshot()
        self.assertEqual(self.manager.chromium.launch_persistent_context.call_count, 1)

    def test_precancel_does_not_launch_browser(self):
        self.assert_code("cancelled", lambda: self.runtime.snapshot(cancelled=lambda: True))
        self.factory.assert_not_called()

    def test_idle_check_is_readonly_and_rejects_invalid_timeouts(self):
        self.assertTrue(self.runtime.wait_idle(timeout=0))
        self.assertIsNone(self.runtime._thread)
        self.factory.assert_not_called()
        for invalid in (None, True, -1, float('nan'), float('inf')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.runtime.wait_idle(timeout=invalid)

    def test_cancelled_active_and_queued_requests_are_not_idle_until_native_work_finishes(self):
        entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
        outcomes = []

        def block():
            entered.set()
            release.wait(2)

        def invoke(operation):
            try:
                operation()
            except BrowserRuntimeError as error:
                outcomes.append(error.code)

        self.page.after_goto = block
        active = threading.Thread(target=invoke, args=(lambda: self.runtime.navigate(
            'https://example.com/', cancelled=stopped.is_set),))
        queued = threading.Thread(target=invoke, args=(lambda: self.runtime.snapshot(cancelled=stopped.is_set),))
        active.start()
        try:
            self.assertTrue(entered.wait(1))
            queued.start()
            deadline = time.monotonic() + 1
            while self.runtime._pending_requests < 2 and time.monotonic() < deadline:
                threading.Event().wait(.005)
            self.assertEqual(self.runtime._pending_requests, 2)
            stopped.set()
            active.join(1)
            queued.join(1)
            self.assertFalse(active.is_alive() or queued.is_alive())
            self.assertEqual(outcomes, ['cancelled', 'cancelled'])
            self.assertFalse(self.runtime.wait_idle(timeout=.01))
            self.assertFalse(self.context.closed)
        finally:
            release.set()
            active.join(2)
            if queued.ident is not None:
                queued.join(2)
        self.assertTrue(self.runtime.wait_idle(timeout=1))
        self.assertEqual(self.runtime._pending_requests, 0)
        self.assertEqual(self.page.observations, 0)
        self.page.after_goto = None
        self.runtime.snapshot()
        self.assertTrue(self.runtime.wait_idle(timeout=1))

    def test_rejected_full_queue_does_not_leave_an_idle_counter(self):
        with patch.object(self.runtime._requests, 'put_nowait', side_effect=queue.Full):
            self.assert_code('busy', self.runtime.snapshot)
        self.assertTrue(self.runtime.wait_idle(timeout=0))

    def test_shutdown_drains_cancelled_queued_requests_before_reporting_idle(self):
        entered, release = threading.Event(), threading.Event()
        self.page.after_goto = lambda: (entered.set(), release.wait(2))
        outcomes = []

        def invoke(callback):
            try:
                callback()
            except BrowserRuntimeError as error:
                outcomes.append(error.code)

        active = threading.Thread(target=invoke, args=(lambda: self.runtime.navigate('https://example.com/'),))
        queued = threading.Thread(target=invoke, args=(self.runtime.snapshot,))
        closer = threading.Thread(target=self.runtime.close)
        active.start()
        try:
            self.assertTrue(entered.wait(1))
            queued.start()
            deadline = time.monotonic() + 1
            while self.runtime._pending_requests < 2 and time.monotonic() < deadline:
                threading.Event().wait(.005)
            self.assertEqual(self.runtime._pending_requests, 2)
            closer.start()
            self.assertTrue(self.runtime._closing.wait(1))
            self.assertFalse(self.runtime.wait_idle(timeout=0))
        finally:
            release.set()
            for thread in (active, queued, closer):
                if thread.ident is not None:
                    thread.join(2)
        self.assertTrue(self.runtime.wait_idle(timeout=1))
        self.assertEqual(self.runtime._pending_requests, 0)
        self.assertFalse(closer.is_alive())

    def test_closed_persistent_window_is_recreated_on_next_explicit_request(self):
        self.observe()
        self.page.closed = True
        self.context.new_page = Mock(side_effect=RuntimeError("Context closed"))
        replacement = FakeContext()
        self.manager.chromium.launch_persistent_context.return_value = replacement
        result = self.runtime.navigate("https://example.com/search")
        self.assertEqual(result["url"], "https://example.com/search")
        self.assertEqual(self.manager.chromium.launch_persistent_context.call_count, 2)
        self.assertTrue(self.context.closed)
        self.assertFalse(replacement.closed)

    def test_idle_pumps_events_and_unwanted_native_prompts_are_dismissed(self):
        self.observe()
        deadline = time.monotonic()+1
        while self.page.pumps == 0 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertGreater(self.page.pumps, 0)
        download, chooser, dialog = Mock(), Mock(), Mock()
        self.page.handlers["download"](download)
        self.page.handlers["filechooser"](chooser)
        self.page.handlers["dialog"](dialog)
        download.cancel.assert_called_once()
        chooser.set_files.assert_called_once_with([])
        dialog.dismiss.assert_called_once()

    def test_snapshot_size_is_bounded_and_only_approved_search_values_are_exported(self):
        self.page.controls = [control() for _ in range(160)]
        self.page.text = "x"*15000
        snapshot = self.observe()
        self.assertEqual(len(snapshot["controls"]), 120)
        self.assertEqual(len(snapshot["text"]), 12000)
        self.assertTrue(all(item.get('value') == '' for item in snapshot['controls']))

    def test_search_airport_and_date_values_are_observed_but_personal_fields_never_read(self):
        self.page.controls = [
            control(role='combobox', type='text', label='출발지가 어디인가요?', placeholder='', name=''),
            control(type='text', label='목적지가 어디인가요?', placeholder='', name=''),
            control(type='date', label='출발', placeholder='', name=''),
            control(type='password', label='Search password'),
            control(type='date', label='Passport expiry date'),
            control(type='search', label='Name search', autocomplete='name'),
            control(type='email', label='Search email'),
        ]
        self.page.field_values = {index: 'value-'+str(index) for index in range(7)}
        snapshot = self.observe()
        self.assertEqual([item.get('value') for item in snapshot['controls']],
                         ['value-0', 'value-1', 'value-2', None, None, None, None])
        self.assertEqual(self.page.value_reads, [0, 1, 2])

    def test_public_values_update_after_fill_and_are_bounded(self):
        snapshot = self.observe()
        snapshot = self.runtime.act(self.action(snapshot, value='ICN'))
        self.assertEqual(snapshot['controls'][0]['value'], 'ICN')
        self.page.field_values[0] = 'x'*900
        snapshot = self.runtime.snapshot()
        self.assertEqual(len(snapshot['controls'][0]['value']), 512)

    def test_changed_itinerary_field_after_review_invalidates_approval(self):
        self.commit_button()
        self.page.controls.append(control(type='date', label='Departure date', name='departure'))
        self.page.field_values[1] = '2026-12-01'
        snapshot = self.observe()
        action = self.action(snapshot, 'click')
        token = self.gate.request('Approve this test purchase', snapshot, action)
        self.page.field_values[1] = '2026-12-02'
        self.assert_code('stale', lambda: self.runtime.act(action, approval_token=token))
        self.assertEqual(self.page.actions, [])

    def test_shared_classifier_blocks_personal_metadata_even_with_search_role(self):
        for metadata in ({'autocomplete': 'given-name'}, {'label': 'Passport airport'},
                         {'label': '생년월일 검색'}, {'name': 'phoneNumber'}, {'label': '이름 검색'}):
            target = control(id='field', role='searchbox', **metadata)
            self.assertFalse(_public_value_allowed(target, 'https://example.com/', 'Example'))
        self.assertTrue(_public_value_allowed(control(id='field', label='도시 또는 공항 이름'),
                                             'https://example.com/', 'Example'))

    def test_navigation_timeout_keeps_observable_public_destination(self):
        class NavigationTimeoutError(Exception):
            pass
        def timed_out():
            raise NavigationTimeoutError('Page was committed, pending analytics')
        self.page.after_goto = timed_out
        snapshot = self.observe()
        self.assertEqual(snapshot['url'], 'https://example.com/')
        self.assertEqual(snapshot['load_status'], 'partial')
        self.assertTrue(snapshot['controls'])

    def test_navigation_timeout_does_not_report_unrelated_old_page_as_success(self):
        class NavigationTimeoutError(Exception):
            pass
        self.observe()
        self.page.goto = Mock(side_effect=NavigationTimeoutError('Did not navigate'))
        self.assert_code('timeout', lambda: self.runtime.navigate('https://example.com/new-page'))


class ChromeAttachmentTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('agents.web.browser_runtime.PROJECT_DIR', self.directory))
        self.enterContext(patch('socket.getaddrinfo', return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443))]))
        self.enterContext(patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')))
        self.context = FakeContext()
        self.personal = self.context.pages[0]
        self.personal.url = 'https://www.youtube.com/watch?v=personal'
        self.personal.text = 'Existing private tab: must not be observed'
        self.personal.main_frame.media = [{'paused': False}]
        self.personal.close = Mock(side_effect=AssertionError('Must not close personal tab'))
        self.personal.title = Mock(side_effect=AssertionError('Must not observe personal tab'))
        self.personal.on = Mock(side_effect=AssertionError('Must not change personal page policies'))
        self.personal.goto = Mock(side_effect=AssertionError('Must not navigate personal tab'))
        self.context.new_page = Mock(wraps=self.context.new_page)
        self.forbidden_context_calls = []
        for name in ('set_default_timeout', 'set_default_navigation_timeout', 'route',
                     'route_web_socket', 'close'):
            blocked = Mock(side_effect=AssertionError('Must not alter shared context: '+name))
            setattr(self.context, name, blocked)
            self.forbidden_context_calls.append(blocked)
        self.context.on = Mock(wraps=self.context.on)
        self.browser = Mock(contexts=[self.context])
        self.browser.is_connected.return_value = True
        self.browser_handlers = {}
        self.browser.on.side_effect = lambda name, callback: self.browser_handlers.__setitem__(name, callback)
        self.manager = Mock()
        self.manager.chromium.connect_over_cdp.return_value = self.browser
        self.factory = self.enterContext(patch('playwright.sync_api.sync_playwright'))
        self.factory.return_value.start.return_value = self.manager
        self.profile = ChromeProfile(self.directory/'chrome.exe', self.directory/'Chrome User Data',
                                     'Profile 2', 'Synthetic profile', '')
        self.find_profile = self.enterContext(patch('agents.web.browser_runtime.profile_from_settings', return_value=self.profile))
        self.endpoint = self.enterContext(patch('agents.web.browser_runtime.chrome_cdp_endpoint',
                                               return_value='ws://127.0.0.1:12345/devtools/browser/test'))
        self.verify_profile = self.enterContext(patch('agents.web.browser_runtime.verify_context_profile',
            side_effect=lambda context, profile, **kwargs: context.new_page()))
        self.launch_profile = self.enterContext(patch('agents.web.browser_runtime.launch_chrome_profile'))
        self.wait_endpoint = self.enterContext(patch('agents.web.browser_runtime.wait_for_chrome_endpoint',
            return_value='ws://127.0.0.1:23456/devtools/browser/reopened'))
        self.endpoint_listening = self.enterContext(patch('agents.web.browser_runtime.chrome_endpoint_is_listening', return_value=False))
        self.settings = {'browser_profile_name': 'Synthetic profile', 'browser_profile_directory': 'Profile 2',
                         'browser_user_data_dir': str(self.profile.user_data_dir)}
        self.runtime = BrowserRuntime(self.settings)
        self.addCleanup(self.runtime.close)

    def assert_personal_context_untouched(self):
        for method in self.forbidden_context_calls:
            method.assert_not_called()
        self.assertTrue(all(item.args[0] == 'close' for item in self.context.on.call_args_list))
        self.browser.close.assert_not_called()
        self.personal.close.assert_not_called()
        self.personal.title.assert_not_called()
        self.personal.on.assert_not_called()
        self.personal.goto.assert_not_called()
        self.assertEqual(self.personal.observations, 0)
        self.assertEqual(self.personal.pumps, 0)
        self.assertEqual(self.personal.handlers, {})
        self.assertFalse(self.personal.closed)

    def test_default_attachment_verifies_profile_before_task_page_and_disconnects_without_closing_chrome(self):
        self.factory.assert_not_called()

        def verified(context, profile, *, cancelled):
            self.assertIs(context, self.context)
            self.assertIs(profile, self.profile)
            self.assertFalse(cancelled())
            self.context.new_page.assert_not_called()
            return context.new_page()

        self.verify_profile.side_effect = verified
        snapshot = self.runtime.navigate('https://example.com/')
        owned = self.context.pages[-1]
        self.assertEqual(snapshot['url'], 'https://example.com/')
        self.assertNotIn('Existing private tab', snapshot['text'])
        self.find_profile.assert_called_once_with(self.settings)
        self.endpoint.assert_called_once_with(self.profile)
        self.verify_profile.assert_called_once()
        self.assertEqual(self.context.new_page.call_count, 1)
        self.manager.chromium.connect_over_cdp.assert_called_once_with(
            'ws://127.0.0.1:12345/devtools/browser/test', no_defaults=True, timeout=15000)
        self.manager.chromium.launch_persistent_context.assert_not_called()
        self.assertFalse(self.runtime.profile_dir.exists())
        self.assertIn('popup', owned.handlers)
        self.assertTrue(callable(owned.route_handler))
        self.assertEqual(self.runtime._owned_pages, {owned})
        self.assertTrue(self.runtime.close())
        self.assertTrue(owned.closed)
        self.manager.stop.assert_called_once()
        self.assert_personal_context_untouched()
        self.assertEqual(len(set(self.context.threads)), 1)
        self.assertNotIn(threading.get_ident(), self.context.threads)

    def test_profile_mismatch_fails_without_task_page_or_isolated_fallback(self):
        self.verify_profile.side_effect = ChromeProfileError('chrome_profile_mismatch')
        with self.assertRaises(BrowserRuntimeError) as caught:
            self.runtime.snapshot(create=True)
        self.assertEqual(caught.exception.code, 'chrome_profile_mismatch')
        self.assertTrue(self.runtime.close())
        self.context.new_page.assert_not_called()
        self.assertEqual(self.context.pages, [self.personal])
        self.manager.chromium.launch_persistent_context.assert_not_called()
        self.manager.stop.assert_called_once()
        self.assertFalse(self.runtime.profile_dir.exists())
        self.assert_personal_context_untouched()

    def test_cancellation_after_profile_verification_closes_kept_probe_without_public_navigation(self):
        stopped = threading.Event()

        def verified(context, profile, *, cancelled):
            self.assertFalse(cancelled())
            page = context.new_page()
            stopped.set()
            self.assertTrue(cancelled())
            return page

        self.verify_profile.side_effect = verified
        with self.assertRaises(BrowserRuntimeError) as caught:
            self.runtime.snapshot(cancelled=stopped.is_set, create=True)
        self.assertEqual(caught.exception.code, 'cancelled')
        self.assertTrue(self.runtime.close())
        self.context.new_page.assert_called_once()
        self.assertTrue(self.context.pages[-1].closed)
        self.assertEqual(self.context.pages[-1].url, 'about:blank')
        self.manager.chromium.launch_persistent_context.assert_not_called()
        self.manager.stop.assert_called_once()
        self.assert_personal_context_untouched()

    def test_media_and_close_touch_only_owned_task_pages_and_their_popups(self):
        self.runtime.navigate('https://example.com/')
        owned = self.context.pages[-1]
        owned.main_frame.media = [{'paused': False}]
        popup = FakePage(self.context)
        popup.url = 'https://music.youtube.com/'
        popup.main_frame.media = [{'paused': False}]
        self.context.pages.append(popup)
        owned.after_goto = lambda: owned.handlers['popup'](popup)
        self.runtime.navigate('https://www.youtube.com/watch?v=task')
        self.assertEqual(self.runtime._owned_pages, {owned, popup})
        paused = self.runtime.control('pause_media', 'all_media')
        self.assertTrue(paused['ok'])
        self.assertEqual(paused['verified'], 2)
        self.assertTrue(owned.main_frame.media[0]['paused'])
        self.assertTrue(popup.main_frame.media[0]['paused'])
        self.assertFalse(self.personal.main_frame.media[0]['paused'])
        closed = self.runtime.control('close_tab', 'youtube')
        self.assertTrue(closed['ok'])
        self.assertEqual(closed['verified'], 2)
        self.assertTrue(owned.closed and popup.closed)
        self.assertIsNone(self.runtime._page)
        self.assertEqual(self.runtime.control('pause_media', 'all_media')['status'], 'no_target')
        self.assertEqual(self.context.new_page.call_count, 1)
        self.assertTrue(self.runtime.close())
        self.assert_personal_context_untouched()

    def test_read_only_snapshot_and_control_never_start_or_reconnect_chrome(self):
        snapshot = self.runtime.snapshot()
        self.assertEqual((snapshot['status'], snapshot['page_id'], snapshot['controls']), ('no_target', None, []))
        self.assertEqual(self.runtime.control('pause_media', 'all_media')['status'], 'no_target')
        self.factory.assert_not_called()
        self.find_profile.assert_not_called()
        self.endpoint.assert_not_called()
        self.launch_profile.assert_not_called()
        self.wait_endpoint.assert_not_called()
        self.context.new_page.assert_not_called()
        self.assert_personal_context_untouched()

    def test_manual_task_tab_close_invalidates_refs_and_explicit_navigation_opens_one_new_tab(self):
        initial = self.runtime.navigate('https://example.com/')
        old = self.context.pages[-1]
        self.runtime._blocked_navigation = True
        old.close()
        empty = self.runtime.snapshot(create=False)
        self.assertEqual((empty['status'], empty['page_id']), ('no_target', None))
        self.assertEqual(self.runtime._refs, {})
        self.assertFalse(self.runtime._blocked_navigation)
        with self.assertRaises(BrowserRuntimeError) as caught:
            self.runtime.act({'type': 'fill', 'snapshot_id': initial['snapshot_id'],
                              'id': initial['controls'][0]['id'], 'value': 'old action'})
        self.assertEqual(caught.exception.code, 'stale')
        self.assertEqual(self.context.new_page.call_count, 1)
        reopened = self.runtime.navigate('https://example.com/new')
        self.assertNotEqual(reopened['page_id'], initial['page_id'])
        self.assertEqual(reopened['page_id'], self.runtime.snapshot()['page_id'])
        self.assertEqual(self.context.new_page.call_count, 2)
        self.assertEqual(self.manager.chromium.connect_over_cdp.call_count, 1)
        self.verify_profile.assert_called_once()
        self.launch_profile.assert_not_called()
        self.assertEqual(old.actions, [])
        self.assert_personal_context_untouched()

    def test_full_disconnect_reopens_exact_profile_once_only_after_explicit_request(self):
        initial = self.runtime.navigate('https://example.com/')
        old_callback = self.browser_handlers['disconnected']
        self.browser.is_connected.return_value = False
        old_callback()
        self.endpoint.side_effect = ChromeProfileError('chrome_remote_debugging_required')
        replacement = Mock(contexts=[self.context])
        replacement.is_connected.return_value = True
        self.manager.chromium.connect_over_cdp.return_value = replacement
        self.assertEqual(self.runtime.snapshot()['status'], 'no_target')
        self.assertEqual(self.runtime.control('pause_media', 'all_media')['status'], 'no_target')
        self.launch_profile.assert_not_called()
        self.assertEqual(self.manager.chromium.connect_over_cdp.call_count, 1)
        reopened = self.runtime.navigate('https://example.com/reopened')
        self.assertNotEqual(initial['page_id'], reopened['page_id'])
        self.launch_profile.assert_called_once()
        self.assertEqual(self.launch_profile.call_args.args, (self.profile, 'about:blank'))
        self.assertTrue(callable(self.launch_profile.call_args.kwargs['cancelled']))
        self.wait_endpoint.assert_called_once()
        self.assertIs(self.wait_endpoint.call_args.args[0], self.profile)
        self.assertGreater(self.wait_endpoint.call_args.kwargs['timeout'], 0)
        self.assertLessEqual(self.wait_endpoint.call_args.kwargs['timeout'], 8)
        self.assertEqual(self.find_profile.call_count, 2)
        self.assertEqual(self.verify_profile.call_count, 2)
        self.assertTrue(all(item.args[1] is self.profile for item in self.verify_profile.call_args_list))
        self.assertEqual(self.manager.chromium.connect_over_cdp.call_args.args,
                         ('ws://127.0.0.1:23456/devtools/browser/reopened',))
        old_callback()  # A late event from the old browser cannot invalidate the new one.
        self.assertEqual(self.runtime.snapshot()['page_id'], reopened['page_id'])
        self.assertTrue(self.runtime.close())
        replacement.close.assert_not_called()
        self.assert_personal_context_untouched()

    def test_dead_stale_endpoint_gets_one_reopen_then_verified_connection(self):
        self.manager.chromium.connect_over_cdp.side_effect = [RuntimeError('connection refused'), self.browser]
        result = self.runtime.navigate('https://example.com/')
        self.assertEqual(result['url'], 'https://example.com/')
        self.assertEqual(self.manager.chromium.connect_over_cdp.call_count, 2)
        self.endpoint_listening.assert_called_once_with('ws://127.0.0.1:12345/devtools/browser/test')
        self.launch_profile.assert_called_once()
        self.assertEqual(self.launch_profile.call_args.args, (self.profile, 'about:blank'))
        self.wait_endpoint.assert_called_once()
        self.verify_profile.assert_called_once()
        self.assertEqual(self.context.new_page.call_count, 1)
        for item in self.manager.chromium.connect_over_cdp.call_args_list:
            self.assertIs(item.kwargs['no_defaults'], True)
            self.assertGreater(item.kwargs['timeout'], 0)
            self.assertLessEqual(item.kwargs['timeout'], 15000)
        self.assert_personal_context_untouched()

    def test_listening_endpoint_waiting_for_approval_does_not_duplicate_launch_or_connect(self):
        self.manager.chromium.connect_over_cdp.side_effect = RuntimeError('connection not approved')
        self.endpoint_listening.return_value = True
        with self.assertRaises(BrowserRuntimeError) as caught:
            self.runtime.snapshot(create=True)
        self.assertEqual(caught.exception.code, 'chrome_connection_approval_required')
        self.manager.chromium.connect_over_cdp.assert_called_once()
        self.launch_profile.assert_not_called()
        self.wait_endpoint.assert_not_called()
        self.verify_profile.assert_not_called()
        self.context.new_page.assert_not_called()
        self.assert_personal_context_untouched()

    def test_endpoint_wait_timeout_or_cancellation_never_launches_twice_or_navigates(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                stopped = threading.Event()
                runtime = BrowserRuntime(self.settings)
                self.addCleanup(runtime.close)
                self.endpoint.side_effect = ChromeProfileError('chrome_remote_debugging_required')
                self.launch_profile.reset_mock()
                self.wait_endpoint.reset_mock()

                def unavailable(*args, **kwargs):
                    if cancel:
                        stopped.set()
                        self.assertTrue(kwargs['cancelled']())
                        raise ChromeProfileError('cancelled')
                    raise ChromeProfileError('chrome_remote_debugging_required')

                self.wait_endpoint.side_effect = unavailable
                with self.assertRaises(BrowserRuntimeError) as caught:
                    runtime.navigate('https://example.com/', cancelled=stopped.is_set)
                self.assertEqual(caught.exception.code, 'cancelled' if cancel else 'chrome_remote_debugging_required')
                self.assertTrue(runtime.close())
                self.launch_profile.assert_called_once()
                self.wait_endpoint.assert_called_once()
                self.manager.chromium.connect_over_cdp.assert_not_called()
                self.context.new_page.assert_not_called()
                self.verify_profile.assert_not_called()
                self.assert_personal_context_untouched()


class MediaControlScriptTests(unittest.TestCase):
    """Execute the actual fixed JavaScript against synthetic media, not Chrome."""
    def run_script(self, action, media, **changes):
        package = importlib.util.find_spec('playwright')
        node = Path(next(iter(package.submodule_search_locations))) / 'driver' / 'node.exe' if package else None
        if node is None or not node.is_file():
            self.skipTest('Bundled Playwright Node is unavailable')
        harness = r'''
const config = JSON.parse(require('fs').readFileSync(0, 'utf8'));
class Media {
  constructor(value) {
    this.value=value; this._volume=value.percent/100; this._muted=value.muted;
    this.paused=value.paused; this.isConnected=true; this.writes=0; this.playCalls=0; this.pauseCalls=0;
    this.playerCalls=[];
    this.player={setVolume: value=>{this.playerCalls.push('setVolume'); this.volume=value/100; this.muted=false;},
      mute:()=>{this.playerCalls.push('mute'); this.muted=true;},
      unMute:()=>{this.playerCalls.push('unMute'); this.muted=false;}};
  }
  get volume(){return this._volume;}
  set volume(value){this.writes++; if(!this.value.refuseVolume) this._volume=value;}
  get muted(){return this._muted;}
  set muted(value){this.writes++; this._muted=value;}
  closest(selector){return selector==='#movie_player' ? this.player : null;}
  pause(){this.pauseCalls++; this.paused=true;}
  play(){this.playCalls++; this.paused=false; return Promise.resolve();}
}
global.HTMLMediaElement=Media;
global.location={hostname:'www.youtube.com'};
const media=config.media.map(value=>new Media(value));
global.document={querySelectorAll:selector=>{if(selector!=='audio,video') throw Error('Unexpected selector'); return media;}};
const script=eval('('+config.script+')');
const result=script(null, config.options);
process.stdout.write(JSON.stringify({result,
  media:media.map(item=>({percent:item.volume*100,muted:item.muted,paused:item.paused,writes:item.writes,
    playCalls:item.playCalls,pauseCalls:item.pauseCalls,playerCalls:item.playerCalls}))
}));
'''
        result = subprocess.run([str(node), '-e', harness], input=json.dumps({
            'script': MEDIA_CONTROL_SCRIPT, 'media': media,
            'options': {'action': action, 'limit': 64, **changes}}),
            text=True, encoding='utf-8', capture_output=True, timeout=3, check=True)
        return json.loads(result.stdout)

    def test_get_volume_is_read_only_in_actual_script(self):
        result = self.run_script('get_media_volume', [{'percent': 37, 'muted': True, 'paused': True}])
        self.assertEqual(result['result']['verified'], 1)
        self.assertEqual(result['result']['media_levels'][0]['percent'], 37)
        self.assertEqual(result['media'][0]['writes'], 0)
        self.assertEqual(result['media'][0]['playerCalls'], [])

    def test_set_delta_clamps_and_restores_youtube_mute_without_playback(self):
        result = self.run_script('set_media_volume', [
            {'percent': 95, 'muted': True, 'paused': True},
            {'percent': 25, 'muted': False, 'paused': False}], delta=10)
        self.assertEqual(result['result']['verified'], 2)
        self.assertEqual([item['percent'] for item in result['media']], [100, 35])
        self.assertEqual([item['muted'] for item in result['media']], [True, False])
        self.assertEqual([item['paused'] for item in result['media']], [True, False])
        self.assertEqual(result['media'][0]['playerCalls'], ['setVolume', 'mute'])
        self.assertTrue(all(item['playCalls'] == item['pauseCalls'] == 0 for item in result['media']))

    def test_pause_and_play_do_not_wait_inside_the_page(self):
        for action, paused in (('pause_media', False), ('resume_media', True)):
            result = self.run_script(action, [{'percent': 50, 'muted': False, 'paused': paused}])
            self.assertEqual((result['result']['verified'], result['result']['changed']), (1, 1))
            self.assertIs(result['media'][0]['paused'], not paused)

    def test_mute_only_keeps_level_and_refused_level_is_not_verified(self):
        muted = self.run_script('set_media_volume', [{'percent': 41, 'muted': False, 'paused': True}], mute=True)
        self.assertEqual(muted['result']['verified'], 1)
        self.assertEqual(muted['media'][0]['percent'], 41)
        self.assertTrue(muted['media'][0]['muted'])
        self.assertEqual(muted['media'][0]['playerCalls'], ['mute'])
        refused = self.run_script('set_media_volume', [
            {'percent': 41, 'muted': False, 'paused': True, 'refuseVolume': True}], percent=60)
        self.assertEqual(refused['result']['verified'], 0)
        self.assertEqual(refused['result']['failed'], 1)
        self.assertEqual(refused['result']['media_levels'][0]['percent'], 41)


if __name__ == "__main__":
    unittest.main()
