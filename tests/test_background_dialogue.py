"""Voice orchestration plus real job threads, with fake devices/apps/API runners."""

import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agents import task_manager
from conversation.claude_dialogue import RealtimeInterrupted
from tests import test_dialogue_app as dialogue_fixture


PCM_ONE = dialogue_fixture.PCM_ONE
PCM_TWO = dialogue_fixture.PCM_TWO
REAL_MONOTONIC = time.monotonic


class _ControlledRunner:
    """Only Events and a shared lock; nothing external is performed."""
    def __init__(self, gui_gate, hold_gui=False):
        self.gui_gate = gui_gate
        self.hold_gui = hold_gui
        self.lock = threading.Lock()
        self.entries = {}
        self.close = Mock(name='runner_close')

    def __call__(self, request, cancelled, progress):
        entry = {'request': request, 'cancelled': cancelled, 'release': threading.Event(),
                 'gui_acquired': threading.Event(), 'gui_released': threading.Event(),
                 'cancel_observed': threading.Event()}
        with self.lock:
            self.entries[request.id] = entry

        def run():
            progress('테스트 작업 진행 중')
            # Even a failed assertion in the orchestrator cannot leave the
            # production manager's 30-second cleanup waiting for a fake runner.
            for _ in range(400):
                if cancelled():
                    entry['cancel_observed'].set()
                    return {'ok': False, 'status': 'cancelled'}
                if entry['release'].wait(.005):
                    return {'ok': True, 'status': 'completed', 'message': '검증 자료 작성 완료'}
            return {'ok': False, 'status': 'failed', 'reason': 'fixture_deadline'}

        if not self.hold_gui:
            return run()
        try:
            with self.gui_gate.lease(cancelled, timeout=1):
                entry['gui_acquired'].set()
                return run()
        finally:
            entry['gui_released'].set()


class BackgroundDialogueTests(unittest.TestCase):
    # Reuse only fixture methods, not the legacy TestCase's test collection.
    make_microphone = dialogue_fixture.DialogueAppTests.make_microphone
    make_session = dialogue_fixture.DialogueAppTests.make_session
    run_loop = dialogue_fixture.DialogueAppTests.run_loop

    def setUp(self):
        dialogue_fixture.DialogueAppTests.setUp(self)
        self.settings['background_tasks_enabled'] = True
        self.managers = []
        self.runners = []
        self.runner_holds_gui = False
        real_manager = task_manager.TaskManager

        def make_manager(*args, **kwargs):
            manager = real_manager(*args, **kwargs)
            self.managers.append(manager)
            return manager

        def make_runner(settings, client_factory, gui_gate):
            runner = _ControlledRunner(gui_gate, self.runner_holds_gui)
            self.runners.append(runner)
            return runner

        self.patches.enter_context(patch.object(task_manager, 'TaskManager', side_effect=make_manager))
        self.runner_factory = Mock(side_effect=make_runner)
        self.patches.enter_context(patch.dict('sys.modules', {
            'agents.background_tasks': SimpleNamespace(BackgroundTaskRunner=self.runner_factory),
        }))

    @property
    def manager(self):
        return self.managers[0]

    @property
    def runner(self):
        return self.runners[0]

    def wait_for(self, predicate, timeout=1):
        deadline = REAL_MONOTONIC() + timeout
        while REAL_MONOTONIC() < deadline:
            if predicate():
                return
            threading.Event().wait(.005)
        self.fail('Expected background fixture state did not arrive')

    def recognize(self, *texts):
        self.recognizer.transcribe.side_effect = [
            {'accepted': True, 'text': text, 'reason': 'recognized'} for text in texts]

    def submit(self, session, task='검증 자료 작성'):
        response = json.loads(session.execute('start_background_task', json.dumps({'task': task})))
        self.assertTrue(response['ok'], response)
        identifier = response['job']['id']
        self.wait_for(lambda: identifier in self.runner.entries)
        self.assertEqual(self.manager.get(identifier)['status'], 'running')
        return identifier

    def assert_no_inline_apps(self):
        self.live.execute.assert_not_called()
        self.pc.execute.assert_not_called()
        self.desktop.execute.assert_not_called()
        self.documents.execute.assert_not_called()
        self.browser.execute.assert_not_called()

    def assert_sleeping_completion(self, identifiers):
        self.assertFalse(self.control.awake.is_set())
        self.assertFalse(self.control.stop.is_set())
        for identifier in identifiers:
            self.assertEqual(self.manager.get(identifier)['status'], 'running')
            self.assertFalse(self.runner.entries[identifier]['cancelled']())
            self.runner.entries[identifier]['release'].set()
        self.wait_for(lambda: all(self.manager.get(identifier)['status'] == 'completed' for identifier in identifiers))
        self.assertFalse(self.control.awake.is_set())
        self.assertTrue(self.control.requests.empty())

    def test_quick_control_is_done_at_once_without_registering_a_job(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognize('내일 날씨 알려 줘', '종료')
        results = []

        def reply(session, **_):
            self.assertIn('get_weather', [spec['name'] for spec in session.specs])
            self.assertNotIn('launch_app', [spec['name'] for spec in session.specs])
            results.append(json.loads(session.execute('get_weather', '{}')))
            results.append(json.loads(session.execute('launch_app', '{}')))      # not offered, not run
            return '내일은 맑아요.'

        self.reply_behavior = reply
        self.run_loop()
        self.assertEqual(results[0]['source'], 'weather')
        self.assertEqual(results[1]['error'], 'invalid_request')
        self.assertEqual(self.manager.list_jobs()['jobs'], [])
        self.pc.execute.assert_not_called()

    def test_changing_context_stays_out_of_the_cached_instructions(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognize('안녕', '종료')
        self.run_loop()
        settings = self.sessions[0].settings
        self.assertRegex(settings['realtime_context'], r'시각은 20\d\d-')        # Ina knows today's date
        self.assertIn('recent_actual_user_requests', settings['realtime_context'])
        self.assertNotIn('recent_actual_user_requests', settings['realtime_instructions'])
        self.assertNotRegex(settings['realtime_instructions'], r'시각은 20\d\d-')

    def test_job_survives_spoken_standby_and_completion_does_not_wake_or_speak(self):
        identifiers = []
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognize('날씨를 요약해서 자료로 만들어 줘', '종료')

        def reply(session, **kwargs):
            identifiers.append(self.submit(session))
            return '작업을 시작했습니다.'

        self.reply_behavior = reply
        standby = self.control.standby

        def asleep(**kwargs):
            standby(**kwargs)
            self.sessions[0].close.assert_called_once_with()
            self.assert_sleeping_completion(identifiers)

        with patch.object(self.control, 'standby', side_effect=asleep):
            self.run_loop(background=True)
        self.assertEqual(self.sessions[0].reply.call_count, 1)
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')
        self.runner.close.assert_called_once_with()
        self.assert_no_inline_apps()

    def test_out_of_order_job_event_cannot_restore_stale_queued_counts(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognize('자료를 작성해 줘', '종료')

        def reply(session, **kwargs):
            identifier = self.submit(session)
            before = self.control.metric_snapshot()
            self.manager._on_event({'id': identifier, 'status': 'queued', 'running': 0,
                                    'queued': 99, 'finished': 0, 'sequence': 0})
            after = self.control.metric_snapshot()
            for key in ('background_jobs_running', 'background_jobs_queued', 'last_background_job_status'):
                self.assertEqual(after[key], before[key])
            return '진행 중입니다.'

        self.reply_behavior = reply
        self.run_loop()

    def test_job_survives_idle_timeout_without_conversation_cancellation(self):
        clock = [100.0]
        identifiers = []
        self.recognize('보고서를 만들어 줘')

        def record(**_):
            if self.record.call_count == 1:
                return PCM_ONE
            clock[0] += 8
            return None

        self.record.side_effect = record
        self.reply_behavior = lambda session, **_: identifiers.append(self.submit(session)) or '진행 중입니다.'
        standby = self.control.standby

        def asleep(**kwargs):
            standby(**kwargs)
            self.assert_sleeping_completion(identifiers)

        with patch('conversation.dialogue_app.time.monotonic', side_effect=lambda: clock[0]), \
                patch.object(self.control, 'standby', side_effect=asleep):
            self.run_loop()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'idle')
        self.assertEqual(self.sessions[0].reply.call_count, 1)
        self.logger.error.assert_not_called()

    def test_barge_in_interrupts_voice_but_not_already_submitted_job(self):
        identifiers = []
        self.record.side_effect = [PCM_ONE, PCM_TWO, PCM_ONE]
        self.recognize('자료를 만들어 줘', '계속 진행 중이야?', '종료')

        def reply(session, **kwargs):
            if session.reply.call_count == 1:
                identifiers.append(self.submit(session))
                self.microphones[0].on_speech_start()
                self.assertFalse(self.runner.entries[identifiers[0]]['cancelled']())
                raise RealtimeInterrupted('synthetic voice interruption')
            state = json.loads(session.execute('get_background_task', json.dumps({'task_id': identifiers[0]})))
            self.assertEqual(state['status'], 'running')
            self.assertFalse(state['job']['cancel_requested'])
            return '작업은 계속 진행 중입니다.'

        self.reply_behavior = reply
        standby = self.control.standby

        def asleep(**kwargs):
            standby(**kwargs)
            self.assert_sleeping_completion(identifiers)

        with patch.object(self.control, 'standby', side_effect=asleep):
            self.run_loop()
        self.sessions[0].interrupt.assert_called_once_with()
        self.assertEqual(self.sessions[0].reply.call_count, 2)
        self.assertEqual(self.control.metric_snapshot()['barge_in_count'], 1)
        self.assertEqual(self.manager.get(identifiers[0])['status'], 'completed')

    def test_second_wake_creates_independent_job_with_new_actual_user_request(self):
        identifiers = []
        self.record.side_effect = [PCM_ONE, PCM_TWO, PCM_ONE, PCM_TWO]
        actual_requests = ('첫 번째 자료를 정리해 줘', '두 번째 자료를 정리해 줘')
        self.recognize(actual_requests[0], '종료', actual_requests[1], '종료')
        # Identical delegated descriptions across turns must not deduplicate
        # separate user requests or overwrite earlier job authorization.
        self.reply_behavior = lambda session, **_: identifiers.append(self.submit(session, '자료 정리')) or '시작했습니다.'
        standby = self.control.standby
        sleeps = []

        def next_wake(**kwargs):
            standby(**kwargs)
            sleeps.append(True)
            if len(sleeps) == 1:
                self.assertEqual(self.manager.get(identifiers[0])['status'], 'running')
                self.assertFalse(self.runner.entries[identifiers[0]]['cancelled']())
                self.assertTrue(self.control.request_wake('voice'))
            else:
                self.assertEqual(len(identifiers), 2)
                self.assertNotEqual(*identifiers)
                self.assertEqual([self.runner.entries[identifier]['request'].user_request for identifier in identifiers],
                                 list(actual_requests))
                self.assert_sleeping_completion(identifiers)

        with patch.object(self.control, 'standby', side_effect=next_wake):
            self.run_loop()
        self.assertEqual(len(self.sessions), 2)
        self.assertTrue(all(session.reply.call_count == 1 for session in self.sessions))
        self.assertEqual(len(self.runner.entries), 2)

    def test_status_and_cancel_are_responsive_while_job_owns_gui(self):
        self.runner_holds_gui = True
        identifiers = []
        queried = []
        self.record.side_effect = [PCM_ONE, PCM_TWO, PCM_ONE, PCM_TWO]
        self.recognize('자료를 만들어 줘', '1번 작업 상태 알려줘', '1번 작업 취소해', '종료')

        def reply(session, **kwargs):
            if session.reply.call_count == 1:
                identifiers.append(self.submit(session))
                self.assertTrue(self.runner.entries[identifiers[0]]['gui_acquired'].wait(1))
            elif session.reply.call_count == 2:
                started = REAL_MONOTONIC()
                queried.append(json.loads(session.execute('list_background_tasks', '{}')))
                queried.append(json.loads(session.execute('get_background_task', '{"task_id":"1"}')))
                self.assertLess(REAL_MONOTONIC()-started, .2)
                self.assertEqual(queried[-1]['status'], 'running')
                self.assertFalse(self.runner.entries[identifiers[0]]['gui_released'].is_set())
            else:
                cancelled = json.loads(session.execute('cancel_background_task', '{"task_id":"1"}'))
                self.assertTrue(cancelled['ok'])
                self.assertTrue(cancelled['job']['cancel_requested'])
                self.wait_for(lambda: self.manager.get(identifiers[0])['status'] == 'cancelled')
            return '확인했습니다.'

        self.reply_behavior = reply
        self.run_loop()
        self.assertEqual(len(self.runner.entries), 1)
        self.assertTrue(self.runner.entries[identifiers[0]]['gui_released'].is_set())
        self.assertEqual(self.manager.get(identifiers[0])['status'], 'cancelled')
        self.assert_no_inline_apps()

    def test_completion_notice_while_awake_disables_tools_and_preserves_idle_deadline(self):
        clock = [100.0]
        identifiers = []
        waits = []
        notices = []
        self.recognize('자료를 만들어 줘')

        def record(**kwargs):
            waits.append(kwargs['wait_seconds'])
            if len(waits) == 1:
                return PCM_ONE
            if len(waits) == 2:
                self.runner.entries[identifiers[0]]['release'].set()
                self.wait_for(lambda: self.manager.get(identifiers[0])['status'] == 'completed')
                clock[0] = 106.0
                return None
            if len(waits) == 3:
                clock[0] = 107.1
                return None
            raise AssertionError('Completion notice reset the idle deadline')

        def reply(session, **kwargs):
            if session.reply.call_count == 1:
                identifiers.append(self.submit(session))
                return '시작했습니다.'
            notices.append(kwargs)
            self.assertIs(kwargs.get('allow_tools'), False)
            self.assertIn(identifiers[0], kwargs['text'])
            self.assertNotIn('audio', kwargs)
            rejected = json.loads(session.execute('start_background_task', '{"task":"unauthorized followup"}'))
            self.assertEqual(rejected['error'], 'user_request_required')
            clock[0] += .5
            return '자료 작성이 완료되었습니다.'

        self.record.side_effect = record
        self.reply_behavior = reply
        with patch('conversation.dialogue_app.time.monotonic', side_effect=lambda: clock[0]):
            self.run_loop()
        self.assertEqual(len(notices), 1)
        self.assertEqual(len(waits), 3)
        self.assertAlmostEqual(waits[-1], .5)
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'idle')
        self.recognizer.transcribe.assert_called_once()
        self.assertEqual(len(self.runner.entries), 1)
        self.logger.error.assert_not_called()

    def test_process_stop_cancels_running_and_queued_jobs_and_closes_runner(self):
        identifiers = []
        self.record.side_effect = [PCM_ONE]
        self.recognize('첫째 둘째 셋째 자료를 각각 만들어 줘')

        def reply(session, **kwargs):
            identifiers.append(self.submit(session, '첫째 자료'))
            identifiers.append(self.submit(session, '둘째 자료'))
            queued = json.loads(session.execute('start_background_task', '{"task":"셋째 자료"}'))
            self.assertEqual(queued['status'], 'queued')
            identifiers.append(queued['job']['id'])
            self.control.stop.set()
            return '세 작업을 등록했습니다.'

        self.reply_behavior = reply
        self.run_loop()
        self.assertEqual([self.manager.get(identifier)['status'] for identifier in identifiers], ['cancelled']*3)
        self.assertEqual(len(self.runner.entries), 2)
        self.assertTrue(all(entry['cancel_observed'].is_set() for entry in self.runner.entries.values()))
        self.runner.close.assert_called_once_with()
        self.client.close.assert_called_once_with()
        self.assertEqual(self.sessions[0].reply.call_count, 1)


if __name__ == '__main__':
    unittest.main()
