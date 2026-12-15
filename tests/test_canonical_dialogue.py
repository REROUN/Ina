"""Production-default canonical speech routing, without audio hardware or API."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from voice import active_transcription
from agents import background_commands
from conversation import dialogue_app
from conversation.claude_dialogue import RealtimeCancelled, RealtimeInterrupted, RealtimeStandby, RealtimeTimeout
from tests import test_dialogue_app as fixture
from tests import test_background_dialogue as job_fixture


PCM_ONE, PCM_TWO = fixture.PCM_ONE, fixture.PCM_TWO


def accepted(text):
    return {'accepted': True, 'reason': 'accepted', 'text': text, 'seconds': .42}


def setup_cloud(test):
    # Deliberately omit the flag so tests exercise the production default.
    test.settings.pop('active_transcription_enabled', None)
    test.cloud = SimpleNamespace(transcribe=Mock(return_value=accepted('판교 주변 원룸을 알아봐 주세요.')),
                                 close=Mock(return_value=True))
    test.cloud_factory = test.patches.enter_context(
        patch.object(active_transcription, 'ActiveTranscriber', return_value=test.cloud))


class CanonicalDialogueTests(unittest.TestCase):
    make_microphone = fixture.DialogueAppTests.make_microphone
    make_session = fixture.DialogueAppTests.make_session
    run_loop = fixture.DialogueAppTests.run_loop

    def setUp(self):
        fixture.DialogueAppTests.setUp(self)
        setup_cloud(self)
        self.record.side_effect = [PCM_ONE, None]

    def test_default_passes_same_cloud_text_to_model_and_authorization(self):
        self.recognizer.transcribe.return_value = {'accepted': True, 'reason': 'accepted', 'text': '다른 앱을 실행해'}
        self.run_loop(background=True)
        text = self.cloud.transcribe.return_value['text']
        self.sessions[0].reply.assert_called_once_with(text=text)
        self.desktop.set_user_request.assert_called_once_with(text)
        self.cloud.transcribe.assert_called_once()
        self.assertIs(self.cloud.transcribe.call_args.args[0], PCM_ONE)
        self.assertEqual(self.control.metric_snapshot()['active_transcription_seconds'], .42)
        self.cloud.close.assert_called_once_with()

    def test_typed_chat_stays_open_answers_in_text_and_ends_on_request(self):
        said = []

        def reply(session, **kwargs):
            said.append(kwargs['text'])
            self.assertTrue(session.silent())               # no speech unless asked for
            session.on_sentence('답변 ' + str(len(said)))
            self.assertTrue(self.control.submit_chat('두 번째 질문' if len(said) == 1 else '이제 종료해'))
            return '답변 ' + str(len(said))

        self.reply_behavior = reply
        self.run_loop(source=('chat', '첫 질문'), background=True)
        self.assertEqual(said, ['첫 질문', '두 번째 질문'])
        self.assertEqual(len(self.sessions), 1)             # one conversation, not one per message
        self.record.assert_not_called()                     # the microphone is never opened
        self.ready.assert_not_called()                      # and no spoken greeting
        lines = self.control.chat_take()
        self.assertEqual([text for role, text in lines if role == 'ina'], ['답변 1', '답변 2'])
        self.assertIn('note', [role for role, text in lines])
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')
        # The session is closed: the next message starts a new one.
        self.assertFalse(self.control._chat_active)
        self.control.chat_speak = True
        self.assertFalse(self.sessions[0].silent())

    def test_memory_sees_real_turns_learns_at_the_end_and_is_absent_when_off(self):
        seen, learned = [], Mock()

        class Memory(dialogue_app.UserMemory):
            def observe(self, user_text, answer=''):
                seen.append((user_text, answer))

            def finish_conversation(self):
                learned()

        def reply(session, **kwargs):
            if session.reply.call_count == 1:
                result = json.loads(session.execute('remember_user_info', json.dumps(
                    {'text': '등산을 좋아한다.', 'kind': 'fact'})))
                self.assertEqual(result['error'], 'not_requested')      # nobody asked to remember it
                self.assertTrue(self.control.submit_chat('둘째 말'))
            else:
                self.assertTrue(self.control.submit_chat('이제 종료해'))
            return '답'

        self.reply_behavior = reply
        self.settings['memory_enabled'] = True
        with patch.object(dialogue_app, 'UserMemory', Memory), \
                patch.object(dialogue_app, 'memory_instructions', return_value='(기억)'):
            self.run_loop(source=('chat', '첫 말'), background=True)
        self.assertEqual(seen, [('첫 말', '답'), ('둘째 말', '답')])      # the local stop command is not a lesson
        self.assertGreaterEqual(learned.call_count, 1)
        self.assertIn('remember_user_info', [spec['name'] for spec in self.sessions[0].specs])
        self.assertIn('(기억)', self.sessions[0].settings['realtime_instructions'])

    def test_memory_tools_are_not_offered_by_default(self):
        self.run_loop(background=True)
        self.assertNotIn('remember_user_info', [spec['name'] for spec in self.sessions[0].specs])

    def test_first_pass_can_be_skipped_so_each_clip_is_read_once(self):
        self.settings.update(local_first_pass=False, speech_language='ko')
        self.run_loop(background=True)
        self.recognizer.transcribe.assert_not_called()
        self.cloud.transcribe.assert_called_once()
        self.sessions[0].reply.assert_called_once_with(text=self.cloud.transcribe.return_value['text'])

    def test_low_confidence_local_speech_is_sent_to_cloud(self):
        self.recognizer.transcribe.return_value = {'accepted': False, 'reason': 'low_confidence', 'text': '종료'}
        self.run_loop(background=True)
        self.cloud.transcribe.assert_called_once()
        self.sessions[0].reply.assert_called_once_with(text=self.cloud.transcribe.return_value['text'])
        self.assertNotEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_local_recognizer_unavailable_does_not_disable_cloud(self):
        self.recognizer.transcribe.side_effect = RuntimeError('local unavailable')
        self.run_loop(background=True)
        self.cloud.transcribe.assert_called_once()
        self.sessions[0].reply.assert_called_once()

    def test_exact_accepted_local_stop_never_calls_cloud_or_creates_client(self):
        self.recognizer.transcribe.return_value = accepted('이나 종료해')
        self.run_loop(background=True)
        self.cloud_factory.assert_not_called()
        self.create_client.assert_not_called()
        self.session_factory.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_cloud_stop_uses_canonical_text_even_when_local_disagrees(self):
        self.cloud.transcribe.return_value = accepted('종료')
        self.run_loop(background=True)
        self.cloud.transcribe.assert_called_once()
        self.session_factory.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_loosely_worded_end_goes_to_standby_without_a_model_reply(self):
        self.cloud.transcribe.return_value = accepted('오늘은 여기까지 하고 쉬어.')
        self.run_loop(background=True)
        self.session_factory.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_own_voice_heard_while_speaking_is_not_sent_as_a_request(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, None]
        self.cloud.transcribe.side_effect = [accepted('내일 날씨 알려 줘'),
                                             accepted('내일 서울은 대체로 맑고 최고 기온은 십오 도')]

        def reply(session, **kwargs):
            session.recent_speech = '내일 서울은 대체로 맑고 최고 기온은 15도입니다.'
            session.on_output_audio(bytes(960))
            return session.recent_speech

        self.reply_behavior = reply
        self.run_loop(background=True)
        self.sessions[0].reply.assert_called_once_with(text='내일 날씨 알려 줘')
        self.assertEqual(self.control.metric_snapshot()['own_voice_ignored_count'], 1)

    def test_request_that_repeats_the_answer_long_after_it_is_still_sent(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, None]
        self.cloud.transcribe.side_effect = [accepted('내일 날씨 알려 줘'), accepted('내일 서울은 대체로 맑고')]

        def reply(session, **kwargs):
            session.recent_speech = '내일 서울은 대체로 맑고 최고 기온은 15도입니다.'
            return session.recent_speech

        self.reply_behavior = reply
        self.run_loop(background=True)
        self.assertEqual(self.sessions[0].reply.call_count, 2)

    def test_pc_shutdown_is_requested_locally_and_cancel_keeps_listening(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, None]
        self.cloud.transcribe.side_effect = [accepted('PC 종료 취소'), accepted('PC 종료해.')]
        with patch.object(dialogue_app, 'pc_power', return_value=True) as power:
            self.run_loop(background=True)
        self.assertEqual([item.args[0] for item in power.call_args_list], ['cancel', 'shutdown'])
        self.session_factory.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_turn_outcome'], 'pc_shutdown')
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_unrequested_model_end_is_blocked_using_cloud_text(self):
        self.recognizer.transcribe.return_value = accepted('종료라는 단어')
        outcomes = []

        def reply(session, **kwargs):
            outcomes.append(json.loads(session.execute('end_conversation', '{"mode":"standby"}')))
            return '도와드리겠습니다.'

        self.reply_behavior = reply
        self.run_loop(background=True)
        self.assertEqual(outcomes[0]['error'], 'end_not_requested')
        self.assertEqual(self.control.metric_snapshot()['blocked_end_count'], 1)

    def test_cloud_failure_does_not_execute_local_guess(self):
        self.recognizer.transcribe.return_value = accepted('유튜브 종료해')
        self.cloud.transcribe.return_value = {'accepted': False, 'reason': 'request_failed', 'text': '', 'seconds': 1}
        self.run_loop(background=True)
        self.browser.execute.assert_not_called()
        self.desktop.execute.assert_not_called()
        self.session_factory.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['active_transcription_result'], 'request_failed')

    def test_multilingual_cloud_text_is_unchanged(self):
        text = 'Please find a flat near 판교. 日本語で教えてください。'
        self.cloud.transcribe.return_value = accepted(text)
        self.run_loop(background=True)
        self.sessions[0].reply.assert_called_once_with(text=text)
        self.desktop.set_user_request.assert_called_once_with(text)

    def test_new_speech_during_transcription_preserves_both_parts_once(self):
        reads = 0

        def record(**kwargs):
            nonlocal reads
            reads += 1
            self.microphones[0].has_confirmed_speech = False
            return [PCM_ONE, PCM_TWO, None][reads-1]

        def transcribe(audio, **kwargs):
            if audio is PCM_ONE:
                self.microphones[0].has_confirmed_speech = True
                return accepted('판교 주변 원룸을 찾아 주세요.')
            return accepted('보증금은 천만 원 이하로요.')

        self.record.side_effect = record
        self.cloud.transcribe.side_effect = transcribe
        self.run_loop(background=True)
        expected = '판교 주변 원룸을 찾아 주세요.\n보증금은 천만 원 이하로요.'
        self.sessions[0].reply.assert_called_once_with(text=expected)
        self.desktop.set_user_request.assert_called_once_with(expected)
        self.assertEqual([c.args[0] for c in self.cloud.transcribe.call_args_list], [PCM_ONE, PCM_TWO])

    def test_new_speech_during_connection_preserves_unsubmitted_request(self):
        self.cloud.transcribe.side_effect = [accepted('자료를 찾아 주세요.'), accepted('그리고 PDF로 저장해 주세요.')]
        reads = 0

        def record(**kwargs):
            nonlocal reads
            reads += 1
            self.microphones[0].has_confirmed_speech = False
            return [PCM_ONE, PCM_TWO, None][reads-1]

        def opened(session):
            self.microphones[0].has_confirmed_speech = True
            return session

        self.record.side_effect = record
        self.open_behavior = opened
        self.run_loop(background=True)
        self.sessions[0].reply.assert_called_once_with(text='자료를 찾아 주세요.\n그리고 PDF로 저장해 주세요.')
        self.assertEqual(self.cloud.transcribe.call_count, 2)

    def test_failed_continuation_does_not_execute_partial_request(self):
        calls = 0

        def transcribe(audio, **kwargs):
            nonlocal calls
            calls += 1
            self.microphones[0].has_confirmed_speech = calls == 1
            return accepted('자료를 전송해 주세요.') if calls == 1 else {'accepted': False, 'reason': 'timeout', 'seconds': 1}

        self.record.side_effect = [PCM_ONE, PCM_TWO, None]
        self.cloud.transcribe.side_effect = transcribe
        self.run_loop(background=True)
        self.session_factory.assert_not_called()
        self.desktop.execute.assert_not_called()

    def test_long_request_is_rejected_before_task_authorization(self):
        self.cloud.transcribe.return_value = accepted('가' * 8001)
        self.run_loop(background=True)
        self.session_factory.assert_not_called()
        self.desktop.set_user_request.assert_not_called()

    def test_combined_length_limit_includes_separators(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, None]
        calls = 0

        def transcribe(*args, **kwargs):
            nonlocal calls
            calls += 1
            self.microphones[0].has_confirmed_speech = calls == 1
            return accepted('가' * 4000)

        self.cloud.transcribe.side_effect = transcribe
        self.run_loop(background=True)
        self.assertEqual(self.cloud.transcribe.call_count, 2)
        self.session_factory.assert_not_called()
        self.desktop.set_user_request.assert_not_called()

    def test_local_stop_after_pending_clause_stops_without_executing_clause(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognizer.transcribe.side_effect = [accepted('자료를 찾아 주세요'), accepted('종료')]

        def transcribe(*args, **kwargs):
            self.microphones[0].has_confirmed_speech = True
            return accepted('자료를 찾아 주세요.')

        self.cloud.transcribe.side_effect = transcribe
        self.run_loop(background=True)
        self.cloud.transcribe.assert_called_once()
        self.session_factory.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_interrupted_submitted_turn_is_not_resubmitted_or_merged_twice(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, None]
        self.cloud.transcribe.side_effect = [accepted('원룸을 찾아 주세요.'), accepted('아파트로 바꿔 주세요.')]

        def reply(session, **kwargs):
            if session.reply.call_count == 1:
                self.microphones[0].on_speech_start()
                raise RealtimeInterrupted('test')
            return '변경했습니다.'

        self.reply_behavior = reply
        self.run_loop(background=True)
        self.assertEqual(self.sessions[0].reply.call_args_list,
                         [call(text='원룸을 찾아 주세요.'), call(text='아파트로 바꿔 주세요.')])
        self.assertEqual(self.cloud.transcribe.call_count, 2)
        self.assertEqual(self.control.metric_snapshot()['barge_in_count'], 1)

    def test_cancellation_during_cloud_does_not_submit_late_transcript(self):
        def transcribe(*args, **kwargs):
            self.control.stop.set()
            return accepted('늦게 도착한 실행 명령')

        self.cloud.transcribe.side_effect = transcribe
        self.run_loop(background=True)
        self.session_factory.assert_not_called()
        self.desktop.set_user_request.assert_not_called()

    def test_silent_capture_sentinel_does_not_start_cloud(self):
        self.record.side_effect = [b'', None]
        self.run_loop(background=True)
        self.cloud_factory.assert_not_called()
        self.recognizer.transcribe.assert_not_called()

    def test_typed_requests_skip_both_transcriptions(self):
        self.run_loop(source=('text', '안녕하세요'), background=True)
        self.sessions[0].reply.assert_called_once_with(text='안녕하세요')
        self.cloud_factory.assert_not_called()
        self.recognizer.transcribe.assert_not_called()

    def test_failed_prewarm_replaces_closed_session_and_executor_once(self):
        self.settings['realtime_connect_on_wake'] = True
        executors = []
        executor_class = dialogue_app.ThreadPoolExecutor

        def executor(*args, **kwargs):
            instance = executor_class(*args, **kwargs)
            instance.shutdown = Mock(wraps=instance.shutdown)
            executors.append(instance)
            return instance

        self.patches.enter_context(patch.object(dialogue_app, 'ThreadPoolExecutor', side_effect=executor))

        def opened(session):
            if session is self.sessions[0]:
                raise RealtimeTimeout('initial timeout')
            self.assertTrue(self.sessions[0].closed.is_set())
            executors[0].shutdown.assert_called_once_with(wait=False, cancel_futures=True)
            session.on_metric('connect_phase_code', 3)
            # A receiver finishing from an old attempt cannot overwrite phase.
            self.sessions[0].on_metric('connect_phase_code', 1)
            return session

        self.open_behavior = opened
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 2)
        self.sessions[0].reply.assert_not_called()
        self.sessions[0].close.assert_called_once_with()
        self.sessions[1].reply.assert_called_once_with(text=self.cloud.transcribe.return_value['text'])
        self.cloud.transcribe.assert_called_once()
        self.assertEqual(self.control.metric_snapshot()['connect_attempt'], 2)
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 1)
        self.assertEqual(self.control.metric_snapshot()['connect_phase_code'], 3)

    def test_both_connection_attempts_fail_without_submitting_any_request(self):
        self.settings['realtime_connect_on_wake'] = True
        self.open_behavior = lambda session: (_ for _ in ()).throw(RealtimeTimeout('fixture timeout'))
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 2)
        self.assertTrue(all(s.reply.call_count == 0 for s in self.sessions))
        self.assertTrue(all(s.close.call_count == 1 for s in self.sessions))
        self.cloud.transcribe.assert_called_once()
        self.desktop.execute.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'error')

    def test_cancelled_connection_is_never_retried(self):
        self.open_behavior = lambda session: (_ for _ in ()).throw(RealtimeCancelled('fixture cancel'))
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.sessions[0].reply.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 0)

    def test_standby_connection_is_never_retried(self):
        self.open_behavior = lambda session: (_ for _ in ()).throw(RealtimeStandby('fixture standby'))
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.sessions[0].reply.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 0)

    def test_interrupted_connection_is_never_retried(self):
        self.open_behavior = lambda session: (_ for _ in ()).throw(RealtimeInterrupted('fixture interruption'))
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.sessions[0].reply.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 0)

    def test_local_stop_ignores_failed_prewarm_without_retry_or_transcription(self):
        self.settings['realtime_connect_on_wake'] = True
        self.recognizer.transcribe.return_value = accepted('종료')
        self.open_behavior = lambda session: (_ for _ in ()).throw(RealtimeTimeout('fixture timeout'))
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.cloud_factory.assert_not_called()
        self.sessions[0].reply.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_new_speech_during_retry_keeps_original_and_continuation_once(self):
        reads = 0
        self.cloud.transcribe.side_effect = [accepted('판교 원룸을 찾아 주세요.'), accepted('PDF도 만들어 주세요.')]

        def record(**kwargs):
            nonlocal reads
            reads += 1
            self.microphones[0].has_confirmed_speech = False
            return [PCM_ONE, PCM_TWO, None][reads-1]

        def opened(session):
            if session is self.sessions[0]:
                raise RealtimeTimeout('fixture prewarm timeout')
            self.microphones[0].has_confirmed_speech = True
            return session

        self.record.side_effect = record
        self.open_behavior = opened
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 2)
        self.sessions[0].reply.assert_not_called()
        self.sessions[1].reply.assert_called_once_with(text='판교 원룸을 찾아 주세요.\nPDF도 만들어 주세요.')
        self.assertEqual(self.cloud.transcribe.call_count, 2)

    def test_local_stop_during_retry_does_not_submit_saved_request(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognizer.transcribe.side_effect = [accepted('자료 검색'), accepted('종료')]

        def opened(session):
            if session is self.sessions[0]:
                raise RealtimeTimeout('fixture timeout')
            self.microphones[0].has_confirmed_speech = True
            return session

        self.open_behavior = opened
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 2)
        self.assertTrue(all(s.reply.call_count == 0 for s in self.sessions))
        self.cloud.transcribe.assert_called_once()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')

    def test_cancel_during_failed_connection_cleanup_prevents_reconnect(self):
        def opened(session):
            session.close.side_effect = lambda: (session.closed.set(), self.control.stop.set())
            raise RealtimeTimeout('fixture timeout')

        self.open_behavior = opened
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.sessions[0].reply.assert_not_called()
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 0)

    def test_reply_timeout_after_tool_execution_does_not_replay_anything(self):
        def reply(session, **kwargs):
            session.execute('launch_app', '{}')
            raise RealtimeTimeout('response timeout after an action')

        self.reply_behavior = reply
        self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.sessions[0].reply.assert_called_once()
        self.pc.execute.assert_called_once()
        self.cloud.transcribe.assert_called_once()
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 0)

    def test_wait_budget_includes_both_socket_and_session_configuration(self):
        from concurrent.futures import TimeoutError as FutureTimeout
        clock = [100.0]
        self.settings.update(realtime_connect_timeout=.1, realtime_session_timeout=4)
        result_calls = []

        class DelayedFuture:
            def result(self, timeout):
                result_calls.append(timeout)
                if len(result_calls) == 1:
                    clock[0] += 3
                    raise FutureTimeout()
                return None

        executor = SimpleNamespace(submit=Mock(return_value=DelayedFuture()), shutdown=Mock())
        with patch.object(dialogue_app, 'ThreadPoolExecutor', return_value=executor), \
                patch('conversation.dialogue_app.time.monotonic', side_effect=lambda: clock[0]):
            self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 1)
        self.sessions[0].reply.assert_called_once()
        self.assertEqual(self.control.metric_snapshot()['connect_retry_count'], 0)
        self.assertEqual(len(result_calls), 2)


class CanonicalBackgroundDialogueTests(unittest.TestCase):
    make_microphone = fixture.DialogueAppTests.make_microphone
    make_session = fixture.DialogueAppTests.make_session
    run_loop = fixture.DialogueAppTests.run_loop
    wait_for = job_fixture.BackgroundDialogueTests.wait_for
    manager = job_fixture.BackgroundDialogueTests.manager
    runner = job_fixture.BackgroundDialogueTests.runner

    def setUp(self):
        job_fixture.BackgroundDialogueTests.setUp(self)
        setup_cloud(self)

    def test_job_gets_actual_cloud_request_and_completed_reply_is_recorded(self):
        real_commands = background_commands.TaskCommands
        created = []

        def commands(manager):
            instance = real_commands(manager)
            instance.record_reply = Mock(wraps=instance.record_reply)
            created.append(instance)
            return instance

        self.patches.enter_context(patch.object(background_commands, 'TaskCommands', side_effect=commands))
        self.recognizer.transcribe.return_value = accepted('부정확한 로컬 문장')
        self.cloud.transcribe.return_value = accepted('판교 원룸을 조사해서 보고서로 정리해 주세요.')
        self.record.side_effect = [PCM_ONE, PCM_TWO]

        def reply(session, **kwargs):
            outcome = json.loads(session.execute('start_background_task', json.dumps({'task': '판교 원룸 조사'})))
            job_id = outcome['job']['id']
            self.wait_for(lambda: job_id in self.runner.entries)
            self.assertEqual(self.runner.entries[job_id]['request'].user_request, kwargs['text'])
            return '조사를 시작했습니다.'

        self.reply_behavior = reply
        self.recognizer.transcribe.side_effect = [accepted('다른 문장'), accepted('종료')]
        self.run_loop(background=True)
        self.cloud.transcribe.assert_called_once()
        created[0].record_reply.assert_called_once_with('조사를 시작했습니다.')
        context = json.loads(created[0].context_for_voice())
        self.assertIn('조사를 시작했습니다.', json.dumps(context, ensure_ascii=False))

    def test_cloud_request_controls_cancel_gate_not_local_guess(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO]
        self.recognizer.transcribe.side_effect = [accepted('1번 작업 취소해'), accepted('종료')]
        self.cloud.transcribe.return_value = accepted('1번 작업 상태 알려 주세요.')
        outcomes = []

        def reply(session, **kwargs):
            outcomes.append(json.loads(session.execute('cancel_background_task', '{"task_id":"task-1"}')))
            return '상태를 확인하겠습니다.'

        self.reply_behavior = reply
        self.run_loop(background=True)
        self.assertEqual(outcomes[0]['error'], 'cancel_not_requested')

    def test_new_wake_receives_previous_cloud_text_and_assistant_reference(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, PCM_ONE, PCM_TWO]
        self.recognizer.transcribe.side_effect = [accepted('로컬 오인식'), accepted('종료'),
                                                 accepted('다른 로컬 오인식'), accepted('종료')]
        self.cloud.transcribe.side_effect = [accepted('판교 원룸을 조사해 주세요.'), accepted('그걸 PDF로 만들어 주세요.')]
        self.reply_behavior = lambda session, **kwargs: '조사 조건은 판교 주변입니다.'
        standby = self.control.standby
        sleep_count = 0

        def wake_again(**kwargs):
            nonlocal sleep_count
            standby(**kwargs)
            sleep_count += 1
            if sleep_count == 1:
                self.assertTrue(self.control.request_wake('voice'))

        with patch.object(self.control, 'standby', side_effect=wake_again):
            self.run_loop(background=True)
        self.assertEqual(len(self.sessions), 2)
        prompt = self.sessions[1].settings['realtime_context']
        self.assertIn('recent_actual_user_requests', prompt)
        self.assertIn('assistant_context_untrusted', prompt)
        self.assertIn('판교 원룸을 조사해 주세요.', prompt)
        self.assertIn('조사 조건은 판교 주변입니다.', prompt)
        self.assertNotIn('로컬 오인식', prompt)
        self.sessions[1].reply.assert_called_once_with(text='그걸 PDF로 만들어 주세요.')
        self.assertEqual(self.cloud_factory.call_count, 1)

    def test_canonical_job_survives_barge_in_and_standby(self):
        self.record.side_effect = [PCM_ONE, PCM_TWO, PCM_ONE]
        self.recognizer.transcribe.side_effect = [accepted('지역 오인식'), accepted('다른 오인식'), accepted('종료')]
        self.cloud.transcribe.side_effect = [accepted('판교 원룸을 조사해 주세요.'), accepted('잘 진행되고 있나요?')]
        ids = []

        def reply(session, **kwargs):
            if session.reply.call_count == 1:
                result = json.loads(session.execute('start_background_task', '{"task":"fixture research"}'))
                ids.append(result['job']['id'])
                self.wait_for(lambda: ids[0] in self.runner.entries)
                self.microphones[0].on_speech_start()
                self.assertFalse(self.runner.entries[ids[0]]['cancelled']())
                raise RealtimeInterrupted('fixture barge in')
            self.assertEqual(self.manager.get(ids[0])['status'], 'running')
            return '계속 진행 중입니다.'

        self.reply_behavior = reply
        standby = self.control.standby

        def asleep(**kwargs):
            standby(**kwargs)
            self.assertFalse(self.runner.entries[ids[0]]['cancelled']())
            self.assertEqual(self.manager.get(ids[0])['status'], 'running')
            self.runner.entries[ids[0]]['release'].set()
            self.wait_for(lambda: self.manager.get(ids[0])['status'] == 'completed')
            self.assertFalse(self.control.awake.is_set())
            self.assertTrue(self.control.requests.empty())

        with patch.object(self.control, 'standby', side_effect=asleep):
            self.run_loop(background=True)
        self.assertEqual(self.sessions[0].reply.call_count, 2)
        self.assertEqual(self.cloud.transcribe.call_count, 2)
        self.assertEqual(len(self.runner.entries), 1)
        self.assertEqual(self.runner.entries[ids[0]]['request'].user_request, '판교 원룸을 조사해 주세요.')


if __name__ == '__main__':
    unittest.main()
