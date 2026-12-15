"""Deterministic base-to-small wake confirmation checks; no audio/API/model I/O."""

from contextlib import ExitStack
from pathlib import Path
import queue
import socket
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice import local_speech
from voice.local_speech import LocalSpeechError
from wake.local_wake import Control, LocalWake


PCM = b'\x21\x00' * 12_000


def recognized(text='이나', *, accepted=True, reason=None, probability=.1, log_probability=-.2):
    return {'text': text, 'accepted': accepted,
            'reason': reason or ('recognized' if accepted else 'low_confidence'),
            'no_speech_probability': probability, 'log_probability': log_probability}


class WakeConfirmationTests(unittest.TestCase):
    def run_candidate(self, first=None, base_confirmation=None, small_confirmation=None, *,
                      setting='small', hook=None, small_prepare_error=None, extra=None):
        control = Control()
        first = recognized() if first is None else first
        base_confirmation = recognized('하이로') if base_confirmation is None else base_confirmation
        small_confirmation = recognized() if small_confirmation is None else small_confirmation
        calls = []
        base_count = 0

        def base_decode(pcm, **kwargs):
            nonlocal base_count
            phase = 'candidate' if base_count == 0 else 'base_confirmation'
            base_count += 1
            calls.append((phase, pcm, kwargs))
            if hook:
                hook(phase, control)
            return dict(first if phase == 'candidate' else base_confirmation)

        def small_decode(pcm, **kwargs):
            calls.append(('small_confirmation', pcm, kwargs))
            if hook:
                hook('small_confirmation', control)
            return dict(small_confirmation)

        base = SimpleNamespace(ready=threading.Event(), prepare=Mock(return_value=True),
                               transcribe=Mock(side_effect=base_decode))
        small = SimpleNamespace(ready=threading.Event(), prepare=Mock(return_value=True),
                                transcribe=Mock(side_effect=small_decode))
        if small_prepare_error:
            small.prepare.side_effect = small_prepare_error
        verifier = SimpleNamespace(status=Mock(return_value={'enabled': False, 'ready': True}),
                                   verify=Mock(return_value={'accepted': True, 'reason': 'disabled', 'score': None}))

        class SingleClip:
            consumed = False

            def get(self, timeout):
                if self.consumed:
                    control.stop.set()
                    raise queue.Empty
                self.consumed = True
                return 0, PCM

        settings = {'wake_phrases': ['이나', '이나야', '헤이 이나', 'ina', 'hey ina'],
                    'wake_confirmation_model': setting, 'speaker_verification': False, **(extra or {})}
        with ExitStack() as stack:
            stack.enter_context(patch.object(local_speech, 'get_local_recognizer', return_value=base))
            getter = stack.enter_context(patch.object(local_speech, 'get_wake_confirmation_recognizer', return_value=small))
            stack.enter_context(patch.dict('sys.modules', {
                'wake.speaker_identity': SimpleNamespace(get_speaker_verifier=lambda *_: verifier),
                'voice.speech_gate': SimpleNamespace(contains_speech=lambda *_: (True, 0.5)),
            }))
            stack.enter_context(patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')))
            worker = LocalWake(settings, control, Path('offline-fixture'))
            worker.clips = SingleClip()
            worker._recognize()
        return SimpleNamespace(control=control, base=base, small=small, calls=calls,
                               verifier=verifier, getter=getter, worker=worker)

    def assert_woke(self, run):
        self.assertEqual(run.control.metric_snapshot().get('wake_count'), 1)
        self.assertEqual(run.control.requests.get_nowait()[1], 'voice')
        run.verifier.verify.assert_called_once()

    def assert_asleep(self, run):
        self.assertTrue(run.control.requests.empty())
        self.assertNotIn('wake_count', run.control.metric_snapshot())
        run.verifier.verify.assert_not_called()

    def assert_options(self, run):
        for phase, pcm, kwargs in run.calls:
            self.assertIs(pcm, PCM)
            self.assertEqual(kwargs['sample_rate'], 16000)
            self.assertEqual(kwargs['language'], 'ko')
            if phase == 'candidate':
                self.assertEqual(kwargs['hotwords'], '이나, 이나야')
                self.assertEqual(kwargs.get('beam_size', 1), 1)
            else:
                self.assertIsNone(kwargs.get('hotwords'))
                self.assertEqual(kwargs['beam_size'], 5)
            self.assertTrue(callable(kwargs['cancelled']))

    def test_base_confirmation_preserves_existing_success_without_small_inference(self):
        run = self.run_candidate(base_confirmation=recognized('이나야'))
        self.assert_woke(run)
        self.assertEqual([c[0] for c in run.calls], ['candidate', 'base_confirmation'])
        run.small.transcribe.assert_not_called()
        self.assert_options(run)
        self.assertTrue(run.worker.voice_ready.is_set())
        self.assertIsNot(run.worker.voice_ready, run.base.ready)

    def test_confirmation_can_be_switched_off_for_a_confident_first_reading(self):
        off = {'wake_name_confirmation': False}
        absent = recognized('하이로')
        for text in ('이나', '저기 이나 음악 좀 틀어 줘', '이나야'):
            with self.subTest(text=text):
                run = self.run_candidate(first=recognized(text), base_confirmation=absent,
                                         small_confirmation=absent, extra=off)
                self.assert_woke(run)
                self.assertEqual([c[0] for c in run.calls], ['candidate'])
                self.assertEqual(run.control.metric_snapshot()['last_voice_wake_gate'], 'first_reading_trusted')
        # Speech without the name, and a weak reading of the name, gain nothing.
        self.assert_asleep(self.run_candidate(first=recognized('음악 좀 틀어 줘'), extra=off))
        weak = recognized(accepted=False, probability=.3, log_probability=-1.0)
        run = self.run_candidate(first=weak, base_confirmation=absent, small_confirmation=absent, extra=off)
        self.assert_asleep(run)
        self.assertEqual([c[0] for c in run.calls], ['candidate', 'base_confirmation', 'small_confirmation'])
        # The default still confirms.
        self.assert_asleep(self.run_candidate(base_confirmation=absent, small_confirmation=absent))

    def test_name_distance_separates_near_readings_from_other_words(self):
        from wake.local_wake import wake_name_distance
        for text in ('이나', '이나야 음악 틀어 줘', '저기 이라', '인나!', '이 나', 'Ina'):
            with self.subTest(text=text):
                self.assertLessEqual(wake_name_distance(text), .8)
        for text in ('빵이나 우유', '오늘은 지나가', '파일 열어 줘', '아니', '이거',
                     '오늘 날씨 어때'):
            with self.subTest(text=text):
                self.assertGreater(wake_name_distance(text), .8)
        self.assertIsNone(wake_name_distance('fire'))
        self.assertIsNone(wake_name_distance(''))
        self.assertIsNone(wake_name_distance(None))

    def test_tolerance_lets_a_near_unprompted_reading_confirm_the_name(self):
        near = {'wake_name_tolerance': .8}
        run = self.run_candidate(base_confirmation=recognized('이라'), extra=near)
        self.assert_woke(run)
        self.assertEqual([c[0] for c in run.calls], ['candidate', 'base_confirmation'])
        run = self.run_candidate(base_confirmation=recognized('오늘 날씨'), small_confirmation=recognized('인나'), extra=near)
        self.assert_woke(run)
        self.assertEqual(run.control.metric_snapshot()['last_wake_confirmation_name_distance'], .75)
        # An unrelated or unclear reading still blocks the wake, as does the default.
        self.assert_asleep(self.run_candidate(base_confirmation=recognized('오늘 날씨'),
                                              small_confirmation=recognized('오늘은 지나가'), extra=near))
        self.assert_asleep(self.run_candidate(base_confirmation=recognized('오늘 날씨'),
                                              small_confirmation=recognized('이라', accepted=False), extra=near))
        self.assert_asleep(self.run_candidate(base_confirmation=recognized('이라'), small_confirmation=recognized('이라')))

    def test_base_name_absent_falls_back_to_small_using_the_same_pcm(self):
        run = self.run_candidate()
        self.assert_woke(run)
        self.assertEqual([c[0] for c in run.calls], ['candidate', 'base_confirmation', 'small_confirmation'])
        self.assert_options(run)

    def test_base_low_confidence_does_not_block_strong_small_confirmation(self):
        run = self.run_candidate(base_confirmation=recognized(accepted=False, probability=.6))
        self.assert_woke(run)
        self.assertEqual(run.small.transcribe.call_count, 1)

    def test_both_models_must_not_wake_when_neither_contains_the_name(self):
        run = self.run_candidate(small_confirmation=recognized('오늘 날씨 알려 주세요'))
        self.assert_asleep(run)
        self.assertEqual(run.small.transcribe.call_count, 1)

    def test_exact_name_from_small_still_requires_accepted_confidence(self):
        run = self.run_candidate(small_confirmation=recognized(accepted=False, probability=.6))
        self.assert_asleep(run)

    def test_high_confidence_compounds_are_not_the_wake_word(self):
        for text in ('와이이나 연결해', '하이이나 음악을 틀어', '이나그래피', '이나약', '이나트'):
            with self.subTest(text=text):
                run = self.run_candidate(small_confirmation=recognized(text))
                self.assert_asleep(run)

    def test_weak_candidate_requires_small_even_when_base_confirmation_matches(self):
        run = self.run_candidate(first=recognized(accepted=False, probability=.6, log_probability=-1.4),
                                 base_confirmation=recognized(), small_confirmation=recognized('안녕하세요'))
        self.assert_asleep(run)
        self.assertEqual(run.small.transcribe.call_count, 1)
        self.assertEqual([c[0] for c in run.calls], ['candidate', 'base_confirmation', 'small_confirmation'])

    def test_weak_candidate_can_wake_after_independent_strong_small_confirmation(self):
        run = self.run_candidate(first=recognized(accepted=False, probability=.6, log_probability=-1.4))
        self.assert_woke(run)
        self.assertEqual(run.small.transcribe.call_count, 1)

    def test_weak_candidate_is_not_relaxed_when_small_is_not_selected(self):
        run = self.run_candidate(first=recognized(accepted=False, probability=.6, log_probability=-1.4),
                                 setting='base')
        self.assert_asleep(run)
        self.assertEqual([c[0] for c in run.calls], ['candidate'])
        run.getter.assert_not_called()

    def test_candidates_outside_the_bounded_weak_gate_do_not_trigger_confirmation(self):
        for probability, log_probability in ((.651, -1.4), (.6, -1.501),
                                             (float('nan'), -1.4), (.6, float('-inf'))):
            with self.subTest(probability=probability, log_probability=log_probability):
                run = self.run_candidate(first=recognized(accepted=False, probability=probability,
                                                         log_probability=log_probability))
                self.assert_asleep(run)
                self.assertEqual([c[0] for c in run.calls], ['candidate'])

    def test_unrelated_first_pass_never_runs_either_confirmation(self):
        for text in ('안녕하세요', '와이이나 연결해', '하이이나 노래 틀어', 'PRIVATE_ORDINARY_SENTENCE'):
            with self.subTest(text=text):
                run = self.run_candidate(first=recognized(text))
                self.assert_asleep(run)
                self.assertEqual([c[0] for c in run.calls], ['candidate'])

    def test_invalid_empty_and_cancelled_initial_outputs_never_use_small(self):
        for reason in ('invalid_model_output', 'recognition_error', 'empty', 'cancelled', 'model_missing'):
            with self.subTest(reason=reason):
                run = self.run_candidate(first=recognized('이나', accepted=False, reason=reason,
                                                         probability=None, log_probability=None))
                self.assert_asleep(run)
                self.assertEqual([c[0] for c in run.calls], ['candidate'])

    def test_invalid_empty_no_speech_and_cancelled_small_outputs_cannot_wake(self):
        for result in (recognized('', accepted=False, reason='empty', probability=None, log_probability=None),
                       recognized(accepted=False, probability=.99),
                       recognized(accepted=False, reason='invalid_model_output', probability=None, log_probability=None),
                       recognized(accepted=False, reason='cancelled', probability=None, log_probability=None)):
            with self.subTest(reason=result['reason']):
                self.assert_asleep(self.run_candidate(small_confirmation=result))

    def test_broken_or_cancelled_base_confirmation_is_not_overridden_by_small(self):
        for reason in ('cancelled', 'invalid_model_output', 'recognition_error'):
            with self.subTest(reason=reason):
                run = self.run_candidate(base_confirmation=recognized('이나', accepted=False, reason=reason,
                                                                      probability=None, log_probability=None))
                self.assert_asleep(run)
                self.assertEqual([c[0] for c in run.calls], ['candidate', 'base_confirmation'])
                run.small.transcribe.assert_not_called()

    def test_empty_base_confirmation_can_use_a_strong_small_result(self):
        run = self.run_candidate(base_confirmation=recognized('', accepted=False, reason='empty',
                                                             probability=None, log_probability=None))
        self.assert_woke(run)
        run.small.transcribe.assert_called_once()

    def test_cancellation_at_each_phase_discards_late_success(self):
        for stop_phase in ('candidate', 'base_confirmation', 'small_confirmation'):
            with self.subTest(phase=stop_phase):
                def hook(phase, control):
                    if phase == stop_phase:
                        control.stop.set()
                run = self.run_candidate(hook=hook)
                self.assert_asleep(run)
                self.assertEqual(run.calls[-1][0], stop_phase)

    def test_generation_change_at_each_phase_discards_late_success(self):
        for stale_phase in ('candidate', 'base_confirmation', 'small_confirmation'):
            with self.subTest(phase=stale_phase):
                def hook(phase, control):
                    if phase == stale_phase:
                        control.pause()
                        control.resume()
                run = self.run_candidate(hook=hook)
                self.assert_asleep(run)
                self.assertEqual(run.calls[-1][0], stale_phase)

    def test_selected_missing_small_is_an_explicit_setup_error_without_base_fallback(self):
        run = self.run_candidate(base_confirmation=recognized(), small_prepare_error=LocalSpeechError('model_missing'))
        self.assert_asleep(run)
        run.base.transcribe.assert_not_called()
        run.small.transcribe.assert_not_called()
        self.assertIn('setup.setup_wake_confirmation', run.control.sensor_snapshot().get('voice', ''))
        self.assertFalse(run.worker.voice_ready.is_set())

    def test_embedded_phrases_are_accepted_without_alias_expansion(self):
        for phrase in ('헤이 이나 일어나봐', 'wake up 이나', '이나야일어나봐'):
            with self.subTest(phrase=phrase):
                run = self.run_candidate(base_confirmation=recognized(phrase))
                self.assert_woke(run)
                run.small.transcribe.assert_not_called()

    def test_transcripts_and_pcm_do_not_appear_in_diagnostics(self):
        phrase = '이나 PRIVATE_TRANSCRIPT_SENTINEL'
        run = self.run_candidate(first=recognized(phrase), small_confirmation=recognized(phrase))
        self.assert_woke(run)
        diagnostics = repr(run.control.metric_snapshot()) + repr(run.control.sensor_snapshot())
        self.assertNotIn('PRIVATE_TRANSCRIPT_SENTINEL', diagnostics)
        self.assertNotIn(repr(PCM), diagnostics)
        self.assertTrue(run.control.metric_snapshot()['last_voice_wake_confirmation_name_detected'])


if __name__ == '__main__':
    unittest.main()
