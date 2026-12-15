"""Deterministic sensor/coordinator tests with no devices, models, or network."""

from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from wake.local_wake import Control, DoubleClap, LocalWake, is_wake_phrase, speaker_guarded_wake_candidate
from voice.local_speech import LocalSpeechRecognizer


class ControlTests(unittest.TestCase):
    def test_listening_uses_input_level_while_both_meters_remain_independent(self):
        control = Control()
        control.request_wake('voice')
        with patch('wake.local_wake.time.monotonic', return_value=10.0):
            control.set_input_level(.7, .035)
            control.set_output_level(.25)
            control.status = '듣는 중'
            view = control.visual_snapshot()
            self.assertEqual(view['level'], .7)
            self.assertEqual(view['input_history'], [.7])
            self.assertEqual(view['output_history'], [.25])
            control.status = '말하는 중'
            self.assertEqual(control.visual_snapshot()['level'], .25)
        with patch('wake.local_wake.time.monotonic', return_value=12.0):
            view = control.visual_snapshot()
            self.assertEqual(view['input_level'], 0)
            self.assertEqual(view['output_level'], 0)
            self.assertEqual(view['input_history'], [0])
        control.pause()
        self.assertEqual(control.visual_snapshot()['input_history'], [])
        self.assertEqual(control.visual_snapshot()['level'], 0)

    def test_stale_generation_is_rejected_after_pause_and_resume(self):
        control = Control()
        generation = control.generation
        control.pause()
        control.resume()
        self.assertFalse(control.request_wake('voice', generation))
        self.assertTrue(control.request_wake('voice', control.generation))

    def test_standby_invalidates_old_recognition(self):
        control = Control()
        generation = control.generation
        self.assertTrue(control.request_wake('manual'))
        self.assertEqual(control.requests.get_nowait(), (control.generation, 'manual'))
        control.standby()
        self.assertFalse(control.request_wake('voice', generation))
        self.assertTrue(control.request_wake('motion'))

    def test_old_session_standby_cannot_clear_new_wake(self):
        control = Control()
        self.assertTrue(control.request_wake('voice'))
        old_generation, _ = control.requests.get_nowait()
        control.pause()
        control.resume()
        self.assertTrue(control.request_wake('motion'))
        new_generation = control.generation
        control.standby(expected_generation=old_generation)
        self.assertEqual(control.generation, new_generation)
        self.assertTrue(control.awake.is_set())
        self.assertEqual(control.requests.get_nowait(), (new_generation, 'motion'))
        control.standby(expected_generation=new_generation)
        self.assertFalse(control.awake.is_set())
        self.assertGreater(control.generation, new_generation)

    def test_pause_clears_pending_trigger_and_blocks_new_triggers(self):
        control = Control()
        self.assertTrue(control.request_wake('clap'))
        control.pause()
        self.assertTrue(control.requests.empty())
        self.assertFalse(control.awake.is_set())
        self.assertFalse(control.request_wake('motion'))
        control.resume()
        self.assertTrue(control.request_wake('voice'))
        control.shutdown()
        self.assertFalse(control.request_wake('manual'))

    def test_simultaneous_detectors_only_enqueue_one_wake(self):
        control = Control()
        results = queue.Queue()
        barrier = threading.Barrier(9)
        def trigger(index):
            barrier.wait(timeout=2)
            results.put(control.request_wake(f'sensor-{index}', 0))
        threads = [threading.Thread(target=trigger, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        barrier.wait(timeout=2)
        for thread in threads:
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sum(results.get_nowait() for _ in threads), 1)
        self.assertEqual(control.requests.qsize(), 1)

    def test_pause_tolerates_queue_consumed_between_empty_and_get(self):
        class ConsumedQueue:
            def empty(self):
                return False
            def get_nowait(self):
                raise queue.Empty
        control = Control()
        control.requests = ConsumedQueue()
        control.pause()
        self.assertFalse(control.enabled.is_set())
        self.assertEqual(control.status, '감지 일시 정지')

    def test_configured_standby_cooldown_blocks_sensors_but_allows_manual_wake(self):
        control = Control()
        control.configure_wake(2)
        with patch('wake.local_wake.time.monotonic', return_value=100.0):
            control.standby()
            for source in ('voice', 'clap', 'motion'):
                self.assertFalse(control.request_wake(source))
            self.assertEqual(control.wake_cooldown_remaining(), 2)
            self.assertTrue(control.request_wake('tray'))
            control.requests.get_nowait()
            control.standby()
        with patch('wake.local_wake.time.monotonic', return_value=101.99):
            self.assertFalse(control.request_wake('voice'))
        with patch('wake.local_wake.time.monotonic', return_value=102.0):
            self.assertTrue(control.request_wake('voice'))
        self.assertEqual(control.metric_snapshot()['wake_cooldown_rejections'], 4)
        self.assertTrue(control.enabled.is_set())
        self.assertFalse(control.stop.is_set())

    def test_wake_diagnostics_count_only_accepted_wakes_and_never_typed_text(self):
        control = Control()
        self.assertTrue(control.request_wake(('text', 'private user message')))
        self.assertFalse(control.request_wake('voice'))
        self.assertEqual(control.metric_snapshot()['last_wake_source'], 'text')
        self.assertEqual(control.metric_snapshot()['wake_count'], 1)
        self.assertNotIn('private user message', repr(control.metric_snapshot()))
        control.requests.get_nowait()
        control.standby()
        self.assertTrue(control.request_wake('voice'))
        self.assertEqual(control.metric_snapshot()['last_wake_source'], 'voice')
        self.assertEqual(control.metric_snapshot()['wake_count'], 2)


class DoubleClapTests(unittest.TestCase):
    def count(self, levels):
        detector = DoubleClap()
        return sum(detector.feed(level) for level in levels)

    def test_two_separate_claps_within_gap_limits(self):
        for gap in (10, 20, 45):
            with self.subTest(gap=gap):
                levels = [0.002] * 20 + [0.12] * 2 + [0.002] * (gap - 2)
                levels += [0.12] * 2 + [0.002] * 20
                self.assertEqual(self.count(levels), 1)

    def test_single_clap_and_sustained_noise_do_not_wake(self):
        self.assertEqual(self.count([0.002] * 20 + [0.12] * 2 + [0.002] * 60), 0)
        self.assertEqual(self.count([0.002] * 20 + [0.12] * 80 + [0.002] * 60), 0)
        self.assertEqual(self.count([0.002] * 200), 0)

    def test_too_fast_or_too_slow_pair_does_not_wake(self):
        for gap in (6, 46, 70):
            with self.subTest(gap=gap):
                self.assertEqual(self.count(
                    [0.002] * 20 + [0.12] * 2 + [0.002] * (gap - 2)
                    + [0.12] * 2 + [0.002] * 20,
                ), 0)


class WakePhraseTests(unittest.TestCase):
    def test_exact_call_allows_case_and_punctuation(self):
        phrases = ['이나', '이나야', 'Ina']
        for text in ('이나!', ' 이나야. ', 'INA?'):
            self.assertTrue(is_wake_phrase(text, phrases))

    def test_name_anywhere_in_a_sentence_is_a_wake(self):
        phrases = ['이나', '이나야', 'Ina']
        for text in ('헤이 이나 일어나봐', 'wake up 이나', '이나야일어나봐',
                     '이나 만들고 있어', '이나가 말했다', '안녕 이나',
                     'Wake up INA please', 'Hey, Ina!', 'Ｉｎａ 일어나', 'Ina야 일어나'):
            with self.subTest(text=text):
                self.assertTrue(is_wake_phrase(text, phrases))

    def test_unrelated_words_and_empty_keywords_do_not_wake(self):
        phrases = ['이나', 'Ina', '', '  ', '!!!']
        for text in ('inatechnics', 'inalysis', 'empyr​o', 'myIna', '', '안녕하세요', '일어나봐', None):
            with self.subTest(text=text):
                self.assertFalse(is_wake_phrase(text, phrases))

    def test_korean_compounds_and_glued_prefixes_are_not_the_wake_name(self):
        phrases = ['이나', '이나야', '헤이 이나', 'Ina', 'hey ina']
        for text in ('와이이나 연결해', '스이나 게임', '하이이나 음악 듣자',
                     '이나그래피', '이나트', '이나맨', '헤이이나그래피',
                     '새이나', '이나가방', '이나는사람', '오늘 날씨 어때',
                     '헤이 일어나봐', 'wake up', '안녕', '하이'):
            with self.subTest(text=text):
                self.assertFalse(is_wake_phrase(text, phrases))

    def test_configured_hey_greeting_tolerates_asr_spacing_only(self):
        phrases = ['이나', '헤이 이나']
        for text in ('헤이이나', '헤이이나 일어나봐', '헤이 이나'):
            self.assertTrue(is_wake_phrase(text, phrases))
        for text in ('하이이나 음악', '새헤이이나', '헤이이나맨'):
            self.assertFalse(is_wake_phrase(text, phrases))
        self.assertFalse(is_wake_phrase('헤이이나', ['이나']))

    def test_korean_particles_and_vocatives_preserve_name_in_sentences(self):
        phrases = ['이나', '이나야', '헤이 이나', 'Ina']
        for text in ('이나', '이나야', '이나야일어나봐', '이나아 일어나',
                     '헤이 이나 일어나봐', 'wake up 이나', '이나가 말했다',
                     '이나는 비서야', '이나를 불러', '이나도 해줘',
                     '이나에게 말해', '이나에게는 말했어', '이나라고 불러',
                     '이나랑 이야기해', '이나만 불러', '이나, 일어나봐'):
            with self.subTest(text=text):
                self.assertTrue(is_wake_phrase(text, phrases))


class SpeakerGuardedCandidateTests(unittest.TestCase):
    def candidate(self, **changes):
        result = {'text': '헤이 이나 일어나봐', 'accepted': False,
                  'reason': 'low_confidence', 'no_speech_probability': .628,
                  'log_probability': -.079}
        result.update(changes)
        return speaker_guarded_wake_candidate(result, ['이나', 'Ina'])

    def test_strong_name_can_be_identity_checked_despite_high_no_speech_probability(self):
        self.assertTrue(self.candidate())
        self.assertTrue(self.candidate(no_speech_probability=1.0))
        self.assertTrue(self.candidate(log_probability=-.4))

    def test_uncertain_words_unrelated_text_and_non_confidence_failures_are_not_candidates(self):
        for changes in ({'log_probability': -.401}, {'text': '안녕하세요'},
                        {'text': 'inatechnics'}, {'reason': 'recognition_error'},
                        {'reason': 'cancelled'}, {'reason': 'recognized', 'accepted': True}):
            with self.subTest(changes=changes):
                self.assertFalse(self.candidate(**changes))

    def test_missing_nonfinite_and_out_of_range_confidence_are_not_candidates(self):
        for changes in ({'no_speech_probability': None}, {'no_speech_probability': -.1},
                        {'no_speech_probability': 1.1}, {'no_speech_probability': float('nan')},
                        {'log_probability': None}, {'log_probability': float('nan')},
                        {'log_probability': float('inf')}):
            with self.subTest(changes=changes):
                self.assertFalse(self.candidate(**changes))


class LocalAudioTests(unittest.TestCase):
    def make_worker(self, **settings):
        control = Control()
        worker = LocalWake({'wake_voice': True, 'wake_clap': False, **settings}, control, '.')
        return worker, control

    def test_submit_is_bounded_and_preserves_pcm_for_shared_recognizer(self):
        worker, _ = self.make_worker()
        worker.voice_ready.set()
        first = np.array([-32768, 0, 32767], dtype=np.int16).tobytes()
        worker._submit([first], 7)
        worker._submit([bytes(6)], 8)
        self.assertEqual(worker.clips.qsize(), 1)
        generation, clip = worker.clips.get_nowait()
        self.assertEqual(generation, 7)
        self.assertIsInstance(clip, bytes)
        self.assertEqual(clip, first)

    def test_local_wake_configures_default_or_explicit_cooldown(self):
        worker, control = self.make_worker()
        self.assertEqual(control._wake_cooldown_seconds, 2)
        worker, control = self.make_worker(wake_cooldown_seconds=3.5)
        self.assertEqual(control._wake_cooldown_seconds, 3.5)

    def test_voice_only_start_reports_disabled_camera_and_clap_without_starting_them(self):
        worker, control = self.make_worker(wake_motion=False)
        with patch.object(worker, '_start') as start:
            worker.start()
        self.assertEqual([call.args[1] for call in start.call_args_list],
                         ['ina-local-voice', 'ina-local-audio'])
        self.assertEqual(control.sensor_snapshot()['motion'], '사용 안 함: 음성 호출만 사용')
        self.assertEqual(control.sensor_snapshot()['clap'], '사용 안 함: 음성 호출만 사용')

    def test_cooldown_wait_does_not_open_microphone(self):
        worker, control = self.make_worker()
        stream = Mock(side_effect=AssertionError('Cooldown must not open the microphone'))
        with patch('wake.local_wake.time.monotonic', return_value=100.0):
            control.standby()
            with patch.dict(sys.modules, {
                'sounddevice': NS(RawInputStream=stream),
                'webrtcvad': NS(Vad=Mock()),
            }), patch.object(control.stop, 'wait', side_effect=lambda _: control.stop.set()):
                worker._audio()
        stream.assert_not_called()
        self.assertTrue(control.audio_released.is_set())

    def test_sustained_speech_is_submitted_in_bounded_clips(self):
        worker, control = self.make_worker()
        worker.voice_ready.set()
        state = {'reads': 0, 'closed': False}
        submitted = []
        class Stream:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): state['closed'] = True
            def read(self, count):
                state['reads'] += 1
                return np.full(count, 1000, dtype=np.int16).tobytes(), False
        def submit(frames, generation):
            submitted.append((len(frames), generation, threading.current_thread().name))
            control.stop.set()
        with patch.dict(sys.modules, {
            'sounddevice': NS(RawInputStream=Stream),
            'webrtcvad': NS(Vad=lambda level: NS(is_speech=lambda frame, rate: True)),
        }), patch.object(worker, '_submit', side_effect=submit):
            worker._audio()
        self.assertEqual(submitted[0][:2], (150, 0))
        self.assertEqual(state['reads'], 150)
        self.assertTrue(state['closed'])
        self.assertTrue(control.audio_released.is_set())

    def test_fast_pause_resume_reopens_capture_with_new_generation(self):
        worker, control = self.make_worker(wake_voice=False)
        state = {'opened': 0, 'closed': 0, 'reads': 0}
        class Stream:
            def __init__(self, **kwargs): pass
            def __enter__(self):
                state['opened'] += 1
                return self
            def __exit__(self, *args): state['closed'] += 1
            def read(self, count):
                state['reads'] += 1
                if state['reads'] == 1:
                    control.pause()
                    control.resume()
                else:
                    control.stop.set()
                return bytes(count * 2), False
        with patch.dict(sys.modules, {
            'sounddevice': NS(RawInputStream=Stream),
            'webrtcvad': NS(Vad=lambda level: NS(is_speech=lambda frame, rate: False)),
        }):
            worker._audio()
        self.assertEqual(state['opened'], 2)
        self.assertEqual(state['closed'], 2)
        self.assertTrue(control.audio_released.is_set())


class LocalRecognizerTests(unittest.TestCase):
    def recognize(self, text, *, before_result=None, no_speech_prob=0.1, avg_logprob=-0.2,
                  speaker_accepted=True, speaker_hook=None, speaker_reason=None,
                  speaker_enabled=True, speaker_ready=None, stale_metrics=None,
                  expect_verification=True, expect_confirmation=None,
                  confirmation_text=None, confirmation_no_speech_prob=.1,
                  confirmation_avg_logprob=-.2, confirmation_before_result=None, face=None,
                  face_fallback=False, speech=(True, 0.5)):
        if expect_confirmation is None:
            expect_confirmation = expect_verification
        if confirmation_text is None:
            confirmation_text = text
        control = Control()
        for name, value in (stale_metrics or {}).items():
            control.metric(name, value)
        worker = LocalWake({'wake_phrases': ['이나', '이나야']}, control, '.')
        worker.recognizer = LocalSpeechRecognizer(Path('.') / 'models' / 'faster-whisper-base')
        worker.voice_ready = worker.recognizer.ready
        observed = {'transcription_calls': [], 'samples': []}
        class Clips:
            read = False
            def get(self, timeout):
                if self.read:
                    control.stop.set()
                    raise queue.Empty
                self.read = True
                return 0, np.full(320, 1000, dtype='<i2').tobytes()
        class Model:
            def __init__(self, path, **kwargs): observed['options'] = kwargs
            def transcribe(self, clip, **kwargs):
                index = len(observed['transcription_calls'])
                observed['transcription_calls'].append(kwargs)
                observed['samples'].append(clip.copy())
                def segments():
                    observed['thread'] = threading.current_thread().name
                    hook = before_result if index == 0 else confirmation_before_result
                    if hook:
                        hook(control)
                    yield NS(text=text if index == 0 else confirmation_text,
                             no_speech_prob=no_speech_prob if index == 0 else confirmation_no_speech_prob,
                             avg_logprob=avg_logprob if index == 0 else confirmation_avg_logprob)
                return segments(), NS()
        worker.clips = Clips()
        def verify(*args, **kwargs):
            if speaker_hook:
                speaker_hook(control)
            return {'accepted': speaker_accepted,
                    'reason': speaker_reason or ('matched' if speaker_accepted else 'speaker_mismatch'),
                    'score': .9 if speaker_accepted else .2}
        speaker = Mock(side_effect=verify)
        ready = (speaker_reason is None) if speaker_ready is None else speaker_ready
        modules = {
            'faster_whisper': NS(WhisperModel=Model),
            'faster_whisper.tokenizer': NS(_LANGUAGE_CODES=('ko', 'en', 'ja')),
            'voice.speech_gate': NS(contains_speech=lambda *_: speech),
            'wake.speaker_identity': NS(get_speaker_verifier=lambda *_: NS(
                verify=speaker, status=lambda: {'enabled': speaker_enabled, 'ready': ready,
                                               'reason': speaker_reason or 'ready'})),
        }
        if face is not None:
            # face: the outcome of the camera check for this wake attempt.
            self.face_checks = []
            def start_check(cancelled):
                check = NS(cancelled=False, result=lambda timeout=None: dict(face))
                check.cancel = lambda: setattr(check, 'cancelled', True)
                self.face_checks.append(check)
                return check
            modules['wake.face_identity'] = NS(
                needs_setup=lambda reason: reason in ('profile_missing', 'model_missing'),
                get_face_verifier=lambda *_: NS(
                    enabled=True, fallback=face_fallback, start_check=start_check,
                    status=lambda: {'enabled': True, 'ready': True, 'reason': 'ready'}))
        with patch.dict(sys.modules, modules), patch.object(Path, 'is_file', return_value=True):
            thread = threading.Thread(target=worker._recognize, name='test-local-decoder', daemon=True)
            thread.start()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(observed['thread'], 'test-local-decoder')
        self.assertTrue(observed['options']['local_files_only'])
        self.assertEqual(observed['options']['device'], 'cpu')
        calls = observed['transcription_calls']
        self.assertEqual(len(calls), 2 if expect_confirmation else 1)
        self.assertEqual(calls[0]['hotwords'], '이나, 이나야')
        for call in calls:
            self.assertEqual(call['language'], 'ko')
            self.assertEqual(call['task'], 'transcribe')
        if expect_confirmation:
            self.assertNotIn('hotwords', calls[1])
            self.assertEqual(calls[1]['beam_size'], 5)
            np.testing.assert_array_equal(observed['samples'][0], observed['samples'][1])
        if expect_verification:
            speaker.assert_called_once()
            self.assertIsInstance(speaker.call_args.args[0], bytes)
            self.assertEqual(speaker.call_args.kwargs['sample_rate'], 16000)
            self.assertEqual(speaker.call_args.kwargs['wake_phrase'], confirmation_text.strip())
        else:
            speaker.assert_not_called()
        return control

    def test_local_decoder_accepts_call_on_separate_thread(self):
        control = self.recognize('이나!')
        self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))

    def test_enrolled_face_in_view_allows_the_voice_wake(self):
        control = self.recognize('이나', face={'accepted': True, 'reason': 'matched', 'score': .71, 'frames': 4})
        self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))
        self.assertEqual(control.metric_snapshot()['last_wake_face_result'], 'matched')
        self.assertEqual(control.sensor_snapshot()['face'], '호출 시 등록된 얼굴 확인')
        self.assertEqual(len(self.face_checks), 1)

    def test_voice_wake_is_refused_without_the_enrolled_face(self):
        for reason, state in (('no_face', 'face_not_seen'), ('face_rejected', 'face_rejected'),
                              ('camera_unavailable', 'face_camera_error'), ('timeout', 'face_camera_error'),
                              ('profile_missing', 'face_setup_needed')):
            with self.subTest(reason=reason):
                control = self.recognize('이나', face={'accepted': False, 'reason': reason,
                                                       'score': None, 'frames': 0})
                self.assertTrue(control.requests.empty())
                self.assertFalse(control.awake.is_set())
                metrics = control.metric_snapshot()
                self.assertEqual(metrics['last_wake_face_result'], reason)
                self.assertEqual(metrics['wake_gate_status'], state)
                self.assertNotIn('wake_count', metrics)

    def test_face_is_not_consulted_when_the_speaker_is_rejected(self):
        control = self.recognize('이나', speaker_accepted=False,
                                 face={'accepted': True, 'reason': 'matched', 'score': .9, 'frames': 2})
        self.assertTrue(control.requests.empty())
        self.assertIsNone(control.metric_snapshot()['last_wake_face_result'])
        self.assertTrue(self.face_checks[0].cancelled)   # the camera is released

    def test_fallback_mode_wakes_on_matching_voice_without_opening_the_camera(self):
        control = self.recognize('이나', face_fallback=True,
                                 face={'accepted': False, 'reason': 'no_face', 'score': None, 'frames': 9})
        self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))
        self.assertEqual(self.face_checks, [])
        self.assertEqual(control.metric_snapshot()['last_voice_wake_identity'], 'voice')
        self.assertEqual(control.sensor_snapshot()['face'], '목소리 확인 실패 시 얼굴로 확인')

    def test_fallback_mode_lets_the_enrolled_face_vouch_for_an_unverified_voice(self):
        for reason in ('different_speaker', 'speech_too_short'):
            with self.subTest(reason=reason):
                control = self.recognize('이나', speaker_accepted=False, speaker_reason=reason,
                                         speaker_ready=True, face_fallback=True,
                                         face={'accepted': True, 'reason': 'matched', 'score': .8, 'frames': 2})
                self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))
                self.assertEqual(control.metric_snapshot()['last_voice_wake_identity'], 'face')
                self.assertEqual(len(self.face_checks), 1)

    def test_fallback_mode_refuses_when_neither_voice_nor_face_matches(self):
        control = self.recognize('이나', speaker_accepted=False, speaker_reason='different_speaker',
                                 speaker_ready=True, face_fallback=True,
                                 face={'accepted': False, 'reason': 'face_rejected', 'score': .1, 'frames': 9})
        self.assertTrue(control.requests.empty())
        self.assertEqual(control.metric_snapshot()['wake_gate_status'], 'face_rejected')

    def test_fallback_mode_without_a_working_voice_filter_requires_the_face(self):
        # Voice filter switched off: "either" must not become "anyone".
        control = self.recognize('이나', speaker_enabled=False, speaker_reason='disabled', face_fallback=True,
                                 face={'accepted': False, 'reason': 'no_face', 'score': None, 'frames': 9})
        self.assertTrue(control.requests.empty())
        self.assertEqual(len(self.face_checks), 1)
        # Voice profile missing: the face cannot stand in for an unusable filter.
        control = self.recognize('이나', speaker_accepted=False, speaker_reason='profile_missing',
                                 face_fallback=True,
                                 face={'accepted': True, 'reason': 'matched', 'score': .8, 'frames': 2})
        self.assertTrue(control.requests.empty())

    def test_noise_clip_is_ignored_without_recognition_or_feedback(self):
        worker_checked = []
        control = Control()
        worker = LocalWake({'wake_phrases': ['이나']}, control, '.')
        worker.recognizer = NS(prepare=lambda cancelled: True, transcribe=lambda *a, **k: worker_checked.append(1))
        class Clips:
            read = False
            def get(self, timeout):
                if self.read:
                    control.stop.set()
                    raise queue.Empty
                self.read = True
                return 0, bytes(32000)
        worker.clips = Clips()
        with patch.dict(sys.modules, {
            'voice.speech_gate': NS(contains_speech=lambda *_: (False, 0.02)),
            'wake.speaker_identity': NS(get_speaker_verifier=lambda *_: NS(
                status=lambda: {'enabled': False, 'ready': False, 'reason': 'disabled'})),
        }):
            worker._recognize()
        metrics = control.metric_snapshot()
        self.assertEqual(worker_checked, [])
        self.assertEqual(metrics['last_voice_result'], 'not_speech')
        self.assertEqual(metrics['ignored_noise_clips'], 1)
        self.assertEqual(metrics['last_wake_speech_seconds'], 0.02)
        self.assertNotIn('wake_gate_status', metrics)   # no "recognizing" flash for a cough
        self.assertTrue(control.requests.empty())

    def test_camera_is_not_opened_for_speech_that_is_not_a_call(self):
        control = self.recognize('오늘 날씨 어때', expect_verification=False,
                                 face={'accepted': True, 'reason': 'matched', 'score': .9, 'frames': 2})
        self.assertTrue(control.requests.empty())
        self.assertEqual(self.face_checks, [])

    def test_embedded_name_still_requires_verified_speaker(self):
        for text in ('헤이 이나 일어나봐', 'wake up 이나'):
            with self.subTest(text=text):
                accepted = self.recognize(text)
                self.assertEqual(accepted.requests.get_nowait(), (accepted.generation, 'voice'))
                rejected = self.recognize(text, speaker_accepted=False)
                self.assertTrue(rejected.requests.empty())

    def test_decode_completed_after_pause_resume_is_discarded(self):
        def transition(control):
            control.pause()
            control.resume()
        control = self.recognize('이나', before_result=transition, expect_verification=False)
        self.assertTrue(control.requests.empty())
        self.assertFalse(control.awake.is_set())

    def test_exact_wake_with_wrong_speaker_is_rejected(self):
        control = self.recognize('이나', speaker_accepted=False)
        self.assertTrue(control.requests.empty())
        self.assertEqual(control.metric_snapshot()['last_speaker_result'], 'speaker_mismatch')
        self.assertNotIn('wake_count', control.metric_snapshot())

    def test_missing_speaker_profile_explicitly_requests_local_enrollment(self):
        control = self.recognize('이나', speaker_accepted=False, speaker_reason='profile_missing')
        self.assertTrue(control.requests.empty())
        self.assertIn('python -s -m setup.enroll_voice enroll', control.sensor_snapshot()['voice'])
        self.assertIn('화자 등록 필요', control.sensor_snapshot()['speaker'])

    def test_generation_change_during_speaker_verification_is_rejected(self):
        def transition(control):
            control.pause()
            control.resume()
        control = self.recognize('이나', speaker_hook=transition)
        self.assertTrue(control.requests.empty())
        self.assertFalse(control.awake.is_set())

    def test_noise_low_confidence_and_sentences_without_name_do_not_wake(self):
        for text, probability, logprob in (
            ('이나', 0.9, -0.5), ('이나', 0.1, -1.5), ('프로그램 만들고 있어', 0.1, -0.1),
        ):
            with self.subTest(text=text, probability=probability):
                control = self.recognize(text, no_speech_prob=probability, avg_logprob=logprob,
                                         expect_verification=False)
                self.assertTrue(control.requests.empty())

    def test_observed_high_no_speech_strong_name_requires_matching_owner(self):
        control = self.recognize('이나', no_speech_prob=.628, avg_logprob=-.079)
        self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))
        self.assertEqual(control.metric_snapshot()['last_voice_result'], 'matched_after_speech_check')
        rejected = self.recognize('이나', no_speech_prob=.628, avg_logprob=-.079,
                                  speaker_accepted=False, speaker_reason='different_speaker', speaker_ready=True)
        self.assertTrue(rejected.requests.empty())
        self.assertNotIn('wake_count', rejected.metric_snapshot())

    def test_speaker_disabled_or_not_ready_never_uses_confidence_override(self):
        for enabled, ready in ((False, False), (False, True), (True, False)):
            with self.subTest(enabled=enabled, ready=ready):
                control = self.recognize('이나', no_speech_prob=.628, avg_logprob=-.079,
                                         speaker_enabled=enabled, speaker_ready=ready,
                                         expect_verification=False)
                self.assertTrue(control.requests.empty())

    def test_disabled_result_cannot_authorize_override_even_after_ready_status(self):
        control = self.recognize('이나', no_speech_prob=.628, avg_logprob=-.079,
                                 speaker_reason='disabled', speaker_ready=True)
        self.assertTrue(control.requests.empty())

    def test_override_rejects_no_name_and_insufficient_word_confidence_without_identity_work(self):
        for text, logprob in (('안녕하세요', -.079), ('이나', -.401)):
            with self.subTest(text=text, logprob=logprob):
                control = self.recognize(text, no_speech_prob=.628, avg_logprob=logprob,
                                         expect_verification=False)
                self.assertTrue(control.requests.empty())

    def test_normal_accepted_speech_policy_is_unchanged_when_speaker_filter_disabled(self):
        control = self.recognize('이나', speaker_enabled=False, speaker_ready=False,
                                 speaker_reason='disabled')
        self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))
        self.assertEqual(control.metric_snapshot()['last_voice_result'], 'matched')

    def test_biased_name_candidate_requires_unbiased_name_in_the_same_clip(self):
        for confirmation in ('와이이나 연결해', '스이나 게임', '오늘 날씨 알려줘',
                             '헤이 일어나봐', '이나그래피', '이나트', '이나맨'):
            with self.subTest(confirmation=confirmation):
                control = self.recognize('이나', confirmation_text=confirmation,
                                         expect_confirmation=True, expect_verification=False)
                self.assertTrue(control.requests.empty())
                metrics = control.metric_snapshot()
                self.assertEqual(metrics['last_wake_confirmation_result'], 'name_absent')
                self.assertFalse(metrics['last_wake_confirmation_name_detected'])
                self.assertEqual(metrics['wake_confirmation_checks'], 1)
                self.assertEqual(metrics['wake_confirmation_rejections'], 1)
                self.assertNotIn(confirmation, repr(metrics))

    def test_unbiased_low_confidence_or_empty_result_cannot_use_speaker_override(self):
        for changes in ({'confirmation_no_speech_prob': .628, 'confirmation_avg_logprob': -.079},
                        {'confirmation_avg_logprob': -1.5}, {'confirmation_text': ''}):
            with self.subTest(changes=changes):
                control = self.recognize('이나', expect_confirmation=True,
                                         expect_verification=False, **changes)
                self.assertTrue(control.requests.empty())
                self.assertIn(control.metric_snapshot()['last_wake_confirmation_result'],
                              ('low_confidence', 'rejected'))

    def test_guarded_first_pass_still_requires_accepted_unbiased_confirmation(self):
        control = self.recognize('이나', no_speech_prob=.628, avg_logprob=-.079,
                                 confirmation_no_speech_prob=.628, confirmation_avg_logprob=-.079,
                                 expect_confirmation=True, expect_verification=False)
        self.assertTrue(control.requests.empty())
        self.assertEqual(control.metric_snapshot()['last_wake_confirmation_result'], 'low_confidence')

    def test_unbiased_name_can_change_wording_without_requiring_second_utterance(self):
        for confirmation in ('이나!', '헤이 이나 일어나봐', 'wake up 이나', '이나야일어나봐'):
            with self.subTest(confirmation=confirmation):
                control = self.recognize('헤이 이나', confirmation_text=confirmation,
                                         speaker_enabled=False, speaker_ready=False, speaker_reason='disabled')
                self.assertEqual(control.requests.get_nowait(), (control.generation, 'voice'))
                self.assertEqual(control.metric_snapshot()['last_voice_wake_gate'], 'unbiased_name_confirmed')

    def test_non_name_first_pass_does_not_run_second_local_inference(self):
        for text in ('안녕', '헤이', 'wake up', '와이이나 연결해', '스이나 게임', '이나맨'):
            with self.subTest(text=text):
                control = self.recognize(text, expect_confirmation=False, expect_verification=False)
                self.assertTrue(control.requests.empty())
                self.assertEqual(control.metric_snapshot()['last_wake_confirmation_result'], 'not_attempted')
                self.assertNotIn('wake_confirmation_checks', control.metric_snapshot())

    def test_cancellation_or_generation_change_during_confirmation_cannot_wake(self):
        def generation_change(control):
            control.pause()
            control.resume()
        for transition in (generation_change, lambda control: control.shutdown()):
            with self.subTest(transition=transition):
                control = self.recognize('이나', confirmation_before_result=transition,
                                         expect_confirmation=True, expect_verification=False)
                self.assertTrue(control.requests.empty())
                self.assertEqual(control.metric_snapshot()['last_wake_confirmation_result'], 'cancelled')
                self.assertNotIn('last_voice_wake_gate', control.metric_snapshot())

    def test_successful_gate_diagnostics_survive_later_unrelated_clips_without_text(self):
        successful = self.recognize('이나', confirmation_text='헤이 이나 일어나봐',
                                    confirmation_no_speech_prob=.12345, confirmation_avg_logprob=-.23456,
                                    speaker_enabled=False, speaker_ready=False, speaker_reason='disabled')
        frozen = {key: value for key, value in successful.metric_snapshot().items()
                  if key.startswith('last_voice_wake_')}
        self.assertEqual(frozen['last_voice_wake_confirmation_no_speech_probability'], .123)
        self.assertEqual(frozen['last_voice_wake_confirmation_log_probability'], -.235)
        self.assertEqual(frozen['last_voice_wake_confirmation_result'], 'matched')
        self.assertIs(frozen['last_voice_wake_confirmation_name_detected'], True)
        self.assertTrue(all(value is None or type(value) in (str, int, float, bool) for value in frozen.values()))
        later = self.recognize('오늘 날씨 어때', stale_metrics=frozen,
                               expect_confirmation=False, expect_verification=False)
        for key, value in frozen.items():
            self.assertEqual(later.metric_snapshot()[key], value)
        self.assertEqual(later.metric_snapshot()['last_wake_confirmation_result'], 'not_attempted')
        self.assertNotIn('헤이 이나 일어나봐', repr(later.metric_snapshot()))
        self.assertNotIn('오늘 날씨 어때', repr(later.metric_snapshot()))

    def test_new_clip_clears_stale_speaker_result_and_records_only_scalar_diagnostics(self):
        control = self.recognize('다른 문장', no_speech_prob=.628, avg_logprob=-.079,
                                 expect_verification=False,
                                 stale_metrics={'last_wake_speaker_result': 'different_speaker',
                                                'last_wake_speaker_score': .4206,
                                                'last_wake_name_detected': True,
                                                'last_wake_clip_seconds': 99,
                                                'last_wake_check_at': 'old'})
        metrics = control.metric_snapshot()
        self.assertIsNone(metrics['last_wake_speaker_result'])
        self.assertIsNone(metrics['last_wake_speaker_score'])
        self.assertIs(metrics['last_wake_name_detected'], False)
        self.assertAlmostEqual(metrics['last_wake_clip_seconds'], .02, places=3)
        self.assertNotEqual(metrics['last_wake_check_at'], 'old')
        self.assertIsInstance(metrics['last_wake_check_at'], (str, int, float))
        self.assertNotIn('다른 문장', repr(metrics))

    def test_generation_change_during_override_speaker_check_still_rejects(self):
        def transition(control):
            control.pause()
            control.resume()
        control = self.recognize('이나', no_speech_prob=.628, avg_logprob=-.079,
                                 speaker_hook=transition)
        self.assertTrue(control.requests.empty())


class TypedChatTests(unittest.TestCase):
    def test_first_message_wakes_and_later_ones_join_the_open_session(self):
        from wake.local_wake import Control
        control = Control()
        control.standby()
        self.assertTrue(control.submit_chat('  안녕  '))
        generation, source = control.requests.get_nowait()
        self.assertEqual(source, ('chat', '안녕'))
        self.assertEqual(control.metric_snapshot()['last_wake_source'], 'text')   # the words are never recorded
        self.assertFalse(control.submit_chat('아직 안 돼'))          # woken, but the loop has not opened the chat
        control.begin_chat()
        self.assertTrue(control.submit_chat('둘째'))
        self.assertIsNone(control.end_chat(only_if_idle=True))      # a waiting message keeps it open
        self.assertEqual(control.next_chat(0), '둘째')
        self.assertIsNone(control.next_chat(0))
        self.assertTrue(control.submit_chat('늦은 말'))
        self.assertEqual(control.end_chat(), ['늦은 말'])
        for bad in ('', '   ', None, 'x' * 4001):
            self.assertFalse(control.submit_chat(bad))

    def test_text_only_blocks_voice_wake_but_not_typing(self):
        from wake.local_wake import Control
        control = Control()
        control.standby()
        control.text_only = True
        for source in ('voice', 'clap', 'motion'):
            self.assertFalse(control.request_wake(source))
        self.assertTrue(control.submit_chat('글자는 됩니다'))

    def test_chat_lines_are_handed_over_once(self):
        from wake.local_wake import Control
        control = Control()
        control.chat_post('ina', ' 안녕하세요 ')
        control.chat_post('note', '')
        self.assertEqual(control.chat_take(), [('ina', '안녕하세요')])
        self.assertEqual(control.chat_take(), [])

    def test_hotkey_needs_a_modifier_and_one_key(self):
        from screen.chat_window import parse_hotkey
        self.assertEqual(parse_hotkey('ctrl+alt+i'), (0x0003, ord('I')))
        self.assertEqual(parse_hotkey(' Win + Shift + Space '), (0x000C, 0x20))
        for bad in ('', None, 'i', 'ctrl', 'ctrl+alt+i+k', 'ctrl+??'):
            self.assertIsNone(parse_hotkey(bad))


if __name__ == '__main__':
    unittest.main()
