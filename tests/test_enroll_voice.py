import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch

from setup import enroll_voice
from wake.speaker_identity import SpeakerIdentityError


class EnrollVoiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'ina_settings.json').write_text(json.dumps({
            'speaker_verification': True, 'speaker_threshold': .72, 'microphone_device': 9,
        }), encoding='utf-8')
        self.status_path = self.root / 'logs' / 'status.json'
        self.status_path.parent.mkdir()
        self.write_status(False)
        self.root_patch = patch.object(enroll_voice, 'ROOT', self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.print_patch = patch('builtins.print')
        self.printed = self.print_patch.start()
        self.addCleanup(self.print_patch.stop)
        self.enterContext(patch.object(socket.socket, 'connect', side_effect=AssertionError('Network forbidden')))
        self.recognizer = MagicMock()
        self.recognizer.prepare.return_value = True
        self.recognizer.transcribe.return_value = {
            'accepted': True, 'text': '이나', 'reason': 'recognized',
            'no_speech_probability': .01, 'log_probability': -.1,
        }
        self.recognizer_factory = self.enterContext(patch(
            'voice.local_speech.get_local_recognizer', return_value=self.recognizer))
        self.enterContext(patch.object(enroll_voice, 'get_local_recognizer',
                                      self.recognizer_factory, create=True))

    def write_status(self, paused):
        self.status_path.write_text(json.dumps({'paused': paused}), encoding='utf-8')

    def test_status_never_pauses_or_records(self):
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina') as pause, patch.object(enroll_voice, '_record') as record:
            factory.return_value.status.return_value = {'enabled': True, 'ready': False, 'reason': 'profile_missing'}
            self.assertEqual(enroll_voice.main(['status']), 0)
            factory.return_value.status.assert_called_once()
            factory.return_value._backend.assert_not_called()
            pause.assert_not_called()
            record.assert_not_called()
            self.recognizer_factory.assert_not_called()
            self.recognizer.prepare.assert_not_called()

    def test_enter_is_required_for_every_recording_and_own_pause_is_resumed(self):
        events = []
        clips = [f'clip-{index}'.encode() for index in range(10)]
        recorded = iter(clips)

        def record_clip(device, seconds=8):
            events.append(('record', device, seconds))
            return next(recorded)

        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=True), patch.object(
                enroll_voice, '_record', side_effect=record_clip) as record, patch(
                'builtins.input', side_effect=lambda _: events.append(('enter', None)) or ''), patch(
                'core.control_events.signal', return_value=True) as signal:
            factory.return_value.enroll.return_value = {'enrolled': True}
            factory.return_value.assess_sample.return_value = {'accepted': True}
            factory.return_value.assess_enrollment.return_value = {'accepted': True}
            self.assertEqual(enroll_voice.main(['enroll']), 0)
            self.assertEqual(events, [('enter', None), ('record', 9, 8)] * 5
                             + [('enter', None), ('record', 9, 3)] * 5)
            self.assertEqual(record.call_args_list, [call(9)] * 5 + [call(9, seconds=3)] * 5)
            expected_sample_calls = [call(clip, sample_rate=16000) for clip in clips[:5]]
            expected_sample_calls += [call(clip, sample_rate=16000, kind='wake') for clip in clips[5:]]
            self.assertEqual(factory.return_value.assess_sample.call_args_list, expected_sample_calls)
            factory.return_value.assess_enrollment.assert_called_once_with(
                clips[:5], sample_rate=16000, threshold=.72, wake_recordings=clips[5:])
            factory.return_value.enroll.assert_called_once_with(
                clips[:5], sample_rate=16000, threshold=.72, wake_recordings=clips[5:])
            self.recognizer.prepare.assert_called_once_with()
            self.assertEqual(self.recognizer.transcribe.call_args_list,
                             [call(clip, sample_rate=16000, language='ko') for clip in clips[5:]])
            signal.assert_called_once_with(self.root, 'resume')

    def test_thirty_style_clips_require_enter_and_preserve_style_and_phrase_boundaries(self):
        clips = [f'style-clip-{index}'.encode() for index in range(30)]
        pending = iter(clips)
        events, diagnostics, assessed, saved = [], [], [], []

        def enter(_):
            events.append('enter')
            diagnostics.append(json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text()))
            return ''

        def record_clip(device, seconds=8):
            events.append(('record', device, seconds))
            return next(pending)

        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=True), patch.object(
                enroll_voice, '_record', side_effect=record_clip) as record, patch.object(
                enroll_voice, '_capture_sample', wraps=enroll_voice._capture_sample) as capture, patch(
                'builtins.input', side_effect=enter) as prompt, patch(
                'core.control_events.signal', return_value=True) as signal:
            verifier = factory.return_value
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_multistyle_enrollment.side_effect = lambda recordings, **kwargs: assessed.append(
                (list(recordings), kwargs)) or {'accepted': True}
            verifier.enroll_multistyle.side_effect = lambda recordings, **kwargs: saved.append(
                (list(recordings), kwargs)) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll-styles']), 0)
            self.assertEqual(events, (['enter', ('record', 9, 8)]*5
                                     + ['enter', ('record', 9, 3)]*5)*3)
            self.assertEqual(prompt.call_count, 30)
            self.assertEqual(record.call_args_list, ([call(9)]*5+[call(9, seconds=3)]*5)*3)
            self.assertEqual([item['clip_index'] for item in diagnostics], list(range(1, 31)))
            self.assertTrue(all(item['clip_total'] == 30 for item in diagnostics))
            self.assertEqual([item['voice_style'] for item in diagnostics],
                             ['normal']*10+['deep']*10+['dark']*10)
            self.assertEqual([item.args[2] for item in capture.call_args_list], list(range(10))*3)
            self.assertEqual([item.kwargs['style'] for item in capture.call_args_list],
                             [style for style in enroll_voice.VOICE_STYLES for _ in range(10)])
            for style in enroll_voice.VOICE_STYLES:
                self.assertIn(style[1], str(self.printed.call_args_list))
            expected_sample_calls = [call(clip, sample_rate=16000, kind='wake') if index % 10 >= 5
                                     else call(clip, sample_rate=16000) for index, clip in enumerate(clips)]
            self.assertEqual(verifier.assess_sample.call_args_list, expected_sample_calls)
            short_clips = [clip for index, clip in enumerate(clips) if index % 10 >= 5]
            self.assertEqual(self.recognizer.transcribe.call_args_list,
                             [call(clip, sample_rate=16000, language='ko') for clip in short_clips])
            self.recognizer.prepare.assert_called_once_with()
            expected = [(clips, {'sample_rate': 16000, 'threshold': .72})]
            self.assertEqual(assessed, expected)
            self.assertEqual(saved, expected)
            verifier.assess_enrollment.assert_not_called()
            verifier.assess_wake_enrollment.assert_not_called()
            verifier.enroll.assert_not_called()
            verifier.enroll_wake.assert_not_called()
            signal.assert_called_once_with(self.root, 'resume')

    def test_thirtieth_style_retry_replaces_only_last_dark_wake_clip(self):
        clips = [f'clip-{index}'.encode() for index in range(30)]
        assessments, saved, diagnostics = [], [], []

        def assess(recordings, **kwargs):
            assessments.append(list(recordings))
            if len(assessments) == 1:
                return {'accepted': False, 'reason': 'wake_enrollment_inconsistent', 'retry_index': 29}
            return {'accepted': True}

        def enter(_):
            diagnostics.append(json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text()))
            return ''

        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=False), patch.object(
                enroll_voice, '_record', side_effect=clips+[b'last-dark-retry']) as record, patch(
                'builtins.input', side_effect=enter) as prompt:
            verifier = factory.return_value
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_multistyle_enrollment.side_effect = assess
            verifier.enroll_multistyle.side_effect = lambda recordings, **kwargs: saved.append(
                (list(recordings), kwargs)) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll-styles']), 0)
            replaced = clips[:29]+[b'last-dark-retry']
            self.assertEqual(assessments, [clips, replaced])
            self.assertEqual(saved, [(replaced, {'sample_rate': 16000, 'threshold': .72})])
            self.assertEqual((record.call_count, prompt.call_count), (31, 31))
            self.assertEqual(record.call_args, call(9, seconds=3))
            self.assertEqual(verifier.assess_sample.call_args,
                             call(b'last-dark-retry', sample_rate=16000, kind='wake'))
            self.assertEqual(self.recognizer.transcribe.call_args,
                             call(b'last-dark-retry', sample_rate=16000, language='ko'))
            self.assertEqual([item['clip_index'] for item in diagnostics], list(range(1, 31))+[30])
            self.assertEqual((diagnostics[-1]['voice_style'], diagnostics[-1]['clip_total']), ('dark', 30))
            verifier.enroll_multistyle.assert_called_once()

    def test_cancel_before_thirtieth_style_clip_preserves_previous_profile(self):
        previous = self.root/'runtime'/'speaker-profile'/'profile.json'
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b'existing-synthetic-profile')
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=True), patch.object(
                enroll_voice, '_record', return_value=b'pcm') as record, patch(
                'builtins.input', side_effect=['']*29+['q']) as prompt, patch(
                'core.control_events.signal', return_value=True) as signal:
            verifier = factory.return_value
            verifier.assess_sample.return_value = {'accepted': True}
            self.assertEqual(enroll_voice.main(['enroll-styles']), 1)
            self.assertEqual((record.call_count, prompt.call_count), (29, 30))
            self.assertEqual(self.recognizer.transcribe.call_count, 14)
            verifier.assess_multistyle_enrollment.assert_not_called()
            verifier.enroll_multistyle.assert_not_called()
            verifier.enroll.assert_not_called()
            verifier.enroll_wake.assert_not_called()
            self.assertEqual(previous.read_bytes(), b'existing-synthetic-profile')
            signal.assert_called_once_with(self.root, 'resume')
            status = json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text())
            self.assertEqual((status['stage'], status['clip_total']), ('cancelled', 30))

    def test_wake_phrase_check_accepts_only_exact_name_with_sufficient_confidence(self):
        for text, accepted, reason, probability, confidence, expected in (
            ('  이나! ', True, 'recognized', .01, -.2, None),
            ('이나', False, 'low_confidence', .95, -.4, None),
            ('이나', False, 'low_confidence', .95, -.401, 'wake_phrase_unclear'),
            ('이나 이나', True, 'recognized', .01, -.1, 'wrong_wake_phrase'),
            ('이나 오늘 할 일을 알려 줘', True, 'recognized', .01, -.1, 'wrong_wake_phrase'),
            ('헤이 이나', True, 'recognized', .01, -.1, 'wrong_wake_phrase'),
            ('다른 말', False, 'low_confidence', .95, -.1, 'wrong_wake_phrase'),
            ('', False, 'empty', .99, -.1, 'wake_phrase_unclear'),
            ('이나', False, 'recognition_error', .01, -.1, 'recognition_error'),
        ):
            with self.subTest(text=text, confidence=confidence, reason=reason):
                self.recognizer.transcribe.return_value = {
                    'text': text, 'accepted': accepted, 'reason': reason,
                    'no_speech_probability': probability, 'log_probability': confidence,
                }
                if expected is None:
                    self.assertIsNone(enroll_voice._check_wake_recording(self.recognizer, b'pcm'))
                else:
                    with self.assertRaises(SpeakerIdentityError) as caught:
                        enroll_voice._check_wake_recording(self.recognizer, b'pcm')
                    self.assertEqual(caught.exception.reason, expected)
                self.assertEqual(self.recognizer.transcribe.call_args, call(b'pcm', sample_rate=16000, language='ko'))

    def test_short_wrong_sentence_is_retried_without_transcript_leakage(self):
        verifier = MagicMock()
        verifier.assess_sample.return_value = {'accepted': True, 'voiced_seconds': .8}
        private_text = '이나 내 비밀 문장 PRIVATE_PHRASE'
        self.recognizer.transcribe.side_effect = [
            {'accepted': True, 'text': private_text, 'reason': 'recognized'},
            {'accepted': True, 'text': '이나', 'reason': 'recognized'},
        ]
        diagnostics = []

        def enter(_):
            diagnostics.append(json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text()))
            return ''

        with patch.object(enroll_voice, '_record', side_effect=[b'bad', b'good']) as record, patch(
                'builtins.input', side_effect=enter):
            self.assertEqual(enroll_voice._capture_sample(verifier, 9, 5, recognizer=self.recognizer), b'good')
        self.assertEqual(record.call_args_list, [call(9, seconds=3)]*2)
        self.assertEqual(verifier.assess_sample.call_args_list,
                         [call(b'bad', sample_rate=16000, kind='wake'),
                          call(b'good', sample_rate=16000, kind='wake')])
        self.assertEqual(diagnostics[1]['error_code'], 'wrong_wake_phrase')
        self.assertEqual(diagnostics[1]['clip_index'], 6)
        self.assertNotIn('PRIVATE_PHRASE', json.dumps(diagnostics))
        self.assertNotIn('PRIVATE_PHRASE', str(self.printed.call_args_list))
        verifier.enroll.assert_not_called()
        verifier.enroll_wake.assert_not_called()

    def test_phrase_check_fails_closed_without_local_recognizer(self):
        with self.assertRaises(SpeakerIdentityError) as caught:
            enroll_voice._check_wake_recording(None, b'pcm')
        self.assertEqual(caught.exception.reason, 'model_missing')

    def test_wake_only_records_five_short_clips_and_keeps_long_profile_path_separate(self):
        clips = [f'wake-{index}'.encode() for index in range(5)]
        order, diagnostics = [], []
        assessed, saved = [], []
        self.recognizer.prepare.side_effect = lambda: order.append('prepare') or True

        def enter(_):
            order.append('enter')
            diagnostics.append(json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text()))
            return ''

        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', side_effect=lambda _: order.append('pause') or True), patch.object(
                enroll_voice, '_record', side_effect=clips) as record, patch(
                'builtins.input', side_effect=enter) as prompt, patch(
                'core.control_events.signal', return_value=True) as signal:
            verifier = factory.return_value
            verifier.status.return_value = {'ready': True}
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_wake_enrollment.side_effect = lambda recordings, **kwargs: assessed.append(
                (list(recordings), kwargs)) or {'accepted': True}
            verifier.enroll_wake.side_effect = lambda recordings, **kwargs: saved.append(
                (list(recordings), kwargs)) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll-wake']), 0)
            self.assertEqual(order, ['prepare', 'pause']+['enter']*5)
            self.assertEqual(record.call_args_list, [call(9, seconds=3)]*5)
            self.assertEqual(prompt.call_count, 5)
            self.assertEqual([item['clip_index'] for item in diagnostics], [1, 2, 3, 4, 5])
            self.assertTrue(all(item['clip_total'] == 5 for item in diagnostics))
            self.assertEqual(assessed, [(clips, {'sample_rate': 16000})])
            self.assertEqual(saved, [(clips, {'sample_rate': 16000})])
            verifier.assess_enrollment.assert_not_called()
            verifier.enroll.assert_not_called()
            self.recognizer.prepare.assert_called_once_with()
            self.assertEqual(self.recognizer.transcribe.call_args_list,
                             [call(clip, sample_rate=16000, language='ko') for clip in clips])
            signal.assert_called_once_with(self.root, 'resume')
            self.assertEqual(json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text())['clip_total'], 5)

    def test_wake_only_fifth_heldout_retry_retains_first_four(self):
        clips = [f'wake-{index}'.encode() for index in range(5)]
        saved = []
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=False), patch.object(
                enroll_voice, '_record', side_effect=clips+[b'replacement']) as record, patch(
                'builtins.input', return_value='') as prompt:
            verifier = factory.return_value
            verifier.status.return_value = {'ready': True}
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_wake_enrollment.side_effect = [
                {'accepted': False, 'reason': 'wake_enrollment_inconsistent', 'retry_index': 4},
                {'accepted': True}]
            verifier.enroll_wake.side_effect = lambda recordings, **kwargs: saved.extend(recordings) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll-wake']), 0)
            self.assertEqual((record.call_count, prompt.call_count), (6, 6))
            self.assertEqual(record.call_args_list, [call(9, seconds=3)]*6)
            verifier.enroll_wake.assert_called_once()
            self.assertEqual(verifier.enroll_wake.call_args.kwargs, {'sample_rate': 16000})
            self.assertEqual(saved, clips[:4]+[b'replacement'])
            verifier.enroll.assert_not_called()

    def test_wake_only_rejects_missing_base_profile_before_prepare_pause_or_record(self):
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina') as pause, patch.object(enroll_voice, '_record') as record:
            verifier = factory.return_value
            verifier.status.return_value = {'ready': False, 'reason': 'profile_missing'}
            self.assertEqual(enroll_voice.main(['enroll-wake']), 1)
            self.recognizer.prepare.assert_not_called()
            pause.assert_not_called()
            record.assert_not_called()
            verifier.enroll_wake.assert_not_called()

    def test_wake_only_invalid_retry_index_offers_local_one_to_five_selection(self):
        clips = [f'wake-{index}'.encode() for index in range(5)]
        saved = []
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=False), patch.object(
                enroll_voice, '_record', side_effect=clips+[b'manual-fifth']) as record, patch(
                'builtins.input', side_effect=['']*5+['5', '']) as prompt:
            verifier = factory.return_value
            verifier.status.return_value = {'ready': True}
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_wake_enrollment.side_effect = [
                {'accepted': False, 'reason': 'wake_enrollment_inconsistent', 'retry_index': 9},
                {'accepted': True}]
            verifier.enroll_wake.side_effect = lambda recordings, **kwargs: saved.extend(recordings) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll-wake']), 0)
            self.assertEqual((record.call_count, prompt.call_count), (6, 7))
            self.assertIn('1~5', prompt.call_args_list[5].args[0])
            self.assertEqual(saved, clips[:4]+[b'manual-fifth'])
            self.assertEqual(record.call_args, call(9, seconds=3))

    def test_failed_local_model_preparation_never_pauses_or_records(self):
        self.recognizer.prepare.return_value = False
        for command in ('enroll', 'enroll-wake', 'enroll-styles'):
            with self.subTest(command=command), patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                    enroll_voice, '_pause_ina') as pause, patch.object(enroll_voice, '_record') as record:
                verifier = factory.return_value
                verifier.status.return_value = {'ready': True}
                self.assertEqual(enroll_voice.main([command]), 1)
                pause.assert_not_called()
                record.assert_not_called()
                verifier.enroll.assert_not_called()
                verifier.enroll_wake.assert_not_called()
                verifier.enroll_multistyle.assert_not_called()

    def test_wake_only_cancellation_keeps_previous_profile_without_saving(self):
        previous = self.root/'runtime'/'speaker-profile'/'profile.json'
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b'existing-synthetic-profile')
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=True), patch.object(
                enroll_voice, '_record', return_value=b'pcm') as record, patch(
                'builtins.input', side_effect=['', '', 'q']), patch(
                'core.control_events.signal', return_value=True) as signal:
            verifier = factory.return_value
            verifier.status.return_value = {'ready': True}
            verifier.assess_sample.return_value = {'accepted': True}
            self.assertEqual(enroll_voice.main(['enroll-wake']), 1)
            self.assertEqual(record.call_args_list, [call(9, seconds=3)]*2)
            verifier.enroll.assert_not_called()
            verifier.enroll_wake.assert_not_called()
            self.assertEqual(previous.read_bytes(), b'existing-synthetic-profile')
            signal.assert_called_once_with(self.root, 'resume')
            status = json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text())
            self.assertEqual((status['stage'], status['clip_total']), ('cancelled', 5))

    def test_rejected_clip_is_retried_without_losing_accepted_clips(self):
        saved = []
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=False), patch.object(
                enroll_voice, '_record', side_effect=[b'A', b'quiet']+list(bytes([letter]) for letter in range(66, 75))) as record, patch(
                'builtins.input', return_value='') as prompt:
            verifier = factory.return_value
            verifier.assess_sample.side_effect = [{'accepted': True}, {'accepted': False, 'reason': 'speech_too_short'},
                                                   *[{'accepted': True} for _ in range(9)]]
            verifier.assess_enrollment.return_value = {'accepted': True}
            verifier.enroll.side_effect = lambda recordings, **options: saved.extend(
                recordings+options['wake_recordings']) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll']), 0)
            self.assertEqual(saved, [bytes([letter]) for letter in range(65, 75)])
            self.assertEqual((record.call_count, prompt.call_count), (11, 11))
            status = json.loads((self.root / 'logs' / 'voice-enrollment-status.json').read_text())
            self.assertEqual(status['stage'], 'complete')
            self.assertEqual(set(status), {'stage', 'error_code', 'clip_index', 'clip_total', 'updated_at'})
            self.assertEqual(status['clip_total'], 10)

    def test_consistency_retry_replaces_only_identified_outlier(self):
        saved = []
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=False), patch.object(
                enroll_voice, '_record', side_effect=[b'A', b'outlier']
                +[bytes([letter]) for letter in range(67, 75)]+[b'B']) as record, patch(
                'builtins.input', return_value='') as prompt:
            verifier = factory.return_value
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_enrollment.side_effect = [
                {'accepted': False, 'reason': 'enrollment_inconsistent', 'retry_index': 1}, {'accepted': True}]
            verifier.enroll.side_effect = lambda recordings, **options: saved.extend(
                recordings+options['wake_recordings']) or {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll']), 0)
            self.assertEqual(saved, [bytes([letter]) for letter in range(65, 75)])
            self.assertEqual((record.call_count, prompt.call_count), (11, 11))
            self.assertEqual(verifier.enroll.call_args.kwargs['threshold'], .72)

    def test_tenth_heldout_wake_retry_preserves_every_other_accepted_clip(self):
        clips = [f'clip-{index}'.encode() for index in range(10)]
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=False), patch.object(
                enroll_voice, '_record', side_effect=clips+[b'new-heldout']) as record, patch(
                'builtins.input', return_value='') as prompt:
            verifier = factory.return_value
            verifier.assess_sample.return_value = {'accepted': True}
            verifier.assess_enrollment.side_effect = [
                {'accepted': False, 'reason': 'wake_enrollment_inconsistent', 'retry_index': 9},
                {'accepted': True}]
            verifier.enroll.return_value = {'enrolled': True}
            self.assertEqual(enroll_voice.main(['enroll']), 0)
            self.assertEqual((record.call_count, prompt.call_count), (11, 11))
            self.assertEqual(record.call_args, call(9, seconds=3))
            self.assertEqual(verifier.assess_sample.call_args,
                             call(b'new-heldout', sample_rate=16000, kind='wake'))
            verifier.enroll.assert_called_once_with(clips[:5], sample_rate=16000, threshold=.72,
                                                    wake_recordings=clips[5:9]+[b'new-heldout'])
            self.assertEqual(verifier.assess_enrollment.call_args_list[0].kwargs['wake_recordings'], clips[5:])

    def test_invalid_engine_retry_indices_use_manual_tenth_selection_without_crashing(self):
        clips = [f'clip-{index}'.encode() for index in range(10)]
        for retry_index in (None, -1, 10, True, '9', 9.0):
            with self.subTest(retry_index=retry_index), patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                    enroll_voice, '_pause_ina', return_value=False), patch.object(
                    enroll_voice, '_record', side_effect=clips+[b'manual-tenth']) as record, patch(
                    'builtins.input', side_effect=['']*10+['10', '']) as prompt:
                verifier = factory.return_value
                verifier.assess_sample.return_value = {'accepted': True}
                verifier.assess_enrollment.side_effect = [
                    {'accepted': False, 'reason': 'wake_enrollment_inconsistent', 'retry_index': retry_index},
                    {'accepted': True}]
                verifier.enroll.return_value = {'enrolled': True}
                self.assertEqual(enroll_voice.main(['enroll']), 0)
                self.assertEqual((record.call_count, prompt.call_count), (11, 12))
                verifier.enroll.assert_called_once_with(clips[:5], sample_rate=16000, threshold=.72,
                                                        wake_recordings=clips[5:9]+[b'manual-tenth'])

    def test_cancel_midway_through_ten_keeps_previous_profile_and_does_not_save(self):
        previous = self.root/'runtime'/'speaker-profile'/'profile.json'
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b'existing-synthetic-profile')
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=True), patch.object(
                enroll_voice, '_record', return_value=b'pcm') as record, patch(
                'builtins.input', side_effect=['']*7+['q']), patch(
                'core.control_events.signal', return_value=True) as signal:
            verifier = factory.return_value
            verifier.assess_sample.return_value = {'accepted': True}
            self.assertEqual(enroll_voice.main(['enroll']), 1)
            self.assertEqual(record.call_args_list, [call(9)]*5+[call(9, seconds=3)]*2)
            verifier.assess_enrollment.assert_not_called()
            verifier.enroll.assert_not_called()
            self.assertEqual(previous.read_bytes(), b'existing-synthetic-profile')
            signal.assert_called_once_with(self.root, 'resume')
            status = json.loads((self.root/'logs'/'voice-enrollment-status.json').read_text())
            self.assertEqual(status['stage'], 'cancelled')
            self.assertEqual(status['clip_total'], 10)

    def test_error_status_contains_only_safe_metadata(self):
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory:
            factory.return_value._backend.side_effect = RuntimeError('secret raw exception text')
            self.assertEqual(enroll_voice.main(['enroll']), 1)
            status_text = (self.root / 'logs' / 'voice-enrollment-status.json').read_text()
            self.assertNotIn('secret', status_text)
            self.assertEqual(json.loads(status_text)['error_code'], 'RuntimeError')
            self.assertEqual(json.loads(status_text)['stage'], 'failed')

    def test_safe_quality_is_kept_until_user_starts_retry(self):
        observed = []
        verifier = MagicMock()
        verifier.assess_sample.side_effect = [
            {'accepted': False, 'reason': 'speech_too_short', 'duration_seconds': 8,
             'voiced_seconds': .8, 'rms': .004, 'embedding': [1, 2], 'text': 'private'},
            {'accepted': True}]

        def enter(_):
            observed.append(json.loads((self.root / 'logs' / 'voice-enrollment-status.json').read_text()))
            return ''

        with patch.object(enroll_voice, '_record', return_value=b'pcm'), patch('builtins.input', side_effect=enter):
            self.assertEqual(enroll_voice._capture_sample(verifier, 9, 0), b'pcm')
        self.assertEqual(observed[1]['stage'], 'awaiting_recording')
        self.assertEqual(observed[1]['error_code'], 'speech_too_short')
        self.assertEqual(observed[1]['quality'], {'duration_seconds': 8.0, 'voiced_seconds': .8, 'rms': .004})

    def test_failed_console_waits_only_if_interactive(self):
        for interactive in (False, True):
            with self.subTest(interactive=interactive), patch.object(enroll_voice, 'main', return_value=1), patch.object(
                    enroll_voice.sys, 'stdin') as stdin, patch('builtins.input', return_value='') as prompt:
                stdin.isatty.return_value = interactive
                self.assertEqual(enroll_voice.run_cli(['enroll']), 1)
                self.assertEqual(prompt.call_count, int(interactive))
        with patch.object(enroll_voice, 'main', return_value=0), patch('builtins.input') as prompt:
            self.assertEqual(enroll_voice.run_cli(['enroll']), 0)
            prompt.assert_not_called()

    def test_cancelling_before_enter_never_records_and_resumes_only_own_pause(self):
        for paused_here in (False, True):
            with self.subTest(paused_here=paused_here), patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                    enroll_voice, '_pause_ina', return_value=paused_here), patch.object(enroll_voice, '_record') as record, patch(
                    'builtins.input', side_effect=KeyboardInterrupt), patch('core.control_events.signal', return_value=True) as signal:
                self.assertEqual(enroll_voice.main(['enroll']), 1)
                record.assert_not_called()
                factory.return_value.enroll.assert_not_called()
                self.assertEqual(signal.call_count, int(paused_here))

    def test_capture_error_resumes_and_does_not_replace_profile(self):
        with patch.object(enroll_voice, 'SpeakerIdentity') as factory, patch.object(
                enroll_voice, '_pause_ina', return_value=True), patch.object(
                enroll_voice, '_record', side_effect=RuntimeError('device unavailable')), patch(
                'builtins.input', return_value=''), patch('core.control_events.signal', side_effect=OSError) as signal:
            self.assertEqual(enroll_voice.main(['enroll']), 1)
            factory.return_value.enroll.assert_not_called()
            signal.assert_called_once_with(self.root, 'resume')

    def test_no_microphone_use_when_pause_is_not_acknowledged(self):
        with patch.object(enroll_voice, 'SpeakerIdentity'), patch.object(
                enroll_voice, '_pause_ina', side_effect=SpeakerIdentityError('assistant_pause_failed')), patch.object(
                enroll_voice, '_record') as record, patch('builtins.input') as prompt, patch('core.control_events.signal') as signal:
            self.assertEqual(enroll_voice.main(['enroll']), 1)
            record.assert_not_called()
            prompt.assert_not_called()
            signal.assert_not_called()

    def test_pause_does_nothing_if_not_running_or_already_paused(self):
        with patch('core.desktop_runtime.is_running', return_value=False), patch('core.control_events.signal') as signal:
            self.assertFalse(enroll_voice._pause_ina(self.root))
            signal.assert_not_called()
        self.write_status(True)
        with patch('core.desktop_runtime.is_running', return_value=True), patch('core.control_events.signal') as signal:
            self.assertFalse(enroll_voice._pause_ina(self.root))
            signal.assert_not_called()

    def test_pause_waits_for_new_status_before_owning_pause(self):
        previous = self.status_path.stat().st_mtime_ns

        def acknowledge(root, command):
            self.assertEqual((root, command), (self.root, 'pause'))
            self.write_status(True)
            os.utime(self.status_path, ns=(previous + 10_000_000, previous + 10_000_000))
            return True

        with patch('core.desktop_runtime.is_running', return_value=True), patch(
                'core.control_events.signal', side_effect=acknowledge) as signal, patch('setup.enroll_voice.time.sleep'):
            self.assertTrue(enroll_voice._pause_ina(self.root))
            signal.assert_called_once()

    def test_pause_rejects_stale_status_and_has_bounded_timeout(self):
        os.utime(self.status_path, (1, 1))
        with patch('core.desktop_runtime.is_running', return_value=True), patch('core.control_events.signal') as signal:
            with self.assertRaisesRegex(SpeakerIdentityError, 'assistant_status_unavailable'):
                enroll_voice._pause_ina(self.root)
            signal.assert_not_called()
        self.write_status(False)
        with patch('core.desktop_runtime.is_running', return_value=True), patch(
                'core.control_events.signal', return_value=True), patch('setup.enroll_voice.time.monotonic', side_effect=[0, 6]):
            with self.assertRaisesRegex(SpeakerIdentityError, 'assistant_pause_failed'):
                enroll_voice._pause_ina(self.root)


if __name__ == '__main__':
    unittest.main()
