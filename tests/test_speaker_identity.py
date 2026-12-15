import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from wake import speaker_identity as speaker


def vector(index=0):
    result = np.zeros(192, dtype=np.float32)
    result[index] = 1
    return result


def pcm(seconds=1, rate=16000):
    # Synthetic sine wave, not a user's recording; fake VAD defines test speech.
    return np.rint(np.sin(np.arange(round(seconds * rate)) * .1) * 4000).astype('<i2').tobytes()


def wake_reference(index):
    return {'embedding': vector(index).tolist(), 'phrase': '이나',
            'training_samples': 3, 'validation_samples': 2}


def style_references():
    return [{'name': name, 'embedding': vector(index).tolist(), 'wake': wake_reference(index + 1)}
            for name, index in (('deep', 2), ('dark', 4))]


def thirty_clips():
    return ([pcm(8)] * 5 + [pcm(3)] * 5) * 3


def thirty_embeddings():
    values = []
    for index in (0, 2, 4):
        values += [vector(index)] * 5 + [vector(index + 1)] * 3
        values += [.8 * vector(index + 1) + .6 * vector(10)] * 2
    return values


class SpeakerIdentityTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent))
        self.root = Path(self.directory)
        self.model = self.root / speaker.MODEL_RELATIVE
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b'fake model for isolated tests')
        self.digest = hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.enterContext(patch.object(speaker, 'MODEL_SHA256', self.digest))
        self.vad = Mock()
        self.vad.is_speech.return_value = True
        self.enterContext(patch.dict('sys.modules', {'webrtcvad': SimpleNamespace(Vad=Mock(return_value=self.vad))}))
        self.stream = SimpleNamespace(accept_waveform=Mock(), input_finished=Mock())
        self.extractor = SimpleNamespace(create_stream=Mock(return_value=self.stream),
                                        is_ready=Mock(return_value=True), compute=Mock(return_value=vector()))
        self.factory = Mock(return_value=self.extractor)
        self.verifier = speaker.SpeakerIdentity({'speaker_verification': True}, self.root,
                                                extractor_factory=self.factory)

    def profile(self, embedding=None, **extra):
        target = self.root / speaker.PROFILE_RELATIVE
        target.parent.mkdir(parents=True, exist_ok=True)
        content = {'schema': 1, 'model_sha256': self.digest, 'threshold': .60,
                   'embedding': (vector() if embedding is None else embedding).tolist(), **extra}
        target.write_text(json.dumps(content), encoding='utf-8')
        return target

    def test_disabled_is_noop_without_profile_model_or_backend(self):
        disabled = speaker.SpeakerIdentity({}, self.root, extractor_factory=self.factory)
        self.assertEqual(disabled.verify(None), {'accepted': True, 'reason': 'disabled', 'score': None})
        self.factory.assert_not_called()
        self.assertEqual(disabled.status()['reason'], 'disabled')

    def test_enabled_without_profile_fails_closed_and_never_loads_model(self):
        result = self.verifier.verify(pcm(), sample_rate=16000)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'profile_missing')
        self.factory.assert_not_called()
        self.assertEqual(self.verifier.status(), {'enabled': True, 'ready': False, 'reason': 'profile_missing'})

    def test_owner_matches_other_speaker_does_not_and_model_is_shared(self):
        self.profile()
        result = self.verifier.verify(pcm(), sample_rate=16000)
        self.assertEqual(result, {'accepted': True, 'reason': 'matched', 'score': 1.0})
        self.extractor.compute.return_value = vector(1)
        result = self.verifier.verify(pcm(), sample_rate=16000)
        self.assertEqual(result, {'accepted': False, 'reason': 'different_speaker', 'score': 0.0})
        self.factory.assert_called_once()
        self.assertEqual(self.verifier.status()['reason'], 'ready')

    def test_24k_active_audio_is_resampled_for_same_local_embedding_backend(self):
        self.profile()
        self.assertTrue(self.verifier.verify(pcm(rate=24000), sample_rate=24000)['accepted'])
        fed = self.stream.accept_waveform.call_args.kwargs
        self.assertEqual(fed['sample_rate'], 16000)
        self.assertEqual(fed['waveform'].shape, (16000,))
        self.assertEqual(fed['waveform'].dtype, np.float32)

    def test_missing_corrupt_and_wrong_model_profiles_fail_closed(self):
        target = self.profile()
        for contents in ('not json', json.dumps({'schema': 1, 'model_sha256': 'wrong', 'embedding': vector().tolist()}),
                         json.dumps({'schema': 1, 'model_sha256': self.digest, 'embedding': [0] * 192})):
            target.write_text(contents, encoding='utf-8')
            self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'profile_invalid')
        self.factory.assert_not_called()

    def test_profile_is_loaded_when_enrolled_later_and_reloaded_after_replacement(self):
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'profile_missing')
        target = self.profile()
        self.assertTrue(self.verifier.verify(pcm(), sample_rate=16000)['accepted'])
        before = target.stat().st_mtime_ns
        self.profile(vector(1))
        os.utime(target, ns=(before + 1_000_000, before + 1_000_000))
        self.assertFalse(self.verifier.verify(pcm(), sample_rate=16000)['accepted'])
        target.unlink()
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'profile_missing')

    def test_missing_model_wrong_checksum_or_backend_never_accepts(self):
        self.profile()
        self.model.unlink()
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'model_missing')
        self.model.write_bytes(b'wrong model')
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'model_mismatch')
        self.model.write_bytes(b'fake model for isolated tests')
        verifier = speaker.SpeakerIdentity({'speaker_verification': True}, self.root)
        with patch.dict('sys.modules', {'sherpa_onnx': None}):
            self.assertEqual(verifier.verify(pcm(), sample_rate=16000)['reason'], 'backend_missing')

    def test_short_quiet_clipped_and_non_speech_clips_are_not_identity_matches(self):
        self.profile()
        self.assertEqual(self.verifier.verify(pcm(.2), sample_rate=16000)['reason'], 'speech_too_short')
        self.assertEqual(self.verifier.verify(b'\0' * 32000, sample_rate=16000)['reason'], 'audio_too_quiet')
        self.assertEqual(self.verifier.verify(b'\xff\x7f' * 16000, sample_rate=16000)['reason'], 'audio_clipped')
        self.vad.is_speech.return_value = False
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'speech_too_short')
        self.factory.assert_not_called()

    def test_cancel_before_and_after_embedding_prevents_acceptance(self):
        self.profile()
        self.assertEqual(self.verifier.verify(pcm(), cancelled=lambda: True)['reason'], 'cancelled')
        self.factory.assert_not_called()
        cancelled = [False]
        def compute(stream):
            cancelled[0] = True
            return vector()
        self.extractor.compute.side_effect = compute
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000,
            cancelled=lambda: cancelled[0])['reason'], 'cancelled')

    def test_invalid_input_and_backend_failure_return_safe_rejection(self):
        self.profile()
        for clip, rate in ((b'1', 16000), (b'', 16000), (pcm(), 22050), (object(), 16000)):
            self.assertEqual(self.verifier.verify(clip, sample_rate=rate)['reason'], 'invalid_audio')
        self.extractor.compute.side_effect = RuntimeError('PRIVATE backend text')
        result = self.verifier.verify(pcm(), sample_rate=16000)
        self.assertEqual(result['reason'], 'verification_error')
        self.assertNotIn('PRIVATE', json.dumps(result))

    def test_enrollment_writes_only_profile_and_inconsistent_samples_preserve_old_profile(self):
        result = self.verifier.enroll([pcm(8)] * 3)
        self.assertTrue(result['enrolled'])
        target = self.root / speaker.PROFILE_RELATIVE
        profile = json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual(len(profile['embedding']), 192)
        self.assertEqual(profile['model_sha256'], self.digest)
        self.assertEqual(list(target.parent.iterdir()), [target])
        original = target.read_bytes()
        self.extractor.compute.side_effect = [vector(0), vector(1), vector(2)]
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll([pcm(8)] * 3)
        self.assertEqual(caught.exception.reason, 'enrollment_inconsistent')
        self.assertEqual(target.read_bytes(), original)

    def test_cancelled_or_insufficient_enrollment_never_creates_profile(self):
        with self.assertRaises(speaker.SpeakerIdentityError):
            self.verifier.enroll([pcm(8)] * 3, cancelled=lambda: True)
        with self.assertRaises(speaker.SpeakerIdentityError):
            self.verifier.enroll([pcm(1)] * 3)
        self.assertFalse(self.verifier.profile_path.exists())

    def test_assess_sample_checks_quality_and_embedding_without_profile_access(self):
        with patch.object(self.verifier, '_load_profile', side_effect=AssertionError('profile read')):
            result = self.verifier.assess_sample(pcm(8))
        self.assertTrue(result['accepted'])
        self.assertEqual(result['reason'], 'ready')
        self.assertEqual(result['duration_seconds'], 8.0)
        self.assertEqual(result['voiced_seconds'], 8.0)
        self.assertGreater(result['rms'], .002)
        self.assertEqual(result['clipped_fraction'], 0.0)
        self.extractor.compute.assert_called_once()
        self.assertFalse(self.verifier.profile_path.exists())
        self.assertTrue(all(value is None or isinstance(value, (str, bool, float, int))
                            for value in result.values()))

    def test_assess_sample_reports_vad_duration_before_next_recording(self):
        self.vad.is_speech.side_effect = [True] * 100 + [False] * 300
        result = self.verifier.assess_sample(pcm(8))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'speech_too_short')
        self.assertEqual(result['duration_seconds'], 8.0)
        self.assertEqual(result['voiced_seconds'], 2.0)
        self.assertGreater(result['rms'], .002)
        self.factory.assert_not_called()

    def test_assess_sample_explains_silence_and_clipping_without_model_load(self):
        result = self.verifier.assess_sample(b'\0' * (8 * 16000 * 2))
        self.assertEqual(result['reason'], 'audio_too_quiet')
        self.assertEqual(result['rms'], 0.0)
        result = self.verifier.assess_sample(b'\xff\x7f' * (8 * 16000))
        self.assertEqual(result['reason'], 'audio_clipped')
        self.assertEqual(result['clipped_fraction'], 1.0)
        self.factory.assert_not_called()

    def test_assess_sample_enforces_enrollment_duration_and_resamples_24k(self):
        for seconds in (5, 11):
            self.assertEqual(self.verifier.assess_sample(pcm(seconds))['reason'], 'invalid_enrollment')
        self.assertTrue(self.verifier.assess_sample(pcm(8, 24000), sample_rate=24000)['accepted'])
        self.assertEqual(self.stream.accept_waveform.call_args.kwargs['waveform'].size, 8 * 16000)

    def test_assess_sample_rejects_backend_failure_without_exposing_error(self):
        self.extractor.is_ready.return_value = False
        self.assertEqual(self.verifier.assess_sample(pcm(8))['reason'], 'speech_too_short')
        self.extractor.is_ready.return_value = True
        self.extractor.compute.side_effect = RuntimeError('PRIVATE backend text')
        result = self.verifier.assess_sample(pcm(8))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'assessment_error')
        self.assertNotIn('PRIVATE', json.dumps(result))
        self.assertFalse(self.verifier.profile_path.exists())

    def test_assess_sample_cancellation_after_embedding_preserves_profile(self):
        target = self.profile()
        original = target.read_bytes()
        cancelled = [False]
        def compute(stream):
            cancelled[0] = True
            return vector()
        self.extractor.compute.side_effect = compute
        result = self.verifier.assess_sample(pcm(8), cancelled=lambda: cancelled[0])
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'cancelled')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_assess_enrollment_suggests_only_clear_outlier_without_saving(self):
        for outlier in range(3):
            with self.subTest(outlier=outlier):
                self.extractor.compute.side_effect = [vector(1 if i == outlier else 0) for i in range(3)]
                result = self.verifier.assess_enrollment([pcm(8)] * 3)
                self.assertFalse(result['accepted'])
                self.assertEqual(result['reason'], 'enrollment_inconsistent')
                self.assertEqual(result['retry_index'], outlier)
                self.assertIsInstance(result['consistency'], float)
                self.assertFalse(self.verifier.profile_path.exists())
                self.assertNotIn('embedding', result)

    def test_assess_enrollment_does_not_guess_ambiguous_outlier_or_lower_threshold(self):
        self.extractor.compute.side_effect = [vector(0), vector(1), vector(2)]
        result = self.verifier.assess_enrollment([pcm(8)] * 3, threshold=.52)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'enrollment_inconsistent')
        self.assertAlmostEqual(result['consistency'], 1 / np.sqrt(3), places=4)
        self.assertIsNone(result['retry_index'])
        self.assertFalse(self.verifier.profile_path.exists())

    def test_assess_enrollment_and_enroll_use_same_success_criteria(self):
        result = self.verifier.assess_enrollment([pcm(8)] * 3)
        self.assertEqual(result, {'accepted': True, 'reason': 'ready',
                                 'consistency': 1.0, 'retry_index': None})
        self.assertFalse(self.verifier.profile_path.exists())
        enrolled = self.verifier.enroll([pcm(8)] * 3)
        self.assertTrue(enrolled['enrolled'])
        self.assertEqual(result['consistency'], enrolled['consistency'])

    def test_assess_enrollment_reports_bad_clip_but_not_backend_as_retryable(self):
        result = self.verifier.assess_enrollment([pcm(8), b'\0' * (8 * 16000 * 2), pcm(8)])
        self.assertEqual(result['reason'], 'audio_too_quiet')
        self.assertEqual(result['retry_index'], 1)
        self.extractor.compute.side_effect = RuntimeError('PRIVATE backend text')
        result = self.verifier.assess_enrollment([pcm(8)] * 3)
        self.assertEqual(result['reason'], 'assessment_error')
        self.assertIsNone(result['retry_index'])
        self.assertNotIn('PRIVATE', json.dumps(result))

    def test_assess_enrollment_invalid_input_and_cancellation_do_not_load_model(self):
        for recordings, threshold in ((None, .60), ([pcm(8)], .60), ([pcm(8)] * 3, float('nan')),
                                       ([pcm(8)] * 3, 'invalid')):
            result = self.verifier.assess_enrollment(recordings, threshold=threshold)
            self.assertEqual(result['reason'], 'invalid_enrollment')
            self.assertIsNone(result['retry_index'])
        result = self.verifier.assess_enrollment([pcm(8)] * 3, cancelled=lambda: True)
        self.assertEqual(result['reason'], 'cancelled')
        self.factory.assert_not_called()

    def test_wake_sample_quality_accepts_short_clip_but_keeps_voiced_minimum(self):
        self.assertTrue(self.verifier.assess_sample(pcm(.5), kind='wake')['accepted'])
        self.assertTrue(self.verifier.assess_sample(pcm(3), kind='wake')['accepted'])
        self.assertEqual(self.verifier.assess_sample(pcm(8), kind='wake')['reason'], 'invalid_enrollment')
        self.assertEqual(self.verifier.assess_sample(pcm(3), kind='speech')['reason'], 'invalid_enrollment')
        self.assertEqual(self.verifier.assess_sample(pcm(3), kind='unknown')['reason'], 'invalid_enrollment')
        self.vad.is_speech.side_effect = [True] * 22 + [False] * 128
        result = self.verifier.assess_sample(pcm(3), kind='wake')
        self.assertEqual(result['reason'], 'speech_too_short')
        self.assertEqual(result['voiced_seconds'], .44)

    def test_three_to_ten_long_samples_remain_supported(self):
        for count in (3, 5, 10):
            with self.subTest(count=count):
                result = self.verifier.enroll([pcm(8)] * count)
                self.assertEqual(result['samples'], count)
                self.assertTrue(result['enrolled'])
                saved = json.loads(self.verifier.profile_path.read_text(encoding='utf-8'))
                self.assertEqual(saved['samples'], count)
                self.assertNotIn('wake', saved)
        for count in (2, 11):
            self.assertEqual(self.verifier.assess_enrollment([pcm(8)] * count)['reason'], 'invalid_enrollment')

    def test_five_long_samples_use_leave_one_out_not_self_included_consistency(self):
        # Pairwise .4 gives self-included cosine .721, but held-out cosine .539.
        values = [np.sqrt(.4) * vector() + np.sqrt(.6) * vector(index + 1) for index in range(5)]
        self.extractor.compute.side_effect = values
        result = self.verifier.assess_enrollment([pcm(8)] * 5)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'enrollment_inconsistent')
        self.assertLess(result['consistency'], .60)
        self.assertIsNone(result['retry_index'])
        self.assertFalse(self.verifier.profile_path.exists())

    def test_short_training_uses_leave_one_out_and_reports_global_outlier(self):
        short = [np.sqrt(.4) * vector(1) + np.sqrt(.6) * vector(index + 2) for index in range(3)]
        self.extractor.compute.side_effect = [vector()] * 5 + short + [vector(1)] * 2
        result = self.verifier.assess_enrollment([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5)
        self.assertEqual(result['reason'], 'wake_enrollment_inconsistent')
        self.assertEqual(result['stage'], 'wake_training')
        self.assertIsNone(result['retry_index'])
        self.assertLess(result['wake_consistency'], .60)
        self.extractor.compute.side_effect = [vector()] * 5 + [vector(1), vector(2), vector(1)] + [vector(1)] * 2
        result = self.verifier.assess_enrollment([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5)
        self.assertEqual(result['retry_index'], 6)
        self.assertFalse(self.verifier.profile_path.exists())

    def test_ten_sample_profile_excludes_held_out_vectors_and_commits_once(self):
        held_out = .8 * vector(1) + .6 * vector(2)
        self.extractor.compute.side_effect = [vector()] * 5 + [vector(1)] * 3 + [held_out] * 2
        with patch.object(speaker.os, 'replace', wraps=os.replace) as replace:
            result = self.verifier.enroll([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5)
        replace.assert_called_once()
        self.assertEqual(result['samples'], 10)
        self.assertEqual(result['training_samples'], 8)
        self.assertEqual(result['validation_samples'], 2)
        self.assertEqual(result['wake_validation'], .8)
        saved = json.loads(self.verifier.profile_path.read_text(encoding='utf-8'))
        self.assertEqual(saved['schema'], 1)
        self.assertEqual(saved['threshold'], .60)
        self.assertEqual(saved['samples'], 10)
        self.assertEqual(saved['speech_samples'], 5)
        np.testing.assert_allclose(saved['embedding'], vector())
        np.testing.assert_allclose(saved['wake']['embedding'], vector(1))
        self.assertEqual(saved['wake']['phrase'], '이나')
        self.assertEqual(saved['wake']['training_samples'], 3)
        self.assertEqual(saved['wake']['validation_samples'], 2)
        self.assertEqual(list(self.verifier.profile_path.parent.iterdir()), [self.verifier.profile_path])

    def test_exact_phrase_selects_one_prototype_with_no_retry_against_general_profile(self):
        self.profile(wake={'embedding': vector(1).tolist(), 'phrase': '이나',
                           'training_samples': 3, 'validation_samples': 2})
        self.extractor.compute.return_value = vector(1)
        for phrase in ('이나', '  이 나! ', '이나'):
            with self.subTest(phrase=phrase):
                self.assertTrue(self.verifier.verify(pcm(), sample_rate=16000, wake_phrase=phrase)['accepted'])
        for phrase in (None, '헤이 이나', '이나야', '이나 일어나봐', 'Ina'):
            self.assertFalse(self.verifier.verify(pcm(), sample_rate=16000, wake_phrase=phrase)['accepted'])
        # A general match cannot rescue rejection by the selected wake template.
        self.extractor.compute.return_value = vector()
        self.assertTrue(self.verifier.verify(pcm(), sample_rate=16000)['accepted'])
        self.assertFalse(self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')['accepted'])

    def test_legacy_profile_without_wake_still_verifies_the_exact_name(self):
        self.profile()
        self.assertTrue(self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')['accepted'])

    def test_present_invalid_wake_profile_fails_closed_even_for_general_verification(self):
        valid = {'embedding': vector(1).tolist(), 'phrase': '이나',
                 'training_samples': 3, 'validation_samples': 2}
        invalid = [None, [], {}, {**valid, 'phrase': 'other'}, {**valid, 'training_samples': 3.0},
                   {**valid, 'training_samples': 4}, {**valid, 'validation_samples': 1},
                   {**valid, 'embedding': [0] * 192}, {**valid, 'embedding': [1] * 64}]
        for value in invalid:
            with self.subTest(value_type=type(value).__name__):
                self.profile(wake=value)
                for phrase in (None, '이나'):
                    self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000,
                        wake_phrase=phrase)['reason'], 'profile_invalid')
        self.factory.assert_not_called()

    def test_failed_held_out_clip_identifies_global_index_and_preserves_old_profile(self):
        target = self.profile()
        original = target.read_bytes()
        values = [vector()] * 5 + [vector(1)] * 3 + [vector(2), vector(1)]
        self.extractor.compute.side_effect = values
        result = self.verifier.assess_enrollment([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5)
        self.assertEqual(result['reason'], 'wake_enrollment_inconsistent')
        self.assertEqual(result['stage'], 'wake_validation')
        self.assertEqual(result['retry_index'], 8)
        self.extractor.compute.side_effect = values
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5)
        self.assertEqual(caught.exception.reason, 'wake_enrollment_inconsistent')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_bad_short_quality_uses_combined_index_and_bad_count_never_loads_model(self):
        for value in ([], [pcm(3)] * 4, [pcm(3)] * 6, object()):
            result = self.verifier.assess_enrollment([pcm(8)] * 5, wake_recordings=value)
            self.assertEqual(result['reason'], 'invalid_enrollment')
        self.factory.assert_not_called()
        short = [pcm(3), b'\0' * (3 * 16000 * 2), pcm(3), pcm(3), pcm(3)]
        result = self.verifier.assess_enrollment([pcm(8)] * 5, wake_recordings=short)
        self.assertEqual(result['reason'], 'audio_too_quiet')
        self.assertEqual(result['retry_index'], 6)
        self.assertFalse(self.verifier.profile_path.exists())

    def test_cancel_during_held_out_embedding_never_saves_partial_profile(self):
        target = self.profile()
        original = target.read_bytes()
        count = [0]
        cancelled = [False]
        def compute(stream):
            count[0] += 1
            if count[0] == 10:
                cancelled[0] = True
            return vector()
        self.extractor.compute.side_effect = compute
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5,
                                 cancelled=lambda: cancelled[0])
        self.assertEqual(caught.exception.reason, 'cancelled')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_cancel_after_temp_write_and_replace_failure_preserve_old_profile(self):
        target = self.profile()
        original = target.read_bytes()
        cancelled = [False]
        dump = json.dump
        def cancel_after_dump(*args, **kwargs):
            dump(*args, **kwargs)
            cancelled[0] = True
        with patch.object(speaker.json, 'dump', side_effect=cancel_after_dump):
            with self.assertRaises(speaker.SpeakerIdentityError) as caught:
                self.verifier.enroll([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5,
                                     cancelled=lambda: cancelled[0])
        self.assertEqual(caught.exception.reason, 'cancelled')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])
        with patch.object(speaker.os, 'replace', side_effect=OSError('simulated failed commit')):
            with self.assertRaises(OSError):
                self.verifier.enroll([pcm(8)] * 5, wake_recordings=[pcm(3)] * 5)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_later_general_reenrollment_removes_stale_wake_template(self):
        self.profile(wake={'embedding': vector(1).tolist(), 'phrase': '이나',
                           'training_samples': 3, 'validation_samples': 2})
        self.extractor.compute.return_value = vector(2)
        self.verifier.enroll([pcm(8)] * 3)
        saved = json.loads(self.verifier.profile_path.read_text(encoding='utf-8'))
        self.assertNotIn('wake', saved)
        self.assertTrue(self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')['accepted'])

    def test_wake_only_assessment_never_saves_and_enrollment_preserves_base_fields(self):
        target = self.profile(samples=5, created_at='original timestamp', preferences={'custom': True})
        original = json.loads(target.read_text(encoding='utf-8'))
        original_bytes = target.read_bytes()
        held_out = .8 * vector(1) + .6 * vector(2)
        self.extractor.compute.side_effect = [vector(1)] * 3 + [held_out] * 2
        assessed = self.verifier.assess_wake_enrollment([pcm(3)] * 5)
        self.assertTrue(assessed['accepted'])
        self.assertEqual(target.read_bytes(), original_bytes)
        self.extractor.compute.side_effect = [vector(1)] * 3 + [held_out] * 2
        result = self.verifier.enroll_wake([pcm(3)] * 5)
        self.assertTrue(result['enrolled'])
        self.assertEqual(result['samples'], 10)
        saved = json.loads(target.read_text(encoding='utf-8'))
        for name in ('embedding', 'threshold', 'model_sha256', 'schema', 'created_at', 'preferences'):
            self.assertEqual(saved[name], original[name])
        self.assertEqual(saved['samples'], 10)
        self.assertEqual(saved['speech_samples'], 5)
        self.assertIn('wake_updated_at', saved)
        np.testing.assert_allclose(saved['wake']['embedding'], vector(1))
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_wake_only_failure_uses_short_index_and_preserves_existing_wake(self):
        target = self.profile(samples=10, speech_samples=5,
                              wake={'embedding': vector(2).tolist(), 'phrase': '이나',
                                    'training_samples': 3, 'validation_samples': 2})
        original = target.read_bytes()
        values = [vector(1)] * 3 + [vector(2), vector(1)]
        self.extractor.compute.side_effect = values
        result = self.verifier.assess_wake_enrollment([pcm(3)] * 5)
        self.assertEqual(result['reason'], 'wake_enrollment_inconsistent')
        self.assertEqual(result['retry_index'], 3)
        self.extractor.compute.side_effect = values
        with self.assertRaises(speaker.SpeakerIdentityError):
            self.verifier.enroll_wake([pcm(3)] * 5)
        self.assertEqual(target.read_bytes(), original)

    def test_wake_only_requires_valid_profile_and_exactly_five_short_clips(self):
        self.assertEqual(self.verifier.assess_wake_enrollment([pcm(3)] * 5)['reason'], 'profile_missing')
        self.profile(samples=5)
        for count in (0, 3, 6):
            self.assertEqual(self.verifier.assess_wake_enrollment([pcm(3)] * count)['reason'], 'invalid_enrollment')
        self.factory.assert_not_called()
        self.assertEqual(self.verifier.assess_wake_enrollment([pcm(3), pcm(8)] + [pcm(3)] * 3)['retry_index'], 1)

    def test_wake_only_respects_existing_stricter_threshold(self):
        self.profile(samples=5, threshold=.85)
        held_out = .8 * vector(1) + .6 * vector(2)
        self.extractor.compute.side_effect = [vector(1)] * 3 + [held_out] * 2
        result = self.verifier.assess_wake_enrollment([pcm(3)] * 5)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'wake_enrollment_inconsistent')
        self.assertEqual(result['wake_validation'], .8)

    def test_wake_only_detects_profile_change_during_embedding_without_overwriting_it(self):
        target = self.profile(samples=5)
        changed = [None]
        calls = [0]
        def compute(stream):
            calls[0] += 1
            if calls[0] == 5:
                self.profile(vector(2), samples=5, external_change=True)
                changed[0] = target.read_bytes()
            return vector(1)
        self.extractor.compute.side_effect = compute
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll_wake([pcm(3)] * 5)
        self.assertEqual(caught.exception.reason, 'profile_changed')
        self.assertEqual(target.read_bytes(), changed[0])
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_wake_only_rechecks_snapshot_after_temporary_write(self):
        target = self.profile(samples=5)
        changed = [None]
        dump = json.dump
        def change_after_dump(*args, **kwargs):
            dump(*args, **kwargs)
            self.profile(vector(2), samples=5, external_change=True)
            changed[0] = target.read_bytes()
        with patch.object(speaker.json, 'dump', side_effect=change_after_dump):
            with self.assertRaises(speaker.SpeakerIdentityError) as caught:
                self.verifier.enroll_wake([pcm(3)] * 5)
        self.assertEqual(caught.exception.reason, 'profile_changed')
        self.assertEqual(target.read_bytes(), changed[0])
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_wake_only_cancellation_after_temp_write_preserves_all_old_data(self):
        target = self.profile(samples=5)
        original = target.read_bytes()
        cancelled = [False]
        dump = json.dump
        def cancel_after_dump(*args, **kwargs):
            dump(*args, **kwargs)
            cancelled[0] = True
        with patch.object(speaker.json, 'dump', side_effect=cancel_after_dump):
            with self.assertRaises(speaker.SpeakerIdentityError) as caught:
                self.verifier.enroll_wake([pcm(3)] * 5, cancelled=lambda: cancelled[0])
        self.assertEqual(caught.exception.reason, 'cancelled')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_wake_diagnostics_show_both_scores_without_changing_selected_reference(self):
        self.profile(wake={'embedding': vector(1).tolist(), 'phrase': '이나',
                           'training_samples': 3, 'validation_samples': 2})
        self.extractor.compute.return_value = vector(1)
        result = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나!')
        self.assertEqual(result, {'accepted': True, 'reason': 'matched', 'score': 1.0,
                                 'reference': 'wake', 'speech_score': 0.0, 'wake_score': 1.0,
                                 'matched_style': 'normal',
                                 'voiced_seconds': 1.0, 'audio_seconds': 1.0})
        result = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나야')
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reference'], 'speech')
        self.assertEqual(result['score'], 0.0)
        self.assertEqual(result['wake_score'], 1.0)
        self.extractor.compute.return_value = vector()
        result = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reference'], 'wake')
        self.assertEqual(result['score'], 0.0)
        self.assertEqual(result['speech_score'], 1.0)

    def test_wake_diagnostics_distinguish_actual_voiced_time_from_clip_length(self):
        self.profile()
        self.vad.is_speech.side_effect = [False] * 10 + [True] * 25 + [False] * 15
        result = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')
        self.assertTrue(result['accepted'])
        self.assertEqual(result['reference'], 'speech')
        self.assertEqual(result['speech_score'], 1.0)
        self.assertIsNone(result['wake_score'])
        self.assertEqual(result['voiced_seconds'], .5)
        self.assertEqual(result['audio_seconds'], 1.0)
        self.assertNotIn('이나', json.dumps(result, ensure_ascii=False))

    def test_general_verification_and_failed_wake_do_not_gain_incomplete_diagnostics(self):
        self.profile()
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000),
                         {'accepted': True, 'reason': 'matched', 'score': 1.0})
        self.extractor.compute.side_effect = RuntimeError('PRIVATE backend content')
        result = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')
        self.assertEqual(result, {'accepted': False, 'reason': 'verification_error', 'score': None})

    def test_multistyle_independent_groups_save_six_prototypes_without_held_out_refit(self):
        values = thirty_embeddings()
        self.extractor.compute.side_effect = values
        assessed = self.verifier.assess_multistyle_enrollment(thirty_clips())
        self.assertTrue(assessed['accepted'])
        self.assertEqual(assessed['training_samples'], 24)
        self.assertEqual(assessed['validation_samples'], 6)
        self.assertEqual([style['name'] for style in assessed['styles']], ['normal', 'deep', 'dark'])
        self.assertFalse(self.verifier.profile_path.exists())
        self.extractor.compute.side_effect = values
        result = self.verifier.enroll_multistyle(thirty_clips())
        self.assertEqual(result['samples'], 30)
        saved = json.loads(self.verifier.profile_path.read_text(encoding='utf-8'))
        self.assertEqual(saved['samples'], 30)
        self.assertEqual(saved['speech_samples'], 15)
        self.assertEqual(saved['threshold'], .60)
        self.assertEqual(len(saved['styles']), 2)
        self.assertLess(self.verifier.profile_path.stat().st_size, 32 * 1024)
        for index, entry in zip((0, 2, 4), [saved, *saved['styles']]):
            np.testing.assert_allclose(entry['embedding'], vector(index))
            np.testing.assert_allclose(entry['wake']['embedding'], vector(index + 1))
        self.assertEqual(list(self.verifier.profile_path.parent.iterdir()), [self.verifier.profile_path])

    def test_multistyle_matching_uses_only_enrolled_styles_in_selected_family(self):
        self.profile(samples=30, speech_samples=15, wake=wake_reference(1), styles=style_references())
        for name, index in (('normal', 1), ('deep', 3), ('dark', 5)):
            with self.subTest(style=name):
                self.extractor.compute.return_value = vector(index)
                result = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')
                self.assertTrue(result['accepted'])
                self.assertEqual(result['matched_style'], name)
                self.assertEqual(result['reference'], 'wake')
                self.assertEqual(result['score'], 1.0)
                self.assertEqual(result['speech_score'], 0.0)
                # Same short-style match cannot authorize general-speech routing.
                other = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나 일어나봐')
                self.assertFalse(other['accepted'])
                self.assertEqual(other['reference'], 'speech')
                self.assertEqual(other['wake_score'], 1.0)
        self.extractor.compute.return_value = vector(4)
        self.assertTrue(self.verifier.verify(pcm(), sample_rate=16000)['accepted'])
        selected_wake = self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')
        self.assertFalse(selected_wake['accepted'])
        self.assertEqual(selected_wake['speech_score'], 1.0)
        self.extractor.compute.return_value = vector(20)
        self.assertFalse(self.verifier.verify(pcm(), sample_rate=16000, wake_phrase='이나')['accepted'])

    def test_multistyle_last_held_out_failure_has_global_index_and_never_replaces_old_profile(self):
        target = self.profile(samples=5, original=True)
        original = target.read_bytes()
        values = thirty_embeddings()
        values[-1] = vector(20)
        self.extractor.compute.side_effect = values
        result = self.verifier.assess_multistyle_enrollment(thirty_clips())
        self.assertEqual(result['reason'], 'wake_enrollment_inconsistent')
        self.assertEqual(result['retry_index'], 29)
        self.assertEqual(result['style'], 'dark')
        self.extractor.compute.side_effect = values
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll_multistyle(thirty_clips())
        self.assertEqual(caught.exception.retry_index, 29)
        self.assertEqual(caught.exception.style, 'dark')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_multistyle_quality_error_and_long_outlier_use_global_indices(self):
        clips = thirty_clips()
        clips[17] = bytes(3 * 32000)
        result = self.verifier.assess_multistyle_enrollment(clips)
        self.assertEqual(result['reason'], 'audio_too_quiet')
        self.assertEqual(result['retry_index'], 17)
        self.assertEqual(result['style'], 'deep')
        values = thirty_embeddings()
        values[12] = vector(20)
        self.extractor.compute.side_effect = values
        result = self.verifier.assess_multistyle_enrollment(thirty_clips())
        self.assertEqual(result['reason'], 'enrollment_inconsistent')
        self.assertEqual(result['retry_index'], 12)
        self.assertEqual(result['style'], 'deep')

    def test_multistyle_invalid_count_threshold_and_cancellation_do_not_load_model(self):
        for count in (0, 10, 29, 31):
            result = self.verifier.assess_multistyle_enrollment([pcm(3)] * count)
            self.assertEqual(result['reason'], 'invalid_enrollment')
        self.assertEqual(self.verifier.assess_multistyle_enrollment(thirty_clips(), threshold=float('nan'))['reason'],
                         'invalid_enrollment')
        self.assertEqual(self.verifier.assess_multistyle_enrollment(thirty_clips(), cancelled=lambda: True)['reason'],
                         'cancelled')
        self.factory.assert_not_called()

    def test_multistyle_corrupt_names_dimensions_or_metadata_fail_closed(self):
        bad_styles = [None, [], style_references()[:1], [style_references()[0]] * 2,
                      [{**style_references()[0], 'name': 'unregistered'}, style_references()[1]],
                      [{**style_references()[0], 'embedding': [1] * 64}, style_references()[1]],
                      [{**style_references()[0], 'wake': {**wake_reference(3), 'validation_samples': 0}},
                       style_references()[1]]]
        for values in bad_styles:
            self.profile(samples=30, speech_samples=15, wake=wake_reference(1), styles=values)
            self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'profile_invalid')
        for metadata in ({'samples': 20, 'speech_samples': 15}, {'samples': 30, 'speech_samples': 5},
                         {'samples': 30.0, 'speech_samples': 15}):
            self.profile(wake=wake_reference(1), styles=style_references(), **metadata)
            self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'profile_invalid')
        self.profile(samples=30, speech_samples=15, styles=style_references())
        self.assertEqual(self.verifier.verify(pcm(), sample_rate=16000)['reason'], 'profile_invalid')
        self.factory.assert_not_called()

    def test_standalone_wake_reenrollment_cannot_leave_stale_style_profiles(self):
        target = self.profile(samples=30, speech_samples=15, wake=wake_reference(1), styles=style_references())
        original = target.read_bytes()
        result = self.verifier.assess_wake_enrollment([pcm(3)] * 5)
        self.assertEqual(result['reason'], 'style_enrollment_required')
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll_wake([pcm(3)] * 5)
        self.assertEqual(caught.exception.reason, 'style_enrollment_required')
        self.assertEqual(target.read_bytes(), original)
        self.factory.assert_not_called()

    def test_multistyle_cancellation_on_final_embedding_preserves_entire_old_profile(self):
        target = self.profile(samples=5)
        original = target.read_bytes()
        values = iter(thirty_embeddings())
        calls = [0]
        cancelled = [False]
        def compute(stream):
            calls[0] += 1
            if calls[0] == 30:
                cancelled[0] = True
            return next(values)
        self.extractor.compute.side_effect = compute
        with self.assertRaises(speaker.SpeakerIdentityError) as caught:
            self.verifier.enroll_multistyle(thirty_clips(), cancelled=lambda: cancelled[0])
        self.assertEqual(caught.exception.reason, 'cancelled')
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_get_verifier_reuses_instance_for_wake_and_conversation(self):
        with patch.object(speaker, '_instances', {}):
            first = speaker.get_speaker_verifier({'speaker_verification': True}, self.root)
            second = speaker.get_speaker_verifier({'speaker_verification': True, 'unrelated': 3}, self.root)
            self.assertIs(first, second)
            self.assertIsNot(first, speaker.get_speaker_verifier({'speaker_verification': False}, self.root))


if __name__ == '__main__':
    unittest.main()
