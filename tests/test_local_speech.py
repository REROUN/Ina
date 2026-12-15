"""Shared recognizer tests using synthetic PCM and a fake local model only."""

from contextlib import ExitStack
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from voice import local_speech
from voice.local_speech import LocalSpeechRecognizer, get_local_recognizer


PCM = np.full(2400, 1000, dtype='<i2').tobytes()


def segment(text='안녕하세요', probability=.1, log_probability=-.2):
    return NS(text=text, no_speech_prob=probability, avg_logprob=log_probability)


class LocalSpeechTests(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        self.transcribe = Mock(side_effect=lambda *_args, **_kwargs: (iter([segment()]), NS()))
        self.factory = Mock(return_value=NS(transcribe=self.transcribe))
        self.stack.enter_context(patch.dict(sys.modules, {
            'faster_whisper': NS(WhisperModel=self.factory),
            'faster_whisper.tokenizer': NS(_LANGUAGE_CODES=('ko', 'en', 'ja', 'haw')),
        }))
        self.stack.enter_context(patch.object(Path, 'is_file', return_value=True))
        self.stack.enter_context(patch.object(socket.socket, 'connect', side_effect=AssertionError('No network')))
        self.stack.enter_context(patch.dict(local_speech._RECOGNIZERS, {}, clear=True))
        self.recognizer = LocalSpeechRecognizer(Path('fake-model'))

    def test_registry_is_lazy_and_shares_only_same_model_configuration(self):
        first = get_local_recognizer({'wake_cpu_threads': 2}, Path('project-one'))
        self.assertIs(first, get_local_recognizer({'wake_cpu_threads': 2, 'wake_hotwords': 'ignored'}, Path('project-one')))
        self.assertIsNot(first, get_local_recognizer({'wake_cpu_threads': 3}, Path('project-one')))
        self.assertIsNot(first, get_local_recognizer({'wake_cpu_threads': 2}, Path('project-two')))
        self.factory.assert_not_called()
        self.assertFalse(first.ready.is_set())

    def test_prepare_loads_one_local_cpu_model_and_reuses_it(self):
        self.assertTrue(self.recognizer.prepare())
        self.assertTrue(self.recognizer.prepare())
        self.assertTrue(self.recognizer.transcribe(PCM)['accepted'])
        self.factory.assert_called_once()
        options = self.factory.call_args.kwargs
        self.assertTrue(options['local_files_only'])
        self.assertEqual(options['device'], 'cpu')
        self.assertEqual(options['compute_type'], 'int8')
        self.assertEqual(options['num_workers'], 1)
        self.assertTrue(self.recognizer.ready.is_set())

    def test_confirmation_model_is_separate_local_cpu_and_opt_in(self):
        settings = {'wake_confirmation_model': 'small', 'wake_cpu_threads': 2}
        first = get_local_recognizer(settings, Path('fixture'))
        second = local_speech.get_wake_confirmation_recognizer(settings, Path('fixture'))
        self.assertIsNot(first, second)
        self.assertEqual(second.model_path.name, 'faster-whisper-small')
        self.assertIs(second, local_speech.get_wake_confirmation_recognizer(settings, Path('fixture')))
        self.assertIs(first, local_speech.get_wake_confirmation_recognizer({}, Path('fixture')))
        second.prepare()
        self.assertEqual(self.factory.call_args.kwargs['device'], 'cpu')
        self.assertTrue(self.factory.call_args.kwargs['local_files_only'])
        for value in ('../outside', '', None, 'large'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                local_speech.get_wake_confirmation_recognizer({'wake_confirmation_model': value})

    def test_active_audio_downsamples_to_16k_without_forced_hotwords(self):
        raw = np.arange(2400, dtype=np.int16)
        result = self.recognizer.transcribe(raw.astype('<i2').tobytes(), sample_rate=24000)
        audio = self.transcribe.call_args.args[0]
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), 1600)
        np.testing.assert_allclose(audio[:4], np.array([0, 1.5, 3, 4.5]) / 32768)
        self.assertNotIn('hotwords', self.transcribe.call_args.kwargs)
        self.assertIsNone(self.transcribe.call_args.kwargs['language'])
        self.assertEqual(self.transcribe.call_args.kwargs['task'], 'transcribe')
        self.assertEqual(result, {'text': '안녕하세요', 'accepted': True, 'reason': 'recognized',
                                  'no_speech_probability': .1, 'log_probability': -.2})

    def test_wake_audio_is_normalized_and_only_explicit_hotwords_are_used(self):
        raw = np.array([-32768, 0, 32767], dtype='<i2').tobytes()
        self.recognizer.transcribe(raw, sample_rate=16000, hotwords='이나, 이나야', language='ko')
        np.testing.assert_allclose(self.transcribe.call_args.args[0], [-1, 0, 32767/32768])
        self.assertEqual(self.transcribe.call_args.kwargs['hotwords'], '이나, 이나야')
        self.assertEqual(self.transcribe.call_args.kwargs['language'], 'ko')
        self.recognizer.transcribe(PCM)
        self.assertNotIn('hotwords', self.transcribe.call_args.kwargs)
        self.assertIsNone(self.transcribe.call_args.kwargs['language'])

    def test_auto_language_keeps_english_and_japanese_text_without_translation(self):
        for language, text in (('auto', 'Please open the browser.'), (None, 'ブラウザーを開いてください。')):
            with self.subTest(language=language, text=text):
                self.transcribe.side_effect = lambda *_args, **_kwargs: (iter([segment(text)]), NS())
                result = self.recognizer.transcribe(PCM, language=language)
                self.assertTrue(result['accepted'])
                self.assertEqual(result['text'], text)
                self.assertIsNone(self.transcribe.call_args.kwargs['language'])
                self.assertEqual(self.transcribe.call_args.kwargs['task'], 'transcribe')
        self.factory.assert_called_once()

    def test_language_changes_are_per_call_and_reuse_the_same_model(self):
        for language in ('ko', 'en', 'ja', 'haw', 'auto', 'ko'):
            with self.subTest(language=language):
                result = self.recognizer.transcribe(PCM, language=language)
                self.assertTrue(result['accepted'])
                self.assertEqual(self.transcribe.call_args.kwargs['language'],
                                 None if language == 'auto' else language)
                self.assertEqual(self.transcribe.call_args.kwargs['task'], 'transcribe')
        self.factory.assert_called_once()

    def test_invalid_languages_never_load_or_call_the_model(self):
        for language in ('zz', 'eng', 'en-US', 'KO', '', 'english', 'auto ', 7, True, [], {}):
            with self.subTest(language=language):
                result = self.recognizer.transcribe(PCM, language=language)
                self.assertEqual(result, {'text': '', 'accepted': False, 'reason': 'invalid_language',
                                          'no_speech_probability': None, 'log_probability': None})
        self.factory.assert_not_called()
        self.transcribe.assert_not_called()

    def test_beam_size_is_per_call_bounded_and_defaults_back_to_one(self):
        for beam in range(1, 6):
            result = self.recognizer.transcribe(PCM, beam_size=beam, language='ko')
            self.assertTrue(result['accepted'])
            self.assertEqual(self.transcribe.call_args.kwargs['beam_size'], beam)
        self.recognizer.transcribe(PCM)
        self.assertEqual(self.transcribe.call_args.kwargs['beam_size'], 1)
        self.factory.assert_called_once()
        self.assertEqual(self.factory.call_args.kwargs['device'], 'cpu')
        self.assertEqual(self.factory.call_args.kwargs['compute_type'], 'int8')
        self.assertTrue(self.factory.call_args.kwargs['local_files_only'])

    def test_invalid_beam_sizes_fail_before_model_load(self):
        for value in (0, -1, 6, 99, True, False, None, 1.0, '5', [], {}):
            with self.subTest(value=repr(value)):
                result = self.recognizer.transcribe(PCM, beam_size=value)
                self.assertEqual(result, {'accepted': False, 'text': '', 'reason': 'invalid_beam_size',
                                          'no_speech_probability': None, 'log_probability': None})
        self.factory.assert_not_called()
        self.transcribe.assert_not_called()

    def test_wider_beam_remains_cancellable_after_decoding(self):
        cancelled = threading.Event()

        def decode(*args, **kwargs):
            self.assertEqual(kwargs['beam_size'], 5)
            cancelled.set()
            return iter([segment('temporary private text')]), NS()

        self.transcribe.side_effect = decode
        result = self.recognizer.transcribe(PCM, beam_size=5, cancelled=cancelled.is_set)
        self.assertEqual(result['reason'], 'cancelled')
        self.assertEqual(result['text'], '')

    def test_noise_empty_and_invalid_confidence_fail_closed(self):
        cases = [([], 'empty'), ([segment('   ')], 'empty'),
                 ([segment(probability=.9)], 'low_confidence'),
                 ([segment(log_probability=-1.1)], 'low_confidence'),
                 ([segment(probability=float('nan'))], 'invalid_model_output')]
        for segments, reason in cases:
            with self.subTest(reason=reason):
                self.transcribe.side_effect = lambda *_args, **_kwargs: (iter(segments), NS())
                result = self.recognizer.transcribe(PCM)
                self.assertFalse(result['accepted'])
                self.assertEqual(result['reason'], reason)

    def test_confidence_considers_all_segments(self):
        self.transcribe.side_effect = lambda *_args, **_kwargs: (iter([
            segment('첫 말', .1, -.2), segment('불확실한 말', .7, -1.3),
        ]), NS())
        result = self.recognizer.transcribe(PCM)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['no_speech_probability'], .7)
        self.assertEqual(result['log_probability'], -1.3)

    def test_missing_model_and_invalid_pcm_never_download_or_infer(self):
        for value, rate, reason in ((b'', 24000, 'empty_audio'), (b'\0', 24000, 'invalid_audio'),
                                    ('not PCM', 24000, 'invalid_audio'), (PCM, 44100, 'invalid_audio')):
            self.assertEqual(self.recognizer.transcribe(value, rate)['reason'], reason)
        with patch.object(Path, 'is_file', return_value=False):
            result = self.recognizer.transcribe(PCM)
        self.assertEqual(result['reason'], 'model_missing')
        self.assertFalse(result['accepted'])
        self.factory.assert_not_called()
        self.transcribe.assert_not_called()

    def test_cancel_before_loading_and_after_decoding_discards_text(self):
        self.assertEqual(self.recognizer.transcribe(PCM, cancelled=lambda: True)['reason'], 'cancelled')
        self.factory.assert_not_called()
        stopped = threading.Event()

        def decode(*_args, **_kwargs):
            def segments():
                stopped.set()
                yield segment('private temporary transcript')
            return segments(), NS()

        self.transcribe.side_effect = decode
        result = self.recognizer.transcribe(PCM, cancelled=stopped.is_set)
        self.assertEqual(result['reason'], 'cancelled')
        self.assertEqual(result['text'], '')

    def test_waiting_for_shared_inference_is_cancellable(self):
        entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
        results = []

        def decode(*_args, **_kwargs):
            entered.set()
            release.wait(2)
            return iter([segment()]), NS()

        self.transcribe.side_effect = decode
        first = threading.Thread(target=lambda: results.append(self.recognizer.transcribe(PCM)), daemon=True)
        first.start()
        self.assertTrue(entered.wait(1))
        second_results = []
        second = threading.Thread(target=lambda: second_results.append(
            self.recognizer.transcribe(PCM, cancelled=stopped.is_set)), daemon=True)
        second.start()
        stopped.set()
        try:
            second.join(timeout=.5)
            self.assertFalse(second.is_alive())
            self.assertEqual(second_results[0]['reason'], 'cancelled')
        finally:
            release.set()
            first.join(timeout=1)
            second.join(timeout=1)
        self.factory.assert_called_once()
        self.transcribe.assert_called_once()
        self.assertTrue(results[0]['accepted'])

    def test_model_errors_do_not_expose_payloads_in_result(self):
        self.transcribe.side_effect = RuntimeError('private transcript and private path')
        result = self.recognizer.transcribe(PCM)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'recognition_error')
        self.assertNotIn('private', repr(result))


if __name__ == '__main__':
    unittest.main()
