"""Shared Claude request helpers, local speech and local transcription; no network."""

import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from voice import active_transcription
from core import claude_client
from voice import speech_synth
from voice import voice_output


class RequestTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        options = claude_client.request_options({})
        self.assertEqual(options, {'model': 'claude-opus-5-5', 'max_tokens': 8000,
                                   'output_config': {'effort': 'low'},
                                   'betas': ['server-side-fallback-2026-07-01'], 'fallbacks': 'default'})
        options = claude_client.request_options(
            {'claude_model': 'claude-sonnet-5-5', 'browser_model': 'claude-haiku-5-5',
             'claude_effort': 'medium', 'claude_fallbacks': False}, model_key='browser_model')
        self.assertEqual(options['model'], 'claude-haiku-5-5')
        self.assertEqual(options['output_config'], {'effort': 'medium'})
        self.assertNotIn('fallbacks', options)
        self.assertEqual(claude_client.model_id({'claude_model': 'claude-sonnet-5-5'}, 'search_model'),
                         'claude-sonnet-5-5')
        for bad in ({'claude_model': ''}, {'claude_model': 'a b'}, {'claude_effort': 'extreme'}):
            with self.assertRaises(ValueError):
                claude_client.request_options(bad)

    def test_schema_request_drops_constraints_but_not_field_names(self):
        client = NS(beta=NS(messages=NS(create=Mock(return_value='message'))))
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['pattern', 'count'],
                  'properties': {'pattern': {'type': 'string', 'maxLength': 5},
                                 'count': {'type': 'integer', 'minimum': 0, 'maximum': 9}}}
        self.assertEqual(claude_client.ask(client, {}, system='s', content='c', schema=schema, timeout=7), 'message')
        request = client.beta.messages.create.call_args.kwargs
        self.assertEqual(request['output_config']['format']['schema']['properties'],
                         {'pattern': {'type': 'string'}, 'count': {'type': 'integer'}})
        self.assertEqual(request['output_config']['effort'], 'low')
        self.assertEqual(request['messages'], [{'role': 'user', 'content': 'c'}])
        self.assertEqual(request['timeout'], 7)
        self.assertIn('maxLength', schema['properties']['pattern'])     # caller's schema untouched

    def test_reply_text_rejects_declined_cut_off_or_empty_answers(self):
        block = NS(type='text', text='{"ok": true}')
        thinking = NS(type='thinking', thinking='')
        self.assertEqual(claude_client.reply_text(NS(content=[thinking, block], stop_reason='end_turn')), block.text)
        for message in (NS(content=[block], stop_reason='refusal'), NS(content=[block], stop_reason='max_tokens'),
                        NS(content=[thinking], stop_reason='end_turn')):
            with self.assertRaises(ValueError):
                claude_client.reply_text(message)

    def test_tools_are_converted_from_function_specs(self):
        tools = claude_client.claude_tools([
            {'type': 'function', 'name': 'a', 'description': 'd', 'strict': True,
             'parameters': {'type': 'object', 'properties': {}}},
            {'type': 'web_search_20260209', 'name': 'web_search'}])
        self.assertEqual(tools[0], {'name': 'a', 'description': 'd',
                                    'input_schema': {'type': 'object', 'properties': {}}})
        self.assertEqual(tools[1]['type'], 'web_search_20260209')


class SpeechTests(unittest.TestCase):
    def test_markup_and_links_are_not_read_aloud(self):
        self.assertEqual(speech_synth.speakable('**서울**은 `맑음`입니다. https://example.com/a 참고'),
                         '서울 은 맑음 입니다. 참고')
        self.assertEqual(speech_synth.speakable(None), '')
        with patch.object(speech_synth, '_voice') as voice:
            self.assertEqual(speech_synth.synthesize('  ** '), b'')
            voice.assert_not_called()

    def test_local_model_speaks_and_never_falls_back_to_an_online_voice(self):
        sent = []

        class Reply:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def read(self): return bytes([1, 0]) * 24000

        def urlopen(request, timeout):
            sent.append(request)
            return Reply()

        settings = {'voice_engine': 'ming', 'ming_port': 8765}
        with patch.object(speech_synth, '_ming_ready', return_value=True),                 patch('urllib.request.urlopen', side_effect=urlopen):
            self.assertEqual(len(speech_synth.synthesize('안녕하세요', settings)), 48000)
            self.assertEqual(sent[0].full_url, 'http://127.0.0.1:8765/speak')
            self.assertEqual(json.loads(sent[0].data), {'text': '안녕하세요.', 'language': 'ko'})
        # Still loading: start it and use the built-in Windows voice meanwhile.
        voice = Mock()
        stream = Mock()
        stream.GetData.return_value = bytes([2, 0]) * 100
        with patch.object(speech_synth, '_ming_ready', return_value=False),                 patch.object(speech_synth, 'start_ming') as start,                 patch('urllib.request.urlopen') as network,                 patch.object(speech_synth, '_voice', return_value=voice),                 patch('comtypes.client.CreateObject', return_value=stream):
            self.assertEqual(len(speech_synth.synthesize('안녕', settings)), 200)
            start.assert_called_once_with(settings)
            network.assert_not_called()
            with self.assertRaises(ValueError):
                speech_synth.synthesize('안녕', dict(settings, ming_port=80))

    def test_stream_blocks_are_at_most_20ms_and_stop_on_cancel(self):
        block = speech_synth.SAMPLE_RATE // 50 * 2      # 20 ms
        with patch.object(voice_output, 'synthesize', return_value=b'\0' * (block * 2 + 580)) as synthesize:
            blocks = list(voice_output.stream_pcm(None, '안녕하세요', settings={'voice_rate': 1}))
            self.assertEqual([len(block) for block in blocks], [block, block, 580])
            synthesize.assert_called_once_with('안녕하세요', {'voice_rate': 1})
            self.assertEqual(list(voice_output.stream_pcm(None, '안녕', cancelled=lambda: True)), [])
            self.assertEqual(list(voice_output.stream_pcm(None, '  ')), [])


class TranscriberTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = Mock()
        patcher = patch('voice.local_speech._registered_recognizer', return_value=self.recognizer)
        self.registered = patcher.start()
        self.addCleanup(patcher.stop)
        self.transcriber = active_transcription.ActiveTranscriber({})

    def heard(self, reason, text):
        self.recognizer.transcribe.return_value = {'reason': reason, 'text': text, 'accepted': reason == 'recognized'}
        return self.transcriber.transcribe(b'\0' * 16000)

    def test_local_reading_is_the_canonical_text(self):
        result = self.heard('recognized', ' 내일 날씨 알려 줘 ')
        self.assertEqual((result['accepted'], result['reason'], result['text']), (True, 'accepted', '내일 날씨 알려 줘'))
        self.assertEqual(self.registered.call_args.args[2], 'small')
        self.assertEqual(self.heard('low_confidence', '음악 꺼')['text'], '음악 꺼')
        self.assertEqual(self.heard('empty', '')['reason'], 'empty')
        self.assertEqual(self.heard('model_missing', '')['reason'], 'empty')
        self.assertEqual(self.heard('recognition_error', 'x')['reason'], 'request_failed')

    def test_bad_audio_cancellation_and_close(self):
        self.assertEqual(self.transcriber.transcribe(b'\0' * 100)['reason'], 'invalid_audio')
        self.assertEqual(self.transcriber.transcribe(b'\0' * 16000, sample_rate=24000)['reason'], 'invalid_audio')
        self.assertEqual(self.transcriber.transcribe(b'\0' * 16000, cancelled=lambda: True)['reason'], 'cancelled')
        self.recognizer.transcribe.assert_not_called()
        self.transcriber.close()
        self.assertEqual(self.transcriber.transcribe(b'\0' * 16000)['reason'], 'cancelled')
        with self.assertRaises(ValueError):
            active_transcription.ActiveTranscriber({'active_transcription_model': 'gpt-4o-transcribe'})


if __name__ == '__main__':
    unittest.main()
