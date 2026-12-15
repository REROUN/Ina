"""ClaudeDialogue without network, speech synthesis, or an audio device."""

import json
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from conversation import claude_dialogue
from conversation.claude_dialogue import (ClaudeDialogue, RealtimeCancelled, RealtimeError, RealtimeInterrupted,
                             RealtimeStandby, split_sentences)

PCM = b'\x01\x00' * (claude_dialogue.SAMPLE_RATE // 50) * 5  # 100 ms: five 20 ms blocks


def text_block(text):
    return NS(type='text', text=text)


def tool_block(name, arguments, call_id='toolu_1'):
    return NS(type='tool_use', id=call_id, name=name, input=arguments)


def message(*blocks, stop='end_turn'):
    return NS(content=list(blocks), stop_reason=stop)


class FakeStream:
    def __init__(self, final, on_text=None):
        self.final, self.on_text = final, on_text

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def __iter__(self):
        for block in self.final.content:
            if block.type == 'text':
                for piece in (block.text[:len(block.text) // 2], block.text[len(block.text) // 2:]):
                    if self.on_text:
                        self.on_text()
                    yield NS(type='content_block_delta', delta=NS(type='text_delta', text=piece))
            else:
                yield NS(type='content_block_start')

    def get_final_message(self):
        return self.final


SPECS = [{'type': 'function', 'name': 'get_weather', 'description': '날씨',
          'parameters': {'type': 'object', 'properties': {'location': {'type': 'string'}},
                         'required': ['location'], 'additionalProperties': False}},
         {'type': 'function', 'name': 'end_conversation', 'description': '끝',
          'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}]


class ClaudeDialogueTests(unittest.TestCase):
    def setUp(self):
        self.requests, self.replies = [], []
        self.speaker = Mock(latency=0.0)
        device = NS(RawOutputStream=Mock(return_value=self.speaker))
        patcher = patch.dict(sys.modules, {'sounddevice': device})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.synthesize = Mock(return_value=PCM)        # the sound of one sentence, in one piece
        self.synth = patch.object(claude_dialogue, 'speak_pieces',
                                  side_effect=lambda text, settings: iter([self.synthesize(text, settings)]))
        self.synth.start()
        self.addCleanup(self.synth.stop)
        self.on_text = None

        def stream(**request):
            self.requests.append(request)
            return FakeStream(self.replies.pop(0), self.on_text)

        self.client = NS(beta=NS(messages=NS(stream=Mock(side_effect=stream))))
        self.execute = Mock(return_value=json.dumps({'ok': True, 'condition': '맑음'}, ensure_ascii=False))
        self.cancelled = threading.Event()
        self.states, self.audio, self.playback = [], [], []
        self.session = ClaudeDialogue(
            self.client, {'realtime_instructions': '너는 이나다.', 'claude_effort': 'low'}, SPECS, self.execute,
            self.cancelled.is_set, Mock(), self.states.append, on_metric=Mock(),
            on_output_audio=self.audio.append, on_playback_state=self.playback.append)
        self.addCleanup(self.session.close)

    def test_context_of_this_conversation_follows_the_cached_instructions(self):
        session = ClaudeDialogue(self.client, {'realtime_instructions': '너는 이나다.', 'realtime_context': '지금은 오후다.'},
                                 SPECS, self.execute, self.cancelled.is_set, Mock(), self.states.append)
        self.addCleanup(session.close)
        fixed, context = session._system
        self.assertEqual(fixed['cache_control'], {'type': 'ephemeral'})
        self.assertNotIn('오후', fixed['text'])
        self.assertEqual(context, {'type': 'text', 'text': '지금은 오후다.'})

    def test_request_shape_and_spoken_sentences(self):
        self.replies.append(message(text_block('내일은 맑습니다. 최고 기온은 15도입니다.')))
        answer = self.session.reply(text='내일 날씨 알려 줘')
        self.assertEqual(answer, '내일은 맑습니다.\n최고 기온은 15도입니다.')
        request = self.requests[0]
        self.assertEqual(request['model'], 'claude-opus-5-5')
        self.assertEqual(request['output_config'], {'effort': 'low'})
        self.assertEqual(request['fallbacks'], 'default')
        self.assertIn('너는 이나다.', request['system'][0]['text'])
        self.assertEqual(request['system'][0]['cache_control'], {'type': 'ephemeral'})
        self.assertEqual(request['cache_control'], {'type': 'ephemeral'})        # the conversation so far
        self.assertEqual(len(request['system']), 1)
        self.assertEqual(request['tools'][0], {'name': 'get_weather', 'description': '날씨',
                                               'input_schema': SPECS[0]['parameters']})
        self.assertNotIn('thinking', request)       # adaptive by default; never disabled
        self.assertNotIn('tool_choice', request)    # forced tool use is rejected by this model
        self.assertEqual(request['messages'], [{'role': 'user', 'content': '내일 날씨 알려 줘'}])
        self.assertEqual(self.synthesize.call_count, 2)
        self.assertEqual(len(self.audio), 10)       # two sentences of five 20 ms blocks
        self.assertEqual(self.playback, [True, False])
        self.assertIn('최고 기온은 15도입니다.', self.session.recent_speech)
        self.assertIn('speaking', self.states)

    def test_tool_round_returns_result_and_keeps_assistant_turn_verbatim(self):
        thinking = NS(type='thinking', thinking='', signature='sig')
        first = message(thinking, tool_block('get_weather', {'location': '서울'}), stop='tool_use')
        self.replies += [first, message(text_block('서울은 맑습니다.'))]
        self.assertEqual(self.session.reply(text='서울 날씨'), '서울은 맑습니다.')
        self.execute.assert_called_once_with('get_weather', json.dumps({'location': '서울'}, ensure_ascii=False))
        second = self.requests[1]['messages']
        self.assertIs(second[1]['content'], first.content)          # thinking block replayed unchanged
        self.assertEqual(second[2], {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': self.execute.return_value}]})

    def test_unknown_tool_is_not_executed(self):
        self.replies += [message(tool_block('format_disk', {}), stop='tool_use'), message(text_block('할 수 없습니다.'))]
        self.session.reply(text='디스크 포맷')
        self.execute.assert_not_called()
        self.assertIn('등록되지 않은', self.requests[1]['messages'][2]['content'][0]['content'])

    def test_quiet_tool_result_ends_the_turn_without_narration(self):
        self.session.quiet_tool_result = lambda name, result: True
        self.replies.append(message(tool_block('get_weather', {'location': '서울'}), stop='tool_use'))
        self.assertEqual(self.session.reply(text='조사 시작해'), '')
        self.assertEqual(len(self.requests), 1)
        # The next request follows the recorded tool result.
        self.replies.append(message(text_block('네.')))
        self.session.reply(text='고마워')
        roles = [item['role'] for item in self.requests[1]['messages']]
        self.assertEqual(roles, ['user', 'assistant', 'user', 'user'])

    def test_an_empty_answer_is_replaced_by_the_fallback_sentence_only_when_given(self):
        self.replies.append(message())
        self.assertEqual(self.session.reply(text='알림', allow_tools=False, fallback='2번 작업이 완료되었습니다.'),
                         '2번 작업이 완료되었습니다.')
        self.synthesize.assert_called_once()
        self.replies.append(message(text_block('네.')))
        self.assertEqual(self.session.reply(text='알림', fallback='쓰이지 않음'), '네.')
        self.replies.append(message())
        self.assertEqual(self.session.reply(text='알림'), '')

    def test_quiet_tool_result_can_supply_the_one_sentence_to_say(self):
        self.session.quiet_tool_result = lambda name, result: '말씀하신 작업을 1번 작업으로 등록했습니다.'
        self.replies.append(message(tool_block('get_weather', {'location': '서울'}), stop='tool_use'))
        self.assertEqual(self.session.reply(text='조사 시작해'), '말씀하신 작업을 1번 작업으로 등록했습니다.')
        self.assertEqual(len(self.requests), 1)             # the model is not asked to narrate
        self.synthesize.assert_called_once()
        self.assertEqual(self.synthesize.call_args.args[0], '말씀하신 작업을 1번 작업으로 등록했습니다.')
        # The sentence is part of the conversation, so the next turn is well formed.
        self.assertEqual(self.session._messages[-1],
                         {'role': 'assistant', 'content': '말씀하신 작업을 1번 작업으로 등록했습니다.'})
        self.replies.append(message(text_block('네.')))
        self.assertEqual(self.session.reply(text='고마워'), '네.')
        roles = [item['role'] for item in self.requests[1]['messages']]
        self.assertEqual(roles, ['user', 'assistant', 'user', 'assistant', 'user'])

    def test_silent_turn_reports_sentences_without_synthesizing_or_playing(self):
        heard = []
        self.session.on_sentence = heard.append
        self.session.silent = lambda: True
        self.replies.append(message(text_block('내일은 맑습니다. 최고 기온은 15도입니다.')))
        self.assertEqual(self.session.reply(text='내일 날씨'), '내일은 맑습니다.\n최고 기온은 15도입니다.')
        self.assertEqual(heard, ['내일은 맑습니다.', '최고 기온은 15도입니다.'])
        self.synthesize.assert_not_called()
        self.assertEqual(self.audio, [])
        self.assertEqual(self.playback, [])
        # The same session speaks again once silence is switched off.
        self.session.silent = lambda: False
        self.replies.append(message(text_block('네.')))
        self.session.reply(text='고마워')
        self.assertEqual(heard[-1], '네.')
        self.assertEqual(self.synthesize.call_count, 1)

    def test_notice_turn_cannot_use_tools(self):
        self.replies.append(message(text_block('작업이 끝났습니다.')))
        self.session.reply(text='결과 알림', allow_tools=False)
        self.assertEqual(self.requests[0]['tool_choice'], {'type': 'none'})

    def test_interruption_stops_speech_and_notes_what_was_heard(self):
        self.replies.append(message(text_block('첫 문장입니다. 둘째 문장입니다. 셋째 문장입니다.')))
        interrupted = []

        def played(block):
            self.audio.append(block)
            if len(self.audio) == 7:        # during the second sentence
                interrupted.append(self.session.interrupt())

        self.session.on_output_audio = played
        with self.assertRaises(RealtimeInterrupted):
            self.session.reply(text='길게 말해 줘')
        self.assertEqual(interrupted, [True])
        self.speaker.abort.assert_called()
        self.assertTrue(self.session.alive)
        self.assertFalse(self.session.interrupt())          # nothing is active any more
        self.replies.append(message(text_block('네.')))
        self.session.reply(text='그만하고 날씨')
        messages = self.requests[1]['messages']
        self.assertEqual([item['role'] for item in messages], ['user', 'user'])
        self.assertIn('첫 문장입니다.', messages[1]['content'])
        self.assertTrue(messages[1]['content'].endswith('그만하고 날씨'))

    def stream_in_steps(self, pieces, final, gates):
        """A stream that yields piece ``n`` only once ``gates[n]`` is set."""
        class Stepped(FakeStream):
            def __iter__(self):
                for piece, gate in zip(pieces, gates):
                    if not gate.wait(5):
                        raise AssertionError('the stream was never continued')
                    if isinstance(piece, Exception):
                        raise piece
                    yield NS(type='content_block_delta', delta=NS(type='text_delta', text=piece))

        self.client.beta.messages.stream.side_effect = lambda **request: Stepped(final)

    def test_the_next_sentence_is_synthesized_while_the_current_one_plays(self):
        pieces = ['첫 문장입니다. ', '둘째 문장입니다. ']
        gates = [threading.Event(), threading.Event()]
        gates[0].set()
        self.stream_in_steps(pieces, message(text_block(''.join(pieces))), gates)
        started, at_block = threading.Event(), []

        def synthesize(text, settings):
            if text.startswith('둘째'):
                started.set()
            return PCM

        self.synthesize.side_effect = synthesize

        def played(block):
            self.audio.append(block)
            if len(self.audio) == 1:            # the rest arrives once the first sentence is playing
                gates[1].set()
                time.sleep(.2)
            elif len(self.audio) == 4:          # still in the first sentence of five blocks
                at_block.append(started.wait(2))

        self.session.on_output_audio = played
        self.assertEqual(self.session.reply(text='말해 줘'), '첫 문장입니다.\n둘째 문장입니다.')
        self.assertEqual(at_block, [True])
        self.assertEqual(len(self.audio), 10)

    def test_a_stream_failure_during_playback_lets_the_sentence_finish_first(self):
        gates = [threading.Event(), threading.Event()]
        gates[0].set()
        self.stream_in_steps(['첫 문장입니다. ', RuntimeError('secret payload')], None, gates)

        def played(block):
            self.audio.append(block)
            gates[1].set()
            time.sleep(.05)

        self.session.on_output_audio = played
        with self.assertRaises(RealtimeError) as caught:
            self.session.reply(text='말해 줘')
        self.assertNotIn('secret', str(caught.exception))
        self.assertEqual(len(self.audio), 5)

    def test_interruption_cancels_sentences_that_arrived_during_playback(self):
        pieces = ['첫 문장입니다. ', '둘째 문장입니다. 셋째 문장입니다. 넷째 문장입니다. ']
        gates = [threading.Event(), threading.Event()]
        gates[0].set()
        self.stream_in_steps(pieces, message(text_block(''.join(pieces))), gates)
        self.session._synth.shutdown()
        self.session._synth = claude_dialogue.ThreadPoolExecutor(max_workers=1)     # as with the local voice
        hold, texts = threading.Event(), []
        self.addCleanup(hold.set)

        def synthesize(text, settings):
            texts.append(text)
            if len(texts) > 1:
                hold.wait(5)
            return PCM

        self.synthesize.side_effect = synthesize

        def played(block):
            self.audio.append(block)
            gates[1].set()
            time.sleep(.1)
            if len(self.audio) == 4:
                self.session.interrupt()

        self.session.on_output_audio = played
        with self.assertRaises(RealtimeInterrupted):
            self.session.reply(text='길게 말해 줘')
        hold.set()
        self.session._synth.shutdown(wait=True)
        self.assertEqual(texts, ['첫 문장입니다.', '둘째 문장입니다.'])        # the others never reached the voice
        self.assertIsNone(self.session._meanwhile)

    def test_a_sentence_is_played_while_it_is_still_being_made(self):
        one_block = claude_dialogue.BLOCK_BYTES
        sound = bytes(range(1, 251)) * (claude_dialogue._HEAD_START_BYTES // 250 + 40)
        head, more = claude_dialogue._HEAD_START_BYTES + 100, threading.Event()
        playing_early = []

        def pieces(text, settings):
            yield sound[:head]
            playing_early.append(more.wait(5))      # set by playback, before the rest exists
            yield sound[head:head + 7 * 2]
            yield sound[head + 7 * 2:]

        def played(block):
            self.audio.append(block)
            more.set()

        self.session.on_output_audio = played
        self.replies.append(message(text_block('긴 문장입니다.')))
        with patch.object(claude_dialogue, 'speak_pieces', side_effect=pieces):
            self.assertEqual(self.session.reply(text='말해 줘'), '긴 문장입니다.')
        self.assertEqual(playing_early, [True])
        self.assertEqual(b''.join(self.audio), sound)               # nothing lost, doubled or reordered
        self.assertEqual({len(block) for block in self.audio[:-1]}, {one_block})

    def test_playback_waits_for_a_head_start_and_interruption_hangs_up(self):
        hung_up, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        small = claude_dialogue.BLOCK_BYTES

        def pieces(text, settings):
            try:
                yield bytes(small)                  # far too little to start with
                time.sleep(.1)
                self.assertEqual(self.audio, [])
                yield bytes(claude_dialogue._HEAD_START_BYTES)
                release.wait(5)
                yield bytes(small)
                yield bytes(small)
            finally:
                hung_up.set()

        def played(block):
            self.audio.append(block)
            if len(self.audio) == 3:
                self.session.interrupt()

        self.session.on_output_audio = played
        self.replies.append(message(text_block('긴 문장입니다.')))
        with patch.object(claude_dialogue, 'speak_pieces', side_effect=pieces):
            with self.assertRaises(RealtimeInterrupted):
                self.session.reply(text='말해 줘')
            release.set()
            self.assertTrue(hung_up.wait(5))
        self.assertEqual(len(self.audio), 3)

    def test_slow_synthesis_gathers_more_before_playing(self):
        head = claude_dialogue._HEAD_START_BYTES
        for delay, ready in ((0, True), (.05, False)):
            made, go_on = threading.Event(), threading.Event()

            def pieces(text, settings):
                time.sleep(delay)
                yield bytes(head)
                made.set()
                go_on.wait(5)
                yield bytes(head * 3)

            with patch.object(claude_dialogue, 'speak_pieces', side_effect=pieces), \
                    patch.object(claude_dialogue, '_HEAD_START_SECONDS', .03):
                speech = claude_dialogue._Speech('문장', {})
                worker = threading.Thread(target=speech.make)
                worker.start()
                self.assertTrue(made.wait(5))
                self.assertEqual(speech.ready(), ready)
                go_on.set()
                worker.join(5)
                self.assertTrue(speech.ready())

    def test_failed_speech_ends_the_session_safely(self):
        self.synthesize.side_effect = RuntimeError('secret payload')
        self.replies.append(message(text_block('안녕하세요.')))
        with self.assertRaises(RealtimeError) as caught:
            self.session.reply(text='안녕')
        self.assertNotIn('secret', str(caught.exception))

    def test_interruption_during_tools_still_answers_every_tool_use(self):
        calls = message(tool_block('get_weather', {'location': '서울'}, 'a'),
                        tool_block('get_weather', {'location': '부산'}, 'b'), stop='tool_use')
        self.replies.append(calls)

        def execute(name, arguments):
            self.session.interrupt()
            return 'done'

        self.execute.side_effect = execute
        with self.assertRaises(RealtimeInterrupted):
            self.session.reply(text='두 곳 날씨')
        self.assertEqual(self.execute.call_count, 1)
        self.replies.append(message(text_block('네.')))
        self.session.reply(text='다시')
        results = self.requests[1]['messages'][2]['content']
        self.assertEqual([item['tool_use_id'] for item in results], ['a', 'b'])
        self.assertEqual(results[0]['content'], 'done')
        self.assertFalse(json.loads(results[1]['content'])['executed'])

    def test_end_conversation_hands_off_to_standby(self):
        self.replies.append(message(tool_block('end_conversation', {}), stop='tool_use'))
        self.execute.side_effect = RealtimeStandby('standby')
        with self.assertRaises(RealtimeStandby):
            self.session.reply(text='종료')
        self.assertFalse(self.session.alive)
        self.assertTrue(self.session._standby.is_set())

    def test_refusal_says_so_and_leaves_no_half_turn(self):
        self.replies.append(message(stop='refusal'))
        self.assertEqual(self.session.reply(text='거절될 요청'), claude_dialogue._REFUSED)
        self.replies.append(message(text_block('네.')))
        self.session.reply(text='다음 요청')
        self.assertEqual(self.requests[1]['messages'], [{'role': 'user', 'content': '다음 요청'}])

    def test_failure_is_safe_and_closes_the_session(self):
        self.client.beta.messages.stream.side_effect = RuntimeError('secret payload')
        with self.assertRaises(RealtimeError) as caught:
            self.session.reply(text='안녕')
        self.assertNotIn('secret', str(caught.exception))
        self.assertFalse(self.session.alive)

    def test_cancellation_and_audio_input(self):
        with self.assertRaises(ValueError):
            self.session.reply(audio=PCM)
        self.cancelled.set()
        with self.assertRaises(RealtimeCancelled):
            self.session.reply(text='안녕')
        self.assertEqual(self.requests, [])


class SentenceTests(unittest.TestCase):
    def test_sentences_are_released_as_soon_as_they_end(self):
        self.assertEqual(split_sentences('안녕하세요. 저는 이나'), (['안녕하세요.'], '저는 이나'))
        self.assertEqual(split_sentences('3.5도입니다'), ([], '3.5도입니다'))
        self.assertEqual(split_sentences('첫째\n둘째'), (['첫째'], '둘째'))
        sentences, rest = split_sentences('가 ' * 100)
        self.assertTrue(sentences and all(len(item) <= 140 for item in sentences) and len(rest) <= 140)


if __name__ == '__main__':
    unittest.main()
