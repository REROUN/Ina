"""Only in-memory WAVs and fake speakers; no audio playback or API calls."""

import io
from pathlib import Path
import socket
import struct
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import wave

from voice import local_cue


def wav_bytes(pcm, rate=16000, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as recording:
        recording.setnchannels(channels)
        recording.setsampwidth(2)
        recording.setframerate(rate)
        recording.writeframes(pcm)
    return buffer.getvalue()


class ReadyCueTests(unittest.TestCase):
    def run_cue(self, pcm, *, cancelled=None, after_write=None, rate=16000, level=None, path=None, channels=1):
        state = {'chunks': [], 'aborted': False, 'closed': False, 'options': None, 'path': None, 'order': []}
        levels = []
        class Speaker:
            def __init__(self, **kwargs): state['options'] = kwargs
            def __enter__(self): return self
            def __exit__(self, *args): state['closed'] = True
            def write(self, chunk):
                state['chunks'].append(bytes(chunk))
                state['order'].append('write')
                if after_write:
                    after_write()
            def abort(self): state['aborted'] = True
        actual_open = wave.open
        contents = wav_bytes(pcm, rate=rate, channels=channels)
        def open_wave(path, mode):
            state['path'] = path
            return actual_open(io.BytesIO(contents), mode)
        def report_level(value):
            state['order'].append('level')
            (level or levels.append)(value)
        options = {'path': path} if path is not None else {}
        with patch.dict(sys.modules, {'sounddevice': NS(RawOutputStream=Speaker)}), patch.object(local_cue.wave, 'open', side_effect=open_wave), patch.object(socket.socket, 'connect', side_effect=AssertionError('Network is forbidden')):
            result = local_cue.play_ready(cancelled=cancelled, device=3, on_level=report_level, **options)
        return result, state, levels

    def test_exact_pcm_bytes_stream_in_twenty_ms_blocks_and_final_partial_block(self):
        for rate in (16000, 24000, 48000):
            with self.subTest(rate=rate):
                frames_per_block = rate // 50
                pcm = struct.pack('<h', 983) * (frames_per_block * 2 + 10)
                result, state, levels = self.run_cue(pcm, rate=rate)
                self.assertTrue(result)
                self.assertEqual(b''.join(state['chunks']), pcm)
                self.assertEqual(list(map(len, state['chunks'])), [frames_per_block * 2, frames_per_block * 2, 20])
                self.assertEqual(state['options'], {
                    'device': 3, 'samplerate': rate, 'channels': 1, 'dtype': 'int16', 'blocksize': frames_per_block,
                })
                self.assertEqual(levels, [(983 / 32768) / 0.12] * 3 + [0.0])
                self.assertEqual(state['order'], ['write', 'level'] * 3 + ['level'])
                self.assertTrue(state['closed'])
                self.assertFalse(state['aborted'])

    def test_cancelled_before_playback_opens_no_speaker_and_resets_level(self):
        result, state, levels = self.run_cue(bytes(640), cancelled=lambda: True)
        self.assertFalse(result)
        self.assertIsNone(state['options'])
        self.assertEqual(levels, [0.0])

    def test_cancellation_aborts_buffered_audio_and_resets_level(self):
        stop = {'cancelled': False}
        result, state, levels = self.run_cue(
            struct.pack('<h', 983) * 1440,
            cancelled=lambda: stop['cancelled'],
            after_write=lambda: stop.update(cancelled=True),
            rate=24000,
        )
        self.assertFalse(result)
        self.assertEqual(len(state['chunks']), 1)
        self.assertTrue(state['aborted'])
        self.assertTrue(state['closed'])
        self.assertEqual(levels, [(983 / 32768) / 0.12, 0.0])

    def test_invalid_format_returns_false_without_speaker(self):
        with self.assertLogs('ina', level='WARNING'):
            result, state, levels = self.run_cue(bytes(640), rate=8000)
        self.assertFalse(result)
        self.assertIsNone(state['options'])
        self.assertEqual(levels, [0.0])

    def test_stereo_is_rejected(self):
        with self.assertLogs('ina', level='WARNING'):
            result, state, levels = self.run_cue(bytes(1920), rate=24000, channels=2)
        self.assertFalse(result)
        self.assertIsNone(state['options'])
        self.assertEqual(levels, [0.0])

    def test_empty_wav_is_rejected_without_opening_output(self):
        with self.assertLogs('ina', level='WARNING'):
            result, state, levels = self.run_cue(b'', rate=24000)
        self.assertFalse(result)
        self.assertIsNone(state['options'])
        self.assertEqual(levels, [0.0])

    def test_optional_path_selects_generated_asset(self):
        custom = Path('generated') / 'male-ready.wav'
        result, state, _ = self.run_cue(bytes(960), rate=24000, path=custom)
        self.assertTrue(result)
        self.assertEqual(state['path'], str(custom))

    def test_visualizer_gain_and_clamping_match_voice_output(self):
        pcm = struct.pack('<h', 983) * 480 + struct.pack('<h', -2949) * 480 + struct.pack('<h', 32767) * 480
        result, _, levels = self.run_cue(pcm, rate=24000)
        self.assertTrue(result)
        self.assertAlmostEqual(levels[0], (983 / 32768) / 0.12, places=6)
        self.assertAlmostEqual(levels[1], (2949 / 32768) / 0.12, places=6)
        self.assertEqual(levels[2:], [1.0, 0.0])

    def test_device_error_still_resets_level(self):
        levels = []
        actual_open = wave.open
        contents = wav_bytes(bytes(640))
        with patch.dict(sys.modules, {'sounddevice': NS(RawOutputStream=Mock(side_effect=RuntimeError('mock output')))}), patch.object(local_cue.wave, 'open', side_effect=lambda path, mode: actual_open(io.BytesIO(contents), mode)), self.assertLogs('ina', level='WARNING'):
            self.assertFalse(local_cue.play_ready(on_level=levels.append))
        self.assertEqual(levels, [0.0])

    def test_broken_level_callback_does_not_break_playback(self):
        callback = Mock(side_effect=RuntimeError('mock visualization'))
        result, state, _ = self.run_cue(bytes(640), level=callback)
        self.assertTrue(result)
        self.assertTrue(state['closed'])
        self.assertEqual(callback.call_args.args, (0.0,))

    def test_bundled_asset_is_supported_pcm16_mono_and_contains_sound(self):
        with wave.open(str(local_cue.READY_WAV), 'rb') as recording:
            self.assertEqual(recording.getnchannels(), 1)
            self.assertEqual(recording.getsampwidth(), 2)
            self.assertIn(recording.getframerate(), (16000, 24000, 48000))
            self.assertGreater(recording.getnframes(), 0)
            self.assertGreater(local_cue._rms_level(recording.readframes(recording.getnframes())), 0)


if __name__ == '__main__':
    unittest.main()
