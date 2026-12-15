from pathlib import Path
import unittest
from unittest.mock import patch
import wave

import numpy as np

from voice import speech_gate

ROOT = Path(__file__).resolve().parents[1]


def pcm(samples):
    return (np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()


def burst(seconds, decay, seed=0):
    """Noise with a sharp attack and a decay, between half-second silences."""
    count = int(seconds * 16000)
    time = np.arange(count) / 16000
    noise = np.random.default_rng(seed).normal(size=count) * np.exp(-time / decay) * 0.3
    quiet = np.zeros(8000)
    return np.concatenate([quiet, noise, quiet])


class SpeechGateTests(unittest.TestCase):
    def test_recorded_speech_is_speech(self):
        with wave.open(str(ROOT / 'assets' / 'ready.wav'), 'rb') as recording:
            rate = recording.getframerate()
            self.assertIn(rate, (24000, 48000))
            self.assertEqual(recording.getnchannels(), 1)
            audio = recording.readframes(recording.getnframes())
        if rate == 48000:        # the gate only ever sees microphone audio, never 48 kHz
            pairs = np.frombuffer(audio[:len(audio) // 4 * 4], dtype=np.int16).astype(np.float32).reshape(-1, 2)
            audio = pairs.mean(axis=1).astype(np.int16).tobytes()
        spoken, seconds = speech_gate.contains_speech(audio, 24000, {})
        self.assertTrue(spoken)
        self.assertGreater(seconds, 0.5)

    def test_cough_like_bursts_clicks_and_steady_noise_are_not_speech(self):
        rng = np.random.default_rng(1)
        clicks = np.zeros(32000)
        for start in rng.integers(0, 31000, 25):
            clicks[start:start + 80] += rng.normal(size=80) * np.exp(-np.arange(80) / 15) * 0.4
        for name, samples in (('cough', burst(0.4, 0.08)),
                              ('two coughs', np.concatenate([burst(0.35, 0.08), burst(0.35, 0.08, 2)])),
                              ('keyboard', clicks),
                              ('fan', rng.normal(size=32000) * 0.05),
                              ('silence', np.zeros(16000))):
            with self.subTest(name=name):
                spoken, seconds = speech_gate.contains_speech(pcm(samples), 16000, {})
                self.assertFalse(spoken)
                self.assertLess(seconds, 0.1)

    def test_clip_shorter_than_one_window_is_not_speech(self):
        self.assertEqual(speech_gate.contains_speech(bytes(200), 16000, {}), (False, 0.0))

    def test_gate_can_be_switched_off_and_fails_open(self):
        noise = pcm(burst(0.4, 0.08))
        self.assertEqual(speech_gate.contains_speech(noise, 16000, {'speech_gate': False}), (True, None))
        with patch.object(speech_gate, 'measure', side_effect=RuntimeError('model unavailable')):
            self.assertEqual(speech_gate.contains_speech(noise, 16000, {}), (True, None))
        self.assertEqual(speech_gate.contains_speech(b'\x00', 16000, {}), (True, None))   # malformed input

    def test_minimum_is_configurable(self):
        with patch.object(speech_gate, 'measure', return_value={'speech_seconds': 0.3}):
            self.assertTrue(speech_gate.contains_speech(b'', 16000, {})[0])
            self.assertFalse(speech_gate.contains_speech(b'', 16000, {'speech_gate_min_seconds': 0.5})[0])


class StreamingSpeechTests(unittest.TestCase):
    FRAME = bytes(640)      # 20 ms at 16 kHz

    def test_newest_window_decides_and_is_scored_once_per_32ms(self):
        from voice import speech_gate
        scores = iter([[0.1, 0.9], [0.9, 0.2], [0.2, 0.7]])
        with patch.object(speech_gate, '_probabilities', side_effect=lambda samples: next(scores)) as model:
            detector = speech_gate.StreamingSpeech(threshold=0.5)
            heard = [detector.is_speech(self.FRAME, 16000) for _ in range(5)]
            # 320 samples per frame: a score is taken after frames 2, 4 and 5.
            self.assertEqual(heard, [False, True, True, False, True])
            self.assertEqual(model.call_count, 3)
            self.assertEqual(len(model.call_args.args[0]), detector._size)

    def test_unusable_model_falls_back_to_the_frame_detector(self):
        from voice import speech_gate
        with patch.object(speech_gate, '_probabilities', side_effect=RuntimeError('no model')):
            detector = speech_gate.StreamingSpeech()
            for _ in range(4):
                self.assertFalse(detector.is_speech(self.FRAME, 16000))     # silence stays silence
            self.assertIsNotNone(detector._fallback)

    def test_detector_follows_the_setting(self):
        from voice import speech_gate
        self.assertIsInstance(speech_gate.frame_detector({'voice_detector': 'silero'}), speech_gate.StreamingSpeech)
        self.assertNotIsInstance(speech_gate.frame_detector({}), speech_gate.StreamingSpeech)


if __name__ == '__main__':
    unittest.main()
