"""Continuous capture lifecycle with fake mic/VAD and purely synthetic signals."""

import contextlib
import queue
import socket
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import webrtcvad

from voice import voice_input
from voice.echo_guard import resample_pcm16


SILENCE = bytes(640)


def pcm(values):
    return np.rint(np.clip(values, -.99, .99)*32768).astype("<i2").tobytes()


def speech(frequency=220):
    return pcm(np.sin(np.arange(320)*math_tau*frequency/16000)*.05)


math_tau = 2*np.pi


class FakeStream:
    def __init__(self):
        self.frames = queue.Queue()
        self.closed = False
        self.aborted = False
        self.reads = 0

    def feed(self, frames):
        for frame in frames:
            self.frames.put(frame)

    def __enter__(self):
        return self

    def __exit__(self, *arguments):
        self.closed = True

    def read(self, count):
        if count != 320:
            raise AssertionError("Expected one 20ms capture block")
        self.reads += 1
        try:
            frame = self.frames.get(timeout=.005)
        except queue.Empty:
            frame = SILENCE
        if isinstance(frame, Exception):
            raise frame
        return frame if isinstance(frame, tuple) else (frame, False)

    def abort(self):
        self.aborted = True
        self.frames.put(SILENCE)


class ConversationInputTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stream = FakeStream()
        self.factory = self.stack.enter_context(patch.object(voice_input.sd, "RawInputStream", return_value=self.stream))
        self.stack.enter_context(patch.object(webrtcvad, "Vad", return_value=NS(
            is_speech=lambda data, rate: bool(np.max(np.abs(np.frombuffer(data, dtype="<i2").astype(float))) > 80))))
        self.stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")))
        self.levels = []
        self.starts = Mock()

    def capture(self, **options):
        options.setdefault("on_level", lambda level, rms: self.levels.append((level, rms)))
        options.setdefault("on_speech_start", self.starts)
        capture = voice_input.ConversationInput(**options)
        self.addCleanup(capture.close)
        return capture

    def wait_until(self, predicate):
        deadline = time.monotonic()+1
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.005)
        self.fail("Capture did not reach the expected state")

    def test_two_turns_use_one_stream_and_preserve_initial_syllable_preroll(self):
        first, second = speech(220), speech(330)
        self.stream.feed([SILENCE]*20+[first]*10+[SILENCE]*30+[second]*11+[SILENCE]*30)
        capture = self.capture(device=15).start()
        one, two = capture.record(.5), capture.record(.5)
        self.assertIsInstance(one, bytes)
        self.assertEqual(one, resample_pcm16(SILENCE*12+first*10+SILENCE*30))
        self.assertEqual(two, resample_pcm16(second*11+SILENCE*30))
        self.assertEqual(self.starts.call_count, 2)
        self.assertFalse(capture.has_pending_speech)
        self.factory.assert_called_once_with(device=15, samplerate=16000, channels=1, dtype="int16", blocksize=320)
        self.assertFalse(self.stream.closed)
        capture.close()
        self.assertTrue(self.stream.closed)
        self.assertEqual(self.levels[-1], (0.0, 0.0))

    def test_native_16k_output_preserves_exact_samples_without_round_trip_resampling(self):
        rng = np.random.default_rng(7231)
        frames = [rng.integers(-4000, 4000, size=320, dtype=np.int16).astype('<i2').tobytes()
                  for _ in range(10)]
        self.stream.feed([SILENCE]*20+frames+[SILENCE]*30)
        capture = self.capture(sample_rate=16000).start()
        result = capture.record(.5)
        self.assertEqual(result, SILENCE*12+b''.join(frames)+SILENCE*30)
        self.assertEqual(capture.sample_rate, 16000)
        self.factory.assert_called_once_with(device=1, samplerate=16000, channels=1,
                                             dtype='int16', blocksize=320)
        self.starts.assert_called_once()
        self.assertFalse(capture.has_pending_speech)

    def test_invalid_output_rate_is_rejected_before_opening_microphone(self):
        for rate in (8000, 48000, 44100, 16000.0, '16000', None, True):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                self.capture(sample_rate=rate)
        self.factory.assert_not_called()

    def test_transient_voice_like_noise_does_not_trigger_interruption(self):
        self.stream.feed([speech()]*2+[SILENCE]*10)
        capture = self.capture().start()
        self.assertIsNone(capture.record(.04))
        self.starts.assert_not_called()
        self.assertFalse(self.stream.closed)

    def test_sixty_ms_spurt_keeps_capture_and_meter_without_interrupting(self):
        capture = self.capture()
        vad = webrtcvad.Vad(2)
        for frame in [SILENCE]*20+[speech()]*3:
            capture._accept_frame(frame, vad)
        self.starts.assert_not_called()
        self.assertTrue(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.assertGreater(self.levels[-1][0], 0)
        self.assertEqual(capture._utterance_voiced_frames, 3)
        for frame in [SILENCE]*30:
            capture._accept_frame(frame, vad)
        self.assertTrue(capture._queue.empty())
        self.assertFalse(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(capture._utterance_voiced_frames, 0)
        self.assertEqual(len(capture._pre_roll_voiced), 0)
        # Exactly 200ms of actual speech is still accepted, including short replies.
        valid = speech(330)
        for frame in [valid]*10+[SILENCE]*30:
            capture._accept_frame(frame, vad)
        self.assertEqual(capture._queue.get_nowait(), resample_pcm16(valid*10+SILENCE*30))
        self.starts.assert_called_once()

    def test_eighty_ms_candidate_during_playback_never_confirms_or_interrupts(self):
        capture = self.capture()
        capture.set_output_active(True)
        vad = webrtcvad.Vad(2)
        for frame in [speech()]*4:
            capture.feed_output(SILENCE, sample_rate=16000)
            capture._accept_frame(frame, vad)
        self.assertTrue(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.starts.assert_not_called()
        self.assertGreater(self.levels[-1][0], 0)
        for _ in range(30):
            capture.feed_output(SILENCE, sample_rate=16000)
            capture._accept_frame(SILENCE, vad)
        self.assertFalse(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.assertTrue(capture._queue.empty())
        self.starts.assert_not_called()
        self.factory.assert_not_called()

    def test_valid_speech_confirms_at_200ms_before_end_silence_and_only_once(self):
        for playback in (False, True):
            with self.subTest(playback=playback):
                starts = []
                capture = self.capture(on_speech_start=lambda: starts.append(capture.has_confirmed_speech))
                capture.set_output_active(playback)
                vad = webrtcvad.Vad(2)

                def accept(frame):
                    if playback:
                        capture.feed_output(SILENCE, sample_rate=16000)
                    capture._accept_frame(frame, vad)

                for _ in range(9):
                    accept(speech())
                self.assertTrue(capture.has_pending_speech)
                self.assertFalse(capture.has_confirmed_speech)
                self.assertEqual(starts, [])
                accept(speech())
                self.assertTrue(capture.has_confirmed_speech)
                self.assertEqual(starts, [True])
                for _ in range(6):
                    accept(speech())
                self.assertEqual(starts, [True])
                for _ in range(30):
                    accept(SILENCE)
                self.assertFalse(capture._capturing.is_set())
                self.assertTrue(capture.has_confirmed_speech)
                self.assertEqual(capture._queue.get_nowait(), resample_pcm16(speech()*16+SILENCE*30))
                self.assertFalse(capture.has_confirmed_speech)
        self.factory.assert_not_called()

    def test_quiet_200ms_reply_preserves_the_existing_acceptance_threshold(self):
        capture = self.capture()
        vad = webrtcvad.Vad(2)
        quiet = pcm(np.sin(np.arange(320)*math_tau*220/16000)*.009)
        for frame in [quiet]*10+[SILENCE]*30:
            capture._accept_frame(frame, vad)
        self.starts.assert_called_once()
        self.assertTrue(capture.has_confirmed_speech)
        self.assertEqual(capture._queue.get_nowait(), resample_pcm16(quiet*10+SILENCE*30))
        self.assertFalse(capture.has_confirmed_speech)

    def test_invalid_sentinels_do_not_confirm_and_dropped_valid_turn_clears_confirmation(self):
        capture = self.capture()
        vad = webrtcvad.Vad(2)
        for frame in [speech()]*10+[SILENCE]*30:
            capture._accept_frame(frame, vad)
        self.assertTrue(capture.has_confirmed_speech)
        capture._enqueue(b'')
        self.assertTrue(capture.has_confirmed_speech)
        capture._enqueue(b'')  # The bounded queue evicts its only valid turn.
        self.assertEqual(capture.dropped_utterances, 1)
        self.assertTrue(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)

    def test_invalid_max_duration_before_confirmation_does_not_interrupt(self):
        capture = self.capture(max_seconds=.16)
        vad = webrtcvad.Vad(2)
        for _ in range(8):
            capture._accept_frame(speech(), vad)
        self.starts.assert_not_called()
        self.assertTrue(capture._discarding)
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(capture._queue.get_nowait(), b'')

    def test_overlong_confirmed_capture_resets_confirmation_before_invalid_sentinel(self):
        capture = self.capture(max_seconds=.4)
        vad = webrtcvad.Vad(2)
        for _ in range(10):
            capture._accept_frame(speech(), vad)
        self.assertTrue(capture.has_confirmed_speech)
        for _ in range(10):
            capture._accept_frame(speech(), vad)
        self.starts.assert_called_once()
        self.assertFalse(capture._speech_confirmed.is_set())
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(capture._queue.get_nowait(), b'')

    def test_minimum_counts_voiced_preroll_once_and_can_be_configured(self):
        capture = self.capture(settings={'voice_min_utterance_seconds': .12})
        vad = webrtcvad.Vad(2)
        frames = [speech()]*2+[SILENCE]*2+[speech()]*4+[SILENCE]*30
        for frame in frames:
            capture._accept_frame(frame, vad)
        self.assertEqual(capture._queue.get_nowait(), resample_pcm16(b''.join(frames)))
        self.starts.assert_called_once()
        self.assertEqual(capture._utterance_voiced_frames, 0)

    def test_invalid_minimum_rejected_before_opening_microphone(self):
        for value in (0, -.1, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.capture(settings={'voice_min_utterance_seconds': value})
        self.factory.assert_not_called()

    def test_idle_record_timeout_keeps_stream_available_for_later_turn(self):
        capture = self.capture().start()
        self.assertIsNone(capture.record(.03))
        self.stream.feed([speech()]*10+[SILENCE]*30)
        self.assertTrue(capture.record(.5))
        self.factory.assert_called_once()

    def test_bounded_queue_discards_oldest_completed_turn(self):
        self.stream.feed(sum(([speech(200+index*100)]*10+[SILENCE]*30 for index in range(3)), []))
        capture = self.capture().start()
        self.wait_until(lambda: capture.dropped_utterances == 1)
        self.assertEqual(capture._queue.qsize(), 2)
        self.assertTrue(capture.has_pending_speech)
        self.assertTrue(capture.has_confirmed_speech)
        self.assertEqual(capture.record(.5), resample_pcm16(speech(300)*10+SILENCE*30))
        self.assertTrue(capture.has_pending_speech)
        self.assertTrue(capture.has_confirmed_speech)
        self.assertEqual(capture.record(.5), resample_pcm16(speech(400)*10+SILENCE*30))
        self.assertFalse(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)

    def test_overlong_turn_is_discarded_until_silence_then_next_turn_works(self):
        self.stream.feed([speech()]*30+[SILENCE]*2+[speech(330)]*10+[SILENCE]*2)
        capture = self.capture(silence_seconds=.04, max_seconds=.4).start()
        self.assertEqual(capture.record(.5), b"")
        self.assertTrue(capture.record(.5))
        self.assertEqual(self.starts.call_count, 2)
        self.assertLessEqual(len(capture._frames), 20*640)

    def test_overflow_returns_invalid_turn_and_worker_keeps_microphone(self):
        self.stream.feed([(speech(), True)])
        capture = self.capture().start()
        self.assertEqual(capture.record(.5), b"")
        self.assertFalse(self.stream.closed)

    def test_overflow_after_confirmed_speech_clears_confirmation(self):
        self.stream.feed([speech()]*10+[(speech(), True)])
        capture = self.capture().start()
        self.wait_until(lambda: not capture._queue.empty())
        self.starts.assert_called_once()
        self.assertFalse(capture._speech_confirmed.is_set())
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(capture.record(.5), b'')
        self.assertFalse(capture.has_confirmed_speech)

    def test_overflow_resets_voiced_count_before_short_noise_and_next_valid_turn(self):
        self.stream.feed([speech()]*9+[(speech(), True)]+[speech(330)]*3+[SILENCE]*30
                         +[speech(440)]*10+[SILENCE]*30)
        capture = self.capture().start()
        self.assertEqual(capture.record(.5), b'')
        self.assertEqual(capture.record(.5), resample_pcm16(speech(440)*10+SILENCE*30))
        self.assertTrue(capture._queue.empty())
        self.assertEqual(capture._utterance_voiced_frames, 0)
        self.starts.assert_called_once()
        self.assertFalse(capture.has_confirmed_speech)

    def test_cancellation_discards_partial_turn_closes_stream_and_resets_level(self):
        cancel = threading.Event()
        self.stream.feed([speech()]*4)
        capture = self.capture(cancelled=cancel.is_set).start()
        self.wait_until(capture._capturing.is_set)
        self.assertTrue(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        cancel.set()
        self.assertIsNone(capture.record(.1))
        capture.close()
        self.assertTrue(self.stream.closed)
        self.assertFalse(capture._thread.is_alive())
        self.assertFalse(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(self.levels[-1], (0.0, 0.0))

    def test_cancel_and_close_hide_and_clear_confirmed_capture(self):
        cancel = threading.Event()
        capture = self.capture(cancelled=cancel.is_set)
        vad = webrtcvad.Vad(2)
        for _ in range(10):
            capture._accept_frame(speech(), vad)
        self.assertTrue(capture.has_confirmed_speech)
        cancel.set()
        self.assertFalse(capture.has_confirmed_speech)
        capture.close()
        self.assertFalse(capture._speech_confirmed.is_set())
        self.assertFalse(capture.has_confirmed_speech)

    def test_cancelled_before_start_never_opens_device(self):
        capture = self.capture(cancelled=lambda: True).start()
        self.assertIsNone(capture.record(.1))
        self.factory.assert_not_called()
        self.assertEqual(self.levels[-1], (0.0, 0.0))

    def test_device_failure_is_reported_without_leaked_worker(self):
        self.factory.side_effect = OSError("synthetic device failure")
        capture = self.capture()
        with self.assertRaisesRegex(OSError, "synthetic device failure"):
            capture.start()
        capture.close()
        self.assertFalse(capture._thread.is_alive())
        self.assertEqual(self.levels[-1], (0.0, 0.0))

    def test_echo_only_does_not_move_user_meter_or_interrupt_but_overlap_does(self):
        rng = np.random.default_rng(991)
        reference = np.convolve(rng.normal(size=12800), np.ones(7)/7, "same")
        reference *= .065/np.std(reference)
        user = np.convolve(rng.normal(size=3200), np.ones(5)/5, "same")
        user *= .035/np.std(user)
        capture = self.capture()
        capture.set_output_active(True)
        capture.feed_output(pcm(reference), sample_rate=16000)
        frames = []
        for index in range(18):
            start = 4000+index*320
            values = .65*reference[start:start+320]+.15*reference[start-80:start+240]
            if index >= 8:
                values = values+user[(index-8)*320:(index-7)*320]
            frames.append(pcm(values))
        self.stream.feed(frames+[SILENCE]*30)
        capture.start()
        result = capture.record(.5)
        self.assertTrue(result)
        self.starts.assert_called_once()
        self.assertTrue(all(level == 0 and raw > .02 for level, raw in self.levels[:8]))
        self.assertTrue(any(level > .1 for level, raw in self.levels[8:18]))
        first_syllable = np.frombuffer(result[8*960:9*960], dtype="<i2").astype(float)/32768
        self.assertGreater(np.sqrt(np.mean(first_syllable**2)), .02)


if __name__ == "__main__":
    unittest.main()
