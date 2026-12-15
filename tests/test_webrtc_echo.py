"""AEC3 adapter and real DSP regression checks using generated signals only."""

import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pywebrtc_audio
import webrtcvad

from voice.webrtc_echo import WebRTCEchoGuard


def pcm(values):
    return np.rint(np.clip(values, -.99, .99)*32768).astype('<i2').tobytes()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.seen = []

        def process(near, far):
            self.seen.append((near.copy(), far.copy()))
            return near.copy()

        self.processor = SimpleNamespace(process=Mock(side_effect=process), reset=Mock(), speech_probability=.7)
        self.factory = self.enterContext(patch.object(pywebrtc_audio, 'AudioProcessor', return_value=self.processor))
        self.guard = WebRTCEchoGuard(clock=lambda: self.now)

    def test_configuration_cpu_dsp_and_no_auto_gain(self):
        self.factory.assert_called_once_with(sample_rate=16000, num_channels=1,
                                             echo_cancellation=True, noise_suppression=True,
                                             auto_gain_control=False, stream_delay_ms=0)

    def test_exactly_one_render_frame_consumed_per_capture_frame(self):
        self.guard.set_output_active(True)
        reference = np.concatenate([np.full(320, value, dtype='<i2') for value in (1000, 2000, 3000)])
        self.guard.feed_output(reference.tobytes(), sample_rate=16000)
        self.assertEqual(self.guard.buffered_samples, 960)
        for value in (1000, 2000, 3000):
            self.guard.process(bytes(640))
            self.assertTrue(np.all(self.seen[-1][1] == value))
        self.assertEqual(self.guard.buffered_samples, 0)
        self.guard.process(bytes(640))
        self.assertTrue(np.all(self.seen[-1][1] == 0))

    def test_partial_render_frames_are_zero_padded_and_not_replayed(self):
        self.guard.feed_output(np.full(160, 1234, dtype='<i2').tobytes(), 16000)
        self.guard.process(bytes(640))
        self.assertTrue(np.all(self.seen[-1][1][:160] == 1234))
        self.assertTrue(np.all(self.seen[-1][1][160:] == 0))
        self.guard.process(bytes(640))
        self.assertTrue(np.all(self.seen[-1][1] == 0))

    def test_reference_resampling_preserves_frame_pacing(self):
        self.guard.feed_output(np.full(480, 4321, dtype='<i2').tobytes(), sample_rate=24000)
        self.assertEqual(self.guard.buffered_samples, 320)
        self.guard.process(bytes(640))
        self.assertEqual(self.seen[-1][1].shape, (320,))
        self.assertTrue(np.all(self.seen[-1][1] == 4321))

    def test_reference_memory_and_huge_input_are_bounded_and_reset_convergence(self):
        self.guard.set_output_active(True)
        for _ in range(100):
            self.guard.feed_output(np.full(320, 1000, dtype='<i2').tobytes(), 16000)
        self.assertLessEqual(self.guard.buffered_samples, 12800)
        self.assertGreater(self.guard.diagnostics()['reference_overflows'], 0)
        self.processor.reset.assert_called()
        self.guard.feed_output(bytes(16000*2*10), 16000)
        self.assertLessEqual(self.guard.buffered_samples, 12800)

    def test_unknown_output_and_initial_convergence_do_not_interrupt(self):
        near = pcm(np.sin(np.arange(320)*2*np.pi*200/16000)*.08)
        self.guard.set_output_active(True)
        self.assertFalse(self.guard.process(near).allow_speech)
        for _ in range(15):
            self.guard.feed_output(near, 16000)
            self.assertFalse(self.guard.process(near).allow_speech)
        self.guard.feed_output(near, 16000)
        self.assertTrue(self.guard.process(near).allow_speech)

    def test_repeated_active_updates_do_not_restart_convergence(self):
        near = pcm(np.sin(np.arange(320)*2*np.pi*200/16000)*.08)
        for _ in range(16):
            self.guard.set_output_active(True)
            self.guard.feed_output(near, 16000)
            result = self.guard.process(near)
        self.assertTrue(result.allow_speech)

    def test_known_reference_silence_does_not_blank_user_input(self):
        self.guard.set_output_active(True)
        self.guard.feed_output(bytes(640), 16000)
        result = self.guard.process(pcm(np.sin(np.arange(320)*2*np.pi*200/16000)*.08))
        self.assertTrue(result.allow_speech)

    def test_tail_stays_in_aec_then_quiet_normal_input_is_preserved(self):
        quiet = pcm(np.sin(np.arange(320)*2*np.pi*220/16000)*.009)
        self.guard.set_output_active(True)
        self.guard.feed_output(bytes(640), 16000)
        self.guard.set_output_active(False)
        self.now += .2
        self.assertTrue(self.guard.process(quiet).playback)
        self.now += .3
        result = self.guard.process(quiet)
        self.assertFalse(result.playback)
        self.assertTrue(result.allow_speech)
        self.assertEqual(result.pcm, quiet)

    def test_clear_discards_reference_and_resets_dsp(self):
        self.guard.set_output_active(True)
        self.guard.feed_output(bytes(640), 16000)
        self.guard.clear()
        self.assertEqual(self.guard.buffered_samples, 0)
        self.assertFalse(self.guard.process(bytes(640)).playback)
        self.processor.reset.assert_called_once_with()

    def test_invalid_pcm_configuration_and_dsp_output_fail_closed(self):
        for value in (b'a', bytes(638), 'invalid'):
            with self.assertRaises(ValueError):
                self.guard.process(value)
        for value, rate in ((b'a', 24000), (bytes(640), 44100)):
            with self.assertRaises(ValueError):
                self.guard.feed_output(value, rate)
        for value in (-1, 501, 1.5, True):
            with self.assertRaises(ValueError):
                WebRTCEchoGuard({'webrtc_echo_stream_delay_ms': value})
        self.processor.process.side_effect = None
        self.processor.process.return_value = np.zeros(320, dtype=np.float32)
        with self.assertRaises(ValueError):
            self.guard.process(bytes(640))

    def test_non_thread_safe_processor_and_reset_are_serialized(self):
        active = [0]
        collisions = []

        def enter():
            active[0] += 1
            if active[0] != 1:
                collisions.append(True)
            time.sleep(.001)
            active[0] -= 1

        self.processor.process.side_effect = lambda near, far: enter() or near.copy()
        self.processor.reset.side_effect = enter
        threads = [threading.Thread(target=lambda: [self.guard.process(bytes(640)) for _ in range(20)]),
                   threading.Thread(target=lambda: [self.guard.clear() for _ in range(20)])]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(collisions, [])


class RealDSPTests(unittest.TestCase):
    def run_signals(self, *, with_user):
        rate, count = 16000, 16000*8
        rng = np.random.default_rng(770)
        far = np.convolve(rng.normal(size=count), np.hanning(9)/np.hanning(9).sum(), 'same')
        far *= .08/np.std(far)
        near = np.zeros(count)
        # Four reflections, including delays unsupported by the old nine-tap
        # fit, and a real 80ms speaker/capture delay. No person was recorded.
        for delay, weight in ((1280, .55), (1392, .4), (1488, .25), (1712, .18)):
            near[delay:] += weight*far[:-delay]
        near += rng.normal(0, .001, count)
        if with_user:
            t = np.arange(count)/rate
            user = .07*(np.sin(2*np.pi*(175*t+7*t*t)) + .4*np.sin(2*np.pi*(350*t+14*t*t)))
            user[:rate*4] = 0
            user[rate*6:] = 0
            near += user
        now = [0.0]
        guard = WebRTCEchoGuard(clock=lambda: now[0])
        guard.set_output_active(True)
        detector = webrtcvad.Vad(2)
        results = []
        for start in range(0, count, 320):
            now[0] = start/rate
            guard.feed_output(pcm(far[start:start+320]), sample_rate=16000)
            frame = guard.process(pcm(near[start:start+320]))
            results.append((now[0], frame, frame.allow_speech and detector.is_speech(frame.pcm, rate)))
        self.assertEqual(guard.buffered_samples, 0)
        return results

    def test_diffuse_echo_and_noise_alone_never_authorize_interruption(self):
        results = self.run_signals(with_user=False)
        self.assertTrue(any(frame.raw_rms > .06 for _, frame, _ in results))
        self.assertFalse(any(voiced for _, _, voiced in results))
        self.assertFalse(any(frame.allow_speech for _, frame, _ in results))
        self.assertLess(max(frame.residual_rms for time, frame, _ in results if time >= 1), .003)

    def test_independent_overlapping_voice_survives_and_echo_alone_is_rejected(self):
        results = self.run_signals(with_user=True)
        before = [frame for time, frame, _ in results if .3 <= time < 4]
        overlap = [(frame, voiced) for time, frame, voiced in results if 4 <= time < 6]
        after = [frame for time, frame, _ in results if time >= 6.2]
        self.assertFalse(any(frame.allow_speech for frame in before))
        self.assertFalse(any(frame.allow_speech for frame in after))
        self.assertGreater(sum(voiced for _, voiced in overlap), 20)
        self.assertGreater(max(frame.residual_rms for frame, _ in overlap), .02)
        longest = run = 0
        for _, voiced in overlap:
            run = run+1 if voiced else 0
            longest = max(longest, run)
        self.assertGreaterEqual(longest, 10, 'Real user overlap must still confirm a 200ms barge-in')


if __name__ == '__main__':
    unittest.main()
