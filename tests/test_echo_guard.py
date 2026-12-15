"""Synthetic local echo/overlap checks; no recordings or device access."""

import unittest

import numpy as np

from voice.echo_guard import EchoGuard, resample_pcm16


def pcm(values):
    return np.rint(np.clip(values, -.99, .99)*32768).astype("<i2").tobytes()


def signals():
    rng = np.random.default_rng(400)
    output = np.convolve(rng.normal(size=12800), np.hanning(9)/np.hanning(9).sum(), "same")
    output *= .07/np.std(output)
    user = np.convolve(rng.normal(size=320), np.hanning(5)/np.hanning(5).sum(), "same")
    user *= .035/np.std(user)
    echo = .65*output[8000:8320] + .18*output[7920:8240]
    return output, echo, user


class EchoGuardTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.guard = EchoGuard(clock=lambda: self.now)

    def referenced(self):
        output, echo, user = signals()
        self.guard.set_output_active(True)
        self.guard.feed_output(resample_pcm16(pcm(output), 16000, 24000))
        return echo, user

    def test_delayed_room_echo_alone_is_suppressed(self):
        echo, _ = self.referenced()
        result = self.guard.process(pcm(echo))
        self.assertFalse(result.allow_speech)
        self.assertGreater(result.raw_rms, .04)
        self.assertLess(result.residual_rms, .003)
        self.assertGreater(result.correlation, .9)
        self.assertEqual(result.pcm, bytes(640))

    def test_independent_overlapping_voice_remains_in_residual(self):
        echo, user = self.referenced()
        result = self.guard.process(pcm(echo+user))
        self.assertTrue(result.allow_speech)
        self.assertGreater(result.residual_rms, .025)
        residual = np.frombuffer(result.pcm, dtype="<i2").astype(float)/32768
        self.assertGreater(np.corrcoef(residual, user)[0, 1], .94)

    def test_quiet_short_reply_after_playback_stops_survives_echo_tail(self):
        echo, user = self.referenced()
        self.guard.process(pcm(echo))  # Establish the room's residual echo floor.
        self.guard.set_output_active(False)
        self.now += .04
        result = self.guard.process(pcm(echo+user*(.006/.035)))
        self.assertTrue(result.playback)
        self.assertTrue(result.allow_speech)
        self.assertGreater(result.residual_rms, .004)
        self.assertFalse(self.guard.process(pcm(echo)).allow_speech)

    def test_unknown_active_cue_is_gated_but_normal_input_returns_after_tail(self):
        _, _, user = signals()
        self.guard.set_output_active(True)
        result = self.guard.process(pcm(user))
        self.assertFalse(result.allow_speech)
        self.assertEqual(result.pcm, bytes(640))
        self.guard.set_output_active(False)
        self.now += .36
        self.assertTrue(self.guard.process(pcm(user)).allow_speech)

    def test_explicit_output_silence_does_not_hide_user_speech(self):
        _, _, user = signals()
        self.guard.set_output_active(True)
        self.guard.feed_output(bytes(960))
        self.assertTrue(self.guard.process(pcm(user)).allow_speech)

    def test_reference_memory_is_bounded_and_clear_discards_it(self):
        for _ in range(60):
            self.guard.feed_output(bytes(4800), sample_rate=24000)
        self.assertLessEqual(self.guard.buffered_samples, 12800)
        self.guard.clear()
        self.assertEqual(self.guard.buffered_samples, 0)

    def test_invalid_pcm_and_rate_are_rejected_without_retaining_data(self):
        for data, rate in ((b"\x00", 24000), (bytes(960), 44100)):
            with self.assertRaises(ValueError):
                self.guard.feed_output(data, rate)
        self.assertEqual(self.guard.buffered_samples, 0)
        with self.assertRaises(ValueError):
            self.guard.process(bytes(638))

    def test_resampling_preserves_duration_and_pcm16_bounds(self):
        source = np.array([-32768, 32767]*160, dtype="<i2").tobytes()
        result = resample_pcm16(source)
        self.assertEqual(len(result), 960)
        values = np.frombuffer(result, dtype="<i2")
        self.assertEqual(values[0], -32768)
        self.assertLessEqual(values.max(), 32767)
        self.assertEqual(resample_pcm16(source, 16000, 16000), source)


if __name__ == "__main__":
    unittest.main()
