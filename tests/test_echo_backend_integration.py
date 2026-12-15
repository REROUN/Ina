"""Echo-backend wiring and interruption evidence, with no devices or network."""

from contextlib import ExitStack
import json
import socket
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice.echo_guard import EchoFrame
from voice import voice_input


SILENCE = bytes(640)
USER_PCM = b'\x81\x01' * 320
RAW_PCM = b'\x33\x04' * 320


def echo_frame(*, allow=False, playback=True, pcm=SILENCE, raw=.04, residual=.001, correlation=.91):
    return EchoFrame(pcm, raw, residual, allow, playback, correlation)


class EchoBackendIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.device = self.stack.enter_context(patch.object(
            voice_input.sd, 'RawInputStream', side_effect=AssertionError('No real microphone')))
        self.stack.enter_context(patch.object(
            socket.socket, 'connect', side_effect=AssertionError('No network')))
        self.reference = self.stack.enter_context(patch.object(voice_input, 'EchoGuard'))
        self.backend = Mock()
        self.backend.process.return_value = echo_frame()
        self.factory = Mock(return_value=self.backend)
        self.stack.enter_context(patch.dict(sys.modules, {
            'voice.webrtc_echo': SimpleNamespace(WebRTCEchoGuard=self.factory),
        }))
        self.vad = SimpleNamespace(is_speech=Mock(side_effect=lambda pcm, rate: pcm != SILENCE))

    def capture(self, **kwargs):
        kwargs.setdefault('settings', {'echo_backend': 'webrtc'})
        kwargs.setdefault('sample_rate', 16000)
        capture = voice_input.ConversationInput(**kwargs)
        self.addCleanup(capture.close)
        return capture

    def accept(self, capture, count, result):
        self.backend.process.return_value = result
        for _ in range(count):
            capture._accept_frame(RAW_PCM, self.vad)

    def test_explicit_webrtc_backend_receives_settings_without_reference_fallback(self):
        settings = {'echo_backend': 'webrtc', 'barge_in_minimum_rms': .012}
        capture = self.capture(settings=settings)
        self.assertIs(capture._echo, self.backend)
        self.assertEqual(capture.echo_backend, 'webrtc')
        self.factory.assert_called_once_with(settings)
        self.reference.assert_not_called()
        self.device.assert_not_called()

    def test_reference_backend_remains_explicit_and_default_without_native_import(self):
        with patch.dict(sys.modules, {'voice.webrtc_echo': None}):
            for settings in ({}, {'echo_backend': 'reference'}):
                with self.subTest(settings=settings):
                    capture = self.capture(settings=settings)
                    self.assertIs(capture._echo, self.reference.return_value)
                    self.assertEqual(capture.echo_backend, 'reference')
        self.assertEqual(self.reference.call_count, 2)
        self.factory.assert_not_called()
        self.device.assert_not_called()

    def test_unavailable_requested_backend_fails_before_microphone_and_never_falls_back(self):
        with patch.dict(sys.modules, {'voice.webrtc_echo': None}):
            with self.assertRaises(ModuleNotFoundError):
                self.capture()
        self.reference.assert_not_called()
        self.device.assert_not_called()

    def test_backend_dependency_or_initialization_failure_is_not_raw_audio_fallback(self):
        for failure in (ImportError('native dependency missing'), RuntimeError('engine rejected setup')):
            with self.subTest(failure=type(failure).__name__):
                self.factory.side_effect = failure
                with self.assertRaises(type(failure)):
                    self.capture()
        self.reference.assert_not_called()
        self.device.assert_not_called()

    def test_unknown_backend_rejected_before_backend_creation_or_device_open(self):
        for backend in ('raw', 'unknown', '', None, True, 1):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                self.capture(settings={'echo_backend': backend})
        self.factory.assert_not_called()
        self.reference.assert_not_called()
        self.device.assert_not_called()

    def test_reference_output_and_lifecycle_are_forwarded_to_selected_backend(self):
        capture = self.capture()
        capture.set_output_active(True)
        capture.feed_output(USER_PCM, sample_rate=16000)
        capture.set_output_active(False)
        self.backend.set_output_active.assert_any_call(True)
        self.backend.set_output_active.assert_any_call(False)
        self.backend.feed_output.assert_called_once_with(USER_PCM, 16000)
        capture.close()
        self.backend.clear.assert_called_once()
        capture.feed_output(USER_PCM, sample_rate=16000)
        capture.set_output_active(True)
        self.backend.feed_output.assert_called_once()
        self.assertEqual(self.backend.set_output_active.call_count, 2)

    def test_double_check_vetoes_echo_the_main_backend_let_through(self):
        starts = Mock()
        check = self.reference.return_value
        capture = self.capture(on_speech_start=starts,
                               settings={'echo_backend': 'webrtc', 'echo_double_check': True,
                                         'barge_in_min_seconds': .4})
        capture.feed_output(USER_PCM, sample_rate=16000)
        check.feed_output.assert_called_once_with(USER_PCM, 16000)
        leaked = echo_frame(allow=True, pcm=USER_PCM, raw=.05, residual=.04, correlation=0.0)
        check.process.return_value = echo_frame(allow=False, correlation=.88)
        self.accept(capture, 40, leaked)
        starts.assert_not_called()
        self.assertTrue(capture._queue.empty())
        # A real voice over the answer passes both, after the longer barge-in time.
        check.process.return_value = echo_frame(allow=True, pcm=USER_PCM, correlation=.1)
        self.accept(capture, 19, leaked)
        starts.assert_not_called()
        self.accept(capture, 1, leaked)
        starts.assert_called_once_with()
        self.assertEqual(capture.speech_diagnostics['correlation'], .1)

    def test_suppressed_echo_never_invokes_speech_callback_or_queues_a_turn(self):
        starts, levels = Mock(), []
        capture = self.capture(on_speech_start=starts, on_level=lambda *args: levels.append(args))
        self.accept(capture, 70, echo_frame(allow=False, pcm=SILENCE, raw=.04, residual=.003))
        starts.assert_not_called()
        self.assertTrue(capture._queue.empty())
        self.assertFalse(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(capture.speech_diagnostics, {})
        self.vad.is_speech.assert_not_called()
        self.assertEqual(levels[-1], (0.0, .04))
        self.device.assert_not_called()

    def test_independent_voice_preserves_200ms_confirmation_and_full_queued_pcm(self):
        starts = Mock()
        capture = self.capture(on_speech_start=starts)
        user = echo_frame(allow=True, pcm=USER_PCM, raw=.05, residual=.025, correlation=.12)
        self.accept(capture, 9, user)
        starts.assert_not_called()
        self.assertFalse(capture.has_confirmed_speech)
        self.accept(capture, 1, user)
        starts.assert_called_once_with()
        self.assertTrue(capture.has_confirmed_speech)
        self.accept(capture, 3, user)
        self.accept(capture, 30, echo_frame(allow=False, playback=False))
        starts.assert_called_once_with()
        self.assertEqual(capture._queue.get_nowait(), USER_PCM * 13 + SILENCE * 30)
        self.assertFalse(capture.has_pending_speech)
        self.assertFalse(capture.has_confirmed_speech)
        self.device.assert_not_called()

    def test_diagnostics_are_frozen_before_callback_and_exclude_audio_or_text(self):
        observed = []
        capture = self.capture(on_speech_start=lambda: observed.append(
            (capture.has_confirmed_speech, capture.speech_diagnostics)))
        user = echo_frame(allow=True, pcm=USER_PCM, raw=.0543219,
                          residual=.0234567, correlation=.1234567)
        self.accept(capture, 9, user)
        self.assertEqual(capture.speech_diagnostics, {})
        self.accept(capture, 1, user)
        expected = {'playback': True, 'raw_rms': .05432, 'residual_rms': .02346,
                    'correlation': .1235, 'echo_backend': 'webrtc'}
        self.assertEqual(observed, [(True, expected)])
        # Different subsequent frames must not rewrite the reason for that interruption.
        self.accept(capture, 4, echo_frame(allow=True, pcm=USER_PCM, raw=.07,
                                         residual=.04, correlation=.4))
        self.accept(capture, 30, echo_frame(playback=False))
        self.assertEqual(capture.speech_diagnostics, expected)
        external = capture.speech_diagnostics
        external['raw_rms'] = 100
        self.assertEqual(capture.speech_diagnostics, expected)
        self.assertTrue(all(type(value) in (str, bool, float, int)
                            for value in capture.speech_diagnostics.values()))
        self.assertEqual(set(capture.speech_diagnostics), set(expected))
        json.dumps(capture.speech_diagnostics, allow_nan=False)
        self.assertNotIn('pcm', repr(capture.speech_diagnostics))
        self.assertNotIn('text', repr(capture.speech_diagnostics))

    def test_next_confirmed_turn_replaces_diagnostics_only_when_it_reaches_minimum(self):
        capture = self.capture()
        self.accept(capture, 10, echo_frame(allow=True, pcm=USER_PCM))
        first = capture.speech_diagnostics
        self.accept(capture, 30, echo_frame(playback=False))
        capture._queue.get_nowait()
        second = echo_frame(allow=True, playback=False, pcm=USER_PCM, raw=.06,
                            residual=.06, correlation=0.0)
        self.accept(capture, 9, second)
        self.assertEqual(capture.speech_diagnostics, first)
        self.accept(capture, 1, second)
        self.assertEqual(capture.speech_diagnostics['raw_rms'], .06)
        self.assertFalse(capture.speech_diagnostics['playback'])

    def test_backend_process_error_never_authorizes_interruption_or_raw_queue(self):
        starts = Mock()
        capture = self.capture(on_speech_start=starts)
        self.backend.process.side_effect = RuntimeError('processing failed')
        with self.assertRaises(RuntimeError):
            capture._accept_frame(RAW_PCM, self.vad)
        starts.assert_not_called()
        self.assertTrue(capture._queue.empty())
        self.assertFalse(capture.has_confirmed_speech)
        self.assertEqual(capture.speech_diagnostics, {})
        self.reference.assert_not_called()


if __name__ == '__main__':
    unittest.main()
