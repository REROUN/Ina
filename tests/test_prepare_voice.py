"""Generate a greeting from a fake local synthesizer; no API, SAPI voice or devices."""

import contextlib
import io
from pathlib import Path
import socket
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import wave

import sounddevice

from setup import prepare_voice
from voice import speech_synth
from voice import voice_output

RATE = speech_synth.SAMPLE_RATE
QUARTER = RATE // 4      # samples in the 0.25 s fixtures


class FakeStream:
    """Stands in for voice_output.stream_pcm and records how its generator ended."""
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False
        self.exit_type = None
        self.calls = []

    def __call__(self, client, text, *, settings=None, cancelled=None):
        self.calls.append((client, text, settings))
        try:
            for chunk in self.chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk
        except BaseException as error:
            self.exit_type = type(error)
            raise
        finally:
            self.closed = True


class PrepareVoiceTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.destination = self.directory / "ready.wav"
        with wave.open(str(self.destination), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(16000)
            recording.writeframes(struct.pack("<h", 321) * 1600)
        self.original = self.destination.read_bytes()
        self.stack.enter_context(patch.object(
            socket.socket, "connect", side_effect=AssertionError("Network forbidden in test"),
        ))
        self.stack.enter_context(patch.object(
            sounddevice, "RawOutputStream", side_effect=AssertionError("Audio devices forbidden in test"),
        ))
        self.output = self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        # The Windows voice must never be opened here; each test supplies the PCM.
        self.synthesize = self.stack.enter_context(patch.object(
            voice_output, "synthesize", side_effect=AssertionError("Speech engine forbidden in test"),
        ))
        self.client = Mock(name="unused_client")

    def synthesized(self, pcm):
        self.synthesize.side_effect = None
        self.synthesize.return_value = pcm

    def streamed(self, *chunks):
        stream = FakeStream(chunks)
        self.stack.enter_context(patch.object(prepare_voice, "stream_pcm", stream))
        return stream

    def assert_original_preserved(self):
        self.assertEqual(self.destination.read_bytes(), self.original)
        self.assertEqual(list(self.directory.iterdir()), [self.destination], "Partial WAV must be removed")

    def test_stream_failure_after_audio_preserves_existing_greeting(self):
        stream = self.streamed(struct.pack("<h", 1234) * 6000,
                               speech_synth.SpeechUnavailable("synthetic synthesis lost"))
        with self.assertRaisesRegex(speech_synth.SpeechUnavailable, "synthetic synthesis lost"):
            prepare_voice.prepare_ready(self.client, {}, self.destination)
        self.assert_original_preserved()
        self.assertTrue(stream.closed)
        self.assertIs(stream.exit_type, speech_synth.SpeechUnavailable)

    def test_unavailable_voice_preserves_existing_greeting(self):
        self.synthesize.side_effect = speech_synth.SpeechUnavailable("synthetic missing voice")
        with self.assertRaisesRegex(speech_synth.SpeechUnavailable, "synthetic missing voice"):
            prepare_voice.prepare_ready(self.client, {}, self.destination)
        self.assert_original_preserved()

    def test_too_short_completed_audio_preserves_existing_greeting(self):
        for pcm in (b"\x00\x00" * (RATE // 5 - 1), b""):
            with self.subTest(samples=len(pcm) // 2):
                self.synthesized(pcm)
                with self.assertRaisesRegex(ValueError, "too short"):
                    prepare_voice.prepare_ready(self.client, {}, self.destination)
                self.assert_original_preserved()

    def test_success_atomically_replaces_with_exact_mono_pcm_and_shared_profile(self):
        original_pcm = struct.pack("<hh", -2304, 4096) * (QUARTER // 2)
        self.synthesized(original_pcm)
        settings = {"voice_name": "Heami", "voice_speed": 0.91}
        replacements = []
        original_replace = Path.replace

        def checked_replace(source, target):
            self.assertEqual(self.destination.read_bytes(), self.original)
            with wave.open(str(source), "rb") as recording:
                self.assertEqual(recording.getparams()[:4], (1, 2, RATE, QUARTER))
                self.assertEqual(recording.readframes(QUARTER + 1), original_pcm)
            replacements.append((source, target))
            return original_replace(source, target)

        with patch.object(Path, "replace", checked_replace):
            duration = prepare_voice.prepare_ready(self.client, settings, self.destination)
        self.assertEqual(duration, 0.25)
        self.assertEqual(len(replacements), 1)
        self.assertEqual(list(self.directory.iterdir()), [self.destination])
        with wave.open(str(self.destination), "rb") as recording:
            self.assertEqual(recording.getparams()[:4], (1, 2, RATE, QUARTER))
            self.assertEqual(recording.getcomptype(), "NONE")
            self.assertEqual(recording.readframes(QUARTER + 1), original_pcm)
        # The same local voice profile as live speech, and nothing is sent to any client.
        self.synthesize.assert_called_once_with("네, 말씀하세요.", settings)
        self.assertEqual(self.client.mock_calls, [])

    def test_overlong_audio_closes_suspended_generator_and_discards_partial_file(self):
        block = b"\x01\x00" * 480
        stream = self.streamed(*([block] * (RATE * 10 // 480 + 2)))
        with self.assertRaisesRegex(ValueError, "exceeded ten seconds"):
            prepare_voice.prepare_ready(self.client, {}, self.destination)
        self.assert_original_preserved()
        self.assertTrue(stream.closed)
        self.assertIs(stream.exit_type, GeneratorExit, "Consumer limit must close the suspended stream")
        self.assertEqual(stream.calls, [(self.client, "네, 말씀하세요.", {})])

    def test_overlong_synthesized_audio_discards_partial_file(self):
        self.synthesized(b"\x01\x00" * (RATE * 10 + 480))
        with self.assertRaisesRegex(ValueError, "exceeded ten seconds"):
            prepare_voice.prepare_ready(self.client, {}, self.destination)
        self.assert_original_preserved()

    def test_replace_failure_preserves_previous_file_and_cleans_temporary_file(self):
        self.synthesized(b"\x01\x00" * QUARTER)
        with patch.object(Path, "replace", side_effect=PermissionError("synthetic destination locked")):
            with self.assertRaisesRegex(PermissionError, "synthetic destination locked"):
                prepare_voice.prepare_ready(self.client, {}, self.destination)
        self.assert_original_preserved()

    def test_incomplete_final_sample_from_engine_is_never_saved(self):
        # Through the real synthesize(): only the Windows voice objects are fake.
        pcm = b"\x01\x00" * QUARTER
        memory = Mock()
        memory.GetData.return_value = pcm + b"\x01"
        engine = NS(CreateObject=Mock(return_value=memory))
        voice = Mock()
        self.stack.enter_context(patch.object(voice_output, "synthesize", speech_synth.synthesize))
        self.stack.enter_context(patch.object(speech_synth, "_voice", return_value=voice))
        self.stack.enter_context(patch.dict(sys.modules, {"comtypes": NS(client=engine), "comtypes.client": engine}))
        self.assertEqual(prepare_voice.prepare_ready(self.client, {}, self.destination), 0.25)
        voice.Speak.assert_called_once()
        self.assertEqual(voice.Speak.call_args.args[0], "네, 말씀하세요.")
        with wave.open(str(self.destination), "rb") as recording:
            self.assertEqual(recording.getparams()[:4], (1, 2, RATE, QUARTER))
            self.assertEqual(recording.readframes(QUARTER + 1), pcm)
        self.assertEqual(self.destination.stat().st_size, 44 + len(pcm))

    def test_main_generates_locally_without_creating_a_client(self):
        from core import assistant_app
        settings = {"voice_name": "Fixture Voice"}
        with patch.object(assistant_app, "load_settings", return_value=settings), patch.object(
                assistant_app, "create_client", side_effect=AssertionError("No API client for local speech")), patch.object(
                prepare_voice, "prepare_ready", return_value=1.5) as prepare:
            self.assertEqual(prepare_voice.main(), 0)
        prepare.assert_called_once_with(None, settings, assistant_app.ROOT / "assets" / "ready.wav")
        self.assertIn("voice=Fixture Voice, duration=1.50s", self.output.getvalue())


class RecordedReadyTests(unittest.TestCase):
    def write(self, path, rate=RATE, channels=1, seconds=1.0):
        import wave
        with wave.open(str(path), 'wb') as recording:
            recording.setnchannels(channels); recording.setsampwidth(2); recording.setframerate(rate)
            recording.writeframes(b'\x01\x00' * int(rate * seconds) * channels)

    def test_a_recorded_greeting_is_copied_as_it_is(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            source, destination = Path(folder) / 'recorded.wav', Path(folder) / 'ready.wav'
            self.write(source, seconds=1.5)
            self.assertAlmostEqual(prepare_voice.use_recorded_ready(source, destination), 1.5)
            self.assertEqual(destination.read_bytes(), source.read_bytes())
            self.assertEqual([p.name for p in Path(folder).iterdir() if p.suffix == '.wav' and 'tmp' in p.name], [])

    def test_missing_or_unsuitable_recordings_are_not_used(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'ready.wav'
            destination.write_bytes(b'keep')
            self.assertIsNone(prepare_voice.use_recorded_ready(Path(folder) / 'none.wav', destination))
            for name, kind in (('rate', dict(rate=RATE // 2)), ('stereo', dict(channels=2)), ('short', dict(seconds=0.05)), ('long', dict(seconds=11))):
                source = Path(folder) / (name + '.wav')
                self.write(source, **kind)
                self.assertIsNone(prepare_voice.use_recorded_ready(source, destination), name)
            (Path(folder) / 'junk.wav').write_bytes(b'not audio')
            self.assertIsNone(prepare_voice.use_recorded_ready(Path(folder) / 'junk.wav', destination))
            self.assertEqual(destination.read_bytes(), b'keep')


if __name__ == "__main__":
    unittest.main()
