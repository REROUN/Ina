"""Text and audio tidying for the local voice model; no model, device or network."""
import unittest

import numpy as np

from voice import speech_synth
from voice.speech_synth import plain_ending, tighten

RATE = speech_synth.SAMPLE_RATE


def tone(seconds, level=8000.0, frequency=220.0):
    time = np.arange(int(RATE * seconds)) / RATE
    return np.sin(2 * np.pi * frequency * time) * level


def pcm(*parts):
    return np.concatenate(parts).round().astype(np.int16).tobytes()


def silence(seconds):
    return np.zeros(int(RATE * seconds))


def loud_span(data):
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    heard = np.flatnonzero(np.abs(samples) > 80)
    return heard[0] / RATE, heard[-1] / RATE, len(samples) / RATE


class PlainEndingTests(unittest.TestCase):
    def test_sentence_endings_become_one_clean_mark(self):
        for given, expected in (
            ("알겠어요..", "알겠어요."), ("음… 그건 어려워요…", "음, 그건 어려워요."),
            ("좋아요 !", "좋아요!"), ("정말요?!", "정말요?"), ("네!!", "네!"),
            ("지금 열어 드릴게요", "지금 열어 드릴게요."), ("  네, 알겠어요.  ", "네, 알겠어요."),
            ("먼저 설정을 열고,", "먼저 설정을 열고."),
        ):
            self.assertEqual(plain_ending(given), expected)

    def test_numbers_and_ordinary_sentences_are_left_alone(self):
        for text in ("기온은 3.5도예요.", "안녕하세요! 저는 이나예요.", "음악을 틀어 드릴까요?"):
            self.assertEqual(plain_ending(text), text)
        self.assertEqual(plain_ending(""), "")
        self.assertEqual(plain_ending("..."), ".")


class TightenTests(unittest.TestCase):
    def test_silence_around_speech_is_bounded(self):
        out = tighten(pcm(silence(0.30), tone(0.60), silence(0.40)))
        first, last, total = loud_span(out)
        self.assertLessEqual(first, 0.06)
        self.assertAlmostEqual(total - last, 0.25, delta=0.03)
        self.assertAlmostEqual(last - first, 0.60, delta=0.03)      # the speech itself is all there

    def test_a_long_quiet_fade_is_shortened_but_a_soft_final_syllable_is_kept(self):
        fade = tone(0.40) * np.exp(-np.arange(int(RATE * 0.40)) / (RATE * 0.05))     # dies away slowly
        out = tighten(pcm(silence(0.10), tone(0.50), fade, silence(0.30)))
        first, last, _ = loud_span(out)
        self.assertLess(last - first, 0.50 + 0.12)

        soft = tone(0.15, level=1500.0)                                                # a quiet last syllable
        given = pcm(silence(0.10), tone(0.50), silence(0.05), soft, silence(0.30))
        first, last, _ = loud_span(tighten(given))
        self.assertAlmostEqual(last - first, 0.70, delta=0.03)

    def test_too_short_or_silent_audio_is_returned_unchanged(self):
        for data in (b"", pcm(tone(0.05)), pcm(silence(0.5))):
            self.assertEqual(tighten(data), data)

    def test_ending_speed_shortens_only_the_end_and_keeps_the_pitch(self):
        given = pcm(silence(0.10), tone(1.20), silence(0.30))
        plain, quick = tighten(given), tighten(given, ending_speed=1.3)
        first, last, _ = loud_span(plain)
        quick_first, quick_last, _ = loud_span(quick)
        saved = (last - first) - (quick_last - quick_first)
        self.assertAlmostEqual(saved, 0.45 - 0.45 / 1.3, delta=0.03)             # only the last 0.45 s is faster
        before = np.frombuffer(plain, dtype=np.int16)
        after = np.frombuffer(quick, dtype=np.int16)
        unchanged = int(RATE * 0.70)
        np.testing.assert_array_equal(before[:unchanged], after[:unchanged])
        ending = after[int(quick_last * RATE) - int(RATE * 0.25):int(quick_last * RATE) - int(RATE * 0.05)].astype(np.float32)
        crossings = np.count_nonzero(np.diff(np.signbit(ending)))
        self.assertAlmostEqual(crossings / 2 / 0.20, 220.0, delta=8.0)             # still 220 Hz
        self.assertLess(np.abs(np.diff(after.astype(np.float32))).max(), 8000 * 2 * np.pi * 220 / RATE * 1.5)   # no clicks

    def test_ending_speed_setting_is_applied_and_bad_values_are_ignored(self):
        raw = pcm(silence(0.10), tone(1.20), silence(0.30))
        from unittest.mock import patch
        with patch.object(speech_synth, "_ming", return_value=raw):
            plain = speech_synth.synthesize("안녕하세요.", {"voice_engine": "ming"})
            quick = speech_synth.synthesize("안녕하세요.", {"voice_engine": "ming", "voice_ending_speed": 1.2})
            self.assertLess(len(quick), len(plain))
            for bad in (True, "fast", None, 0.5):
                self.assertEqual(speech_synth.synthesize("안녕하세요.", {"voice_engine": "ming", "voice_ending_speed": bad}), plain)

    def test_by_default_every_sample_of_the_speech_is_left_as_synthesized(self):
        rng = np.random.default_rng(3)
        fade = tone(0.40) * np.exp(-np.arange(int(RATE * 0.40)) / (RATE * 0.05))
        speech = np.concatenate([tone(0.50) * (1 + 0.3 * rng.normal(size=int(RATE * 0.50))), fade])
        raw = pcm(silence(0.30), speech, silence(0.40))
        from unittest.mock import patch
        with patch.object(speech_synth, "_ming", return_value=raw):
            out = np.frombuffer(speech_synth.synthesize("안녕하세요.", {"voice_engine": "ming"}), dtype=np.int16)
        given = np.frombuffer(raw, dtype=np.int16)
        heard = np.flatnonzero(np.abs(out) > 80)
        kept = out[heard[0]:heard[-1] + 1]
        source = np.flatnonzero(np.abs(given) > 80)
        np.testing.assert_array_equal(kept, given[source[0]:source[0] + len(kept)])    # nothing faded or stretched
        dropped = given[source[0] + len(kept):]
        self.assertLess(np.abs(dropped).max(), 0.03 * np.abs(given).max())             # only the inaudible tail went
        self.assertLess(len(out), len(given))

    def test_local_model_output_is_tidied_unless_switched_off(self):
        raw = pcm(silence(0.30), tone(0.60), silence(0.40))
        from unittest.mock import patch
        with patch.object(speech_synth, "_ming", return_value=raw):
            tidy = speech_synth.synthesize("안녕하세요.", {"voice_engine": "ming"})
            self.assertLess(len(tidy), len(raw))
            self.assertEqual(speech_synth.synthesize("안녕하세요.", {"voice_engine": "ming", "voice_tight_endings": False}), raw)


class PiecesTests(unittest.TestCase):
    SETTINGS = {"voice_engine": "ming"}

    def cut(self, data, *sizes):
        out, at = [], 0
        while at < len(data):
            size = sizes[len(out) % len(sizes)] * 2
            out.append(data[at:at + size])
            at += size
        return out

    def speech(self):
        rng = np.random.default_rng(4)
        fade = tone(0.30) * np.exp(-np.arange(int(RATE * 0.30)) / (RATE * 0.05))
        return pcm(silence(0.22), tone(0.60) * (1 + 0.2 * rng.normal(size=int(RATE * 0.60))), silence(0.35),
                   tone(0.50, level=7000.0), fade, silence(0.45))

    def test_pieces_add_up_to_the_same_sound_as_the_whole_sentence(self):
        raw = self.speech()
        whole = tighten(raw, fade=None)
        for sizes in ((23040,), (18720, 23040), (5000, 333, 12001), (len(raw),)):
            self.assertEqual(b"".join(speech_synth.tighten_pieces(self.cut(raw, *sizes))), whole)

    def test_sound_goes_out_before_the_sentence_is_complete(self):
        pieces, taken = self.cut(self.speech(), 23040), []

        def arriving():
            for piece in pieces:
                taken.append(piece)
                yield piece

        next(speech_synth.tighten_pieces(arriving()))
        self.assertLess(len(taken), len(pieces) // 2)

    def test_silent_or_tiny_sound_is_treated_as_before(self):
        for raw in (pcm(tone(0.05)), pcm(silence(0.5))):
            self.assertEqual(b"".join(speech_synth.tighten_pieces([raw])), raw)

    def test_a_model_that_fails_midway_says_the_whole_sentence_again(self):
        from unittest.mock import patch
        raw = self.speech()

        def broken(text, settings):
            yield raw[:RATE]
            raise speech_synth.SpeechUnavailable("gone")

        with patch.object(speech_synth, "_ming_pieces", side_effect=broken), \
                patch.object(speech_synth, "synthesize", return_value=b"whole") as again:
            self.assertEqual(list(speech_synth.speak_pieces("안녕하세요.", self.SETTINGS))[-1], b"whole")
            again.assert_called_once()

    def test_other_voices_and_altered_endings_use_the_whole_sentence(self):
        from unittest.mock import patch
        with patch.object(speech_synth, "_ming_pieces") as stream, \
                patch.object(speech_synth, "synthesize", return_value=b"whole"):
            for settings in ({"voice_engine": "sapi"}, {}, dict(self.SETTINGS, voice_ending_speed=1.2)):
                self.assertEqual(list(speech_synth.speak_pieces("안녕하세요.", settings)), [b"whole"])
            stream.assert_not_called()

    def test_frames_are_read_to_the_end_mark_and_a_cut_off_stream_is_an_error(self):
        from io import BytesIO
        from unittest.mock import patch
        frame = lambda data: len(data).to_bytes(4, "little") + data
        good = frame(b"ab" * 5) + frame(b"cd") + frame(b"")
        with patch.object(speech_synth, "_ask_ming", side_effect=lambda *_: BytesIO(good)):
            self.assertEqual(list(speech_synth._ming_pieces("네", {})), [b"ab" * 5, b"cd"])
        for cut in (good[:-4], good[:-6], good[:2], b""):
            with patch.object(speech_synth, "_ask_ming", side_effect=lambda *_: BytesIO(cut)), \
                    self.assertRaises(speech_synth.SpeechUnavailable):
                list(speech_synth._ming_pieces("네", {}))


if __name__ == "__main__":
    unittest.main()
