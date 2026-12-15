"""One canonical local transcription for active dialogue; no audio leaves the PC.

Claude takes text, so each utterance is recognized here with the larger local
Whisper model and the caller uses that text for both the model input and tool
authorization. Nothing is written to disk and nothing is retried.
"""

import math
import threading
import time


class ActiveTranscriber:
    def __init__(self, settings):
        self.settings = dict(settings or {})
        size = self.settings.get('active_transcription_model', 'small')
        if size not in ('base', 'small'):
            raise ValueError('active_transcription_model must be base or small')
        self.size = size
        timeout = float(self.settings.get('active_transcription_timeout', 20))
        if not math.isfinite(timeout) or not .1 <= timeout <= 60:
            raise ValueError('active_transcription_timeout must be between 0.1 and 60')
        self.timeout = timeout
        language = self.settings.get('active_transcription_language', self.settings.get('speech_language', 'auto'))
        self.language = language if isinstance(language, str) else 'auto'
        self._closed = threading.Event()

    def close(self):
        self._closed.set()

    def transcribe(self, pcm, *, sample_rate=16000, cancelled=None):
        caller_cancelled = cancelled or (lambda: False)
        started = time.monotonic()
        deadline = started + self.timeout
        stopped = lambda: self._closed.is_set() or caller_cancelled() or time.monotonic() >= deadline

        def result(reason, text=''):
            return {'accepted': reason == 'accepted', 'reason': reason, 'text': text,
                    'seconds': round(time.monotonic() - started, 3)}

        if self._closed.is_set() or caller_cancelled():
            return result('cancelled')
        if (sample_rate != 16000 or not isinstance(pcm, bytes) or len(pcm) % 2
                or not 3200 <= len(pcm) <= 32_000 * 60):
            return result('invalid_audio')
        try:
            from voice.local_speech import _registered_recognizer
            heard = _registered_recognizer(self.settings, None, self.size).transcribe(
                pcm, sample_rate=16000, cancelled=stopped, language=self.language, beam_size=1)
        except Exception:
            return result('request_failed')
        if self._closed.is_set() or caller_cancelled():
            return result('cancelled')
        if time.monotonic() >= deadline:
            return result('timeout')
        text = heard.get('text', '')
        if not isinstance(text, str) or not text.strip():
            return result('empty')
        if len(text) > 12_000:
            return result('text_too_long')
        # A low-confidence reading is still the only reading; the speech gate
        # and the dialogue loop already rejected non-speech before this point.
        if heard.get('reason') not in ('recognized', 'low_confidence'):
            return result('request_failed')
        return result('accepted', text.strip())
