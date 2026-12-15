"""Local check that a captured clip actually contains spoken words.

The microphone's frame detector (WebRTC VAD) also fires on coughs, keyboard
noise, a chair, a door. Before such a clip reaches Whisper, the speaker filter
or the cloud, the Silero model bundled with faster-whisper measures how much of
it is speech. Nothing is logged, saved or sent. Importing this loads nothing.
"""

import threading

_WINDOW = 512          # 32 ms at 16 kHz
_model = None
_lock = threading.Lock()


def _probabilities(samples):
    global _model
    import numpy as np
    with _lock:
        if _model is None:
            from faster_whisper.vad import get_vad_model
            _model = get_vad_model()
        padded = np.pad(samples, (0, (-len(samples)) % _WINDOW))
        return np.asarray(_model(padded, _WINDOW), dtype=np.float32).reshape(-1)


def measure(pcm, sample_rate=16000, *, threshold=0.5):
    """Return {'speech_seconds', 'longest_seconds', 'peak'} for mono PCM16.

    speech_seconds is the total time the model is confident of speech;
    longest_seconds is the longest unbroken stretch (a syllable-length burst
    such as a cough scores short here even when it is loud).
    """
    import numpy as np
    if sample_rate not in (16000, 24000) or not isinstance(pcm, bytes) or len(pcm) % 2:
        raise ValueError('speech gate needs 16 or 24 kHz mono PCM16')
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    if sample_rate != 16000:
        positions = np.arange(len(samples) * 2 // 3, dtype=np.float64) * 1.5
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    if len(samples) < _WINDOW:
        return {'speech_seconds': 0.0, 'longest_seconds': 0.0, 'peak': 0.0}
    probabilities = _probabilities(samples)
    voiced = probabilities >= threshold
    longest = run = 0
    for flag in voiced:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    step = _WINDOW / 16000
    return {'speech_seconds': round(float(voiced.sum()) * step, 3),
            'longest_seconds': round(longest * step, 3),
            'peak': round(float(probabilities.max()), 3)}


def contains_speech(pcm, sample_rate=16000, settings=None):
    """Return (is_speech, speech_seconds). Fails open if the model is unusable.

    speech_gate_min_seconds (default 0.2) is the least confident speech a clip
    must hold; a one-syllable answer is about 0.2-0.3 s, a cough or a key press
    scores close to zero. Set speech_gate to false to switch the check off.
    """
    settings = settings or {}
    if settings.get('speech_gate', True) is False:
        return True, None
    try:
        minimum = min(2.0, max(0.05, float(settings.get('speech_gate_min_seconds', 0.2))))
        seconds = measure(pcm, sample_rate)['speech_seconds']
    except Exception:
        return True, None
    return seconds >= minimum, seconds


class StreamingSpeech:
    """Frame-by-frame speech decision from the Silero model, for a live microphone.

    A drop-in for ``webrtcvad.Vad``: ``is_speech(frame, sample_rate)``. WebRTC's
    detector calls steady noise (a fan, an air conditioner) speech almost all
    the time, so an utterance never appears to end; this model does not. Each
    time 32 ms of new audio has arrived the last ``context_seconds`` are scored
    and the newest window decides. Falls back to WebRTC if the model is unusable.
    """

    def __init__(self, threshold=0.5, context_seconds=0.64, fallback_mode=3):
        import numpy as np
        self.threshold = min(0.95, max(0.05, float(threshold)))
        self._size = max(_WINDOW * 4, int(round(float(context_seconds) * 16000 / _WINDOW)) * _WINDOW)
        self._buffer = np.zeros(self._size, dtype=np.float32)
        self._new = 0
        self._voiced = False
        self._fallback = None
        self._fallback_mode = fallback_mode
        self.probability = 0.0

    def is_speech(self, pcm, sample_rate=16000):
        import numpy as np
        if self._fallback is not None:
            return self._fallback.is_speech(pcm, sample_rate)
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
        if len(samples) >= self._size:
            self._buffer[:] = samples[-self._size:]
        else:
            self._buffer = np.concatenate((self._buffer[len(samples):], samples))
        self._new += len(samples)
        if self._new >= _WINDOW:
            self._new %= _WINDOW
            try:
                self.probability = float(_probabilities(self._buffer)[-1])
                self._voiced = self.probability >= self.threshold
            except Exception:
                import webrtcvad
                self._fallback = webrtcvad.Vad(self._fallback_mode)
                return self._fallback.is_speech(pcm, sample_rate)
        return self._voiced


def frame_detector(settings=None):
    """The live-microphone speech detector chosen by ``voice_detector`` (silero or webrtc)."""
    settings = settings or {}
    if settings.get('voice_detector', 'webrtc') == 'silero':
        return StreamingSpeech(threshold=settings.get('voice_detector_threshold', 0.5))
    import webrtcvad
    return webrtcvad.Vad(2)
