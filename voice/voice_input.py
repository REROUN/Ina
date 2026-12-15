import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import replace

import sounddevice as sd

from voice.echo_guard import EchoGuard, resample_pcm16
from voice.speech_gate import frame_detector

MIC_DEVICE = 1
SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SIZE = SAMPLE_RATE * FRAME_MS // 1000
INPUT_VISUALIZER_RMS = 0.05  # Microphone speech is quieter than synthesized output.


def _notify(callback, *arguments):
    if callback is not None:
        try:
            callback(*arguments)
        except Exception as error:
            logging.getLogger("ina").debug("Input callback failed (%s)", type(error).__name__)


class ConversationInput:
    """One continuous microphone for an active conversation, including playback.

    A bounded queue retains up to two complete utterances. Capture occurs on one
    worker thread; callbacks must be quick and thread-safe. This object makes no
    API calls, saves no audio, and is closed when the conversation returns idle.
    Playback-reference suppression reduces self-interruption; it is not full AEC.
    Early candidates retain pre-roll and update levels, but on_speech_start is
    emitted only after the same voiced-duration minimum used to accept a turn.
    Capture always uses 16 kHz. ``sample_rate`` selects returned PCM: native
    16 kHz for local recognition, or the compatible default of 24 kHz.
    """

    def __init__(self, device=None, cancelled=None, on_level=None, on_speech_start=None,
                 silence_seconds=.6, max_seconds=30, settings=None, sample_rate=24000):
        settings = settings or {}
        if type(sample_rate) is not int or sample_rate not in (16000, 24000):
            raise ValueError("Output sample_rate must be 16000 or 24000")
        self.sample_rate = sample_rate
        for name, value in (("silence_seconds", silence_seconds), ("max_seconds", max_seconds)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.device = MIC_DEVICE if device is None else device
        self.cancelled = cancelled or (lambda: False)
        self.on_level = on_level
        self.on_speech_start = on_speech_start
        self._silence_frames = max(1, math.ceil(silence_seconds*1000/FRAME_MS))
        self._max_frames = max(3, math.ceil(min(60, max_seconds)*1000/FRAME_MS))
        self._voice_frames = min(8, max(3, int(settings.get("voice_start_frames", 3))))
        self._overlap_frames = min(12, max(4, int(settings.get("barge_in_start_frames", 4))))
        minimum_voice = float(settings.get("voice_min_utterance_seconds", .20))
        if not math.isfinite(minimum_voice) or minimum_voice <= 0:
            raise ValueError("voice_min_utterance_seconds must be finite and positive")
        self._minimum_voiced_frames = max(1, math.ceil(minimum_voice*1000/FRAME_MS))
        self._settings = dict(settings)
        # With the noise-robust detector the level meter follows speech only,
        # so a fan or air conditioner does not look like someone talking.
        self._meter_follows_speech = settings.get('voice_detector', 'webrtc') == 'silero'
        barge_voice = float(settings.get("barge_in_min_seconds", minimum_voice))
        if not math.isfinite(barge_voice) or barge_voice <= 0:
            raise ValueError("barge_in_min_seconds must be finite and positive")
        # Leaked echo is patchy; a person talking over the answer is not.
        self._barge_voiced_frames = max(self._minimum_voiced_frames,
                                        math.ceil(min(2.0, barge_voice)*1000/FRAME_MS))
        self.echo_backend = settings.get('echo_backend', 'reference')
        self._echo_check = None
        if self.echo_backend == 'webrtc':
            from voice.webrtc_echo import WebRTCEchoGuard
            self._echo = WebRTCEchoGuard(settings)
            # AEC3 passes the assistant's own voice through whenever it loses
            # alignment with the speaker. The correlation guard searches the
            # whole recent output for the microphone frame and vetoes those.
            if settings.get('echo_double_check', False) is True:
                self._echo_check = EchoGuard(settings)
        elif self.echo_backend == 'reference':
            self._echo = EchoGuard(settings)
        else:
            raise ValueError('echo_backend must be reference or webrtc')
        self._speech_diagnostics = {}
        self._queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._finished = threading.Event()
        self._capturing = threading.Event()
        self._speech_confirmed = threading.Event()
        self._pending_lock = threading.RLock()
        self._lifecycle = threading.Lock()
        self._thread = None
        self._stream = None
        self._error = None
        self._closed = False
        self._pre_roll = deque(maxlen=min(15, self._max_frames))
        self._pre_roll_voiced = deque(maxlen=self._pre_roll.maxlen)
        self._frames = bytearray()
        self._voiced_run = self._silent_run = 0
        self._utterance_voiced_frames = 0
        self._discarding = False
        self.dropped_utterances = 0

    @property
    def speech_diagnostics(self):
        """Only scalar measurements of the frame that confirmed speech."""
        with self._pending_lock:
            return dict(self._speech_diagnostics)

    @property
    def has_pending_speech(self):
        """Capture/wait state, including candidates and invalid-turn sentinels."""
        with self._pending_lock:
            return not self._closed and not self._stop.is_set() and (
                self._capturing.is_set() or not self._queue.empty())

    @property
    def has_confirmed_speech(self):
        """Valid ongoing speech or an unconsumed completed utterance.

        Use this for interrupting/replacing an accepted request. A short VAD
        candidate and an empty overflow/overlong sentinel are not new speech.
        Inspect only the truthiness of the at-most-two queued PCM blocks, under
        Queue's mutex, so popping or dropping one cannot leave a stale counter.
        """
        with self._pending_lock:
            if self._closed or self._cancelled():
                return False
            if self._speech_confirmed.is_set():
                return True
            with self._queue.mutex:
                return any(self._queue.queue)

    def __enter__(self):
        return self.start()

    def __exit__(self, *arguments):
        self.close()

    def start(self):
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("Conversation input is closed")
            if self._thread is None:
                if self.cancelled():
                    self._stop.set()
                    self._ready.set()
                    self._finished.set()
                    _notify(self.on_level, 0.0, 0.0)
                    return self
                self._thread = threading.Thread(target=self._capture, name="ina-conversation-input", daemon=True)
                self._thread.start()
        if not self._ready.wait(5):
            self.close()
            raise TimeoutError("Microphone stream did not start")
        if self._error is not None:
            raise self._error
        return self

    def feed_output(self, pcm, sample_rate=24000):
        if not self._stop.is_set():
            self._echo.feed_output(pcm, sample_rate)
            if self._echo_check is not None:
                self._echo_check.feed_output(pcm, sample_rate)

    def set_output_active(self, active):
        if not self._stop.is_set():
            self._echo.set_output_active(active)
            if self._echo_check is not None:
                self._echo_check.set_output_active(active)

    def _clear_echo(self):
        self._echo.clear()
        if self._echo_check is not None:
            self._echo_check.clear()

    def _cancelled(self):
        return self._stop.is_set() or self.cancelled()

    def _reset_capture(self):
        self._pre_roll.clear()
        self._pre_roll_voiced.clear()
        self._frames.clear()
        self._voiced_run = self._silent_run = 0
        self._utterance_voiced_frames = 0
        self._capturing.clear()
        self._speech_confirmed.clear()

    def _enqueue(self, pcm):
        if self._cancelled():
            return
        while True:
            try:
                self._queue.put_nowait(pcm)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.dropped_utterances += 1
                except queue.Empty:
                    pass

    def _accept_frame(self, data, vad):
        result = self._echo.process(data)
        if self._echo_check is not None:
            check = self._echo_check.process(data)
            if result.playback and check.playback:
                result = (replace(result, correlation=check.correlation)
                          if check.allow_speech or not result.allow_speech else
                          replace(result, pcm=bytes(len(data)), allow_speech=False,
                                  correlation=check.correlation))
        voiced = result.allow_speech and vad.is_speech(result.pcm, SAMPLE_RATE)
        shown = result.allow_speech and (voiced or not self._meter_follows_speech)
        _notify(self.on_level, min(1.0, result.residual_rms/INPUT_VISUALIZER_RMS) if shown else 0.0,
                result.raw_rms)
        if self._discarding:
            self._silent_run = 0 if voiced else self._silent_run+1
            if self._silent_run >= self._silence_frames:
                self._discarding = False
                self._reset_capture()
            return
        if not self._capturing.is_set():
            self._pre_roll.append(result.pcm)
            self._pre_roll_voiced.append(bool(voiced))
            self._voiced_run = self._voiced_run+1 if voiced else 0
            candidate_frames = self._overlap_frames if result.playback else self._voice_frames
            if self._voiced_run < candidate_frames:
                return
            self._frames.extend(b"".join(self._pre_roll))
            self._utterance_voiced_frames = sum(self._pre_roll_voiced)
            self._capturing.set()
        else:
            self._frames.extend(result.pcm)
            self._utterance_voiced_frames += int(bool(voiced))
            self._silent_run = 0 if voiced else self._silent_run+1
            if self._silent_run >= self._silence_frames:
                # A click/brief VAD spurt neither interrupts the current answer
                # nor becomes an API-bound utterance after trailing silence.
                completed = None
                if self._utterance_voiced_frames >= self._minimum_voiced_frames:
                    completed = (bytes(self._frames) if self.sample_rate == 16000
                                 else resample_pcm16(self._frames, 16000, 24000))
                with self._pending_lock:
                    self._reset_capture()
                    if completed is not None:
                        self._enqueue(completed)
                return
        if len(self._frames) >= self._max_frames*FRAME_SIZE*2:
            with self._pending_lock:
                self._reset_capture()
                self._discarding = True
                self._enqueue(b"")
            return
        if (not self._speech_confirmed.is_set()
                and self._utterance_voiced_frames >= (self._barge_voiced_frames if result.playback
                                                      else self._minimum_voiced_frames)
                and not self._cancelled()):
            # Confirm before notifying so callback-side request guards observe
            # the same state. Preserve early capture/pre-roll for the first word.
            with self._pending_lock:
                self._speech_diagnostics = {
                    'playback': bool(result.playback),
                    'raw_rms': round(result.raw_rms, 5),
                    'residual_rms': round(result.residual_rms, 5),
                    'correlation': round(result.correlation, 4),
                    'echo_backend': self.echo_backend,
                }
                self._speech_confirmed.set()
            _notify(self.on_speech_start)

    def _capture(self):
        try:
            vad = frame_detector(self._settings)
            stream = sd.RawInputStream(device=self.device, samplerate=SAMPLE_RATE, channels=1,
                                       dtype="int16", blocksize=FRAME_SIZE)
            self._stream = stream
            with stream:
                self._ready.set()
                while not self._cancelled():
                    data, overflowed = stream.read(FRAME_SIZE)
                    if self._cancelled():
                        break
                    if overflowed:
                        with self._pending_lock:
                            self._reset_capture()
                            self._discarding = False
                            self._enqueue(b"")
                        continue
                    self._accept_frame(bytes(data), vad)
        except Exception as error:
            if not self._cancelled():
                self._error = error
        finally:
            self._stream = None
            self._reset_capture()
            self._clear_echo()
            _notify(self.on_level, 0.0, 0.0)
            self._ready.set()
            self._finished.set()

    def record(self, wait_seconds=120):
        if not math.isfinite(wait_seconds) or wait_seconds <= 0:
            raise ValueError("wait_seconds must be finite and positive")
        if self._closed or self._cancelled():
            return None
        if self._thread is None:
            self.start()
        deadline = time.monotonic()+wait_seconds
        while not self._cancelled():
            if self._error is not None:
                raise self._error
            try:
                pcm = self._queue.get(timeout=.05)
                return None if self._cancelled() else pcm
            except queue.Empty:
                if self._finished.is_set():
                    return None
                # The idle deadline ends when speech
                # starts. An in-progress utterance has its own bounded duration.
                if time.monotonic() >= deadline and not self._capturing.is_set():
                    return None
        return None

    def close(self):
        with self._lifecycle:
            self._closed = True
            self._stop.set()
            self._speech_confirmed.clear()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1)
            if thread.is_alive() and self._stream is not None:
                try:
                    self._stream.abort()
                except Exception:
                    pass
                thread.join(timeout=1)
        if thread is None:
            _notify(self.on_level, 0.0, 0.0)
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._clear_echo()
