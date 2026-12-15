"""Bounded, CPU-only AEC3 playback-reference adapter; never opens audio devices.

The output thread queues PCM immediately before each speaker write. The capture
thread consumes exactly 20 ms of reference per 20 ms microphone frame, including
zero-filled gaps. AEC3 handles acoustic/output-buffer delay internally. No audio
is stored on disk or sent anywhere. The DSP object and queue share one lock.
"""

from collections import deque
import math
import threading
import time

import numpy as np

from voice.echo_guard import EchoFrame, resample_pcm16


RATE = 16000
FRAME_SAMPLES = 320


def _duration(settings, name, default, minimum, maximum):
    value = float(settings.get(name, default))
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{name} is outside its supported range')
    return value


class WebRTCEchoGuard:
    def __init__(self, settings=None, clock=None):
        from pywebrtc_audio import AudioProcessor
        settings = settings or {}
        self.clock = clock or time.monotonic
        self.reference_seconds = _duration(settings, 'echo_reference_seconds', .8, .3, 1.2)
        self.tail_seconds = _duration(settings, 'echo_tail_seconds', .45, .1, 1.2)
        self.minimum_rms = _duration(settings, 'speech_minimum_rms', .004, .001, .05)
        self.overlap_rms = _duration(settings, 'barge_in_minimum_rms', .009, self.minimum_rms, .08)
        self.startup_seconds = _duration(settings, 'webrtc_echo_startup_seconds', .3, 0, 1)
        delay = settings.get('webrtc_echo_stream_delay_ms', 0)
        if type(delay) is not int or not 0 <= delay <= 500:
            raise ValueError('webrtc_echo_stream_delay_ms must be an integer from 0 to 500')
        self._processor = AudioProcessor(sample_rate=RATE, num_channels=1,
                                         echo_cancellation=True, noise_suppression=True,
                                         auto_gain_control=False, stream_delay_ms=delay)
        self.max_samples = round(self.reference_seconds * RATE)
        self._lock = threading.RLock()
        self._render = deque()
        self._samples = 0
        self._output_active = False
        self._seen_reference = False
        self._audible_reference = False
        self._last_feed = self._stopped_at = -math.inf
        self._startup_samples = 0
        self._noise_floor = .0015
        self._overflow_count = 0
        self._underflow_count = 0
        self._last_probability = 0.0

    @property
    def buffered_samples(self):
        with self._lock:
            return self._samples

    def diagnostics(self):
        """Scalar-only optional diagnostics; never audio or transcript data."""
        with self._lock:
            return {'buffered_samples': self._samples, 'reference_overflows': self._overflow_count,
                    'reference_underflows': self._underflow_count,
                    'startup_samples_remaining': self._startup_samples,
                    'speech_probability': round(self._last_probability, 4)}

    def set_output_active(self, active):
        with self._lock:
            active = bool(active)
            if active and not self._output_active:
                self._startup_samples = round(self.startup_seconds * RATE)
                self._seen_reference = False
                self._audible_reference = False
            if self._output_active and not active:
                self._stopped_at = self.clock()
            self._output_active = active

    def _take_render(self, count):
        output = np.zeros(count, dtype=np.int16)
        copied = 0
        while self._render and copied < count:
            data = self._render.popleft()
            take = min(count - copied, len(data))
            output[copied:copied+take] = data[:take]
            copied += take
            self._samples -= take
            if take < len(data):
                self._render.appendleft(data[take:])
        if copied < count and self._output_active:
            self._underflow_count += 1
        return output

    def feed_output(self, pcm, sample_rate=24000):
        if not pcm:
            return
        if not isinstance(pcm, (bytes, bytearray)) or len(pcm) % 2:
            raise ValueError('Incomplete output PCM16 sample')
        if sample_rate not in (8000, 16000, 24000, 32000, 48000):
            raise ValueError('Unsupported output sample rate')
        too_large = len(pcm) > round(sample_rate * self.reference_seconds) * 2
        pcm = pcm[-round(sample_rate * self.reference_seconds) * 2:]
        samples = np.frombuffer(resample_pcm16(pcm, sample_rate, RATE), dtype='<i2').copy()
        with self._lock:
            self._render.append(samples)
            self._samples += len(samples)
            self._last_feed = self.clock()
            self._seen_reference = True
            self._audible_reference |= bool(np.any(np.abs(samples.astype(np.int32)) >= 32))
            if too_large or self._samples > self.max_samples:
                if self._samples > self.max_samples:
                    self._take_render(self._samples-self.max_samples)
                # Reference discontinuity invalidates convergence, not memory
                # bounds. Reset under the same lock as DSP processing.
                self._processor.reset()
                self._startup_samples = round(self.startup_seconds * RATE)
                self._overflow_count += 1

    def clear(self):
        with self._lock:
            self._render.clear()
            self._samples = 0
            self._output_active = self._seen_reference = self._audible_reference = False
            self._last_feed = self._stopped_at = -math.inf
            self._startup_samples = 0
            self._processor.reset()

    def process(self, pcm):
        if not isinstance(pcm, (bytes, bytearray)) or len(pcm) != FRAME_SAMPLES * 2:
            raise ValueError('WebRTCEchoGuard requires a 20 ms 16 kHz PCM16 frame')
        near = np.frombuffer(pcm, dtype='<i2').copy()
        raw_rms = float(np.sqrt(np.mean(near.astype(np.float32)**2)) / 32768)
        now = self.clock()
        with self._lock:
            playback = (self._output_active or
                        now-max(self._last_feed, self._stopped_at) < self.tail_seconds)
            if not playback and self._samples:
                self._render.clear()
                self._samples = 0
            far = self._take_render(FRAME_SAMPLES)
            clean = self._processor.process(near, far)
            if (not isinstance(clean, np.ndarray) or clean.dtype != np.int16
                    or clean.shape != near.shape):
                raise ValueError('Invalid AEC output')
            probability = float(self._processor.speech_probability)
            self._last_probability = probability if math.isfinite(probability) else 0.0
            residual_rms = float(np.sqrt(np.mean(clean.astype(np.float32)**2)) / 32768)
            if not playback:
                # Keep quiet local replies unchanged outside speaker output.
                # Zero-render processing above advances the DSP's own timeline.
                if raw_rms < max(.006, self._noise_floor*2):
                    self._noise_floor = .98*self._noise_floor + .02*raw_rms
                allowed = raw_rms >= max(self.minimum_rms, self._noise_floor*2.5)
                return EchoFrame(bytes(pcm), raw_rms, raw_rms, allowed, False)
            startup = self._startup_samples > 0 and self._audible_reference
            if self._seen_reference:
                self._startup_samples = max(0, self._startup_samples-FRAME_SAMPLES)
            threshold = max(self.overlap_rms if self._output_active else self.minimum_rms,
                            self._noise_floor*(3.5 if self._output_active else 2.5))
            allowed = (self._seen_reference and not startup and residual_rms >= threshold)
            return EchoFrame(clean.astype('<i2', copy=False).tobytes() if allowed else bytes(640),
                             raw_rms, residual_rms, bool(allowed), True)
