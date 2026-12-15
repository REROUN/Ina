"""Bounded local playback-reference suppression, not a hardware AEC substitute."""

from collections import deque
from dataclasses import dataclass
import math
import threading
import time

import numpy as np


RATE = 16000


def resample_pcm16(pcm, source_rate=16000, target_rate=24000):
    """Resample mono PCM16 in memory; intended for speech and echo references."""
    if source_rate not in (8000, 16000, 24000, 32000, 48000) or target_rate not in (16000, 24000):
        raise ValueError("Unsupported PCM sample rate")
    if len(pcm) % 2:
        raise ValueError("Incomplete PCM16 sample")
    if not pcm or source_rate == target_rate:
        return bytes(pcm)
    samples = np.frombuffer(pcm, dtype="<i2")
    count = round(len(samples) * target_rate / source_rate)
    positions = np.arange(count, dtype=np.float64) * source_rate / target_rate
    return np.rint(np.interp(positions, np.arange(len(samples)), samples)).astype("<i2").tobytes()


@dataclass(frozen=True)
class EchoFrame:
    pcm: bytes
    raw_rms: float
    residual_rms: float
    allow_speech: bool
    playback: bool
    correlation: float = 0.0


class EchoGuard:
    """Align recent output against the mic and remove correlated linear echo.

    Playback references must be supplied just before writing each output block.
    Correlated echo is fitted with a few delayed taps; independent speech remains
    in the residual. Unreferenced active output is conservatively gated. Room
    reverberation, nonlinear speakers and very quiet overlap remain limitations.
    """

    def __init__(self, settings=None, clock=None):
        settings = settings or {}
        self.clock = clock or time.monotonic
        self.reference_seconds = min(1.2, max(.3, float(settings.get("echo_reference_seconds", .8))))
        self.tail_seconds = min(.8, max(.1, float(settings.get("echo_tail_seconds", .35))))
        self.minimum_rms = min(.05, max(.001, float(settings.get("speech_minimum_rms", .004))))
        self.overlap_rms = min(.08, max(self.minimum_rms, float(settings.get("barge_in_minimum_rms", .009))))
        self.max_samples = round(self.reference_seconds * RATE)
        self._references = deque()
        self._samples = 0
        self._last_feed = -math.inf
        self._output_active = False
        self._stopped_at = -math.inf
        self._noise_floor = .0015
        self._echo_residual_floor = .001
        self._lock = threading.Lock()

    @property
    def buffered_samples(self):
        with self._lock:
            return self._samples

    def set_output_active(self, active):
        with self._lock:
            if self._output_active and not active:
                self._stopped_at = self.clock()
            self._output_active = bool(active)

    def feed_output(self, pcm, sample_rate=24000):
        if not pcm:
            return
        if len(pcm) % 2:
            raise ValueError("Incomplete output PCM16 sample")
        # The caller normally supplies 20 ms. Even a mistaken large chunk cannot
        # retain more than the bounded recent reference window.
        if sample_rate not in (8000, 16000, 24000, 32000, 48000):
            raise ValueError("Unsupported output sample rate")
        pcm = bytes(pcm[-round(sample_rate * self.reference_seconds) * 2:])
        converted = resample_pcm16(pcm, sample_rate, RATE)
        samples = np.frombuffer(converted, dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            now = self.clock()
            self._references.append((now, samples))
            self._samples += len(samples)
            self._last_feed = now
            while self._references and self._samples > self.max_samples:
                stamp, first = self._references[0]
                excess = self._samples - self.max_samples
                if excess >= len(first):
                    self._references.popleft()
                    self._samples -= len(first)
                else:
                    self._references[0] = (stamp, first[excess:].copy())
                    self._samples -= excess

    def clear(self):
        with self._lock:
            self._references.clear()
            self._samples = 0
            self._output_active = False
            self._last_feed = self._stopped_at = -math.inf

    def process(self, pcm):
        if len(pcm) != 640:
            raise ValueError("EchoGuard requires a 20 ms 16 kHz PCM16 frame")
        mic = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        raw_rms = float(np.sqrt(np.mean(mic * mic)))
        now = self.clock()
        with self._lock:
            while self._references and now - self._references[0][0] > self.reference_seconds + self.tail_seconds:
                _, old = self._references.popleft()
                self._samples -= len(old)
            playback = self._output_active or now - max(self._last_feed, self._stopped_at) < self.tail_seconds
            references = tuple(item[1] for item in self._references) if playback else ()
            active = self._output_active
        minimum = max(self.minimum_rms, self._noise_floor * 2.5)
        if not playback:
            if raw_rms < max(.006, self._noise_floor*2):
                self._noise_floor = .98*self._noise_floor + .02*raw_rms
            return EchoFrame(bytes(pcm), raw_rms, raw_rms, raw_rms >= minimum, False)
        if not references:
            # A cached cue with no reference cannot safely support overlap.
            return EchoFrame(bytes(640) if active else bytes(pcm), raw_rms,
                             0.0 if active else raw_rms, not active and raw_rms >= minimum, playback)
        history = np.concatenate(references)
        if len(history) < len(mic):
            return EchoFrame(bytes(640), raw_rms, 0.0, False, True)
        centered = mic - mic.mean()
        mic_energy = float(np.dot(centered, centered))
        if mic_energy < 1e-10:
            return EchoFrame(bytes(640), raw_rms, 0.0, False, True)
        n = len(mic)
        sums = np.concatenate(([0.0], np.cumsum(history, dtype=np.float64)))
        energies = np.concatenate(([0.0], np.cumsum(history*history, dtype=np.float64)))
        window_energy = np.maximum(energies[n:]-energies[:-n] - (sums[n:]-sums[:-n])**2/n, 0)
        if float(window_energy.max()) < 1e-8:
            # Explicit reference silence is different from an unknown speaker cue.
            return EchoFrame(bytes(pcm), raw_rms, raw_rms, raw_rms >= minimum, True)
        cross = np.correlate(history, centered, mode="valid")
        correlation = np.abs(cross) / np.sqrt(np.maximum(window_energy*mic_energy, 1e-12))
        start = int(np.argmax(correlation))
        peak = min(1.0, float(correlation[start]))
        residual = centered
        if peak >= .36:
            # Adjacent taps account for fractional delay/tone shaping; longer taps
            # model a few room reflections without fitting away unrelated speech.
            columns = []
            for shift in (0, -1, 1, -2, 2, -80, -160, -320, -640):
                begin = start + shift
                if 0 <= begin and begin+n <= len(history):
                    vector = history[begin:begin+n]
                    columns.append(vector-vector.mean())
            matrix = np.column_stack(columns)
            coefficients = np.linalg.lstsq(matrix, centered, rcond=.015)[0]
            residual = centered - matrix @ coefficients
        residual_rms = float(np.sqrt(np.mean(residual*residual)))
        ratio = residual_rms / max(raw_rms, 1e-8)
        if active and peak >= .8 and ratio < .22:
            self._echo_residual_floor = .9*self._echo_residual_floor + .1*residual_rms
        # After playback stops, preserve quiet short replies while still rejecting
        # correlated echo in the tail. The stricter overlap floor is for live output.
        threshold = max(self.overlap_rms if active else self.minimum_rms,
                        self._noise_floor*(3.5 if active else 2.5),
                        self._echo_residual_floor*2.2)
        allowed = residual_rms >= threshold and (peak < .36 or ratio >= (.34 if active else .06))
        cleaned = np.rint(np.clip(residual, -1, 32767/32768)*32768).astype("<i2").tobytes() if allowed else bytes(640)
        return EchoFrame(cleaned, raw_rms, residual_rms, allowed, True, peak)
