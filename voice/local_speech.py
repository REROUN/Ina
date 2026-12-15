"""Shared local Whisper recognition for wake phrases and active-turn checks.

Models are loaded only from the existing local model directory. Importing this
module opens no device, makes no network request, and reads no configuration.
Returned text is transient application data; this module never logs or saves it.
"""

import math
import os
from pathlib import Path
import re
import threading
from core.paths import ROOT


_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
_RECOGNIZERS = {}
_REGISTRY_LOCK = threading.Lock()


class LocalSpeechError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _result(reason, *, text="", accepted=False, probability=None, log_probability=None):
    return {"text": text, "accepted": accepted, "reason": reason,
            "no_speech_probability": probability, "log_probability": log_probability}


class LocalSpeechRecognizer:
    """One model, serialized loading/inference, and cancellable lock waits.

    Cancellation is checked before loading, between yielded segments, and after
    inference. An individual CTranslate2 inference cannot be forcibly interrupted.
    """

    def __init__(self, model_path, *, cpu_threads=2, max_no_speech_probability=0.5,
                 min_log_probability=-0.9):
        self.model_path = Path(model_path)
        self.cpu_threads = max(1, min(32, int(cpu_threads)))
        self.max_no_speech_probability = float(max_no_speech_probability)
        self.min_log_probability = float(min_log_probability)
        if (not math.isfinite(self.max_no_speech_probability)
                or not 0 <= self.max_no_speech_probability <= 1
                or not math.isfinite(self.min_log_probability)):
            raise ValueError("Invalid local speech confidence thresholds")
        self.ready = threading.Event()
        self._lock = threading.Lock()
        self._model = None

    def _acquire(self, cancelled):
        while not cancelled():
            if self._lock.acquire(timeout=0.05):
                if cancelled():
                    self._lock.release()
                    return False
                return True
        return False

    def _load_locked(self, cancelled):
        if cancelled():
            return False
        if self._model is None:
            if not all((self.model_path / name).is_file() for name in _MODEL_FILES):
                raise LocalSpeechError("model_missing")
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(
                    str(self.model_path), device="cpu", compute_type="int8",
                    cpu_threads=self.cpu_threads, num_workers=1, local_files_only=True,
                )
            except Exception:
                raise LocalSpeechError("model_load_error") from None
            self.ready.set()
        return not cancelled()

    def prepare(self, cancelled=None):
        """Optionally warm the model locally; return False when cancelled."""
        cancelled = cancelled or (lambda: False)
        if not self._acquire(cancelled):
            return False
        try:
            return self._load_locked(cancelled)
        finally:
            self._lock.release()

    def transcribe(self, pcm, sample_rate=24000, cancelled=None, *, hotwords=None, language="auto", beam_size=1):
        """Recognize mono little-endian PCM16 in its original language.

        Always returns text/accepted/reason/no_speech_probability/log_probability.
        Noise, unavailable models, malformed input, and cancellation fail closed.
        None/"auto" detects each utterance's language; wake/enrollment callers can
        explicitly use "ko". Language, hotwords, and bounded decoder beam size
        never persist between calls. Wider beams reuse the same CPU model.
        """
        cancelled = cancelled or (lambda: False)
        if cancelled():
            return _result("cancelled")
        if (sample_rate not in (16000, 24000) or not isinstance(pcm, bytes)
                or len(pcm) % 2 or len(pcm) > sample_rate * 2 * 60):
            return _result("invalid_audio")
        if not pcm:
            return _result("empty_audio")
        if hotwords is not None and (not isinstance(hotwords, str) or len(hotwords) > 3000):
            return _result("invalid_hotwords")
        if type(beam_size) is not int or not 1 <= beam_size <= 5:
            return _result("invalid_beam_size")
        if language is not None and not isinstance(language, str):
            return _result("invalid_language")
        if language in (None, "auto"):
            language = None
        else:
            if not re.fullmatch(r"[a-z]{2,3}", language):
                return _result("invalid_language")
            try:
                # Use the same allowlist as the installed Whisper tokenizer.
                from faster_whisper.tokenizer import _LANGUAGE_CODES
            except ImportError:
                return _result("model_load_error")
            if language not in _LANGUAGE_CODES:
                return _result("invalid_language")
        if not self._acquire(cancelled):
            return _result("cancelled")
        try:
            if not self._load_locked(cancelled):
                return _result("cancelled")
            import numpy as np
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            if sample_rate != 16000:
                positions = np.arange(len(samples) * 2 // 3, dtype=np.float64) * 1.5
                samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
            if not len(samples):
                return _result("empty_audio")
            if cancelled():
                return _result("cancelled")
            options = {
                "language": language, "task": "transcribe", "beam_size": beam_size, "temperature": 0,
                "condition_on_previous_text": False, "without_timestamps": True,
                "vad_filter": False,
            }
            if hotwords is not None:
                options["hotwords"] = hotwords
            segments, _ = self._model.transcribe(samples, **options)
            words, probabilities, log_probabilities = [], [], []
            for segment in segments:
                if cancelled():
                    return _result("cancelled")
                probability, log_probability = float(segment.no_speech_prob), float(segment.avg_logprob)
                if (not math.isfinite(probability) or not 0 <= probability <= 1
                        or not math.isfinite(log_probability) or not isinstance(segment.text, str)):
                    return _result("invalid_model_output")
                words.append(segment.text.strip())
                probabilities.append(probability)
                log_probabilities.append(log_probability)
            if cancelled():
                return _result("cancelled")
            text = " ".join(word for word in words if word)
            probability = max(probabilities) if probabilities else None
            log_probability = min(log_probabilities) if log_probabilities else None
            if not text:
                return _result("empty", probability=probability, log_probability=log_probability)
            accepted = (probability <= self.max_no_speech_probability
                        and log_probability >= self.min_log_probability)
            return _result("recognized" if accepted else "low_confidence", text=text,
                           accepted=accepted, probability=probability, log_probability=log_probability)
        except LocalSpeechError as error:
            return _result(error.reason)
        except Exception:
            return _result("recognition_error")
        finally:
            self._lock.release()


def get_local_recognizer(settings, root=None):
    """Share a recognizer between wake monitoring and active conversation."""
    return _registered_recognizer(settings, root, 'base')


def get_wake_confirmation_recognizer(settings, root=None):
    """An explicitly installed local model for candidate-only name checking."""
    size = settings.get('wake_confirmation_model', 'base')
    if size not in ('base', 'small'):
        raise ValueError('wake_confirmation_model must be base or small')
    return _registered_recognizer(settings, root, size)


def _registered_recognizer(settings, root, size):
    root = Path(root) if root is not None else ROOT
    model_path = (root / 'models' / ('faster-whisper-' + size)).resolve()
    threads = max(1, min(32, int(settings.get("wake_cpu_threads", 2))))
    probability = float(settings.get("local_speech_max_no_speech_probability", 0.5))
    log_probability = float(settings.get("local_speech_min_log_probability", -0.9))
    key = (os.path.normcase(str(model_path)), threads, probability, log_probability)
    with _REGISTRY_LOCK:
        if key not in _RECOGNIZERS:
            _RECOGNIZERS[key] = LocalSpeechRecognizer(
                model_path, cpu_threads=threads, max_no_speech_probability=probability,
                min_log_probability=log_probability,
            )
        return _RECOGNIZERS[key]
