"""Optional local CAM++ speaker filter, not authentication or replay protection.

Only the explicit enrollment command writes a profile. Raw speech and embeddings
are never logged or sent to a service. Importing this module starts nothing.
"""

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import unicodedata

import numpy as np


MODEL_URL = ('https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/'
             '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx')
MODEL_SHA256 = '53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b'
MODEL_RELATIVE = 'models/speaker-campplus.onnx'
PROFILE_RELATIVE = 'runtime/speaker-profile/profile.json'
SAMPLE_RATE = 16000
STYLE_NAMES = ('normal', 'deep', 'dark')
_instances = {}
_instances_lock = threading.Lock()


class SpeakerIdentityError(RuntimeError):
    def __init__(self, reason, retry_index=None, style=None):
        self.reason = reason
        self.retry_index = retry_index
        self.style = style
        super().__init__(reason)


def _check_cancelled(cancelled):
    if cancelled():
        raise SpeakerIdentityError('cancelled')


def _unit_vector(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not 32 <= vector.size <= 1024 or not np.all(np.isfinite(vector)):
        raise SpeakerIdentityError('invalid_embedding')
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length < 1e-8:
        raise SpeakerIdentityError('invalid_embedding')
    return vector / length


def _speech_samples(pcm, sample_rate, minimum_voiced, cancelled, quality=None):
    """VAD removes empty padding; identity comes from the learned model only."""
    _check_cancelled(cancelled)
    if (type(sample_rate) is not int or sample_rate not in (8000, 16000, 24000, 32000, 48000)
            or not isinstance(pcm, (bytes, bytearray, memoryview))
            or len(pcm) % 2 or not 0 < len(pcm) <= sample_rate * 40 * 2):
        raise SpeakerIdentityError('invalid_audio')
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    if quality is not None:
        quality['duration_seconds'] = round(samples.size / sample_rate, 3)
    if sample_rate != SAMPLE_RATE:
        count = round(samples.size * SAMPLE_RATE / sample_rate)
        positions = np.arange(count, dtype=np.float64) * sample_rate / SAMPLE_RATE
        samples = np.interp(positions, np.arange(samples.size), samples).astype(np.float32)
    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
    clipped_fraction = float(np.mean(np.abs(samples) >= .999)) if samples.size else 0.0
    if quality is not None:
        quality.update(rms=round(rms, 6), clipped_fraction=round(clipped_fraction, 4))
    if samples.size < round(SAMPLE_RATE * minimum_voiced):
        raise SpeakerIdentityError('speech_too_short')
    if clipped_fraction > .10:
        raise SpeakerIdentityError('audio_clipped')
    # Explain silent/very quiet recordings before VAD reports only "too short".
    if float(np.max(np.abs(samples))) < .002:
        raise SpeakerIdentityError('audio_too_quiet')
    import webrtcvad
    vad = webrtcvad.Vad(2)
    voiced = []
    quantized = np.rint(samples * 32767).astype('<i2').tobytes()
    for frame in range(samples.size // 320):
        if frame % 25 == 0:
            _check_cancelled(cancelled)
        segment = quantized[frame * 640:(frame + 1) * 640]
        if vad.is_speech(segment, SAMPLE_RATE):
            voiced.append(frame)
    if quality is not None:
        quality['voiced_seconds'] = round(len(voiced) * .02, 3)
    if len(voiced) * .02 < minimum_voiced:
        raise SpeakerIdentityError('speech_too_short')
    begin, end = max(0, voiced[0] - 5) * 320, min(samples.size, (voiced[-1] + 6) * 320)
    trimmed = np.ascontiguousarray(samples[begin:end], dtype=np.float32)
    if float(np.sqrt(np.mean(trimmed * trimmed))) < .002:
        raise SpeakerIdentityError('audio_too_quiet')
    return trimmed


def _normalized_wake_phrase(value):
    if not isinstance(value, str):
        return ''
    return ''.join(char for char in unicodedata.normalize('NFKC', value).casefold()
                   if char.isalnum())


def _enrollment_threshold(recordings, threshold, wake_recordings=None):
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise SpeakerIdentityError('invalid_enrollment') from None
    if (not isinstance(recordings, (list, tuple)) or not 3 <= len(recordings) <= 10
            or not math.isfinite(threshold) or not .30 <= threshold <= .95):
        raise SpeakerIdentityError('invalid_enrollment')
    if wake_recordings is not None and (not isinstance(wake_recordings, (list, tuple))
                                        or len(wake_recordings) != 5):
        raise SpeakerIdentityError('invalid_enrollment')
    return threshold


def _enrollment_consistency(vectors, threshold, *, leave_one_out=None):
    if leave_one_out is None:
        leave_one_out = len(vectors) >= 5
    try:
        centroid = _unit_vector(np.mean(vectors, axis=0))
        references = ([_unit_vector(np.mean(vectors[:index] + vectors[index + 1:], axis=0))
                       for index in range(len(vectors))] if leave_one_out else [centroid] * len(vectors))
        consistency = min(float(np.dot(vector, reference)) for vector, reference in zip(vectors, references))
    except SpeakerIdentityError:
        return None, {'accepted': False, 'reason': 'enrollment_inconsistent',
                      'consistency': -1.0, 'retry_index': None}
    required = max(.60, threshold)
    accepted = consistency >= required
    retry_index = None
    if not accepted:
        # Suggest just one replacement only when the other two agree and both
        # disagree with it. Otherwise identifying a particular clip is a guess.
        outliers = []
        for candidate in range(len(vectors)):
            others = [index for index in range(len(vectors)) if index != candidate]
            if (all(float(np.dot(vectors[a], vectors[b])) >= required
                    for offset, a in enumerate(others) for b in others[offset + 1:])
                    and all(float(np.dot(vectors[candidate], vectors[index])) < required for index in others)):
                outliers.append(candidate)
        if len(outliers) == 1:
            retry_index = outliers[0]
    return centroid, {'accepted': accepted,
                      'reason': 'ready' if accepted else 'enrollment_inconsistent',
                      'consistency': round(consistency, 4), 'retry_index': retry_index}


def _validate_wake_vectors(vectors, threshold):
    """One three-clip prototype, checked against two untouched held-out clips."""
    centroid, result = _enrollment_consistency(vectors[:3], threshold, leave_one_out=True)
    result['wake_consistency'] = result['consistency']
    if not result['accepted']:
        result.update(reason='wake_enrollment_inconsistent', stage='wake_training')
        return None, result
    scores = [float(np.dot(vector, centroid)) for vector in vectors[3:]]
    result['wake_validation'] = round(min(scores), 4)
    failed = [index for index, score in enumerate(scores) if score < max(.60, threshold)]
    if failed:
        result.update(accepted=False, reason='wake_enrollment_inconsistent', stage='wake_validation',
                      retry_index=3 + failed[0] if len(failed) == 1 else None)
        return None, result
    wake = {'embedding': centroid.tolist(), 'phrase': '이나',
            'training_samples': 3, 'validation_samples': 2}
    result.update(training_samples=3, validation_samples=2)
    return wake, result


def _speech_sample_count(profile):
    if 'speech_samples' in profile:
        count = profile['speech_samples']
    else:
        wake_count = 5 if 'wake' in profile else 0
        total = profile.get('samples', 3 + wake_count)
        if type(total) is not int:
            raise SpeakerIdentityError('profile_invalid')
        count = total - wake_count
    if 'styles' in profile:
        if type(count) is not int or count != 15:
            raise SpeakerIdentityError('profile_invalid')
        return count
    if type(count) is not int or not 3 <= count <= 10:
        raise SpeakerIdentityError('profile_invalid')
    return count


def _validated_wake(value, shape):
    if (not isinstance(value, dict) or value.get('phrase') != '이나'
            or type(value.get('training_samples')) is not int or value['training_samples'] != 3
            or type(value.get('validation_samples')) is not int or value['validation_samples'] != 2):
        raise SpeakerIdentityError('profile_invalid')
    vector = _unit_vector(value['embedding'])
    if vector.shape != shape:
        raise SpeakerIdentityError('profile_invalid')
    return vector


class SpeakerIdentity:
    def __init__(self, settings, root=None, *, extractor_factory=None):
        self.settings = dict(settings or {})
        self.root = Path(root or Path(__file__).resolve().parent).resolve()
        self.model_path = self.root / MODEL_RELATIVE
        self.profile_path = self.root / PROFILE_RELATIVE
        self.enabled = self.settings.get('speaker_verification', False) is True
        self._factory = extractor_factory
        self._extractor = None
        self._model_stamp = None
        self._profile_stamp = None
        self._profile = None
        self._lock = threading.RLock()

    def _validated_profile(self, profile):
        try:
            if (not isinstance(profile, dict) or profile.get('schema') != 1
                    or profile.get('model_sha256') != MODEL_SHA256):
                raise ValueError('wrong model profile')
            vector = _unit_vector(profile['embedding'])
            threshold = float(self.settings.get('speaker_threshold', profile.get('threshold', .60)))
            if not math.isfinite(threshold) or not .30 <= threshold <= .95:
                raise ValueError('invalid threshold')
            wake = None
            if 'wake' in profile:
                wake = _validated_wake(profile['wake'], vector.shape)
            styles = []
            if 'styles' in profile:
                values = profile['styles']
                if (wake is None or not isinstance(values, list) or len(values) != 2
                        or not all(isinstance(value, dict) for value in values)
                        or {value.get('name') for value in values} != {'deep', 'dark'}
                        or type(profile.get('samples')) is not int or profile['samples'] != 30
                        or type(profile.get('speech_samples')) is not int or profile['speech_samples'] != 15):
                    raise ValueError('invalid style profile')
                for value in values:
                    style_vector = _unit_vector(value['embedding'])
                    if style_vector.shape != vector.shape:
                        raise ValueError('wrong style profile dimension')
                    styles.append({'name': value['name'], 'embedding': style_vector,
                                   'wake': _validated_wake(value['wake'], vector.shape)})
        except (ValueError, TypeError, KeyError, SpeakerIdentityError):
            raise SpeakerIdentityError('profile_invalid') from None
        return {'embedding': vector, 'threshold': threshold, 'wake': wake, 'styles': styles}

    def _profile_snapshot(self):
        try:
            with self.profile_path.open('rb') as stream:
                data = stream.read(32 * 1024 + 1)
        except FileNotFoundError:
            raise SpeakerIdentityError('profile_missing') from None
        try:
            if len(data) > 32 * 1024:
                raise ValueError('oversized profile')
            raw = json.loads(data.decode('utf-8'))
            validated = self._validated_profile(raw)
        except (ValueError, TypeError):
            raise SpeakerIdentityError('profile_invalid') from None
        return raw, validated, hashlib.sha256(data).digest()

    def _load_profile(self):
        try:
            stat = self.profile_path.stat()
        except FileNotFoundError:
            self._profile = self._profile_stamp = None
            raise SpeakerIdentityError('profile_missing') from None
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._profile_stamp and self._profile is not None:
            return self._profile
        self._profile = self._profile_stamp = None
        _, self._profile, _ = self._profile_snapshot()
        self._profile_stamp = stamp
        return self._profile

    def _backend(self):
        try:
            stat = self.model_path.stat()
        except FileNotFoundError:
            raise SpeakerIdentityError('model_missing') from None
        stamp = (stat.st_mtime_ns, stat.st_size)
        if self._extractor is not None and stamp == self._model_stamp:
            return self._extractor
        self._extractor = self._model_stamp = None
        with self.model_path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != MODEL_SHA256:
                raise SpeakerIdentityError('model_mismatch')
        if self._factory is not None:
            extractor = self._factory(self.model_path)
        else:
            try:
                import sherpa_onnx
            except ImportError:
                raise SpeakerIdentityError('backend_missing') from None
            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(self.model_path), num_threads=2, debug=False, provider='cpu')
            if not config.validate():
                raise SpeakerIdentityError('model_invalid')
            extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self._extractor, self._model_stamp = extractor, stamp
        return extractor

    def _embedding(self, samples, cancelled):
        _check_cancelled(cancelled)
        extractor = self._backend()
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=samples)
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise SpeakerIdentityError('speech_too_short')
        vector = _unit_vector(extractor.compute(stream))
        _check_cancelled(cancelled)
        return vector

    def status(self):
        if not self.enabled:
            return {'enabled': False, 'ready': False, 'reason': 'disabled'}
        try:
            with self._lock:
                self._load_profile()
                if not self.model_path.is_file():
                    raise SpeakerIdentityError('model_missing')
                if self._factory is None and importlib.util.find_spec('sherpa_onnx') is None:
                    raise SpeakerIdentityError('backend_missing')
            return {'enabled': True, 'ready': True, 'reason': 'ready'}
        except SpeakerIdentityError as error:
            return {'enabled': True, 'ready': False, 'reason': error.reason}
        except (OSError, ValueError):
            return {'enabled': True, 'ready': False, 'reason': 'profile_invalid'}

    def verify(self, pcm, sample_rate=24000, cancelled=None, *, wake_phrase=None):
        cancelled = cancelled or (lambda: False)
        if cancelled():
            return {'accepted': False, 'reason': 'cancelled', 'score': None}
        if not self.enabled:
            return {'accepted': True, 'reason': 'disabled', 'score': None}
        try:
            while not self._lock.acquire(timeout=.1):
                _check_cancelled(cancelled)
            try:
                _check_cancelled(cancelled)
                profile = self._load_profile()
                minimum = float(self.settings.get('speaker_min_voiced_seconds', .45))
                if not math.isfinite(minimum) or not .30 <= minimum <= 3:
                    raise SpeakerIdentityError('invalid_settings')
                quality = {} if wake_phrase is not None else None
                samples = _speech_samples(pcm, sample_rate, minimum, cancelled, quality)
                vector = self._embedding(samples, cancelled)
                if vector.shape != profile['embedding'].shape:
                    raise SpeakerIdentityError('profile_invalid')
                use_wake = profile['wake'] is not None and _normalized_wake_phrase(wake_phrase) == '이나'
                references = [{'name': 'normal', 'embedding': profile['embedding'], 'wake': profile['wake']},
                              *profile['styles']]
                speech_scores = [float(np.clip(np.dot(vector, entry['embedding']), -1, 1)) for entry in references]
                wake_scores = ([float(np.clip(np.dot(vector, entry['wake']), -1, 1)) for entry in references]
                               if profile['wake'] is not None else None)
                scores = wake_scores if use_wake else speech_scores
                selected = max(range(len(scores)), key=scores.__getitem__)
                score = scores[selected]
                _check_cancelled(cancelled)
                accepted = score >= profile['threshold']
                result = {'accepted': accepted, 'reason': 'matched' if accepted else 'different_speaker',
                          'score': round(score, 4)}
                if wake_phrase is not None:
                    # Only explicitly enrolled styles within the selected
                    # family participate; no speech/wake cross-fallback.
                    result.update(reference='wake' if use_wake else 'speech',
                                  speech_score=round(max(speech_scores), 4),
                                  wake_score=round(max(wake_scores), 4) if wake_scores is not None else None,
                                  matched_style=references[selected]['name'],
                                  voiced_seconds=quality['voiced_seconds'],
                                  audio_seconds=quality['duration_seconds'])
                return result
            finally:
                self._lock.release()
        except SpeakerIdentityError as error:
            return {'accepted': False, 'reason': error.reason, 'score': None}
        except Exception:
            return {'accepted': False, 'reason': 'verification_error', 'score': None}

    def _enrollment_vector(self, pcm, sample_rate, cancelled, quality=None, *, kind='speech'):
        if kind not in ('speech', 'wake'):
            raise SpeakerIdentityError('invalid_enrollment')
        minimum_duration, maximum_duration = (.45, 4) if kind == 'wake' else (6, 10)
        if (type(sample_rate) is not int or sample_rate not in (8000, 16000, 24000, 32000, 48000)
                or not isinstance(pcm, (bytes, bytearray, memoryview))
                or not sample_rate * minimum_duration * 2 <= len(pcm) <= sample_rate * maximum_duration * 2):
            raise SpeakerIdentityError('invalid_enrollment')
        samples = _speech_samples(pcm, sample_rate, .45 if kind == 'wake' else 3.0, cancelled, quality)
        return self._embedding(samples, cancelled)

    def assess_sample(self, pcm, sample_rate=16000, cancelled=None, *, kind='speech'):
        """Check one enrollment clip and backend without reading/saving a profile.

        RMS is normalized full-clip amplitude; voiced_seconds counts 20ms VAD
        frames. Only scalar diagnostics leave this call, never audio/embeddings.
        """
        cancelled = cancelled or (lambda: False)
        quality = {'duration_seconds': None, 'voiced_seconds': None,
                   'rms': None, 'clipped_fraction': None}
        try:
            _check_cancelled(cancelled)
            while not self._lock.acquire(timeout=.1):
                _check_cancelled(cancelled)
            try:
                _check_cancelled(cancelled)
                self._enrollment_vector(pcm, sample_rate, cancelled, quality, kind=kind)
                _check_cancelled(cancelled)
                return {'accepted': True, 'reason': 'ready', **quality}
            finally:
                self._lock.release()
        except SpeakerIdentityError as error:
            return {'accepted': False, 'reason': error.reason, **quality}
        except Exception:
            return {'accepted': False, 'reason': 'assessment_error', **quality}

    def _collect_vectors(self, recordings, sample_rate, cancelled, *, kind, offset=0):
        vectors = []
        for index, pcm in enumerate(recordings):
            _check_cancelled(cancelled)
            try:
                vectors.append(self._enrollment_vector(pcm, sample_rate, cancelled, kind=kind))
            except SpeakerIdentityError as error:
                retry = (offset + index if error.reason in (
                    'invalid_audio', 'invalid_enrollment', 'speech_too_short',
                    'audio_too_quiet', 'audio_clipped') else None)
                raise SpeakerIdentityError(error.reason, retry) from None
        return vectors

    def _prepare_enrollment(self, recordings, wake_recordings, sample_rate, threshold, cancelled):
        vectors = self._collect_vectors(recordings, sample_rate, cancelled, kind='speech')
        centroid, result = _enrollment_consistency(vectors, threshold)
        if not result['accepted'] or wake_recordings is None:
            return centroid, None, result

        short_vectors = self._collect_vectors(wake_recordings, sample_rate, cancelled,
                                             kind='wake', offset=len(recordings))
        if any(vector.shape != centroid.shape for vector in short_vectors):
            raise SpeakerIdentityError('invalid_embedding')
        wake, wake_result = _validate_wake_vectors(short_vectors, threshold)
        consistency = result['consistency']
        result.update(wake_result, consistency=consistency)
        if result['retry_index'] is not None:
            result['retry_index'] += len(recordings)
        if result['accepted']:
            result['training_samples'] += len(recordings)
        return centroid, wake, result

    def _check_profile_snapshot(self, fingerprint):
        try:
            with self.profile_path.open('rb') as stream:
                data = stream.read(32 * 1024 + 1)
        except FileNotFoundError:
            raise SpeakerIdentityError('profile_changed') from None
        if len(data) > 32 * 1024 or hashlib.sha256(data).digest() != fingerprint:
            raise SpeakerIdentityError('profile_changed')

    def _save_profile(self, profile, cancelled, *, fingerprint=None):
        _check_cancelled(cancelled)
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=self.profile_path.parent,
                                             prefix='.enroll-', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(profile, stream, ensure_ascii=False, allow_nan=False)
            _check_cancelled(cancelled)
            if fingerprint is not None:
                self._check_profile_snapshot(fingerprint)
            _check_cancelled(cancelled)
            os.replace(temporary, self.profile_path)
            self._profile = self._profile_stamp = None
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def _prepare_wake_enrollment(self, recordings, sample_rate, cancelled):
        _check_cancelled(cancelled)
        if not isinstance(recordings, (list, tuple)) or len(recordings) != 5:
            raise SpeakerIdentityError('invalid_enrollment')
        raw, profile, fingerprint = self._profile_snapshot()
        if 'styles' in raw:
            raise SpeakerIdentityError('style_enrollment_required')
        _speech_sample_count(raw)
        vectors = self._collect_vectors(recordings, sample_rate, cancelled, kind='wake')
        if any(vector.shape != profile['embedding'].shape for vector in vectors):
            raise SpeakerIdentityError('invalid_embedding')
        wake, assessment = _validate_wake_vectors(vectors, profile['threshold'])
        _check_cancelled(cancelled)
        self._check_profile_snapshot(fingerprint)
        return raw, fingerprint, wake, assessment

    def assess_wake_enrollment(self, recordings, sample_rate=16000, cancelled=None):
        """Check five short calls against a fixed three-call prototype; no save."""
        cancelled = cancelled or (lambda: False)
        try:
            _check_cancelled(cancelled)
            while not self._lock.acquire(timeout=.1):
                _check_cancelled(cancelled)
            try:
                _, _, _, assessment = self._prepare_wake_enrollment(recordings, sample_rate, cancelled)
                return assessment
            finally:
                self._lock.release()
        except SpeakerIdentityError as error:
            return {'accepted': False, 'reason': error.reason,
                    'consistency': None, 'retry_index': error.retry_index}
        except Exception:
            return {'accepted': False, 'reason': 'assessment_error',
                    'consistency': None, 'retry_index': None}

    def enroll_wake(self, recordings, sample_rate=16000, cancelled=None):
        """Explicit short-call replacement, preserving the existing base profile."""
        cancelled = cancelled or (lambda: False)
        _check_cancelled(cancelled)
        while not self._lock.acquire(timeout=.1):
            _check_cancelled(cancelled)
        try:
            raw, fingerprint, wake, assessment = self._prepare_wake_enrollment(recordings, sample_rate, cancelled)
            if not assessment['accepted']:
                raise SpeakerIdentityError(assessment['reason'], assessment['retry_index'])
            speech_samples = _speech_sample_count(raw)
            updated = dict(raw, wake=wake, speech_samples=speech_samples, samples=speech_samples + 5,
                           wake_updated_at=datetime.now(timezone.utc).isoformat())
            self._save_profile(updated, cancelled, fingerprint=fingerprint)
            return {'enrolled': True, 'samples': speech_samples + 5, 'speech_samples': speech_samples,
                    **{key: assessment[key] for key in ('wake_consistency', 'wake_validation',
                                                       'training_samples', 'validation_samples')}}
        finally:
            self._lock.release()

    def assess_enrollment(self, recordings, sample_rate=16000, threshold=.60, cancelled=None,
                          *, wake_recordings=None):
        """Check consistency without persistence; retry_index is zero-based.

        A missing retry_index means no single recording can be singled out
        reliably. With wake_recordings, the index addresses long clips followed
        by five short clips. No profile is read or saved by this method.
        """
        cancelled = cancelled or (lambda: False)
        try:
            _check_cancelled(cancelled)
            threshold = _enrollment_threshold(recordings, threshold, wake_recordings)
            while not self._lock.acquire(timeout=.1):
                _check_cancelled(cancelled)
            try:
                _, _, result = self._prepare_enrollment(recordings, wake_recordings, sample_rate, threshold, cancelled)
                _check_cancelled(cancelled)
                return result
            finally:
                self._lock.release()
        except SpeakerIdentityError as error:
            return {'accepted': False, 'reason': error.reason,
                    'consistency': None, 'retry_index': error.retry_index}
        except Exception:
            return {'accepted': False, 'reason': 'assessment_error',
                    'consistency': None, 'retry_index': None}

    def enroll(self, recordings, sample_rate=16000, threshold=.60, cancelled=None, *, wake_recordings=None):
        """Explicit caller-only enrollment. Never called automatically by verify."""
        cancelled = cancelled or (lambda: False)
        _check_cancelled(cancelled)
        threshold = _enrollment_threshold(recordings, threshold, wake_recordings)
        while not self._lock.acquire(timeout=.1):
            _check_cancelled(cancelled)
        try:
            centroid, wake, assessment = self._prepare_enrollment(
                recordings, wake_recordings, sample_rate, threshold, cancelled)
            consistency = assessment['consistency']
            if not assessment['accepted']:
                raise SpeakerIdentityError(assessment['reason'], assessment['retry_index'])
            total = len(recordings) + (len(wake_recordings) if wake_recordings is not None else 0)
            profile = {
                'schema': 1, 'model_sha256': MODEL_SHA256, 'embedding': centroid.tolist(),
                'threshold': float(threshold), 'samples': total,
                'created_at': datetime.now(timezone.utc).isoformat(),
            }
            if wake is not None:
                profile['wake'] = wake
                profile['speech_samples'] = len(recordings)
            self._save_profile(profile, cancelled)
        finally:
            self._lock.release()
        return {'enrolled': True, 'samples': total, 'consistency': round(consistency, 4),
                **{key: assessment[key] for key in ('wake_consistency', 'wake_validation',
                                                   'training_samples', 'validation_samples') if key in assessment}}

    def _prepare_multistyle_enrollment(self, recordings, sample_rate, threshold, cancelled):
        if not isinstance(recordings, (list, tuple)) or len(recordings) != 30:
            raise SpeakerIdentityError('invalid_enrollment')
        threshold = _enrollment_threshold(recordings[:5], threshold, recordings[5:10])
        prototypes, summaries = [], []
        for group, name in enumerate(STYLE_NAMES):
            offset = group * 10
            try:
                _check_cancelled(cancelled)
                centroid, wake, assessment = self._prepare_enrollment(
                    recordings[offset:offset + 5], recordings[offset + 5:offset + 10],
                    sample_rate, threshold, cancelled)
            except SpeakerIdentityError as error:
                retry = None if error.retry_index is None else offset + error.retry_index
                raise SpeakerIdentityError(error.reason, retry, name) from None
            if not assessment['accepted']:
                assessment['style'] = name
                if assessment['retry_index'] is not None:
                    assessment['retry_index'] += offset
                return None, assessment
            if prototypes and centroid.shape != np.asarray(prototypes[0]['embedding']).shape:
                raise SpeakerIdentityError('invalid_embedding', style=name)
            prototypes.append({'name': name, 'embedding': centroid.tolist(), 'wake': wake})
            summaries.append({'name': name, **{key: assessment[key]
                              for key in ('consistency', 'wake_consistency', 'wake_validation')}})
        _check_cancelled(cancelled)
        profile = {'schema': 1, 'model_sha256': MODEL_SHA256,
                   'embedding': prototypes[0]['embedding'], 'wake': prototypes[0]['wake'],
                   'styles': prototypes[1:], 'threshold': threshold,
                   'samples': 30, 'speech_samples': 15,
                   'created_at': datetime.now(timezone.utc).isoformat()}
        assessment = {'accepted': True, 'reason': 'ready', 'retry_index': None, 'style': None,
                      'consistency': min(summary['consistency'] for summary in summaries),
                      'wake_consistency': min(summary['wake_consistency'] for summary in summaries),
                      'wake_validation': min(summary['wake_validation'] for summary in summaries),
                      'styles': summaries, 'training_samples': 24, 'validation_samples': 6}
        return profile, assessment

    def assess_multistyle_enrollment(self, recordings, sample_rate=16000, threshold=.60, cancelled=None):
        """Validate normal/deep/dark groups independently; no cross-style gate."""
        cancelled = cancelled or (lambda: False)
        try:
            _check_cancelled(cancelled)
            while not self._lock.acquire(timeout=.1):
                _check_cancelled(cancelled)
            try:
                _, assessment = self._prepare_multistyle_enrollment(recordings, sample_rate, threshold, cancelled)
                _check_cancelled(cancelled)
                return assessment
            finally:
                self._lock.release()
        except SpeakerIdentityError as error:
            return {'accepted': False, 'reason': error.reason, 'consistency': None,
                    'retry_index': error.retry_index, 'style': error.style}
        except Exception:
            return {'accepted': False, 'reason': 'assessment_error', 'consistency': None,
                    'retry_index': None, 'style': None}

    def enroll_multistyle(self, recordings, sample_rate=16000, threshold=.60, cancelled=None):
        """Explicit full replacement only after all thirty clips pass validation."""
        cancelled = cancelled or (lambda: False)
        _check_cancelled(cancelled)
        while not self._lock.acquire(timeout=.1):
            _check_cancelled(cancelled)
        try:
            profile, assessment = self._prepare_multistyle_enrollment(recordings, sample_rate, threshold, cancelled)
            if not assessment['accepted']:
                raise SpeakerIdentityError(assessment['reason'], assessment['retry_index'], assessment['style'])
            self._save_profile(profile, cancelled)
            return {'enrolled': True, 'samples': 30,
                    **{key: assessment[key] for key in ('consistency', 'wake_consistency', 'wake_validation',
                                                       'styles', 'training_samples', 'validation_samples')}}
        finally:
            self._lock.release()


def get_speaker_verifier(settings, root=None):
    root = str(Path(root or Path(__file__).resolve().parent).resolve())
    keys = ('speaker_verification', 'speaker_threshold', 'speaker_min_voiced_seconds')
    fingerprint = json.dumps({key: settings.get(key) for key in keys}, sort_keys=True)
    with _instances_lock:
        key = (root, fingerprint)
        if key not in _instances:
            if len(_instances) >= 8:
                _instances.pop(next(iter(_instances)))
            _instances[key] = SpeakerIdentity(settings, root)
        return _instances[key]
