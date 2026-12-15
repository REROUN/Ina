"""Optional local face filter for the voice wake, not authentication.

A photo or video of the enrolled person can pass; this only keeps other people
and unattended audio from waking Ina. The camera is opened for one short check
and released. Frames stay in memory, are never written, logged or sent to a
service; only the explicit enrollment command writes a profile of feature
vectors. Importing this module opens nothing.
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
import time

import numpy as np


# OpenCV Zoo models (YuNet: MIT, SFace: Apache-2.0). The hashes are the Git LFS
# object ids published in that repository; a different file is never loaded.
_ZOO = 'https://github.com/opencv/opencv_zoo/raw/main/models/'
DETECTOR_URL = _ZOO + 'face_detection_yunet/face_detection_yunet_2023mar.onnx'
DETECTOR_SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
DETECTOR_RELATIVE = 'models/face-detection-yunet.onnx'
RECOGNIZER_URL = _ZOO + 'face_recognition_sface/face_recognition_sface_2021dec.onnx'
RECOGNIZER_SHA256 = '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'
RECOGNIZER_RELATIVE = 'models/face-recognition-sface.onnx'
MODELS = ((DETECTOR_RELATIVE, DETECTOR_URL, DETECTOR_SHA256, 2 * 1024 * 1024),
          (RECOGNIZER_RELATIVE, RECOGNIZER_URL, RECOGNIZER_SHA256, 64 * 1024 * 1024))
PROFILE_RELATIVE = 'runtime/face-profile/profile.json'
VECTOR_SIZE = 128
DEFAULT_THRESHOLD = 0.42      # cosine; OpenCV's own SFace operating point is 0.363
MIN_FACE_PIXELS = 70          # a face narrower than this is too far away to compare
MIN_DETECTION_SCORE = 0.8
MAX_SAMPLES = 20
_SETUP_REASONS = frozenset({'backend_missing', 'model_missing', 'model_mismatch', 'model_invalid',
                            'profile_missing', 'profile_invalid'})
_instances = {}
_instances_lock = threading.Lock()


class FaceIdentityError(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def needs_setup(reason):
    return reason in _SETUP_REASONS


def _unit_vector(value):
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (VECTOR_SIZE,) or not np.all(np.isfinite(vector)):
        raise FaceIdentityError('embedding_invalid')
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-6:
        raise FaceIdentityError('embedding_invalid')
    return vector / norm


def _threshold(value):
    value = float(value)
    if not math.isfinite(value) or not 0.2 <= value <= 0.9:
        raise FaceIdentityError('threshold_invalid')
    return value


def _file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class _OpenCVBackend:
    """YuNet detection and SFace features through OpenCV's bundled DNN."""

    def __init__(self, detector_path, recognizer_path):
        import cv2
        self.cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(str(detector_path), '', (640, 480),
                                                  MIN_DETECTION_SCORE, 0.3, 20)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), '')

    def faces(self, frame):
        """Return [(width_pixels, unit_vector)] for every usable face, largest first."""
        height, width = frame.shape[:2]
        if width > 640:
            frame = self.cv2.resize(frame, (640, max(1, round(height * 640 / width))))
            height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, found = self.detector.detect(frame)
        result = []
        for row in (found if found is not None else []):
            if float(row[2]) < MIN_FACE_PIXELS or float(row[14]) < MIN_DETECTION_SCORE:
                continue
            aligned = self.recognizer.alignCrop(frame, row)
            result.append((float(row[2]), _unit_vector(self.recognizer.feature(aligned))))
        return sorted(result, key=lambda item: -item[0])


class _Camera:
    def __init__(self, index):
        import cv2
        self._capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
        if not self._capture.isOpened():
            self._capture.release()
            raise FaceIdentityError('camera_unavailable')
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        success, frame = self._capture.read()
        return frame if success and frame is not None else None

    def close(self):
        self._capture.release()


class FaceCheck:
    """One camera check running beside the wake confirmation."""

    def __init__(self, target):
        self._abandoned = threading.Event()
        self._outcome = None
        self._thread = threading.Thread(target=self._run, args=(target,), name='ina-face-check', daemon=True)
        self._thread.start()

    def _run(self, target):
        try:
            self._outcome = target(self._abandoned.is_set)
        except Exception:
            self._outcome = {'accepted': False, 'reason': 'error', 'score': None, 'frames': 0}

    def cancel(self):
        self._abandoned.set()

    def result(self, timeout=None):
        self._thread.join(timeout)
        if self._thread.is_alive():
            self._abandoned.set()
            return {'accepted': False, 'reason': 'timeout', 'score': None, 'frames': 0}
        return self._outcome


class FaceIdentity:
    def __init__(self, settings, root=None, *, backend_factory=None, camera_factory=None):
        self.settings = dict(settings or {})
        self.root = Path(root or Path(__file__).resolve().parent).resolve()
        self.profile_path = self.root / PROFILE_RELATIVE
        self._backend_factory = backend_factory
        self._camera_factory = camera_factory or _Camera
        self._backend_instance = None
        self._models_checked = False
        self._profile_cache = None
        self._lock = threading.RLock()
        self._camera_lock = threading.Lock()

    @property
    def enabled(self):
        return self.settings.get('face_verification', False) is True

    @property
    def fallback(self):
        """True when a matching voice is enough and the face only stands in for it."""
        return self.settings.get('face_mode', 'required') == 'fallback'

    # ----- models and profile -------------------------------------------
    def _check_models(self):
        if self._backend_factory is not None or self._models_checked:
            return
        if importlib.util.find_spec('cv2') is None:
            raise FaceIdentityError('backend_missing')
        for relative, _, digest, _ in MODELS:
            path = self.root / relative
            if not path.is_file():
                raise FaceIdentityError('model_missing')
            if _file_sha256(path) != digest:
                raise FaceIdentityError('model_mismatch')
        self._models_checked = True

    def _backend(self):
        with self._lock:
            if self._backend_instance is None:
                self._check_models()
                try:
                    factory = self._backend_factory or _OpenCVBackend
                    self._backend_instance = factory(self.root / DETECTOR_RELATIVE,
                                                     self.root / RECOGNIZER_RELATIVE)
                except FaceIdentityError:
                    raise
                except Exception:
                    raise FaceIdentityError('model_invalid') from None
            return self._backend_instance

    def _load_profile(self):
        try:
            stat = self.profile_path.stat()
        except OSError:
            raise FaceIdentityError('profile_missing') from None
        key = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if self._profile_cache is not None and self._profile_cache[0] == key:
                return self._profile_cache[1]
        try:
            if stat.st_size > 1024 * 1024:
                raise ValueError('profile too large')
            data = json.loads(self.profile_path.read_text(encoding='utf-8'))
            if data.get('schema') != 1 or data.get('model_sha256') != RECOGNIZER_SHA256:
                raise ValueError('profile for another model')
            vectors = data['embeddings']
            if not isinstance(vectors, list) or not 3 <= len(vectors) <= MAX_SAMPLES:
                raise ValueError('sample count')
            profile = {'vectors': np.stack([_unit_vector(vector) for vector in vectors]),
                       'threshold': _threshold(data['threshold'])}
        except (ValueError, KeyError, TypeError, AttributeError, FaceIdentityError):
            raise FaceIdentityError('profile_invalid') from None
        with self._lock:
            self._profile_cache = (key, profile)
        return profile

    def status(self):
        if not self.enabled:
            return {'enabled': False, 'ready': False, 'reason': 'disabled'}
        try:
            self._check_models()
            self._load_profile()
        except FaceIdentityError as error:
            return {'enabled': True, 'ready': False, 'reason': error.reason}
        return {'enabled': True, 'ready': True, 'reason': 'ready'}

    # ----- comparison ----------------------------------------------------
    def _accept_threshold(self, profile):
        configured = self.settings.get('face_threshold')
        return profile['threshold'] if configured is None else _threshold(configured)

    @staticmethod
    def _score(profile, vector):
        # Best agreement with any enrolled view (front, slightly turned, glasses).
        return float(np.max(profile['vectors'] @ vector))

    def verify(self, cancelled=None):
        """Look for the enrolled face for a short time. Fails closed when enabled."""
        cancelled = cancelled or (lambda: False)
        outcome = {'accepted': False, 'reason': 'disabled', 'score': None, 'frames': 0}
        if not self.enabled:
            return {**outcome, 'accepted': True}
        try:
            backend = self._backend()
            profile = self._load_profile()
            threshold = self._accept_threshold(profile)
        except FaceIdentityError as error:
            return {**outcome, 'reason': error.reason}
        seconds = min(10.0, max(0.5, float(self.settings.get('face_check_seconds', 3.0))))
        needed = min(5, max(1, int(self.settings.get('face_match_frames', 2))))
        index = int(self.settings.get('camera_index', 0))
        if not self._camera_lock.acquire(timeout=seconds):
            return {**outcome, 'reason': 'camera_unavailable'}
        camera = None
        try:
            try:
                camera = self._camera_factory(index)
            except FaceIdentityError as error:
                return {**outcome, 'reason': error.reason}
            except Exception:
                return {**outcome, 'reason': 'camera_unavailable'}
            deadline = time.monotonic() + seconds
            frames = matches = failures = 0
            best = None
            seen_face = False
            while time.monotonic() < deadline:
                if cancelled():
                    return {**outcome, 'reason': 'cancelled', 'frames': frames}
                frame = camera.read()
                if frame is None:
                    failures += 1
                    if failures >= 10:
                        return {**outcome, 'reason': 'camera_unavailable', 'frames': frames}
                    time.sleep(0.03)
                    continue
                frames += 1
                faces = backend.faces(frame)
                seen_face = seen_face or bool(faces)
                # Another person may also be in view; the owner being visible is enough.
                score = max((self._score(profile, vector) for _, vector in faces), default=None)
                if score is not None:
                    best = score if best is None else max(best, score)
                    matches = matches + 1 if score >= threshold else 0
                    if matches >= needed:
                        return {'accepted': True, 'reason': 'matched', 'score': round(best, 3), 'frames': frames}
                else:
                    matches = 0
            return {**outcome, 'reason': 'face_rejected' if seen_face else 'no_face',
                    'score': None if best is None else round(best, 3), 'frames': frames}
        except FaceIdentityError as error:
            return {**outcome, 'reason': error.reason}
        finally:
            if camera is not None:
                try:
                    camera.close()
                except Exception:
                    pass
            self._camera_lock.release()

    def start_check(self, cancelled=None):
        cancelled = cancelled or (lambda: False)
        return FaceCheck(lambda abandoned: self.verify(lambda: cancelled() or abandoned()))

    # ----- enrollment ----------------------------------------------------
    def sample(self, frame):
        """Feature vector of the single clear face in a frame, for enrollment."""
        faces = self._backend().faces(frame)
        if not faces:
            raise FaceIdentityError('no_face')
        if len(faces) > 1:
            raise FaceIdentityError('multiple_faces')
        return faces[0][1]

    def enroll(self, vectors, threshold=DEFAULT_THRESHOLD):
        threshold = _threshold(threshold)
        vectors = [_unit_vector(vector) for vector in vectors]
        if not 3 <= len(vectors) <= MAX_SAMPLES:
            raise FaceIdentityError('sample_count_invalid')
        stacked = np.stack(vectors)
        # Every sample must be the same person as most of the others. (An average
        # of the samples would itself resemble an outlier when there are few.)
        similarity = stacked @ stacked.T
        for index in range(len(vectors)):
            if float(np.median(np.delete(similarity[index], index))) < threshold:
                raise FaceIdentityError('samples_inconsistent')
        profile = {'schema': 1, 'model_sha256': RECOGNIZER_SHA256,
                   'embeddings': [[round(float(value), 6) for value in vector] for vector in vectors],
                   'threshold': threshold, 'samples': len(vectors),
                   'created_at': datetime.now(timezone.utc).isoformat()}
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix='profile-', suffix='.tmp', dir=str(self.profile_path.parent))
        try:
            with os.fdopen(handle, 'w', encoding='utf-8') as stream:
                json.dump(profile, stream)
            os.replace(temporary, self.profile_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        with self._lock:
            self._profile_cache = None
        return {'samples': len(vectors), 'threshold': threshold}

    def remove_profile(self):
        with self._lock:
            self._profile_cache = None
        try:
            self.profile_path.unlink()
            return True
        except FileNotFoundError:
            return False


def get_face_verifier(settings, root=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    key = (str(root), settings.get('face_verification', False) is True, settings.get('face_mode'),
           settings.get('face_threshold'),
           settings.get('face_check_seconds'), settings.get('face_match_frames'), settings.get('camera_index', 0))
    with _instances_lock:
        if key not in _instances:
            _instances[key] = FaceIdentity(settings, root)
        return _instances[key]
