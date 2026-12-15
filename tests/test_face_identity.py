import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from wake import face_identity
from wake.face_identity import FaceIdentity, FaceIdentityError, PROFILE_RELATIVE, RECOGNIZER_SHA256, VECTOR_SIZE


def person(seed, jitter=0.0, variant=0):
    """A unit vector for one person; small jitter gives another view of them."""
    base = np.random.default_rng(seed).normal(size=VECTOR_SIZE)
    base /= np.linalg.norm(base)
    if jitter:
        base = base + jitter * np.random.default_rng(1000 + seed * 31 + variant).normal(size=VECTOR_SIZE) / 11
    return (base / np.linalg.norm(base)).astype(np.float32)


OWNER, STRANGER = 1, 2


class Backend:
    """Frames are lists of person seeds; the 'detector' turns them into faces."""

    def __init__(self, *_):
        self.frames = 0

    def faces(self, frame):
        self.frames += 1
        return [(120.0, person(seed, jitter=.3, variant=self.frames)) for seed in frame]


class Camera:
    def __init__(self, frames, log):
        self.frames, self.log = list(frames), log
        log.append('open')

    def read(self):
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    def close(self):
        self.log.append('close')


class FaceIdentityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.log = []

    def identity(self, frames=((OWNER,),), *, enrolled=True, camera=None, **settings):
        settings = {'face_verification': True, 'face_check_seconds': .5, **settings}
        factory = camera or (lambda index: Camera(frames, self.log))
        identity = FaceIdentity(settings, self.root, backend_factory=Backend, camera_factory=factory)
        if enrolled:
            identity.enroll([person(OWNER, jitter=.3, variant=-index) for index in range(1, 7)])
        return identity

    def test_import_and_construction_open_no_camera_or_model(self):
        with patch.object(face_identity, '_Camera', side_effect=AssertionError('camera opened')), \
                patch.object(face_identity, '_OpenCVBackend', side_effect=AssertionError('model loaded')):
            identity = FaceIdentity({'face_verification': True}, self.root)
            self.assertEqual(identity.status()['reason'], 'model_missing')

    def test_disabled_filter_accepts_without_touching_the_camera(self):
        identity = self.identity(face_verification=False, enrolled=False)
        self.assertEqual(identity.verify(), {'accepted': True, 'reason': 'disabled', 'score': None, 'frames': 0})
        self.assertEqual(identity.status(), {'enabled': False, 'ready': False, 'reason': 'disabled'})
        self.assertEqual(self.log, [])

    def test_only_an_explicit_true_enables_the_filter(self):
        self.assertFalse(self.identity(face_verification='yes', enrolled=False).enabled)

    def test_enrolled_face_is_accepted_and_camera_released(self):
        outcome = self.identity().verify()
        self.assertTrue(outcome['accepted'])
        self.assertEqual(outcome['reason'], 'matched')
        self.assertGreater(outcome['score'], .42)
        self.assertEqual(outcome['frames'], 2)
        self.assertEqual(self.log, ['open', 'close'])

    def test_another_person_is_rejected(self):
        outcome = self.identity(frames=((STRANGER,),)).verify()
        self.assertFalse(outcome['accepted'])
        self.assertEqual(outcome['reason'], 'face_rejected')
        self.assertLess(outcome['score'], .42)
        self.assertEqual(self.log, ['open', 'close'])

    def test_empty_view_is_rejected_as_no_face(self):
        outcome = self.identity(frames=((),)).verify()
        self.assertEqual((outcome['accepted'], outcome['reason'], outcome['score']), (False, 'no_face', None))

    def test_owner_is_accepted_with_another_person_also_in_view(self):
        self.assertTrue(self.identity(frames=((STRANGER, OWNER),)).verify()['accepted'])

    def test_one_matching_frame_is_not_enough(self):
        # A single lookalike frame between other frames never reaches two in a row.
        outcome = self.identity(frames=((STRANGER,), (OWNER,), (STRANGER,))).verify()
        self.assertFalse(outcome['accepted'])
        self.assertEqual(outcome['reason'], 'face_rejected')

    def test_enabled_filter_fails_closed_without_profile_or_camera(self):
        self.assertEqual(self.identity(enrolled=False).verify()['reason'], 'profile_missing')
        self.assertEqual(self.log, [])

        def broken(index):
            raise FaceIdentityError('camera_unavailable')
        outcome = self.identity(camera=broken).verify()
        self.assertEqual((outcome['accepted'], outcome['reason']), (False, 'camera_unavailable'))

        class Dead(Camera):
            def read(self):
                return None
        outcome = self.identity(camera=lambda index: Dead((), self.log)).verify()
        self.assertEqual((outcome['accepted'], outcome['reason']), (False, 'camera_unavailable'))
        self.assertEqual(self.log[-1], 'close')

    def test_cancelled_check_stops_and_releases_the_camera(self):
        outcome = self.identity().verify(cancelled=lambda: True)
        self.assertEqual((outcome['accepted'], outcome['reason']), (False, 'cancelled'))
        self.assertEqual(self.log, ['open', 'close'])

    def test_background_check_reports_the_same_outcome_and_can_be_abandoned(self):
        self.assertTrue(self.identity().start_check().result(timeout=5)['accepted'])
        release = threading.Event()

        class Slow(Camera):
            def read(self):
                release.wait(2)
                return (OWNER,)
        check = self.identity(camera=lambda index: Slow((), self.log)).start_check()
        self.assertEqual(check.result(timeout=.05)['reason'], 'timeout')
        release.set()
        check._thread.join(2)
        self.assertEqual(self.log[-1], 'close')   # abandoned check still releases the camera

    def test_profile_stores_vectors_only_and_is_validated(self):
        identity = self.identity()
        path = self.root / PROFILE_RELATIVE
        data = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(set(data), {'schema', 'model_sha256', 'embeddings', 'threshold', 'samples', 'created_at'})
        self.assertEqual((data['samples'], len(data['embeddings'][0])), (6, VECTOR_SIZE))
        self.assertEqual([item.name for item in path.parent.iterdir()], ['profile.json'])
        self.assertEqual(identity.status()['reason'], 'ready')
        for broken in ({**data, 'model_sha256': 'other'}, {**data, 'embeddings': data['embeddings'][:2]},
                       {**data, 'threshold': 5}, {**data, 'embeddings': [[0.0] * VECTOR_SIZE] * 3}, []):
            path.write_text(json.dumps(broken) + ' ' * (len(str(broken)) % 7), encoding='utf-8')
            fresh = FaceIdentity({'face_verification': True}, self.root, backend_factory=Backend)
            self.assertEqual(fresh.status()['reason'], 'profile_invalid')
            self.assertEqual(fresh.verify()['reason'], 'profile_invalid')
        self.assertEqual(RECOGNIZER_SHA256, data['model_sha256'])

    def test_enrollment_rejects_mixed_people_and_too_few_samples(self):
        identity = self.identity(enrolled=False)
        with self.assertRaises(FaceIdentityError) as raised:
            identity.enroll([person(OWNER), person(OWNER, .3, 1), person(STRANGER)])
        self.assertEqual(raised.exception.reason, 'samples_inconsistent')
        with self.assertRaises(FaceIdentityError) as raised:
            identity.enroll([person(OWNER), person(OWNER, .3, 1)])
        self.assertEqual(raised.exception.reason, 'sample_count_invalid')
        self.assertFalse((self.root / PROFILE_RELATIVE).exists())

    def test_enrollment_sample_requires_exactly_one_face(self):
        identity = self.identity(enrolled=False)
        self.assertEqual(identity.sample((OWNER,)).shape, (VECTOR_SIZE,))
        for frame, reason in (((), 'no_face'), ((OWNER, STRANGER), 'multiple_faces')):
            with self.assertRaises(FaceIdentityError) as raised:
                identity.sample(frame)
            self.assertEqual(raised.exception.reason, reason)

    def test_remove_profile_disables_matching_again(self):
        identity = self.identity()
        self.assertTrue(identity.remove_profile())
        self.assertFalse(identity.remove_profile())
        self.assertEqual(identity.verify()['reason'], 'profile_missing')


class EnrollmentCollectionTests(unittest.TestCase):
    def test_collects_requested_samples_and_explains_unusable_frames(self):
        from setup import enroll_face
        frames = [None, (), (OWNER, STRANGER)] + [(OWNER,)] * 20
        camera = Camera(frames, [])
        identity = FaceIdentity({'face_verification': True}, '.', backend_factory=Backend)
        said = []
        now = [0.0]

        def wait(seconds):
            now[0] += seconds
        vectors = enroll_face.collect(identity, camera, steps=(('정면', 3), ('옆', 2)), wait=wait,
                                      say=said.append, clock=lambda: now[0])
        self.assertEqual(len(vectors), 5)
        self.assertTrue(any('보이지 않습니다' in line for line in said))
        self.assertTrue(any('여러 사람' in line for line in said))

    def test_collection_gives_up_on_a_step_when_no_face_appears(self):
        from setup import enroll_face
        identity = FaceIdentity({'face_verification': True}, '.', backend_factory=Backend)
        now = [0.0]

        def wait(seconds):
            now[0] += seconds
        vectors = enroll_face.collect(identity, Camera([()], []), steps=(('정면', 3),), wait=wait,
                                      say=lambda line: None, clock=lambda: now[0])
        self.assertEqual(vectors, [])


    def test_outlying_views_are_dropped_but_a_mixed_set_is_left_for_refusal(self):
        from setup import enroll_face
        own = [person(OWNER, .3, index) for index in range(10)]
        kept = enroll_face.consistent(own + [person(STRANGER), person(3)], .42)
        self.assertEqual(len(kept), 10)
        mixed = own[:5] + [person(STRANGER, .3, index) for index in range(5)]
        self.assertEqual(len(enroll_face.consistent(mixed, .42)), 10)
        identity = FaceIdentity({'face_verification': True}, tempfile.mkdtemp(), backend_factory=Backend)
        with self.assertRaises(FaceIdentityError):
            identity.enroll(enroll_face.consistent(mixed, .42))


class SetupFaceTests(unittest.TestCase):
    def test_check_never_downloads_and_detects_wrong_files(self):
        from setup import setup_face
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(setup_face, 'urlopen', side_effect=AssertionError('network used')):
            self.assertFalse(setup_face.check_models(folder))
            for relative, _, _, _ in face_identity.MODELS:
                target = Path(folder) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'not the model')
            self.assertFalse(setup_face.check_models(folder))

    def test_download_with_wrong_checksum_is_discarded(self):
        from setup import setup_face

        class Response:
            def __init__(self):
                self.parts = [b'tampered', b'']
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def geturl(self): return 'https://media.githubusercontent.com/media/opencv/opencv_zoo/x.onnx'
            def read(self, size): return self.parts.pop(0)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(setup_face, 'urlopen', return_value=Response()):
            with self.assertRaises(RuntimeError):
                setup_face.prepare_models(folder)
            self.assertEqual([item.name for item in (Path(folder) / 'models').iterdir()], [])

    def test_download_redirected_to_an_unexpected_host_is_refused(self):
        from setup import setup_face

        class Response:
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def geturl(self): return 'https://example.com/model.onnx'
            def read(self, size): raise AssertionError('body read')
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(setup_face, 'urlopen', return_value=Response()):
            with self.assertRaises(RuntimeError):
                setup_face.prepare_models(folder)


if __name__ == '__main__':
    unittest.main()
