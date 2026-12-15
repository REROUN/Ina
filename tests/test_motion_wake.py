"""No camera, MediaPipe, model download, API, or credentials are used here."""

from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS
import unittest

from wake.motion_wake import MotionWakeWorker, RaiseHandGate


def pose(wrist_y=0.2, visibility=1.0, presence=1.0):
    points = [NS(x=0.5, y=0.5, visibility=1.0, presence=1.0) for _ in range(33)]
    points[12] = NS(x=0.6, y=0.5, visibility=visibility, presence=presence)
    points[16] = NS(x=0.6, y=wrist_y, visibility=visibility, presence=presence)
    return points


class RaiseHandGateTests(unittest.TestCase):
    def arm(self, gate, start=0):
        for offset in (0, 0.15, 0.3):
            self.assertFalse(gate.update(pose(0.7), start + offset))
        self.assertTrue(gate.armed)

    def raise_until_trigger(self, gate, start):
        for offset in (0, 0.25, 0.5, 0.75):
            self.assertFalse(gate.update(pose(), start + offset))
        self.assertTrue(gate.update(pose(), start + 1.05))

    def test_requires_lower_then_hold_and_does_not_repeat(self):
        gate = RaiseHandGate()
        for now in (0, 0.3, 0.6, 0.9, 1.2):
            self.assertFalse(gate.update(pose(), now))
        self.arm(gate, 1.3)
        self.raise_until_trigger(gate, 1.7)
        for now in (3, 3.3, 3.6, 3.9, 4.2):
            self.assertFalse(gate.update(pose(), now))
        self.arm(gate, 4.3)
        self.raise_until_trigger(gate, 4.7)

    def test_conversation_requires_new_lowered_pose_afterwards(self):
        gate = RaiseHandGate()
        self.arm(gate)
        self.assertFalse(gate.update(pose(0.7), 0.4, active=True))
        for now in (0.5, 0.8, 1.1, 1.4, 1.7):
            self.assertFalse(gate.update(pose(), now))
        self.arm(gate, 1.8)
        self.raise_until_trigger(gate, 2.2)

    def test_missing_low_confidence_or_neutral_frame_breaks_hold(self):
        for invalid in (
            None, [], pose(visibility=0.2), pose(presence=0.2), pose(0.48),
            pose(visibility=float('nan')), pose(presence=float('nan')),
        ):
            with self.subTest(invalid=invalid):
                gate = RaiseHandGate()
                self.arm(gate)
                self.assertFalse(gate.update(pose(), 0.4))
                self.assertFalse(gate.update(pose(), 0.8))
                self.assertFalse(gate.update(invalid, 1.0))
                self.assertFalse(gate.update(pose(), 1.4))
                self.assertFalse(gate.update(pose(), 1.8))

    def test_gap_does_not_count_as_continuous_hold(self):
        gate = RaiseHandGate()
        self.arm(gate)
        self.assertFalse(gate.update(pose(), 0.4))
        self.assertFalse(gate.update(pose(), 2.0))
        self.assertFalse(gate.update(pose(), 2.3))

    def test_wrong_hand_and_out_of_frame_points_do_not_wake(self):
        gate = RaiseHandGate()
        self.arm(gate)
        left_only = pose(0.7)
        left_only[15].y = 0.1
        for now in (0.4, 0.8, 1.2, 1.6):
            self.assertFalse(gate.update(left_only, now))
        for y in (-0.2, float('nan'), float('inf')):
            self.assertFalse(gate.update(pose(y), 2.0))


class FakeStop:
    def __init__(self, on_wait=None):
        self.stopped = False
        self.waits = []
        self.on_wait = on_wait

    def is_set(self):
        return self.stopped

    def wait(self, seconds):
        self.waits.append(seconds)
        if self.on_wait:
            self.on_wait()
        self.stopped = True
        return True


class MotionWorkerTests(unittest.TestCase):
    def make_worker(self, stop=None, enabled=True):
        enabled_event = Event()
        if enabled:
            enabled_event.set()
        reports, emitted = [], []
        worker = MotionWakeWorker(
            {}, Path('not-an-existing-pose-model.task'), stop or FakeStop(),
            enabled_event, Event(), emitted.append,
            lambda source, status: reports.append((source, status)),
        )
        return worker, reports, emitted

    def test_missing_model_returns_without_importing_camera_packages(self):
        worker, reports, emitted = self.make_worker()
        worker.run()
        self.assertEqual(len(reports), 1)
        self.assertIn('모델이 없습니다', reports[0][1])
        self.assertFalse(emitted)

    def test_paused_worker_does_not_open_camera(self):
        worker, reports, emitted = self.make_worker(enabled=False)
        worker._monitor(NS(), NS(), NS())
        self.assertTrue(any('일시 정지' in status for _, status in reports))
        self.assertFalse(emitted)

    def fake_cv2(self, camera):
        return NS(
            CAP_DSHOW=700, CAP_ANY=0, CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_BUFFERSIZE=38,
            VideoCapture=lambda index, backend: camera,
        )

    def test_pause_releases_camera_before_waiting(self):
        state = {'released': False}
        stop = FakeStop(on_wait=lambda: self.assertTrue(state['released']))
        worker, reports, emitted = self.make_worker(stop)
        def read():
            worker.enabled_event.clear()
            return True, object()
        camera = NS(
            isOpened=lambda: True, set=lambda *args: None, read=read,
            release=lambda: state.update(released=True),
        )
        worker._monitor(self.fake_cv2(camera), NS(), NS())
        self.assertTrue(state['released'])
        self.assertFalse(emitted)

    def test_unavailable_camera_releases_and_waits_before_retry(self):
        state = {'released': False}
        worker, reports, emitted = self.make_worker()
        camera = NS(isOpened=lambda: False, release=lambda: state.update(released=True))
        worker._monitor(self.fake_cv2(camera), NS(), NS())
        self.assertTrue(state['released'])
        self.assertEqual(worker.stop_event.waits, [5.0])
        self.assertFalse(emitted)
        self.assertTrue(any('다시 시도' in status for _, status in reports))


if __name__ == '__main__':
    unittest.main()
