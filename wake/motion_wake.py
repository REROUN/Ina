"""Local camera wake detection. Importing this module never opens a camera."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import time


LOGGER = logging.getLogger("ina.motion")


@dataclass
class RaiseHandGate:
    """Require a lowered right hand, then a continuous, confident raised pose."""

    hold_seconds: float = 1.0
    visibility: float = 0.65
    raise_margin: float = 0.08
    lower_seconds: float = 0.25
    max_sample_gap: float = 0.6
    armed: bool = False
    _raised_since: float | None = None
    _lowered_since: float | None = None
    _last_sample: float | None = None

    def reset(self) -> None:
        self.armed = False
        self._raised_since = None
        self._lowered_since = None
        self._last_sample = None

    def _classify(self, landmarks) -> str | None:
        if landmarks is None or len(landmarks) <= 16:
            return None

        # MediaPipe's anatomical right shoulder and wrist, on unmirrored frames.
        shoulder, wrist = landmarks[12], landmarks[16]
        for point in (shoulder, wrist):
            if not all(
                math.isfinite(value) and 0.0 <= value <= 1.0
                for value in (point.x, point.y)
            ):
                return None
            visibility = getattr(point, "visibility", None)
            presence = getattr(point, "presence", None)
            if visibility is None or not math.isfinite(visibility) or visibility < self.visibility:
                return None
            if presence is not None and (not math.isfinite(presence) or presence < self.visibility):
                return None

        if wrist.y <= shoulder.y - self.raise_margin:
            return "raised"
        if wrist.y >= shoulder.y + 0.02:
            return "lowered"
        return "neutral"

    def update(self, landmarks, now: float, *, active: bool = False) -> bool:
        # A held-up arm during conversation must not immediately wake us again.
        if active:
            self.reset()
            return False

        if self._last_sample is not None:
            gap = now - self._last_sample
            if gap <= 0 or gap > self.max_sample_gap:
                self._raised_since = None
                self._lowered_since = None
        self._last_sample = now
        pose = self._classify(landmarks)

        if pose == "lowered":
            self._raised_since = None
            if self._lowered_since is None:
                self._lowered_since = now
            if now - self._lowered_since >= self.lower_seconds:
                self.armed = True
            return False

        self._lowered_since = None
        if pose != "raised" or not self.armed:
            self._raised_since = None
            return False

        if self._raised_since is None:
            self._raised_since = now
        if now - self._raised_since < self.hold_seconds:
            return False

        self.reset()
        return True


class MotionWakeWorker:
    """Run ``run`` in a daemon thread; no model or camera is loaded in __init__.

    ``enabled_event`` permits local monitoring; clearing it releases the camera.
    ``awake_event`` suppresses wake events while a conversation is active.
    ``emit("motion")`` reports a gesture; ``report("motion", text)`` reports state.
    Images are processed in memory and are never saved or sent to an API here.
    """

    def __init__(
        self, settings: dict, model_path: Path, stop_event, enabled_event,
        awake_event, emit, report,
    ):
        self.settings = settings
        self.model_path = Path(model_path)
        self.stop_event = stop_event
        self.enabled_event = enabled_event
        self.awake_event = awake_event
        self.emit = emit
        self.report = report
        self.camera_index = int(settings.get("camera_index", 0))
        self.fps = min(15.0, max(1.0, float(settings.get("motion_fps", 8))))
        self.retry_seconds = max(1.0, float(settings.get("motion_retry_seconds", 5)))
        self.gate = RaiseHandGate(
            hold_seconds=max(0.2, float(settings.get("motion_hold_seconds", 1))),
            visibility=min(1.0, max(0.0, float(settings.get("motion_visibility", 0.65)))),
            raise_margin=max(0.01, float(settings.get("motion_raise_margin", 0.08))),
            max_sample_gap=max(0.6, 3.0 / self.fps),
        )

    def run(self) -> None:
        if not self.model_path.is_file():
            self.report("motion", "자세 인식 모델이 없습니다. 모델 준비를 실행해 주세요.")
            return
        try:
            # Kept here so keyboard/voice functionality can run without vision deps.
            import cv2
            import mediapipe as mp
        except ImportError:
            self.report("motion", "모션 감지 패키지가 설치되지 않았습니다.")
            return

        while not self.stop_event.is_set() and not self.enabled_event.is_set():
            self.stop_event.wait(0.2)
        if self.stop_event.is_set():
            return

        try:
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.6,
                min_pose_presence_confidence=0.6,
                min_tracking_confidence=0.6,
                output_segmentation_masks=False,
            )
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                self._monitor(cv2, mp, landmarker)
        except Exception:
            LOGGER.exception("Local pose detector stopped")
            self.report("motion", "자세 인식을 시작하지 못했습니다. 로그를 확인해 주세요.")

    def _monitor(self, cv2, mp, landmarker) -> None:
        timestamp_ms = -1
        paused_reported = False
        while not self.stop_event.is_set():
            if not self.enabled_event.is_set():
                self.gate.reset()
                if not paused_reported:
                    self.report("motion", "일시 정지: 카메라 꺼짐")
                    paused_reported = True
                self.stop_event.wait(0.2)
                continue

            paused_reported = False
            camera = None
            try:
                backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
                camera = cv2.VideoCapture(self.camera_index, backend)
                if not camera.isOpened():
                    raise RuntimeError("Camera unavailable")
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.gate.reset()
                self.report(
                    "motion",
                    f"감지 중: 오른손을 내린 뒤 어깨 위로 {self.gate.hold_seconds:g}초 들어 주세요.",
                )

                while not self.stop_event.is_set() and self.enabled_event.is_set():
                    started = time.monotonic()
                    success, frame = camera.read()
                    if not success or frame is None:
                        raise RuntimeError("Camera frame unavailable")
                    if self.stop_event.is_set() or not self.enabled_event.is_set():
                        break
                    height, width = frame.shape[:2]
                    if width > 640:
                        frame = cv2.resize(frame, (640, max(1, round(height * 640 / width))))
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp_ms = max(timestamp_ms + 1, int(time.monotonic() * 1000))
                    result = landmarker.detect_for_video(image, timestamp_ms)
                    landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
                    wake = self.gate.update(
                        landmarks, time.monotonic(), active=self.awake_event.is_set(),
                    )
                    if (
                        wake and self.enabled_event.is_set()
                        and not self.awake_event.is_set() and not self.stop_event.is_set()
                    ):
                        self.emit("motion")
                    self.stop_event.wait(max(0.0, 1.0 / self.fps - (time.monotonic() - started)))
            except Exception:
                if not self.stop_event.is_set():
                    LOGGER.debug("Camera temporarily unavailable", exc_info=True)
                    self.report("motion", "카메라 연결 대기: 잠시 후 다시 시도합니다.")
            finally:
                if camera is not None:
                    camera.release()
                self.gate.reset()

            if self.enabled_event.is_set() and not self.stop_event.is_set():
                self.stop_event.wait(self.retry_seconds)

        self.report("motion", "종료: 카메라 꺼짐")
