"""Full-desktop particle scene driven by the existing voice-state controller."""

import math
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget

from screen.digital_scene import render_scene

# How fast the scene moves in each state.
SPEEDS = {'idle': 0.42, 'listening': 0.8, 'thinking': 2.5, 'speaking': 1.15, 'paused': 0.18, 'error': 0.3}


def _unit(value):
    try:
        number = float(value)
        return min(1.0, max(0.0, number)) if math.isfinite(number) else 0.0
    except (ValueError, TypeError):
        return 0.0


class DigitalDesktopWidget(QWidget):
    """Click-through visual; the controller supplies state and owns desktop placement."""

    def __init__(self, snapshot, settings=None):
        flags = (Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                 | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus
                 | Qt.WindowType.NoDropShadowWindowHint)
        super().__init__(None, flags)
        settings = settings or {}
        self._snapshot = snapshot
        self.setWindowTitle('Ina')
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._state = 'idle'
        self._level = 0.0
        self._burst = 0.0
        self._animation_time = 0.0
        # Optional predicate: True while nothing of this window can be seen.
        # Drawing then stops; the state is still followed four times a second.
        self.covered = None
        self._covered, self._cover_checked = False, float('-inf')
        self._last_tick = time.monotonic()
        self._active_fps = max(10, min(60, int(settings.get('fps', 30))))
        self._idle_fps = max(10, min(self._active_fps, int(settings.get('idle_fps', 20))))
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._advance)
        self._timer.start(round(1000 / self._active_fps))

    def _advance(self):
        now = time.monotonic()
        dt = min(0.15, max(0.0, now - self._last_tick))
        self._last_tick = now
        try:
            snapshot = self._snapshot() or {}
            state = snapshot.get('state', 'idle')
            self._state = state if state in SPEEDS else 'idle'
            target = _unit(snapshot.get('level', 0.0))
            activation = float(snapshot.get('activation', 0.0) or 0.0)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            self._state, target, activation = 'error', 0.0, 0.0
        # Fast attack / slower release follows real audio while avoiding jitter.
        response = 18.0 if target > self._level else 6.5
        self._level += (target - self._level) * (1 - math.exp(-dt * response))
        self._animation_time += dt * SPEEDS[self._state]
        age = now - activation
        if activation > 0 and 0 <= age < 1.15:
            progress = age / 1.15
            self._burst = math.sin(progress * math.pi) ** 0.8 * (1 - progress) ** 0.25
        else:
            self._burst = 0.0
        if self.covered is not None and now - self._cover_checked >= 0.24:
            self._cover_checked = now
            try:
                self._covered = bool(self.covered())
            except (OSError, ValueError):
                self._covered = False
        hidden = self._covered or not self.isVisible()
        if not hidden:
            self.update()
        fps = 4 if hidden else self._idle_fps if self._state in ('idle', 'paused') and self._burst == 0 else self._active_fps
        interval = round(1000 / fps)
        if self._timer.interval() != interval:
            self._timer.setInterval(interval)

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            snapshot = self._snapshot() or {}
            telemetry = dict(snapshot.get('telemetry', {}))
            for key in ('input_level', 'output_level', 'input_history', 'output_history'):
                if key in snapshot:
                    telemetry[key] = snapshot[key]
            render_scene(
                painter, self.width(), self.height(), self._animation_time,
                self._state, self._level, self._burst,
                telemetry=telemetry,
            )
        finally:
            painter.end()

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)
