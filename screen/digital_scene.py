"""Procedural 3D particle core and transparent, full-desktop Ina instruments.

No raster artwork, device access, network calls or private content are used.
Preview: python -s -m screen.digital_scene --preview runtime/digital_idle.png
"""

from __future__ import annotations

import argparse
from datetime import datetime
from functools import lru_cache
import math
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush, QColor, QFont, QFontDatabase, QImage, QPainter, QPen,
    QPolygonF, QRadialGradient,
)


_QtColor = QColor


def QColor(red, green=None, blue=None, alpha=255):  # noqa: N802 - stands in for the Qt class
    """Ina's palette: the scene is drawn with Pyro's values, red and blue exchanged."""
    if green is None:
        return _QtColor(red)
    return _QtColor(blue, green, red, alpha)



STATES = {
    "idle": ("STANDBY", "부르면 깨어나요"),
    "listening": ("LISTENING", "듣고 있어요"),
    "thinking": ("PROCESSING", "생각하고 있어요"),
    "speaking": ("SPEAKING", "말하고 있어요"),
    "paused": ("PAUSED", "잠시 쉬는 중"),
    "error": ("ATTENTION", "확인이 필요해요"),
}


def _unit(value):
    try:
        number = float(value)
        return min(1.0, max(0.0, number)) if math.isfinite(number) else 0.0
    except (TypeError, ValueError):
        return 0.0


@lru_cache(maxsize=1)
def _fonts():
    families = set(QFontDatabase.families())
    directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for family, filename in (("Segoe UI", "segoeui.ttf"), ("Malgun Gothic", "malgun.ttf"),
                             ("Consolas", "consola.ttf")):
        path = directory / filename
        if family not in families and path.is_file():
            QFontDatabase.addApplicationFont(str(path))


def _font(size, *, korean=False, mono=False, spacing=0):
    font = QFont("Malgun Gothic" if korean else "Consolas" if mono else "Segoe UI")
    font.setPixelSize(max(9, round(size)))
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return font


@lru_cache(maxsize=1)
def _geometry():
    """Stable 3D identities: a spherical shell plus independent volumetric cores."""
    rng = np.random.default_rng(50819)
    shell_count, volume_count, core_count, halo_count = 1320, 620, 180, 80
    index = np.arange(shell_count)
    latitude = 1 - 2 * (index + 0.5) / shell_count
    angle = index * (math.pi * (3 - math.sqrt(5)))
    ring = np.sqrt(1 - latitude * latitude)
    shell = np.column_stack((np.cos(angle) * ring, latitude, np.sin(angle) * ring))
    shell *= rng.uniform(0.978, 1.018, (shell_count, 1))

    def volume(count, minimum, maximum):
        direction = rng.normal(size=(count, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = minimum + (maximum - minimum) * np.cbrt(rng.random((count, 1)))
        return direction * radius

    points = np.vstack((shell, volume(volume_count, 0.13, 0.88),
                        volume(core_count, 0.04, 0.43), volume(halo_count, 1.08, 1.19)))
    layers = np.concatenate((np.zeros(shell_count, dtype=np.int8),
                             np.ones(volume_count + core_count, dtype=np.int8),
                             np.full(halo_count, 2, dtype=np.int8)))
    seeds = rng.random(len(points))
    hot = (seeds > 0.986) | ((np.arange(len(points)) >= shell_count + volume_count)
                            & (np.arange(len(points)) < shell_count + volume_count + core_count)
                            & (np.arange(len(points)) % 29 == 0))
    # Sparse, genuinely adjacent spherical triangles rather than a flat overlay.
    triangles = []
    for node in np.arange(8, shell_count, 17):
        distances = np.sum((shell - shell[node]) ** 2, axis=1)
        neighbours = np.argsort(distances)[1:3]
        triangles.append((node, int(neighbours[0]), int(neighbours[1])))
    return points, layers, seeds, hot, np.asarray(triangles, dtype=np.int32)


def _rotation(yaw, pitch, roll=0):
    cy, sy, cx, sx, cz, sz = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    ry = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rx = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    rz = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    return rz @ rx @ ry


def _glow(painter, x, y, rx, ry, rgb, alpha):
    painter.save()
    painter.translate(x, y)
    painter.scale(rx, ry)
    gradient = QRadialGradient(QPointF(0, 0), 1)
    gradient.setColorAt(0, QColor(*rgb, round(alpha)))
    gradient.setColorAt(0.32, QColor(*rgb, round(alpha * 0.56)))
    gradient.setColorAt(0.72, QColor(*rgb, round(alpha * 0.12)))
    gradient.setColorAt(1, QColor(*rgb, 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(gradient)
    painter.drawEllipse(QRectF(-1, -1, 2, 2))
    painter.restore()


@lru_cache(maxsize=3)
def _static_hud(width, height, dpr):
    image = QImage(round(width * dpr), round(height * dpr), QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    u = min(width / 1920, height / 1080)
    cx, cy = width * 0.5, height * 0.48
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # A local shadow gives depth without hiding the desktop behind a rectangle.
        _glow(painter, cx, cy, height * 0.43, height * 0.44, (4, 6, 10), 85)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        margin, length = max(18, 28 * u), 83 * u
        for x, y, dx, dy in ((margin, margin, 1, 1), (width-margin, margin, -1, 1),
                             (margin, height-margin, 1, -1), (width-margin, height-margin, -1, -1)):
            painter.setPen(QPen(QColor(232, 52, 43, 95), max(0.6, u)))
            painter.drawPolyline(QPolygonF([QPointF(x, y+dy*length), QPointF(x, y), QPointF(x+dx*length, y)]))
            painter.setPen(QPen(QColor(209, 42, 38, 44), max(0.5, u*0.7)))
            painter.drawLine(QPointF(x+dx*12*u, y+dy*11*u), QPointF(x+dx*(length+27*u), y+dy*11*u))

        # Broken circuit paths around the periphery leave the center uncluttered.
        for side in (-1, 1):
            mirror = lambda x: width-x if side == 1 else x
            for row, fraction in enumerate((.21, .285, .675, .755)):
                y = height * fraction
                points = [(width*.035, y), (width*.066, y), (width*.078, y+height*.020),
                          (width*.175, y+height*.020), (width*.194, y)]
                painter.setPen(QPen(QColor(225, 45, 38, 44 if row % 2 else 62), max(.5, u*.65)))
                painter.drawPolyline(QPolygonF([QPointF(mirror(x), yy) for x, yy in points]))
                painter.setPen(QPen(QColor(238, 75, 54, 85), max(.6, u)))
                painter.drawEllipse(QPointF(mirror(points[-1][0]), y), 2*u, 2*u)

        # Faint instrument brackets. No fabricated machine readings are displayed.
        for x in (width*.073, width*.765):
            panel = QRectF(x, height*.34, width*.162, height*.27)
            painter.setPen(QPen(QColor(228, 52, 43, 49), max(.5, u*.7)))
            painter.drawLine(panel.topLeft(), panel.topRight())
            painter.drawLine(panel.bottomLeft(), panel.bottomRight())
            for y in (panel.top(), panel.bottom()):
                painter.setPen(QPen(QColor(245, 87, 61, 95), max(.7, u)))
                painter.drawLine(QPointF(x, y), QPointF(x+20*u, y))
                painter.drawLine(QPointF(x+panel.width()-20*u, y), QPointF(x+panel.width(), y))
        for side in (-1, 1):
            x = cx + side * height * .325
            for index in range(31):
                y = cy + (index-15)*height*.012
                tick = (10 if index % 5 == 0 else 4)*u
                painter.setPen(QPen(QColor(238, 62, 47, 76 if index % 5 == 0 else 39), max(.5, u*.6)))
                painter.drawLine(QPointF(x, y), QPointF(x+side*tick, y))

        # Ground plane is projected toward the core, not a flat checkerboard.
        horizon, floor = height*.685, height*.928
        for index in range(-12, 13):
            x0, x1 = cx + index*width*.004, cx + index*width*.033
            painter.setPen(QPen(QColor(180, 36, 34, 23 if index % 3 else 38), max(.5, u*.65)))
            painter.drawLine(QPointF(x0, horizon), QPointF(x1, floor))
        for index in range(1, 14):
            depth = (index / 13)**1.8
            y = horizon + depth * (floor-horizon)
            half = width*(.048 + .348*depth)
            painter.setPen(QPen(QColor(195, 40, 34, 20+round(depth*16)), max(.5, u*.6)))
            painter.drawLine(QPointF(cx-half, y), QPointF(cx+half, y))

        rng = np.random.default_rng(707)
        painter.setPen(Qt.PenStyle.NoPen)
        for x, y, size in rng.random((115, 3)):
            painter.setBrush(QColor(227, 102, 72, round(12+size*34)))
            radius = (.45 + size*.45)*u
            painter.drawEllipse(QPointF(width*(.04+x*.92), height*(.08+y*.84)), radius, radius)
    finally:
        painter.end()
    return image


@lru_cache(maxsize=1)
def _spark():
    image = QImage(32, 32, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        _glow(painter, 16, 16, 16, 16, (255, 73, 37), 133)
        painter.setPen(QPen(QColor(255, 174, 101, 140), .7))
        painter.drawLine(QPointF(9, 16), QPointF(23, 16))
        painter.drawLine(QPointF(16, 11), QPointF(16, 21))
    finally:
        painter.end()
    return image


def _project(points, cx, cy, radius):
    perspective = 4.2 / (4.2 - points[:, 2])
    return np.column_stack((cx + points[:, 0]*radius*perspective,
                            cy - points[:, 1]*radius*perspective)), perspective


@lru_cache(maxsize=1)
def _palettes():
    """One small set of brushes instead of thousands of colour objects per frame."""
    return ([QBrush(QColor(255, 47+round(index*.80), 33+round(index*.33), round(45+index*3.3))) for index in range(64)],
            [QBrush(QColor(255, 139+index, 80+round(index*1.5), round(45+index*3.3))) for index in range(64)])


def _draw_core(painter, cx, cy, radius, t, audio, burst, power, unit):
    points, layers, seeds, hot, triangles = _geometry()
    rotation = _rotation(t*.32, .19 + math.sin(t*.14)*.12, -.075)
    positions = points.copy()
    core = layers == 1
    positions[core] = positions[core] @ _rotation(-t*.13, t*.055).T
    expansion = 1 + burst * (.13 + .30*seeds)
    # A very small deformation follows the measured amplitude rather than a timer.
    deformation = 1 + audio * .025 * np.sin(seeds*23 + t*1.2)
    positions *= (expansion*deformation)[:, None]
    positions = positions @ rotation.T
    screen, perspective = _project(positions, cx, cy, radius)
    depth = np.clip((positions[:, 2]+1.25)/2.5, 0, 1)

    # Thin front-facing constellations make rotation and depth readable.
    painter.setBrush(Qt.BrushStyle.NoBrush)
    corners = depth[triangles]
    nearness = np.minimum(2, ((corners[:, 0]+corners[:, 1]+corners[:, 2])/3*3).astype(np.int32))
    edges = np.concatenate((screen[triangles], screen[np.roll(triangles, -1, axis=1)]), axis=2)
    for bucket in range(3):
        lines = [QLineF(*edge) for edge in edges[nearness == bucket].reshape(-1, 4).tolist()]
        painter.setPen(QPen(QColor(239, 62+bucket*12, 43, round((9+bucket*10)*power)), max(.5, unit*.65)))
        painter.drawLines(lines)

    # Internal 3D streams are made of connected points, not a texture or glass shell.
    angles = np.linspace(0, math.tau, 48)
    for band in range(5):
        r = .31 + band*.095
        strand = np.column_stack((np.cos(angles)*r,
                                  np.sin(angles*2+band*.9)*(.11+band*.035),
                                  np.sin(angles)*r))
        strand = strand @ _rotation(t*.10+band*.83, .6+band*.22).T @ rotation.T
        projected, _ = _project(strand, cx, cy, radius)
        painter.setPen(QPen(QColor(241, 64+band*8, 39, round((19+audio*16)*power)), max(.55, unit*.7)))
        painter.drawPolyline(QPolygonF([QPointF(*point) for point in projected.tolist()]))

    flicker = .86 + .14*np.sin(seeds*40+t*.8)**2
    brightness = np.clip((.24 + .76*depth**1.5)*flicker*power*(1+audio*.19), 0, 1)
    brightness[layers == 2] *= .58
    sizes = (.55+seeds*.65+depth**2*.85)*perspective*unit
    sizes[hot] *= 1.45
    glowing = (depth > .5) & (hot | ((layers == 0) & (seeds > .93)))
    shades = np.minimum(63, (brightness*63).astype(np.int32))
    plain_palette, hot_palette = _palettes()
    painter.setPen(Qt.PenStyle.NoPen)
    spark = _spark()
    # Plain Python numbers: reading single numpy values is slow in a loop this long.
    order = np.argsort(positions[:, 2])
    set_brush, draw_ellipse = painter.setBrush, painter.drawEllipse
    for (x, y), size, glow, is_hot, shade, bright in zip(
            screen[order].tolist(), sizes[order].tolist(), glowing[order].tolist(), hot[order].tolist(),
            shades[order].tolist(), brightness[order].tolist()):
        if glow:
            glow_size = size*((7 if is_hot else 4) + audio*2)
            painter.setOpacity(min(1.0, bright*(.75 if is_hot else .35)))
            painter.drawImage(QRectF(x-glow_size/2, y-glow_size/2, glow_size, glow_size), spark)
            painter.setOpacity(1.0)
        set_brush((hot_palette if is_hot else plain_palette)[shade])
        draw_ellipse(QPointF(x, y), size, size)


def _draw_instruments(painter, width, height, t, state, audio, power, telemetry):
    u = min(width/1920, height/1080)
    left, right = width*.079, width*.771
    painter.setPen(QColor(239, 116, 88, round(180*power)))
    painter.setFont(_font(13*u, spacing=2*u))
    painter.drawText(QRectF(left, height*.365, width*.15, 24*u), Qt.AlignmentFlag.AlignLeft, "VOICE LEVEL")
    painter.drawText(QRectF(right, height*.365, width*.15, 24*u), Qt.AlignmentFlag.AlignLeft, "SYSTEM STATE")
    painter.setFont(_font(24*u, spacing=3*u))
    painter.setPen(QColor(252, 158, 118, round(230*power)))
    painter.drawText(QRectF(right, height*.417, width*.17, 32*u), Qt.AlignmentFlag.AlignLeft, STATES[state][0])
    painter.setFont(_font(15*u, korean=True))
    painter.setPen(QColor(222, 178, 158, round(195*power)))
    painter.drawText(QRectF(right, height*.46, width*.16, 28*u), Qt.AlignmentFlag.AlignLeft, STATES[state][1])

    # Two independent histories of measured amplitude, including user speech
    # during playback. Idle bars stay flat; no timer-generated fake waveform.
    for channel, caption, y, rgb in (
        ('input', 'YOU', height*.447, (255, 161, 108)),
        ('output', 'INA', height*.535, (246, 67, 43)),
    ):
        fallback = audio*audio if ((channel == 'input' and state == 'listening')
                                   or (channel == 'output' and state == 'speaking')) else 0
        current = _unit(telemetry.get(channel + '_level', fallback))
        history = telemetry.get(channel + '_history')
        values = [_unit(v) for v in history[-30:]] if isinstance(history, (list, tuple)) else [current]*30
        values = [0.0]*(30-len(values)) + values
        painter.setFont(_font(11*u, mono=True, spacing=u))
        painter.setPen(QColor(*rgb, round((135+90*current)*power)))
        painter.drawText(QRectF(left, y-11*u, width*.035, 22*u), Qt.AlignmentFlag.AlignVCenter, caption)
        painter.setPen(Qt.PenStyle.NoPen)
        for bar, amplitude in enumerate(values):
            magnitude = math.sqrt(amplitude)
            value = max(2*u, magnitude*height*.048)
            painter.setBrush(QColor(*rgb, round((40+180*magnitude)*power)))
            painter.drawRoundedRect(QRectF(left+width*.033+bar*width*.0038,
                                          y-value/2, max(1.2, width*.00165), value), u, u)
    painter.setPen(QColor(205, 132, 110, round(145*power)))
    painter.setFont(_font(12*u, mono=True, spacing=u))
    painter.drawText(QRectF(left, height*.58, width*.15, 20*u), Qt.AlignmentFlag.AlignLeft,
                     "VOICE SETUP" if telemetry.get('speaker_enrollment_needed') is True else
                     "듣고 있어요" if state == 'listening' else "대화 중" if state == 'speaking' else "VOICE READY")
    gate_hint = {
        'speaker_rejected': '목소리 확인 실패:\n조금 길게 말해 주세요',
        'speech_unclear': '음성을 다시 말해 주세요',
        'checking': '목소리 확인 중',
        'face_checking': '얼굴 확인 중',
        'transcribing': '음성 인식 중',
    }.get(telemetry.get('voice_gate_status'))
    if state == 'idle':
        gate_hint = {
            'transcribing': '호출어 인식 중',
            'checking': '호출 목소리 확인 중',
            'speaker_rejected': '목소리 확인 실패\n“헤이 이나 일어나봐”로 불러 주세요',
            'speech_too_short': '호출이 너무 짧아요\n“헤이 이나 일어나봐”로 불러 주세요',
            'speech_unclear': '호출어를 다시 또렷하게 말해 주세요',
            'setup_needed': '목소리 등록 상태를 확인해 주세요',
            'face_checking': '얼굴 확인 중',
            'face_not_seen': '얼굴이 보이지 않아요\n카메라를 보고 다시 불러 주세요',
            'face_rejected': '등록된 얼굴이 아니에요',
            'face_camera_error': '카메라를 열지 못했어요',
            'face_setup_needed': '얼굴 등록 상태를 확인해 주세요',
            'error': '호출 인식 오류 · 다시 시도해 주세요',
        }.get(telemetry.get('wake_gate_status'))
    if gate_hint and state in ('idle', 'listening', 'thinking', 'speaking'):
        painter.setPen(QColor(249, 180, 139, round(215*power)))
        painter.setFont(_font(13*u, korean=True))
        painter.drawText(QRectF(left, height*.615, width*.22, 58*u),
                         Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap, gate_hint)
    painter.setPen(QColor(205, 132, 110, round(145*power)))
    painter.setFont(_font(12*u, mono=True, spacing=u))
    connection = {'connecting': 'CLAUDE CONNECTING', 'connected': 'CLAUDE ON'}.get(
        telemetry.get('api_session'), 'CLAUDE OFF')
    painter.drawText(QRectF(right, height*.51, width*.17, 20*u), Qt.AlignmentFlag.AlignLeft, connection)
    # Only fixed state labels and explicitly whitelisted numbers are displayed.
    latency = telemetry.get("first_audio_seconds")
    if isinstance(latency, (int, float)) and not isinstance(latency, bool) and math.isfinite(latency) and latency >= 0:
        painter.drawText(QRectF(right, height*.56, width*.16, 20*u), Qt.AlignmentFlag.AlignLeft,
                         f"FIRST AUDIO  {latency:.2f}s")
    # Jobs can outlive the voice session. Display only bounded counters, never
    # task titles, prompts, tool results, or the conversational wake state.
    painter.setFont(_font(11*u, mono=True, spacing=u))
    painter.setPen(QColor(216, 134, 110, round(170*power)))
    painter.drawText(QRectF(right, height*.615, width*.17, 18*u),
                     Qt.AlignmentFlag.AlignLeft, "BACKGROUND JOBS")
    painter.setFont(_font(13*u, korean=True))
    for index, (key, label) in enumerate((('background_jobs_running', '실행'),
                                        ('background_jobs_queued', '대기'),
                                        ('background_jobs_finished', '종료'))):
        value = telemetry.get(key)
        count = ('999+' if value > 999 else str(value)) if type(value) is int and value >= 0 else '—'
        painter.setPen(QColor(249, 180, 139, round(205*power)))
        painter.drawText(QRectF(right + index*width*.054, height*.642, width*.052, 22*u),
                         Qt.AlignmentFlag.AlignLeft, f"{label} {count}")


def render_scene(painter: QPainter, width: int, height: int, t: float,
                 state="idle", level=0.0, burst=0.0, telemetry=None) -> None:
    """Draw directly on a transparent desktop window; t is controller animation time."""
    if width <= 0 or height <= 0:
        return
    _fonts()
    state = state if state in STATES else "idle"
    level, burst = _unit(level), _unit(burst)
    t = float(t) if isinstance(t, (int, float)) and math.isfinite(t) else 0.0
    telemetry = telemetry if isinstance(telemetry, dict) else {}
    u = min(width/1920, height/1080)
    audio = math.sqrt(level) if state in ("speaking", "listening") else 0.0
    power = {"idle": .84, "listening": .95, "thinking": 1.0,
             "speaking": .97, "paused": .32, "error": .55}[state]
    cx, cy = width*.5, height*.48 + math.sin(t*.7)*height*.006
    base_radius = min(height*.23, width*.2)
    radius = base_radius*(1+.095*audio)
    dpr = round(max(1.0, min(3.0, float(painter.device().devicePixelRatioF()))), 2)
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setOpacity(.65 if state == "paused" else 1)
        painter.drawImage(QPointF(0, 0), _static_hud(width, height, dpr))
        painter.setOpacity(1)
        _glow(painter, cx, cy, radius*1.35, radius*1.35, (155, 13, 19), (23+audio*8)*power)
        _glow(painter, cx, cy, radius*.60, radius*.60, (225, 33, 19), (25+audio*19)*power)
        ground_y = height*.79
        _glow(painter, cx, ground_y, radius*1.75, radius*.25, (192, 18, 20), (22+audio*12)*power)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for ring in range(4):
            rx = base_radius*(1.15+ring*.19)
            ry = base_radius*(.12+ring*.029)
            bounds = QRectF(cx-rx, ground_y-ry, 2*rx, 2*ry)
            painter.setPen(QPen(QColor(222, 46, 35, round((39-ring*4)*power)), max(.5, .7*u)))
            painter.drawEllipse(bounds)
            painter.setPen(QPen(QColor(252, 77+ring*12, 43, round((115+audio*55)*power)), max(.65, 1.15*u)))
            angle = t*(13 if ring%2 else -19)+ring*71
            for offset in (0, 180):
                painter.drawArc(bounds, round((angle+offset)*16), (23+ring*9)*16)
        _draw_core(painter, cx, cy, radius, t, audio, burst, power, u)
        if burst > .005:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for ring in range(2):
                wave = radius*(1.13+burst*.40+ring*.12)
                painter.setPen(QPen(QColor(254, 89+ring*25, 55, round(85*burst*power/(1+ring))), max(.7, u)))
                painter.drawEllipse(QPointF(cx, cy), wave, wave*.94)
        _draw_instruments(painter, width, height, t, state, audio, power, telemetry)

        painter.setPen(QColor(250, 148, 115, round(220*power)))
        painter.setFont(_font(34*u, spacing=12*u))
        painter.drawText(QRectF(width*.32, height*.087, width*.36, 55*u), Qt.AlignmentFlag.AlignCenter, "INA")
        painter.setFont(_font(11*u, spacing=3*u))
        painter.setPen(QColor(221, 129, 104, round(130*power)))
        painter.drawText(QRectF(width*.32, height*.139, width*.36, 22*u), Qt.AlignmentFlag.AlignCenter, "PERSONAL ASSISTANT")
        now = datetime.now().astimezone()
        painter.setFont(_font(23*u, mono=True, spacing=2*u))
        painter.setPen(QColor(231, 149, 122, round(175*power)))
        painter.drawText(QRectF(width*.78, height*.083, width*.145, 32*u), Qt.AlignmentFlag.AlignRight, now.strftime("%H:%M:%S"))
        painter.setFont(_font(11*u, mono=True, spacing=u))
        painter.setPen(QColor(213, 129, 107, round(125*power)))
        painter.drawText(QRectF(width*.78, height*.118, width*.145, 20*u), Qt.AlignmentFlag.AlignRight, now.strftime("%Y . %m . %d"))
        painter.setFont(_font(15*u, korean=True))
        painter.setPen(QColor(230, 168, 143, round(175*power)))
        painter.drawText(QRectF(width*.32, height*.87, width*.36, 35*u), Qt.AlignmentFlag.AlignCenter, STATES[state][1])
    finally:
        painter.restore()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ina procedural desktop preview")
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--state", choices=STATES, default="idle")
    parser.add_argument("--level", type=float, default=0)
    parser.add_argument("--burst", type=float, default=0)
    parser.add_argument("--time", type=float, default=4)
    parser.add_argument("--transparent", action="store_true")
    args = parser.parse_args(argv)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    width, height = max(640, min(3840, args.width)), max(480, min(2160, args.height))
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent if args.transparent else QColor(6, 9, 14))
    painter = QPainter(image)
    try:
        render_scene(painter, width, height, args.time, args.state, args.level, args.burst)
    finally:
        painter.end()
    destination = args.preview.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(destination), "PNG"):
        raise OSError("Could not save desktop preview")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
