"""Qt main loop for Ina's transparent desktop particle layer."""

import math
import threading
import time

from core.desktop_runtime import log_exception


def run_visual(control, settings, icon, maintenance, logger):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from screen.digital_desktop import DigitalDesktopWidget
    from screen.desktop_layer import attach_to_desktop, detach_from_desktop, is_covered, keep_at_bottom

    app = QApplication.instance() or QApplication(["Ina"])
    app.setQuitOnLastWindowClosed(False)

    def snapshot():
        current = control.visual_snapshot()
        current['telemetry'] = control.metric_snapshot()
        now = time.monotonic()
        if now > current['telemetry'].get('wake_feedback_until', 0):
            current['telemetry']['wake_gate_status'] = 'idle'
        if current["demo_until"] > now:
            elapsed = 12 - (current["demo_until"] - now)
            if elapsed < 2:
                current.update(state="idle", level=0, activation=0)
            elif elapsed < 4:
                current.update(state="listening", level=0, activation=current["demo_until"] - 10)
            elif elapsed < 6:
                current.update(state="thinking", level=0)
            else:
                level = (0.25 + 0.6 * abs(math.sin(elapsed * 5.3))) * (0.5 + 0.5 * abs(math.sin(elapsed * 1.8)))
                current.update(state="speaking", level=level)
        return current

    screen = app.primaryScreen().availableGeometry()
    orb = DigitalDesktopWidget(snapshot, {'fps': settings.get('visual_fps', 30),
                                         'idle_fps': settings.get('visual_idle_fps', 20)})
    # A desktop-sized ordinary tool window, not an exclusive/fullscreen app.
    orb.setGeometry(screen)
    orb.setWindowTitle("Ina Particle Core")

    def fit_desktop(*args):
        primary = app.primaryScreen()
        if primary is not None:
            orb.setGeometry(primary.availableGeometry())

    def watch_screen(new_screen):
        new_screen.availableGeometryChanged.connect(fit_desktop)
        fit_desktop()

    for monitored in app.screens():
        monitored.availableGeometryChanged.connect(fit_desktop)
    app.screenAdded.connect(watch_screen)
    app.primaryScreenChanged.connect(fit_desktop)
    orb.show()
    hwnd = int(orb.winId())
    orb.covered = lambda: is_covered(hwnd)
    placement = {"attached": False, "failures": 0, "last_attempt": 0.0}

    def position_orb():
        placement["last_attempt"] = time.monotonic()
        try:
            if placement["attached"]:
                keep_at_bottom(hwnd)
            else:
                attach_to_desktop(hwnd)
                placement["attached"] = True
            placement["failures"] = 0
            control.report("visual", "전체 바탕화면 입자 구체 표시 중")
        except (OSError, ValueError) as error:
            # Windows may refuse the first try while other windows are still
            # opening; that passes by itself and is worth a log line only if not.
            placement["failures"] += 1
            if placement["failures"] == 3:
                log_exception(logger, "Desktop placement failed", error)
            orb.hide()
            control.report("visual", "바탕화면 배치를 다시 시도하고 있어요.")

    position_orb()

    def ready(tray):
        if control.stop.is_set():
            tray.stop()
            return
        tray.visible = True
        maintenance.start()

    def run_tray():
        try:
            icon.run(setup=ready)
        except Exception as error:
            log_exception(logger, "Tray failed", error)
        finally:
            control.shutdown()

    tray_thread = threading.Thread(target=run_tray, name="ina-tray", daemon=True)
    tray_thread.start()
    from screen.chat_window import create_chat_window, watch_hotkey
    chat = create_chat_window(control, settings)
    hotkey = settings.get("chat_hotkey", "ctrl+alt+i")
    if hotkey and not watch_hotkey(hotkey, lambda: setattr(control, "chat_requested", True)):
        control.report("chat", "글자 대화 단축키를 등록하지 못했습니다(다른 프로그램이 사용 중일 수 있어요).")

    def refresh():
        if control.stop.is_set():
            app.quit()
            return
        if control.chat_requested:
            control.chat_requested = False
            chat.open_chat()
        desired = control.visual_visible
        now = time.monotonic()
        if not desired:
            orb.hide()
        elif now - placement["last_attempt"] > (5 if placement["failures"] > 3 else 1):
            orb.show()
            position_orb()
        title = "Ina · " + control.status
        if icon.title != title:         # every assignment is a call to the Windows shell
            icon.title = title

    timer = QTimer()
    timer.timeout.connect(refresh)
    timer.start(100)
    try:
        app.exec()
    finally:
        timer.stop()
        control.shutdown()
        icon.stop()
        tray_thread.join(timeout=2)
        try:
            detach_from_desktop(hwnd)
        except (OSError, ValueError) as error:
            log_exception(logger, "Desktop detach failed", error)
        finally:
            chat.timer.stop()
            chat.hide()
            orb.close()
