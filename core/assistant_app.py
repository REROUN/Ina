"""Ina's conversation loop and optional Windows tray. Importing starts nothing."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import threading
import time

from core.desktop_runtime import SingleInstance, is_running, log_exception, run_at_full_speed, setup_logging
from core.claude_client import create_client  # noqa: F401 - dialogue_app takes it from here
from wake.local_wake import Control, LocalWake
from core.paths import ROOT



def load_settings():
    settings = json.loads((ROOT / "ina_settings.json").read_text(encoding="utf-8-sig"))
    if not isinstance(settings.get("wake_phrases"), list) or not settings["wake_phrases"]:
        raise ValueError("wake_phrases must be a nonempty list")
    if not 5 <= float(settings.get("voice_idle_seconds", 120)) <= 3600:
        raise ValueError("voice_idle_seconds must be between 5 and 3600")
    return settings


def conversation_loop(control, settings, logger, *, monitor_only=False, background=False):
    try:
        from conversation.dialogue_app import run_dialogue_loop
        if not monitor_only:
            threading.Thread(target=warm_up, name="ina-warm-up", daemon=True).start()
        return run_dialogue_loop(control, settings, logger, monitor_only=monitor_only, background=background)
    except Exception as error:
        # Without this thread Ina would look awake but never answer.
        log_exception(logger, "Conversation loop stopped", error)
        control.report("conversation", "대화 기능이 멈췄어요. Ina를 다시 시작해 주세요.")


def warm_up():
    """Load the Claude library early: it takes several seconds the first time,
    which would otherwise be spent between the first call and Ina's answer."""
    try:
        importlib.import_module("anthropic.resources.beta.messages")
    except ImportError:
        pass        # reported when the first conversation needs it


def status_snapshot(control):
    return {"pid": os.getpid(), "state": control.status,
            "paused": not control.enabled.is_set(), "sensors": control.sensor_snapshot(),
            "diagnostics": control.metric_snapshot()}


def write_status(control, snapshot=None):
    target = ROOT / "logs" / "status.json"
    snapshot = snapshot or status_snapshot(control)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows refuses the replace while another process (--status, the voice
    # setup tools, an indexer) briefly has the file open; retry a few times.
    for attempt in range(4):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.05)


def tray_icon(control):
    import pystray
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (64, 64), (8, 8, 18, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 56, 56), fill=(24, 24, 180), outline=(65, 105, 255), width=4)
    draw.ellipse((22, 22, 42, 42), fill=(110, 160, 255))

    def activate(icon, item):
        if not control.enabled.is_set():
            control.resume()
        control.text_only = False       # a spoken conversation needs the microphone
        control.request_wake("tray")

    def toggle(icon, item):
        if control.enabled.is_set():
            control.pause()
        else:
            control.resume()
        icon.update_menu()

    def show_status(icon, item):
        summary = control.status + "\n" + "\n".join(f"{k}: {v}" for k, v in control.sensor_snapshot().items())
        icon.notify(summary, "Ina 상태")

    def toggle_visual(icon, item):
        control.visual_visible = not control.visual_visible
        icon.update_menu()

    def preview_visual(icon, item):
        control.visual_visible = True
        control.visual_demo_until = time.monotonic() + 12

    def open_chat(icon, item):
        control.chat_requested = True

    def toggle_text_only(icon, item):
        control.text_only = not control.text_only
        icon.update_menu()

    def quit_app(icon, item):
        control.shutdown()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem(lambda item: "Ina · " + control.status, None, enabled=False),
        pystray.MenuItem("글자로 대화 (Ctrl+Alt+I)", open_chat, default=True),
        pystray.MenuItem("음성으로 대화 시작", activate),
        pystray.MenuItem("마이크 끄기(글자 전용)", toggle_text_only, checked=lambda item: control.text_only),
        pystray.MenuItem("감지 일시 정지", toggle, checked=lambda item: not control.enabled.is_set()),
        pystray.MenuItem("감지 상태 확인", show_status),
        pystray.MenuItem("배경 애니메이션 표시", toggle_visual, checked=lambda item: control.visual_visible),
        pystray.MenuItem("움직임 미리보기", preview_visual),
        pystray.MenuItem("Ina 완전히 종료", quit_app),
    )
    return pystray.Icon("Ina", image, "Ina · 로컬 감지", menu)


def check_setup():
    failed = False
    for module in ("anthropic", "dotenv", "numpy", "sounddevice", "webrtcvad", "pywebrtc_audio", "faster_whisper",
                   "mediapipe", "cv2", "pystray", "PIL", "PySide6.QtWidgets", "playwright", "sherpa_onnx",
                   "reportlab", "pypdf", "docx", "openpyxl", "pptx", "lxml"):
        try:
            importlib.import_module(module)
            print(f"{module}: OK")
        except Exception as error:
            print(f"{module}: {type(error).__name__}: {error}")
            failed = True
    from setup.setup_models import main as check_models
    if check_models(["--check"]) != 0:
        failed = True
    settings = load_settings()
    if settings.get('wake_confirmation_model', 'base') == 'small':
        from setup.setup_wake_confirmation import main as check_wake_model
        if check_wake_model(['--check']) != 0:
            failed = True
    if settings.get('speaker_verification', False):
        from setup.setup_speaker import main as check_speaker_model
        if check_speaker_model(['--check']) != 0:
            failed = True
        from wake.speaker_identity import get_speaker_verifier
        status = get_speaker_verifier(settings).status()
        print('speaker_profile:', status['reason'])
        if status['reason'] == 'profile_missing':
            print('본인 목소리 등록 필요: python -s -m setup.enroll_voice enroll')
    if settings.get('face_verification', False) is True:
        from setup.setup_face import main as check_face_model
        if check_face_model(['--check']) != 0:
            failed = True
        from wake.face_identity import get_face_verifier
        status = get_face_verifier(settings).status()
        print('face_profile:', status['reason'])
        if status['reason'] == 'profile_missing':
            print('얼굴 등록 필요: python -s -m setup.enroll_face enroll')
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ina local wake assistant")
    parser.add_argument("--background", action="store_true", help="Run with a Windows tray icon")
    parser.add_argument("--paused", action="store_true", help="Start with camera/microphone monitoring off")
    parser.add_argument("--monitor-only", action="store_true", help="Test local sensors without any API calls")
    parser.add_argument("--duration", type=float, help="Exit after this many seconds (for local checks)")
    parser.add_argument("--check", action="store_true", help="Check packages/models without opening devices")
    parser.add_argument("--status", action="store_true", help="Show current process status")
    commands = parser.add_mutually_exclusive_group()
    for command in ("wake", "pause", "resume", "stop", "demo", "chat"):
        commands.add_argument("--" + command, action="store_true", help="Send a local command to running Ina")
    args = parser.parse_args(argv)
    for command in ("wake", "pause", "resume", "stop", "demo", "chat"):
        if getattr(args, command):
            from core.control_events import signal
            success = signal(ROOT, command)
            print("Ina command sent:" if success else "Ina is not running:", command)
            return 0 if success else 1
    if args.check:
        return check_setup()
    if args.status:
        running = is_running(ROOT)
        print("Ina running:", running)
        status = ROOT / "logs" / "status.json"
        if running and status.exists():
            print(status.read_text(encoding="utf-8"))
        return 0
    # pythonw has no standard output. Discard console messages, never record transcripts.
    if args.background:
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")
    logger = setup_logging(ROOT, background=args.background)
    with SingleInstance(ROOT) as instance:
        if not instance.acquired:
            logger.info("Ina already running; second instance skipped")
            return 0
        settings = load_settings()
        from core.control_events import CommandEvents
        commands = CommandEvents(ROOT)
        control = Control()
        control.chat_speak = settings.get("chat_speak", False) is True
        control.text_only = settings.get("text_only", False) is True
        # The two chat switches are remembered between runs (nothing else is).
        ui_state = ROOT / "runtime" / "ui_state.json"
        try:
            remembered = json.loads(ui_state.read_text(encoding="utf-8"))
            if isinstance(remembered, dict):
                control.chat_speak = remembered.get("chat_speak", control.chat_speak) is True
                control.text_only = remembered.get("text_only", control.text_only) is True
        except (OSError, ValueError):
            pass
        saved_ui = [(control.chat_speak, control.text_only)]
        if args.paused:
            control.pause()
        else:
            control.standby()
        sensors = LocalWake(settings, control, ROOT)
        icon = tray_icon(control) if args.background else None
        sensors.start()
        conversation = threading.Thread(
            target=conversation_loop, args=(control, settings, logger),
            kwargs={"monitor_only": args.monitor_only, "background": args.background}, daemon=True,
        )
        conversation.start()
        started = time.monotonic()

        def maintain():
            written, written_at = None, float("-inf")
            while not control.stop.is_set():
                for command in commands.poll():
                    if command == "stop":
                        control.shutdown()
                    elif command == "wake":
                        if not control.enabled.is_set():
                            control.resume()
                        control.text_only = False       # as in the tray menu
                        control.request_wake("manual")
                    elif command == "pause":
                        control.pause()
                    elif command == "resume":
                        control.resume()
                    elif command == "demo":
                        control.visual_visible = True
                        control.visual_demo_until = time.monotonic() + 12
                    elif command == "visual":
                        control.visual_visible = not control.visual_visible
                    elif command == "chat":
                        control.chat_requested = True
                # The microphone level moves all the time. Write the file at once
                # for real changes, otherwise only often enough to show that Ina
                # is alive (the voice setup tool allows 5 seconds).
                snapshot = status_snapshot(control)
                notable = {**snapshot, "diagnostics": {key: value for key, value in snapshot["diagnostics"].items()
                                                       if key != "microphone_rms"}}
                if notable != written or time.monotonic() - written_at >= 2:
                    try:
                        write_status(control, snapshot)
                        written, written_at = notable, time.monotonic()
                    except OSError as error:
                        log_exception(logger, "Status file update failed", error)
                if (control.chat_speak, control.text_only) != saved_ui[0]:
                    saved_ui[0] = (control.chat_speak, control.text_only)
                    try:
                        ui_state.parent.mkdir(parents=True, exist_ok=True)
                        ui_state.write_text(json.dumps({"chat_speak": saved_ui[0][0], "text_only": saved_ui[0][1]}),
                                            encoding="utf-8")
                    except OSError:
                        pass
                if args.duration is not None and time.monotonic() - started >= args.duration:
                    control.shutdown()
                    break
                control.stop.wait(0.5)
            if icon is not None:
                icon.stop()

        maintenance = threading.Thread(target=maintain, name="ina-status", daemon=True)
        logger.info("Ina started (%s)", "monitor-only" if args.monitor_only else "assistant")
        # Listening and transcription run on the CPU; keep Windows from parking
        # this background process on its slow cores.
        run_at_full_speed()
        if settings.get("voice_engine") == "ming" and not args.monitor_only:
            # The local voice model takes a moment to load; begin now so it is
            # ready before the first answer.
            from voice import speech_synth
            if not speech_synth.start_ming(settings):
                logger.error("Local voice model could not be started")
        try:
            if icon is not None:
                def ready(tray):
                    if control.stop.is_set():
                        tray.stop()
                        return
                    tray.visible = True
                    maintenance.start()
                if settings.get("visual_enabled", True):
                    from screen.desktop_visual import run_visual
                    run_visual(control, settings, icon, maintenance, logger)
                else:
                    icon.run(setup=ready)
            else:
                maintenance.start()
                import msvcrt
                ways = ["'이나'"] if settings.get("wake_voice", True) else []
                ways += ["오른손 들기"] if settings.get("wake_motion", True) else []
                ways += ["박수 두 번"] if settings.get("wake_clap", True) else []
                print("Ina 대기: " + " / ".join(ways + ["Enter"]))
                print("Tab: 텍스트 대화 · P: 감지 일시 정지/재개 · Ctrl+C: Ina 완전히 종료")
                while not control.stop.is_set():
                    if msvcrt.kbhit():
                        key = msvcrt.getwch()
                        if key in ("\x00", "\xe0"):
                            msvcrt.getwch()
                        elif key.lower() == "p":
                            control.pause() if control.enabled.is_set() else control.resume()
                            print(control.status)
                        elif key == "\r":
                            control.request_wake("keyboard")
                        elif key == "\t" and not control.awake.is_set():
                            was_enabled = control.enabled.is_set()
                            control.pause()
                            text = input("\n메시지: ").strip()
                            if text:
                                control.resume()
                                control.request_wake(("text", text))
                            elif was_enabled:
                                control.resume()
                    control.stop.wait(0.05)
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            control.shutdown()
            sensors.close()
            # The dialogue owner cancels/joins background jobs before closing
            # their shared browser transport. Voice standby never gets here.
            conversation.join(timeout=75)
            if maintenance.ident is not None:
                maintenance.join(timeout=1)
            commands.close()
            if settings.get("voice_engine") == "ming":
                from voice import speech_synth
                speech_synth.stop_ming()
            control.status = "종료"
            try:
                write_status(control)
            except OSError as error:
                log_exception(logger, "Final status update failed", error)
            logger.info("Ina stopped")
    return 0
