"""Manual owner voice enrollment. Recording requires an explicit Enter each time."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

from wake.speaker_identity import SpeakerIdentity, SpeakerIdentityError, _normalized_wake_phrase
from voice.local_speech import get_local_recognizer
from wake.local_wake import speaker_guarded_wake_candidate
from core.paths import ROOT


PROMPTS = (
    '헤이 이나. 오늘 해야 할 일을 정리하고 내일 날씨를 알려 줘. 지금은 내 목소리를 등록하고 있어.',
    '이나야. 컴퓨터에서 작업을 시작할 거야. 필요한 내용을 찾아보고 결과를 간단하게 설명해 줘.',
    '헤이 이나. 평소 말하는 목소리로 천천히 이야기하고 있어. 이제 잠시 쉬고 다시 대화를 이어 가자.',
    '이나, 오늘 작업할 프로젝트를 함께 살펴보자. 내가 요청한 내용을 듣고 필요한 부분부터 도와주면 돼.',
    '지금은 책상에 앉아서 편하게 말하고 있어. 이나, 앞으로도 이렇게 자연스러운 목소리로 너를 부를 거야.',
    '이나', '이나', '이나', '이나', '이나',
)
LONG_SAMPLE_COUNT = 5
SAMPLE_COUNT = len(PROMPTS)
VOICE_STYLES = (
    ('normal', '평소 목소리', '편한 평소 목소리로 말해 주세요.'),
    ('deep', '낮고 굵은 목소리', '실제로 이나를 부를 때 사용하는 낮고 굵은 목소리로 말해 주세요.'),
    ('dark', '어두운 목소리', '실제로 사용하는 나지막하고 어두운 톤으로 말해 주세요.'),
)

ERROR_MESSAGES = {
    'speech_too_short': '실제 말소리가 최소 3초 필요합니다. 이름만 부르지 말고 마이크 가까이에서 8초 동안 문장을 계속 읽어 주세요.',
    'audio_too_quiet': '녹음된 목소리가 너무 작습니다. 마이크를 가까이 두거나 Windows 마이크 입력 볼륨을 올려 주세요.',
    'audio_clipped': '마이크 소리가 너무 큽니다. 입력 볼륨을 낮추거나 마이크에서 조금 떨어져 주세요.',
    'recording_overflow': '녹음 중 일부 소리가 누락되었습니다. 다른 녹음 앱을 닫고 다시 시도해 주세요.',
    'enrollment_inconsistent': '녹음한 목소리 특징이 충분히 일치하지 않습니다. 같은 거리와 평소 목소리로 다시 읽어 주세요.',
    'wake_enrollment_inconsistent': '짧은 호출 목소리가 아직 일정하게 확인되지 않습니다. 평소 부르는 거리와 목소리로 다시 불러 주세요.',
    'wrong_wake_phrase': '이번 녹음은 “이나” 한 단어만 필요합니다. 긴 문장이나 반복 없이 한 번만 불러 주세요.',
    'wake_phrase_unclear': '호출어를 또렷하게 확인하지 못했습니다. “이나”를 평소 목소리로 한 번만 다시 불러 주세요.',
    'style_enrollment_required': '음색별 등록은 python -s -B -m setup.enroll_voice enroll-styles 명령으로 진행해 주세요.',
    'invalid_embedding': '음성 특징을 계산하지 못했습니다. 실제 말소리가 마이크에 들어오는지 확인해 주세요.',
    'model_missing': '화자 모델이 없습니다. python -s -m setup.setup_speaker 로 먼저 준비해 주세요.',
    'model_mismatch': '화자 모델 검증에 실패했습니다. python -s -m setup.setup_speaker 로 다시 준비해 주세요.',
    'backend_missing': '화자 모델 실행 라이브러리가 없습니다. Ina 가상환경에서 실행했는지 확인해 주세요.',
    'assistant_status_unavailable': '실행 중인 Ina 상태를 확인하지 못했습니다. Ina를 종료한 뒤 등록해 주세요.',
    'assistant_pause_failed': 'Ina의 마이크 사용을 일시 정지하지 못했습니다. Ina를 종료한 뒤 등록해 주세요.',
}
RETRYABLE_SAMPLE_ERRORS = {'speech_too_short', 'audio_too_quiet', 'audio_clipped',
                           'recording_overflow', 'invalid_embedding', 'wrong_wake_phrase', 'wake_phrase_unclear'}


def _diagnostic(stage, error_code=None, clip_index=None, quality=None, *, clip_total=SAMPLE_COUNT, voice_style=None):
    """Fixed metadata only: never record audio, prompts, vectors or exceptions."""
    error_code = error_code if isinstance(error_code, str) and re.fullmatch(r'[A-Za-z_]{1,64}', error_code) else None
    payload = {'stage': stage, 'error_code': error_code, 'clip_index': clip_index, 'clip_total': clip_total,
               'updated_at': datetime.now(timezone.utc).isoformat()}
    if voice_style in tuple(style[0] for style in VOICE_STYLES):
        payload['voice_style'] = voice_style
    if isinstance(quality, dict):
        measurements = {name: round(float(quality[name]), 5)
                        for name in ('duration_seconds', 'voiced_seconds', 'rms', 'clipped_fraction')
                        if type(quality.get(name)) in (int, float) and math.isfinite(quality[name])
                        and 0 <= quality[name] <= 120}
        if measurements:
            payload['quality'] = measurements
    destination = ROOT / 'logs' / 'voice-enrollment-status.json'
    temporary = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=destination.parent,
                                         prefix='.enrollment-status-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False)
        os.replace(temporary, destination)
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _explain(reason, *, short=False, style=None):
    if short and reason == 'speech_too_short':
        print(f'호출 소리가 너무 짧거나 작습니다. {style[1] if style else "평소 목소리"}로 “이나”를 또렷하게 한 번 불러 주세요.')
    elif style and reason in ('enrollment_inconsistent', 'wake_enrollment_inconsistent'):
        print(f'{style[1]} 녹음끼리 아직 일정하게 확인되지 않습니다. 이 음색을 유지해서 다시 녹음해 주세요.')
    elif style and reason == 'wake_phrase_unclear':
        print(f'호출어를 확인하지 못했습니다. {style[1]}로 “이나”를 한 번만 다시 불러 주세요.')
    else:
        print(ERROR_MESSAGES.get(reason, '등록을 완료하지 못했습니다. 아래 오류 코드를 확인해 주세요.'))
    print('오류 코드:', reason)


def _check_wake_recording(recognizer, pcm):
    if recognizer is None:
        raise SpeakerIdentityError('model_missing')
    result = recognizer.transcribe(pcm, sample_rate=16000, language='ko')
    if result.get('reason') in ('model_missing', 'model_load_error', 'recognition_error', 'cancelled'):
        raise SpeakerIdentityError(result['reason'])
    if _normalized_wake_phrase(result.get('text')) != '이나':
        raise SpeakerIdentityError('wrong_wake_phrase' if result.get('text') else 'wake_phrase_unclear')
    if not (result.get('accepted') is True or speaker_guarded_wake_candidate(result, ['이나'])):
        raise SpeakerIdentityError('wake_phrase_unclear')


def _capture_sample(verifier, device, index, *, recognizer=None, wake_only=False,
                    display_index=None, clip_total=None, style=None):
    previous_reason, previous_quality = None, None
    short = index >= LONG_SAMPLE_COUNT
    total = SAMPLE_COUNT - LONG_SAMPLE_COUNT if wake_only else SAMPLE_COUNT
    number = index - LONG_SAMPLE_COUNT + 1 if wake_only else index + 1
    if display_index is not None:
        number = display_index + 1
    if clip_total is not None:
        total = clip_total
    def report(stage, error_code=None, quality=None):
        _diagnostic(stage, error_code, number, quality, clip_total=total,
                    voice_style=style[0] if style else None)
    while True:
        if style:
            print(f'\n음색: {style[1]} · {style[2]}')
        if short:
            print(f'\n{number}/{total} · 이번 녹음은 한 단어입니다:  이나')
            print('3초 안에 위 음색으로 “이나”를 한 번만 불러 주세요.' if style else
                  '3초 안에 평소처럼 “이나”를 한 번만 불러 주세요.')
            print('문장을 덧붙이거나 반복하지 말고, 부른 뒤에는 조용히 기다려 주세요.')
        else:
            print(f'\n{number}/{total} · 8초 동안 {"위 음색으로" if style else "평소 목소리로"} 다음 문장을 읽어 주세요.\n{PROMPTS[index]}')
        report('awaiting_recording', previous_reason, previous_quality)
        answer = input('준비되면 Enter를 누르세요. 취소는 q 또는 Ctrl+C: ')
        if answer.strip().lower() == 'q':
            raise KeyboardInterrupt
        print('지금 말씀해 주세요...')
        report('recording')
        result = None
        try:
            pcm = _record(device, seconds=3) if short else _record(device)
            report('checking_sample')
            result = (verifier.assess_sample(pcm, sample_rate=16000, kind='wake') if short
                      else verifier.assess_sample(pcm, sample_rate=16000))
            if not isinstance(result, dict) or result.get('accepted') is not True:
                raise SpeakerIdentityError(result.get('reason', 'invalid_embedding') if isinstance(result, dict) else 'invalid_embedding')
            if short:
                report('checking_phrase')
                _check_wake_recording(recognizer, pcm)
        except SpeakerIdentityError as error:
            previous_reason, previous_quality = error.reason, result
            report('sample_rejected', error.reason, result)
            if error.reason not in RETRYABLE_SAMPLE_ERRORS:
                raise
            _explain(error.reason, short=short, style=style)
            if isinstance(result, dict) and type(result.get('voiced_seconds')) in (int, float):
                print(f'감지된 말소리: {result["voiced_seconds"]:.2f}초 / 필요: {0.45 if short else 3.0}초 이상')
            print(f'{number}번째 녹음만 다시 진행합니다. 앞서 통과한 녹음은 유지됩니다.')
            continue
        report('sample_accepted')
        print('녹음 확인 완료.')
        return pcm


def _pause_ina(root):
    from core.desktop_runtime import is_running
    from core.control_events import signal
    if not is_running(root):
        return False
    status_path = root / 'logs' / 'status.json'
    try:
        stat = status_path.stat()
        if stat.st_size > 65536 or time.time() - stat.st_mtime > 5:
            raise ValueError('Stale status')
        status = json.loads(status_path.read_text(encoding='utf-8'))
        if not isinstance(status, dict) or type(status.get('paused')) is not bool:
            raise ValueError('Invalid status')
    except (OSError, ValueError):
        raise SpeakerIdentityError('assistant_status_unavailable') from None
    if status['paused']:
        return False
    if not signal(root, 'pause'):
        raise SpeakerIdentityError('assistant_pause_failed')
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            current_stat = status_path.stat()
            if current_stat.st_size <= 65536 and current_stat.st_mtime_ns > stat.st_mtime_ns:
                current = json.loads(status_path.read_text(encoding='utf-8'))
                if current.get('paused') is True:
                    # The capture loop releases its stream after a bounded 20ms
                    # read. The Enter prompt adds a further explicit user boundary.
                    time.sleep(.25)
                    return True
        except (OSError, ValueError, AttributeError):
            pass
        time.sleep(.05)
    # We requested pause but cannot establish its state; do not record or guess.
    raise SpeakerIdentityError('assistant_pause_failed')


def _record(device, seconds=8):
    import sounddevice as sd
    import numpy as np
    frames = []
    with sd.RawInputStream(device=device, samplerate=16000, channels=1, dtype='int16', blocksize=320) as stream:
        for frame_index in range(seconds * 50):
            data, overflowed = stream.read(320)
            if overflowed:
                raise SpeakerIdentityError('recording_overflow')
            frames.append(bytes(data))
            if (frame_index + 1) % 10 == 0:
                samples = np.frombuffer(data, dtype='<i2').astype(np.float32) / 32768.0
                level = min(20, round(float(np.sqrt(np.mean(samples * samples))) * 200))
                remaining = max(0, seconds - (frame_index + 1) / 50)
                print(f'\r남은 시간 {remaining:3.1f}초 · 마이크 [{"#" * level}{"." * (20 - level)}]', end='', flush=True)
    print()
    return b''.join(frames)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Ina 로컬 목소리 등록: 인증 수단이 아닌 화자 필터입니다.')
    subcommands = parser.add_subparsers(dest='command', required=True)
    subcommands.add_parser('status', help='등록 상태만 확인 (녹음 없음)')
    enrollment = subcommands.add_parser('enroll', help='10회 등록: 문장 5회 + 짧은 호출 5회; 원본 음성은 저장하지 않음')
    enrollment.add_argument('--device', type=int)
    wake_enrollment = subcommands.add_parser('enroll-wake', help='문장 등록은 유지하고 “이나”만 5회 다시 등록')
    wake_enrollment.add_argument('--device', type=int)
    style_enrollment = subcommands.add_parser('enroll-styles', help='처음부터 30회 등록: 평소·굵은·어두운 음색 각각 10회')
    style_enrollment.add_argument('--device', type=int)
    args = parser.parse_args(argv)
    if args.command == 'status':
        settings = json.loads((ROOT / 'ina_settings.json').read_text(encoding='utf-8-sig'))
        verifier = SpeakerIdentity(settings, ROOT)
        print(json.dumps(verifier.status(), ensure_ascii=False))
        return 0
    paused_here = False
    recordings = []
    wake_only = args.command == 'enroll-wake'
    multi_style = args.command == 'enroll-styles'
    offset = LONG_SAMPLE_COUNT if wake_only else 0
    total = SAMPLE_COUNT * len(VOICE_STYLES) if multi_style else SAMPLE_COUNT - offset
    def report(stage, error_code=None, clip_index=None):
        _diagnostic(stage, error_code, clip_index, clip_total=total)
    report('starting')
    try:
        settings = json.loads((ROOT / 'ina_settings.json').read_text(encoding='utf-8-sig'))
        verifier = SpeakerIdentity(settings, ROOT)
        threshold = float(settings.get('speaker_threshold', .60))
        if not .30 <= threshold <= .95:
            raise SpeakerIdentityError('invalid_enrollment')
        verifier._backend()  # Validate dependencies/model before asking for speech.
        if wake_only and verifier.status().get('ready') is not True:
            raise SpeakerIdentityError('profile_missing')
        recognizer = get_local_recognizer(settings, ROOT)
        if not recognizer.prepare():
            raise SpeakerIdentityError('model_load_error')
        print('내 목소리 필터를 등록합니다. 잡음이나 짧은 말에서는 오인식할 수 있으며 보안 인증 기능이 아닙니다.')
        print('원본 녹음은 메모리에서만 사용하고, 음성 특징 프로필만 이 PC에 저장합니다.')
        print('이어폰을 사용하고 다른 사람의 말이나 재생 중인 소리를 멈춰 주세요.')
        if multi_style:
            print('처음부터 총 30회 등록합니다: 평소 목소리 10회, 낮고 굵은 목소리 10회, 어두운 목소리 10회.')
            print('각 음색의 처음 5회는 문장, 다음 5회는 “이나” 한 단어입니다.')
            print('각 화면의 음색과 문장/한 단어 안내를 확인하고 Enter를 눌러 주세요.')
        else:
            print('기존 문장 등록은 유지합니다. 지금은 “이나” 한 단어만 총 5회 녹음합니다.' if wake_only else
                  '총 10회입니다. 처음 5회는 문장, 다음 5회는 짧게 “이나”만 부릅니다.')
        print('평소 이나를 부르는 자리와 마이크 거리에서 진행해 주세요.')
        print('녹음 내용과 목소리 비교가 모두 통과해야 새 등록을 저장합니다.')
        report('pausing_assistant')
        paused_here = _pause_ina(ROOT)
        device = args.device if args.device is not None else settings.get('microphone_device', 1)
        def capture(index):
            if multi_style:
                return _capture_sample(verifier, device, index % SAMPLE_COUNT, recognizer=recognizer,
                                       display_index=index, clip_total=total, style=VOICE_STYLES[index // SAMPLE_COUNT])
            return _capture_sample(verifier, device, index + offset, recognizer=recognizer, wake_only=wake_only)
        for index in range(total):
            recordings.append(capture(index))
        while True:
            report('checking_consistency')
            assessment = (verifier.assess_multistyle_enrollment(recordings, sample_rate=16000, threshold=threshold) if multi_style else
                          verifier.assess_wake_enrollment(recordings, sample_rate=16000) if wake_only else
                          verifier.assess_enrollment(recordings[:LONG_SAMPLE_COUNT], sample_rate=16000,
                                                    threshold=threshold, wake_recordings=recordings[LONG_SAMPLE_COUNT:]))
            if not isinstance(assessment, dict):
                raise SpeakerIdentityError('assessment_error')
            if assessment.get('accepted') is True:
                report('saving_profile')
                result = (verifier.enroll_multistyle(recordings, sample_rate=16000, threshold=threshold) if multi_style else
                          verifier.enroll_wake(recordings, sample_rate=16000) if wake_only else
                          verifier.enroll(recordings[:LONG_SAMPLE_COUNT], sample_rate=16000,
                                          threshold=threshold, wake_recordings=recordings[LONG_SAMPLE_COUNT:]))
                if not isinstance(result, dict) or result.get('enrolled') is not True:
                    raise SpeakerIdentityError('profile_save_failed')
                break
            reason = assessment.get('reason', 'assessment_error')
            if reason not in ('enrollment_inconsistent', 'wake_enrollment_inconsistent'):
                raise SpeakerIdentityError(reason)
            retry_index = assessment.get('retry_index')
            report('consistency_rejected', reason,
                   retry_index + 1 if type(retry_index) is int and 0 <= retry_index < total else None)
            retry_style = next((style for style in VOICE_STYLES if style[0] == assessment.get('style')), None) if multi_style else None
            _explain(reason, style=retry_style)
            if type(retry_index) is int and 0 <= retry_index < total:
                print(f'{retry_index + 1}번째 녹음을 다시 확인합니다. 다른 녹음은 유지됩니다.')
                recordings[retry_index] = capture(retry_index)
            else:
                answer = input(f'다시 녹음할 번호 1~{total}, 전체 재녹음은 Enter, 취소는 q: ').strip().lower()
                if answer == 'q':
                    raise KeyboardInterrupt
                if answer in tuple(str(number) for number in range(1, total + 1)):
                    index = int(answer) - 1
                    recordings[index] = capture(index)
                elif not answer:
                    for index in range(total):
                        recordings[index] = capture(index)
        report('complete')
        print('30회 음색별 목소리 등록과 호출 검증 완료. 다음 음성부터 새 프로필을 적용합니다.' if multi_style else
              '짧은 호출 등록과 검증 완료. 다음 음성부터 새 프로필을 적용합니다.' if wake_only else
              '10회 목소리 등록과 짧은 호출 검증 완료. 다음 음성부터 새 프로필을 적용합니다.')
        print('이제 “이나”라고 불러 실제 음성 응답까지 확인해 주세요.')
        return 0 if result['enrolled'] else 1
    except (KeyboardInterrupt, EOFError):
        report('cancelled', 'cancelled')
        print('\n등록을 취소했습니다. 기존 프로필은 유지됩니다.')
        return 1
    except SpeakerIdentityError as error:
        report('failed', error.reason)
        _explain(error.reason)
        return 1
    except Exception as error:
        report('failed', type(error).__name__)
        print('등록하지 못했습니다:', type(error).__name__)
        return 1
    finally:
        recordings.clear()
        if paused_here:
            from core.control_events import signal
            try:
                resumed = signal(ROOT, 'resume')
            except OSError:
                resumed = False
            if not resumed:
                print('Ina 자동 재개에 실패했습니다. 트레이 메뉴에서 재개해 주세요.')


def run_cli(argv=None):
    result = main(argv)
    if result and sys.stdin is not None and sys.stdin.isatty():
        try:
            input('\n위 안내를 확인해 주세요. Enter를 누르면 창이 닫힙니다: ')
        except (KeyboardInterrupt, EOFError):
            pass
    return result


if __name__ == '__main__':
    raise SystemExit(run_cli())
