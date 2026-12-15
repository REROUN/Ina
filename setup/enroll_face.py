"""Explicit local face enrollment for the wake filter.

Frames are used in memory only. Nothing but feature vectors is written, and
nothing is sent to a service.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from wake.face_identity import DEFAULT_THRESHOLD, FaceIdentity, FaceIdentityError, PROFILE_RELATIVE, _Camera
from core.paths import ROOT

STEPS = (('정면을 바라봐 주세요.', 4),
         ('고개를 왼쪽으로 조금만 돌려 주세요.', 2),
         ('고개를 오른쪽으로 조금만 돌려 주세요.', 2),
         ('평소 모니터를 보는 자세로 편하게 앉아 주세요.', 4))
_MESSAGES = {
    'backend_missing': 'OpenCV가 설치되어 있지 않습니다.',
    'model_missing': '얼굴 모델이 없습니다. 먼저 python -s -m setup.setup_face를 실행해 주세요.',
    'model_mismatch': '얼굴 모델 파일이 올바르지 않습니다. python -s -m setup.setup_face를 다시 실행해 주세요.',
    'model_invalid': '얼굴 모델을 불러오지 못했습니다.',
    'camera_unavailable': '카메라를 열지 못했습니다. 다른 앱이 카메라를 쓰고 있는지 확인해 주세요.',
    'samples_inconsistent': '촬영된 얼굴이 서로 달라 보입니다. 한 사람만, 밝은 곳에서 다시 등록해 주세요.',
    'sample_count_invalid': '얼굴을 충분히 촬영하지 못했습니다. 밝은 곳에서 카메라를 바라보고 다시 시도해 주세요.',
    'profile_missing': '등록된 얼굴이 없습니다.',
    'profile_invalid': '얼굴 등록 정보가 손상됐습니다. 다시 등록해 주세요.',
}


def _settings():
    try:
        return json.loads((ROOT / 'ina_settings.json').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def collect(identity, camera, *, steps=STEPS, step_seconds=8.0, wait=time.sleep, say=print,
            clock=time.monotonic):
    """Capture distinct, single-face samples for each pose. Returns unit vectors."""
    vectors = []
    for prompt, wanted in steps:
        say(prompt)
        wait(1.5)
        taken, hint = 0, None
        deadline = clock() + step_seconds
        while taken < wanted and clock() < deadline:
            frame = camera.read()
            if frame is None:
                wait(0.05)
                continue
            try:
                vector = identity.sample(frame)
            except FaceIdentityError as error:
                if error.reason not in ('no_face', 'multiple_faces', 'embedding_invalid'):
                    raise
                if error.reason != hint:
                    hint = error.reason
                    say('  얼굴이 보이지 않습니다. 카메라를 바라봐 주세요.' if hint == 'no_face' else
                        '  여러 사람이 보입니다. 혼자 있을 때 등록해 주세요.' if hint == 'multiple_faces' else
                        '  얼굴을 다시 비춰 주세요.')
                wait(0.1)
                continue
            vectors.append(vector)
            taken += 1
            say(f'  촬영 {taken}/{wanted}')
            wait(0.35)   # let the pose and exposure change slightly between samples
    return vectors


def consistent(vectors, threshold):
    """Drop views that do not resemble most of the others (turned too far, blurred).

    At least six views and half of the set must agree; a set that disagrees
    more than that is returned unchanged so that enrollment refuses it.
    """
    kept = list(vectors)
    while len(kept) > 3:
        stacked = np.stack(kept)
        similarity = stacked @ stacked.T
        medians = [float(np.median(np.delete(similarity[index], index))) for index in range(len(kept))]
        worst = int(np.argmin(medians))
        if medians[worst] >= threshold:
            break
        del kept[worst]
    return kept if len(kept) >= max(6, (len(vectors) + 1) // 2) else list(vectors)


def enroll(identity, settings):
    camera = _Camera(int(settings.get('camera_index', 0)))
    try:
        for _ in range(8):   # exposure settles during the first frames
            camera.read()
        vectors = collect(identity, camera)
    finally:
        camera.close()
    threshold = float(settings.get('face_threshold') or DEFAULT_THRESHOLD)
    usable = consistent(vectors, threshold)
    if len(usable) < len(vectors):
        print(f'  고개를 많이 돌렸거나 흐린 장면 {len(vectors) - len(usable)}개는 제외했습니다.')
    try:
        result = identity.enroll(usable, threshold)
    except FaceIdentityError as error:
        if error.reason == 'samples_inconsistent' and len(vectors) > 1:
            # Scalar agreement only; helps tell bad lighting from a wrong setting.
            stacked = np.stack(vectors)
            similarity = stacked @ stacked.T
            print('  장면별 일치도:', ' '.join(
                f'{float(np.median(np.delete(similarity[index], index))):.2f}' for index in range(len(vectors))))
        raise
    print(f"얼굴 등록 완료: 샘플 {result['samples']}개. 사진은 저장하지 않았습니다.")
    return 0


def test(identity):
    print('카메라를 바라봐 주세요...')
    outcome = identity.verify()
    labels = {'matched': '일치', 'face_rejected': '등록된 얼굴과 다름', 'no_face': '얼굴이 보이지 않음',
              'camera_unavailable': _MESSAGES['camera_unavailable']}
    print('결과:', labels.get(outcome['reason'], _MESSAGES.get(outcome['reason'], outcome['reason'])),
          '· 점수', outcome.get('score'), '· 프레임', outcome.get('frames'))
    return 0 if outcome['accepted'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description='Ina 얼굴 등록 (사진 저장 없음, 로컬 전용)')
    parser.add_argument('command', choices=('enroll', 'test', 'status', 'remove'))
    args = parser.parse_args(argv)
    settings = _settings()
    # These commands must work before the filter is switched on.
    identity = FaceIdentity({**settings, 'face_verification': True}, ROOT)
    try:
        if args.command == 'enroll':
            return enroll(identity, settings)
        if args.command == 'test':
            return test(identity)
        if args.command == 'remove':
            print('얼굴 등록 정보를 삭제했습니다.' if identity.remove_profile() else '등록된 얼굴이 없습니다.')
            return 0
        status = identity.status()
        print('얼굴 확인 설정:', '켜짐' if settings.get('face_verification') is True else '꺼짐')
        print('등록 상태:', '준비 완료' if status['ready'] else _MESSAGES.get(status['reason'], status['reason']))
        print('등록 파일:', ROOT / PROFILE_RELATIVE)
        return 0 if status['ready'] else 1
    except FaceIdentityError as error:
        print('실패:', _MESSAGES.get(error.reason, error.reason))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
