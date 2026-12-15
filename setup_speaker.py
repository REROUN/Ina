"""Explicit download of the pinned public CAM++ model; no microphone access."""

import argparse
import hashlib
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from speaker_identity import MODEL_RELATIVE, MODEL_SHA256, MODEL_URL

ROOT = Path(__file__).resolve().parent


def check_model(root=None):
    """Read-only check. Never downloads or creates a model directory."""
    destination = Path(root or ROOT).resolve() / MODEL_RELATIVE
    if not destination.is_file():
        return False
    with destination.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == MODEL_SHA256


def prepare_model(root=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    destination = root / MODEL_RELATIVE
    if destination.is_file():
        with destination.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() == MODEL_SHA256:
                return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.onnx.partial')
    digest = hashlib.sha256()
    started, total = time.monotonic(), 0
    try:
        with urlopen(Request(MODEL_URL, headers={'User-Agent': 'Ina-speaker-setup/1.0'}), timeout=20) as response:
            final = urlsplit(response.geturl())
            if final.scheme != 'https' or final.hostname not in {
                'github.com', 'objects.githubusercontent.com', 'release-assets.githubusercontent.com'
            }:
                raise RuntimeError('Unexpected model download destination')
            with temporary.open('wb') as stream:
                while True:
                    if time.monotonic() - started > 180:
                        raise TimeoutError('Speaker model download deadline exceeded')
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 64 * 1024 * 1024:
                        raise RuntimeError('Speaker model exceeded expected size')
                    digest.update(chunk)
                    stream.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError('Speaker model checksum mismatch')
        temporary.replace(destination)
        return destination
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Ina 로컬 화자 모델 준비/검사 (녹음 없음)')
    parser.add_argument('--check', action='store_true', help='기존 모델 체크섬만 검사; 다운로드하지 않음')
    args = parser.parse_args(argv)
    try:
        if args.check:
            valid = check_model()
            print('화자 모델 검사:', '정상' if valid else '모델 없음 또는 체크섬 불일치')
            return 0 if valid else 1
        result = prepare_model(ROOT)
        print('화자 모델 준비 완료:', result)
        print('목소리는 아직 등록하지 않았습니다. 수동 등록: python enroll_voice.py enroll')
        return 0
    except Exception as error:
        print('화자 모델 준비 실패:', type(error).__name__)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
