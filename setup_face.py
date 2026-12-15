"""Explicit download of the pinned public face models; no camera access."""

import argparse
import hashlib
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from face_identity import MODELS

ROOT = Path(__file__).resolve().parent
_HOSTS = frozenset({'github.com', 'media.githubusercontent.com', 'raw.githubusercontent.com',
                    'objects.githubusercontent.com', 'release-assets.githubusercontent.com'})


def _valid(path, digest):
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == digest


def check_models(root=None):
    """Read-only check. Never downloads or creates a model directory."""
    root = Path(root or ROOT).resolve()
    return all(_valid(root / relative, digest) for relative, _, digest, _ in MODELS)


def _download(url, destination, expected, limit):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.onnx.partial')
    digest = hashlib.sha256()
    started, total = time.monotonic(), 0
    try:
        with urlopen(Request(url, headers={'User-Agent': 'Ina-face-setup/1.0'}), timeout=20) as response:
            final = urlsplit(response.geturl())
            if final.scheme != 'https' or final.hostname not in _HOSTS:
                raise RuntimeError('Unexpected model download destination')
            with temporary.open('wb') as stream:
                while True:
                    if time.monotonic() - started > 300:
                        raise TimeoutError('Face model download deadline exceeded')
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        raise RuntimeError('Face model exceeded expected size')
                    digest.update(chunk)
                    stream.write(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError('Face model checksum mismatch')
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_models(root=None):
    root = Path(root or ROOT).resolve()
    prepared = []
    for relative, url, digest, limit in MODELS:
        destination = root / relative
        if not _valid(destination, digest):
            _download(url, destination, digest, limit)
        prepared.append(destination)
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description='Ina 로컬 얼굴 모델 준비/검사 (카메라 사용 없음)')
    parser.add_argument('--check', action='store_true', help='기존 모델 체크섬만 검사; 다운로드하지 않음')
    args = parser.parse_args(argv)
    try:
        if args.check:
            valid = check_models()
            print('얼굴 모델 검사:', '정상' if valid else '모델 없음 또는 체크섬 불일치')
            return 0 if valid else 1
        for path in prepare_models(ROOT):
            print('얼굴 모델 준비 완료:', path)
        print('얼굴은 아직 등록하지 않았습니다. 수동 등록: python -s enroll_face.py enroll')
        return 0
    except Exception as error:
        print('얼굴 모델 준비 실패:', type(error).__name__)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
