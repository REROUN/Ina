"""Install Ina's local wake models; importing this module never downloads files.

Run ``python -s -m setup.setup_models`` once, or ``python -s -m setup.setup_models --check``
to verify the installed files without changing anything or using the network.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import Request, urlopen
from core.paths import ROOT as PROJECT_DIR


MODELS_DIR = PROJECT_DIR / "models"
WHISPER_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
WHISPER_URL = (
    "https://huggingface.co/Systran/faster-whisper-base/resolve/"
    f"{WHISPER_REVISION}"
)


@dataclass(frozen=True)
class Asset:
    relative_path: str
    url: str
    size: int
    checksum_kind: str
    checksum: str


# Hugging Face publishes SHA256 for LFS files and Git blob SHA1 for other files.
# Metadata: https://huggingface.co/api/models/Systran/faster-whisper-base/
#           revision/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66?blobs=true
# MediaPipe's version 1 object publishes its size and MD5 in Google Cloud Storage.
# Official model URL: https://github.com/google-ai-edge/mediapipe-samples-web/
#                    blob/main/src/tasks/pose-landmarker.ts
ASSETS = (
    Asset(
        "faster-whisper-base/config.json",
        f"{WHISPER_URL}/config.json",
        2309,
        "git-sha1",
        "867cf1a0fece1394e01d55e287ba2f09a577c046",
    ),
    Asset(
        "faster-whisper-base/model.bin",
        f"{WHISPER_URL}/model.bin",
        145217532,
        "sha256",
        "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
    ),
    Asset(
        "faster-whisper-base/tokenizer.json",
        f"{WHISPER_URL}/tokenizer.json",
        2203239,
        "git-sha1",
        "7818adb6de9fa3064d3ff81226fdd675be1f6344",
    ),
    Asset(
        "faster-whisper-base/vocabulary.txt",
        f"{WHISPER_URL}/vocabulary.txt",
        459861,
        "git-sha1",
        "c9074644d9d1205686f16d411564729461324b75",
    ),
    Asset(
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
        "?generation=1682624736756847",
        5777746,
        "md5",
        base64.b64decode("BKdd33yBGsehpFIyZt19iA==").hex(),
    ),
)


def asset_path(asset: Asset, models_dir: Path = MODELS_DIR) -> Path:
    """Keep model files and temporary downloads inside this project."""
    root = models_dir.resolve()
    destination = (root / asset.relative_path).resolve()
    if not root.is_relative_to(PROJECT_DIR) or not destination.is_relative_to(root):
        raise ValueError("모델 경로는 Ina 프로젝트 안에 있어야 합니다.")
    return destination


def valid_file(path: Path, asset: Asset) -> bool:
    """Check exact size and upstream checksum without touching the network."""
    try:
        if not path.is_file() or path.stat().st_size != asset.size:
            return False
        if asset.checksum_kind == "git-sha1":
            digest = hashlib.sha1(usedforsecurity=False)
            digest.update(f"blob {asset.size}\0".encode("ascii"))
        else:
            digest = hashlib.new(asset.checksum_kind, usedforsecurity=False)
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest() == asset.checksum
    except OSError:
        return False


def download_asset(asset: Asset, models_dir: Path = MODELS_DIR) -> None:
    """Verify a complete temporary file before atomically replacing its target."""
    destination = asset_path(asset, models_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".part",
            dir=destination.parent,
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            request = Request(
                asset.url,
                headers={"User-Agent": "Ina-model-setup/1.0", "Accept-Encoding": "identity"},
            )
            with urlopen(request, timeout=60) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("모델 다운로드가 HTTPS가 아닌 주소로 이동했습니다.")
                content_length = response.headers.get("Content-Length")
                if content_length is not None and int(content_length) != asset.size:
                    raise ValueError("서버가 반환한 파일 크기가 고정된 모델 정보와 다릅니다.")
                received = 0
                next_progress = 16 * 1024 * 1024
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if received > asset.size:
                        raise ValueError("모델 다운로드가 예상 파일 크기를 넘었습니다.")
                    output.write(chunk)
                    if received >= next_progress:
                        print(f"  {received / 1024 / 1024:.1f} / {asset.size / 1024 / 1024:.1f} MiB", flush=True)
                        next_progress += 16 * 1024 * 1024
            output.flush()
            os.fsync(output.fileno())

        if not valid_file(temporary_path, asset):
            raise ValueError("다운로드한 모델의 크기 또는 체크섬이 일치하지 않습니다.")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            # This exact file was created above in the checked destination directory.
            temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ina 로컬 호출어·자세 인식 모델 준비")
    parser.add_argument(
        "--check", action="store_true", help="다운로드 없이 모델 파일 크기와 체크섬만 확인"
    )
    args = parser.parse_args(argv)
    failed = False
    for asset in ASSETS:
        try:
            destination = asset_path(asset)
            if valid_file(destination, asset):
                print(f"[정상] {asset.relative_path}", flush=True)
                continue
            if args.check:
                print(f"[누락 또는 손상] {asset.relative_path}", flush=True)
                failed = True
                continue
            print(f"[다운로드] {asset.relative_path}", flush=True)
            download_asset(asset)
            print(f"[준비 완료] {asset.relative_path}", flush=True)
        except (OSError, ValueError, URLError) as error:
            print(f"[실패] {asset.relative_path}: {error}", file=sys.stderr, flush=True)
            failed = True

    if failed:
        print("모델 준비가 완료되지 않았습니다. python -s -m setup.setup_models를 다시 실행하세요.")
        return 1
    print("로컬 모델 준비 완료. Ina 실행 중에는 모델을 다운로드하지 않습니다.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n모델 준비를 중단했습니다.")
        raise SystemExit(130)
