"""Install/check the pinned local small model for fallback wake confirmation.

Importing does not download or change runtime settings. Uses the same bounded
paths, temporary downloads, exact-size checks and upstream hashes as base setup.
"""

import argparse
import sys
from urllib.error import URLError

from setup.setup_models import Asset, asset_path, download_asset, valid_file


REVISION = '536b0662742c02347bc0e980a01041f333bce120'
MODEL_URL = f'https://huggingface.co/Systran/faster-whisper-small/resolve/{REVISION}'
# Official metadata verified 2026-11-27:
# https://huggingface.co/api/models/Systran/faster-whisper-small/revision/
# 536b0662742c02347bc0e980a01041f333bce120?blobs=true
ASSETS = (
    Asset('faster-whisper-small/config.json', f'{MODEL_URL}/config.json', 2370,
          'git-sha1', 'e5047537059bd8f182d9ca64c470201585015187'),
    Asset('faster-whisper-small/model.bin', f'{MODEL_URL}/model.bin', 483546902,
          'sha256', '3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671'),
    Asset('faster-whisper-small/tokenizer.json', f'{MODEL_URL}/tokenizer.json', 2203239,
          'git-sha1', '7818adb6de9fa3064d3ff81226fdd675be1f6344'),
    Asset('faster-whisper-small/vocabulary.txt', f'{MODEL_URL}/vocabulary.txt', 459861,
          'git-sha1', 'c9074644d9d1205686f16d411564729461324b75'),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Verify/install pinned local wake confirmation model')
    parser.add_argument('--check', action='store_true', help='Verify local files without network or changes')
    args = parser.parse_args(argv)
    failed = False
    for asset in ASSETS:
        try:
            if valid_file(asset_path(asset), asset):
                print(f'[verified] {asset.relative_path}', flush=True)
                continue
            if args.check:
                print(f'[missing or invalid] {asset.relative_path}', flush=True)
                failed = True
                continue
            print(f'[download] {asset.relative_path}', flush=True)
            download_asset(asset)
            print(f'[verified] {asset.relative_path}', flush=True)
        except (OSError, ValueError, URLError) as error:
            print(f'[failed] {asset.relative_path}: {type(error).__name__}', file=sys.stderr, flush=True)
            failed = True
    return 1 if failed else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
