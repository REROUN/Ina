import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from setup import setup_speaker


class Response(io.BytesIO):
    def geturl(self):
        return 'https://release-assets.githubusercontent.com/public/model.onnx'


class SetupSpeakerTests(unittest.TestCase):
    def test_check_is_read_only_and_never_downloads(self):
        data = b'public test model'
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            with patch.object(setup_speaker, 'ROOT', root), patch.object(
                    setup_speaker, 'MODEL_SHA256', hashlib.sha256(data).hexdigest()), patch.object(
                    setup_speaker, 'urlopen') as request, patch('builtins.print'):
                self.assertEqual(setup_speaker.main(['--check']), 1)
                self.assertEqual(list(root.iterdir()), [])
                target = root / setup_speaker.MODEL_RELATIVE
                target.parent.mkdir(parents=True)
                target.write_bytes(data)
                self.assertEqual(setup_speaker.main(['--check']), 0)
                target.write_bytes(b'corrupt')
                self.assertEqual(setup_speaker.main(['--check']), 1)
                request.assert_not_called()

    def test_download_is_verified_before_atomic_replace_and_cached_model_needs_no_network(self):
        data = b'public test model'
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            with patch.object(setup_speaker, 'MODEL_SHA256', digest), patch.object(
                    setup_speaker, 'urlopen', return_value=Response(data)) as request:
                path = setup_speaker.prepare_model(temporary)
                self.assertEqual(path.read_bytes(), data)
                self.assertEqual(setup_speaker.prepare_model(temporary), path)
                request.assert_called_once()
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_bad_download_does_not_replace_existing_model_and_removes_partial_file(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            target = Path(temporary) / setup_speaker.MODEL_RELATIVE
            target.parent.mkdir(parents=True)
            target.write_bytes(b'existing model')
            with patch.object(setup_speaker, 'urlopen', return_value=Response(b'bad download')):
                with self.assertRaisesRegex(RuntimeError, 'checksum'):
                    setup_speaker.prepare_model(temporary)
            self.assertEqual(target.read_bytes(), b'existing model')
            self.assertFalse(target.with_suffix('.onnx.partial').exists())


if __name__ == '__main__':
    unittest.main()
