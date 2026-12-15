"""Verify API boundaries without credentials, audio devices, network, or UI."""

from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from core import assistant_app as app
from wake.local_wake import Control


class ConversationTests(unittest.TestCase):
    def test_import_has_no_configuration_device_or_network_side_effects(self):
        source = Path(app.__file__).read_text(encoding='utf-8-sig')
        namespace = {'__file__': app.__file__, '__name__': 'ina_import_boundary_test'}
        with patch.object(Path, 'read_text', side_effect=AssertionError('Unexpected configuration read')), patch.object(socket.socket, 'connect', side_effect=AssertionError('Unexpected network')), patch.object(subprocess, 'Popen', side_effect=AssertionError('Unexpected process')):
            exec(compile(source, app.__file__, 'exec'), namespace)
        self.assertTrue(callable(namespace['main']))

    def test_explicit_tray_full_quit_still_shuts_down(self):
        control = Control()
        fake_pystray = NS(
            MenuItem=lambda text, action, **kwargs: NS(text=text, action=action),
            Menu=lambda *items: items,
            Icon=lambda name, image, title, menu: NS(menu=menu, stop=Mock()),
        )
        fake_pil = NS(Image=NS(new=Mock()), ImageDraw=NS(Draw=Mock()))
        with patch.dict(sys.modules, {'pystray': fake_pystray, 'PIL': fake_pil}):
            icon = app.tray_icon(control)
        quit_item = next(item for item in icon.menu if item.text == 'Ina 완전히 종료')
        quit_item.action(icon, None)
        self.assertTrue(control.stop.is_set())
        self.assertFalse(control.enabled.is_set())
        icon.stop.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
