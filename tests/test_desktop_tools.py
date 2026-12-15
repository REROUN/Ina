"""No real screen capture, Windows action, or network in tool tests."""

import base64
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agents.pc import desktop_tools as module


class DesktopToolsTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.beta.messages.create.return_value = SimpleNamespace(stop_reason='end_turn', content=[
            SimpleNamespace(type='text', text='테스트 화면입니다.')])
        self.tools = module.DesktopTools(self.client, {})
        self.windows = self.enterContext(patch.object(module, 'desktop_windows', return_value={'ok': True, 'windows': []}))
        self.capture = self.enterContext(patch.object(module, 'capture_active_window', return_value={
            'image_png': b'fixture-png', 'width': 100, 'height': 50,
            'window': {'id': 'hwnd:123:4', 'title': 'Test', 'app': 'test.exe'}}))
        self.action = self.enterContext(patch.object(module, 'control_window', return_value={'ok': True, 'status': 'minimized'}))

    def call(self, name, **args):
        return json.loads(self.tools.execute(name, json.dumps(args)))

    def test_inventory_is_local_and_lazy(self):
        self.windows.assert_not_called()
        self.assertTrue(self.call('list_desktop_windows')['ok'])
        self.capture.assert_not_called()
        self.action.assert_not_called()
        self.client.beta.messages.create.assert_not_called()

    def test_screen_analysis_sends_only_captured_window_and_returns_no_image(self):
        result = self.call('inspect_desktop_window', question='무슨 화면인가요?', window_id='hwnd:123:4')
        self.assertTrue(result['ok'])
        self.capture.assert_called_once_with('hwnd:123:4', cancelled=self.tools.cancelled)
        self.assertEqual(result['answer'], '테스트 화면입니다.')
        self.client.beta.messages.create.assert_called_once()
        request = self.client.beta.messages.create.call_args.kwargs
        self.assertEqual(len(request['messages']), 1)
        image, question = request['messages'][0]['content']
        self.assertEqual(image['type'], 'image')
        self.assertEqual(image['source']['media_type'], 'image/png')
        self.assertEqual(base64.b64decode(image['source']['data']), b'fixture-png')
        self.assertEqual(question, {'type': 'text', 'text': '무슨 화면인가요?'})
        self.assertNotIn('image_png', result)
        self.assertNotIn('source', result)
        self.assertNotIn('image_url', result)
        self.assertFalse(result['image_saved'])
        self.action.assert_not_called()

    def test_failed_capture_never_transmits(self):
        self.capture.side_effect = module.DesktopAccessError('protected_window')
        result = self.call('inspect_desktop_window', question='화면을 봐 주세요')
        self.assertFalse(result['ok'])
        self.client.beta.messages.create.assert_not_called()

    def test_cancellation_before_request_and_after_capture_prevents_api(self):
        self.tools.cancelled = lambda: True
        self.assertFalse(self.call('inspect_desktop_window', question='확인')['ok'])
        self.capture.assert_not_called()
        cancelled = [False]
        self.tools.cancelled = lambda: cancelled[0]
        def capture(*args, **kwargs):
            cancelled[0] = True
            return {'image_png': b'fixture'}
        self.capture.side_effect = capture
        self.assertFalse(self.call('inspect_desktop_window', question='확인')['ok'])
        self.client.beta.messages.create.assert_not_called()

    def test_control_returns_actual_unsaved_dialog_state(self):
        self.action.return_value = {'ok': False, 'status': 'requires_user'}
        result = self.call('control_desktop_window', window_id='hwnd:123:4', action='close')
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'requires_user')
        self.action.assert_called_once_with('hwnd:123:4', 'close', cancelled=self.tools.cancelled)
        self.capture.assert_not_called()
        self.client.beta.messages.create.assert_not_called()

    def test_invalid_requests_have_no_effects(self):
        for name, args in [('inspect_desktop_window', {'question': ''}),
                           ('inspect_desktop_window', {'question': 'test', 'window_id': 3}),
                           ('control_desktop_window', {'window_id': 'x', 'action': 'shell'}),
                           ('list_desktop_windows', {'password': 'fixture'}), ('unknown', {})]:
            with self.subTest(name=name, args=args):
                self.assertFalse(self.call(name, **args)['ok'])
        self.capture.assert_not_called()
        self.windows.assert_not_called()
        self.action.assert_not_called()


if __name__ == '__main__':
    unittest.main()
