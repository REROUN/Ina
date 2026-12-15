import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents.web import browser_review


def payload():
    return {'task': '예약해 줘', 'page_url': 'https://example.com/booking',
            'page_title': '예약 확인', 'page_context': '서울 → 부산 / 12월 1일 / 총 59,800원',
            'action': {'type': 'click', 'id': 'opaque-1', 'snapshot_id': 'observed-1'},
            'target_label': '예약 확정', 'summary': '예약을 확정합니다.', 'token': 'a' * 43}


class BrowserReviewTests(unittest.TestCase):
    def setUp(self):
        self.request = payload()
        self.process = SimpleNamespace(returncode=0, poll=Mock(return_value=0), kill=Mock(),
            communicate=Mock(return_value=(json.dumps({'approved': True, 'token': self.request['token']}).encode(), None)))
        self.launch = self.enterContext(patch.object(browser_review.subprocess, 'Popen', return_value=self.process))

    def test_exact_native_approval_response_is_accepted_with_payload_only_on_stdin(self):
        result = browser_review.review_action(self.request)
        self.assertEqual(result, {'approved': True, 'token': self.request['token']})
        command = self.launch.call_args.args[0]
        self.assertEqual(command[1:3], ['-s', '-B'])
        self.assertNotIn(self.request['token'], ' '.join(command))
        self.assertEqual(self.launch.call_args.kwargs['stderr'], subprocess.DEVNULL)
        received = json.loads(self.process.communicate.call_args.kwargs['input'])
        self.assertEqual(received, self.request)

    def test_pythonw_parent_uses_console_python_with_hidden_console_for_working_stdio(self):
        with patch.object(browser_review.sys, 'executable', 'C:/env/pythonw.exe'):
            browser_review.review_action(self.request)
        self.assertTrue(self.launch.call_args.args[0][0].replace('\\', '/').endswith('/python.exe'))
        self.assertEqual(self.launch.call_args.kwargs['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def test_review_shows_concrete_page_and_action_without_internal_ids(self):
        text = browser_review._review_text(self.request)
        self.assertIn('총 59,800원', text)
        self.assertIn('서울 → 부산', text)
        self.assertIn('예약 확정', text)
        self.assertNotIn('snapshot_id', text)
        self.assertNotIn('opaque-1', text)
        for kind in ('fill', 'select'):
            self.request['action'] = {'type': kind, 'id': 'opaque-1', 'snapshot_id': 'observed-1',
                                      'value': '검토할 정확한 입력값'}
            self.assertIn('검토할 정확한 입력값', browser_review._review_text(self.request))

    def test_close_invalid_response_wrong_token_and_errors_default_to_deny(self):
        for output in (b'', b'not json', b'true', b'{"approved":true,"token":"wrong"}',
                       json.dumps({'approved': False, 'token': self.request['token']}).encode(),
                       json.dumps({'approved': 'true', 'token': self.request['token']}).encode()):
            self.process.communicate.return_value = (output, None)
            self.assertFalse(browser_review.review_action(self.request)['approved'])
        self.launch.side_effect = OSError('private process failure')
        self.assertFalse(browser_review.review_action(self.request)['approved'])

    def test_cancel_before_launch_and_invalid_payload_never_open_a_window(self):
        self.assertFalse(browser_review.review_action(self.request, cancelled=lambda: True)['approved'])
        self.assertFalse(browser_review.review_action({**self.request, 'task': 'x' * 1201})['approved'])
        self.assertFalse(browser_review.review_action({**self.request, 'extra': 'field'})['approved'])
        self.launch.assert_not_called()

    def test_cancellation_kills_review_and_reaps_child(self):
        cancelled = [False]
        self.process.returncode = None
        self.process.poll.side_effect = lambda: self.process.returncode
        def communicate(**kwargs):
            if self.process.returncode is None:
                cancelled[0] = True
                raise subprocess.TimeoutExpired('review', 0.1)
            return b'', None
        self.process.communicate.side_effect = communicate
        self.process.kill.side_effect = lambda: setattr(self.process, 'returncode', -9)
        self.assertFalse(browser_review.review_action(self.request, cancelled=lambda: cancelled[0])['approved'])
        self.process.kill.assert_called_once_with()
        self.assertEqual(self.process.communicate.call_count, 2)

    def test_timeout_denies_and_closes_dialog(self):
        self.process.returncode = None
        self.process.poll.side_effect = lambda: self.process.returncode
        self.process.kill.side_effect = lambda: setattr(self.process, 'returncode', -9)
        with patch.object(browser_review.time, 'monotonic', side_effect=[100, 191]):
            result = browser_review.review_action(self.request, timeout=90)
        self.assertFalse(result['approved'])
        self.process.kill.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
