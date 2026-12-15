"""Desktop list navigation vs message sending; synthetic UI and no API calls."""

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from agents.pc import desktop_agent as module


PNG = b'offline-navigation-fixture'
REQUEST = '현재 카톡 목록의 두 번째 채팅방을 열어 주세요'


def plan(kind, **changes):
    result = {key: ([] if schema['type'] == 'array' else 0 if schema['type'] == 'integer' else '')
              for key, schema in module.PROPERTIES.items()}
    result.update(type=kind, button='left', effect='navigate', summary='요청한 채팅방 열기')
    result.update(changes)
    return result


def window(handle, title, *, pid=200):
    return {'id': f'hwnd:{handle}:{pid}', 'pid': pid, 'app': 'KakaoTalk.exe', 'title': title,
            'rect': {'left': 100, 'top': 100, 'right': 1100, 'bottom': 900},
            'foreground': True, 'minimized': False}


def row(index, name):
    return {'id': f'uia:row:{index}', 'name': name, 'control_type': 'ListItem',
            'focused': index == 2, 'enabled': True, 'is_password': False,
            'keyboard_focusable': True,
            'rect': {'left': 140, 'top': 240 + (index - 1) * 80,
                     'right': 1060, 'bottom': 300 + (index - 1) * 80}}


def focus_observation(control_type='ListItem', *, confirmed=True, focused=True):
    item = dict(row(2, '두 번째 대화'), control_type=control_type, focused=focused)
    return {'window': window(100, '카카오톡 채팅 목록'),
            'accessibility': {'available': True, 'focus_confirmed': confirmed,
                              'focused_element': item, 'elements': [item]}}


class DesktopEnterNavigationPolicyTests(unittest.TestCase):
    def test_confirmed_list_row_enter_is_navigation_without_send_authorization(self):
        for control_type in ('ListItem', 'TreeItem', 'DataItem', 'ControlType.ListItem'):
            for effect in ('navigate', 'read'):
                with self.subTest(control_type=control_type, effect=effect):
                    action = plan('key', keys=['ENTER'], effect=effect)
                    observed = focus_observation(control_type)
                    self.assertEqual(module.DesktopAgent._effect(action, observed), effect)
                    self.assertIsNone(module.DesktopAgent._policy(action, [REQUEST], observed))

    def test_composer_document_unknown_or_unconfirmed_focus_keeps_send_guard(self):
        observations = [focus_observation(kind) for kind in ('Edit', 'Document', 'Custom', '', 'Button')]
        observations += [focus_observation(confirmed=value) for value in (False, None, 1, 'true')]
        missing = focus_observation()
        missing['accessibility']['focused_element'] = None
        observations.append(missing)
        protected = focus_observation()
        protected['accessibility']['focused_element']['is_password'] = True
        observations.append(protected)
        for observed in observations:
            for key in ('ENTER', 'RETURN'):
                with self.subTest(observed=observed['accessibility'], key=key):
                    action = plan('key', keys=[key])
                    self.assertEqual(module.DesktopAgent._effect(action, observed), 'send')
                    self.assertIsNotNone(module.DesktopAgent._policy(action, [REQUEST], observed))

    def test_list_focus_never_reclassifies_explicit_send_or_edit_as_navigation(self):
        for effect in ('send', 'edit'):
            with self.subTest(effect=effect):
                action = plan('key', keys=['ENTER'], effect=effect)
                self.assertEqual(module.DesktopAgent._effect(action, focus_observation()), 'send')
                self.assertIsNotNone(module.DesktopAgent._policy(action, [REQUEST], focus_observation()))

    def test_send_button_stays_send_even_if_a_list_row_is_focused(self):
        observed = focus_observation()
        observed['accessibility']['elements'].append(
            {'id': 'uia:send', 'name': '전송', 'control_type': 'Button'})
        for kind in ('click', 'double_click'):
            action = plan(kind, element_id='uia:send')
            self.assertEqual(module.DesktopAgent._effect(action, observed), 'send')
            self.assertIsNotNone(module.DesktopAgent._policy(action, [REQUEST], observed))

    def test_shift_enter_in_composer_remains_non_sending_newline(self):
        action = plan('key', keys=['SHIFT', 'ENTER'], effect='edit')
        observed = focus_observation('Edit')
        self.assertEqual(module.DesktopAgent._effect(action, observed), 'edit')
        self.assertIsNone(module.DesktopAgent._policy(action, [REQUEST], observed))


class DesktopNavigationFlowTests(unittest.TestCase):
    def setUp(self):
        self.main = window(100, '카카오톡 채팅 목록')
        self.chat = window(101, '두 번째 대화 - 카카오톡')
        self.state = {'windows': [deepcopy(self.main)], 'foreground_id': self.main['id'], 'activity': 123}
        self.rows = [row(1, '첫 번째 대화'), row(2, '두 번째 대화'), row(3, '세 번째 대화')]
        self.client = Mock(name='forbidden_live_client')
        self.agent = module.DesktopAgent(self.client, {'desktop_step_limit': 4})
        self.windows = self.enterContext(patch.object(module, 'desktop_windows', side_effect=self.inventory))
        self.capture = self.enterContext(patch.object(module, 'capture_active_window', side_effect=self.capture_window))
        self.uia = self.enterContext(patch.object(module, 'observe_window', side_effect=self.observe_uia))
        self.activity = self.enterContext(patch.object(module, 'input_activity_token', side_effect=lambda: self.state['activity']))
        self.input = self.enterContext(patch.object(module, 'perform_input', side_effect=self.open_second_chat))
        self.control = self.enterContext(patch.object(module, 'control_window', side_effect=AssertionError('No extra activation')))
        self.enterContext(patch('agents.pc.pc_tools.PCTools'))
        self.enterContext(patch.object(module.time, 'sleep'))

    def inventory(self):
        return {'windows': deepcopy(self.state['windows']), 'foreground_id': self.state['foreground_id']}

    def capture_window(self, *, window_id, cancelled):
        self.assertEqual(window_id, self.state['foreground_id'])
        current = next(item for item in self.state['windows'] if item['id'] == window_id)
        return {'window': deepcopy(current), 'width': 500, 'height': 400,
                'image_png': PNG + current['id'].encode()}

    def observe_uia(self, window_id, **kwargs):
        self.assertEqual(window_id, self.state['foreground_id'])
        if window_id == self.main['id']:
            return {'available': True, 'elements': deepcopy(self.rows),
                    'focused_element': deepcopy(self.rows[1]), 'focus_confirmed': True}
        composer = dict(row(1, '메시지 입력'), control_type='Edit', focused=True)
        return {'available': True,
                'elements': [dict(row(1, '두 번째 대화'), control_type='Text'), composer],
                'focused_element': composer, 'focus_confirmed': True}

    def open_second_chat(self, window_id, bounds, action, **kwargs):
        self.assertEqual(window_id, self.main['id'])
        self.assertEqual(kwargs['expected_activity'], 123)
        self.assertEqual(action['type'], 'double_click')
        self.state['windows'].append(deepcopy(self.chat))
        self.state['foreground_id'] = self.chat['id']
        self.state['activity'] = 321
        return {'ok': True, 'status': 'input_sent', 'input_activity_token': 321}

    def run_double_click(self, *, screenshot=False):
        action = (plan('double_click', x=250, y=125, target_label='두 번째 대화') if screenshot
                  else plan('double_click', element_id='uia:row:2', target_label='두 번째 대화'))
        finished = plan('done', summary='두 번째 채팅방을 열었습니다.',
                        evidence='새 카카오톡 창 제목에 두 번째 대화가 보입니다.')
        planner = self.enterContext(patch.object(self.agent, '_plan', side_effect=[action, finished]))
        result = self.agent.run('두 번째 채팅방 열기', [REQUEST], window_id=self.main['id'])
        return result, planner

    def test_second_uia_row_double_click_opens_same_pid_chat_and_reobserves_before_done(self):
        result, planner = self.run_double_click()
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['verified_by'], 'fresh_screen_observation')
        self.assertEqual(result['window']['id'], self.chat['id'])
        self.assertEqual(self.input.call_count, 1)
        self.assertEqual(self.input.call_args.args[2],
                         {'type': 'double_click', 'x': 250, 'y': 125, 'button': 'left'})
        self.assertEqual([call.kwargs['window_id'] for call in self.capture.call_args_list],
                         [self.main['id'], self.chat['id']])
        self.assertEqual(planner.call_args.args[0]['observation_untrusted']['foreground_id'], self.chat['id'])
        self.assertEqual(planner.call_count, 2)
        self.client.with_options.assert_not_called()

    def test_second_visible_row_can_use_screenshot_coordinates_when_uia_is_missing(self):
        self.uia.side_effect = lambda *args, **kwargs: {
            'available': False, 'elements': [], 'focus_confirmed': False, 'focused_element': None}
        result, planner = self.run_double_click(screenshot=True)
        self.assertTrue(result['ok'], result)
        self.assertTrue(planner.call_args_list[0].args[0]['observation_untrusted']['image_included'])
        self.assertIsNotNone(planner.call_args_list[0].args[1])
        self.input.assert_called_once()
        self.assertEqual(self.input.call_args.args[2]['type'], 'double_click')

    def test_other_process_foreground_is_not_treated_as_opened_conversation(self):
        self.chat = window(101, '다른 앱 창', pid=777)
        result, planner = self.run_double_click()
        self.assertFalse(result['ok'])
        self.assertIsNone(planner.call_args.args[0]['observation_untrusted']['window'])
        self.assertEqual(self.capture.call_count, 1)
        self.input.assert_called_once()

    def test_external_input_after_native_ack_is_not_adopted_as_own_activity(self):
        def input_then_user(*args, **kwargs):
            result = self.open_second_chat(*args, **kwargs)
            # Native input acknowledged 321, but the person types before run resumes.
            self.state['activity'] = 999
            return result
        self.input.side_effect = input_then_user
        result, planner = self.run_double_click()
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'user_interrupted')
        self.assertEqual(planner.call_count, 1)
        self.assertEqual(self.capture.call_count, 1)
        self.input.assert_called_once()

    def test_enter_list_navigation_rechecks_focus_before_input_and_then_observes_chat(self):
        def open_with_enter(window_id, bounds, action, **kwargs):
            self.assertEqual(window_id, self.main['id'])
            self.assertEqual(action, {'type': 'key', 'keys': ['ENTER']})
            self.assertEqual(kwargs['expected_activity'], 123)
            self.state['windows'].append(deepcopy(self.chat))
            self.state['foreground_id'] = self.chat['id']
            self.state['activity'] = 321
            return {'ok': True, 'status': 'input_sent', 'input_activity_token': 321}
        self.input.side_effect = open_with_enter
        with patch.object(self.agent, '_plan', side_effect=[
                plan('key', keys=['ENTER']),
                plan('done', evidence='새 채팅 창에 두 번째 대화 제목이 보입니다.')]) as planner:
            result = self.agent.run('선택한 채팅방 열기', [REQUEST], window_id=self.main['id'])
        self.assertTrue(result['ok'], result)
        self.assertEqual([call.args[0] for call in self.uia.call_args_list],
                         [self.main['id'], self.main['id'], self.chat['id']])
        self.input.assert_called_once()
        self.assertEqual(planner.call_count, 2)

    def test_enter_never_proceeds_when_list_focus_changes_to_composer_or_becomes_uncertain(self):
        original = self.observe_uia(self.main['id'])
        changes = []
        for kind in ('Edit', 'Document'):
            changed = deepcopy(original)
            changed['focused_element']['control_type'] = kind
            changes.append(changed)
        missing = deepcopy(original)
        missing['focused_element'] = None
        changes.append(missing)
        unconfirmed = deepcopy(original)
        unconfirmed['focus_confirmed'] = False
        changes.append(unconfirmed)
        other_row = deepcopy(original)
        other_row['focused_element']['name'] = '다른 대화'
        changes.append(other_row)
        for changed in changes:
            with self.subTest(changed=changed['focused_element']):
                self.uia.side_effect = [deepcopy(original), changed] * 3
                with patch.object(self.agent, '_plan', return_value=plan('key', keys=['ENTER'])):
                    result = self.agent.run('선택한 채팅방 열기', [REQUEST], window_id=self.main['id'])
                self.assertFalse(result['ok'])
                self.assertEqual(result['reason'], 'focus_changed')
                self.input.assert_not_called()


if __name__ == '__main__':
    unittest.main()
