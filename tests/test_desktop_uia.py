"""Bounded UIA observation using synthetic elements; no personal app reads."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
import subprocess
import unittest
from unittest.mock import Mock, patch

from agents.pc import desktop_uia as uia


BOUNDS = {'left': 100, 'top': 100, 'right': 900, 'bottom': 700}


def window(**changes):
    return dict({'hwnd': 100, 'pid': 500, 'title': 'Owned test fixture', 'app': 'pythonw.exe',
                 'class_name': 'QtOwnedFixture', 'rect': dict(BOUNDS), 'visible': True,
                 'minimized': False, 'maximized': False, 'cloaked': False}, **changes)


def snapshot(**changes):
    return dict({'foreground': 100, 'windows': [window()], 'truncated': False,
                 'above_foreground': [], 'z_order_complete': True,
                 'virtual_rect': {'left': 0, 'top': 0, 'right': 1920, 'bottom': 1080}}, **changes)


def record(**changes):
    return dict({'id': 'uia:1', 'name': 'Read this label', 'control_type_id': 50020,
                 'rect': dict(BOUNDS), 'enabled': True, 'focused': False,
                 'is_password': False, 'keyboard_focusable': False}, **changes)


class Element:
    def __init__(self, name='Label', password=False, control_type=50020, children=()):
        self.name = name
        self.name_reads = 0
        self.CurrentIsPassword = password
        self.CurrentIsOffscreen = False
        self.CurrentBoundingRectangle = SimpleNamespace(**BOUNDS)
        self.CurrentControlType = control_type
        self.CurrentIsEnabled = True
        self.CurrentHasKeyboardFocus = False
        self.CurrentIsKeyboardFocusable = control_type == 50004
        self.children = list(children)
        self.parent = None
        for child in self.children:
            child.parent = self

    @property
    def CurrentName(self):
        self.name_reads += 1
        if self.CurrentIsPassword:
            raise AssertionError('Password name must not be read')
        return self.name


class Walker:
    def GetFirstChildElement(self, element):
        return element.children[0] if element.children else None

    def GetNextSiblingElement(self, element):
        siblings = element.parent.children
        index = siblings.index(element) + 1
        return siblings[index] if index < len(siblings) else None

    def GetParentElement(self, element):
        return element.parent


def automation(focus=None):
    return SimpleNamespace(ControlViewWalker=Walker(), GetFocusedElement=lambda: focus,
                           CompareElements=lambda first, second: first is second)


class UIAObservationTests(unittest.TestCase):
    def setUp(self):
        self.state = snapshot()
        self.native = Mock()
        self.native.physical_pixels.side_effect = nullcontext
        self.native.snapshot.side_effect = lambda: deepcopy(self.state)
        self.factory = self.enterContext(patch.object(uia, '_NativeDesktop', return_value=self.native))
        self.enterContext(patch.object(uia.sys, 'platform', 'win32'))
        self.dependency = self.enterContext(patch.object(uia.importlib.util, 'find_spec', return_value=object()))
        self.helper = self.enterContext(patch.object(uia, '_run_helper', return_value={
            'ok': True, 'elements': [record()], 'focused_element': None,
            'focus_confirmed': False, 'truncated': False}))

    def test_missing_dependency_and_cancel_never_read_apps_or_start_helper(self):
        self.dependency.return_value = None
        self.assertEqual(uia.observe_window('hwnd:64:500')['reason'], 'uia_dependency_missing')
        self.assertEqual(uia.observe_window('hwnd:64:500', cancelled=lambda: True)['reason'], 'cancelled')
        self.factory.assert_not_called()
        self.helper.assert_not_called()

    def test_rejects_protected_window_and_nonforeground(self):
        self.state = snapshot(windows=[window(app='CredentialUIBroker.exe')])
        self.assertEqual(uia.observe_window('hwnd:64:500')['reason'], 'protected_window')
        self.state = snapshot(foreground=101)
        self.assertEqual(uia.observe_window('hwnd:64:500')['reason'], 'window_not_foreground')
        self.helper.assert_not_called()

    def test_success_returns_only_metadata_and_physical_coordinates(self):
        self.helper.return_value['elements'][0].update(value='Must not be returned', help_text='Ignored')
        result = uia.observe_window('hwnd:64:500', expected_rect=BOUNDS)
        self.assertTrue(result['ok'])
        self.assertTrue(result['untrusted_data'])
        self.assertEqual(result['coordinate_space'], 'physical_desktop_pixels')
        self.assertEqual(result['elements'][0]['control_type'], 'Text')
        self.assertNotIn('value', result['elements'][0])
        self.assertNotIn('help_text', result['elements'][0])

    def test_scoped_uia_ignores_only_verified_input_passthrough_overlays(self):
        overlay = window(hwnd=101, pid=501, title='Overlay', input_passthrough=True)
        self.state = snapshot(windows=[window(), overlay], above_foreground=[101])
        self.assertTrue(uia.observe_window('hwnd:64:500', expected_rect=BOUNDS)['ok'])
        self.helper.reset_mock()
        overlay['input_passthrough'] = False
        result = uia.observe_window('hwnd:64:500', expected_rect=BOUNDS)
        self.assertFalse(result['ok'])
        self.assertEqual(result['reason'], 'window_occluded')
        self.helper.assert_not_called()

    def test_changed_foreground_bounds_or_sensitive_title_discards_helper_result(self):
        for after in (snapshot(foreground=101), snapshot(windows=[window(title='Password - Dialog')]),
                      snapshot(windows=[window(rect=dict(BOUNDS, left=101))])):
            self.native.snapshot.side_effect = [snapshot(), after]
            self.assertFalse(uia.observe_window('hwnd:64:500')['ok'])

    def test_control_names_and_total_text_are_bounded_and_passwords_redacted(self):
        elements = [record(id=f'uia:{index}', name='x' * 500) for index in range(100)]
        elements[0].update(name='Sensitive password', is_password=True)
        self.helper.return_value.update(elements=elements,
            focused_element=record(id='uia:focused', name='Password in bad helper', is_password=True),
            focus_confirmed=True)
        result = uia.observe_window('hwnd:64:500')
        self.assertEqual(result['elements'][0]['name'], '')
        self.assertEqual(result['focused_element']['name'], '')
        self.assertLessEqual(sum(len(row['name']) for row in result['elements']), 12000)
        self.assertTrue(all(len(row['name']) <= 300 for row in result['elements']))

    def test_untrusted_helper_error_and_invalid_bounds_do_not_escape(self):
        self.helper.return_value = {'ok': False, 'reason': 'secret exception contents'}
        self.assertEqual(uia.observe_window('hwnd:64:500')['reason'], 'uia_unavailable')
        self.helper.return_value = {'ok': True, 'elements': [record(rect={'left': 'unsafe'})]}
        self.assertEqual(uia.observe_window('hwnd:64:500')['reason'], 'uia_invalid_result')


class UIACollectionTests(unittest.TestCase):
    def test_password_name_and_descendants_never_read(self):
        hidden_child = Element('Hidden password child')
        password = Element('hidden', password=True, control_type=50004, children=[hidden_child])
        root = Element('Test window', children=[password])
        password.CurrentHasKeyboardFocus = True
        result = uia._collect(automation(password), root, BOUNDS, 100, 7, 1)
        self.assertTrue(result['focus_confirmed'])
        self.assertTrue(result['focused_element']['is_password'])
        self.assertEqual(password.name_reads, 0)
        self.assertEqual(hidden_child.name_reads, 0)
        self.assertEqual(len(result['elements']), 2)

    def test_focus_outside_target_is_not_returned(self):
        root, other = Element('Owned'), Element('Other app')
        result = uia._collect(automation(other), root, BOUNDS, 100, 7, 1)
        self.assertFalse(result['focus_confirmed'])
        self.assertIsNone(result['focused_element'])
        self.assertEqual(other.name_reads, 0)

    def test_focus_inside_password_subtree_is_redacted_even_if_child_is_not_password(self):
        child = Element('Provider exposed secret child')
        password = Element('Password', password=True, children=[child])
        root = Element('Root', children=[password])
        result = uia._collect(automation(child), root, BOUNDS, 100, 7, 1)
        self.assertTrue(result['focused_element']['is_password'])
        self.assertEqual(result['focused_element']['name'], '')
        self.assertEqual(child.name_reads, 0)

    def test_large_tree_and_long_labels_are_bounded(self):
        root = Element('Root', children=[Element('x' * 1000) for _ in range(500)])
        result = uia._collect(automation(), root, BOUNDS, 20, 7, 1)
        self.assertLessEqual(len(result['elements']), 20)
        self.assertLessEqual(sum(len(row['name']) for row in result['elements']), 12000)
        self.assertTrue(result['truncated'])

    def test_helper_process_is_hidden_and_cancelled_process_is_terminated(self):
        process = Mock()
        process.poll.return_value = None
        process.communicate.return_value = (b'', b'')
        with patch.object(uia.subprocess, 'Popen', return_value=process) as factory:
            result = uia._run_helper({'window_id': 'hwnd:64:500'}, lambda: True)
        self.assertEqual(result['reason'], 'cancelled')
        process.kill.assert_called_once()
        self.assertEqual(factory.call_args.kwargs['creationflags'], subprocess.CREATE_NO_WINDOW)
        self.assertNotIn('shell', factory.call_args.kwargs)
        self.assertEqual(factory.call_args.args[0][1:3], ['-s', '-B'])


if __name__ == '__main__':
    unittest.main()
