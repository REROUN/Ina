"""Real dialogue -> commands -> manager -> runner; all external boundaries fake."""

import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Import production workers before the dialogue fixture replaces tool modules.
from agents import background_tasks
from agents import task_manager
from tests import test_dialogue_app as dialogue_fixture


WEATHER_REQUEST = '서울 내일 날씨를 요약해서 PDF로 바탕화면에 저장해 주세요.'
APP_REQUEST = '별도로 설치된 메모장 앱을 찾아 주세요.'
PDF_PATH = 'C:/OfflineFixtureDesktop/seoul_tomorrow.pdf'


def _call(name, arguments, identifier):
    return SimpleNamespace(stop_reason='tool_use', content=[SimpleNamespace(
        type='tool_use', id=identifier, name=name, input=arguments)])


def _finish(identifiers):
    return _call('finish_background_task', {'status': 'completed', 'message': '요청한 결과를 확인했습니다.',
        'evidence_call_ids': identifiers}, 'finish')


class BackgroundPipelineTests(unittest.TestCase):
    make_microphone = dialogue_fixture.DialogueAppTests.make_microphone
    make_session = dialogue_fixture.DialogueAppTests.make_session
    run_loop = dialogue_fixture.DialogueAppTests.run_loop

    def setUp(self):
        dialogue_fixture.DialogueAppTests.setUp(self)
        self.settings['background_tasks_enabled'] = True
        self.managers = []
        self.runners = []
        self.job_clients = []
        self.desktop_instances = []
        self.document_instances = []
        self.weather_started = threading.Event()
        self.apps_started = threading.Event()
        self.release_weather = threading.Event()
        self.release_apps = threading.Event()
        self.addCleanup(self.release_weather.set)
        self.addCleanup(self.release_apps.set)
        self.saved_payloads = []
        self.cancel_callbacks = []

        real_manager = task_manager.TaskManager
        real_runner = background_tasks.BackgroundTaskRunner

        def manager(*args, **kwargs):
            instance = real_manager(*args, **kwargs)
            self.managers.append(instance)
            return instance

        def runner(*args, **kwargs):
            instance = real_runner(*args, **kwargs)
            self.runners.append(instance)
            return instance

        self.patches.enter_context(patch.object(task_manager, 'TaskManager', side_effect=manager))
        self.patches.enter_context(patch.object(background_tasks, 'BackgroundTaskRunner', side_effect=runner))
        self.pool_factory = self.patches.enter_context(patch.object(background_tasks, 'BrowserTaskPool',
            side_effect=AssertionError('This data-only fixture must never start a browser')))

        def tool_factory(kind):
            def construct(*args, **kwargs):
                names = {'live': ['get_weather'], 'pc': ['find_apps'],
                         'desktop': [], 'document': ['create_pdf_report']}[kind]
                tool = SimpleNamespace(specs=[{'type': 'function', 'name': name} for name in names],
                    set_user_request=Mock(), execute=Mock())
                stopped = kwargs['cancelled']
                self.cancel_callbacks.append(stopped)

                def execute(name, arguments):
                    if stopped():
                        return json.dumps({'ok': False, 'status': 'cancelled'})
                    if name == 'get_weather':
                        self.weather_started.set()
                        if not self.release_weather.wait(3):
                            raise AssertionError('Fixture weather was not released')
                        result = {'ok': True, 'location': '서울', 'date': '2026-11-28',
                                  'temperature_min': 7, 'temperature_max': 14,
                                  'source': 'https://api.open-meteo.com/v1/forecast'}
                    elif name == 'find_apps':
                        self.apps_started.set()
                        if not self.release_apps.wait(3):
                            raise AssertionError('Fixture app lookup was not released')
                        result = {'ok': True, 'apps': [{'name': '메모장', 'app_id': 'OfflineFixture.Notepad'}]}
                    elif name == 'create_pdf_report':
                        self.saved_payloads.append(json.loads(arguments))
                        result = {'ok': True, 'status': 'saved', 'path': PDF_PATH,
                                  'filename': 'seoul_tomorrow.pdf'}
                    else:
                        raise AssertionError('Unexpected tool in offline pipeline')
                    if stopped():
                        return json.dumps({'ok': False, 'status': 'cancelled'})
                    return json.dumps(result, ensure_ascii=False)

                tool.execute.side_effect = execute
                if kind == 'desktop':
                    self.desktop_instances.append(tool)
                elif kind == 'document':
                    self.document_instances.append(tool)
                return tool
            return construct

        for kind, name in [('live', 'LiveTools'), ('pc', 'PCTools'),
                           ('desktop', 'DesktopTools'), ('document', 'DocumentTools')]:
            self.patches.enter_context(patch.object(background_tasks, name, side_effect=tool_factory(kind)))

        self.create_client.side_effect = self._client
        self.client_count = 0
        self.client_lock = threading.Lock()

    def _client(self):
        with self.client_lock:
            self.client_count += 1
            index = self.client_count
        if index == 1:
            return self.client  # The sole voice session client.
        job = Mock(name='offline_job_client_' + str(index))
        job.with_options.return_value = job
        if index == 2:
            plans = iter([
                _call('get_weather', {'location': '서울', 'day_offset': 1}, 'weather'),
                _call('create_pdf_report', {'title': '서울 내일 날씨',
                    'content': '2026-11-28 서울 최저 7도, 최고 14도. 출처: Open-Meteo.'}, 'pdf'),
                _finish(['weather', 'pdf']),
            ])
            evidence = ['weather', 'pdf']
        elif index == 3:
            plans = iter([_call('find_apps', {'query': '메모장'}, 'apps'), _finish(['apps'])])
            evidence = ['apps']
        else:
            raise AssertionError('Unexpected API client after voice standby')

        def respond(**arguments):
            if 'tools' not in arguments:  # The completion audit has no action tools.
                self.assertNotIn('tool_choice', arguments)
                self.assertEqual(arguments['system'], background_tasks.COMPLETION_INSTRUCTIONS)
                self.assertEqual(arguments['output_config']['format']['type'], 'json_schema')
                return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text',
                    text=json.dumps({'status': 'completed', 'reason': 'verified',
                    'message': '실제 도구 결과를 확인했습니다.', 'evidence_call_ids': evidence}))])
            self.assertEqual(arguments['tool_choice'], {'type': 'auto', 'disable_parallel_tool_use': False})
            return next(plans)

        job.beta.messages.create.side_effect = respond
        self.job_clients.append(job)
        return job

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if predicate():
                return
            threading.Event().wait(.005)
        self.fail('Offline pipeline did not reach the expected state')

    def test_two_independent_real_workers_finish_weather_pdf_after_spoken_standby(self):
        identifiers = []
        self.record.side_effect = [dialogue_fixture.PCM_ONE, dialogue_fixture.PCM_TWO, dialogue_fixture.PCM_ONE]
        self.recognizer.transcribe.side_effect = [
            {'accepted': True, 'reason': 'recognized', 'text': text}
            for text in (WEATHER_REQUEST, APP_REQUEST, '종료')]

        def reply(session, **kwargs):
            index = session.reply.call_count - 1
            response = json.loads(session.execute('start_background_task', json.dumps(
                {'task': (WEATHER_REQUEST, APP_REQUEST)[index]}, ensure_ascii=False)))
            self.assertTrue(response['ok'], response)
            identifiers.append(response['job']['id'])
            self.assertTrue((self.weather_started if index == 0 else self.apps_started).wait(3))
            self.assertEqual(self.managers[0].get(identifiers[0])['status'], 'running')
            return '독립 작업을 시작했습니다.'

        self.reply_behavior = reply
        standby = self.control.standby
        sleeping_checked = []

        def asleep(**kwargs):
            standby(**kwargs)
            self.sessions[0].close.assert_called_once_with()
            self.assertEqual(len(identifiers), 2)
            self.assertNotEqual(*identifiers)
            self.assertFalse(self.control.awake.is_set())
            self.assertFalse(self.control.stop.is_set())
            self.assertTrue(all(not callback() for callback in self.cancel_callbacks))
            manager = self.managers[0]
            self.assertEqual([manager.get(key)['status'] for key in identifiers], ['running', 'running'])
            self.release_weather.set()
            self.release_apps.set()
            self.wait_for(lambda: all(manager.get(key)['status'] == 'completed' for key in identifiers))
            snapshots = [manager.get(key)['job'] for key in identifiers]
            self.assertEqual([job['user_request'] for job in snapshots], [WEATHER_REQUEST, APP_REQUEST])
            self.assertEqual(snapshots[0]['result']['artifacts'],
                             [{'path': PDF_PATH, 'filename': 'seoul_tomorrow.pdf'}])
            self.assertEqual(snapshots[1]['result']['artifacts'], [])
            self.assertNotIn(PDF_PATH, json.dumps(snapshots[1], ensure_ascii=False))
            self.assertFalse(self.control.awake.is_set())
            self.assertFalse(self.control.stop.is_set())
            self.assertTrue(self.control.requests.empty())
            self.assertEqual(len(self.sessions), 1)
            self.assertEqual(self.sessions[0].reply.call_count, 2)
            self.assertEqual(self.create_client.call_count, 3)
            sleeping_checked.append(True)

        with patch.object(self.control, 'standby', side_effect=asleep):
            self.run_loop(background=True)

        self.assertEqual(sleeping_checked, [True])
        self.assertEqual([client.beta.messages.create.call_count for client in self.job_clients], [4, 3])
        self.assertEqual(len(self.saved_payloads), 1)
        self.assertIn('2026-11-28', self.saved_payloads[0]['content'])
        self.assertIn('14', self.saved_payloads[0]['content'])
        for client, request in zip(self.job_clients, (WEATHER_REQUEST, APP_REQUEST)):
            first = client.beta.messages.create.call_args_list[0].kwargs['messages']
            self.assertEqual(json.loads(first[0]['content'])['trusted_user_request'], request)
            client.close.assert_called_once_with()
        self.assertIsNot(self.document_instances[0], self.document_instances[1])
        self.assertEqual([item.set_user_request.call_args.args[0] for item in self.desktop_instances],
                         [WEATHER_REQUEST, APP_REQUEST])
        self.pool_factory.assert_not_called()
        self.session_factory.assert_called_once()
        self.ready.assert_called_once()
        self.client.close.assert_called_once_with()
        self.assertEqual(self.control.metric_snapshot()['last_session_end_reason'], 'local_command')
        self.logger.error.assert_not_called()


if __name__ == '__main__':
    unittest.main()
