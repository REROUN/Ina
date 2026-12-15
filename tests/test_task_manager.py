"""Pure in-memory jobs and locks; no apps, network, devices, or models."""

from dataclasses import FrozenInstanceError
import json
import threading
import time
import unittest

from agents.task_manager import GuiGate, GuiLeaseCancelled, GuiLeaseTimeout, TaskManager


class TaskManagerTests(unittest.TestCase):
    def manager(self, runner, **options):
        manager = TaskManager(runner, **options)
        self.addCleanup(manager.close)
        return manager

    def wait_for(self, predicate, timeout=1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.005)
        self.fail('Expected job state did not arrive')

    def test_two_workers_are_independent_and_requests_are_frozen(self):
        release = threading.Event()
        self.addCleanup(release.set)
        started = []
        lock = threading.Lock()

        def runner(request, cancelled, progress):
            with self.assertRaises(FrozenInstanceError):
                request.task = 'changed'
            with lock:
                started.append(request)
            progress('working')
            release.wait(1)
            return {'ok': True, 'status': 'completed', 'value': request.task}

        manager = self.manager(runner)
        one = manager.submit('first', '  actual first request  ')['job']['id']
        two = manager.submit('second', 'actual second request')['job']['id']
        self.wait_for(lambda: len(started) == 2)
        self.assertNotEqual(one, two)
        self.assertEqual((one, two), ('task-1', 'task-2'))
        self.assertEqual(manager.list_jobs()['counts']['running'], 2)
        self.assertEqual(manager.get(one)['job']['user_request'], '  actual first request  ')
        release.set()
        self.wait_for(lambda: manager.list_jobs()['counts']['finished'] == 2)
        self.assertEqual(manager.get(one)['job']['result']['value'], 'first')
        self.assertEqual(manager.get(two)['job']['result']['value'], 'second')

    def test_context_snapshot_is_immutable_bounded_and_telemetry_excludes_it(self):
        received, events = [], []
        def run(request, *_):
            received.append(request)
            with self.assertRaises(FrozenInstanceError):
                request.context_json = '{}'
            return {'status': 'completed'}
        manager = self.manager(run, on_event=events.append)
        context = json.dumps({'prior_user_requests': ['내일 날씨'], 'assistant_context_untrusted': ['어느 지역인가요?']}, ensure_ascii=False)
        job = manager.submit('서울 날씨', '서울로', context_json=context)['job']['id']
        self.wait_for(lambda: manager.get(job)['status'] == 'completed')
        self.assertEqual(json.loads(received[0].context_json)['prior_user_requests'], ['내일 날씨'])
        copied = manager.get(job)
        copied['job']['context_json'] = 'edited copy'
        self.assertNotEqual(manager.get(job)['job']['context_json'], 'edited copy')
        self.assertTrue(all('context_json' not in event and 'user_request' not in event for event in events))
        for invalid in ('[]', '{"user_request":"forged"}', 'x' * 24001,
                        json.dumps({'prior_user_requests': ['x'] * 9})):
            self.assertEqual(manager.submit('x', 'x', context_json=invalid)['error'], 'invalid_task_context')

    def test_queue_is_bounded_and_queued_cancel_never_calls_runner(self):
        release = threading.Event()
        self.addCleanup(release.set)
        ran = []

        def runner(request, *_):
            ran.append(request.task)
            release.wait(1)
            return {'status': 'completed'}

        manager = self.manager(runner, workers=1, max_queued=2)
        first = manager.submit('first', 'first')['job']['id']
        self.wait_for(lambda: manager.get(first)['status'] == 'running')
        removed = manager.submit('never run', 'never run')['job']['id']
        manager.submit('third', 'third')
        self.assertEqual(manager.submit('full', 'full')['status'], 'queue_full')
        cancelled = manager.cancel(removed)
        self.assertEqual(cancelled['status'], 'cancelled')
        self.assertTrue(cancelled['job']['cancel_requested'])
        self.assertTrue(manager.submit('replacement', 'replacement')['ok'])
        release.set()
        self.wait_for(lambda: manager.list_jobs()['counts']['finished'] == 4)
        self.assertEqual(ran, ['first', 'third', 'replacement'])

    def test_running_cancel_is_requested_until_runner_acknowledges_and_other_job_continues(self):
        acknowledge = threading.Event()
        other_done = threading.Event()
        self.addCleanup(acknowledge.set)

        def runner(request, cancelled, _):
            if request.task == 'other':
                other_done.set()
                return {'status': 'completed'}
            acknowledge.wait(1)
            return {'status': 'cancelled' if cancelled() else 'completed'}

        manager = self.manager(runner)
        identifier = manager.submit('slow', 'slow')['job']['id']
        self.wait_for(lambda: manager.get(identifier)['status'] == 'running')
        cancelled = manager.cancel(identifier)
        self.assertEqual(cancelled['status'], 'running')
        self.assertTrue(cancelled['job']['cancel_requested'])
        other = manager.submit('other', 'other')['job']['id']
        self.assertTrue(other_done.wait(1))
        self.wait_for(lambda: manager.get(other)['status'] == 'completed')
        acknowledge.set()
        self.wait_for(lambda: manager.get(identifier)['status'] == 'cancelled')
        self.assertEqual(manager.get(other)['status'], 'completed')

    def test_repeated_queued_cancellation_cannot_grow_hidden_backlog(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def runner(*_):
            release.wait(1)
            return {'status': 'completed'}

        manager = self.manager(runner, workers=1, max_queued=2, max_finished=2)
        running = manager.submit('running', 'running')['job']['id']
        self.wait_for(lambda: manager.get(running)['status'] == 'running')
        for _ in range(40):
            queued = manager.submit('queued', 'queued')['job']['id']
            self.assertEqual(manager.cancel(queued)['status'], 'cancelled')
        self.assertLessEqual(len(manager._pending), 2)
        self.assertEqual(manager.list_jobs()['counts'], {'queued': 0, 'running': 1, 'finished': 2})
        release.set()

    def test_callbacks_retained_by_finished_runner_never_target_a_new_job(self):
        release = threading.Event()
        self.addCleanup(release.set)
        callbacks = []

        def runner(request, cancelled, progress):
            if request.task == 'first':
                callbacks.append((cancelled, progress))
                return {'status': 'completed'}
            release.wait(1)
            return {'status': 'cancelled' if cancelled() else 'completed'}

        manager = self.manager(runner, workers=1)
        first = manager.submit('first', 'first')['job']['id']
        self.wait_for(lambda: manager.get(first)['status'] == 'completed')
        second = manager.submit('second', 'second')['job']['id']
        self.wait_for(lambda: manager.get(second)['status'] == 'running')
        manager.cancel(second)
        self.assertFalse(callbacks[0][0]())
        callbacks[0][1]('stale progress from first')
        self.assertEqual(manager.get(second)['job']['progress'], '')
        release.set()

    def test_standby_is_not_a_cancel_source_but_process_stop_cancels_jobs(self):
        process_stop = threading.Event()
        conversation_enabled = threading.Event()
        conversation_enabled.set()
        cancelled_seen = threading.Event()
        acknowledge = threading.Event()
        self.addCleanup(acknowledge.set)

        def runner(_, cancelled, __):
            deadline = time.monotonic() + 1
            while not cancelled() and time.monotonic() < deadline:
                time.sleep(.005)
            if cancelled():
                cancelled_seen.set()
            acknowledge.wait(1)
            return {'status': 'cancelled' if cancelled() else 'completed'}

        manager = self.manager(runner, workers=1, shutdown_event=process_stop)
        running = manager.submit('running', 'running')['job']['id']
        self.wait_for(lambda: manager.get(running)['status'] == 'running')
        queued = manager.submit('queued', 'queued')['job']['id']
        conversation_enabled.clear()  # No manager dependency on conversation state.
        self.assertFalse(cancelled_seen.wait(.03))
        process_stop.set()
        self.assertTrue(cancelled_seen.wait(.5))
        self.wait_for(lambda: manager.get(queued)['status'] == 'cancelled')
        self.assertEqual(manager.get(running)['status'], 'running')
        self.assertEqual(manager.submit('late', 'late')['status'], 'closed')
        acknowledge.set()
        self.wait_for(lambda: manager.get(running)['status'] == 'cancelled')

    def test_safe_telemetry_and_snapshot_copy_do_not_leak_or_mutate_content(self):
        events = []

        def runner(_, __, progress):
            progress('private progress ' * 100)
            return {'status': 'completed', 'nested': {'value': 'private result'}}

        manager = self.manager(runner, on_event=events.append)
        identifier = manager.submit('private task', 'private authorization')['job']['id']
        self.wait_for(lambda: manager.get(identifier)['status'] == 'completed')
        snapshot = manager.get(identifier)
        self.assertEqual(len(snapshot['job']['progress']), 500)
        snapshot['job']['result']['nested']['value'] = 'altered'
        self.assertEqual(manager.get(identifier)['job']['result']['nested']['value'], 'private result')
        self.assertNotIn('private', json.dumps(events))
        self.assertTrue(all(set(event) == {'id', 'status', 'queued', 'running', 'finished', 'sequence'}
                            for event in events))

    def test_terminal_statuses_retention_and_no_retry_after_error(self):
        calls = []

        def runner(request, *_):
            calls.append(request.task)
            if request.task == 'error':
                raise ValueError('private provider details')
            return {'status': request.task}

        manager = self.manager(runner, workers=1, max_finished=2,
                               on_event=lambda _: (_ for _ in ()).throw(RuntimeError('telemetry unavailable')))
        identifiers = []
        for status in ('partial', 'needs_user', 'error'):
            identifier = manager.submit(status, status)['job']['id']
            identifiers.append(identifier)
            self.wait_for(lambda: manager.get(identifier)['status'] in ('partial', 'needs_user', 'failed'))
        self.assertEqual(calls, ['partial', 'needs_user', 'error'])
        self.assertEqual(manager.get(identifiers[0])['status'], 'not_found')
        self.assertEqual(manager.get(identifiers[1])['status'], 'needs_user')
        error = manager.get(identifiers[2])
        self.assertEqual(error['job']['result']['error_type'], 'ValueError')
        self.assertNotIn('private provider', json.dumps(error))
        self.assertEqual(manager.list_jobs()['counts']['finished'], 2)
        self.assertTrue(manager.list_jobs(limit=1)['truncated'])
        self.assertTrue(manager.cancel(identifiers[2])['already_finished'])

    def test_invalid_or_oversize_results_fail_closed_without_retry(self):
        for result in ({'status': 'running'}, {'status': []}, {'status': 'completed', 'data': float('nan')},
                       {'status': 'completed', 'data': object()},
                       {'status': 'completed', 'data': 'x'*70000}):
            with self.subTest(result_type=type(result.get('data')).__name__):
                manager = self.manager(lambda *_: result)
                identifier = manager.submit('test', 'test')['job']['id']
                self.wait_for(lambda: manager.get(identifier)['status'] == 'failed')
                self.assertIn(manager.get(identifier)['job']['result']['reason'],
                              ('invalid_runner_result', 'runner_result_too_large'))

    def test_close_is_bounded_and_reports_running_work_honestly(self):
        release = threading.Event()
        self.addCleanup(release.set)

        def runner(*_):
            release.wait(1)
            return {'status': 'completed'}

        manager = self.manager(runner)
        identifier = manager.submit('slow', 'slow')['job']['id']
        self.wait_for(lambda: manager.get(identifier)['status'] == 'running')
        started = time.monotonic()
        self.assertEqual(manager.close(wait_seconds=.02)['status'], 'stopping')
        self.assertLess(time.monotonic()-started, .3)
        self.assertEqual(manager.get(identifier)['status'], 'running')
        release.set()
        self.wait_for(lambda: manager.get(identifier)['status'] == 'completed')
        self.assertEqual(manager.close()['status'], 'stopped')

    def test_invalid_requests_and_unknown_ids_are_explicit_errors(self):
        manager = self.manager(lambda *_: {'status': 'completed'})
        for task, request in (('', 'valid'), ('valid', ''), ('x'*8001, 'valid'), ('valid', None)):
            self.assertEqual(manager.submit(task, request)['status'], 'invalid_request')
        self.assertEqual(manager.get('missing')['status'], 'not_found')
        self.assertEqual(manager.cancel('missing')['status'], 'not_found')
        self.assertEqual(manager.list_jobs(0)['status'], 'invalid_request')
        manager.close()
        self.assertEqual(manager.submit('valid', 'valid')['status'], 'closed')

    def test_cancelled_job_native_quarantine_blocks_next_gui_but_not_data_job(self):
        gate = GuiGate()
        native_done = threading.Event()
        first_started = threading.Event()
        second_started = threading.Event()
        second_acted = threading.Event()
        self.addCleanup(native_done.set)

        def runner(request, cancelled, _):
            if request.task == 'data':
                return {'status': 'completed'}
            if request.task == 'second':
                second_started.set()
                with gate.lease(cancelled, timeout=1):
                    second_acted.set()
                return {'status': 'completed'}
            with gate.lease(cancelled, timeout=1):
                first_started.set()
                for _ in range(200):
                    if cancelled():
                        gate.quarantine(native_done.is_set)
                        return {'status': 'cancelled'}
                    time.sleep(.005)
                return {'status': 'failed'}

        manager = self.manager(runner)
        first = manager.submit('first', 'first')['job']['id']
        self.assertTrue(first_started.wait(1))
        second = manager.submit('second', 'second')['job']['id']
        self.assertTrue(second_started.wait(1))
        manager.cancel(first)
        self.wait_for(lambda: manager.get(first)['status'] == 'cancelled')
        data = manager.submit('data', 'data')['job']['id']
        self.wait_for(lambda: manager.get(data)['status'] == 'completed')
        self.assertFalse(second_acted.is_set())
        self.assertEqual(manager.get(second)['status'], 'running')
        native_done.set()
        self.wait_for(lambda: manager.get(second)['status'] == 'completed')
        self.assertTrue(second_acted.is_set())


class GuiGateTests(unittest.TestCase):
    def test_quarantine_is_rechecked_after_lock_acquisition(self):
        gate = GuiGate()
        original = gate._lock
        registered = threading.Event()
        native_done = threading.Event()
        entered = threading.Event()

        class RegisterDuringAcquire:
            def acquire(self, **kwargs):
                acquired = original.acquire(**kwargs)
                if acquired and not registered.is_set():
                    gate.quarantine(native_done.is_set)
                    registered.set()
                return acquired

            def release(self):
                original.release()

        gate._lock = RegisterDuringAcquire()

        def waiter():
            with gate.lease(lambda: False, timeout=1):
                entered.set()

        thread = threading.Thread(target=waiter)
        thread.start()
        try:
            self.assertTrue(registered.wait(1))
            self.assertFalse(entered.wait(.06))
            native_done.set()
            self.assertTrue(entered.wait(1))
        finally:
            native_done.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())

    def test_all_quarantines_must_drain_and_predicate_failure_is_closed(self):
        gate = GuiGate()
        ready_calls = []
        broken = [True]

        def ready():
            ready_calls.append(True)
            return True

        def fails_until_recovered():
            if broken[0]:
                raise RuntimeError('synthetic unfinished native worker')
            return True

        gate.quarantine(ready)
        gate.quarantine(fails_until_recovered)
        with self.assertRaises(GuiLeaseTimeout):
            with gate.lease(lambda: False, timeout=.03):
                self.fail('Native failure was incorrectly treated as drained')
        self.assertEqual(len(ready_calls), 1)
        broken[0] = False
        with gate.lease(lambda: False, timeout=0):
            pass
        self.assertEqual(len(ready_calls), 1)

    def test_quarantine_wait_is_cancellable_and_never_enters_gui(self):
        gate = GuiGate()
        cancel = threading.Event()
        checked = threading.Event()
        result = []

        def unfinished():
            checked.set()
            return False

        gate.quarantine(unfinished)

        def waiter():
            try:
                with gate.lease(cancel.is_set):
                    result.append('entered')
            except GuiLeaseCancelled:
                result.append('cancelled')

        thread = threading.Thread(target=waiter)
        thread.start()
        self.assertTrue(checked.wait(1))
        cancel.set()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, ['cancelled'])

    def test_current_holder_can_quarantine_but_nested_new_lease_must_wait(self):
        gate = GuiGate()
        native_done = threading.Event()
        with gate.lease(lambda: False):
            gate.quarantine(native_done.is_set)
            with self.assertRaises(GuiLeaseTimeout):
                with gate.lease(lambda: False, timeout=0):
                    self.fail('Nested lease bypassed quarantine')
            native_done.set()
            with gate.lease(lambda: False, timeout=0):
                pass
        with gate.lease(lambda: False, timeout=0):
            pass

    def test_same_thread_can_reenter_and_exceptions_release_the_lock(self):
        gate = GuiGate()
        with self.assertRaisesRegex(ValueError, 'test'):
            with gate.lease(lambda: False, timeout=0):
                with gate.lease(lambda: False, timeout=0):
                    raise ValueError('test')
        with gate.lease(lambda: False, timeout=0):
            pass

    def test_waiting_gui_job_can_cancel_or_time_out_without_acquiring(self):
        gate = GuiGate()
        cancel = threading.Event()
        outcomes = []

        def waiter(timeout):
            try:
                with gate.lease(cancel.is_set, timeout=timeout):
                    outcomes.append('acquired')
            except (GuiLeaseCancelled, GuiLeaseTimeout) as error:
                outcomes.append(type(error).__name__)

        with gate.lease(lambda: False):
            thread = threading.Thread(target=waiter, args=(.03,))
            thread.start()
            thread.join(1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(outcomes, ['GuiLeaseTimeout'])
            thread = threading.Thread(target=waiter, args=(None,))
            thread.start()
            cancel.set()
            thread.join(1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(outcomes, ['GuiLeaseTimeout', 'GuiLeaseCancelled'])

    def test_post_acquire_cancellation_releases_lock(self):
        gate = GuiGate()
        checks = iter((False, True))
        with self.assertRaises(GuiLeaseCancelled):
            with gate.lease(lambda: next(checks)):
                self.fail('Cancelled lease was entered')
        with gate.lease(lambda: False, timeout=0):
            pass

    def test_gui_sequences_from_two_threads_never_overlap(self):
        gate = GuiGate()
        barrier = threading.Barrier(3)
        events = []

        def worker(identifier):
            barrier.wait()
            with gate.lease(lambda: False, timeout=1):
                events.append(('start', identifier))
                time.sleep(.02)
                events.append(('end', identifier))

        threads = [threading.Thread(target=worker, args=(index,)) for index in (1, 2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(1)
            self.assertFalse(thread.is_alive())
        self.assertEqual([event[0] for event in events], ['start', 'end', 'start', 'end'])
        self.assertEqual(events[0][1], events[1][1])
        self.assertEqual(events[2][1], events[3][1])


if __name__ == '__main__':
    unittest.main()
