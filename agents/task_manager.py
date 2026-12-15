"""Bounded, in-memory jobs independent of any voice conversation generation.

No device, app, API, model, disk persistence, wake, or speech operations occur
here. A caller supplies the runner and the process-wide shutdown event.
"""

from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
import threading
import time


TERMINAL_STATUSES = frozenset(('completed', 'partial', 'failed', 'needs_user', 'cancelled'))
MAX_REQUEST_CHARS = 8000
MAX_RESULT_BYTES = 65536
MAX_CONTEXT_BYTES = 24000


def freeze_context(context_json='{}'):
    """Validate an internal provenance snapshot and return immutable JSON text.

    Model-facing tools never accept this argument; TaskCommands constructs it
    from actual conversation turns and detached manager snapshots.
    """
    if not isinstance(context_json, str) or len(context_json.encode('utf-8')) > MAX_CONTEXT_BYTES:
        raise ValueError('invalid context')
    value = json.loads(context_json)
    allowed = {'prior_user_requests', 'assistant_context_untrusted', 'related_job_untrusted', 'completed_operations'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('invalid context')
    for key in ('prior_user_requests', 'assistant_context_untrusted'):
        if key in value and (not isinstance(value[key], list) or len(value[key]) > 8
                             or any(not isinstance(item, str) or not 1 <= len(item) <= 8000 for item in value[key])):
            raise ValueError('invalid context')
    if 'related_job_untrusted' in value:
        related = value['related_job_untrusted']
        if (not isinstance(related, dict) or set(related) != {'id', 'task', 'status', 'result'}
                or not isinstance(related['id'], str) or not 1 <= len(related['id']) <= 80
                or not isinstance(related['task'], str) or not 1 <= len(related['task']) <= 8000
                or related['status'] not in TERMINAL_STATUSES or not isinstance(related['result'], (dict, type(None)))):
            raise ValueError('invalid related task')
    if 'completed_operations' in value:
        operations = value['completed_operations']
        if not isinstance(operations, list) or len(operations) > 24 or 'related_job_untrusted' not in value:
            raise ValueError('invalid checkpoint')
        for item in operations:
            if (not isinstance(item, dict) or set(item) != {'tool', 'fingerprint', 'result'}
                    or not isinstance(item['tool'], str) or not 1 <= len(item['tool']) <= 100
                    or not isinstance(item['fingerprint'], str) or len(item['fingerprint']) != 64
                    or any(char not in '0123456789abcdef' for char in item['fingerprint'])
                    or not isinstance(item['result'], dict)):
                raise ValueError('invalid checkpoint')
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class GuiLeaseCancelled(RuntimeError):
    def __init__(self):
        super().__init__('GUI lease cancelled')


class GuiLeaseTimeout(RuntimeError):
    def __init__(self):
        super().__init__('GUI lease timed out')


class GuiGate:
    """Shared, cancellation-aware GUI ownership; nested same-thread use is safe.

    A job lazily enters a lease at its first GUI operation and retains it until
    its GUI cleanup finishes. Foreground voice tools use the same instance.
    Pure data work does not acquire this gate and may run in parallel.
    """
    def __init__(self):
        self._lock = threading.RLock()
        self._quarantine_lock = threading.Lock()
        self._quarantines = []

    def quarantine(self, ready_callback):
        """Keep future GUI leases blocked until unfinished native work drains.

        Register during the current lease's cleanup, before releasing it. The
        predicate must be a quick, thread-safe check that remains True once
        native work is finished. Exceptions and non-True results fail closed.
        This adds no worker and has no effect on jobs that do not use the GUI.
        """
        if not callable(ready_callback):
            raise TypeError('ready_callback must be callable')
        with self._quarantine_lock:
            self._quarantines.append((object(), ready_callback))

    def _quarantine_ready(self):
        with self._quarantine_lock:
            pending = tuple(self._quarantines)
        ready = set()
        for token, callback in pending:
            try:
                if callback() is True:
                    ready.add(token)
            except Exception:
                pass
        with self._quarantine_lock:
            if ready:
                self._quarantines = [(token, callback) for token, callback in self._quarantines
                                     if token not in ready]
            # Include registrations made while predicates were checked.
            return not self._quarantines

    def _wait_quarantine(self, cancelled, deadline):
        while True:
            if cancelled():
                raise GuiLeaseCancelled()
            if self._quarantine_ready():
                return
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise GuiLeaseTimeout()
            time.sleep(.05 if remaining is None else min(.05, remaining))

    @contextmanager
    def lease(self, cancelled, timeout=None):
        if not callable(cancelled):
            raise TypeError('cancelled must be callable')
        if timeout is not None and (type(timeout) not in (int, float)
                                    or not math.isfinite(timeout) or timeout < 0):
            raise ValueError('timeout must be finite and nonnegative')
        deadline = None if timeout is None else time.monotonic() + timeout
        acquired = False
        try:
            while not acquired:
                self._wait_quarantine(cancelled, deadline)
                remaining = None if deadline is None else deadline - time.monotonic()
                acquired = self._lock.acquire(timeout=.05 if remaining is None else max(0, min(.05, remaining)))
                if not acquired and cancelled():
                    raise GuiLeaseCancelled()
                if not acquired and deadline is not None and time.monotonic() >= deadline:
                    raise GuiLeaseTimeout()
            # The previous holder may register unfinished native work between
            # our first readiness check and its RLock release. Recheck while
            # holding the lock, before granting even a same-thread nested lease.
            self._wait_quarantine(cancelled, deadline)
            yield
        finally:
            if acquired:
                self._lock.release()


@dataclass(frozen=True)
class JobRequest:
    id: str
    task: str
    user_request: str
    context_json: str = '{}'
    agent: str = ''


@dataclass
class _Job:
    request: JobRequest
    created_at: float = field(default_factory=time.time)
    status: str = 'queued'
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    progress: str = ''
    result: dict | None = None


class TaskManager:
    """Run up to two independent jobs by default, with no automatic retries.

    runner(JobRequest, cancelled, progress) must return a JSON-safe dict with a
    terminal status. Cancellation is cooperative: requesting running-job
    cancellation leaves it running until the runner returns its actual result.
    Job cancellation and shutdown_event are the only cancellation sources.

    submit/get/cancel return {ok, status, job} on success, or a fixed-code
    {ok: False, status, error} envelope. list_jobs returns {ok, jobs, counts,
    truncated}. Snapshots contain task/results in memory for the requesting
    user; on_event receives only IDs, statuses, counts, and a sequence number.
    """
    def __init__(self, runner, *, workers=2, max_queued=8, max_finished=32,
                 shutdown_event=None, on_event=None):
        if not callable(runner):
            raise TypeError('runner must be callable')
        for name, value, maximum in (('workers', workers, 8), ('max_queued', max_queued, 128),
                                     ('max_finished', max_finished, 512)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(name + ' is out of range')
        if shutdown_event is not None and not callable(getattr(shutdown_event, 'is_set', None)):
            raise TypeError('shutdown_event must expose is_set')
        self._runner = runner
        self._max_queued = max_queued
        self._max_finished = max_finished
        self._shutdown_event = shutdown_event
        self._on_event = on_event
        self._stop = threading.Event()
        self._condition = threading.Condition(threading.RLock())
        self._jobs = OrderedDict()
        self._pending = deque()
        self._finished = deque()
        self._event_sequence = 0
        self._next_id = 0
        self._threads = [threading.Thread(target=self._worker, name=f'ina-task-{index+1}', daemon=True)
                         for index in range(workers)]
        if shutdown_event is not None:
            self._threads.append(threading.Thread(target=self._watch_shutdown, name='ina-task-shutdown', daemon=True))
        for thread in self._threads:
            thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _process_stopping(self):
        return self._stop.is_set() or bool(self._shutdown_event is not None and self._shutdown_event.is_set())

    def _cancelled(self, job):
        return job.cancel_event.is_set() or self._process_stopping()

    @staticmethod
    def _error(status, error):
        return {'ok': False, 'status': status, 'error': error}

    def _counts_locked(self):
        return {'queued': sum(job.status == 'queued' for job in self._jobs.values()),
                'running': sum(job.status == 'running' for job in self._jobs.values()),
                'finished': len(self._finished)}

    @staticmethod
    def _snapshot_locked(job):
        return {'id': job.request.id, 'task': job.request.task, 'user_request': job.request.user_request,
                'agent': job.request.agent,
                'context_json': job.request.context_json,
                'status': job.status, 'cancel_requested': job.cancel_event.is_set(),
                'progress': job.progress, 'created_at': job.created_at, 'started_at': job.started_at,
                'finished_at': job.finished_at,
                'result': json.loads(json.dumps(job.result, ensure_ascii=False)) if job.result is not None else None}

    def _envelope_locked(self, job):
        return {'ok': True, 'status': job.status, 'job': self._snapshot_locked(job)}

    def _event_locked(self, job):
        self._event_sequence += 1
        return {'id': job.request.id, 'status': job.status, **self._counts_locked(),
                'sequence': self._event_sequence}

    def _emit(self, event):
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass  # Telemetry failure must never repeat or stop a job.

    def submit(self, task, user_request, *, context_json='{}', agent=''):
        """Queue one task while preserving the exact actual-user authorization."""
        if any(not isinstance(value, str) or not value.strip() or len(value) > MAX_REQUEST_CHARS
               for value in (task, user_request)):
            return self._error('invalid_request', 'invalid_task_or_user_request')
        try:
            context_json = freeze_context(context_json)
        except (TypeError, ValueError, RecursionError):
            return self._error('invalid_request', 'invalid_task_context')
        with self._condition:
            if self._process_stopping():
                return self._error('closed', 'manager_stopping')
            if self._counts_locked()['queued'] >= self._max_queued:
                return self._error('queue_full', 'pending_queue_full')
            self._next_id += 1
            identifier = f'task-{self._next_id}'
            job = _Job(JobRequest(identifier, task, user_request, context_json, agent))
            self._jobs[identifier] = job
            self._pending.append(identifier)
            result = self._envelope_locked(job)
            event = self._event_locked(job)
            self._condition.notify()
        self._emit(event)
        return result

    def get(self, job_id):
        """Read a detached snapshot; never resumes, retries, or wakes a job."""
        with self._condition:
            job = self._jobs.get(job_id) if isinstance(job_id, str) else None
            return self._envelope_locked(job) if job else self._error('not_found', 'unknown_job')

    def list_jobs(self, limit=20):
        if type(limit) is not int or not 1 <= limit <= 128:
            return self._error('invalid_request', 'invalid_limit')
        with self._condition:
            jobs = list(self._jobs.values())
            return {'ok': True, 'jobs': [self._snapshot_locked(job) for job in reversed(jobs[-limit:])],
                    'counts': self._counts_locked(), 'truncated': len(jobs) > limit}

    def _finish_locked(self, job, result):
        if job.status in TERMINAL_STATUSES:
            return
        if job.status == 'queued':
            # Cancelled queue entries must not accumulate while workers are
            # occupied; finished-history eviction alone would not bound them.
            try:
                self._pending.remove(job.request.id)
            except ValueError:
                pass
        job.status = result['status']
        job.result = result
        job.finished_at = time.time()
        self._finished.append(job.request.id)
        while len(self._finished) > self._max_finished:
            self._jobs.pop(self._finished.popleft(), None)

    def cancel(self, job_id):
        """Cancel a queued job now or request cooperative running cancellation."""
        with self._condition:
            job = self._jobs.get(job_id) if isinstance(job_id, str) else None
            if job is None:
                return self._error('not_found', 'unknown_job')
            if job.status in TERMINAL_STATUSES:
                return {**self._envelope_locked(job), 'already_finished': True}
            job.cancel_event.set()
            if job.status == 'queued':
                self._finish_locked(job, {'ok': False, 'status': 'cancelled', 'reason': 'cancelled_before_start'})
            result = self._envelope_locked(job)
            event = self._event_locked(job)
            self._condition.notify_all()
        self._emit(event)
        return result

    def _request_shutdown(self):
        events = []
        with self._condition:
            if self._stop.is_set():
                return
            self._stop.set()
            for job in list(self._jobs.values()):
                if job.status not in TERMINAL_STATUSES:
                    job.cancel_event.set()
                    if job.status == 'queued':
                        self._finish_locked(job, {'ok': False, 'status': 'cancelled', 'reason': 'process_stopping'})
                    events.append(self._event_locked(job))
            self._pending.clear()
            self._condition.notify_all()
        for event in events:
            self._emit(event)

    def _watch_shutdown(self):
        while not self._stop.wait(.2):
            if self._shutdown_event.is_set():
                self._request_shutdown()
                return

    @staticmethod
    def _normalize_result(result):
        invalid = {'ok': False, 'status': 'failed', 'reason': 'invalid_runner_result'}
        if (not isinstance(result, dict) or not isinstance(result.get('status'), str)
                or result['status'] not in TERMINAL_STATUSES):
            return invalid
        try:
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
            if len(encoded.encode('utf-8')) > MAX_RESULT_BYTES:
                return {'ok': False, 'status': 'failed', 'reason': 'runner_result_too_large'}
            return json.loads(encoded)
        except (TypeError, ValueError, RecursionError, OverflowError, UnicodeError):
            return invalid

    def _worker(self):
        while True:
            job = None
            with self._condition:
                while not self._process_stopping() and job is None:
                    while self._pending:
                        candidate = self._jobs.get(self._pending.popleft())
                        if candidate is not None and candidate.status == 'queued':
                            job = candidate
                            job.status = 'running'
                            job.started_at = time.time()
                            event = self._event_locked(job)
                            break
                    if job is None:
                        self._condition.wait(1)     # submit, cancel and shutdown notify at once
                stopping = job is None
            if stopping:
                self._request_shutdown()
                return
            self._emit(event)

            def cancelled(_job=job):
                return self._cancelled(_job)

            def progress(text, _job=job):
                if not isinstance(text, str):
                    return
                with self._condition:
                    if _job.status == 'running':
                        _job.progress = text[:500]

            try:
                result = ({'ok': False, 'status': 'cancelled', 'reason': 'cancelled_before_start'}
                          if cancelled() else self._runner(job.request, cancelled, progress))
                result = self._normalize_result(result)
            except GuiLeaseCancelled:
                result = {'ok': False, 'status': 'cancelled', 'reason': 'gui_lease_cancelled'}
            except GuiLeaseTimeout:
                result = {'ok': False, 'status': 'partial', 'reason': 'gui_lease_timeout'}
            except Exception as error:
                result = {'ok': False, 'status': 'failed', 'reason': 'runner_error',
                          'error_type': type(error).__name__[:80]}
            with self._condition:
                self._finish_locked(job, result)
                event = self._event_locked(job)
                self._condition.notify_all()
            self._emit(event)

    def close(self, wait_seconds=2):
        """Cancel all jobs and wait a bounded time; never claim a live worker stopped."""
        if type(wait_seconds) not in (int, float) or not math.isfinite(wait_seconds) or wait_seconds < 0:
            raise ValueError('wait_seconds must be finite and nonnegative')
        self._request_shutdown()
        deadline = time.monotonic() + wait_seconds
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(max(0, deadline - time.monotonic()))
        with self._condition:
            counts = self._counts_locked()
            stopped = counts['running'] == 0 and not any(thread.is_alive() for thread in self._threads)
            return {'ok': stopped, 'status': 'stopped' if stopped else 'stopping', 'counts': counts}
