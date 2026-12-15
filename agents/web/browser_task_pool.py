"""Process-owned browser transport with job-local planning facades.

CALLER CONTRACT: hold the application's shared GuiGate lease for every facade
operation AND release. The pool's lock protects lifecycle bookkeeping only; it
does not serialize multi-step GUI jobs. A facade must not be used after release.

Releasing a job never closes its tabs/media. Only process shutdown calls close.
Playwright objects stay exclusively in BrowserRuntime's existing worker thread.
"""

import json
import re
import threading
from urllib.parse import urlsplit

from agents.web.browser_review import review_action
from agents.web.browser_runtime import BrowserRuntime, BrowserRuntimeError, _youtube_url
from agents.web.browser_safety import ApprovalGate
from agents.web.browser_tools import BrowserOpenError, BrowserTools, _safe_reason
from agents.web.chrome_profile import ChromeProfileError


MAX_ACTIVE_FACADES = 32
DRAIN_TIMEOUT = 25.0
_PLAYER_PATH = re.compile(r'/(?:watch|shorts|live|embed)\b')


class BrowserDrainPending(BrowserRuntimeError):
    """Caller must quarantine its GUI gate with ready before releasing it."""
    def __init__(self, runtime):
        super().__init__('browser_drain_pending')
        self.ready = lambda: runtime.wait_idle(timeout=0)


class BrowserTaskPool:
    def __init__(self, settings):
        self.settings = dict(settings or {})
        self.gate = ApprovalGate(review_action)
        self.runtime = BrowserRuntime(self.settings, approval_gate=self.gate)
        self._lock = threading.RLock()
        self._facades = set()
        self._closed = False
        self._close_result = None

    def acquire(self, client):
        """Return fresh job history. Does not connect, inspect, or create a tab."""
        with self._lock:
            if self._closed:
                raise BrowserRuntimeError('closed')
            if len(self._facades) >= MAX_ACTIVE_FACADES:
                raise BrowserRuntimeError('busy')
            facade = _TaskBrowserTools(self, client)
            self._facades.add(facade)
            return facade

    def release(self, facade):
        """Clear job state and drain native work while the caller holds its GUI lease.

        On BrowserDrainPending the caller MUST quarantine that GUI gate with
        error.ready before releasing the lease. Never treat a timeout as idle.
        """
        with self._lock:
            if not isinstance(facade, _TaskBrowserTools) or facade._pool is not self:
                raise ValueError('facade does not belong to this pool')
            facade._closed = True
            facade._clear_page()
            facade._job_page_ready = False
            self._facades.discard(facade)
        if not self.runtime.wait_idle(timeout=DRAIN_TIMEOUT):
            raise BrowserDrainPending(self.runtime)
        if facade._made_blank:
            # A job that stopped before opening any site leaves an empty tab.
            facade._made_blank = False
            try:
                self.runtime.close_blank_tab()
            except BrowserRuntimeError:
                if not self.runtime.wait_idle(timeout=DRAIN_TIMEOUT):
                    raise BrowserDrainPending(self.runtime) from None

    def close(self):
        """Close the one shared runtime once, after process job cancellation."""
        with self._lock:
            if self._closed:
                return self._close_result
            self._closed = True
            for facade in tuple(self._facades):
                facade._closed = True
                facade._clear_page()
                facade._job_page_ready = False
            self._facades.clear()
            self._close_result = self.runtime.close()
            return self._close_result


class _TaskBrowserTools(BrowserTools):
    def __init__(self, pool, client):
        super().__init__(client, pool.settings, runtime=pool.runtime, gate=pool.gate)
        self._pool = pool
        self._job_page_ready = False
        self._made_blank = False

    @staticmethod
    def _arguments(value):
        if not isinstance(value, str) or len(value) > 8192:
            return None
        try:
            data = json.loads(value)
        except (TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _cancelled(self, callback):
        return lambda: self._closed or self._pool._closed or bool(callback and callback())

    def _new_job_tab(self, url, cancelled):
        # Reuse the existing validated new-tab implementation. Invalid URLs
        # fail before native tab creation; no navigate of an older music tab.
        result = super().execute('browser_new_tab', json.dumps({'url': url}), cancelled=cancelled)
        try:
            outcome = json.loads(result)
            ready = outcome.get('ok') is True and outcome.get('status') == 'tab_opened'
        except (TypeError, ValueError):
            ready = False
        if ready:
            self._job_page_ready = True
        return ready, result

    def _close_replaced_players(self, result, cancelled):
        # A finished task that left this job's tab on YouTube replaces whatever
        # an earlier job was playing; two songs must not play at once. A page
        # merely opened replaces it only if it is one that starts playing.
        try:
            outcome = json.loads(result)
            url = (outcome.get('page') or {}).get('url')
            if (outcome.get('ok') is True and _youtube_url(url)
                    and (outcome.get('status') == 'completed' or _PLAYER_PATH.match(urlsplit(url).path))):
                self.runtime.close_replaced_players(cancelled=cancelled)
        except Exception:
            pass  # Best effort; the task result itself is unchanged.

    def open_url(self, url, cancelled=None):
        cancelled = self._cancelled(cancelled)
        if cancelled() or not isinstance(url, str) or not url.lower().startswith(('http://', 'https://')):
            return False
        if not self._job_page_ready:
            opened, result = self._new_job_tab(url, cancelled)
            outcome = json.loads(result)
            reason = str(outcome.get('reason') or '')
            if reason.startswith('chrome_'):
                raise ChromeProfileError(reason)
            if reason and not opened and not cancelled():
                raise BrowserOpenError(reason, str(outcome.get('message') or ''))
        else:
            opened = super().open_url(url, cancelled=cancelled)
        if opened:
            self._close_replaced_players(json.dumps({'ok': True, 'page': (self._last or {}).get('page')}), cancelled)
        return opened and not cancelled()

    def execute(self, name, arguments, cancelled=None, on_progress=None):
        cancelled = self._cancelled(cancelled)
        if cancelled():
            return self._json('cancelled', '브라우저 작업을 중단했습니다.')
        data = self._arguments(arguments)
        if name == 'browser_status' and data == {}:
            # A new facade has no local _opened state but the process may own
            # tabs from earlier jobs. Read only; never start a new browser.
            try:
                snapshot = self.runtime.snapshot(cancelled=cancelled, create=False)
                if cancelled():
                    return self._json('cancelled', '브라우저 작업을 중단했습니다.')
                self._observe_page(snapshot)
                if not self._opened:
                    self._job_page_ready = False
                    return self._json('not_started', '열린 Ina 작업 탭이 없습니다.', reason='no_target')
                self._job_page_ready = True
                return self._json('observed', '현재 브라우저 화면을 확인했습니다.',
                                  page=self._page(snapshot), recent=self._last,
                                  visible_text=str(snapshot.get('text', ''))[:4500], untrusted_data=True)
            except Exception as error:
                return self._json('cancelled' if cancelled() else 'error',
                                  '현재 브라우저 화면을 확인하지 못했습니다.', reason=_safe_reason(error))
        valid_task = (name == 'browser_task' and data is not None and set(data) == {'instruction'}
                      and isinstance(data['instruction'], str) and 1 <= len(data['instruction'].strip()) <= 3000)
        if valid_task and not self._job_page_ready:
            ready, result = self._new_job_tab(None, cancelled)
            if not ready:
                return result
            self._made_blank = True
        result = super().execute(name, arguments, cancelled=cancelled, on_progress=on_progress)
        if name in ('browser_task', 'browser_new_tab'):
            self._close_replaced_players(result, cancelled)
        if name == 'browser_new_tab':
            self._made_blank = False
            try:
                outcome = json.loads(result)
                if outcome.get('ok') is True and outcome.get('status') == 'tab_opened':
                    self._job_page_ready = True
            except (ValueError, TypeError):
                pass
        elif name == 'browser_control' and data is not None and data.get('action') == 'close_tab':
            # Never navigate an older job's surviving tab after closing ours.
            self._job_page_ready = False
        return result
